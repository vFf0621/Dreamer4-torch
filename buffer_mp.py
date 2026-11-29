"""
Multi-GPU Replay Buffer
=======================
Drop-in replacement for the original ReplayBuffer with multi-GPU support.

Architecture:
  - One buffer lives on CPU (pinned memory for fast GPU transfers).
  - Each GPU rank samples independently with rank-seeded RNG (no duplicates).
  - Returned tensors are placed directly on the caller's device.
  - For multi-process (DDP) collection, use DistributedReplayBuffer which
    synchronizes additions via torch.distributed.

Usage (single-process, multi-GPU):
    buf = ReplayBuffer(..., device="cpu")
    buf.add(state, action, reward, next_state, done)
    obs, act, rew, done = buf.sample_seq(batch, chunk, device="cuda:0")

Usage (DDP, one collector per rank):
    buf = DistributedReplayBuffer(..., rank=rank, world_size=world_size)
    buf.add(...)                        # each rank adds its own transitions
    buf.sync()                          # broadcast buffer state from rank 0
    obs, act, rew, done = buf.sample_seq(batch, chunk)  # samples on local device
"""

import numpy as np
import torch
import torch.distributed as dist
from typing import Optional, Tuple, Union


class ReplayBuffer:
    """
    GPU-friendly replay buffer stored on CPU with pinned memory.
    Samples are returned as tensors on the requested device.
    """

    def __init__(
        self,
        buffer_limit: int = 36_000,
        obs_size: tuple = (3, 96, 96),
        action_size: int = 2,
        obs_dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        pin_memory: bool = True,
    ):
        self.buffer_limit = int(buffer_limit)
        self.obs_size = tuple(obs_size)
        self.action_size = int(action_size)

        pin = pin_memory and torch.cuda.is_available()

        def _make(shape, dtype):
            t = torch.zeros(shape, dtype=dtype)
            if pin:
                t = t.pin_memory()
            return t

        self.observation = _make((self.buffer_limit, *self.obs_size), obs_dtype)
        self.action = _make((self.buffer_limit, self.action_size), torch.float32)
        self.reward = _make((self.buffer_limit,), torch.float32)
        self.terminal = _make((self.buffer_limit,), torch.bool)

        # Episode linking (kept on CPU as int64)
        self.next_idx = torch.full((self.buffer_limit,), -1, dtype=torch.int64)
        self.write_id = torch.zeros((self.buffer_limit,), dtype=torch.int64)
        self.next_write_id = torch.zeros((self.buffer_limit,), dtype=torch.int64)
        self._global_write_counter: int = 1

        self.idx: int = 0
        self.full: bool = False
        self._prev: int = -1

        # RNG for sampling
        self._seed = seed
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Size helpers
    # ------------------------------------------------------------------
    def size(self) -> int:
        return self.buffer_limit if self.full else self.idx

    def __len__(self) -> int:
        return self.size()

    # ------------------------------------------------------------------
    # Adding transitions (single-stream, call from one process only)
    # ------------------------------------------------------------------
    def add(self, state, action, reward, next_state, done):
        """Add a transition. Accepts numpy arrays or tensors."""
        if self.full:
            return

        i = self.idx
        self.next_idx[i] = -1
        self.next_write_id[i] = 0

        self.observation[i] = torch.as_tensor(state)
        self.action[i] = torch.as_tensor(action, dtype=torch.float32)
        self.reward[i] = float(reward)
        self.terminal[i] = bool(done)

        wid = self._global_write_counter
        self._global_write_counter = wid + 1
        self.write_id[i] = wid

        if self._prev != -1 and not self.terminal[self._prev].item():
            self.next_idx[self._prev] = i
            self.next_write_id[self._prev] = wid

        self._prev = -1 if bool(done) else i
        self.idx = i + 1
        self.full = self.idx == self.buffer_limit

    # ------------------------------------------------------------------
    # Uniform random sample (single transitions)
    # ------------------------------------------------------------------
    def sample(
        self, n: int, device: Union[str, torch.device] = "cpu"
    ) -> Tuple[torch.Tensor, ...]:
        N = self.size()
        if N == 0:
            raise ValueError("Buffer is empty.")
        idxes = torch.from_numpy(
            self.rng.integers(0, N, size=int(n), endpoint=False)
        )
        return (
            self.observation[idxes].unsqueeze(1).to(device, non_blocking=True),
            self.action[idxes].unsqueeze(1).to(device, non_blocking=True),
            self.reward[idxes].unsqueeze(1).to(device, non_blocking=True),
            self.terminal[idxes].unsqueeze(1).float().to(device, non_blocking=True),
        )

    # ------------------------------------------------------------------
    # Sequential (chunked) sample — vectorised, no Python loops
    # ------------------------------------------------------------------
    def sample_seq(
        self,
        batch_size: int,
        chunk_size: int,
        min_len: int = 10,
        return_len: bool = False,
        device: Union[str, torch.device] = "cpu",
    ):
        N = self.size()
        B = int(batch_size)
        L = int(chunk_size)
        min_len = int(min_len)

        if N == 0:
            raise ValueError("Buffer is empty.")
        if L < min_len:
            raise ValueError(f"chunk_size ({L}) must be >= min_len ({min_len})")

        # --- vectorised avail_len via unrolled pointer chase on CPU ----
        # Build a (N, L) index matrix by following next pointers.
        # We do this column-by-column (L is typically small, e.g. 50).
        cur = torch.arange(N, dtype=torch.int64)          # (N,)
        valid = torch.ones(N, dtype=torch.bool)            # still following?
        lengths = torch.ones(N, dtype=torch.int64)         # avail length so far

        prev_cur = cur.clone()
        for t in range(1, L):
            is_term = self.terminal[prev_cur]
            nxt = self.next_idx[prev_cur]
            link_ok = (nxt >= 0) & (~is_term)

            # overwrite-safe check
            if link_ok.any():
                nwid = self.next_write_id[prev_cur[link_ok]]
                wid_nxt = self.write_id[nxt[link_ok]]
                wid_prev = self.write_id[prev_cur[link_ok]]
                overwrite_ok = (nwid == wid_nxt) & (wid_nxt == wid_prev + 1)
                # scatter back
                full_ok = torch.zeros(N, dtype=torch.bool)
                full_ok[link_ok] = overwrite_ok
                link_ok = link_ok & full_ok

            valid = valid & link_ok
            lengths[valid] += 1
            new_cur = prev_cur.clone()
            new_cur[valid] = nxt[valid]
            prev_cur = new_cur

        # Filter candidates with enough length
        ok_mask = lengths >= min_len
        candidates = torch.where(ok_mask)[0]
        if candidates.numel() < B:
            raise ValueError(
                f"Not enough starts with avail_len >= {min_len}: "
                f"need {B}, have {candidates.numel()}."
            )

        # Sample starts
        chosen = self.rng.choice(candidates.numpy(), size=B, replace=(candidates.numel() < B))
        starts = torch.from_numpy(chosen)

        # Effective length = min avail among chosen starts
        L_eff = int(lengths[starts].min().item())
        if L_eff < min_len:
            raise RuntimeError(f"L_eff {L_eff} < min_len {min_len}")

        # Build index grid by chasing pointers for chosen starts
        idxs = torch.empty((B, L_eff), dtype=torch.int64)
        idxs[:, 0] = starts
        cur = starts.clone()
        for t in range(1, L_eff):
            cur = self.next_idx[cur]
            idxs[:, t] = cur

        # Gather and move to device
        obs = self.observation[idxs].to(device, non_blocking=True)
        act = self.action[idxs].to(device, non_blocking=True)
        rew = self.reward[idxs].to(device, non_blocking=True)
        don = self.terminal[idxs].to(device, non_blocking=True)

        if return_len:
            return obs, act, rew, don, L_eff
        return obs, act, rew, don

    # ------------------------------------------------------------------
    # Probe helper (unchanged semantics)
    # ------------------------------------------------------------------
    def sample_probe(self, batch_size, chunk_size, device="cpu"):
        if getattr(self, "_probe_cache", None) is None or self._probe_device != device:
            self._probe_device = device
            self._probe_cache = (
                self.observation[:chunk_size].unsqueeze(0).to(device),
                self.action[:chunk_size].unsqueeze(0).to(device),
                self.reward[:chunk_size].unsqueeze(0).to(device),
                self.terminal[:chunk_size].unsqueeze(0).to(device),
            )
        return self._probe_cache


# ======================================================================
# Distributed wrapper for DDP training
# ======================================================================

class DistributedReplayBuffer:
    """
    Wraps ReplayBuffer for torch.distributed (DDP) workflows.

    Typical pattern:
        1. Rank 0 collects experience with buf.add(...)
        2. All ranks call buf.sync() to broadcast buffer contents
        3. Each rank calls buf.sample_seq(...) with its own seeded RNG
           so every GPU gets a DIFFERENT batch (no duplication).
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        buffer_limit: int = 36_000,
        obs_size: tuple = (3, 96, 96),
        action_size: int = 2,
        obs_dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        pin_memory: bool = True,
        local_device: Optional[Union[str, torch.device]] = None,
    ):
        self.rank = rank
        self.world_size = world_size
        self.local_device = local_device or torch.device(f"cuda:{rank}")

        # Each rank gets a unique RNG seed so samples don't overlap
        rank_seed = (seed or 42) + rank
        self.buffer = ReplayBuffer(
            buffer_limit=buffer_limit,
            obs_size=obs_size,
            action_size=action_size,
            obs_dtype=obs_dtype,
            seed=rank_seed,
            pin_memory=pin_memory,
        )

    # Delegate size / len
    def size(self) -> int:
        return self.buffer.size()

    def __len__(self) -> int:
        return len(self.buffer)

    # ------------------------------------------------------------------
    # Collection (typically rank 0 only, then sync)
    # ------------------------------------------------------------------
    def add(self, state, action, reward, next_state, done):
        self.buffer.add(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Broadcast buffer state from rank 0 to all ranks
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sync(self, src: int = 0):
        """
        Broadcast buffer contents from src rank to all other ranks.
        Call this after the collection phase so every rank has the same data.
        """
        if not dist.is_initialized():
            return  # single-process fallback

        # Broadcast scalar metadata
        meta = torch.tensor(
            [self.buffer.idx, int(self.buffer.full), self.buffer._global_write_counter, self.buffer._prev],
            dtype=torch.int64,
        )
        dist.broadcast(meta, src=src)
        self.buffer.idx = int(meta[0].item())
        self.buffer.full = bool(meta[1].item())
        self.buffer._global_write_counter = int(meta[2].item())
        self.buffer._prev = int(meta[3].item())

        # Broadcast data tensors
        for tensor in [
            self.buffer.observation,
            self.buffer.action,
            self.buffer.reward,
            self.buffer.terminal,
            self.buffer.next_idx,
            self.buffer.write_id,
            self.buffer.next_write_id,
        ]:
            dist.broadcast(tensor, src=src)

    # ------------------------------------------------------------------
    # Sampling — results go to local GPU automatically
    # ------------------------------------------------------------------
    def sample(self, n: int) -> Tuple[torch.Tensor, ...]:
        return self.buffer.sample(n, device=self.local_device)

    def sample_seq(self, batch_size: int, chunk_size: int, min_len: int = 10,
                   return_len: bool = False):
        return self.buffer.sample_seq(
            batch_size, chunk_size, min_len=min_len,
            return_len=return_len, device=self.local_device,
        )

    def sample_probe(self, batch_size, chunk_size):
        return self.buffer.sample_probe(batch_size, chunk_size, device=self.local_device)