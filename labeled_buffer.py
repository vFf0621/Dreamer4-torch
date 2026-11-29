"""
Outcome-labelled replay buffers
===============================

Two buffers built on the multi-GPU ``ReplayBuffer`` in ``buffer_mp.py``:

``LabeledReplayBuffer``
    Tracks episode boundaries while transitions are added, sums each episode's
    return, and labels the whole episode ``SUCCESS`` when that return reaches
    ``success_threshold`` (default 700) and ``FAILURE`` when it does not. The
    label is stored per transition, so any sampled chunk inherits the outcome
    of the episode it came from. Saves to / loads from a single file.

``CurriculumReplayBuffer``
    Adds outcome-conditioned sampling: draw only from successful episodes,
    only from failures, or a ``mixed`` batch with a configurable success
    fraction.

An episode is only labelled once its terminal transition arrives, because the
return is not known before then. Transitions of an episode that is still being
collected stay ``PENDING`` and are skipped by the success/failure/mixed pools
(``source="all"`` still sees them). ``close_open_episode()`` labels a trailing
unfinished episode on whatever return it accumulated -- call it before saving
if the final episode was cut short.

Usage
-----
    buf = LabeledReplayBuffer(success_threshold=700.0, buffer_limit=36_000)
    for ... :
        buf.add(state, action, reward, next_state, done)
    buf.close_open_episode()          # optional: label a cut-short episode
    print(buf.summary())
    buf.save("runs/car_racing.buf")

    cur = CurriculumReplayBuffer.load("runs/car_racing.buf")
    obs, act, rew, done = cur.sample_seq(16, 64, source="success")
    obs, act, rew, done = cur.sample_seq(16, 64, source="mixed", success_ratio=0.75)
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from buffer_mp import ReplayBuffer

PENDING = -1
FAILURE = 0
SUCCESS = 1

_LABEL_NAME = {PENDING: "pending", FAILURE: "failure", SUCCESS: "success"}


class LabeledReplayBuffer(ReplayBuffer):
    """Replay buffer that labels each episode success/failure by its return."""

    def __init__(self, success_threshold: float = 700.0, **kwargs):
        super().__init__(**kwargs)
        self.success_threshold = float(success_threshold)

        # per transition
        self.episode_id = torch.full((self.buffer_limit,), -1, dtype=torch.int64)
        self.label = torch.full((self.buffer_limit,), PENDING, dtype=torch.int8)

        # per episode
        self.episode_return: Dict[int, float] = {}
        self.episode_label: Dict[int, int] = {}

        # episode being collected
        self._open_ep: int = 0
        self._open_indices: List[int] = []
        self._open_return: float = 0.0

    # ------------------------------------------------------------------
    # collection
    # ------------------------------------------------------------------
    def add(self, state, action, reward, next_state, done):
        if self.full:                      # base buffer stops accepting here
            return
        i = self.idx
        super().add(state, action, reward, next_state, done)

        self.episode_id[i] = self._open_ep
        self._open_indices.append(i)
        self._open_return += float(reward)

        if bool(done):
            self.close_open_episode()

    def close_open_episode(self) -> Optional[int]:
        """
        Label the episode currently being collected and start a new one.
        Called automatically on a terminal transition; call it by hand to
        label a trailing episode that never terminated. Returns the episode
        id that was closed, or None if nothing was open.
        """
        if not self._open_indices:
            return None
        ep = self._open_ep
        ret = float(self._open_return)
        lab = SUCCESS if ret >= self.success_threshold else FAILURE

        rows = torch.tensor(self._open_indices, dtype=torch.int64)
        self.label[rows] = lab
        self.episode_return[ep] = ret
        self.episode_label[ep] = lab

        self._open_ep = ep + 1
        self._open_indices = []
        self._open_return = 0.0
        return ep

    # ------------------------------------------------------------------
    # labelling
    # ------------------------------------------------------------------
    def relabel(self, success_threshold: float) -> None:
        """Re-apply a different threshold to the episodes already stored."""
        self.success_threshold = float(success_threshold)
        for ep, ret in self.episode_return.items():
            self.episode_label[ep] = SUCCESS if ret >= self.success_threshold else FAILURE
        n = self.size()
        if n:
            ids = self.episode_id[:n]
            new = torch.full((n,), PENDING, dtype=torch.int8)
            for ep, lab in self.episode_label.items():
                new[ids == ep] = lab
            self.label[:n] = new

    def label_mask(self, label: int) -> torch.Tensor:
        """Bool mask over the filled part of the buffer for one label."""
        return self.label[: self.size()] == label

    @property
    def success_episodes(self) -> List[int]:
        return [e for e, l in self.episode_label.items() if l == SUCCESS]

    @property
    def failure_episodes(self) -> List[int]:
        return [e for e, l in self.episode_label.items() if l == FAILURE]

    def summary(self) -> str:
        n = self.size()
        n_s, n_f = len(self.success_episodes), len(self.failure_episodes)
        rets = list(self.episode_return.values())
        pend = int((self.label[:n] == PENDING).sum()) if n else 0
        line = (f"{n} transitions | {len(rets)} episodes "
                f"({n_s} success, {n_f} failure) | threshold {self.success_threshold:g}")
        if rets:
            line += f" | return min {min(rets):.1f} mean {sum(rets)/len(rets):.1f} max {max(rets):.1f}"
        if pend:
            line += f" | {pend} transitions still pending"
        return line

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str) -> str:
        """Write the filled part of the buffer, with labels, to one file."""
        n = self.size()
        payload = {
            "format": "labeled_replay_buffer_v1",
            "class": type(self).__name__,
            "n": n,
            "buffer_limit": self.buffer_limit,
            "obs_size": self.obs_size,
            "action_size": self.action_size,
            "success_threshold": self.success_threshold,
            "idx": self.idx,
            "full": self.full,
            "prev": self._prev,
            "global_write_counter": self._global_write_counter,
            "open_ep": self._open_ep,
            "open_indices": list(self._open_indices),
            "open_return": self._open_return,
            "episode_return": dict(self.episode_return),
            "episode_label": dict(self.episode_label),
            "observation": self.observation[:n].clone(),
            "action": self.action[:n].clone(),
            "reward": self.reward[:n].clone(),
            "terminal": self.terminal[:n].clone(),
            "next_idx": self.next_idx[:n].clone(),
            "write_id": self.write_id[:n].clone(),
            "next_write_id": self.next_write_id[:n].clone(),
            "episode_id": self.episode_id[:n].clone(),
            "label": self.label[:n].clone(),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: str, buffer_limit: Optional[int] = None,
             seed: Optional[int] = None, pin_memory: bool = True, **kwargs):
        """Rebuild a buffer from `save`. Pass buffer_limit to grow it."""
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("format") != "labeled_replay_buffer_v1":
            raise ValueError(f"{path}: not a labeled replay buffer file")

        limit = int(buffer_limit or d["buffer_limit"])
        n = int(d["n"])
        if limit < n:
            raise ValueError(f"buffer_limit {limit} is smaller than the {n} saved transitions")

        buf = cls(
            success_threshold=float(d["success_threshold"]),
            buffer_limit=limit,
            obs_size=tuple(d["obs_size"]),
            action_size=int(d["action_size"]),
            obs_dtype=d["observation"].dtype,
            seed=seed,
            pin_memory=pin_memory,
            **kwargs,
        )
        for name in ("observation", "action", "reward", "terminal",
                     "next_idx", "write_id", "next_write_id", "episode_id", "label"):
            getattr(buf, name)[:n] = d[name]

        buf.idx = int(d["idx"])
        buf.full = bool(d["full"]) if limit == d["buffer_limit"] else (buf.idx >= limit)
        buf._prev = int(d["prev"])
        buf._global_write_counter = int(d["global_write_counter"])
        buf._open_ep = int(d["open_ep"])
        buf._open_indices = list(d["open_indices"])
        buf._open_return = float(d["open_return"])
        buf.episode_return = {int(k): float(v) for k, v in d["episode_return"].items()}
        buf.episode_label = {int(k): int(v) for k, v in d["episode_label"].items()}
        return buf

    @classmethod
    def from_buffer(cls, src, success_threshold: float = 700.0,
                    buffer_limit: Optional[int] = None, seed: Optional[int] = None,
                    pin_memory: bool = True, **kwargs):
        """
        Label an existing replay buffer. Accepts the numpy buffer in
        ``buffer.py`` or the torch one in ``buffer_mp.py`` -- anything with
        ``observation`` / ``action`` / ``reward`` / ``terminal`` arrays and a
        ``size()``. Transitions are replayed in insertion order so episode
        links and labels are rebuilt from scratch.
        """
        n = int(src.size())
        obs = torch.as_tensor(np.asarray(src.observation[:n]))
        dst = cls(
            success_threshold=success_threshold,
            buffer_limit=int(buffer_limit or max(n, getattr(src, "buffer_limit", n))),
            obs_size=tuple(obs.shape[1:]),
            action_size=int(np.asarray(src.action).shape[-1]),
            obs_dtype=obs.dtype,
            seed=seed,
            pin_memory=pin_memory,
            **kwargs,
        )
        act = torch.as_tensor(np.asarray(src.action[:n]), dtype=torch.float32)
        rew = np.asarray(src.reward[:n], dtype=np.float32)
        term = np.asarray(src.terminal[:n], dtype=bool)
        for i in range(n):
            dst.add(obs[i], act[i], float(rew[i]), None, bool(term[i]))
        dst.close_open_episode()           # label a trailing unfinished episode
        return dst

    # ------------------------------------------------------------------
    # sampling machinery (shared with CurriculumReplayBuffer)
    # ------------------------------------------------------------------
    def _avail_lengths(self, L: int) -> torch.Tensor:
        """
        For every filled slot, how many transitions can be followed from it
        without leaving the episode or hitting an overwritten link, capped at L.
        Same pointer chase as the base buffer's sample_seq.
        """
        N = self.size()
        lengths = torch.ones(N, dtype=torch.int64)
        valid = torch.ones(N, dtype=torch.bool)
        cur = torch.arange(N, dtype=torch.int64)

        for _ in range(1, L):
            is_term = self.terminal[cur]
            nxt = self.next_idx[cur]
            link_ok = (nxt >= 0) & (~is_term)
            if link_ok.any():
                sel = link_ok.nonzero(as_tuple=True)[0]
                fresh = ((self.next_write_id[cur[sel]] == self.write_id[nxt[sel]])
                         & (self.write_id[nxt[sel]] == self.write_id[cur[sel]] + 1))
                keep = torch.zeros(N, dtype=torch.bool)
                keep[sel] = fresh
                link_ok = link_ok & keep
            valid = valid & link_ok
            lengths[valid] += 1
            nxt_cur = cur.clone()
            nxt_cur[valid] = nxt[valid]
            cur = nxt_cur
        return lengths

    def _gather(self, starts: torch.Tensor, L_eff: int, device) -> Tuple[torch.Tensor, ...]:
        B = starts.numel()
        idxs = torch.empty((B, L_eff), dtype=torch.int64)
        idxs[:, 0] = starts
        cur = starts.clone()
        for t in range(1, L_eff):
            cur = self.next_idx[cur]
            idxs[:, t] = cur
        return (
            self.observation[idxs].to(device, non_blocking=True),
            self.action[idxs].to(device, non_blocking=True),
            self.reward[idxs].to(device, non_blocking=True),
            self.terminal[idxs].to(device, non_blocking=True),
        )

    def _candidates(self, L: int, min_len: int, allow: Optional[torch.Tensor] = None):
        """Start indices with enough room, optionally restricted by a mask."""
        lengths = self._avail_lengths(L)
        ok = lengths >= min_len
        if allow is not None:
            ok = ok & allow
        return torch.where(ok)[0], lengths

    def _draw(self, pool: torch.Tensor, k: int) -> torch.Tensor:
        picks = self.rng.choice(pool.numpy(), size=int(k), replace=False)
        return torch.from_numpy(np.asarray(picks, dtype=np.int64))

    def sample_seq(self, batch_size: int, chunk_size: int, min_len: int = 10,
                   return_len: bool = False, device: Union[str, torch.device] = "cpu"):
        B, L = int(batch_size), int(chunk_size)
        if self.size() == 0:
            raise ValueError("Buffer is empty.")
        if L < min_len:
            raise ValueError(f"chunk_size ({L}) must be >= min_len ({min_len})")

        pool, lengths = self._candidates(L, min_len)
        if pool.numel() < B:
            raise ValueError(f"Not enough starts with avail_len >= {min_len}: "
                             f"need {B}, have {pool.numel()}.")
        starts = self._draw(pool, B)
        L_eff = int(lengths[starts].min().item())
        out = self._gather(starts, L_eff, device)
        return (*out, L_eff) if return_len else out


class CurriculumReplayBuffer(LabeledReplayBuffer):
    """
    Labelled buffer that can draw batches conditioned on the episode outcome.

    ``source``:
      ``"success"``  only transitions from episodes that reached the threshold
      ``"failure"``  only transitions from episodes that did not
      ``"mixed"``    both, with ``success_ratio`` of the batch from successes
      ``"all"``      no filtering, pending transitions included
    """

    SOURCES = ("all", "success", "failure", "mixed")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_mix: Tuple[int, int] = (0, 0)   # (n_success, n_failure) actually drawn

    def _allow_mask(self, label: int) -> torch.Tensor:
        return self.label_mask(label)

    def sample_seq(self, batch_size: int, chunk_size: int, min_len: int = 10,
                   return_len: bool = False, device: Union[str, torch.device] = "cpu",
                   source: str = "all", success_ratio: float = 0.5,
                   allow_rebalance: bool = True):
        if source not in self.SOURCES:
            raise ValueError(f"source must be one of {self.SOURCES}, got {source!r}")
        B, L = int(batch_size), int(chunk_size)
        if self.size() == 0:
            raise ValueError("Buffer is empty.")
        if L < min_len:
            raise ValueError(f"chunk_size ({L}) must be >= min_len ({min_len})")

        if source == "all":
            return super().sample_seq(B, L, min_len, return_len, device)

        if source in ("success", "failure"):
            want = SUCCESS if source == "success" else FAILURE
            pool, lengths = self._candidates(L, min_len, self._allow_mask(want))
            if pool.numel() < B:
                raise ValueError(
                    f"Not enough {source} starts with avail_len >= {min_len}: "
                    f"need {B}, have {pool.numel()}.")
            starts = self._draw(pool, B)
            self.last_mix = (B, 0) if want == SUCCESS else (0, B)
        else:                                          # mixed
            if not 0.0 <= success_ratio <= 1.0:
                raise ValueError("success_ratio must be in [0, 1]")
            s_pool, lengths = self._candidates(L, min_len, self._allow_mask(SUCCESS))
            f_pool, _ = self._candidates(L, min_len, self._allow_mask(FAILURE))
            n_s = int(round(B * success_ratio))
            n_f = B - n_s

            if s_pool.numel() < n_s or f_pool.numel() < n_f:
                if not allow_rebalance:
                    raise ValueError(
                        f"mixed batch needs {n_s} success / {n_f} failure starts, "
                        f"have {s_pool.numel()} / {f_pool.numel()}")
                # take what each pool can give, make up the rest from the other
                n_s = min(n_s, s_pool.numel())
                n_f = min(B - n_s, f_pool.numel())
                n_s = min(B - n_f, s_pool.numel())
                if n_s + n_f < B:
                    raise ValueError(
                        f"only {n_s + n_f} usable starts for a batch of {B} "
                        f"(success {s_pool.numel()}, failure {f_pool.numel()})")

            parts = []
            if n_s:
                parts.append(self._draw(s_pool, n_s))
            if n_f:
                parts.append(self._draw(f_pool, n_f))
            starts = torch.cat(parts)
            starts = starts[torch.from_numpy(self.rng.permutation(starts.numel()))]
            self.last_mix = (n_s, n_f)

        L_eff = int(lengths[starts].min().item())
        out = self._gather(starts, L_eff, device)
        return (*out, L_eff) if return_len else out

    # convenience wrappers
    def sample_success(self, batch_size, chunk_size, **kw):
        return self.sample_seq(batch_size, chunk_size, source="success", **kw)

    def sample_failure(self, batch_size, chunk_size, **kw):
        return self.sample_seq(batch_size, chunk_size, source="failure", **kw)

    def sample_mixed(self, batch_size, chunk_size, success_ratio=0.5, **kw):
        return self.sample_seq(batch_size, chunk_size, source="mixed",
                               success_ratio=success_ratio, **kw)
