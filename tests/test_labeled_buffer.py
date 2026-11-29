"""
Tests for the outcome-labelled replay buffers.

Each synthetic episode writes its own id into every observation, so a sampled
chunk can be traced back to the episode it came from and checked against that
episode's label. Returns straddle the 700 threshold by construction.
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeled_buffer import (CurriculumReplayBuffer, FAILURE, LabeledReplayBuffer,
                            PENDING, SUCCESS)

EP_LEN = 40
OBS = (1, 2, 2)
# per-step rewards -> returns 800, 400, 1000, 200, 700, 280 over 40 steps
STEP_REWARDS = [20.0, 10.0, 25.0, 5.0, 17.5, 7.0]
RETURNS = [r * EP_LEN for r in STEP_REWARDS]


def build(cls=LabeledReplayBuffer, threshold=700.0, n_eps=6, truncate_last=False):
    buf = cls(success_threshold=threshold, buffer_limit=n_eps * EP_LEN,
              obs_size=OBS, action_size=2, seed=0, pin_memory=False)
    for ep in range(n_eps):
        r = STEP_REWARDS[ep % len(STEP_REWARDS)]
        for t in range(EP_LEN):
            last = (t == EP_LEN - 1)
            done = last and not (truncate_last and ep == n_eps - 1)
            buf.add(torch.full(OBS, float(ep)), torch.zeros(2), r, None, done)
    return buf


def test_labels_follow_the_threshold():
    buf = build()
    assert len(buf.episode_return) == 6
    for ep, want in enumerate(RETURNS):
        assert abs(buf.episode_return[ep] - want) < 1e-3, (ep, buf.episode_return[ep])
        expect = SUCCESS if want >= 700.0 else FAILURE
        assert buf.episode_label[ep] == expect, (ep, want)
    # 800, 1000 and exactly 700 are successes; 400, 200, 280 are failures
    assert sorted(buf.success_episodes) == [0, 2, 4]
    assert sorted(buf.failure_episodes) == [1, 3, 5]
    # the label is on every transition of the episode, not just the last
    for ep in range(6):
        rows = (buf.episode_id[: buf.size()] == ep)
        assert rows.sum() == EP_LEN
        assert (buf.label[: buf.size()][rows] == buf.episode_label[ep]).all()


def test_threshold_is_inclusive_at_700():
    """Spec: < 700 is failure, success otherwise -- so exactly 700 is success."""
    buf = build()
    assert abs(buf.episode_return[4] - 700.0) < 1e-3
    assert buf.episode_label[4] == SUCCESS


def test_unfinished_episode_stays_pending_until_closed():
    buf = build(truncate_last=True)
    assert len(buf.episode_return) == 5, "unterminated episode must not be labelled yet"
    n = buf.size()
    assert (buf.label[:n] == PENDING).sum() == EP_LEN
    buf.close_open_episode()
    assert len(buf.episode_return) == 6
    assert (buf.label[:n] == PENDING).sum() == 0


def test_relabel():
    buf = build()
    # returns are 800, 400, 1000, 200, 700, 280
    buf.relabel(300.0)                      # only 200 and 280 fall short now
    assert sorted(buf.success_episodes) == [0, 1, 2, 4]
    assert sorted(buf.failure_episodes) == [3, 5]
    buf.relabel(100.0)                      # everything passes
    assert len(buf.failure_episodes) == 0
    n = buf.size()
    assert (buf.label[:n] == SUCCESS).all()


def test_save_and_load_round_trip():
    buf = build()
    with tempfile.TemporaryDirectory() as d:
        path = buf.save(os.path.join(d, "ep.buf"))
        assert os.path.getsize(path) > 0
        back = LabeledReplayBuffer.load(path)

    n = buf.size()
    assert back.size() == n
    assert back.success_threshold == buf.success_threshold
    assert back.episode_return == buf.episode_return
    assert back.episode_label == buf.episode_label
    for name in ("observation", "action", "reward", "terminal",
                 "next_idx", "write_id", "next_write_id", "episode_id", "label"):
        assert torch.equal(getattr(back, name)[:n], getattr(buf, name)[:n]), name
    # a reloaded buffer is immediately usable
    obs, *_ = back.sample_seq(4, 20, min_len=10)
    assert obs.shape[0] == 4


def test_load_into_a_bigger_buffer_can_keep_collecting():
    buf = build()
    with tempfile.TemporaryDirectory() as d:
        path = buf.save(os.path.join(d, "ep.buf"))
        back = LabeledReplayBuffer.load(path, buffer_limit=buf.buffer_limit + EP_LEN)
    assert not back.full
    before = back.size()
    for t in range(EP_LEN):
        back.add(torch.full(OBS, 99.0), torch.zeros(2), 30.0, None, t == EP_LEN - 1)
    assert back.size() == before + EP_LEN
    assert back.episode_label[max(back.episode_label)] == SUCCESS   # 30*40 = 1200


def _episodes_in(obs):
    """Episode ids of the sampled chunks (each obs is filled with its id)."""
    return obs.reshape(obs.shape[0], obs.shape[1], -1)[..., 0]


def test_sample_success_only_draws_successes():
    buf = build(CurriculumReplayBuffer)
    obs, *_ = buf.sample_seq(8, 20, min_len=10, source="success")
    eps = _episodes_in(obs)
    assert eps.shape[0] == 8
    for ep in eps.flatten().tolist():
        assert buf.episode_label[int(ep)] == SUCCESS, f"episode {ep} is not a success"
    assert buf.last_mix == (8, 0)


def test_sample_failure_only_draws_failures():
    buf = build(CurriculumReplayBuffer)
    obs, *_ = buf.sample_seq(8, 20, min_len=10, source="failure")
    for ep in _episodes_in(obs).flatten().tolist():
        assert buf.episode_label[int(ep)] == FAILURE, f"episode {ep} is not a failure"
    assert buf.last_mix == (0, 8)


def test_sample_mixed_respects_the_ratio():
    buf = build(CurriculumReplayBuffer)
    obs, *_ = buf.sample_seq(8, 20, min_len=10, source="mixed", success_ratio=0.75)
    assert buf.last_mix == (6, 2)
    per_chunk = _episodes_in(obs)[:, 0]                 # each chunk stays in one episode
    labels = [buf.episode_label[int(e)] for e in per_chunk.tolist()]
    assert labels.count(SUCCESS) == 6 and labels.count(FAILURE) == 2
    # a chunk never straddles two episodes
    assert (_episodes_in(obs) == per_chunk[:, None]).all()


def test_mixed_rebalances_when_a_pool_is_short():
    buf = build(CurriculumReplayBuffer)
    buf.relabel(100.0)                      # every episode is now a success
    obs, *_ = buf.sample_seq(8, 20, min_len=10, source="mixed", success_ratio=0.5)
    assert buf.last_mix == (8, 0), "should have filled from the success pool"
    try:
        buf.sample_seq(8, 20, min_len=10, source="mixed",
                       success_ratio=0.5, allow_rebalance=False)
    except ValueError:
        pass
    else:
        raise AssertionError("allow_rebalance=False should have raised")


def test_source_all_matches_the_plain_buffer():
    buf = build(CurriculumReplayBuffer)
    obs, *_ = buf.sample_seq(8, 20, min_len=10, source="all")
    assert obs.shape[0] == 8
    try:
        buf.sample_seq(4, 20, source="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown source should have raised")


def test_from_buffer_labels_an_existing_buffer():
    from buffer_mp import ReplayBuffer
    src = ReplayBuffer(buffer_limit=6 * EP_LEN, obs_size=OBS, action_size=2,
                       seed=0, pin_memory=False)
    for ep in range(6):
        r = STEP_REWARDS[ep]
        for t in range(EP_LEN):
            src.add(torch.full(OBS, float(ep)), torch.zeros(2), r, None, t == EP_LEN - 1)

    buf = CurriculumReplayBuffer.from_buffer(src, success_threshold=700.0, seed=0)
    assert buf.size() == src.size()
    assert sorted(buf.success_episodes) == [0, 2, 4]
    assert sorted(buf.failure_episodes) == [1, 3, 5]
    obs, *_ = buf.sample_seq(4, 20, min_len=10, source="success")
    for ep in _episodes_in(obs).flatten().tolist():
        assert buf.episode_label[int(ep)] == SUCCESS


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"{fn.__name__} ok")
    print(f"{len(tests)} tests passed")
