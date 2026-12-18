"""Batches never exceed the memory-aware cap, and every frame is in exactly one batch.

Found 2026-12-17 (Codex review, confirmed by hand): a short last batch was folded into the
one before it, so 17 frames with a cap of 5 ran a batch of 7, and 362 frames with a cap of
20 ran a batch of 22. On a computer that is short of memory the cap is the whole point.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _plan(total, cap):
    import star_trail_cleanr as S
    return S.plan_batches(total, cap)


def test_the_cap_is_never_exceeded():
    for total, cap in ((17, 5), (362, 20), (21, 20), (41, 20), (1, 20), (20, 20), (7, 6), (1000, 20)):
        sizes = [n for _, n in _plan(total, cap)]
        assert max(sizes) <= cap, f"{total} frames, cap {cap}: largest batch {max(sizes)}"


def test_every_frame_is_in_exactly_one_batch_in_order():
    for total, cap in ((17, 5), (362, 20), (21, 20), (3, 20), (1000, 20)):
        plan = _plan(total, cap)
        covered = []
        for start, n in plan:
            covered.extend(range(start, start + n))
        assert covered == list(range(total)), (total, cap)


def test_batches_are_even():
    for total, cap in ((17, 5), (362, 20), (41, 20)):
        sizes = [n for _, n in _plan(total, cap)]
        assert max(sizes) - min(sizes) <= 1, sizes


def test_a_small_set_is_one_batch_and_nothing_is_empty():
    assert _plan(1, 20) == [(0, 1)]
    assert _plan(0, 20) == []
    assert all(n > 0 for _, n in _plan(21, 20))


def test_no_batch_is_smaller_than_three_frames():
    """The engine refuses a batch of 1 or 2 frames, so a tiny cap never produces one."""
    for total in range(3, 60):
        for cap in (3, 4, 5, 6, 20):
            sizes = [n for _, n in _plan(total, cap)]
            assert min(sizes) >= 3, (total, cap, sizes)
