"""A detection the cleaning step has rejected must not be repaired.

Found 2026-12-17 (Codex review, reproduced here): the small-piece filter removes a
rejected detection from the combined mask, but the list of separate outlines that
Star Bridge actually repairs from kept it. Star Bridge only checked that the combined
mask was not empty, then repaired EVERY outline, so a small light the detector had
decided was not a trail (a red light, a planet) was painted over anyway.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

H, W = 300, 400


def _scene():
    rng = np.random.default_rng(3)
    base = rng.normal(30, 2, (H, W, 3)).clip(0, 255).astype(np.uint8)
    frames = [base.copy() for _ in range(3)]
    mid = base.copy()
    # the accepted trail: a long bright line
    cv2.line(mid, (20, 200), (380, 60), (250, 250, 250), 3)
    # the rejected detection: a small bright blob that exists only in this frame
    mid[250:256, 60:66] = 180
    frames[1] = mid
    big = np.zeros((H, W), np.uint8)
    cv2.line(big, (20, 200), (380, 60), 255, 9)
    small = np.zeros((H, W), np.uint8)
    small[247:259, 57:69] = 255
    return mid, big, small, frames


def _repair(final_mask, segs):
    from modules.repair import repair_frame
    mid, _, _, frames = _scene()
    return repair_frame(mid, final_mask, 1, frames, polygon_segs=segs, combine="single_shift")


def test_a_rejected_detection_is_left_alone():
    mid, big, small, _ = _scene()
    out = _repair(big, [big.copy(), small.copy()])     # final mask holds only the big one
    assert int(out[252, 62].max()) == 180, \
        f"the rejected blob was repaired: {int(out[252, 62].max())} (was 180)"


def test_the_accepted_trail_is_still_repaired():
    mid, big, small, _ = _scene()
    out = _repair(big, [big.copy(), small.copy()])
    assert int(out[130:132, 200:202].max()) < 80, "the accepted trail must still be repaired"


def test_both_repaired_when_both_are_accepted():
    mid, big, small, _ = _scene()
    both = np.maximum(big, small)
    out = _repair(both, [big.copy(), small.copy()])
    assert int(out[252, 62].max()) < 80, "an accepted small detection is repaired as before"


def test_boxed_outlines_follow_the_same_rule():
    from modules.box_mask import BoxMask
    mid, big, small, _ = _scene()
    out = _repair(big, [BoxMask.from_full(big), BoxMask.from_full(small)])
    assert int(out[252, 62].max()) == 180
