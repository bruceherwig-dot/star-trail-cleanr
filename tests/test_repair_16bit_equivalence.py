"""A 16-bit frame must be repaired the same as the same picture in 8-bit.

Found 2026-12-17 (Codex review, then reproduced here): the repair step compared
brightness using signed 16-bit numbers and 8-bit sized thresholds, so on a 16-bit TIFF
the bright stars under a repaired trail were replaced by plain sky (a star of 61,680
came back as about 8,000; the same star in 8-bit survived at 240). Most of Bruce's
users shoot full-size TIFFs, so this is the main case, not an edge case.

Each scene is built once in 8-bit and once as the identical picture in 16-bit (every
value times 257, which is exactly how an 8-bit value maps into 16-bit). The repaired
16-bit result, scaled back down, must match the 8-bit result.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

H, W = 300, 400
# Stars sitting on the trail line, so the repair has to bring them back from neighbours.
_STARS = [(200 - int((x - 20) * 140 / 360), x) for x in (100, 150, 250, 330)]


def _scene(scale, dtype, foreground=False):
    """The 8-bit scene, and for 16-bit the very same scene with every value times 257."""
    import cv2
    rng = np.random.default_rng(1)
    base = rng.normal(30, 2, (H, W, 3)).clip(0, 255).astype(np.uint8)
    for y, x in _STARS:
        base[y - 1:y + 2, x - 1:x + 2] = 240
    if foreground:
        base[230:300, :] = 6                       # dark ground along the bottom
    frames = [base.copy() for _ in range(3)]
    mid = base.copy()
    mask = np.zeros((H, W), np.uint8)
    cv2.line(mid, (20, 200), (380, 60), (250,) * 3, 3)
    cv2.line(mask, (20, 200), (380, 60), 255, 9)
    frames[1] = mid
    if dtype == np.uint16:
        frames = [f.astype(np.uint16) * 257 for f in frames]
        mid = mid.astype(np.uint16) * 257
    return mid, mask, frames


def _repair(scale, dtype, foreground=False):
    from modules.repair import repair_frame
    mid, mask, frames = _scene(scale, dtype, foreground)
    return repair_frame(mid, mask, 1, frames, combine="single_shift"), mask


def test_stars_under_a_repaired_trail_survive_in_16_bit():
    out8, _ = _repair(1, np.uint8)
    out16, _ = _repair(257, np.uint16)
    for y, x in _STARS:
        assert int(out8[y, x].max()) >= 230, "the 8-bit star must survive"
        assert int(out16[y, x].max()) // 257 >= 230, \
            f"16-bit star at {(y, x)} came back as {int(out16[y, x].max())} (sky level is ~7,700)"


def test_16_bit_repair_matches_8_bit_repair():
    for fg in (False, True):
        out8, mask = _repair(1, np.uint8, fg)
        out16, _ = _repair(257, np.uint16, fg)
        diff = np.abs(out16.astype(np.float32) / 257.0 - out8.astype(np.float32))
        region = mask > 0
        assert diff[region].max() <= 4, \
            f"foreground={fg}: 16-bit and 8-bit repairs differ by {diff[region].max():.1f} (8-bit units)"
        assert diff[~region].max() <= 0.5, "pixels outside the trail must not change"
