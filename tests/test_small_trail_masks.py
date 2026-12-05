"""Finished trail masks are held as small pieces, not whole-frame masks (2026-12-04).

On a busy 22 MP set the whole-frame trail masks, kept until repair had run, were
17.5 GB of a 30.7 GB peak. Every reader must give the same answer from the small
form as from the whole frame.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules.box_mask import BoxMask                              # noqa: E402
from modules.repair import repair_frame                           # noqa: E402
from modules.static_filter_helpers import drop_rejected_segments  # noqa: E402

H, W = 360, 520


def _mask(points, width=9):
    m = np.zeros((H, W), np.uint8)
    cv2.line(m, points[0], points[1], 255, width)
    return m


MASKS = [_mask(((20, 40), (200, 90))), _mask(((150, 30), (160, 220))),   # these two cross
         _mask(((300, 300), (519, 359))), _mask(((0, 200), (90, 359)))]    # these reach the edges
EMPTY = np.zeros((H, W), np.uint8)


def test_round_trip_keeps_every_pixel():
    for m in MASKS + [EMPTY]:
        b = BoxMask.from_full(m)
        assert np.array_equal(b.full(), m)
        assert b.any() == bool(m.any())
        sheet = np.zeros_like(m)
        if m.any():
            b.paste(sheet)
            assert np.array_equal(sheet, m)
            b.clear(sheet)
        assert not sheet.any()


def test_union_is_the_pixelwise_maximum():
    for a in MASKS + [EMPTY]:
        for b in MASKS + [EMPTY]:
            got = BoxMask.from_full(a).union(BoxMask.from_full(b)).full()
            assert np.array_equal(got, np.maximum(a, b))


def test_the_static_filter_drops_the_same_outlines():
    removed = np.zeros((H, W), bool)
    removed[20:130, 0:230] = True
    corners = [None] * len(MASKS)
    full_kept = drop_rejected_segments(list(MASKS), corners, removed)
    small_kept = drop_rejected_segments([BoxMask.from_full(m) for m in MASKS], corners, removed)
    assert full_kept[2] == small_kept[2] and full_kept[2] > 0
    for a, b in zip(full_kept[0], small_kept[0]):
        assert np.array_equal(a, b.full())


def test_repair_gives_the_same_pixels_from_small_masks():
    rng = np.random.default_rng(3)
    sky = np.clip(rng.normal(40, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    for _ in range(500):
        cv2.circle(sky, (int(rng.integers(W)), int(rng.integers(H))), 1, (230, 230, 230), -1)
    frames = [np.roll(sky, 3 * k, axis=1) for k in range(5)]
    union = np.zeros((H, W), np.uint8)
    for m in MASKS:
        union = np.maximum(union, m)
        frames[2][m > 0] = 240
    masks = [EMPTY, EMPTY, union, EMPTY, EMPTY]
    out = []
    for segs in (list(MASKS) + [EMPTY], [BoxMask.from_full(m) for m in MASKS + [EMPTY]]):
        np.random.seed(5)
        out.append(repair_frame(frames[2], union, 2, frames, neighbor_masks=masks,
                                polygon_segs=segs, combine="single_shift"))
    assert not np.array_equal(out[0], frames[2]), "nothing was repaired, so this compares nothing"
    assert np.array_equal(out[0], out[1])
