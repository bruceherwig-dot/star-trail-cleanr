"""The hot-pixel checkbox on a 16-bit star trail.

The frames are read at 8 bits, but a 16-bit clean hands the cleanup a 16-bit stack. The
speck step found nothing and then failed, so the app kept the plain trail; the flash
finder behind it would have written 8-bit numbers into the 16-bit picture, which paints
nearly black squares. Both must now do on a 16-bit stack what they do on an 8-bit one,
and leave every pixel they do not repair exactly as it was.
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules import flash_repair as fr
from modules import sky_dots

H, W = 240, 320
DEFECTS = [(60, 70), (110, 200), (170, 120), (200, 260)]     # (row, column)


def _deep(stack8, seed=5):
    """A 16-bit version of an 8-bit picture with real detail below the 8-bit steps."""
    low = np.random.default_rng(seed).integers(0, 256, stack8.shape, dtype=np.uint16)
    return stack8.astype(np.uint16) * 256 + low


def _speck_run(big, folder, names):
    seen = []
    real = sky_dots._fill_specks

    def spy(img, mask):
        seen.append(mask.copy())
        return real(img, mask)

    sky_dots._fill_specks = spy
    try:
        out = sky_dots.remove_specks(folder, names, big, None,
                                     lambda p: cv2.imread(p, cv2.IMREAD_COLOR))
    finally:
        sky_dots._fill_specks = real
    return out, seen[0]


def test_the_same_specks_come_out_at_8_and_16_bit():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        names, frames = [], []
        for i in range(12):
            f = np.full((H, W, 3), 20, np.uint8) + rng.integers(0, 3, (H, W, 3), dtype=np.uint8)
            for y, x in DEFECTS:
                f[y, x] = (250, 30, 250)
            f[30 + i * 3, 40 + i * 5] = 180                   # a moving star
            frames.append(f)
            names.append(f"f{i:02d}.png")
            cv2.imwrite(str(Path(d) / names[-1]), f)
        big8 = np.max(frames, axis=0)
        big16 = _deep(big8)
        before = big16.copy()
        out8, mask8 = _speck_run(big8, d, names)
        out16, mask16 = _speck_run(big16, d, names)

    assert mask8.any(), "the test planted specks, so the 8-bit run must find some"
    assert np.array_equal(mask8 > 0, mask16 > 0), "16-bit must paint exactly the 8-bit specks"
    assert out16.dtype == np.uint16
    assert np.array_equal(big16, before), "the caller's stack must not be altered in place"
    for y, x in DEFECTS:
        assert int(out8[y, x].max()) < 60
        assert int(out16[y, x].max()) < 60 * 257, "speck still there at 16 bit"
        assert int(out16[y, x].max()) > 15 * 257, "painted to a hole at 16 bit"
    assert np.array_equal(out16[mask16 == 0], big16[mask16 == 0]), \
        "pixels that are not specks must keep their full 16-bit values"


def _check_lowering(frames8, repair):
    """Run `repair(stack)` at both depths and compare."""
    stack8 = np.max(frames8, axis=0)
    stack16 = _deep(stack8)
    out8 = repair(stack8)
    out16 = repair(stack16)
    lowered = out8 < stack8
    assert lowered.any(), "the 8-bit repair must change something for this test to mean anything"
    assert out16.dtype == np.uint16
    assert np.array_equal(out16[~lowered], stack16[~lowered]), \
        "values the repair does not lower must keep their full 16-bit values"
    assert np.array_equal(out16[lowered], out8[lowered].astype(np.uint16) * 257), \
        "repaired values must be the 8-bit repair brought up to the 16-bit scale"


def test_a_ground_speck_repair_does_not_blacken_a_16_bit_stack():
    n, h, w = 30, 200, 300
    frames = [np.full((h, w, 3), 20, np.uint8) for _ in range(n)]
    frames[12][150:153, 100:103] = (20, 20, 255)
    fg = np.zeros((h, w), bool)
    fg[120:] = True
    ground = fr.find_ground_specks(n, lambda i: frames[i], fg)
    assert ground.spots
    _check_lowering(frames, lambda s: fr.repair_ground(s, n, lambda i: frames[i], ground)[0])


def test_a_sky_flash_repair_does_not_blacken_a_16_bit_stack():
    n = 30
    frames = [np.full((H, W, 3), 20, np.uint8) for _ in range(n)]
    frames[12][100:102, 150:153] = (255, 40, 40)
    own = (np.array([100, 100, 100, 101, 101, 101]), np.array([150, 151, 152, 150, 151, 152]))
    flag = fr.Flag(12, 151, 101, 200, 4, 200, own)
    _check_lowering(frames, lambda s: fr.repair_stack(s, n, lambda i: frames[i], [flag], [])[0])
