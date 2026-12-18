"""Comet Mode and Fading Ends must keep 16-bit frames 16-bit.

Found 2026-12-17 (Codex review, confirmed by reading the code): the two order-dependent
stackers read every frame with the 8-bit colour read, clipped the result to 255 and
returned an 8-bit picture. Asking for a 16-bit TIFF in either mode therefore got a
picture that had been squeezed to 8-bit first (a pixel of 40,123 reached the writer as
156), while Normal mode kept the full depth.
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VALUE = 40123


def _folder(dtype, n=6, value=VALUE):
    d = tempfile.mkdtemp()
    for i in range(n):
        im = np.full((24, 32, 3), value if dtype == np.uint16 else value // 257, dtype)
        cv2.imwrite(os.path.join(d, f"IMG_{i:03d}.tif"), im)
    names = sorted(os.listdir(d))
    return d, names


def test_normal_mode_keeps_16_bit_as_the_baseline():
    import make_share_clip as m
    d, names = _folder(np.uint16)
    out = m._stack_fullres(d, names, "star trail")
    assert out.dtype == np.uint16 and int(out.max()) == VALUE


def test_fading_ends_keeps_16_bit():
    import make_share_clip as m
    d, names = _folder(np.uint16, n=10)
    out = m._taper_stack_fullres(d, names, 0.2)
    assert out.dtype == np.uint16, f"Fading Ends handed over {out.dtype}"
    assert int(out.max()) == VALUE, f"Fading Ends peak is {int(out.max())}, expected {VALUE}"


def test_comet_keeps_16_bit():
    import make_share_clip as m
    d, names = _folder(np.uint16)
    out = m._comet_stack_fullres(d, names, 3)
    assert out.dtype == np.uint16, f"Comet handed over {out.dtype}"
    assert int(out.max()) == VALUE, f"Comet peak is {int(out.max())}, expected {VALUE}"


def test_8_bit_frames_stay_8_bit_in_both_modes():
    import make_share_clip as m
    d, names = _folder(np.uint8, n=10)
    for out in (m._comet_stack_fullres(d, names, 3), m._taper_stack_fullres(d, names, 0.2)):
        assert out.dtype == np.uint8 and int(out.max()) == VALUE // 257


def test_a_mixed_depth_folder_does_not_break_either_mode():
    """One 8-bit frame among 16-bit ones is promoted to match, never clipped or crashed."""
    import make_share_clip as m
    d, names = _folder(np.uint16, n=10)
    cv2.imwrite(os.path.join(d, names[4]), np.full((24, 32, 3), VALUE // 257, np.uint8))
    for out in (m._comet_stack_fullres(d, names, 3), m._taper_stack_fullres(d, names, 0.2)):
        assert out.dtype == np.uint16 and int(out.max()) <= 65535
