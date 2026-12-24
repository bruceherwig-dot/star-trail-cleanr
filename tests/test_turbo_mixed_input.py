"""TURBO on folders that mix bit depths, include an odd-size photo, or have a fully painted mask.

Codex review of v3.28 (2026-12-23), each confirmed by running it first: a set mixing 8-bit and
16-bit photos failed with an OpenCV error whichever came first; one odd-size photo failed with an
OpenCV error that did not name it; a mask covering the whole picture crashed with an IndexError.
Made-up noise photos, nothing from a real night.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _frame(rng, depth):
    import numpy as np
    img = (rng.random((240, 320, 3)) * 30).astype(np.float32)
    for _ in range(25):
        x, y = int(rng.random() * 300), int(rng.random() * 220)
        img[y:y + 2, x:x + 2] = 200
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8) if depth == 8 else (img * 257).astype(np.uint16)


def _make(root, name, depths, resize=None):
    import cv2
    import numpy as np
    rng = np.random.default_rng(7)
    paths = []
    for i, d in enumerate(depths):
        f = _frame(rng, d)
        if resize and i in resize:
            f = cv2.resize(f, resize[i])
        p = os.path.join(root, f"{name}_{i}.png")
        cv2.imwrite(p, f)
        paths.append(p)
    return paths


def test_mixed_8_and_16_bit_photos_stack_at_16_bit():
    import numpy as np
    import fast_preview as fp
    root = tempfile.mkdtemp(prefix="stc_t_")
    try:
        for order in ([16, 16, 8, 8, 8], [8, 8, 16, 16, 8]):
            out = fp.fast_stack(_make(root, "m" + "".join(map(str, order)), order))
            assert out.dtype == np.uint16 and out.shape == (240, 320, 3), (order, out.dtype)
            assert out.max() > 255, "the 8-bit photos must be brought up to 16-bit, not left tiny"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_one_odd_size_photo_is_named_in_the_error():
    import fast_preview as fp
    root = tempfile.mkdtemp(prefix="stc_t_")
    try:
        paths = _make(root, "z", [8] * 5, resize={2: (300, 220)})
        try:
            fp.fast_stack(paths)
        except ValueError as e:
            assert "different size" in str(e) and "z_2.png" in str(e), str(e)
        else:
            raise AssertionError("an odd-size photo must stop TURBO with a clear message")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_mask_covering_the_whole_picture_gives_a_plain_message():
    import cv2
    import numpy as np
    import fast_preview as fp
    root = tempfile.mkdtemp(prefix="stc_t_")
    try:
        mask = os.path.join(root, "mask.png")
        cv2.imwrite(mask, np.full((240, 320), 255, np.uint8))
        try:
            fp.fast_stack(_make(root, "k", [8] * 5), mask)
        except ValueError as e:
            assert "foreground mask" in str(e).lower() and "no sky" in str(e).lower(), str(e)
        else:
            raise AssertionError("a fully painted mask must give a plain message")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_depth_merge_scales_8_bit_exactly_and_never_changes_16_bit():
    import numpy as np
    import fast_preview as fp
    eight = np.array([[[0, 100, 255]]], np.uint8)
    sixteen = np.array([[[40000, 3, 65535]]], np.uint16)
    for first, second in ((eight, sixteen), (sixteen, eight)):
        out = fp.stack_max(first.copy(), second.copy())
        assert out.dtype == np.uint16
        # per channel the larger of: the 16-bit value, or the 8-bit value x 257
        assert out[0, 0].tolist() == [40000, 25700, 65535], out[0, 0].tolist()
    same = fp.stack_max(eight.copy(), np.array([[[7, 200, 9]]], np.uint8))
    assert same.dtype == np.uint8 and same[0, 0].tolist() == [7, 200, 255]
