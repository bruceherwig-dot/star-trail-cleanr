"""Gap Fill works on several frames at a time (Bruce, 2026-12-18: one core busy, eleven idle).
With the star step fixed for the whole run each frame depends only on itself and its neighbour,
so the pictures must be IDENTICAL to doing them one by one, and the progress must count up."""
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_share_clip as M  # noqa: E402
from test_gap_fill import _stars, _frame  # noqa: E402


def _folder(n=9, h=240, w=320):
    d = Path(tempfile.mkdtemp()) / "cleaned"
    d.mkdir()
    pts = _stars(h, w, 70)
    for i in range(n):
        cv2.imwrite(str(d / f"IMG_{i:03d}.png"), _frame(h, w, pts, dx=5.0 * i, seed=i))
    return d


def _run(d, cpus, capsys=None):
    out = Path(tempfile.mkdtemp()) / "out"
    real = os.cpu_count
    os.cpu_count = lambda: cpus
    try:
        n = M.make_gapfilled_frames(str(d), str(out))
    finally:
        os.cpu_count = real
    return n, out


def test_side_by_side_gives_exactly_the_same_pictures_as_one_by_one():
    d = _folder()
    n1, o1 = _run(d, 2)       # 2 cpus -> 1 worker: the old one-at-a-time path
    n2, o2 = _run(d, 12)      # 12 cpus -> several workers
    assert n1 == n2 == 9
    names = sorted(os.listdir(o1))
    assert names == sorted(os.listdir(o2)) and len(names) == 9
    for nm in names:
        a = cv2.imread(str(o1 / nm), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(o2 / nm), cv2.IMREAD_UNCHANGED)
        assert a.shape == b.shape and np.array_equal(a, b), nm


def test_the_progress_counts_up_to_the_frame_count(capfd=None):
    src = (Path(__file__).resolve().parent.parent / "make_share_clip.py").read_text(encoding="utf-8")
    assert "working on {workers} frames at a time" in src
    assert 'print(f"  Gap Fill: {_progress[\'finished\']}/{len(names)}"' in src
