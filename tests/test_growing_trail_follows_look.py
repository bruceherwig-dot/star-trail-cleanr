"""The growing trail (Save frames > Growing trail) follows the Star Trail tab's look.
Bruce, 2026-12-17: the saved pictures should follow the chosen look. Comet: picture N is the
comet after N frames, and the LAST picture equals the finished comet trail. Fading Ends: the
start fades in. Normal: unchanged (frames 1 to N, lighten)."""
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_share_clip as M  # noqa: E402


def _frames(n=12):
    d = Path(tempfile.mkdtemp()) / "frames"
    d.mkdir()
    for i in range(n):
        img = np.full((30, 140, 3), 10, np.uint8)
        img[15, 4 + 4 * i] = (250, 250, 250)      # one star moving right, 4 px a frame
        cv2.imwrite(str(d / f"IMG_{i:03d}.png"), img)
    return d


def _pics(out):
    return [cv2.imread(str(out / n), cv2.IMREAD_UNCHANGED) for n in sorted(os.listdir(out))]


def test_normal_is_frames_one_to_n_lighten():
    d = _frames()
    out = Path(tempfile.mkdtemp())
    assert M.save_accumulation(str(d), str(out)) == 12
    p = _pics(out)
    assert p[0][15, 4].max() == 250 and p[5][15, 4].max() == 250 and p[5][15, 24].max() == 250
    assert p[5][15, 28].max() == 10, "frame 6 is the last one in picture 6"


def test_comet_fades_the_tail_and_the_last_picture_is_the_comet_trail():
    d = _frames()
    out = Path(tempfile.mkdtemp())
    M.save_accumulation(str(d), str(out), comet_tail=0.5)
    p = _pics(out)
    head = int(p[-1][15, 4 + 4 * 11].max())
    tail = int(p[-1][15, 4].max())
    assert head > tail + 50, f"the tail must be dimmer than the head ({head} vs {tail})"
    ref = M._comet_stack_fullres(str(d), sorted(os.listdir(d)), 6)      # the same stacker as the finished trail
    assert np.abs(ref.astype(int) - p[-1].astype(int)).max() <= 1, "last picture = the comet stack"


def test_fading_ends_fades_in_at_the_start_only():
    d = _frames(30)
    out = Path(tempfile.mkdtemp())
    M.save_accumulation(str(d), str(out), taper=0.2)
    p = _pics(out)
    assert int(p[-1][15, 4].max()) < 60, "the very first star position is faded in"
    assert int(p[-1][15, 4 + 4 * 29].max()) == 250, "the end is not faded (still growing)"
