"""Reverse Star Trail: the middle frame with every trail TURBO found drawn back on."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_fast_preview import _night, _keep_turbo_save_dir, _window_for_done_tests


def test_the_trail_is_drawn_on_the_middle_frame_and_the_stack_is_unchanged():
    import fast_preview as fp
    with tempfile.TemporaryDirectory() as tmp:
        paths, line = _night(Path(tmp), n=11)          # the line is in frame 4, the middle is 5
        frames = [str(p) for p in paths]
        plain = fp.fast_stack(frames, link_frames=True)
        reverse = {}
        stack = fp.fast_stack(frames, link_frames=True, reverse=reverse)
        assert np.array_equal(plain, stack), "asking for the reverse picture must not change TURBO's picture"
        picture = reverse["picture"]
        middle = cv2.imread(frames[5])
        ys, xs = line[:, 0], line[:, 1]
        assert np.median(picture[ys, xs]) > 170, "the trail from frame 4 must be on the picture"
        other = np.ones(middle.shape[:2], bool)
        near = np.zeros(middle.shape[:2], np.uint8)
        near[ys, xs] = 255
        other[cv2.dilate(near, np.ones((41, 41), np.uint8)) > 0] = False
        changed = cv2.absdiff(picture, middle).max(axis=2)[other] > 40
        # Not zero: the first and last frames have only one real neighbour, so a few star
        # pixels get picked up there.
        assert changed.mean() < 0.0002, "away from trails it is still the middle frame"


def test_a_trail_in_the_middle_frame_is_not_added_twice():
    import fast_preview as fp
    with tempfile.TemporaryDirectory() as tmp:
        paths, line = _night(Path(tmp), n=9)           # the line is in the middle frame itself
        reverse = {}
        fp.fast_stack([str(p) for p in paths], link_frames=True, reverse=reverse)
        middle = cv2.imread(str(paths[4]))
        ys, xs = line[:, 0], line[:, 1]
        assert np.percentile(np.abs(reverse["picture"][ys, xs].astype(int) - middle[ys, xs]), 95) <= 10


def test_the_name_never_overwrites():
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as tmp:
        turbo = str(Path(tmp, "night_TURBO.jpg"))
        assert S._reverse_name(turbo).endswith("night_TURBO_REVERSE.jpg")
        Path(tmp, "night_TURBO_REVERSE.jpg").write_bytes(b"x")
        assert S._reverse_name(turbo).endswith("night_TURBO_REVERSE_2.jpg")


def test_saving_turbo_saves_the_reverse_beside_it():
    import qt_offscreen
    with _keep_turbo_save_dir():
        S, app, w, tmp = _window_for_done_tests()
        try:
            (tmp / "REVERSE.jpg").write_bytes(b"reverse")
            dest = Path(tempfile.mkdtemp()) / "night_TURBO.jpg"
            w._ask_turbo_save_path = lambda start, name: str(dest)
            w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
            beside = dest.with_name("night_TURBO_REVERSE.jpg")
            assert beside.read_bytes() == b"reverse" and w._fast_reverse_saved == str(beside)
        finally:
            qt_offscreen.join_qt_threads(w, app)


def test_the_box_is_a_developer_tool_and_off_by_default():
    app = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert 'QCheckBox("Make the Reverse Star Trail")' in app
    assert 'SETTINGS.value("reverse_trail_enabled", False, type=bool)' in app
    assert app.index("if _DEV_SWITCHER_ENABLED:\n            layout.addSpacing") < app.index("Make the Reverse Star Trail")
