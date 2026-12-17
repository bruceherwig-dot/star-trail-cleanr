"""Star Trail tab: Gap Fill and Save frames to a folder (2026-12-17).

Two INDEPENDENT options. Gap Fill builds the star trail from gap-filled copies of the frames;
Save frames saves the frames into a folder (gap-filled when Gap Fill is on, else plain copies).
The folder row shows only when Save frames is ticked and defaults to a folder inside the
cleaned folder. The Main page no longer has the Gap Fill / Remove hot pixels boxes. Offline.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def _text(name):
    return (REPO / name).read_text(encoding="utf-8")


def _make_frames(folder, n=10, h=120, w=200):
    import cv2
    rng = np.random.RandomState(1)
    pts = np.c_[rng.randint(20, w - 60, 25), rng.randint(15, h - 15, 25)]
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        g = 60 + rng.randn(h, w).astype(np.float32) * 2
        for (x, y) in pts:
            g += 130 * np.exp(-(((xx - (x + 5 * i)) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2)))
        g = np.clip(g, 0, 255).astype(np.uint8)
        cv2.imwrite(str(Path(folder) / f"f_{i:02d}.jpg"), np.dstack([g, g, g]))


def test_save_frames_alone_copies_and_never_overwrites_by_surprise():
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, dest = root / "cleaned", root / "cleaned" / "star_trail_frames"
        src.mkdir()
        _make_frames(src)
        M.make_star_trail(str(src), str(root / "t.jpg"), save_frames_dir=str(dest))
        assert len(list(dest.glob("*.jpg"))) == 10, "every frame saved, no test-shot skip"
        assert (root / "t.jpg").exists()
        try:
            M.make_star_trail(str(src), str(root / "t2.jpg"), save_frames_dir=str(dest))
            raise AssertionError("a folder that holds frames must be refused")
        except SystemExit as e:
            assert "FRAMES_FOLDER_NOT_EMPTY" in str(e)
        M.make_star_trail(str(src), str(root / "t3.jpg"), save_frames_dir=str(dest),
                          overwrite_frames=True)
        try:
            M.make_star_trail(str(src), str(root / "t4.jpg"), save_frames_dir=str(src))
            raise AssertionError("the frames' own folder is refused")
        except SystemExit:
            pass
        assert not list(src.glob("*star_trail_frames*.jpg")), "subfolder is not read as frames"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_gap_fill_alone_uses_a_scratch_folder_and_removes_it():
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src = root / "cleaned"
        src.mkdir()
        _make_frames(src)
        M.make_star_trail(str(src), str(root / "g.jpg"), gap_fill=True)
        assert (root / "g.jpg").exists()
        assert not (src / "gapfill_scratch").exists(), "scratch folder is removed afterwards"
        assert len(list(src.glob("*.jpg"))) == 10, "the cleaned frames are untouched"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_gap_fill_with_save_frames_saves_gap_filled_frames():
    import cv2
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, dest = root / "cleaned", root / "out"
        src.mkdir()
        _make_frames(src)
        M.make_star_trail(str(src), str(root / "g.jpg"), gap_fill=True, save_frames_dir=str(dest))
        a = cv2.imread(str(src / "f_03.jpg")).astype(int)
        b = cv2.imread(str(dest / "f_03.jpg")).astype(int)
        assert (b - a).max() > 20 and (b - a).mean() > 0.1, "the saved frame has the gaps filled in"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_tab_wiring_and_the_main_page_boxes_are_gone():
    src = _text("star_trail_cleanr.py")
    assert '"Gap Fill *"' in src
    assert '"Save frames to a folder"' in src
    assert 'self._frames_row_w.setVisible(False)' in src
    assert 'self._saveframes_chk.toggled.connect(self._frames_row_w.setVisible)' in src
    assert '"star_trail_frames"' in src, "default folder inside the cleaned folder"
    assert 'args.append("--gap-fill")' in src and '"--save-frames"' in src
    assert 'Open Frames Folder' in src
    assert 'Gap Fill (takes longer to render)' not in src, "the Main page box is gone"
    assert 'Remove hot pixels (takes longer to render)' not in src
    assert "gap_fill=self._gapfill_chk.isChecked()" not in src


def test_growing_trail_saves_one_stacked_picture_per_frame():
    import cv2
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, acc = root / "cleaned", root / "out" / "accumulation"
        src.mkdir()
        _make_frames(src, n=6)
        M.make_star_trail(str(src), str(root / "t.jpg"), save_accumulation_dir=str(acc))
        got = sorted(p.name for p in acc.glob("*.jpg"))
        assert len(got) == 6 and got[0] == "f_00.jpg", got
        first = cv2.imread(str(acc / "f_00.jpg")).astype(int)
        last = cv2.imread(str(acc / "f_05.jpg")).astype(int)
        assert (last >= first - 12).all() and last.sum() > first.sum(), "each picture adds to the last"
        try:
            M.make_star_trail(str(src), str(root / "t2.jpg"), save_accumulation_dir=str(acc))
            raise AssertionError("a growing-trail folder that holds pictures must be refused")
        except SystemExit as e:
            assert "FRAMES_FOLDER_NOT_EMPTY" in str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_growing_trail_checkbox_is_wired():
    src = _text("star_trail_cleanr.py")
    assert 'QCheckBox("Growing trail (image sequence for a time-lapse)")' in src
    assert '"--save-accumulation"' in src and 'QCheckBox("Each frame")' in src
    assert "self._saveframes_chk.toggled.connect(self._frames_kinds_w.setVisible)" in src
