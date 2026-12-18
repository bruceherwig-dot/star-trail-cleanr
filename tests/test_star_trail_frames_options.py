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
    assert '"--save-accumulation"' in src
    assert "self._saveframes_chk.toggled.connect(self._frames_kinds_w.setVisible)" in src


def test_a_folder_that_holds_the_persons_own_photos_can_never_be_a_save_folder():
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        cleaned, originals = root / "cleaned", root / "originals"
        cleaned.mkdir()
        originals.mkdir()
        _make_frames(cleaned)
        _make_frames(originals)
        before = sorted(p.name for p in originals.iterdir())
        for bad in (originals, cleaned):
            try:
                M.make_star_trail(str(cleaned), str(root / "t.jpg"), save_frames_dir=str(bad),
                                  overwrite_frames=True, protect_dirs=[str(originals)])
                raise AssertionError("must refuse a folder of the person's own photos")
            except SystemExit as e:
                assert "FRAMES_FOLDER_PROTECTED" in str(e)
        try:
            M.make_star_trail(str(cleaned), str(root / "t.jpg"), save_accumulation_dir=str(originals),
                              overwrite_frames=True, protect_dirs=[str(originals)])
            raise AssertionError("the growing-trail folder is guarded too")
        except SystemExit as e:
            assert "FRAMES_FOLDER_PROTECTED" in str(e)
        assert sorted(p.name for p in originals.iterdir()) == before, "originals untouched"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_old_frames_left_in_a_replaced_folder_do_not_leak_into_the_new_star_trail():
    import cv2
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, dest = root / "cleaned", root / "saved"
        src.mkdir()
        dest.mkdir()
        _make_frames(src)
        # an old, very bright frame from an earlier run, with a name the new run never writes
        cv2.imwrite(str(dest / "zz_old.jpg"), np.full((120, 200, 3), 250, np.uint8))
        M.make_star_trail(str(src), str(root / "t.jpg"), save_frames_dir=str(dest),
                          overwrite_frames=True)
        t = cv2.imread(str(root / "t.jpg"))
        assert t.mean() < 150, "the old bright frame must not be stacked into the new trail"
        assert (dest / "zz_old.jpg").exists(), "and it is not deleted either"
        assert not list(root.glob("**/stack_scratch_*")), "the helper folder is removed"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_frames_that_cannot_be_saved_are_reported_not_hidden():
    import make_share_clip as M
    try:
        M._report_saved(0, 10, "frames")
        raise AssertionError("saving none must stop the run with a plain message")
    except SystemExit as e:
        assert "FRAMES_NOT_SAVED" in str(e)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        M._report_saved(7, 10, "frames")
        M._report_saved(10, 10, "frames")
    assert buf.getvalue().count("FRAMES_PARTIAL: only 7 of 10 frames") == 1


def test_an_unreadable_first_frame_does_not_crash_gap_fill_with_a_mask():
    import cv2
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, out = root / "cleaned", root / "out"
        src.mkdir()
        _make_frames(src, n=6)
        (src / "f_00.jpg").write_bytes(b"not a picture")
        cv2.imwrite(str(root / "mask.png"), np.full((120, 200), 255, np.uint8))
        M.make_gapfilled_frames(str(src), str(out), str(root / "mask.png"))
        assert len(list(out.glob("*.jpg"))) >= 5
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_gap_fill_scratch_has_a_unique_name_and_growing_trail_alone_makes_none():
    src = _text("make_share_clip.py")
    assert 'prefix="gapfill_scratch_"' in src, "unique scratch folder, never a fixed name"
    assert '"gapfill_scratch")' not in src, "no fixed-name folder is deleted"
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        s = root / "cleaned"
        s.mkdir()
        _make_frames(s, n=6)
        M.make_star_trail(str(s), str(root / "t.jpg"), save_accumulation_dir=str(root / "acc"))
        assert not list(root.glob("**/gapfill_scratch*")) and not list(root.glob("**/stack_scratch_*"))
        assert len(list((root / "acc").glob("*.jpg"))) == 6
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_progress_plan_gives_each_part_of_a_save_its_own_phase():
    src = _text("star_trail_cleanr.py")
    assert '_before.append(("accum"' in src and '_set_phase_frac("accum", frac)' in src
    assert "_before.append((\"save\"" in src
    assert '"--protect"' in src and "holds your own photos" in src
    assert "frames_partial:" in src


def test_save_frames_always_saves_every_frame_and_only_growing_trail_is_an_option():
    """Bruce, 2026-12-17: saving frames to a folder means every frame; no box for that. The
    growing trail is the one choice under it, and it starts unticked."""
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    d = Path(tempfile.mkdtemp())
    c = d / "cleaned"
    c.mkdir()
    for i in range(30):
        img = np.full((40, 60, 3), 30, np.uint8)
        cv2.imwrite(str(d / f"IMG_{i}.jpg"), img)
        cv2.imwrite(str(c / f"IMG_{i}.jpg"), img)
    p = S.StarTrailPanel(str(c), "", original_folder=str(d))
    assert not hasattr(p, "_each_chk"), "there is no Save each photo box"
    assert not p._accum_chk.isChecked() and not p._each_on()
    p._saveframes_chk.setChecked(True)
    assert p._each_on() and not p._accum_chk.isChecked()
    p._saveframes_chk.setChecked(False)
    assert not p._each_on()


def test_saved_frames_and_growing_trail_follow_the_frame_range():
    """Bruce, 2026-12-17: 'Using 132 of 446 frames' must save 132, not all 446, and the star
    trail must come out the same as without saving (the range is cut once, not twice)."""
    import shutil
    import cv2
    import numpy as np
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src = root / "cleaned"
        src.mkdir()
        for i in range(40):
            img = np.full((20, 90, 3), 10, np.uint8)
            img[10, 2 + 2 * i] = (250, 250, 250)
            cv2.imwrite(str(src / f"f_{i:02d}.png"), img)
        saved, acc = root / "saved", root / "acc"
        M.make_star_trail(str(src), str(root / "a.png"), out_format="tif8", trim_start=2, trim_end=10,
                          save_frames_dir=str(saved), save_accumulation_dir=str(acc))
        assert len(list(saved.glob("*.png"))) == 28, "40 frames, 2 cut from the start, 10 from the end"
        assert sorted(p.name for p in saved.glob("*.png"))[0] == "f_02.png"
        assert len(list(acc.glob("*.png"))) == 28
        M.make_star_trail(str(src), str(root / "b.png"), out_format="tif8", trim_start=2, trim_end=10)
        a = cv2.imread(str(root / "a.tif")) if (root / "a.tif").exists() else cv2.imread(str(root / "a.png"))
        b = cv2.imread(str(root / "b.tif")) if (root / "b.tif").exists() else cv2.imread(str(root / "b.png"))
        assert a is not None and b is not None and (a == b).all(), "saving must not change the trail"
        plain = root / "all"
        M.make_star_trail(str(src), str(root / "c.png"), out_format="tif8", save_frames_dir=str(plain))
        assert len(list(plain.glob("*.png"))) == 40, "no range set: every frame, as before"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_saved_frames_carry_the_look_so_a_plain_lighten_stack_gives_the_trail():
    """Bruce, 2026-12-17: the saved frames are for another program (After Effects, StarStaX), so
    each one must have Comet / Fading Ends / Brightness built in. A lighten-max of the saved
    frames must equal the app's own stack of the same frames."""
    import os
    import shutil
    import cv2
    import numpy as np
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src = root / "cleaned"
        src.mkdir()
        for i in range(30):
            img = np.full((20, 90, 3), 10, np.uint8)
            img[10, 2 + 2 * i] = (250, 250, 250)
            img[5, 80 - 2 * i] = (180, 200, 250)
            cv2.imwrite(str(src / f"f_{i:02d}.png"), img)
        names = sorted(p.name for p in src.glob("*.png"))

        def lighten(folder):
            acc = None
            for n in sorted(os.listdir(folder)):
                im = cv2.imread(str(Path(folder) / n)).astype(int)
                acc = im if acc is None else np.maximum(acc, im)
            return acc

        out = root / "comet"
        M.bake_frames(str(src), names, str(out), comet_tail=0.5)
        ref = M._comet_stack_fullres(str(src), names, 15).astype(int)
        assert np.abs(lighten(out) - ref).max() <= 2, "comet: saved frames stack to the comet trail"
        assert cv2.imread(str(out / "f_00.png")).max() < 100, "the oldest frame is dimmed"
        assert cv2.imread(str(out / "f_29.png")).max() == 250, "the newest frame is untouched"

        out = root / "taper"
        M.bake_frames(str(src), names, str(out), taper=0.2)
        ref = M._taper_stack_fullres(str(src), names, 0.2).astype(int)
        assert np.abs(lighten(out) - ref).max() <= 2, "fading ends: saved frames stack to the trail"

        out = root / "bright"
        M.bake_frames(str(src), names, str(out), brightness_stops=1.0)
        plain = lighten(src)
        assert (lighten(out) >= plain).all() and (lighten(out) > plain).any(), "brightness is built in"

        # through the full save path, with a range, Gap Fill off
        sv = root / "saved"
        M.make_star_trail(str(src), str(root / "t.png"), out_format="tif8", comet_tail=0.5,
                          trim_start=0, trim_end=0, save_frames_dir=str(sv))
        assert len(list(sv.glob("*.png"))) == 30
        assert cv2.imread(str(sv / "f_00.png")).max() < 100, "saved through the app: comet is in the frame"
        plainsv = root / "plainsaved"
        M.make_star_trail(str(src), str(root / "u.png"), out_format="tif8", save_frames_dir=str(plainsv))
        assert (cv2.imread(str(plainsv / "f_00.png")) == cv2.imread(str(src / "f_00.png"))).all(), \
            "no look picked: the saved frames are plain copies"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_warning_is_due_only_when_saved_frames_would_be_plain_copies():
    """Bruce, 2026-12-17: Normal style, nothing changed, no growing trail, Save frames ticked:
    the folder would only hold duplicates, so the app warns first."""
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    d = Path(tempfile.mkdtemp())
    c = d / "cleaned"
    c.mkdir()
    for i in range(30):
        img = np.full((40, 60, 3), 30, np.uint8)
        cv2.imwrite(str(d / f"IMG_{i}.jpg"), img)
        cv2.imwrite(str(c / f"IMG_{i}.jpg"), img)
    p = S.StarTrailPanel(str(c), "", original_folder=str(d))
    assert not p._saved_frames_would_be_plain_copies(), "Save frames is not ticked"
    p._saveframes_chk.setChecked(True)
    assert p._saved_frames_would_be_plain_copies(), "Normal and nothing changed: duplicates"
    p._accum_chk.setChecked(True)
    assert not p._saved_frames_would_be_plain_copies(), "Growing trail is the point then"
    p._accum_chk.setChecked(False)
    p._gapfill_chk.setChecked(True)
    assert not p._saved_frames_would_be_plain_copies(), "Gap Fill changes the frames"
    p._gapfill_chk.setChecked(False)
    p._mode_comet.setChecked(True)
    assert not p._saved_frames_would_be_plain_copies(), "Comet Mode is built into the frames"
    p._mode_normal.setChecked(True)
    p._bright_sl.setValue(5)
    assert not p._saved_frames_would_be_plain_copies(), "Brightness is built into the frames"
