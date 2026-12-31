"""Fast Preview (fast_preview.py): a quick one-picture star trail with single-frame lines
taken out. These tests guard the three ways it can fail where only a user would see it:

1. It is not in the frozen bundle (the worker file is simply missing on a fresh install).
2. It quietly grows a compiled helper again (a .dylib/.dll must never be needed: the plan
   rejected it because four separate bundles would each need building).
3. It stops doing its one job: take a plane line that is in ONE frame out of the stack while
   keeping the stars, on 8-bit and on 16-bit TIFF frames, through the real worker command.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def test_worker_is_in_the_bundle_list():
    src = (REPO / "build_helper.py").read_text(encoding="utf-8")
    assert "fast_preview.py" in src, "fast_preview.py must be in build_helper's add_data list"


def test_no_compiled_helper_needed():
    src = (REPO / "fast_preview.py").read_text(encoding="utf-8")
    assert "ctypes" not in src and "dylib" not in src and ".dll" not in src, \
        "Fast Preview must stay plain NumPy/OpenCV: no compiled helper to bundle"


def test_the_button_is_wired_to_the_worker():
    app = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert re.search(r'FAST_PREVIEW_SCRIPT\s*=\s*os\.path\.join\(_base,\s*"fast_preview.py"\)', app)
    assert "_run_fast_preview" in app and "FastPreviewThread" in app


def _night(folder, n=9, depth=8):
    """A tiny fake night: noisy dark sky, 60 stars drifting 1 px a frame, and a bright
    airplane line that crosses ONLY frame 4. Returns (paths, line_pixels)."""
    rng = np.random.RandomState(7)
    h, w = 1000, 1500
    stars = rng.randint(60, [h - 60, w - 200], size=(60, 2))
    scale = 257 if depth == 16 else 1
    paths = []
    line_pts = None
    for i in range(n):
        img = (rng.randint(8, 16, size=(h, w, 3)) * scale).astype(np.uint8 if depth == 8 else np.uint16)
        for y, x in stars:
            cv2.circle(img, (int(x + i), int(y)), 2, (230 * scale,) * 3, -1)
        if i == 4:
            line = np.zeros((h, w), np.uint8)
            cv2.line(line, (100, 800), (1400, 300), 255, 3)
            line_pts = np.argwhere(line > 0)
            img[line > 0] = 200 * scale
        p = folder / f"IMG_{i:04d}.tif"
        assert cv2.imwrite(str(p), img)
        paths.append(p)
    return paths, line_pts


def _check(depth):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frames_dir = td / "frames"
        frames_dir.mkdir()
        out = td / "cleaned"
        paths, line = _night(frames_dir, depth=depth)
        manifest = td / "m.txt"
        manifest.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
        r = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(manifest),
                            "--folder", str(frames_dir), "--output", str(out)],
                           capture_output=True, text=True, timeout=240)
        assert r.returncode == 0 and "FASTPREVIEW_DONE" in r.stdout, r.stdout + r.stderr
        pic = out / "STC Extras" / "STC_fast_preview.jpg"
        assert pic.exists(), "the picture was not written"
        stack = cv2.imread(str(pic)).max(2).astype(float)
        # The plane line: before it was ~200; after, the sky level (~12) must be back.
        vals = stack[line[:, 0], line[:, 1]]
        assert np.median(vals) < 60, f"the plane line is still in the stack (median {np.median(vals)})"
        # The stars must still be there: one frame-0 star centre is bright in the stack.
        rng = np.random.RandomState(7)
        stars = rng.randint(60, [1000 - 60, 1500 - 200], size=(60, 2))
        kept = sum(stack[y, x] > 150 for y, x in stars)
        assert kept >= 55, f"only {kept} of 60 stars survived"
        # Originals untouched, and no cleaned frames written.
        assert not [p for p in out.glob("*.tif")], "Fast Preview must not write cleaned frames"


def test_removes_the_line_keeps_the_stars_8bit():
    _check(8)


def test_removes_the_line_keeps_the_stars_16bit_tiff():
    _check(16)


# ── the bright double-line plane (the Borrego night, December 2026) ───────────

def test_bright_shape_finder_covers_a_saturated_double_line():
    import fast_preview as fp
    r = np.zeros((900, 1300), np.uint8)
    for off in (0, 15):                                    # two saturated rails, 15 px apart
        cv2.line(r, (400 + off, 50), (470 + off, 850), 250, 5)
    cv2.GaussianBlur(r, (0, 0), 3, dst=r)                  # the glow round them
    reg, shapes = fp.bright_regions(r)
    assert reg is not None and shapes, "a long saturated double line must be found"
    for off in (0, 15):
        assert reg[450, 435 + off] > 0, "both rails must be inside the mask"


def test_bright_shape_finder_ignores_stars_and_short_dashes():
    import fast_preview as fp
    r = np.zeros((900, 1300), np.uint8)
    for x, y in [(100, 100), (500, 400), (900, 700)]:
        cv2.circle(r, (x, y), 3, 220, -1)                  # bright stars that barely moved
    cv2.line(r, (600, 300), (630, 310), 220, 4)            # a short dash: not a plane line
    reg, shapes = fp.bright_regions(r)
    assert reg is None and not shapes, "stars and short dashes must never be masked"


def test_a_bright_double_line_in_one_frame_comes_out_of_the_stack():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fr = td / "frames"
        fr.mkdir()
        rng = np.random.RandomState(3)
        paths = []
        for i in range(7):
            img = rng.randint(8, 16, size=(1000, 1500, 3)).astype(np.uint8)
            if i == 3:
                for off in (0, 16):
                    cv2.line(img, (700 + off, 30), (760 + off, 900), (250, 250, 250), 5)
            p = fr / f"IMG_{i:04d}.tif"
            assert cv2.imwrite(str(p), img)
            paths.append(p)
        manifest = td / "m.txt"
        manifest.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
        r = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(manifest),
                            "--folder", str(fr), "--output", str(td / "out")],
                           capture_output=True, text=True, timeout=240)
        assert r.returncode == 0, r.stdout + r.stderr
        st = cv2.imread(str(td / "out" / "STC Extras" / "STC_fast_preview.jpg")).max(2)
        assert st[450, 700 + 15:700 + 20].max() < 80 and st[450, 716 + 15:716 + 20].max() < 80, \
            "the bright double line is still in the stack"


# ── the Main page: TURBO / DEEP CLEAN, and Stop ───────────────────────────────

def test_turbo_can_be_stopped_and_leaves_nothing_behind():
    import time
    sys.path.insert(0, str(REPO / "tests"))
    import qt_offscreen
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    d = Path(tempfile.mkdtemp())
    rng = np.random.RandomState(5)
    for i in range(40):
        cv2.imwrite(str(d / f"IMG_{i:04d}.jpg"), rng.randint(8, 16, size=(1000, 1500, 3)).astype(np.uint8))
    keys = ("last_input_dir", "frame_limit", "window_geometry")
    saved = {k: S.SETTINGS.value(k) for k in keys}
    w = S.MainWindow()
    try:
        assert w._run_btn.text() == "DEEP CLEAN" and w._fast_btn.text() == "TURBO"
        w._folder_input.setText(str(d))
        w._update_frame_count()
        t = time.time()
        while not w._step4_ordered and time.time() - t < 15:
            app.processEvents()
            time.sleep(0.05)
        out = d / "cleaned"
        w._output_input.setText(str(out))
        asked = []
        w._ask_turbo_save_path = lambda start, name: asked.append(1) or ""
        w._fast_btn.click()
        assert w._fast_btn.text() == "Revving up", w._fast_btn.text()
        assert not w._mask_btn.isEnabled()      # no editing the mask mid-run
        assert not w._run_btn.isEnabled(), "DEEP CLEAN must be off while TURBO runs"
        w._fast_btn.click()                                   # Stop
        assert w._fast_btn.text() == "TURBO" and w._fast_btn.isEnabled() and w._run_btn.isEnabled()
        assert w._mask_btn.isEnabled()
        assert "stopped" in w._error_label.text().lower()
        assert not w._fast_thread.isRunning()
        assert not list(out.rglob("STC_fast_preview*.jpg")), "stopping must save nothing"
        assert not asked, "Save As must never open before the picture exists"
        assert w._fast_tmp_dir is None, "the temporary picture folder must be cleaned up"
    finally:
        qt_offscreen.join_qt_threads(w, app)
        for k, v in saved.items():
            if v is None:
                S.SETTINGS.remove(k)
            else:
                S.SETTINGS.setValue(k, v)


def test_save_as_writes_exactly_the_chosen_file_and_nothing_else():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fr = td / "frames"
        fr.mkdir()
        paths, _line = _night(fr)
        manifest = td / "m.txt"
        manifest.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
        target = td / "pictures" / "night_TURBO.jpg"
        r = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(manifest),
                            "--folder", str(fr), "--output", str(td / "cleaned"),
                            "--save-as", str(target)], capture_output=True, text=True, timeout=240)
        assert r.returncode == 0 and f"FASTPREVIEW_DONE {target}" in r.stdout, r.stdout + r.stderr
        assert [p.name for p in target.parent.iterdir()] == ["night_TURBO.jpg"], "only the chosen file"
        assert not (td / "cleaned").exists(), "nothing is created in the output folder"


def test_show_in_finder_selects_the_file_not_just_the_folder():
    import star_trail_cleanr as S
    calls = []
    real_run, real_platform = S.subprocess.run, S.sys.platform
    S.subprocess.run = lambda cmd, **k: calls.append(cmd)
    try:
        S.sys.platform = "darwin"
        assert S._reveal_file_in_file_manager("/pics/n_TURBO.jpg") is True
        assert calls[-1] == ["open", "-R", "/pics/n_TURBO.jpg"], calls
        S.sys.platform = "win32"
        S._reveal_file_in_file_manager("/pics/n_TURBO.jpg")
        assert calls[-1][0] == "explorer" and calls[-1][1] == "/select,", calls
    finally:
        S.subprocess.run, S.sys.platform = real_run, real_platform


def _window_for_done_tests():
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = S.MainWindow()
    w._fast_btn.setEnabled(False)
    w._fast_manifest = ""
    night = Path(tempfile.mkdtemp()) / "night"
    night.mkdir()
    w._fast_folder = str(night)
    w._fast_output = str(night / "cleaned")
    w._output_input.setText(w._fast_output)
    tmp = Path(tempfile.mkdtemp(prefix="stc_turbo_"))
    (tmp / "TURBO.jpg").write_bytes(b"jpegdata")
    w._fast_tmp_dir = str(tmp)
    w._opened = []
    w._open_turbo_results = lambda picture, reverse: w._opened.append((picture, reverse))
    return S, app, w, tmp


class _keep_turbo_save_dir:
    """Kept for the tests that use it: TURBO no longer remembers a save folder."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def test_the_pictures_go_in_the_cleaned_folder_with_the_date():
    import datetime
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        (tmp / "REVERSE.jpg").write_bytes(b"reverse")
        day = datetime.date.today().isoformat()
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        cleaned = Path(w._fast_output)
        names = sorted(p.name for p in cleaned.iterdir())
        assert names == [f"_TURBO_REMOVED_night_{day}.jpg", f"_TURBO_night_{day}.jpg"], names
        assert w._opened == [(str(cleaned / names[1]), str(cleaned / names[0]))]
        assert w._setup_open_btn.isEnabled(), "Open Cleaned Folder lights up"
        assert not tmp.exists(), "the temporary folder must be gone"
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_a_second_run_the_same_day_overwrites_nothing():
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as td:
        first = S._turbo_names(td, "/x/night/", "2026-12-26")
        Path(first[1]).write_bytes(b"x")                      # even if only one of the pair is there
        second = S._turbo_names(td, "/x/night", "2026-12-26")
        assert [Path(p).name for p in second] == ["_TURBO_night_2026-12-26_2.jpg",
                                                  "_TURBO_REMOVED_night_2026-12-26_2.jpg"], second


def test_no_photo_reader_takes_a_turbo_picture_for_a_frame():
    import star_trail_cleanr as S
    from modules import frame_list as F
    ours = ["n_TURBO_2026-12-26.jpg", "n_TURBO_REMOVED_2026-12-26.jpg", "n_TURBO_2026-12-26_2.jpg",
            "n_TURBO.jpg", "n_TURBO_REVERSE_2.JPG",
            "_TURBO_n_2026-12-30.jpg", "_TURBO_REMOVED_n_2026-12-30_2.jpg", "_TURBO_n_2026-12-30_REMOVED.jpg"]
    theirs = ["turbo_0001.jpg", "IMG_1.jpg", "CAR_TURBO_1234.jpg", "RACE_TURBO_2025.jpg", "my_turbo_night.jpg", "n_TURBO_2026-12-26.tif"]
    assert not any(F.is_image_name(n) for n in ours), ours
    assert all(F.is_image_name(n) for n in theirs), theirs
    with tempfile.TemporaryDirectory() as td:
        for n in ours:
            Path(td, n).write_bytes(b"x")
        assert F.gather_frames(td) == [] and F.ordered_frame_list(td) == []
        assert not S.folder_has_image_frames(td), "a TURBO-only cleaned folder has no frames"
        Path(td, "IMG_1.jpg").write_bytes(b"x")
        assert [Path(p).name for p in F.ordered_frame_list(td)] == ["IMG_1.jpg"]


def test_a_removed_trails_picture_that_cannot_be_saved_is_offered_another_place():
    import qt_offscreen
    from PySide6.QtWidgets import QMessageBox
    S, app, w, tmp = _window_for_done_tests()
    real, publish = QMessageBox.warning, S._publish_file
    QMessageBox.warning = staticmethod(lambda *a: None)
    try:
        (tmp / "REVERSE.jpg").write_bytes(b"removed")
        other = Path(tempfile.mkdtemp()) / "elsewhere.jpg"
        w._ask_turbo_save_path = lambda start, name: str(other)

        def fail_once(src, dest):
            if "_REMOVED_" in str(dest):
                raise OSError("drive full")
            publish(src, dest)
        S._publish_file = fail_once
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        assert other.read_bytes() == b"removed" and w._opened[0][1] == str(other)
    finally:
        QMessageBox.warning, S._publish_file = real, publish
        qt_offscreen.join_qt_threads(w, app)


def test_the_star_trail_opens_last_so_it_is_on_top():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    block = src[src.index("def _open_turbo_results"):src.index("def _on_fast_failed")]
    assert block.index("_open_folder_in_file_manager") < block.index("show(reverse)") < block.index("show(picture)")
    assert "singleShot(700" in block and "singleShot(1500" in block


def _failed_run_body():
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        w._on_fast_failed("something broke")
        assert not tmp.exists(), "a failed run must remove its temporary picture folder"
        assert "did not finish" in w._error_label.text()
    finally:
        qt_offscreen.join_qt_threads(w, app)


def _move_failure_body():
    import qt_offscreen
    from PySide6.QtWidgets import QMessageBox
    S, app, w, tmp = _window_for_done_tests()
    real = QMessageBox.warning
    shown = []
    QMessageBox.warning = staticmethod(lambda parent, title, text: shown.append(title))
    try:
        blocker = Path(tempfile.mkdtemp()) / "afile"
        blocker.write_text("in the way")
        w._fast_output = str(blocker / "sub")                 # the cleaned folder cannot be made
        good = Path(tempfile.mkdtemp()) / "night_TURBO.jpg"
        w._ask_turbo_save_path = lambda start, name: str(good)
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        assert len(shown) == 1, "one warning for the place that failed"
        assert good.read_bytes() == b"jpegdata", "the picture must survive and save elsewhere"
    finally:
        QMessageBox.warning = real
        qt_offscreen.join_qt_threads(w, app)


def test_a_failed_turbo_run_removes_its_temporary_folder():
    with _keep_turbo_save_dir():
        _failed_run_body()


def test_a_cleaned_folder_that_cannot_be_written_keeps_the_picture():
    with _keep_turbo_save_dir():
        _move_failure_body()


def test_turbo_waits_while_step4_is_still_reading_the_folder():
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as tmp:
        class Txt:
            def __init__(self, v): self.v = v
            def text(self): return self.v

        class Label:
            def setText(self, v): self.msg = v

        class Fake:
            _fast_thread = None
            _error_label = Label()
            _folder_input = Txt(tmp)
            _output_input = Txt("")
            _step4_folder = tmp
            _step4_loading = True

            def _step4_selection(self):
                raise AssertionError("must not look at the folder while Step 4 is still loading")
        f = Fake()
        S.MainWindow._run_fast_preview(f)
        assert "still reading" in f._error_label.msg.lower()


def test_a_failed_copy_never_damages_the_file_already_at_the_destination():
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "TURBO.jpg")
        src.write_bytes(b"new picture")
        dest = Path(tmp, "out", "night_TURBO.jpg")
        dest.parent.mkdir()
        dest.write_bytes(b"the old one")
        real = S.shutil.copyfile if hasattr(S, "shutil") else None
        import shutil

        def half_copy(a, b, **k):
            Path(b).write_bytes(b"new pic")           # the copy stops partway
            raise OSError(28, "No space left on device")
        real_copy, shutil.copyfile = shutil.copyfile, half_copy
        try:
            try:
                S._publish_file(str(src), str(dest))
            except OSError:
                pass
            else:
                raise AssertionError("a failed copy must raise")
        finally:
            shutil.copyfile = real_copy
        assert dest.read_bytes() == b"the old one", "the existing file must be untouched"
        assert [p.name for p in dest.parent.iterdir()] == ["night_TURBO.jpg"], "no half-copy left behind"
        S._publish_file(str(src), str(dest))
        assert dest.read_bytes() == b"new picture"
        try:
            S._publish_file(str(src), str(dest.parent))
        except IsADirectoryError:
            pass
        else:
            raise AssertionError("a folder is not a place to save a picture")


def test_the_still_reading_flag_clears_only_for_the_current_folder_load():
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        w._step4_token, w._step4_folder, w._step4_loading = 5, "/x", True
        w._on_step4_frames_ready("/x", [], 4)          # an older load answering late
        assert w._step4_loading is True
        w._on_step4_frames_ready("/other", [], 5)      # right token, wrong folder
        assert w._step4_loading is True
        w._on_step4_frames_ready("/x", [], 5)
        assert w._step4_loading is False
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_a_star_sized_dash_is_left_on_a_noisy_photo():
    import fast_preview as fp
    star_sized, dash = [0, 0, 36, 0, 4], [0, 0, 66, 0, 4]     # 30 and 60 px pieces
    assert fp.longer_than_stars([star_sized, dash], 30.0) == [dash]
    # Stars too short to matter, or not measurable: nothing is held back.
    assert fp.longer_than_stars([star_sized, dash], 8.0) == [star_sized, dash]
    assert fp.longer_than_stars([star_sized, dash], None) == [star_sized, dash]


def test_a_long_dashed_line_survives_a_sky_full_of_moving_stars():
    import cv2
    import numpy as np
    import fast_preview as fp
    rng = np.random.default_rng(1)

    def sky(shift):
        im = np.zeros((600, 900), np.uint8) + 20
        r = np.random.default_rng(2)
        for x, y in zip(r.integers(20, 870, 2500), r.integers(20, 580, 2500)):
            cv2.circle(im, (int(x) + shift, int(y)), 2, 120, -1)
        return im
    before, here, after = sky(0), sky(6), sky(12)
    for x in range(60, 840, 30):
        cv2.line(here, (x, 300), (x + 20, 300), 90, 3)
    a, b, d = [cv2.GaussianBlur(f, (3, 3), 0) for f in (before, here, after)]
    line = np.array([60., 300., 840., 300.])
    log = []
    assert fp.verify(a, b, d, 2, np.zeros_like(a), [line], [], log), log
    was, fp.LONG_LINE = fp.LONG_LINE, 10 ** 9
    try:                                            # without the exemption the stars veto it
        log = []
        assert not fp.verify(a, b, d, 2, np.zeros_like(a), [line], [], log)
        assert log[0][0] == 'too much movement around it', log
    finally:
        fp.LONG_LINE = was


def test_a_wide_bundle_of_lines_on_a_quiet_night_is_caught_and_followed():
    """A plane can leave several lines side by side (Jeff Fishman's night): each sits where the
    next one expects empty sky, and the bundle carries on past a tree."""
    import cv2
    import numpy as np
    import fast_preview as fp
    sky = np.full((600, 1400), 30, np.uint8)
    here = sky.copy()
    for y, level in ((291, 75), (297, 55), (303, 62)):
        cv2.line(here, (100, y), (700, y), level, 4)
        cv2.line(here, (940, y), (1300, y), level, 4)        # beyond a 240 px obstacle
    a, b, d = [cv2.GaussianBlur(f, (3, 3), 0) for f in (sky, here, sky)]
    tracks = fp.verify(a, b, d, 2, np.zeros_like(a), [np.array([100., 297., 700., 297.])], [])
    assert tracks and tracks[0][4] >= fp.WALK_WIDE, tracks
    onward = fp.walk(tracks, cv2.subtract(b, a), 2)
    assert max(max(s[0], s[2]) for s in onward) > 1200, onward
    assert min(s[4] for s in onward) >= fp.WALK_WIDE


def test_the_button_says_revving_up_before_it_counts():
    """Opening raw photos takes seconds before the first one is finished. The button must say so,
    with a moving mark, for at least FAST_READY_SECONDS, and then show the count."""
    import time
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        w._fast_count = (0, 40)
        w._fast_ready_until = time.monotonic() + 60
        w._fast_btn.setText("Revving up")
        w._start_fast_spin()
        assert w._fast_spin.isActive() and not w._fast_btn.icon().isNull()
        w._on_fast_progress(5, 40)                       # inside the minimum time: message stays
        assert w._fast_btn.text() == "Revving up"
        w._fast_ready_until = 0
        w._show_fast_status()
        assert w._fast_btn.text() == "Full throttle! 5 of 40"
        assert not w._fast_spin.isActive() and w._fast_btn.icon().isNull()
        w._start_fast_spin()
        w._fast_finish_ui()                              # stopped or failed while getting ready
        assert not w._fast_spin.isActive() and w._fast_btn.icon().isNull()
        w._show_fast_status()                            # a late timer does nothing
        assert w._fast_btn.text() == "TURBO"
    finally:
        qt_offscreen.join_qt_threads(w, app)
