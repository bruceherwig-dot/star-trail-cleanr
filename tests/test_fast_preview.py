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
        assert w._run_btn.text() == "DEEP CLEAN" and w._fast_btn.text() == "TURBO!"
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
        assert w._fast_btn.text().startswith("Stop"), w._fast_btn.text()
        assert not w._run_btn.isEnabled(), "DEEP CLEAN must be off while TURBO runs"
        w._fast_btn.click()                                   # Stop
        assert w._fast_btn.text() == "TURBO!" and w._fast_btn.isEnabled() and w._run_btn.isEnabled()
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


def test_the_save_place_may_not_be_the_photo_or_cleaned_folder():
    import star_trail_cleanr as S
    photos, cleaned, other = "/data/night", "/data/night/cleaned", "/data/pictures"
    problem = S.MainWindow._turbo_save_problem
    assert problem(photos + "/x_TURBO.jpg", photos, cleaned)
    assert problem(cleaned + "/x_TURBO.jpg", photos, cleaned)
    assert not problem(other + "/x_TURBO.jpg", photos, cleaned)
    assert not problem("/data/x_TURBO.jpg", photos, cleaned), "the folder holding the night is fine"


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
    w._fast_folder = "/data/night"
    w._fast_output = "/data/night/cleaned"
    tmp = Path(tempfile.mkdtemp(prefix="stc_turbo_"))
    (tmp / "TURBO.jpg").write_bytes(b"jpegdata")
    w._fast_tmp_dir = str(tmp)
    w._show_fast_done_dialog = lambda dest, secs: setattr(w, "_shown", dest)
    return S, app, w, tmp


class _keep_turbo_save_dir:
    """These tests save into temporary folders; without this the app would REMEMBER one of them
    as Bruce's TURBO save folder and open its Save As window there (2026-12-23)."""
    def __enter__(self):
        import star_trail_cleanr as S
        self.S, self.old = S, S.SETTINGS.value("turbo_save_dir")
        return self

    def __exit__(self, *exc):
        if self.old is None:
            self.S.SETTINGS.remove("turbo_save_dir")
        else:
            self.S.SETTINGS.setValue("turbo_save_dir", self.old)


def _save_as_moves_body():
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        dest = Path(tempfile.mkdtemp()) / "night_TURBO.jpg"
        w._ask_turbo_save_path = lambda start, name: str(dest)
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        assert dest.read_bytes() == b"jpegdata" and w._shown == str(dest)
        assert not tmp.exists(), "the temporary folder must be gone"
    finally:
        qt_offscreen.join_qt_threads(w, app)


def _cancelling_body():
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        answers = iter([False, True])                         # first "Save It", then "Discard"
        dest = Path(tempfile.mkdtemp()) / "night_TURBO.jpg"
        asks = []

        def ask(start, name):
            asks.append(1)
            return "" if len(asks) == 1 else str(dest)        # cancel once, then choose a place
        w._ask_turbo_save_path = ask
        w._confirm_discard_turbo = lambda: next(answers)
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        assert len(asks) == 2 and dest.exists(), "choosing 'Save It' must ask again, then save"
        S2, app2, w2, tmp2 = _window_for_done_tests()
        try:
            w2._ask_turbo_save_path = lambda start, name: ""
            w2._confirm_discard_turbo = lambda: True
            w2._on_fast_done(str(tmp2 / "TURBO.jpg"), "5")
            assert not tmp2.exists() and "discarded" in w2._error_label.text().lower()
        finally:
            qt_offscreen.join_qt_threads(w2, app2)
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_save_as_opens_only_after_the_picture_exists_and_moves_it():
    with _keep_turbo_save_dir():
        _save_as_moves_body()


def test_cancelling_save_as_asks_before_discarding():
    with _keep_turbo_save_dir():
        _cancelling_body()


def test_save_as_starts_on_the_desktop_unless_a_folder_is_remembered():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    block = src[src.index("def _choose_turbo_save_path"):src.index("def _run_fast_preview")]
    assert 'os.path.expanduser("~/Desktop")' in block.split("while True")[0], "the Desktop is the first choice"


def test_the_saved_picture_opens_by_itself_after_the_ready_panel_shows():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    block = src[src.index("def _show_fast_done_dialog"):src.index("def _on_fast_failed")]
    shown = block.index("dlg.show()")
    opened = block.index("QTimer.singleShot(400")
    assert opened > shown and "QUrl.fromLocalFile(path)" in block[opened:], \
        "the picture must open after the panel shows, so it lands on top"


def test_the_ready_panel_says_how_many_frames_went_in():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    block = src[src.index("def _show_fast_done_dialog"):src.index("def _on_fast_failed")]
    assert 'getattr(self, "_fast_total"' in block and "frame{'s' if _n != 1 else ''}" in block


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
        good = Path(tempfile.mkdtemp()) / "night_TURBO.jpg"
        picks = iter([str(blocker / "sub" / "night_TURBO.jpg"), str(good)])   # first one cannot work
        w._ask_turbo_save_path = lambda start, name: next(picks)
        w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
        assert len(shown) == 1, "one warning for the place that failed"
        assert good.read_bytes() == b"jpegdata", "the picture must survive a failed move and save on the retry"
    finally:
        QMessageBox.warning = real
        qt_offscreen.join_qt_threads(w, app)


def test_a_failed_turbo_run_removes_its_temporary_folder():
    with _keep_turbo_save_dir():
        _failed_run_body()


def test_a_failed_move_in_save_as_keeps_the_picture_and_asks_again():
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
