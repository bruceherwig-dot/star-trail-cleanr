"""No error fails without a message on screen (Bruce, 2026-12-30)."""
import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _app():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    return S


def _photos(folder, n=4):
    import cv2
    import numpy as np
    for i in range(n):
        cv2.imwrite(os.path.join(folder, f"IMG_{i:03d}.jpg"),
                    np.full((120, 160, 3), 40 + i, np.uint8))


def _bad_mask(folder):
    from modules.workspace import WORKSPACE_NAME
    ws = os.path.join(folder, WORKSPACE_NAME)
    os.makedirs(ws, exist_ok=True)
    path = os.path.join(ws, "foreground_mask.png")
    open(path, "wb").write(b"not a picture")
    return path


@contextlib.contextmanager
def _quiet(S):
    """Catch the app's pop-ups and keep test failures out of the real error log."""
    said, real = [], (S._warn_user, S._log_app_error)
    S._warn_user = lambda title, text: said.append(f"{title}: {text}")
    S._log_app_error = lambda *a, **k: None
    try:
        yield said
    finally:
        S._warn_user, S._log_app_error = real


def _raises(fn, words):
    try:
        fn()
    except ValueError as e:
        assert words in str(e), str(e)
        return
    raise AssertionError("nothing was raised")


def test_turbo_stops_on_a_mask_it_cannot_read():
    import fast_preview
    with tempfile.TemporaryDirectory() as d:
        mask = _bad_mask(d)
        _raises(lambda: fast_preview.ground(mask, (120, 160)), "mask couldn't be read")


def test_star_trail_stops_on_a_mask_it_cannot_read():
    import make_share_clip
    with tempfile.TemporaryDirectory() as d:
        _photos(d)
        _bad_mask(d)
        _raises(lambda: make_share_clip.make_star_trail(d), "mask couldn't be read")
        assert not [f for f in os.listdir(d) if "star_trail" in f]


def test_a_look_that_saves_nothing_is_not_reported_as_saved():
    import make_share_clip as m
    real = m.bake_frames
    m.bake_frames = lambda *a, **k: 0       # every final file fails to write
    try:
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
            _photos(d)
            try:
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    m.make_star_trail(d, gap_fill=True, save_frames_dir=out, brightness_stops=1.0)
            except SystemExit:
                assert "STC_ERROR:" in said.getvalue()
            else:
                raise AssertionError("reported success with nothing saved")
    finally:
        m.bake_frames = real


def test_timelapse_says_when_it_leaves_a_photo_out():
    import timelapse_maker
    with tempfile.TemporaryDirectory() as d:
        _photos(d)
        open(os.path.join(d, "IMG_002.jpg"), "wb").write(b"broken")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = timelapse_maker.render(d, os.path.join(d, "t.mp4"))
        assert code == 0
        assert "STC_WARN: 1 photo couldn't be read" in said.getvalue(), said.getvalue()


def test_a_star_trail_builder_that_never_starts_unlocks_the_tab():
    from PySide6.QtCore import QProcess
    S = _app()
    assert hasattr(S.StarTrailPanel, "_on_proc_error")
    finished = []

    class Fake:
        _proc = QProcess()

        def _on_proc_finished(self, code, status):
            finished.append(code)

    f = Fake()
    S.StarTrailPanel._on_proc_error(f, QProcess.FailedToStart)
    assert finished == [-1] and "couldn't be started" in f._fail_why


def test_a_failed_extra_never_leaves_the_run_waiting_for_it():
    S = _app()

    class Fake:
        _share_stack_thread = object()
        _status_out = []

        def _append_share_log(self, lines):
            pass

        def _finish_completion(self):
            pass

    f = Fake()
    with _quiet(S):
        S.MainWindow._on_share_stack_failed(f, "boom")
    assert f._share_stack_thread is None
    assert "couldn't be made" in f._share_problem


def test_a_frozen_job_is_reported_once():
    S = _app()
    told = []
    w = S._StallWatch(None, 0, lambda: told.append(1))
    w.start()
    w.check()
    w.check()
    w.stop()
    assert told == [1]


def test_a_file_the_computer_will_not_open_says_so():
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    S = _app()
    real = QDesktopServices.openUrl
    QDesktopServices.openUrl = staticmethod(lambda url: False)
    try:
        with _quiet(S) as said:
            assert S._open_url(QUrl.fromLocalFile("/nowhere/picture.jpg")) is False
    finally:
        QDesktopServices.openUrl = real
    assert said and "couldn't open" in said[0]
