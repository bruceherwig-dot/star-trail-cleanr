"""A timelapse render keeps the computer awake, lets go afterwards, and says so
when the video worker cannot even start (a user's render sat overnight at nothing,
2026-12-27)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeAwake:
    def __init__(self):
        self.held = 0

    def acquire(self):
        self.held += 1

    def release(self):
        self.held = 0


def _panel(folder):
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    for i in range(3):
        cv2.imwrite(os.path.join(folder, f"IMG_{i:03d}.jpg"), np.zeros((40, 60, 3), np.uint8))
    return S, S.TimelapsePanel(folder, original_folder=None)


def test_a_worker_that_cannot_start_releases_and_reports():
    from PySide6.QtCore import QProcess
    with tempfile.TemporaryDirectory() as d:
        S, t = _panel(d)
        t._keep_awake = _FakeAwake()
        logged = []
        real_exe, real_log = S.sys.executable, S._log_app_error
        S.sys.executable = os.path.join(d, "no_such_program")
        S._log_app_error = lambda context, exc=None, detail="": logged.append(detail)
        try:
            held_at_start = []
            t._keep_awake.acquire = lambda: held_at_start.append(True)
            t._start_render()
            t._proc.waitForStarted(5000)
        finally:
            S.sys.executable, S._log_app_error = real_exe, real_log
        assert held_at_start, "a render must ask the computer to stay awake"
        assert logged and "did not start" in logged[0]
        assert t._render_btn.text() == "Create Timelapse"
        assert not t._spin_timer.isActive()


def test_finishing_releases_the_computer():
    from PySide6.QtCore import QProcess
    with tempfile.TemporaryDirectory() as d:
        S, t = _panel(d)
        t._keep_awake = _FakeAwake()
        t._keep_awake.acquire()
        t._render_cancelled = True
        t._out_path = None
        t._on_proc_finished(0, QProcess.NormalExit)
        assert t._keep_awake.held == 0


def test_windows_stays_awake_until_the_last_job_lets_go():
    import ctypes
    from modules.keep_awake import KeepAwake
    calls = []

    class _K32:
        def SetThreadExecutionState(self, flags):
            calls.append(flags)

    class _Windll:
        kernel32 = _K32()

    real_platform, real_windll = sys.platform, getattr(ctypes, "windll", None)
    ctypes.windll = _Windll()
    sys.platform = "win32"
    try:
        cleaning, video = KeepAwake(), KeepAwake()
        cleaning.acquire()
        video.acquire()
        video.release()
        assert 0x80000000 not in calls, "the cleaning run still needs the machine awake"
        cleaning.release()
        assert calls[-1] == 0x80000000
    finally:
        sys.platform = real_platform
        if real_windll is None:
            del ctypes.windll
        else:
            ctypes.windll = real_windll
