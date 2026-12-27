"""The Timelapse bar shows percent and frame count, and says so when no new frame
has arrived for 5 minutes (a user could not tell a stuck render from a slow one,
2026-12-27)."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeProc:
    def __init__(self, *chunks):
        self.chunks = list(chunks)

    def readAllStandardOutput(self):
        return self.chunks.pop(0)


def _panel(folder):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    t = S.TimelapsePanel(folder, None, None)
    now = time.time()
    t._render_started = t._last_progress = now
    t._frame_done = t._frame_total = 0
    t._stall_logged, t._partial_line, t._out_tail = False, "", []
    t._spin_idx, t._phase_text = 0, "Rendering…"
    return S, t


def test_percent_and_frames_even_when_a_line_arrives_in_two_pieces():
    with tempfile.TemporaryDirectory() as d:
        _, t = _panel(d)
        t._proc = _FakeProc(b"TIMELAPSE_PROGRESS: 252/6", b"00\n")
        t._on_proc_output()
        t._on_proc_output()
        t._tick_spinner()
        assert "42%  (frame 252 of 600)" in t._bar.format()
        assert t._bar.value() == 42
        t._proc = None


def test_a_quiet_render_says_so_and_logs_it_once():
    with tempfile.TemporaryDirectory() as d:
        S, t = _panel(d)
        logged = []
        real = S._log_app_error
        S._log_app_error = lambda context, exc=None, detail="": logged.append(context)
        try:
            t._frame_done, t._frame_total = 6, 600
            t._tick_spinner()
            assert "No progress" not in t._bar.format() and not logged
            t._last_progress -= 301
            t._render_started -= 33120
            t._tick_spinner()
            t._tick_spinner()
        finally:
            S._log_app_error = real
        assert "No progress for 5 minutes  (frame 6 of 600)  9h 12m" in t._bar.format()
        assert len(logged) == 1
