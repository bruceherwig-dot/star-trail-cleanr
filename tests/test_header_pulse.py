"""The header bar pulses while a cleaning run is going (2026-12-16, Bruce) so a run in the
background is obvious from any tab. It fades between navy and a lighter blue, never touches
the icon or text on the left, and goes back to plain navy when the run ends."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_pulse_fades_while_running_and_returns_to_plain_navy():
    import star_trail_cleanr as S
    app = _app()
    b = S._PulseBanner()
    b.setFixedSize(400, 80)
    b.setStyleSheet(f"background-color: {S.BRAND_HEADER_BG};")
    assert not b.is_pulsing() and b._phase == 0.0
    b.start_pulse()
    try:
        assert b.is_pulsing()
        seen = set()
        t = time.time()
        while time.time() - t < 1.6:        # more than half a cycle
            app.processEvents()
            seen.add(round(b._phase, 1))
            time.sleep(0.02)
        assert max(seen) >= 0.5, f"the bar never got noticeably lighter: {sorted(seen)}"
        assert min(seen) <= 0.3 or len(seen) > 3, "the bar should move, not sit still"
    finally:
        b.stop_pulse()
    assert not b.is_pulsing()
    assert b._phase == 0.0, "stopping must put the bar back to plain navy"


def test_pulse_paints_over_the_background_only():
    """At full pulse the empty part of the bar is the lighter blue; at rest it is the navy."""
    import star_trail_cleanr as S
    from PySide6.QtGui import QColor
    _app()
    b = S._PulseBanner()
    b.setFixedSize(200, 80)
    b.setStyleSheet(f"background-color: {S.BRAND_HEADER_BG};")
    at_rest = b.grab().toImage().pixelColor(100, 40)
    assert at_rest == QColor(S.BRAND_HEADER_BG)
    b._phase = 1.0
    full = b.grab().toImage().pixelColor(100, 40)
    assert full == QColor(S._PulseBanner.PULSE_COLOR)


def test_main_window_starts_and_stops_the_pulse_with_a_run():
    """The run-start and run-end code is what turns the pulse on and off."""
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert "self._header_banner.start_pulse()" in src
    assert "self._header_banner.stop_pulse()" in src
    start_i = src.index("self._header_banner.start_pulse()")
    # the start sits with the spinner turning on, the stop with the timers stopping
    assert "self._header_spinner.setVisible(True)" in src[start_i - 200:start_i + 50]
    stop_i = src.index("self._header_banner.stop_pulse()")
    assert "def _stop_elapsed_timer" in src[stop_i - 900:stop_i]


def test_header_says_cleaning_in_progress_beside_the_spinner_during_a_run():
    """The middle of the header shows 'Cleaning in progress' next to the spinning | while a
    run is going, on any tab, and nothing when it is not."""
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert 'QLabel("Cleaning in progress")' in src
    assert "self._header_status.setVisible(True)" in src
    assert "self._header_status.setVisible(False)" in src
    # shown with the spinner at run start, hidden with it when the run ends
    i = src.index("self._header_status.setVisible(True)")
    assert "self._header_spinner.setVisible(True)" in src[i - 150:i + 20]
    j = src.rindex("self._header_status.setVisible(False)")   # the run-end one, not the build-time hide
    assert "def _stop_elapsed_timer" in src[j - 1200:j]
    # it sits between the two stretches, so the left side is untouched
    k = src.index('QLabel("Cleaning in progress")')
    assert src.index("self._header_spinner = QLabel", k) > k
