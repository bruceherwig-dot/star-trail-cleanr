"""The main window opens exactly as tall as the page needs at its width (Bruce, 2026-12-24).

The page wraps its text when the window is narrow, so it is TALLER at 720 wide than at 1100. The
old code asked sizeHint (the same answer at every width) and stopped at 90% of the screen, so on a
967-point screen at 720 wide the TURBO and DEEP CLEAN buttons were cut off.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))


def _window():
    from PySide6.QtWidgets import QApplication
    import star_trail_cleanr as S
    app = QApplication.instance() or QApplication([])
    S.MainWindow._maybe_ask_crash_reporting = lambda self: None      # no consent popup in a test
    return app, S, S.MainWindow()


def _settle(app, seconds=0.4):
    t = time.time()
    while time.time() - t < seconds:
        app.processEvents()
        time.sleep(0.02)


def test_the_page_is_taller_when_narrow_and_the_measure_matches_the_real_layout():
    import qt_offscreen
    app, S, w = _window()
    try:
        heights = {}
        for width in (760, 1300):
            w.resize(width, 1500)
            w.show()
            _settle(app)
            lay = w._setup_inner.layout()
            real = max(lay.itemAt(i).geometry().bottom() for i in range(lay.count())
                       if lay.itemAt(i).widget() is None or lay.itemAt(i).widget().isVisible())
            measured = w._setup_natural_height()
            heights[width] = measured
            assert abs(measured - (real + lay.contentsMargins().bottom())) <= 6, (width, measured, real)
        from PySide6.QtWidgets import QWidget
        page = w._setup_inner
        wide = [(type(q).__name__, getattr(q, "text", lambda: "")()[:40], q.minimumSizeHint().width())
                for q in page.findChildren(QWidget)
                if q.minimumSizeHint().width() > 300]
        assert heights[760] > heights[1300], (heights, "window", w.width(), "page", page.width(),
                                              "page min", page.minimumSizeHint().width(),
                                              sorted(wide, key=lambda t: -t[2])[:12])
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_it_opens_as_tall_as_the_usable_screen_allows_not_ninety_percent():
    import qt_offscreen
    from PySide6.QtCore import QRect
    app, S, w = _window()

    class _Short:                      # a screen shorter than the page needs
        def availableGeometry(self):
            return QRect(0, 0, 1496, 700)
    try:
        w.resize(760, 500)
        w.screen = lambda: _Short()
        w.show()
        _settle(app, 0.3)
        w._lock_min_height()
        _settle(app, 0.3)
        assert w.height() >= 690, f"opened at {w.height()}, the screen allows about 696"
        assert w.height() <= 700
        assert w.minimumHeight() <= int(700 * 0.9), "the minimum stays capped so smaller windows can scroll"
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_it_opens_exactly_as_tall_as_the_page_needs_when_the_screen_is_tall_enough():
    import qt_offscreen
    from PySide6.QtCore import QRect
    app, S, w = _window()

    class _Tall:
        def availableGeometry(self):
            return QRect(0, 0, 3000, 4000)
    try:
        w.resize(900, 2200)
        w.screen = lambda: _Tall()
        w.show()
        _settle(app, 0.3)
        w._lock_min_height()
        _settle(app, 0.3)
        need = w._setup_natural_height() + (w.height() - w._stack.height())
        assert abs(w.height() - need) <= 8, (w.height(), need)
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_a_saved_narrow_window_opens_comfortably_wide_but_a_wide_one_is_left_alone():
    import qt_offscreen
    from PySide6.QtCore import QRect
    app, S, w = _window()

    class _Scr:
        def availableGeometry(self):
            return QRect(0, 0, 1496, 967)
    real = S.QApplication.primaryScreen
    S.QApplication.primaryScreen = staticmethod(lambda: _Scr())
    try:
        w.setGeometry(500, 100, 720, 800)
        w._open_at_least_comfortably_wide()
        assert w.width() == 1100 and w.x() + 1100 <= 1496, (w.x(), w.width())
        w.setGeometry(100, 100, 1300, 800)
        w._open_at_least_comfortably_wide()
        assert w.width() == 1300, "a window already wide enough is not touched"
        w.setMinimumWidth(720)
        w.resize(720, 800)
        assert w.width() == 720, "it can still be dragged narrow afterwards"
    finally:
        S.QApplication.primaryScreen = real
        qt_offscreen.join_qt_threads(w, app)


def test_main_page_has_no_frame_range_label_and_the_bar_shares_the_pulldown_row():
    import qt_offscreen
    from PySide6.QtWidgets import QLabel
    app, S, w = _window()
    try:
        w.resize(1100, 900)
        w.show()
        _settle(app, 0.3)
        w._step4_row.show()
        _settle(app, 0.3)
        labs = [l for l in w._step4_row.findChildren(QLabel) if l.text() == "Frame Range"]
        assert labs and all(not l.isVisible() for l in labs), "no Frame Range label on the main page"
        combo, row = w._frame_limit, w._step4_row
        assert abs(combo.geometry().center().y() - row.geometry().center().y()) <= 14, "same row"
        assert row.geometry().left() > combo.geometry().right(), "the bar sits to the right of the pulldown"
        tab = S.FrameRangeRow(100, 10, 3)                      # the tabs keep their label
        tl = [l for l in tab.findChildren(QLabel) if l.text() == "Frame Range"]
        assert tl and tl[0].parent() is tab
        combo.hide(); row.hide()
        _settle(app, 0.2)
    finally:
        qt_offscreen.join_qt_threads(w, app)
