"""Light mode shows a WHITE window on Mac and Windows alike (2026-12-17).

Left to the system, the window took its colour from the OS: a warm Windows Classic gray on
Bruce's Windows PC and a different light gray on the Mac. Light mode now states white outright.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def test_light_mode_states_a_white_window_and_dark_mode_is_untouched():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    import star_trail_cleanr as S
    app = QApplication.instance() or QApplication([])
    real = S._detect_mode
    try:
        S._detect_mode = lambda: "light"
        S._apply_theme()
        assert app.palette().color(QPalette.Window).name() == "#ffffff"
        assert "#ffffff" in app.styleSheet().lower(), "main window and pages are white too"
        S._detect_mode = lambda: "dark"
        S._apply_theme()
        assert app.palette().color(QPalette.Window).name() == "#1c1c1e"
    finally:
        S._detect_mode = real
        S._apply_theme()
