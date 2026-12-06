"""Switching the Mac between Light and Dark re-colours the app in place.

Bruce, 2026-12-05: the app closed and reopened itself the moment the Mac
changed appearance, which would lose a running timelapse job or an unsaved
mask. Now the colours are swapped live and the app never restarts for this.
(File name kept from the ask-first version that came before.)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _swap(css, old, new):
    import star_trail_cleanr as stc
    return stc._swap_theme_colors(css, old, new)


def test_text_background_and_border_colours_swap_to_dark():
    out = _swap("color: #666; background-color: white; border: 1px solid #ccc;",
                "light", "dark")
    assert "color: #aaaaaa" in out
    assert "background-color: #1c1c1e" in out
    assert "solid #3a3f4a" in out


def test_the_same_grey_is_swapped_by_what_it_colours():
    # light mode: #666 is both muted text and the secondary button fill
    out = _swap("QPushButton { background-color: #666; } QLabel { color: #666; }",
                "light", "dark")
    assert "background-color: #555555" in out
    assert "color: #aaaaaa" in out


def test_brand_colours_never_move():
    css = ("background-color: #1a6fc4; color: white; "
           "background-color: #2a7a2a; border: 1px solid #d93025;")
    assert _swap(css, "light", "dark") == css
    assert _swap(css, "dark", "light") == css


def test_spellings_of_the_same_colour_match():
    out = _swap("<span style='color:#666666;'>x</span>", "light", "dark")
    assert "#aaaaaa" in out


def test_qt_rich_text_page_background_swaps():
    out = _swap('<body bgcolor="#ffffff">', "light", "dark")
    assert 'bgcolor="#1c1c1e"' in out


def test_dark_and_back_returns_the_original():
    css = ("QFrame { background-color: #e0e0e0; color: #000; "
           "border: 1px solid #ccc; }")
    assert _swap(_swap(css, "light", "dark"), "dark", "light") == css


def test_nothing_changes_when_the_mode_does_not():
    css = "color: #666; background: white;"
    assert _swap(css, "dark", "dark") == css


def test_the_widgets_really_recolour_without_restarting():
    from PySide6.QtWidgets import QApplication, QLabel, QTextBrowser
    import star_trail_cleanr as stc
    app = QApplication.instance() or QApplication([])
    lab = QLabel("hi")
    lab.setStyleSheet("color: #666;")
    rich = QLabel("<span style='color:#666666;'>x</span>")
    tb = QTextBrowser()
    tb.setHtml("<html><body style='color:#000'><p>t</p></body></html>")
    stc._restyle_all_widgets("light", "dark")
    assert "#aaaaaa" in lab.styleSheet()
    assert "#aaaaaa" in rich.text()
    assert "#e6e6e6" in tb.toHtml()


def test_the_handler_never_restarts_the_app():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    i = src.index("def _on_color_scheme_changed")
    body = src[i:i + 700]
    assert "_restyle_all_widgets(" in body
    assert "_relaunch" not in body
