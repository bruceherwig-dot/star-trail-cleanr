"""The click-only info "i" (InfoIcon) and its Apple-style card (InfoPopover).

Bruce, 2026-12-23: "I HATE these popups". The app now has NO hover popups. Explanations live in
a small blue circled "i" that opens a card when clicked and closes on the next click elsewhere
or on Escape.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _icon(text="Some words that explain a control. " * 6):
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QWidget, QVBoxLayout
    host = QWidget()
    lay = QVBoxLayout(host)
    ic = S.InfoIcon(text)
    lay.addWidget(ic)
    host.resize(300, 200)
    host.show()
    return host, ic


def _click(ic):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(ic, Qt.LeftButton)


def test_clicking_the_i_opens_a_card_and_hovering_does_nothing():
    app = _app()
    import star_trail_cleanr as S
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, ic = _icon()
    assert ic.toolTip() == "", "hovering must show nothing"
    assert ic._pop is None
    _click(ic)
    app.processEvents()
    assert ic._pop is not None and ic._pop.isVisible(), "a click opens the card"
    ic._pop.close()
    host.close()


def test_escape_closes_the_card():
    app = _app()
    import star_trail_cleanr as S
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, ic = _icon()
    _click(ic)
    app.processEvents()
    pop = ic._pop
    assert pop.isVisible()
    QTest.keyClick(pop, Qt.Key_Escape)
    app.processEvents()
    try:
        closed = not pop.isVisible()
    except RuntimeError:                  # the card deletes itself when it closes
        closed = True
    assert closed, "Escape closes the card"
    host.close()


def test_the_card_stays_inside_the_screen_and_the_text_flows_without_hard_breaks():
    app = _app()
    import star_trail_cleanr as S
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, ic = _icon("one two three four five six seven eight nine ten " * 12)
    _click(ic)
    app.processEvents()
    pop = ic._pop
    area = (app.screenAt(ic.mapToGlobal(ic.rect().center())) or app.primaryScreen()).availableGeometry()
    g = pop.geometry()
    assert area.left() <= g.left() and g.right() <= area.right(), "inside the screen, left to right"
    assert area.top() <= g.top() and g.bottom() <= area.bottom(), "inside the screen, top to bottom"
    assert "\n" not in pop._label.text(), "the card wraps the text itself"
    assert pop._label.wordWrap()
    pop.close()
    host.close()


def _flush(app):
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _two_icons():
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QWidget, QHBoxLayout
    host = QWidget()
    lay = QHBoxLayout(host)
    a, b = S.InfoIcon("First explanation. " * 5), S.InfoIcon("Second explanation. " * 5)
    lay.addWidget(a); lay.addWidget(b)
    host.resize(300, 120)
    host.show()
    return host, a, b


def test_the_click_that_closes_a_card_does_not_reopen_that_same_icon():
    app = _app()
    import star_trail_cleanr as S
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, a, b = _two_icons()
    _click(a)
    app.processEvents()
    assert a._pop is not None
    a._pop.close()
    _flush(app)                                   # the card is gone, a moment ago
    _click(a)
    app.processEvents()
    assert a._pop is None, "the closing click lands on the i first; it must not reopen the card"
    host.close()


def test_a_different_icon_opens_straight_after_another_card_closes():
    app = _app()
    import star_trail_cleanr as S
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, a, b = _two_icons()
    _click(a)
    app.processEvents()
    a._pop.close()
    _flush(app)
    _click(b)                                     # well inside the quarter second
    app.processEvents()
    assert b._pop is not None and b._pop.isVisible(), "one icon must not silence the others"
    b._pop.close()
    host.close()


def test_the_same_icon_opens_again_once_the_quarter_second_has_passed():
    app = _app()
    import star_trail_cleanr as S
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, a, b = _two_icons()
    _click(a)
    app.processEvents()
    a._pop.close()
    _flush(app)
    S.InfoIcon._last_closed = time.monotonic() - 1.0
    _click(a)
    app.processEvents()
    assert a._pop is not None and a._pop.isVisible()
    a._pop.close()
    host.close()


def test_a_card_never_goes_above_the_top_or_below_the_bottom_of_the_screen():
    app = _app()
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QWidget, QVBoxLayout
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    area = app.primaryScreen().availableGeometry()
    for where in ("top", "bottom"):
        host = QWidget()
        lay = QVBoxLayout(host)
        ic = S.InfoIcon("A long explanation that wraps over many lines. " * 25)
        lay.addWidget(ic)
        host.resize(200, 60)
        host.move(area.left() + 100, area.top() + 2 if where == "top" else area.bottom() - 70)
        host.show()
        app.processEvents()
        _click(ic)
        app.processEvents()
        g = ic._pop.geometry()
        assert g.top() >= area.top(), f"icon near the {where}: the card starts above the screen"
        assert g.bottom() <= area.bottom() + 1, f"icon near the {where}: the card runs off the bottom"
        ic._pop.close()
        host.close()
        _flush(app)


def test_the_i_can_be_used_from_the_keyboard_and_has_a_spoken_name():
    app = _app()
    import star_trail_cleanr as S
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    S.InfoIcon._last_closed = 0.0; S.InfoIcon._last_closed_by = None
    host, ic = _icon()
    assert ic.accessibleName() == "More information"
    assert ic.focusPolicy() == Qt.StrongFocus
    QTest.keyClick(ic, Qt.Key_Space)
    app.processEvents()
    assert ic._pop is not None and ic._pop.isVisible()
    ic._pop.close()
    host.close()


def _star_panel():
    import cv2
    import star_trail_cleanr as S
    d = Path(tempfile.mkdtemp())
    cleaned = d / "cleaned"
    cleaned.mkdir()
    for i in range(30):
        img = np.full((40, 60, 3), 30, np.uint8)
        cv2.imwrite(str(d / f"IMG_{i}.jpg"), img)
        cv2.imwrite(str(cleaned / f"IMG_{i}.jpg"), img)
    return S.StarTrailPanel(str(cleaned), "", original_folder=str(d))


def test_the_star_trail_tab_has_a_circle_i_on_each_real_question_and_no_hover_text():
    _app()
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QWidget
    p = _star_panel()
    texts = [" ".join(i._text.split()) for i in p.findChildren(S.InfoIcon)]
    for needle in ("Cleaned frames are the photos",       # Source and Format
                   "The usual star trail",                 # Star Trail Style: Normal
                   "Each star gets a fading tail",         # Comet Mode
                   "The trails fade in at the start",      # Fading Ends
                   "Length is how much",                   # Length and Reverse order
                   "Blurs every frame",                    # Smooth & Thicken
                   "Closes the gaps",                      # Gap Fill
                   "Makes the finished star trail picture lighter or darker",   # Brightness
                   "Removes the tiny bright dots",         # hot pixels
                   "Saves every frame in your Frame Range",   # Save frames
                   "Saves a picture for each frame"):      # Growing trail
        assert any(needle in x for x in texts), f"no circle-i says: {needle}"
    for w in p.findChildren(QWidget):
        assert not w.toolTip(), f"{type(w).__name__} still has a hover popup"


def test_the_timelapse_tab_has_circle_is_and_no_hover_text():
    _app()
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QWidget
    import cv2
    d = Path(tempfile.mkdtemp())
    cleaned = d / "cleaned"
    cleaned.mkdir()
    for i in range(30):
        img = np.full((40, 60, 3), 30, np.uint8)
        cv2.imwrite(str(d / f"IMG_{i}.jpg"), img)
        cv2.imwrite(str(cleaned / f"IMG_{i}.jpg"), img)
    t = S.TimelapsePanel(str(cleaned), original_folder=str(d))
    texts = [" ".join(i._text.split()) for i in t.findChildren(S.InfoIcon)]
    for needle in ("Moving Stars is the traditional", "Standard (about 30 Mbps)",
                   "Frame rate is how many photos", "Smoothing blends", ".mp4 plays almost everywhere"):
        assert any(needle in x for x in texts), f"no circle-i says: {needle}"
    for w in t.findChildren(QWidget):
        assert not w.toolTip(), f"{type(w).__name__} still has a hover popup"


def test_no_set_tool_tip_calls_are_left_in_the_app():
    root = Path(__file__).resolve().parent.parent
    for name in ("star_trail_cleanr.py", "mask_painter.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert ".setToolTip(" not in src, f"{name} still sets a hover popup"
