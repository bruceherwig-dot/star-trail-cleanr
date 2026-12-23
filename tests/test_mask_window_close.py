"""The Foreground Mask window has the same red X as the main page, and closing it never loses
painting without asking (Bruce, 2026-12-23).

  * nothing painted since it was loaded or saved  -> every way of closing just closes
  * painted (or erased, or cleared) and not saved  -> Back, the red X and the window's own
    close button all ask: Save, Don't Save, or Cancel
  * Cancel keeps the window open; Don't Save closes; Save keeps the mask and closes
  * painting and then undoing back to the same picture is no change
Offline: a synthetic photo, no files. Builds only the mask window (no MainWindow, no threads).
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402


def _window():
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = S.MaskEditorWindow()
    w._painter._view.load_image(np.full((120, 160, 3), 40, np.uint8))
    return S, app, w


def _paint(w):
    v = w._painter._view
    v._push_undo()
    v._mask_np[60:100, 20:80] = 255


def test_the_window_has_the_red_x_in_the_main_pages_red():
    S, app, w = _window()
    assert isinstance(w._close_x, S._XCloseButton)
    assert S.BRAND_QUIT_RED in w._close_x.styleSheet()
    assert w._close_x.size().width() == 32


def test_nothing_changed_closes_at_once_without_asking():
    S, app, w = _window()
    asked = []
    w._ask_save_before_closing = lambda: asked.append(1) or "cancel"
    w.show()
    w._close_x.click()
    assert not asked and not w.isVisible()


def test_painted_and_not_saved_asks_and_cancel_keeps_the_window():
    S, app, w = _window()
    answers = []
    w._ask_save_before_closing = lambda: answers.append(1) or "cancel"
    w.show()
    _paint(w)
    for how in (w._close_x.click, w._painter.go_back.emit, w.close):
        how()
        assert w.isVisible(), "Cancel must keep the window open"
    assert len(answers) == 3, "the red X, Back and the window's own close all ask"


def test_dont_save_closes_and_saves_nothing():
    S, app, w = _window()
    saved = []
    w.mask_saved.connect(lambda m: saved.append(m))
    w._ask_save_before_closing = lambda: "discard"
    w.show()
    _paint(w)
    w._close_x.click()
    assert not w.isVisible() and not saved


def test_save_hands_over_the_painted_mask_and_closes_without_asking_twice():
    S, app, w = _window()
    saved, asks = [], []
    w.mask_saved.connect(lambda m: saved.append(m))
    w._ask_save_before_closing = lambda: asks.append(1) or "save"
    w.show()
    _paint(w)
    w._close_x.click()
    for _ in range(5):
        app.processEvents()
    assert len(asks) == 1, "one question only"
    assert len(saved) == 1 and saved[0][70, 40] == 255 and saved[0][5, 5] == 0
    assert not w.isVisible()


def test_painting_then_undoing_back_to_the_same_picture_is_no_change():
    S, app, w = _window()
    w._ask_save_before_closing = lambda: "cancel"
    w.show()
    _paint(w)
    assert w._painter.has_unsaved_changes()
    w._painter._view.undo()
    assert not w._painter.has_unsaved_changes()
    w.close()
    assert not w.isVisible()


def test_a_loaded_mask_counts_as_saved_until_it_is_edited():
    S, app, w = _window()
    mask = np.zeros((120, 160), np.uint8)
    mask[90:, :] = 255
    w._painter._view.load_mask(mask)
    assert not w._painter.has_unsaved_changes()
    w._painter._view._push_undo()
    w._painter._view._mask_np[0:10, 0:10] = 255
    assert w._painter.has_unsaved_changes()
