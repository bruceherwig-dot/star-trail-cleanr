"""The Clear button on the Main page (2026-12-16, Bruce): upper right, puts the page back to its
empty starting state. It must not touch photos, cleaned folders or saved masks, and must do
nothing while a clean is running."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

KEYS = ("last_input_dir", "frame_limit", "output_format", "jpeg_quality", "gap_fill",
        "remove_specks", "window_geometry")


def test_clear_empties_the_main_page_and_touches_no_files():
    import cv2
    import numpy as np
    import qt_offscreen
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    d = Path(tempfile.mkdtemp())
    for i in range(30):
        cv2.imwrite(str(d / f"IMG_{i:04d}.jpg"), np.zeros((8, 8, 3), np.uint8))
    before = sorted(os.listdir(d))
    saved = {k: S.SETTINGS.value(k) for k in KEYS}
    w = S.MainWindow()
    try:
        assert w._clear_btn.text() == "Reset to Defaults"
        # The button must fit beside the headline in an ordinary-sized window (the app opens
        # at 1300 wide; the Windows build machine measured headline 1088 + button 258 = 1346, so
        # the limit has room above that). Judged as headline + button, not a fixed button width, so Windows'
        # wider text does not trip it.
        from PySide6.QtGui import QFont, QFontMetrics
        _hf = QFont()
        _hf.setPointSize(24)
        _hf.setBold(True)
        _head_w = QFontMetrics(_hf).horizontalAdvance("Remove the Trails. Keep the Stars.")
        assert _head_w + w._clear_btn.sizeHint().width() <= 1500, \
            f"the longer name must still fit beside the headline (headline {_head_w}, button {w._clear_btn.sizeHint().width()})"
        w._folder_input.setText(str(d))
        w._update_frame_count()
        t = time.time()
        while not w._step4_ordered and time.time() - t < 15:
            app.processEvents()
            time.sleep(0.05)
        w._frame_limit.setCurrentText("10")
        w._jpeg_quality.setValue(80)
        assert w._output_input.text()
        w._mask_msg.setText("x")
        w._clear_btn.click()
        assert w._mask_msg.text() == ""
        assert w._folder_input.text() == "" and w._output_input.text() == ""
        assert w._frame_limit.currentText() == "20", "the starting value a fresh launch shows"
        assert w._format_combo.currentText() == "JPG" and w._jpeg_quality.value() == 95
        assert w._mask_status.text() == "No mask" and w._mask_path is None
        assert w._frame_count_label.text() == ""
        assert S.SETTINGS.value("last_input_dir", "") == ""
        assert sorted(os.listdir(d)) == before, "no photo or folder is created, changed or removed"
    finally:
        qt_offscreen.join_qt_threads(w, app)
        for k, v in saved.items():
            if v is None:
                S.SETTINGS.remove(k)
            else:
                S.SETTINGS.setValue(k, v)


def test_clear_does_nothing_during_a_run_and_sits_in_the_headline_row():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    a = src.index("def _clear_main_page")
    body = src[a:a + 600]
    assert "self.worker.isRunning():\n            return" in body
    assert "_head_row.addWidget(self._clear_btn, 0, Qt.AlignTop)" in src


def test_the_mask_buttons_message_sits_on_the_mask_row():
    import qt_offscreen
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    saved = {k: S.SETTINGS.value(k) for k in KEYS}
    w = S.MainWindow()
    try:
        w._folder_input.setText("")
        w._open_mask_editor()
        assert w._mask_msg.text().startswith("Select an input folder first")
        assert w._error_label.text() == "", "not down by the Clean button"
        assert w._mask_msg.parent() is w._mask_status.parent()
    finally:
        qt_offscreen.join_qt_threads(w, app)
        for k, v in saved.items():
            if v is None:
                S.SETTINGS.remove(k)
            else:
                S.SETTINGS.setValue(k, v)
