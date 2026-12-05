"""A mask that cannot be saved must say so and keep the painting.

Sentry PYTHON-1B (2026-12-04, a Mac on v3.03): saving the foreground mask raised
PermissionError while creating "STC Extras" on the Desktop. Nothing caught it, so
the user got no message and the mask editor closed on top of their work. These
call the real save method and the real mask editor, with a stand-in for the main
window so no threads are started.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _save_into(out, imwrite=None):
    """Paint a mask in a real editor, press done with `out` as the output folder.
    Returns (editor, stand-in main window, warnings shown, painting)."""
    import numpy as np
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    import modules.io_safe as io_safe

    editor = S.MaskEditorWindow()
    editor._painter.load_image_array(np.zeros((60, 80, 3), np.uint8))
    painting = np.zeros((60, 80), np.uint8)
    painting[40:, :] = 255

    class Window:
        _mask_window = editor
        _mask_path = None
        _mask_save_failed = S.MainWindow._mask_save_failed

        class _folder_input:
            @staticmethod
            def text():
                return os.path.dirname(out)

        def _output_folder_for_workspace(self):
            return out

        def _update_mask_status(self):
            pass

    win = Window()
    shown = []
    real_warning, real_imwrite = QMessageBox.warning, io_safe.robust_imwrite
    QMessageBox.warning = staticmethod(lambda parent, title, text: shown.append((title, text)))
    if imwrite:
        io_safe.robust_imwrite = imwrite
    try:
        editor.mask_saved.connect(lambda m: S.MainWindow._on_mask_saved(win, m))
        editor._painter._view.get_mask = lambda: painting.copy()
        editor.show()
        editor._on_done(painting)      # emits, then closes, as in the app
        app.processEvents()
        app.processEvents()
    finally:
        QMessageBox.warning, io_safe.robust_imwrite = real_warning, real_imwrite
    return editor, win, shown, painting


def test_a_blocked_folder_warns_and_brings_the_editor_back():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "subset")
        os.makedirs(out)
        # A file where the folder must go: makedirs fails on every platform.
        Path(out, "STC Extras").write_text("in the way")
        editor, win, shown, _ = _save_into(out)
        assert len(shown) == 1 and "not saved" in shown[0][1], shown
        assert out in shown[0][1]
        assert win._mask_path is None, "an unsaved mask must not be recorded"
        assert editor.isVisible(), "the editor must come back with the painting"
        editor.close()


def test_a_picture_that_silently_fails_to_save_also_warns():
    with tempfile.TemporaryDirectory() as tmp:
        editor, win, shown, _ = _save_into(os.path.join(tmp, "cleaned"),
                                           imwrite=lambda *a, **k: False)
        assert len(shown) == 1 and "not saved" in shown[0][1], shown
        assert win._mask_path is None
        assert editor.isVisible()
        editor.close()


def test_a_good_save_is_silent_and_closes_the_editor():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cleaned")
        editor, win, shown, _ = _save_into(out)
        assert shown == []
        assert win._mask_path and os.path.exists(win._mask_path)
        assert not editor.isVisible()


def test_the_painting_survives_closing_and_reshowing_the_editor():
    import numpy as np
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    editor = S.MaskEditorWindow()
    editor._painter.load_image_array(np.zeros((60, 80, 3), np.uint8))
    painting = np.zeros((60, 80), np.uint8)
    painting[40:, :] = 255
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.png")
        from modules.io_safe import robust_imwrite
        assert robust_imwrite(p, painting)
        editor.load_existing_mask(p)
        editor.show()
        before = editor._painter._view.get_mask().copy()
        editor.close()
        editor.show()
        after = editor._painter._view.get_mask()
        assert before.any() and np.array_equal(before, after)
        editor.close()
