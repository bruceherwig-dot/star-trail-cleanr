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
    # A failed save now leaves the painting unsaved, so closing asks; nobody is there to answer.
    editor._ask_save_before_closing = lambda: "discard"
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


def test_after_a_failed_save_closing_the_editor_still_asks():
    """The painting must not count as saved when the save failed (Codex review, v3.28)."""
    with tempfile.TemporaryDirectory() as tmp:
        editor, win, shown, _ = _save_into(os.path.join(tmp, "cleaned"),
                                           imwrite=lambda *a, **k: False)
        assert editor._painter.has_unsaved_changes(), "a failed save must leave it unsaved"
        asked = []
        editor._ask_save_before_closing = lambda: asked.append(1) or "cancel"
        editor.close()
        assert asked == [1] and editor.isVisible(), "closing must ask, and Cancel keeps it open"
        editor._ask_save_before_closing = lambda: "discard"
        editor.close()


def test_choosing_the_whole_frame_deletes_a_mask_saved_earlier():
    """"Process the whole frame" used to only close the window and leave the old mask in force."""
    import numpy as np
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cleaned")
        old = os.path.join(out, S.WORKSPACE_NAME, "foreground_mask.png")
        os.makedirs(os.path.dirname(old))
        Path(old).write_bytes(b"old mask")
        legacy = os.path.join(tmp, S.WORKSPACE_DIR, "foreground_mask.png")
        os.makedirs(os.path.dirname(legacy))
        Path(legacy).write_bytes(b"older mask")
        oldest = os.path.join(tmp, "masks", "foreground_mask.png")   # the pre-workspace copy
        os.makedirs(os.path.dirname(oldest))
        Path(oldest).write_bytes(b"oldest mask")
        editor = S.MaskEditorWindow()
        editor._painter.load_image_array(np.zeros((60, 80, 3), np.uint8))

        class Window:
            _mask_window = editor
            _mask_path = "something"
            _mask_save_failed = S.MainWindow._mask_save_failed

            class _folder_input:
                @staticmethod
                def text():
                    return tmp

            def _output_folder_for_workspace(self):
                return out

            def _update_mask_status(self):
                pass

        win = Window()
        editor.mask_saved.connect(lambda m: S.MainWindow._on_mask_saved(win, m))
        editor.show()
        editor._on_skipped()
        app.processEvents()
        assert not any(os.path.exists(x) for x in (old, legacy, oldest)), "every old mask must go"
        assert win._mask_path is None
        assert not editor.isVisible()


def test_a_failed_delete_of_the_old_mask_is_reported_and_keeps_the_editor():
    import numpy as np
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    import star_trail_cleanr as S
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cleaned")
        old = os.path.join(out, S.WORKSPACE_NAME, "foreground_mask.png")
        os.makedirs(os.path.dirname(old))
        Path(old).write_bytes(b"old mask")
        editor = S.MaskEditorWindow()
        editor._ask_save_before_closing = lambda: "discard"
        editor._painter.load_image_array(np.zeros((60, 80, 3), np.uint8))

        class Window:
            _mask_window = editor
            _mask_path = "something"
            _mask_save_failed = S.MainWindow._mask_save_failed
            _mask_clear_failed = S.MainWindow._mask_clear_failed

            class _folder_input:
                @staticmethod
                def text():
                    return tmp

            def _output_folder_for_workspace(self):
                return out

            def _update_mask_status(self):
                pass

        win = Window()
        shown = []
        real_warning, real_remove = QMessageBox.warning, os.remove
        QMessageBox.warning = staticmethod(lambda parent, title, text: shown.append((title, text)))

        def refuse(path, *a, **k):
            raise PermissionError(13, "locked")
        os.remove = refuse
        try:
            editor.mask_saved.connect(lambda m: S.MainWindow._on_mask_saved(win, m))
            editor.show()
            editor._on_skipped()
            app.processEvents()
            app.processEvents()
        finally:
            QMessageBox.warning, os.remove = real_warning, real_remove
        assert len(shown) == 1 and "could not be deleted" in shown[0][1] and old in shown[0][1], shown
        assert win._mask_path == "something", "the old mask is still in force, so it must stay recorded"
        assert editor.isVisible() and editor._painter.has_unsaved_changes()
        editor.close()
