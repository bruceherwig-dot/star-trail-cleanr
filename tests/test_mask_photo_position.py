"""The foreground-mask screen must say which photo is showing ("Photo 12 of 300").

Bruce, 2026-12-17: clicking the arrows to find a clearer sky, he could not tell where he
was in the folder and the pictures seemed to jump or go in circles.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_position_label_follows_the_arrows():
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget
    QApplication.instance() or QApplication([])
    import mask_painter as M
    from pathlib import Path
    # Drive the real navigation methods on a bare object holding just what they touch.
    class Bare:
        pass
    b = Bare()
    b._frame_paths = [f"/x/IMG_{i:04d}.tif" for i in range(300)]
    b._frame_idx = 11
    b._nav_widget = QWidget()
    b._frame_pos_lbl = QLabel()
    b._prev_frame_btn, b._next_frame_btn = QPushButton(), QPushButton()
    M_cls = [c for c in vars(M).values() if isinstance(c, type) and hasattr(c, "_update_frame_nav")][0]
    M_cls._update_frame_nav(b)
    assert b._frame_pos_lbl.text() == "Photo 12 of 300", b._frame_pos_lbl.text()
    assert b._frame_pos_lbl.accessibleDescription() == "IMG_0011.tif"
    b._frame_idx = 299
    M_cls._update_frame_nav(b)
    assert b._frame_pos_lbl.text() == "Photo 300 of 300"
    assert not b._next_frame_btn.isEnabled()


def test_one_photo_shows_no_arrows_or_count():
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget
    QApplication.instance() or QApplication([])
    import mask_painter as M
    class Bare:
        pass
    b = Bare()
    b._frame_paths = ["/x/a.tif"]; b._frame_idx = 0
    b._nav_widget = QWidget(); b._frame_pos_lbl = QLabel()
    b._prev_frame_btn, b._next_frame_btn = QPushButton(), QPushButton()
    cls = [c for c in vars(M).values() if isinstance(c, type) and hasattr(c, "_update_frame_nav")][0]
    cls._update_frame_nav(b)
    assert not b._nav_widget.isVisible()


def _bare(paths, idx, readable):
    from PySide6.QtWidgets import QLabel, QPushButton, QWidget
    import mask_painter as M
    cls = [c for c in vars(M).values() if isinstance(c, type) and hasattr(c, "_step_frames")][0]

    class Bare:
        pass
    b = Bare()
    b._frame_paths = paths
    b._frame_idx = idx
    b._nav_widget, b._frame_pos_lbl = QWidget(), QLabel()
    b._prev_frame_btn, b._next_frame_btn = QPushButton(), QPushButton()
    shown = []

    def show(i):
        if i in readable:
            shown.append(i)
            return True
        return False
    b._show_background = show
    b._update_frame_nav = lambda: cls._update_frame_nav(b)
    b._step = lambda d: cls._step_frames(b, d)
    return b, shown


def test_an_unreadable_photo_is_skipped_and_said_so():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    paths = [f"/x/{i}.tif" for i in range(20)]
    b, shown = _bare(paths, 5, readable=set(range(20)) - {6})
    b._step(1)
    assert b._frame_idx == 7 and shown == [7]
    assert "Photo 8 of 20" in b._frame_pos_lbl.text() and "1 unreadable skipped" in b._frame_pos_lbl.text()


def test_stepping_ten_and_the_ends():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    paths = [f"/x/{i}.tif" for i in range(25)]
    b, _ = _bare(paths, 3, readable=set(range(25)))
    b._step(10)
    assert b._frame_idx == 13
    b._step(100)
    assert b._frame_idx == 24                     # stops at the last photo, never wraps
    b._step(1)
    assert b._frame_idx == 24
    b._step(-100)
    assert b._frame_idx == 0


def test_when_nothing_ahead_can_be_opened_the_photo_stays_put():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    paths = [f"/x/{i}.tif" for i in range(6)]
    b, shown = _bare(paths, 3, readable={0, 1, 2, 3})
    b._step(1)
    assert b._frame_idx == 3 and shown == []
