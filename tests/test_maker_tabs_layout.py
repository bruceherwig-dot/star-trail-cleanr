"""Star Trail and Timelapse tab layout (2026-12-15, Bruce's choices from real-size mockups).

Timelapse: FRAMES and TIMELAPSE SETTINGS headings, dropdowns only as wide as their content,
Size and Frame rate on one row. Star Trail: once a star trail exists the tab says so ("Your
star trail is ready"), the Open buttons sit under the picture, the settings are headed "MAKE
A DIFFERENT ONE" and the button reads "Create Another Star Trail"; with none yet the tab
reads as before. Panel-level (no main window), offscreen.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _fixed_h(cb):
    from PySide6.QtWidgets import QSizePolicy
    return cb.sizePolicy().horizontalPolicy() == QSizePolicy.Fixed


def _jpg(path):
    import numpy as np
    import cv2
    cv2.imwrite(str(path), np.full((60, 90, 3), 90, np.uint8))


def _star_panel(with_build):
    from PySide6.QtWidgets import QWidget
    import star_trail_cleanr as S
    td = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    star = None
    if with_build:
        star = str(Path(td) / "STC_cleaned_star_trail.jpg")
        _jpg(star)
    p = S.StarTrailPanel(td, star, original_folder=None)
    return p


def test_star_trail_says_it_is_ready_when_a_build_exists():
    _app()
    p = _star_panel(True)
    assert not p._ready_bar.isHidden(), "the ready bar is shown"
    assert p._ready_bar.text() == "Your star trail is ready"
    assert not p._open_row_w.isHidden() and not p._diff_heading.isHidden()
    assert p._build_btn.text() == "Create Another Star Trail"


def test_star_trail_reads_as_before_with_no_build():
    _app()
    p = _star_panel(False)
    assert p._ready_bar.isHidden() and p._open_row_w.isHidden() and p._diff_heading.isHidden()
    assert p._build_btn.text() == "Create Star Trail"


def test_star_trail_dropdowns_are_only_as_wide_as_their_content():
    _app()
    p = _star_panel(True)
    for cb in (p._src_cb, p._fmt_cb, p._size_cb):
        assert _fixed_h(cb), "a short dropdown must not stretch across the window"


def test_source_and_format_share_a_row_on_star_trail():
    _app()
    p = _star_panel(True)
    assert p._src_cb.parentWidget() is p._fmt_cb.parentWidget(), "one row holds both"


def test_a_stopped_build_gets_its_final_wording_back():
    """While building, the button says Stop; when the build ends the wording follows
    whether a star trail exists (it never stays on Stop)."""
    _app()
    p = _star_panel(True)
    p._build_btn.setText("Stop")
    p._sync_ready_state()
    assert p._build_btn.text() == "Stop", "left alone while a build runs"
    p._build_btn.setText("Create Star Trail")      # what _on_proc_finished does first
    p._sync_ready_state()
    assert p._build_btn.text() == "Create Another Star Trail"


def test_timelapse_has_headings_fitted_dropdowns_and_a_size_and_rate_row():
    _app()
    import star_trail_cleanr as S
    from PySide6.QtWidgets import QLabel
    td = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    t = S.TimelapsePanel(td, None, None)
    texts = {l.text() for l in t.findChildren(QLabel)}
    assert "FRAMES" in texts and "TIMELAPSE SETTINGS" in texts
    for cb in (t._source_cb, t._style_cb, t._size_cb, t._quality_cb, t._fps_cb,
               t._blend_cb, t._fmt_cb):
        assert _fixed_h(cb), "a short dropdown must not stretch across the window"
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert '_pair_row("Size", self._size_cb, "Frame rate", self._fps_cb)' in src
    assert "self._blend_hint" in src, "the Smoothing note stays visible (hover tips are unreliable here)"
