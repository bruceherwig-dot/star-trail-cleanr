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
    assert not hasattr(p, "_ready_bar"), "the green 'ready' bar was removed (picture + buttons say it)"
    assert not p._open_row_w.isHidden()
    assert p._build_btn.text() == "Create Another Star Trail"


def test_star_trail_reads_as_before_with_no_build():
    _app()
    p = _star_panel(False)
    assert p._open_row_w.isHidden()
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
    assert '_pair_row("Quality", self._quality_cb, "Smoothing", self._blend_cb, self._blend_hint)' in src
    tip = t._blend_hint.toolTip()
    assert t._blend_hint.text() == "i" and "stretch each star" in " ".join(tip.split())
    assert max(len(line) for line in tip.split("\n")) <= 46, "the tip wraps, it does not run off the window"
    assert t._blend_cb.parent() is t._quality_cb.parent()
    # Judged against the Star Trail tab, which lives in the same window, not a Mac pixel count:
    # Windows draws every control a little wider (the 548 here failed the v3.19 Windows build).
    # The Timelapse tab must not be what makes the window wider.
    assert t.minimumSizeHint().width() <= _star_panel(True).minimumSizeHint().width() + 10, \
        "sharing a row must not make the Timelapse tab wider than its neighbour tab"
    assert t.minimumSizeHint().height() <= 780, "and one row less makes it shorter (was 823)"
    # the old line of explanation under Smoothing is gone: no wrapped grey note in the panel
    assert not [l for l in t.findChildren(QLabel) if l.text().startswith("Smooth blends")]
    from PySide6.QtWidgets import QToolTip
    assert hasattr(t._blend_hint, "mousePressEvent")


def test_a_timelapse_render_swaps_the_estimate_line_for_the_bar_and_does_not_add_rows():
    """Starting a render used to ADD a progress bar and a status line (about 60 px) to a tab that
    already needed 765 px, so on a short screen the window was squeezed and the picture piled on
    the controls (Bruce, 2026-12-16). Now the bar replaces the estimate line and carries the
    status text; the end-of-render message goes back into the estimate line's slot."""
    _app()
    import star_trail_cleanr as S
    td = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    t = S.TimelapsePanel(td, None, None)
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    a = src.index("class TimelapsePanel(QWidget):")
    body = src[a:src.index("\nclass _StatusLabel")]
    assert "self._estimate_lbl.setVisible(False)" in body, "the estimate line steps aside for the bar"
    assert "self._bar.setFormat(" in body and "self._status_lbl.setText(\n            f\"{chars" not in body
    t._spin_idx = 0
    t._tick_spinner()
    assert "Rendering" in t._bar.format()
    t._say("Done: x.mp4")
    assert t._estimate_lbl.text() == "Done: x.mp4" and not t._estimate_lbl.isHidden()
    assert t._bar.isHidden() and t._status_lbl.isHidden()


def _panel_with_note(note):
    import star_trail_cleanr as S
    td = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    if note is not None:
        S.write_clean_note(td, note[0], note[1])
    orig = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(orig) / f"IMG_{i:03d}.jpg")
    return S, S.StarTrailPanel(td, None, original_folder=orig)


def test_star_trail_greys_out_what_cleaning_already_did():
    _app()
    S, p = _panel_with_note((True, True))
    assert not p._hotpix_chk.isEnabled() and not p._hotpix_chk.isChecked()
    assert "already removed" in p._hotpix_chk.text()
    assert not p._size_cb.isEnabled() and p._size_cb.currentData() == 0
    assert "Gap Fill" in p._smooth_note.text()
    # choosing the ORIGINAL frames brings both back: nothing was done to them
    p._src_cb.setCurrentIndex(p._src_cb.findData("original"))
    assert p._hotpix_chk.isEnabled() and p._size_cb.isEnabled()
    assert p._hotpix_chk.text().startswith("Remove hot pixels")
    p._src_cb.setCurrentIndex(p._src_cb.findData("cleaned"))
    assert not p._hotpix_chk.isEnabled() and not p._size_cb.isEnabled()


def test_star_trail_greys_only_what_was_done_and_nothing_for_old_cleans():
    _app()
    S, p = _panel_with_note((False, True))
    assert not p._hotpix_chk.isEnabled() and p._size_cb.isEnabled()
    S, p = _panel_with_note((True, False))
    assert p._hotpix_chk.isEnabled() and not p._size_cb.isEnabled()
    S, p = _panel_with_note(None)
    assert p._hotpix_chk.isEnabled() and p._size_cb.isEnabled(), "no note: nothing greyed"


def test_a_chosen_smoothing_comes_back_after_the_grey_out():
    _app()
    S, p = _panel_with_note((True, False))
    p._src_cb.setCurrentIndex(p._src_cb.findData("original"))
    p._size_cb.setCurrentIndex(2)
    p._src_cb.setCurrentIndex(p._src_cb.findData("cleaned"))
    assert p._size_cb.currentData() == 0
    p._src_cb.setCurrentIndex(p._src_cb.findData("original"))
    assert p._size_cb.currentIndex() == 2


def test_the_clean_writes_and_clears_its_note():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert "os.remove(workspace_path(output_folder, _CLEAN_NOTE))" in src, "cleared at run start"
    assert 'write_clean_note(output_folder, getattr(self, "gap_fill", False)' in src
    import star_trail_cleanr as S
    td = tempfile.mkdtemp()
    S.write_clean_note(td, True, False)
    assert S.read_clean_note(td) == {"gap_fill": True, "remove_specks": False}
    assert S.read_clean_note(tempfile.mkdtemp()) == {"gap_fill": False, "remove_specks": False}


def test_star_trail_build_puts_its_status_in_the_bar_and_hides_the_ready_banner():
    _app()
    p = _star_panel(True)
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    a = src.index("class StarTrailPanel(QWidget):")
    body = src[a:src.index("\nclass ", a + 10)]
    assert "self._status_lbl.setVisible(False)" in body
    assert "self._bar.setFormat(" in body
    p._spin_idx = 0
    p._tick_spinner()
    assert "Building" in p._bar.format()
    assert p._status_lbl.isHidden(), "the ticking text no longer opens a second line"


def test_tooltips_always_have_readable_colours_in_both_modes():
    """A tip showed as a thin black bar on hover (dark text on a dark tip window, 2026-12-16).
    _apply_theme now states the tip colours outright, light and dark."""
    _app()
    import star_trail_cleanr as S
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication, QToolTip

    def lum(c):
        return 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
    real = S._detect_mode
    try:
        for mode in ("light", "dark"):
            S._detect_mode = lambda m=mode: m
            S._apply_theme()
            pal = QToolTip.palette()
            gap = abs(lum(pal.color(QPalette.ToolTipText)) - lum(pal.color(QPalette.ToolTipBase)))
            assert gap > 120, f"{mode}: tip text and tip background are too close ({gap:.0f})"
            css = QApplication.instance().styleSheet()
            assert "QToolTip {" in css and "background-color: #" in css, f"{mode}: the stylesheet states the tip colours too"
    finally:
        S._detect_mode = real
        S._apply_theme()


def test_the_preview_pictures_carry_no_tooltip():
    """The Timelapse poster and the Star Trail picture showed a tip that drew as a black bar on one
    Mac; the play button and the picture already say what a click does (2026-12-16)."""
    _app()
    import star_trail_cleanr as S
    td = tempfile.mkdtemp()
    for i in range(12):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    t = S.TimelapsePanel(td, None, None)
    assert t._poster.toolTip() == ""
    p = _star_panel(True)
    assert p._thumb.toolTip() == ""


def test_star_trail_tab_with_a_finished_trail_fits_a_laptop_screen():
    """The tab was only ever measured EMPTY (754 px). With a star trail showing it needed 891 px,
    more than 90% of a laptop screen, so the window squeezed and the caption and Open buttons
    drew over the picture (Bruce's screenshot, 2026-12-17). Measure it the way people see it:
    one finished trail, and several to page through (which adds the filename caption)."""
    import cv2
    import numpy as np
    import star_trail_cleanr as S
    _app()
    td = tempfile.mkdtemp()
    for i in range(30):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    cleaned = Path(td)
    ws = os.path.dirname(S.workspace_path(str(cleaned), "x", create=True))
    star = os.path.join(ws, "STC_cleaned_star_trail.jpg")
    cv2.imwrite(star, np.full((400, 600, 3), 60, np.uint8))
    one = S.StarTrailPanel(str(cleaned), star, original_folder=None)
    one._refresh_builds(select_newest=True)
    h_one = one.layout().sizeHint().height()
    cv2.imwrite(os.path.join(ws, "STC_star_trail_plain_cleaned_2.jpg"), np.full((400, 600, 3), 60, np.uint8))
    many = S.StarTrailPanel(str(cleaned), star, original_folder=None)
    many._refresh_builds(select_newest=True)
    h_many = many.layout().sizeHint().height()
    assert h_one <= 770, f"one finished trail: tab needs {h_one} px"
    assert h_many <= 780, f"several trails (with the filename caption): tab needs {h_many} px"


def test_star_trail_tab_while_building_still_fits_a_laptop_screen():
    """While a trail is being built the progress bar appears. With the Open buttons still
    showing the tab needed 806 px and the caption piled onto the picture (Bruce, 2026-12-17).
    The buttons step aside while building and come back after."""
    import cv2
    import numpy as np
    import star_trail_cleanr as S
    _app()
    td = tempfile.mkdtemp()
    for i in range(30):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    ws = os.path.dirname(S.workspace_path(td, "x", create=True))
    star = os.path.join(ws, "STC_cleaned_star_trail.jpg")
    for n in ("STC_cleaned_star_trail", "STC_star_trail_plain_cleaned_2", "STC_star_trail_plain_cleaned_3"):
        cv2.imwrite(os.path.join(ws, n + ".jpg"), np.full((400, 600, 3), 60, np.uint8))
    p = S.StarTrailPanel(td, star, original_folder=None)
    p._refresh_builds(select_newest=True)
    p._mode_taper.setChecked(True)
    assert not p._open_row_w.isHidden()
    p._build_btn.setText("Stop")
    p._sync_ready_state()
    p._bar.setTextVisible(True)
    p._bar.setVisible(True)
    assert p._open_row_w.isHidden(), "the Open buttons must step aside while building"
    h = p.layout().sizeHint().height()
    assert h <= 780, f"building: tab needs {h} px"
    p._build_btn.setText("Create Star Trail")
    p._bar.setVisible(False)
    p._sync_ready_state()
    assert not p._open_row_w.isHidden(), "the Open buttons come back when the build ends"


def test_a_short_window_shrinks_the_picture_instead_of_piling_labels_on_it():
    """Bruce's screenshots, 2026-12-17: ticking 'Save frames to a folder' made the Star Trail tab
    taller than the window, and the filename caption and Open buttons were drawn over the bottom of
    the picture. The picture is the part that gives way now. With the tab squeezed well below what
    it wants, the caption must start below the picture and the buttons below the caption."""
    import cv2
    import numpy as np
    import star_trail_cleanr as S
    _app()
    td = tempfile.mkdtemp()
    for i in range(30):
        _jpg(Path(td) / f"IMG_{i:03d}.jpg")
    ws = os.path.dirname(S.workspace_path(td, "x", create=True))
    star = os.path.join(ws, "STC_cleaned_star_trail.jpg")
    for n in ("STC_cleaned_star_trail", "STC_star_trail_plain_cleaned_2", "STC_star_trail_taper-20_cleaned"):
        cv2.imwrite(os.path.join(ws, n + ".jpg"), np.full((400, 600, 3), 60, np.uint8))
    p = S.StarTrailPanel(td, star, original_folder=None)
    p._refresh_builds(select_newest=True)
    p._mode_taper.setChecked(True)
    p._saveframes_chk.setChecked(True)
    want = p.layout().sizeHint().height()
    p.resize(560, want - 90)                 # a window 90 px too short for the whole tab
    p.show()
    QApplication_ = __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication
    QApplication_.processEvents()
    thumb, cap, row = p._thumb.geometry(), p._name_lbl.geometry(), p._open_row_w.geometry()
    assert thumb.height() < S._PREVIEW_H, "the picture should have given way"
    assert cap.top() >= thumb.bottom(), f"caption {cap} is drawn over the picture {thumb}"
    assert row.top() >= cap.bottom(), f"Open buttons {row} are drawn over the caption {cap}"
    p.close()


def test_length_is_narrow_and_gap_fill_shares_the_smooth_row():
    """Bruce, 2026-12-17: 'wasted space'. The Length dropdown ran the full width of the window and
    Gap Fill had a row to itself beside an almost empty Smooth & Thicken row."""
    import star_trail_cleanr as S
    _app()
    p = _star_panel(True)
    p._mode_taper.setChecked(True)
    assert _fixed_h(p._len_cb), "Length must be only as wide as its words"
    assert p._gapfill_chk.parentWidget() is p._size_cb.parentWidget(), \
        "Gap Fill belongs on the Smooth & Thicken row"
