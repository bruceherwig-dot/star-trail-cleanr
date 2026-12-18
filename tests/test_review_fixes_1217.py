"""Three fixes from the Codex review of v3.20 (2026-12-17). Offline."""
import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def _text(name):
    return (REPO / name).read_text(encoding="utf-8")


def test_a_stop_in_the_last_batch_is_not_reported_as_complete():
    src = _text("star_trail_cleanr.py")
    a = src.index("if self._graceful_stop_requested:\n                # Stop was chosen at an unreadable photo in the LAST batch")
    b = src.index('self.progress.emit(100, 100, "")', a)
    block = src[a:b]
    assert "self.stopped.emit(" in block and "return" in block, \
        "the stop is announced and the 'complete' path is skipped"
    assert "self.done.emit(" not in block, "a stop must never use the finished signal"
    # and it sits AFTER the batch loop, before the run_complete line
    assert src.index('_log_est("run_complete"', b) > b


def test_stop_at_any_point_uses_the_stopped_signal_never_the_finished_one():
    src = _text("star_trail_cleanr.py")
    # both stop points (before each batch, and after the last) emit `stopped`
    assert src.count("self.stopped.emit(") == 2
    assert "Run stopped after" not in src, "the old message sent through the finished signal is gone"
    assert "self.worker.stopped.connect(self._on_stopped)" in src


def test_the_stopped_screen_says_stopped_not_complete():
    src = _text("star_trail_cleanr.py")
    a = src.index("def _on_done(self, output_folder):")
    done = src[a:src.index("def _finished_bar_text", a)]
    assert 'setText("Run Stopped")' in done and 'setText("Cleaning Complete")' in done
    assert "#f0a030" in done, "the stopped bar is orange, not green"
    # the bar text and the end-of-run window follow the stop too
    assert src.count("self._finished_bar_text()") == 2
    assert 'f"Stopped: {_stop[0]} of {_stop[1]} frames cleaned"' in src
    b = src.index("def _finish_show(self):")
    show = src[b:src.index("def _stop_share_threads", b)]
    assert show.index("_stop_info") < show.index("_open_creator_window"), \
        "the stop check comes before the 'skies are scrubbed' window opens"
    assert "Run stopped" in show
    # a fresh run clears the stop
    assert "self._stop_info = None" in src


def test_the_crash_report_for_an_unreadable_file_carries_the_name_not_the_folder():
    src = _text("astro_clean_v5.py")
    a = src.index("def _capture_unreadable_file_to_sentry")
    body = src[a:src.index("\ndef ", a + 10)]
    assert 'set_extra("file_path"' not in body, "no folder path may be sent"
    assert 'set_extra("file_name", fp.name)' in body


def test_gap_fill_is_refused_on_uncleaned_originals_and_greyed_out_on_the_tab():
    import cv2
    import make_share_clip as M
    root = Path(tempfile.mkdtemp())
    try:
        src, cleaned = root / "orig", root / "cleaned"
        src.mkdir()
        cleaned.mkdir()
        for i in range(6):
            cv2.imwrite(str(src / f"f_{i}.jpg"), np.full((40, 60, 3), 90, np.uint8))
        try:
            M.make_star_trail(str(src), str(root / "t.jpg"), gap_fill=True,
                              match_cleaned=str(cleaned))
            raise AssertionError("Gap Fill on originals must be refused")
        except SystemExit as e:
            assert "GAP_FILL_NEEDS_CLEANED_FRAMES" in str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    tab = _text("star_trail_cleanr.py")
    assert "Gap Fill works on cleaned frames" in tab
    assert "self._gapfill_chk.setEnabled(on_cleaned)" in tab


def test_a_stopped_batch_is_not_counted_as_cleaned():
    src = _text("star_trail_cleanr.py")
    a = src.index("A batch the person stopped never cleaned anything")
    block = src[a:a + 600]
    assert "if not self._graceful_stop_requested:" in block
    assert "est_batches_done_frames += this_batch" in block


def test_the_crash_report_reader_text_never_carries_the_folder_path():
    import cv2
    import astro_clean_v5 as A
    from modules.io_safe import robust_imread_diag
    root = Path(tempfile.mkdtemp(prefix="jane_smith_photos_"))
    try:
        (root / "empty.tif").write_bytes(b"")
        (root / "notes.jpg").write_text("not an image", encoding="utf-8")
        for name in ("empty.tif", "notes.jpg", "missing.tif"):
            fp = root / name
            r = robust_imread_diag(str(fp), cv2.IMREAD_UNCHANGED)
            raw = str(r[1] if isinstance(r, tuple) else r)
            clean = A._scrub_paths_from_diag(fp, raw)
            assert str(root) not in clean and os.path.realpath(str(root)) not in clean
            assert "jane_smith_photos" not in clean, f"no folder name may survive; raw={raw!r} clean={clean!r}"
            assert name in clean, "the file name stays, for triage"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_windows_style_short_folder_form_is_scrubbed_too():
    """On Windows the reader text can quote the folder in its short 8.3 form, which is
    not the form the app holds for the same folder (found when the Windows build's test
    gate failed on v3.21-beta, 2026-12-17). Nothing path-shaped may survive."""
    import astro_clean_v5 as A
    fp = Path("/data/jane_smith_photos/IMG_0001.tif")
    for raw in ("cannot identify image file 'C:\\Users\\JANE~1\\AppData\\Local\\Temp\\tmp9\\IMG_0001.tif'",
                "imread_('c:/users/jane_smith/pictures/trip/IMG_0001.tif'): can't read header",
                "error in /Users/jane/Pictures/Lighthouse/IMG_0001.tif at byte 12"):
        clean = A._scrub_paths_from_diag(fp, raw)
        for leak in ("JANE", "jane", "Users", "users", "Pictures", "pictures", "AppData", "Lighthouse"):
            assert leak not in clean, f"{leak!r} survived in: {clean}"
        assert "IMG_0001.tif" in clean, "the file name stays, for triage"


def test_other_spellings_of_the_same_folder_are_scrubbed():
    """The folder can come back doubled-backslashed, forward-slashed, or in another casing."""
    import astro_clean_v5 as A
    from pathlib import PureWindowsPath
    fp = PureWindowsPath("C:/Users/Jane Smith/Pictures/jane_smith_photos_trip/IMG_0001.tif")
    for raw in ("cannot identify 'C:\\\\Users\\\\Jane Smith\\\\Pictures\\\\jane_smith_photos_trip\\\\IMG_0001.tif'",
                "cannot identify 'c:/users/jane smith/pictures/JANE_SMITH_PHOTOS_TRIP/IMG_0001.tif'",
                "error reading C:\\Users\\JANE~1\\Pictures\\jane_smith_photos_trip\\IMG_0001.tif at byte 5"):
        clean = A._scrub_paths_from_diag(fp, raw)
        for leak in ("jane", "Jane", "JANE", "Pictures", "pictures", "Users", "users"):
            assert leak not in clean, f"{leak!r} survived in: {clean!r}"
        assert "IMG_0001.tif" in clean
