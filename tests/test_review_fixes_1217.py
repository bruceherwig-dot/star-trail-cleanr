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
    assert "Run stopped after" in block and "return" in block, \
        "the stop is announced and the 'complete' path is skipped"
    # and it sits AFTER the batch loop, before the run_complete line
    assert src.index('_log_est("run_complete"', b) > b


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
