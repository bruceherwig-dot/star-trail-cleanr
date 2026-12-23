"""A folder that is almost all one file type (the vast majority, a 0.99 rule of thumb) leaves out any file of another type.

Learned 2026-12-23: a finished star trail picture (Trail_Master.tif) sat among 963 camera JPGs,
was counted as frame 964, and TURBO stopped with "Sizes of input arguments do not match".
The rule lives in modules/frame_list.dedupe_frames, so the Step 4 count, TURBO, DEEP CLEAN and
the timelapse (the GUI and the worker both come through it) always agree. Offline, no images.
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules.frame_list import (dedupe_frames, odd_type_split, odd_type_notice,  # noqa: E402
                                skipped_odd_type)


def _jpgs(n):
    return [f"/x/IMG_{i:04d}.jpg" for i in range(n)]


def test_one_stray_tiff_among_a_hundred_jpgs_is_left_out():
    paths = _jpgs(99) + ["/x/Trail_Master.tif"]
    kept = dedupe_frames(paths)
    assert len(kept) == 99 and "/x/Trail_Master.tif" not in kept


def test_a_small_or_mixed_folder_is_never_touched():
    assert len(dedupe_frames(_jpgs(3) + ["/x/a.tif"])) == 4, "75% is not the vast majority"
    assert len(dedupe_frames(_jpgs(60) + [f"/x/T{i}.tif" for i in range(40)])) == 100, "a real mix stays"
    assert len(dedupe_frames(_jpgs(98) + ["/x/a.tif", "/x/b.tif"])) == 100, "98% is not enough"


def test_jpg_and_jpeg_are_one_type_and_so_are_tif_and_tiff():
    paths = _jpgs(60) + [f"/x/J{i}.JPEG" for i in range(39)] + ["/x/s.tiff"]
    assert len(dedupe_frames(paths)) == 99
    paths = [f"/x/T{i}.tif" for i in range(60)] + [f"/x/U{i}.TIFF" for i in range(40)]
    assert len(dedupe_frames(paths)) == 100


def test_a_jpg_and_tiff_of_the_same_shot_still_count_as_one_frame():
    paths = _jpgs(100) + ["/x/IMG_0007.tif"]
    kept = dedupe_frames(paths, prefer_raw=False)      # the tiff wins the twin, then it is the odd type
    assert len(kept) == 100


def test_the_split_names_what_it_leaves_out_and_keeps_order():
    paths = _jpgs(99) + ["/x/A_Master.tif"]
    kept, odd = odd_type_split(paths)
    assert odd == ["/x/A_Master.tif"] and kept == _jpgs(99)
    assert odd_type_split(_jpgs(5)) == (_jpgs(5), [])


def test_the_notice_is_plain_and_says_which_files():
    assert odd_type_notice([]) == ""
    one = odd_type_notice(["Trail_Master.tif"])
    assert one == "Will skip 1 file that is not the same type as the rest: Trail_Master.tif"
    many = odd_type_notice(["a.tif", "b.tif", "c.tif", "d.tif", "e.tif"])
    assert many.startswith("Will skip 5 files") and "and 2 more" in many


def test_a_real_folder_scan_reports_the_skipped_file():
    with tempfile.TemporaryDirectory() as td:
        for p in _jpgs(120):
            (Path(td) / Path(p).name).write_bytes(b"x")
        (Path(td) / "Trail_Master.tif").write_bytes(b"x")
        assert skipped_odd_type(td) == ["Trail_Master.tif"]


def test_the_gui_shows_the_note_and_the_turbo_size_error_is_plain_and_wraps():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert "odd_type_notice" in src and "skipped_odd_type(folder)" in src
    assert "self._error_label.setWordWrap(True)" in src
    assert "sizes of input arguments do not match" in src
