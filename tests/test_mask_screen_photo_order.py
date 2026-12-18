"""The mask screen must list photos in the same order the cleaning run uses.

Found 2026-12-17 (Francesco Gerardi's folder: stelle-1.jpg, stelle-10.jpg, stelle-100.jpg ...).
The mask screen sorted names alphabetically, so the arrows went 1, 10, 100, 101 and the
sky seemed to jump and circle. The run counts numbers in names as numbers.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_unpadded_names_come_back_in_number_order():
    from modules.frame_list import ordered_frame_list_and_gaps
    d = Path(tempfile.mkdtemp())
    for i in (1, 2, 3, 9, 10, 11, 100, 101):
        (d / f"stelle-{i}.jpg").write_bytes(b"")
    frames, _ = ordered_frame_list_and_gaps(str(d))
    assert [Path(f).stem for f in frames] == [f"stelle-{i}" for i in (1, 2, 3, 9, 10, 11, 100, 101)]


def test_the_mask_screen_uses_that_ordering_not_a_plain_sort():
    src = (Path(__file__).resolve().parent.parent / "star_trail_cleanr.py").read_text(encoding="utf-8")
    i = src.index("def _open_mask_editor(self):")
    body = src[i:i + 2500]
    assert "ordered_frame_list_and_gaps(folder)" in body
    assert "frames = sorted(set(" not in body, "the mask screen went back to an alphabetical sort"
