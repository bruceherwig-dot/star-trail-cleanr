"""A photo folder whose name has square brackets must list its OWN photos.

Codex review of v3.28 (2026-12-23), confirmed by running it: the folder path was fed into a
wildcard search, so a folder called "Night[1]" next to a folder "Night1" listed the OTHER
folder's photos, and a lone "Trip[A]" listed none. TURBO and the Step 4 list both use this scan.
"""
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _make(folder, names):
    os.makedirs(folder, exist_ok=True)
    for n in names:
        Path(folder, n).write_bytes(b"x")


def _names(paths):
    return sorted(os.path.basename(str(p)) for p in paths)


def test_a_bracketed_folder_lists_its_own_photos_not_a_siblings():
    from modules import frame_list as fl
    with tempfile.TemporaryDirectory() as tmp:
        br, sib = os.path.join(tmp, "Night[1]"), os.path.join(tmp, "Night1")
        _make(br, ["a1.jpg", "a2.jpg", "a3.jpg"])
        _make(sib, ["b1.jpg", "b2.jpg"])
        got = fl.ordered_frame_list_and_gaps(br)
        lst = got[0] if isinstance(got, tuple) else got
        assert _names(lst) == ["a1.jpg", "a2.jpg", "a3.jpg"], _names(lst)
        got = fl.ordered_frame_list_and_gaps(sib)
        lst = got[0] if isinstance(got, tuple) else got
        assert _names(lst) == ["b1.jpg", "b2.jpg"]


def test_a_lone_bracketed_folder_is_not_empty():
    from modules import frame_list as fl
    with tempfile.TemporaryDirectory() as tmp:
        alone = os.path.join(tmp, "Trip [A] (2)")      # only characters every system allows
        _make(alone, ["x1.jpg", "x2.jpg", "x3.jpg"])
        got = fl.ordered_frame_list_and_gaps(alone)
        lst = got[0] if isinstance(got, tuple) else got
        assert len(lst) == 3
        assert fl.skipped_odd_type(alone) == []


def test_the_odd_file_type_notice_works_in_a_bracketed_folder():
    from modules import frame_list as fl
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "Night [2]")
        _make(folder, [f"IMG_{i:04d}.jpg" for i in range(120)] + ["Final.tif"])
        assert fl.skipped_odd_type(folder) == ["Final.tif"]


def test_every_folder_scan_in_the_app_escapes_the_folder_name():
    import re
    for rel in ("modules/frame_list.py", "star_trail_cleanr.py", "modules/workspace.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        bad = re.findall(r"glob\.glob\(os\.path\.join\((?!glob\.escape)\w+, ", src)
        assert not bad, f"{rel} scans a folder without escaping its name: {bad}"
