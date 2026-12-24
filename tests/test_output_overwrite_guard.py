"""An output folder that holds ANOTHER night's photos must be refused.

Codex review of v3.28 (2026-12-23): cleaned frames are written straight into the output folder
under their originals' names. The app refused an output folder that IS the photo folder, but
not a different folder of photos with matching camera names. Made-up files only.
"""
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _touch(folder, names):
    os.makedirs(folder, exist_ok=True)
    for n in names:
        Path(folder, n).write_bytes(b"x")


def test_another_nights_photos_with_the_same_names_are_flagged():
    from modules.io_safe import foreign_name_clashes
    with tempfile.TemporaryDirectory() as tmp:
        mine = [os.path.join(tmp, "tonight", f"IMG_{i:04d}.jpg") for i in range(1, 6)]
        other = os.path.join(tmp, "last_week")
        _touch(other, ["IMG_0002.JPG", "IMG_0003.tif", "IMG_0099.jpg", "notes.txt"])
        got = foreign_name_clashes(other, mine)
        assert sorted(got) == ["IMG_0002.JPG", "IMG_0003.tif"], got


def test_a_folder_the_app_made_earlier_is_fine_to_rerun_into():
    from modules.io_safe import foreign_name_clashes
    with tempfile.TemporaryDirectory() as tmp:
        mine = [os.path.join(tmp, "night", f"IMG_{i:04d}.jpg") for i in range(1, 4)]
        for marker in ("STC Extras", "cleanr_workspace", "masks"):
            out = os.path.join(tmp, "cleaned_" + marker.replace(" ", "_"))
            _touch(out, ["IMG_0001.jpg", "IMG_0002.jpg"])
            os.makedirs(os.path.join(out, marker))
            Path(out, marker, "run_log_2026-12-23.jsonl").write_bytes(b"{}")   # a clean really ran here
            assert foreign_name_clashes(out, mine) == [], marker


def test_a_folder_that_only_holds_a_saved_mask_does_not_count_as_ours():
    """Saving a foreground mask creates "STC Extras", so a mask alone must not unlock a folder
    of someone else's photos (Codex check of v3.29)."""
    from modules.io_safe import foreign_name_clashes
    with tempfile.TemporaryDirectory() as tmp:
        mine = [os.path.join(tmp, "night", "IMG_0001.jpg")]
        out = os.path.join(tmp, "last_week")
        _touch(out, ["IMG_0001.jpg"])
        _touch(os.path.join(out, "STC Extras"), ["foreground_mask.png"])
        assert foreign_name_clashes(out, mine) == ["IMG_0001.jpg"]
        _touch(os.path.join(tmp, "other"), ["IMG_0001.jpg", "STC Extras"])       # a FILE named like a marker
        assert foreign_name_clashes(os.path.join(tmp, "other"), mine) == ["IMG_0001.jpg"]
        os.makedirs(os.path.join(tmp, "third", "masks"))
        _touch(os.path.join(tmp, "third"), ["IMG_0001.jpg"])                      # an empty marker folder
        assert foreign_name_clashes(os.path.join(tmp, "third"), mine) == ["IMG_0001.jpg"]


def test_missing_empty_or_unrelated_output_folders_are_fine():
    from modules.io_safe import foreign_name_clashes
    with tempfile.TemporaryDirectory() as tmp:
        mine = [os.path.join(tmp, "night", "IMG_0001.jpg")]
        assert foreign_name_clashes(os.path.join(tmp, "nope"), mine) == []
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        assert foreign_name_clashes(empty, mine) == []
        _touch(os.path.join(tmp, "other"), ["holiday.jpg", ".hidden.jpg"])
        assert foreign_name_clashes(os.path.join(tmp, "other"), mine) == []


def test_the_run_check_uses_the_guard_before_writing_anything():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    block = src[src.index("def _validate"):]
    assert block.index("foreign_name_clashes(output") < block.index(".star_trail_cleanr_probe.tmp"), \
        "the clash check must run before the write probe creates or touches the output folder"
