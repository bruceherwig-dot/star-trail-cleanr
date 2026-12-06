"""Photos that are only in the cloud (Google Drive, OneDrive, Dropbox) are
recognised without opening them, and the app's scan says so in plain words."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules.io_safe import is_cloud_placeholder


def test_mac_dataless_flag_is_cloud():
    st = SimpleNamespace(st_flags=0x40000000 | 0x60)
    assert is_cloud_placeholder("x.jpg", _stat=st)


def test_windows_offline_attributes_are_cloud():
    for attr in (0x1000, 0x40000, 0x400000):
        st = SimpleNamespace(st_file_attributes=attr)
        assert is_cloud_placeholder("x.jpg", _stat=st), hex(attr)


def test_normal_file_is_not_cloud():
    st = SimpleNamespace(st_flags=0, st_file_attributes=0x20)
    assert not is_cloud_placeholder("x.jpg", _stat=st)
    st2 = SimpleNamespace()  # no flag fields at all (Linux)
    assert not is_cloud_placeholder("x.jpg", _stat=st2)


def test_real_local_file_is_not_cloud():
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        assert not is_cloud_placeholder(f.name)


def test_missing_file_is_not_cloud():
    assert not is_cloud_placeholder("/no/such/folder/none.jpg")


def test_scan_code_wires_cloud_everywhere():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    for needle in (
        "is_cloud_placeholder as _is_cloud",
        "still in the cloud, not on this",
        '"cloud": len(cloud_sorted)',
        "_skipped_cloud_count",
        'info.get("cloud", 0)',
        "were still in the cloud",
    ):
        assert needle in src, needle
