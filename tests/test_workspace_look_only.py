"""Screens that only LOOK at the STC Extras folder must not create it, and the
screens that do write must say so plainly when the folder refuses.

Sentry PYTHON-1B, 2026-12-04: a folder macOS would not let us write to crashed
the app, because the one helper every screen used to get an "STC Extras" path
also created the folder, and nothing caught a refusal.
"""
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SRC = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")


def _wp():
    import star_trail_cleanr as stc
    return stc.workspace_path


def test_look_only_creates_nothing():
    with tempfile.TemporaryDirectory() as d:
        p = _wp()(d, "x.mp4", create=False)
        assert p.endswith("x.mp4")
        assert not os.path.exists(os.path.join(d, "STC Extras"))


def test_default_still_creates_the_folder():
    with tempfile.TemporaryDirectory() as d:
        _wp()(d, "x.mp4")
        assert os.path.isdir(os.path.join(d, "STC Extras"))


def test_a_folder_we_cannot_write_to_only_hurts_the_writer():
    if sys.platform == "win32":
        return  # Windows does not honour a read-only flag on a folder; nothing to prove
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return  # root ignores permissions; nothing to prove
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR)
        try:
            # looking is fine
            _wp()(d, "x.mp4", create=False)
            # writing refuses with an OSError the caller can catch
            try:
                _wp()(d, "x.mp4")
                raised = False
            except OSError:
                raised = True
            assert raised
        finally:
            os.chmod(d, stat.S_IRWXU)


def _body(name, span=2500):
    i = SRC.index(name)
    return SRC[i:i + span]


def test_looking_screens_use_look_only():
    for marker in ("def star_trail_in(", "def _star_trail_builds(",
                   "def _open_saved_folder(", "def _refresh_play_state("):
        seg = _body(marker, 4500)
        calls = re.findall(r"workspace_path\([^)]*\)", seg)
        assert calls, marker
        assert all("create=False" in c for c in calls), (marker, calls)


def test_render_button_catches_a_refused_folder():
    seg = _body("def _start_render(", 9000)
    assert "except OSError" in seg
    assert "Cannot save the timelapse" in seg
