"""2026-12-14: nothing stopped the output folder being the photo folder itself, and
each cleaned frame is saved under its original's name, so the originals would be
written over. Both the window and the engine must refuse that folder."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from modules.io_safe import same_folder


def test_same_folder_sees_through_spelling_and_shortcuts():
    with tempfile.TemporaryDirectory() as d:
        photos = os.path.join(d, "photos")
        os.mkdir(photos)
        assert same_folder(photos, photos + os.sep)
        assert same_folder(photos, os.path.join(photos, "cleaned", ".."))
        assert not same_folder(photos, os.path.join(photos, "cleaned"))
        assert not same_folder(photos, d)
        assert not same_folder(photos, "")
        link = os.path.join(d, "shortcut")
        try:
            os.symlink(photos, link)
        except (OSError, NotImplementedError):
            return                      # Windows without the right to make links
        assert same_folder(photos, link)


def _run_engine(photos, output, extra=()):
    return subprocess.run(
        [sys.executable, str(REPO / "astro_clean_v5.py"), photos, "-o", output,
         "--model", "no_model.pt", *extra],
        capture_output=True, text=True, timeout=120, cwd=str(REPO))


def test_engine_refuses_the_photo_folder_and_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        frame = os.path.join(d, "IMG_0001.jpg")
        with open(frame, "wb") as f:
            f.write(b"original")
        res = _run_engine(d, d)
        assert res.returncode == 2, res.stdout + res.stderr
        assert "same folder as your photos" in res.stdout
        assert os.listdir(d) == ["IMG_0001.jpg"]
        assert Path(frame).read_bytes() == b"original"


def test_engine_refuses_the_folder_a_listed_frame_lives_in():
    with tempfile.TemporaryDirectory() as d:
        photos, other = os.path.join(d, "a"), os.path.join(d, "b")
        os.mkdir(photos), os.mkdir(other)
        manifest = os.path.join(d, "frames.txt")
        from modules.frame_list import write_manifest
        write_manifest(manifest, [os.path.join(other, "IMG_0001.jpg")])
        res = _run_engine(photos, other, ("--frame-manifest", manifest))
        assert res.returncode == 2, res.stdout + res.stderr
        assert "same folder as your photos" in res.stdout


def test_window_refuses_before_it_creates_or_writes_anything():
    src = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    body = src[src.index("    def _validate(self):"):]
    check = body.index("if same_folder(output, folder):")
    assert check < body.index("os.makedirs(output, exist_ok=True)")
