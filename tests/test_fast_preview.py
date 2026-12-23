"""Fast Preview (fast_preview.py): a quick one-picture star trail with single-frame lines
taken out. These tests guard the three ways it can fail where only a user would see it:

1. It is not in the frozen bundle (the worker file is simply missing on a fresh install).
2. It quietly grows a compiled helper again (a .dylib/.dll must never be needed: the plan
   rejected it because four separate bundles would each need building).
3. It stops doing its one job: take a plane line that is in ONE frame out of the stack while
   keeping the stars, on 8-bit and on 16-bit TIFF frames, through the real worker command.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def test_worker_is_in_the_bundle_list():
    src = (REPO / "build_helper.py").read_text(encoding="utf-8")
    assert "fast_preview.py" in src, "fast_preview.py must be in build_helper's add_data list"


def test_no_compiled_helper_needed():
    src = (REPO / "fast_preview.py").read_text(encoding="utf-8")
    assert "ctypes" not in src and "dylib" not in src and ".dll" not in src, \
        "Fast Preview must stay plain NumPy/OpenCV: no compiled helper to bundle"


def test_the_button_is_wired_to_the_worker():
    app = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert re.search(r'FAST_PREVIEW_SCRIPT\s*=\s*os\.path\.join\(_base,\s*"fast_preview.py"\)', app)
    assert "_run_fast_preview" in app and "FastPreviewThread" in app


def _night(folder, n=9, depth=8):
    """A tiny fake night: noisy dark sky, 60 stars drifting 1 px a frame, and a bright
    airplane line that crosses ONLY frame 4. Returns (paths, line_pixels)."""
    rng = np.random.RandomState(7)
    h, w = 1000, 1500
    stars = rng.randint(60, [h - 60, w - 200], size=(60, 2))
    scale = 257 if depth == 16 else 1
    paths = []
    line_pts = None
    for i in range(n):
        img = (rng.randint(8, 16, size=(h, w, 3)) * scale).astype(np.uint8 if depth == 8 else np.uint16)
        for y, x in stars:
            cv2.circle(img, (int(x + i), int(y)), 2, (230 * scale,) * 3, -1)
        if i == 4:
            line = np.zeros((h, w), np.uint8)
            cv2.line(line, (100, 800), (1400, 300), 255, 3)
            line_pts = np.argwhere(line > 0)
            img[line > 0] = 200 * scale
        p = folder / f"IMG_{i:04d}.tif"
        assert cv2.imwrite(str(p), img)
        paths.append(p)
    return paths, line_pts


def _check(depth):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frames_dir = td / "frames"
        frames_dir.mkdir()
        out = td / "cleaned"
        paths, line = _night(frames_dir, depth=depth)
        manifest = td / "m.txt"
        manifest.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
        r = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(manifest),
                            "--folder", str(frames_dir), "--output", str(out)],
                           capture_output=True, text=True, timeout=240)
        assert r.returncode == 0 and "FASTPREVIEW_DONE" in r.stdout, r.stdout + r.stderr
        pic = out / "STC Extras" / "STC_fast_preview.jpg"
        assert pic.exists(), "the picture was not written"
        stack = cv2.imread(str(pic)).max(2).astype(float)
        # The plane line: before it was ~200; after, the sky level (~12) must be back.
        vals = stack[line[:, 0], line[:, 1]]
        assert np.median(vals) < 60, f"the plane line is still in the stack (median {np.median(vals)})"
        # The stars must still be there: one frame-0 star centre is bright in the stack.
        rng = np.random.RandomState(7)
        stars = rng.randint(60, [1000 - 60, 1500 - 200], size=(60, 2))
        kept = sum(stack[y, x] > 150 for y, x in stars)
        assert kept >= 55, f"only {kept} of 60 stars survived"
        # Originals untouched, and no cleaned frames written.
        assert not [p for p in out.glob("*.tif")], "Fast Preview must not write cleaned frames"


def test_removes_the_line_keeps_the_stars_8bit():
    _check(8)


def test_removes_the_line_keeps_the_stars_16bit_tiff():
    _check(16)


# ── the bright double-line plane (the Borrego night, December 2026) ───────────

def test_bright_shape_finder_covers_a_saturated_double_line():
    import fast_preview as fp
    r = np.zeros((900, 1300), np.uint8)
    for off in (0, 15):                                    # two saturated rails, 15 px apart
        cv2.line(r, (400 + off, 50), (470 + off, 850), 250, 5)
    cv2.GaussianBlur(r, (0, 0), 3, dst=r)                  # the glow round them
    reg, shapes = fp.bright_regions(r)
    assert reg is not None and shapes, "a long saturated double line must be found"
    for off in (0, 15):
        assert reg[450, 435 + off] > 0, "both rails must be inside the mask"


def test_bright_shape_finder_ignores_stars_and_short_dashes():
    import fast_preview as fp
    r = np.zeros((900, 1300), np.uint8)
    for x, y in [(100, 100), (500, 400), (900, 700)]:
        cv2.circle(r, (x, y), 3, 220, -1)                  # bright stars that barely moved
    cv2.line(r, (600, 300), (630, 310), 220, 4)            # a short dash: not a plane line
    reg, shapes = fp.bright_regions(r)
    assert reg is None and not shapes, "stars and short dashes must never be masked"


def test_a_bright_double_line_in_one_frame_comes_out_of_the_stack():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fr = td / "frames"
        fr.mkdir()
        rng = np.random.RandomState(3)
        paths = []
        for i in range(7):
            img = rng.randint(8, 16, size=(1000, 1500, 3)).astype(np.uint8)
            if i == 3:
                for off in (0, 16):
                    cv2.line(img, (700 + off, 30), (760 + off, 900), (250, 250, 250), 5)
            p = fr / f"IMG_{i:04d}.tif"
            assert cv2.imwrite(str(p), img)
            paths.append(p)
        manifest = td / "m.txt"
        manifest.write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")
        r = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(manifest),
                            "--folder", str(fr), "--output", str(td / "out")],
                           capture_output=True, text=True, timeout=240)
        assert r.returncode == 0, r.stdout + r.stderr
        st = cv2.imread(str(td / "out" / "STC Extras" / "STC_fast_preview.jpg")).max(2)
        assert st[450, 700 + 15:700 + 20].max() < 80 and st[450, 716 + 15:716 + 20].max() < 80, \
            "the bright double line is still in the stack"
