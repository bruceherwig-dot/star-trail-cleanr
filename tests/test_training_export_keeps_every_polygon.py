"""Every reviewed CVAT polygon must reach the training labels.

The v5 and v6 exports silently dropped thousands of short reviewed polygons (the old
60 px rule), so the model was taught that those trails were empty sky. These tests run
the real export and tiling scripts on made-up pictures with a stand-in for CVAT. No CVAT,
no T7 drive.
"""
import contextlib
import importlib.util
import io
import json
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent / "dataset_pipeline" / "scripts"
TASK = 999


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_pipeline_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _box(shape_id, frame, x, y, w, h, kind="polygon"):
    return {"id": shape_id, "type": kind, "frame": frame,
            "points": [x, y, x + w, y, x + w, y + h, x, y + h]}


def _export(shapes, root, jobs=1, run_main=False):
    """Run the export on three dark frames (the task's limit is the first two)."""
    mod = _load("cvat_to_masks")
    images = root / "images"
    images.mkdir()
    for stem in ("a", "b", "c"):
        cv2.imwrite(str(images / f"{stem}.jpg"), np.zeros((900, 1300, 3), np.uint8))

    def fake_cvat(path):
        if path.startswith("/api/jobs?"):
            return {"results": [{"id": n + 1} for n in range(jobs)]}
        if path.endswith("/data/meta"):
            return {"frames": [{"name": f"{s}.jpg"} for s in ("a", "b", "c")]}
        return {"shapes": shapes, "tracks": []}

    mod.cvat_get = fake_cvat
    mod.T7_LABELS = root / "labels"
    mod.TASK_CONFIG = {TASK: (str(images), 2)}

    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        if run_main:
            try:
                mod.main()
                result = 0
            except SystemExit as stop:
                result = stop.code
        else:
            result = mod.process_task(TASK)
    return result, said.getvalue(), root / "labels" / f"task_{TASK}"


def test_short_polygons_are_kept():
    shapes = [_box(1, 0, 100, 100, 20, 4),      # short white dash, the kind that was dropped
              _box(2, 0, 300, 300, 400, 6),     # long trail
              _box(3, 1, 50, 50, 8, 3)]         # very short
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = _export(shapes, Path(tmp))
        first = cv2.imread(str(out / "masks" / "a.png"), cv2.IMREAD_GRAYSCALE)
        second = cv2.imread(str(out / "masks" / "b.png"), cv2.IMREAD_GRAYSCALE)
        assert first is not None and first[102, 110] == 255, "short dash missing from the mask"
        assert first[303, 500] == 255
        assert second is not None and second[51, 54] == 255, "very short polygon missing"
        ids = [p["cvat_id"] for stem in ("a", "b")
               for p in json.loads((out / "poly_meta" / f"{stem}.json").read_text(encoding="utf-8"))]
        assert sorted(ids) == [1, 2, 3], ids


def test_marks_that_are_not_exported_are_listed():
    shapes = [_box(1, 0, 100, 100, 20, 4),
              _box(2, 0, 500, 500, 50, 50, kind="rectangle"),
              _box(3, 2, 100, 100, 20, 4)]      # third frame is past the limit of two
    with tempfile.TemporaryDirectory() as tmp:
        summary, _, _ = _export(shapes, Path(tmp))
    assert summary["reviewed"] == 1 and summary["drawn"] == 1, summary
    assert summary["past_limit"] == 1, summary
    assert summary["other_marks"] == {"rectangle": 1}, summary


def test_a_polygon_that_never_gets_drawn_fails_the_run():
    shapes = [_box(1, 0, 100, 100, 20, 4),
              _box(2, 0, 5000, 5000, 20, 4)]    # entirely off the picture
    with tempfile.TemporaryDirectory() as tmp:
        code, said, _ = _export(shapes, Path(tmp), run_main=True)
    assert code == 1, said
    assert "NOT drawn" in said, said


def test_a_task_with_a_second_job_fails_the_run():
    with tempfile.TemporaryDirectory() as tmp:
        code, said, _ = _export([_box(1, 0, 100, 100, 20, 4)], Path(tmp), jobs=2, run_main=True)
    assert code == 1, said
    assert "more than one job" in said, said


def test_a_clean_run_passes():
    with tempfile.TemporaryDirectory() as tmp:
        code, said, _ = _export([_box(1, 0, 100, 100, 20, 4)], Path(tmp), run_main=True)
    assert code == 0, said


def test_tiler_never_calls_a_tile_with_trail_empty():
    mod = _load("prepare_yolo_v5")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images = root / "images_in"
        masks = root / "labels" / f"task_{TASK}" / "masks"
        img_out, lbl_out = root / "img", root / "lbl"
        for d in (images, masks, img_out, lbl_out):
            d.mkdir(parents=True)
        cv2.imwrite(str(images / "a.jpg"), np.zeros((640, 1280, 3), np.uint8))
        mask = np.zeros((640, 1280), np.uint8)
        mask[100:106, 1275:1280] = 255   # 30 px sliver, only in the right-hand tile
        mask[300:303, 5:8] = 255         # 9 px speck, only in the left-hand tile
        cv2.imwrite(str(masks / "a.png"), mask)
        mod.T7_LABELS = root / "labels"
        mod.TASK_CONFIG = {TASK: (str(images), 1)}
        manifest = []
        with contextlib.redirect_stdout(io.StringIO()):
            summary = mod.tile_task(TASK, img_out, lbl_out, manifest, random.Random(1))

        by_x = {r["x1"]: r for r in manifest}
        assert 640 in by_x and by_x[640]["positive"], "the sliver tile lost its label"
        assert (lbl_out / f"{by_x[640]['name']}.txt").read_text(encoding="utf-8").startswith("0 ")
        assert 0 not in by_x, "a tile too faint to outline must be left out, not called empty"
        assert by_x[512]["positive"] is False and by_x[512]["trail_px"] == 0
        assert summary["left_out"] == 1, summary
