"""Detections are held as small pieces, not whole-frame masks (2026-12-04).

A busy 22 MP frame held 1.1 to 1.6 GB of whole-frame detection masks that were
almost entirely empty. The small form must give the same pixels everywhere a
detection is read: the drawn mask, phantom pruning, polygon fitting and the raw
labeled map.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules import detect_pipeline as dp                                  # noqa: E402
from modules.detect_pipeline import PipelineState, StageConfig, _SyntheticPred  # noqa: E402


class _Log:
    def __init__(self):
        self.counts, self.events = {}, []

    def count(self, key, n=1):
        self.counts[key] = self.counts.get(key, 0) + n

    def event(self, reason, **detail):
        self.events.append((reason, detail))

    def decision(self, rule, action, bbox, why, result, **detail):
        self.events.append((rule, dict(detail, bbox=bbox)))


H, W, T = 700, 1100, 320


def _scene():
    """Bright trails (some crossing), one dotted phantom on empty sky, each detection
    made inside a tile, including a tile flush with the bottom-right corner."""
    rng = np.random.default_rng(11)
    img = np.full((H, W, 3), 20, np.uint8) + rng.integers(0, 3, (H, W, 3), dtype=np.uint8)
    shapes = []   # (tile row, tile col, tile-local boolean mask)

    def trail(ty, tx, a, b, width):
        cv2.line(img, (tx + a[0], ty + a[1]), (tx + b[0], ty + b[1]), (230, 230, 230), max(1, width - 3))
        m = np.zeros((T, T), np.uint8)
        cv2.line(m, a, b, 1, width)
        shapes.append((ty, tx, m.astype(bool)))

    trail(20, 30, (10, 40), (300, 90), 11)
    trail(20, 280, (10, 90), (310, 150), 11)
    trail(300, 600, (20, 20), (300, 280), 13)
    trail(300, 600, (20, 280), (300, 20), 13)
    trail(H - T, W - T, (40, 300), (319, 200), 11)
    dots = np.zeros((T, T), np.uint8)
    for x in range(10, 300, 6):
        dots[200:202, x:x + 3] = 1
    shapes.append((380, 20, dots.astype(bool)))
    return img, shapes


def _preds(shapes, small):
    out = []
    for i, (ty, tx, local) in enumerate(shapes):
        conf = 0.9 - 0.05 * i
        if small:
            out.append(_SyntheticPred.from_piece(local.copy(), ty, tx, (H, W), conf))
        else:
            full = np.zeros((H, W), bool)
            full[ty:ty + T, tx:tx + T] = local
            out.append(_SyntheticPred(full, conf, box=(ty, ty + T, tx, tx + T)))
    return out


def _run(small):
    img, shapes = _scene()
    cfg = StageConfig(prune_phantoms=True, peel_crossings=True)
    state = PipelineState(image=img, raw_detections=_preds(shapes, small))
    log = _Log()
    state = dp.stage_prune_phantoms(state, cfg, log)
    after_prune = [dp._pred_to_mask(p, H, W) for p in state.raw_detections]
    state = dp.stage_fit_polygons(state, cfg, log)
    return state, after_prune, log


def test_a_small_detection_draws_the_same_mask_as_a_full_one():
    _, shapes = _scene()
    for a, b in zip(_preds(shapes, True), _preds(shapes, False)):
        assert np.array_equal(dp._pred_to_mask(a, H, W), dp._pred_to_mask(b, H, W))
        assert np.array_equal(a.mask.bool_mask, b.mask.bool_mask)
        assert dp._pred_box(a, H, W) == dp._pred_box(b, H, W)


def test_pruning_and_fitting_give_the_same_answer_both_ways():
    s_state, s_masks, s_log = _run(True)
    f_state, f_masks, f_log = _run(False)
    assert s_log.counts.get("detections_dropped", 0) + s_log.counts.get("detections_trimmed", 0) > 0, \
        "nothing was pruned, so this compares too little"
    assert s_state.polygons, "no polygons, so this compares nothing"
    assert s_log.counts == f_log.counts
    assert len(s_masks) == len(f_masks)
    for a, b in zip(s_masks, f_masks):
        assert np.array_equal(a, b)
    assert s_state.polygons == f_state.polygons
    assert np.array_equal(s_state.final_mask, f_state.final_mask)


def test_pruning_keeps_small_detections_small():
    img, shapes = _scene()
    state = PipelineState(image=img, raw_detections=_preds(shapes, True))
    state = dp.stage_prune_phantoms(state, StageConfig(prune_phantoms=True), _Log())
    assert all(m is None for m in state.pred_masks), "a full-frame copy of a small detection was kept"
    assert all(dp._small_piece(p, H, W) is not None for p in state.raw_detections)


def test_the_raw_labeled_map_is_the_same_both_ways():
    import astro_clean_v5 as engine
    _, shapes = _scene()
    a = engine._raw_labeled_from_state(PipelineState(image=None, raw_detections=_preds(shapes, True)), H, W)
    b = engine._raw_labeled_from_state(PipelineState(image=None, raw_detections=_preds(shapes, False)), H, W)
    assert a.any() and np.array_equal(a, b)
