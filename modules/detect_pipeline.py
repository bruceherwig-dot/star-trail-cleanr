"""
Detection pipeline (modular rebuild, started 2026-05-29).

Finds airplane and satellite trails in a single star-trail frame and returns a
polygon mask of every trail. This replaces the organically-grown
detect_trails.py + trail_grouper.py pair, which had become hard to reason about.

Design goals:
- Trust SAHI. The raw tiled detections are the signal. Filter as little as
  possible. The historical failure mode was over-filtering valid detections.
- Modular stages. Each stage is a separate function with a clear input/output
  contract and can be toggled on or off via StageConfig for isolated testing.
- Rich logging. Every gate and decision appends a structured record to the
  per-frame log so any miss can be diagnosed by reading the log, without a
  re-run.

Stage order:
  1. tiled_inference   SAHI tiled detection, skipping tiles fully covered by the
                       foreground mask.
  1b. prune_phantoms   Remove thin, dotted phantom detections that sit on empty
                       sky. OFF by default in StageConfig, but the live worker
                       turns it on. Runs between tiled_inference and fit_polygons.
  2. fit_polygons      Strip-based curved-trail polygon fit, one per detection
                       group.
  3. fallback_polys    Single-detection polygon for any group whose primary fit
                       covers under 70% of its detections.
  4. link_gaps         Join collinear polygon fragments separated by a small gap
                       (deterministic, tile-relative threshold).
  5. seam_second_pass  Targeted re-inference on the strip between two collinear
                       fragments when the gap is large and SAHI produced nothing
                       there (true seam gap, not a filter gap).
  6. suppress_fp       Drop static false positives by comparing against the same
                       region in neighbour frames.

The live app (astro_clean_v5.py) now uses this module as its detector, calling
detect_frame() per frame. The older detect_trails.detect_frame_polygon path is
retained only for the known_problems.jsonl regression tests and is no longer on
the shipping path.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import math

import cv2
import numpy as np
from skimage.measure import label as sklabel, regionprops as skregionprops

from .io_safe import robust_imread
from .box_mask import BoxMask
from . import step_timer as _st
from .crossing_splitter import split_crossing, has_crossing_evidence
from .crossing_peel import peel_split
from .trail_grouper import (
    group_detections, fit_polygon, fit_curved_group, _group_angle_spread,
    _try_split_parallel, _pred_to_mask, thin_fat_detections, bands_for_blob, ground_mark,
    uncovered_pieces, one_box, join_overlapping_groups, MAX_ANGLE_DEG, LEFTOVER_MIN_LEN_PX, LEFTOVER_OPEN_PX,
    GROUND_CHUNK_RATIO, GROUND_RIDGE_MIN,
    _CURVED_MIN_XSPAN, _CURVED_MIN_ANGLE_SPREAD, MIN_AREA, _REF_FRAME_PX,
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class StageConfig:
    """Per-stage on/off switches plus core tunables. Toggle a stage off to
    isolate behaviour during testing."""
    tiled_inference: bool = True
    fit_polygons: bool = True
    fallback_polys: bool = True
    link_gaps: bool = True
    seam_second_pass: bool = True
    suppress_fp: bool = True
    # Stage 1b: remove thin, dotted, "nothing under it" phantom detections the
    # model emits over empty sky. OFF by default so test suites see legacy
    # behaviour; the STC worker turns it on.
    prune_phantoms: bool = False
    # Dev-only: log each removed phantom's location to the run log for
    # hard-negative training-data mining. OFF for shipped users (it only adds
    # noise to their logs that never reaches us); the STC worker turns it on
    # only when running from source (Bruce's machine), not in the frozen bundle.
    log_phantom_negatives: bool = False
    # Final stage: drop polygons that outline the GROUND (a tree line or roof edge
    # just outside the rough foreground mask) rather than a trail: ground on one
    # side along the whole polygon and no bright line inside it. OFF by default so
    # test suites see legacy behaviour; the STC worker turns it on. Every drop is
    # written to the run log with its position and both scores.
    ground_filter: bool = False
    # Crossing peel (modules/crossing_peel.py): cut a tangle of crossing trails into one clean rectangle
    # per trail (K, L, V, T, three or more trails, parallel trails), tried BEFORE the older spine-and-tips
    # splitter. When it declines (not a crossing) the older splitter and rescue run exactly as before.
    # OFF by default so test suites see legacy behaviour; the STC worker turns it on. Every split is
    # written to the run log with its position, the line count and the angle between the arms.
    peel_crossings: bool = False

    # Core tunables (carried over from the old pipeline; revisit per stage).
    tile_size: int = 640
    overlap: float = 0.2
    fallback_coverage_threshold: float = 0.70
    skip_fully_masked_tiles: bool = True

    # Stage 2 filter gates.
    min_aspect: float = 2.0
    # The old "fat blob" gate dropped any wide detection whose fill fraction fell
    # below 62.5%. It was the prime suspect for the 143A8732 filter gap, so it is
    # OFF by default (trust SAHI). When off, detections it WOULD have dropped are
    # still logged so we can see its effect.
    fat_blob_gate: bool = False
    # Star-size rule (replaces the fixed pixel-area floor when both are set). Measured per set by
    # modules/star_size.measure_star_size: a detection is dropped only when it is NOT red, NOT longer than the
    # longest star and NOT fatter than a star. None = not measured (too few stars) -> the old area floor applies.
    star_len_px: Optional[float] = None
    star_width_px: Optional[float] = None


# --------------------------------------------------------------------------- #
# Per-frame logging
# --------------------------------------------------------------------------- #

@dataclass
class FrameLog:
    """Accumulates one structured record per frame: every stage that ran, every
    gate that fired, timings, and what each stage added or removed. Serialised
    to one JSONL line."""
    frame_name: str
    stages: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def stage(self, name: str) -> "StageLog":
        """Open a logging context for one stage. Use as a `with` block."""
        return StageLog(self, name)

    def to_jsonl(self) -> str:
        """Return this frame's record as a single JSONL line."""
        record = asdict(self)
        record["total_seconds"] = round(time.time() - self.started_at, 3)
        return json.dumps(record)


class StageLog:
    """Context manager that records one stage's timing, events, and counts into
    the parent FrameLog."""

    def __init__(self, parent: FrameLog, name: str):
        self.parent = parent
        self.name = name
        self.events: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self._t0 = 0.0

    def __enter__(self) -> "StageLog":
        self._t0 = time.time()
        return self

    def event(self, reason: str, **detail: Any) -> None:
        """Record a single gate/decision event, e.g. a detection that passed or
        was dropped and why."""
        self.events.append({"reason": reason, **detail})

    def decision(self, rule: str, action: str, bbox, why: str, result: str, **detail: Any) -> None:
        """Record one keep-or-toss decision in the standard four-part form, so a reader of the run log
        can tell WHAT happened, WHERE, WHY and WITH WHAT RESULT without opening any code:
          rule   = the name of the rule that decided (also stored under "reason")
          action = what it did: dropped, kept, thinned, added ...
          bbox   = [x0, y0, x1, y1] in full-frame pixels (None only when there is no single place)
          why    = plain words with the measured number and the cutoff it was judged against
          result = what became of the piece (gone, kept whole, N boxes ...)
        A guard test (tests/test_log_standard.py) fails if a decision event leaves one of these out."""
        self.event(rule, action=action,
                   bbox=None if bbox is None else [int(v) for v in bbox],
                   why=why, result=result, **detail)

    def count(self, key: str, n: int = 1) -> None:
        """Increment a named counter for this stage (e.g. 'passed', 'dropped')."""
        self.counts[key] = self.counts.get(key, 0) + n

    def __exit__(self, *exc: Any) -> None:
        self.parent.stages.append({
            "stage": self.name,
            "seconds": round(time.time() - self._t0, 3),
            "counts": self.counts,
            "events": self.events,
        })


# --------------------------------------------------------------------------- #
# Stage skeletons
#
# Each stage takes the running pipeline state and its StageLog, and returns the
# updated state. None contains real detection logic yet -- they pass through and
# log that they were stubbed. We fill these in one at a time after the structure
# is agreed.
# --------------------------------------------------------------------------- #

@dataclass
class PipelineState:
    """The data flowing between stages. Each stage reads and updates this."""
    image: np.ndarray
    foreground_mask: Optional[np.ndarray] = None
    raw_detections: list[Any] = field(default_factory=list)   # SAHI predictions
    # One full-frame mask per raw detection, in the same order, built ONCE and
    # handed between stages. Turning a detection into a mask is the single most
    # expensive thing either of the two big stages does (the AI stores an
    # outline, so asking for the mask redraws it across the whole frame), and
    # phantom pruning and polygon fitting were each building the same 53 masks
    # from the same detections, one after the other. An entry may be None,
    # meaning "not cached, work it out" -- a consumer must fall back, never
    # assume. Empty when no stage has populated it.
    pred_masks: list[Any] = field(default_factory=list)
    det_list: list[Any] = field(default_factory=list)         # filtered detection props
    groups: list[Any] = field(default_factory=list)           # grouped detection indices
    polygons: list[Any] = field(default_factory=list)         # fitted trail polygon corner sets
    polygon_segs: list[Any] = field(default_factory=list)     # one BoxMask per polygon (small piece + position), for repair
    final_mask: Optional[np.ndarray] = None                   # output mask
    star_dropped: list[Any] = field(default_factory=list)     # pieces the star-size rule dropped (bbox + coords), for the mover rescue
    stage_seconds: dict = field(default_factory=dict)         # {stage_name: seconds} for timing reporting
    stage_log: list = field(default_factory=list)             # per-stage records (seconds + counts + events) for the run log


# --- Stage 1 helpers (ported verbatim from the proven detect_trails.py path so
#     detection output matches the shipped app exactly) ---------------------- #

class _PredMaskWrap:
    """Tiny holder that exposes a boolean mask as `.bool_mask`, matching the
    attribute a real SAHI prediction's `.mask` has. Lets our home-grown
    detections be read by the same code paths that read SAHI output.

    Our own detections hold only their SMALL piece (`box_piece`) and where it sits
    (`origin`, the row and column of its corner) on a frame of size `full_shape`.
    A whole-frame mask per detection cost 22 MB each at 22 MP and 45 MB at 45 MP,
    1.1 to 1.6 GB per busy frame (measured 2026-12-04). `.bool_mask` still works:
    it draws the whole frame only when somebody asks, and does not keep it."""
    __slots__ = ("_full", "box_piece", "origin", "full_shape")
    def __init__(self, bm):
        self._full = bm
        self.box_piece = None
        self.origin = None
        self.full_shape = None

    @classmethod
    def from_piece(cls, piece, r0, c0, shape):
        wrap = cls(None)
        wrap.box_piece = piece
        wrap.origin = (int(r0), int(c0))
        wrap.full_shape = (int(shape[0]), int(shape[1]))
        return wrap

    @property
    def bool_mask(self):
        if self.box_piece is None:
            return self._full
        full = np.zeros(self.full_shape, dtype=bool)
        r0, c0 = self.origin
        ph, pw = self.box_piece.shape
        full[r0:r0 + ph, c0:c0 + pw] = self.box_piece
        return full


class _PredScoreWrap:
    """Tiny holder that exposes a confidence number as `.value`, matching the
    attribute a real SAHI prediction's `.score` has."""
    __slots__ = ("value",)
    def __init__(self, v):
        self.value = v


class _SyntheticPred:
    """Duck-type replacement for a SAHI ObjectPrediction (same .mask.bool_mask
    and .score.value interface)."""
    __slots__ = ("mask", "score", "box")
    def __init__(self, bool_mask, conf, box=None):
        self.mask = _PredMaskWrap(bool_mask)
        self.score = _PredScoreWrap(float(conf))
        # (r0, r1, c0, c1): an area known to hold every lit pixel of the mask (the
        # tile it came from). None when not known. See _pred_box.
        self.box = box

    @classmethod
    def from_piece(cls, piece, r0, c0, shape, conf):
        """A detection kept as its own small boolean piece with its corner at
        (r0, c0) on a frame of `shape`. Its box is the piece's own extent."""
        ph, pw = piece.shape
        pred = cls(None, conf, box=(int(r0), int(r0) + ph, int(c0), int(c0) + pw))
        pred.mask = _PredMaskWrap.from_piece(piece, r0, c0, shape)
        return pred


def _small_piece(pred, h: int, w: int):
    """(piece, r0, c0) for a detection held small on an (h, w) frame, else None.
    `piece` is boolean and covers exactly the detection's box."""
    m = getattr(pred, "mask", None)
    piece = getattr(m, "box_piece", None)
    if piece is None or m.full_shape != (h, w):
        return None
    return piece, m.origin[0], m.origin[1]


def _load_as_rgb(image):
    """Normalize a path or array (8/16-bit, gray/BGR/BGRA) to (rgb_uint8, h, w),
    or None on failure."""
    if isinstance(image, np.ndarray):
        img = image
    else:
        img = robust_imread(image, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3:
        if img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    return img, h, w


def _tile_starts(size, tile_size, stride):
    """Return tile start positions for one dimension, ensuring the final tile
    reaches the edge."""
    starts = []
    x = 0
    while x + tile_size <= size:
        starts.append(x)
        x += stride
    if not starts or starts[-1] + tile_size < size:
        # Floor at 0: when a whole dimension is smaller than the tile, size -
        # tile_size goes negative, which corrupts the crop bookkeeping and
        # crashes the mask paste. A sub-tile image becomes one padded tile.
        # No-op for any dimension >= tile_size.
        starts.append(max(0, size - tile_size))
    return starts


def _sahi_predict(model, img, tile_size, overlap):
    """Run SAHI tiled inference and return the raw prediction list. NMS is
    disabled (match threshold 1.1) so tile-edge fragments survive."""
    from sahi.predict import get_sliced_prediction
    result = get_sliced_prediction(
        image=img, detection_model=model,
        slice_height=tile_size, slice_width=tile_size,
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
        perform_standard_pred=False,
        postprocess_type="NMS",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=1.1,
        postprocess_class_agnostic=True,
        verbose=0,
    )
    return result.object_prediction_list


# How many tiles go to the graphics chip in one load. Until 2026-11-30 every
# tile of a frame went in ONE load: about 176 tiles for a 42 MP frame, which
# needed more than the ~10 GB a 16 GB MacBook Air lets the GPU use, and the
# whole batch died (Sentry PYTHON-1A, Sony 7968x5320 RAW, v2.94). Each tile is
# judged on its own, so the group size changes peak memory, not the result.
TILE_GROUP = 16


def _is_gpu_out_of_memory(exc) -> bool:
    """True for the graphics chip running out of memory: CUDA raises
    torch.OutOfMemoryError, Apple's MPS raises a plain RuntimeError whose text
    says 'out of memory'."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _free_gpu_memory():
    """Hand cached graphics memory back after a failed load. Never raises."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _predict_tiles(yolo, crops, conf, tile_size, group=None):
    """Run YOLO over `crops` in groups and return one result per crop, in order.

    If the graphics chip runs out of memory the group is halved and the same
    tiles are tried again; if even one tile will not fit, the rest of the run
    moves to the processor (slower, but the batch finishes instead of dying).
    Timer "detect.tiles" records calls, seconds, groups sent, and every
    shrink or processor fallback, so a memory squeeze shows in the run log."""
    group = max(1, int(group or TILE_GROUP))
    results = []
    i = 0
    on_processor = False
    with _st.step("detect.tiles") as s:
        s.count("tiles", len(crops))
        while i < len(crops):
            chunk = crops[i:i + group]
            try:
                if on_processor:
                    out = yolo.predict(source=chunk, conf=conf, verbose=False,
                                       imgsz=tile_size, device="cpu")
                else:
                    out = yolo.predict(source=chunk, conf=conf, verbose=False,
                                       imgsz=tile_size)
            except Exception as exc:
                if on_processor:
                    raise
                if not _is_gpu_out_of_memory(exc):
                    raise
                _free_gpu_memory()
                if group > 1:
                    group = max(1, group // 2)
                    s.count("gpu_out_of_memory_smaller_group")
                    print(f"  Graphics memory full: retrying with {group} "
                          f"tile(s) at a time.", flush=True)
                    continue
                s.count("gpu_out_of_memory_moved_to_processor")
                print("  Graphics memory full even for one tile: finishing "
                      "on the processor.", flush=True)
                print("STC_DEVICE:cpu", flush=True)
                on_processor = True
                group = max(1, int(TILE_GROUP))
                continue
            s.count("groups")
            results.extend(out)
            i += len(chunk)
    return results


def _sahi_predict_skip(model, img_rgb, tile_size, overlap, fg_mask):
    """Tiled YOLO inference that skips tiles fully covered by the foreground
    (sky) mask and blacks out the foreground inside any partially-covered tile
    before the model sees it.

    Inputs:
      model     -- the SAHI detection-model wrapper (its `.model` is the raw
                   ultralytics YOLO).
      img_rgb   -- the full frame as RGB uint8.
      tile_size -- side length of each square inference tile (px).
      overlap   -- fractional tile overlap (e.g. 0.2 = 20%); sets the stride.
      fg_mask   -- foreground/sky mask; non-zero marks ground/foreground to
                   ignore. Resized to the frame if it does not already match.

    Returns (predictions, n_skipped):
      predictions -- list of _SyntheticPred objects (one per kept mask segment),
                     each carrying its small boolean piece, where it sits on
                     the frame, and a confidence.
      n_skipped   -- count of tiles skipped because they were 100% foreground.

    Why it exists: this is the per-frame detection front door used by Stage 1
    when a foreground mask is present. Skipping all-foreground tiles saves
    inference time, and zeroing the foreground in mixed tiles stops YOLO from
    detecting "trails" on the ground (buildings, trees, telescope mounts).
    Ported to match the shipped detect_trails path exactly."""
    h, w = img_rgb.shape[:2]
    stride = int(tile_size * (1 - overlap))
    xs = _tile_starts(w, tile_size, stride)
    ys = _tile_starts(h, tile_size, stride)

    fm = fg_mask if fg_mask.shape == (h, w) else cv2.resize(
        fg_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    kept = []   # (tx, ty, crop_w, crop_h, bgr_crop)
    n_skipped = 0
    for ty in ys:
        for tx in xs:
            ty2 = min(h, ty + tile_size)
            tx2 = min(w, tx + tile_size)
            crop_h, crop_w = ty2 - ty, tx2 - tx
            if (fm[ty:ty2, tx:tx2] > 0).all():
                n_skipped += 1
                continue
            # ::-1 on the channel axis flips RGB -> BGR, the order ultralytics
            # YOLO expects; ascontiguousarray makes the reversed view a real
            # buffer the model can read.
            crop_bgr = np.ascontiguousarray(img_rgb[ty:ty2, tx:tx2, ::-1])
            # Black out the foreground BEFORE the model sees it -- the whole
            # point of the mask. Tile-skip only handles 100%-foreground tiles;
            # a partial-sky tile would otherwise let YOLO detect on the ground.
            fg_crop = fm[ty:ty2, tx:tx2]
            if fg_crop.shape == crop_bgr.shape[:2]:
                crop_bgr[fg_crop > 0] = 0
            if crop_h < tile_size or crop_w < tile_size:
                padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                padded[:crop_h, :crop_w] = crop_bgr
                crop_bgr = padded
            kept.append((tx, ty, crop_w, crop_h, crop_bgr))

    if not kept:
        return [], n_skipped

    # YOLO over every kept crop in small groups (the 5th tuple element is the
    # padded BGR tile). Order of `results` matches the order of `kept`.
    yolo = model.model
    conf_thresh = getattr(model, "confidence_threshold", 0.25)
    results = _predict_tiles(yolo, [t[4] for t in kept], conf_thresh, tile_size)

    preds = []
    for (tx, ty, crop_w, crop_h, _), r in zip(kept, results):
        if r.masks is None:
            continue
        confs = r.boxes.conf.tolist() if r.boxes is not None else []
        # Each detected segment is a polygon in TILE-local coords. Rasterise it
        # into a tile-sized mask and keep just that, with this tile's (tx, ty)
        # origin, so every detection still lives in one shared space.
        for seg_idx, seg_xy in enumerate(r.masks.xy):
            if len(seg_xy) < 3:   # need >=3 points to form a polygon
                continue
            seg_conf = float(confs[seg_idx]) if seg_idx < len(confs) else 0.0
            local_u8 = np.zeros((tile_size, tile_size), dtype=np.uint8)
            cv2.fillPoly(local_u8, [np.array(seg_xy, dtype=np.int32)], 1)
            # Clamp to the rows/cols actually available in the frame, so a tile
            # that runs past the edge never reaches outside it. No-op for
            # in-bounds tiles (gh==crop_h, gw==crop_w).
            gh = min(crop_h, h - ty)
            gw = min(crop_w, w - tx)
            piece = local_u8[:gh, :gw].astype(bool)   # a copy: the tile buffer is freed
            if piece.any():
                preds.append(_SyntheticPred.from_piece(piece, ty, tx, (h, w), seg_conf))

    if preds:
        _st.count("detect.mask_store", "detections", len(preds))
        _st.count("detect.mask_store", "kilobytes_held",
                  sum(p.mask.box_piece.nbytes for p in preds) // 1024)
        _st.count("detect.mask_store", "kilobytes_if_full_frame", len(preds) * h * w // 1024)
    return preds, n_skipped


def stage_tiled_inference(state: PipelineState, cfg: StageConfig,
                          log: StageLog, model: Any) -> PipelineState:
    """Stage 1: SAHI tiled inference, skipping fully foreground-masked tiles.
    Produces the raw, unfiltered SAHI predictions (the signal we trust)."""
    loaded = _load_as_rgb(state.image)
    if loaded is None:
        log.event("load_failed")
        return state
    img_rgb, h, w = loaded
    state.image = img_rgb

    if cfg.skip_fully_masked_tiles and state.foreground_mask is not None:
        preds, n_skipped = _sahi_predict_skip(
            model, img_rgb, cfg.tile_size, cfg.overlap, state.foreground_mask)
        log.count("tiles_skipped", n_skipped)
    else:
        preds = _sahi_predict(model, img_rgb, cfg.tile_size, cfg.overlap)

    state.raw_detections = preds
    log.count("raw_detections", len(preds))
    return state


def _piece_is_red(mask: np.ndarray, img, img_is_rgb: bool) -> bool:
    """True if the detection reads warm/red (an aircraft light). img must be the same size as mask."""
    if img is None or img.shape[:2] != mask.shape[:2]:
        return False
    from modules.red_light import _is_red
    return _is_red(mask, img[..., ::-1] if img_is_rgb else img)


def _props_with_log(mask: np.ndarray, cfg: StageConfig, log: StageLog,
                    skip_aspect: bool = False, frame_px=None,
                    img=None, img_is_rgb: bool = False, offset=(0, 0), dropped_out=None):
    """Region properties for one detection mask, or None if it fails a gate.
    Same gates as the shipped elongation filter, except the fat-blob gate is
    toggleable and every drop (and every fat-blob the gate would have killed)
    is logged with its reason.

    skip_aspect: when True, bypass the aspect-ratio (elongation) gate. Used for
    crossing-splitter output where the splitter already validated the pieces as
    real trail arms -- re-filtering by shape would kill short stubby tips.
    frame_px: total pixels of the FULL frame for area normalisation; pass when
    `mask` is a crop so thresholds match full-frame. Defaults to mask size.
    img / img_is_rgb: the frame pixels under `mask` (same size), used only for the red test of the star-size rule.
    offset: (row, col) of `mask`'s top-left corner in the full frame, so a logged drop carries a full-frame
    position even when `mask` is a crop.
    dropped_out: an optional list. A piece the star-size rule drops is appended to it as a dict (bbox and the
    piece's pixel coords in full-frame row, col), so a later step can check whether it moved (modules/mover_rescue)."""
    area_scale = (frame_px if frame_px else (mask.shape[0] * mask.shape[1])) / _REF_FRAME_PX
    min_area = MIN_AREA * area_scale
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    row_lo, row_hi = int(ys.min()), int(ys.max())
    col_lo, col_hi = int(xs.min()), int(xs.max())
    crop = mask[row_lo:row_hi + 1, col_lo:col_hi + 1]
    props = skregionprops(sklabel(crop))
    if not props:
        return None
    p = max(props, key=lambda x: x.area)
    minor = p.axis_minor_length
    use_star_rule = bool(cfg.star_len_px and cfg.star_width_px)
    # Where this piece sits in the full frame (x0, y0, x1, y1), for every drop logged below.
    _box = [col_lo + int(offset[1]), row_lo + int(offset[0]), col_hi + int(offset[1]), row_hi + int(offset[0])]
    if minor < 1:
        log.count("dropped_area")
        log.decision("drop", "dropped", _box,
                     "the piece is under 1 px wide, so it has no shape to judge",
                     "piece gone from this frame's detections",
                     gate="area", area=float(round(p.area, 1)), min_area=round(min_area, 1))
        return None
    if use_star_rule:
        # Keep a detection if it is red, longer than the longest star, or fatter than a star.
        # Only a small, thin, non-red piece (star-sized) is dropped.
        major = p.axis_major_length
        if major <= cfg.star_len_px and minor <= cfg.star_width_px and not _piece_is_red(mask, img, img_is_rgb):
            log.count("dropped_star_size")
            log.decision("drop", "dropped", _box,
                         "star-sized and not red: length %.0f px (cutoff %.0f) and width %.0f px (cutoff %.0f)"
                         % (major, cfg.star_len_px, minor, cfg.star_width_px),
                         "piece gone from this frame's detections",
                         gate="star_size", major=float(round(major, 1)), minor=float(round(minor, 1)),
                         star_len=round(cfg.star_len_px, 1), star_width=round(cfg.star_width_px, 1))
            if dropped_out is not None:
                dropped_out.append({"bbox": _box,
                                    "coords": np.column_stack((ys + int(offset[0]), xs + int(offset[1])))})
            return None
    elif p.area < min_area:
        log.count("dropped_area")
        log.decision("drop", "dropped", _box,
                     "area %.0f px is under the minimum %.0f px" % (p.area, min_area),
                     "piece gone from this frame's detections",
                     gate="area", area=float(round(p.area, 1)), min_area=round(min_area, 1))
        return None
    # With the star-size rule on, "fatter than a star" or "longer than a star" is the shape test; the old
    # roundness test would throw out short round plane lights the star rule just kept.
    if not skip_aspect and not use_star_rule and p.axis_major_length / minor < cfg.min_aspect:
        log.count("dropped_aspect")
        log.decision("drop", "dropped", _box,
                     "length over width is %.2f, under the minimum %.2f, so it is too round to be a trail"
                     % (p.axis_major_length / minor, cfg.min_aspect),
                     "piece gone from this frame's detections",
                     gate="aspect", aspect=round(p.axis_major_length / minor, 2))
        return None
    # "Fat blob" test: a detection is suspiciously fat when it is BOTH wide in
    # absolute terms (minor axis > ~50px, scaled to the frame size) AND wider
    # than ~1.6x its own pixel density (i.e. it does not thin out like a streak).
    # pixel_density ~ area-per-unit-length; fill_frac ~ how solidly it fills its
    # bounding ellipse. Real thin trails fail both conditions.
    pixel_density = p.area / max(p.axis_major_length, 1)
    fill_frac = p.area / (minor * max(p.axis_major_length, 1))
    is_fat = minor > 50 * math.sqrt(area_scale) and minor > 1.6 * pixel_density
    if is_fat:
        if cfg.fat_blob_gate:
            log.count("dropped_fat_blob")
            log.decision("drop", "dropped", _box,
                         "too fat and too solid to be a streak: width %.0f px (cutoff %.0f) and %.1fx its pixel density"
                         % (minor, 50 * math.sqrt(area_scale), minor / max(pixel_density, 1e-6)),
                         "piece gone from this frame's detections",
                         gate="fat_blob", minor=round(minor, 1), fill_frac=round(fill_frac, 3))
            return None
        log.count("kept_would_fail_fat_blob")
        log.decision("kept_would_fail_fat_blob", "kept", _box,
                     "the fat-blob gate is off; this piece would have failed it (width %.0f px)" % minor,
                     "kept and passed on to polygon fitting",
                     minor=round(minor, 1), fill_frac=round(fill_frac, 3))
    _, vecs = np.linalg.eigh(p.inertia_tensor)
    return {
        "centroid": np.array([p.centroid[0] + row_lo, p.centroid[1] + col_lo]),
        "u":        vecs[:, 0],
        "minor":    minor,
        "major":    p.axis_major_length,
        "area":     p.area,
        "coords":   np.column_stack((ys, xs)),
    }


# De-dup thresholds for redundant same-trail fragments (see _polys_and_segs_deduped).
_SEG_MERGE_CONTAINMENT = 0.90   # a polygon >=90% inside a bigger one is redundant
_SEG_MERGE_ANGLE       = 20.0   # deg: only treat as the same trail if angles agree


def _poly_angle(corners):
    """Orientation (degrees, 0-180) of a fitted polygon, from its longer edge."""
    c = np.asarray(corners, dtype=float)
    # Take the first two edges of the quad and keep the LONGER one -- that edge
    # runs along the trail, so its angle is the trail's orientation. mod 180
    # because a trail and its 180-degree flip are the same line.
    e01 = c[0] - c[1]
    e12 = c[1] - c[2]
    le = e12 if (e12[0] ** 2 + e12[1] ** 2) >= (e01[0] ** 2 + e01[1] ** 2) else e01
    return float(np.degrees(np.arctan2(le[1], le[0]))) % 180.0


def _angle_diff(a, b):
    """Smallest difference between two 0-180 orientations (handles the wrap)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _polys_and_segs_deduped_reference(polygons: list, h: int, w: int):
    """Rasterise each fitted polygon into its OWN binary mask, then drop away
    redundant same-trail fragments so repair runs once per real trail AND the
    viewer shows one outline per trail.

    Returns (kept_polygons, kept_segs): index-aligned lists, one uint8 mask
    (255=trail) per kept polygon. Star Bridge repair morphs each segment
    independently (repair_frame's polygon_segs path), and MaskViewR outlines each
    kept polygon, so what you see equals what gets repaired.

    De-dup: a polygon that sits >=90% INSIDE a BIGGER polygon of similar angle is
    a redundant piece of the same trail (the detector produced an extra fragment
    on a trail another polygon already covers). It is NOT a crossing arm -- those
    differ in angle and only overlap at the junction, never 90% contained -- so
    crossings and genuinely separate trails are left untouched. Each redundant
    piece has its pixels folded into the bigger polygon's segment, then the
    redundant polygon AND its segment are dropped. ZERO coverage loss: the union
    of the kept segments still equals the union of all original polygons, so the
    final mask is unchanged; only the wasted repair pass and the duplicate
    outline go away. A bbox-overlap gate keeps the pairwise check cheap.
    """
    # THE DEFINITION, kept so tests/test_polys_segs_dedupe_box.py can prove the faster
    # version below gives exactly the same polygons and masks. Not called by the engine.
    segs = []
    for corners in polygons:
        seg = np.zeros((h, w), dtype=np.uint8)
        pts = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(seg, [pts], 255)
        segs.append(seg)

    n = len(segs)
    if n < 2:
        return polygons, segs

    bmasks = [s > 0 for s in segs]
    areas = [int(b.sum()) for b in bmasks]
    angles = [_poly_angle(p) for p in polygons]
    # Per-polygon bbox (cheap axis reductions) to skip non-overlapping pairs.
    # len(bboxes) is the index of the polygon currently being processed (one
    # bbox is appended per iteration); an empty mask gets a None bbox.
    bboxes = []
    for b in bmasks:
        if areas[len(bboxes)] == 0:
            bboxes.append(None); continue
        rr = np.where(b.any(axis=1))[0]
        cc = np.where(b.any(axis=0))[0]
        bboxes.append((int(rr[0]), int(rr[-1]), int(cc[0]), int(cc[-1])))

    # Union-find: parent[x] points toward the representative of x's group.
    # _find walks to the representative, compressing the path as it goes so
    # later lookups are fast. Polygons that turn out to be the same trail get
    # unioned into one group below.
    parent = list(range(n))
    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # For every ordered pair (i, j) where j is the BIGGER polygon and the two
    # share an angle, measure how much of i sits inside j. If >=90% of i is
    # contained in j, i is a redundant fragment of j's trail -> union them.
    for i in range(n):
        if bboxes[i] is None:
            continue
        ri1, ri2, ci1, ci2 = bboxes[i]
        for j in range(n):
            if i == j or bboxes[j] is None or areas[j] <= areas[i]:
                continue
            if _angle_diff(angles[i], angles[j]) > _SEG_MERGE_ANGLE:
                continue
            # Intersect the two bounding boxes first; only count overlapping
            # pixels inside that shared rectangle (cheap), never the whole frame.
            rj1, rj2, cj1, cj2 = bboxes[j]
            r1 = max(ri1, rj1); r2 = min(ri2, rj2)
            c1 = max(ci1, cj1); c2 = min(ci2, cj2)
            if r1 > r2 or c1 > c2:
                continue  # bboxes do not overlap -> not contained
            inter = int((bmasks[i][r1:r2 + 1, c1:c2 + 1]
                         & bmasks[j][r1:r2 + 1, c1:c2 + 1]).sum())
            if inter / areas[i] >= _SEG_MERGE_CONTAINMENT:
                parent[_find(i)] = _find(j)
                break

    # Collect the final groups: members sharing a representative are one trail.
    comps = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)
    keep_flags = [True] * n
    for members in comps.values():
        if len(members) == 1:
            continue
        # Keep the largest polygon of the group; fold the rest into its mask.
        keep = max(members, key=lambda k: areas[k])
        for k in members:
            if k != keep:
                segs[keep] = np.maximum(segs[keep], segs[k])  # fold pixels in (coverage preserved)
                keep_flags[k] = False                          # drop the redundant fragment + its outline
    kept_polygons = [polygons[i] for i in range(n) if keep_flags[i]]
    kept_segs = [segs[i] for i in range(n) if keep_flags[i]]
    return kept_polygons, kept_segs


def _polys_and_segs_deduped(polygons: list, h: int, w: int):
    """Rasterise each fitted polygon into its OWN binary mask, then drop away
    redundant same-trail fragments so repair runs once per real trail AND the
    viewer shows one outline per trail.

    Returns (kept_polygons, kept_segs): index-aligned lists, one BoxMask
    (255=trail, only the polygon's own box is held) per kept polygon. Star Bridge
    repair morphs each segment independently (repair_frame's polygon_segs path),
    and MaskViewR outlines each kept polygon, so what you see equals what gets
    repaired.

    De-dup: a polygon that sits >=90% INSIDE a BIGGER polygon of similar angle is
    a redundant piece of the same trail (the detector produced an extra fragment
    on a trail another polygon already covers). It is NOT a crossing arm -- those
    differ in angle and only overlap at the junction, never 90% contained -- so
    crossings and genuinely separate trails are left untouched. Each redundant
    piece has its pixels folded into the bigger polygon's segment, then the
    redundant polygon AND its segment are dropped. ZERO coverage loss: the union
    of the kept segments still equals the union of all original polygons, so the
    final mask is unchanged; only the wasted repair pass and the duplicate
    outline go away. A bbox-overlap gate keeps the pairwise check cheap.

    SPEED: every area, extent and overlap is worked out inside the polygon's own
    box, never across the whole photograph. The old version compared and summed a
    full-frame mask per polygon: two lines took 6.3 of this function's 7.2 seconds
    on 6 busy RAW frames (554 polygons, measured 2026-11-17). A filled polygon
    cannot reach outside the bounding box of its own corners, so everything
    outside the box is zero and the counts are the same. The masks returned hold
    the same pixels as before, cut to that box. The old version is kept above as
    _polys_and_segs_deduped_reference, the definition the tests compare against
    (tests/test_polys_segs_dedupe_box.py).
    """
    segs = []
    boxes = []     # (y0, y1, x0, x1) inclusive, clipped to the frame; None if wholly outside it
    # One whole-frame drawing sheet, reused. Each polygon is drawn on it exactly as
    # before, its box is copied out and the box is wiped.
    sheet = np.zeros((h, w), dtype=np.uint8)
    for corners in polygons:
        pts = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(sheet, [pts], 255)
        # One pixel of margin on every side: cheap insurance, never a loss.
        bx0 = max(0, int(pts[:, 0, 0].min()) - 1)
        bx1 = min(w - 1, int(pts[:, 0, 0].max()) + 1)
        by0 = max(0, int(pts[:, 0, 1].min()) - 1)
        by1 = min(h - 1, int(pts[:, 0, 1].max()) + 1)
        box = None if (bx0 > bx1 or by0 > by1) else (by0, by1, bx0, bx1)
        boxes.append(box)
        if box is None:
            segs.append(BoxMask(np.zeros((0, 0), np.uint8), 0, 0, (h, w)))
        else:
            segs.append(BoxMask(sheet[by0:by1 + 1, bx0:bx1 + 1].copy(), by0, bx0, (h, w)))
            sheet[by0:by1 + 1, bx0:bx1 + 1] = 0

    n = len(segs)
    if n < 2:
        return polygons, segs

    areas = []
    bboxes = []    # tight extent of each mask (r1, r2, c1, c2), None for an empty mask
    for seg, box in zip(segs, boxes):
        if box is None:
            areas.append(0)
            bboxes.append(None)
            continue
        by0, by1, bx0, bx1 = box
        sub = seg.piece > 0
        area = int(sub.sum())
        areas.append(area)
        if area == 0:
            bboxes.append(None)
            continue
        rr = np.where(sub.any(axis=1))[0]
        cc = np.where(sub.any(axis=0))[0]
        bboxes.append((int(rr[0]) + by0, int(rr[-1]) + by0,
                       int(cc[0]) + bx0, int(cc[-1]) + bx0))
    angles = [_poly_angle(p) for p in polygons]

    # Union-find: parent[x] points toward the representative of x's group.
    # _find walks to the representative, compressing the path as it goes so
    # later lookups are fast. Polygons that turn out to be the same trail get
    # unioned into one group below.
    parent = list(range(n))
    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # For every ordered pair (i, j) where j is the BIGGER polygon and the two
    # share an angle, measure how much of i sits inside j. If >=90% of i is
    # contained in j, i is a redundant fragment of j's trail -> union them.
    for i in range(n):
        if bboxes[i] is None:
            continue
        ri1, ri2, ci1, ci2 = bboxes[i]
        for j in range(n):
            if i == j or bboxes[j] is None or areas[j] <= areas[i]:
                continue
            if _angle_diff(angles[i], angles[j]) > _SEG_MERGE_ANGLE:
                continue
            # Intersect the two bounding boxes first; only count overlapping
            # pixels inside that shared rectangle (cheap), never the whole frame.
            rj1, rj2, cj1, cj2 = bboxes[j]
            r1 = max(ri1, rj1); r2 = min(ri2, rj2)
            c1 = max(ci1, cj1); c2 = min(ci2, cj2)
            if r1 > r2 or c1 > c2:
                continue  # bboxes do not overlap -> not contained
            si, sj = segs[i], segs[j]
            inter = int(((si.piece[r1 - si.r0:r2 + 1 - si.r0, c1 - si.c0:c2 + 1 - si.c0] > 0)
                         & (sj.piece[r1 - sj.r0:r2 + 1 - sj.r0, c1 - sj.c0:c2 + 1 - sj.c0] > 0)).sum())
            if inter / areas[i] >= _SEG_MERGE_CONTAINMENT:
                parent[_find(i)] = _find(j)
                break

    # Collect the final groups: members sharing a representative are one trail.
    comps = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)
    keep_flags = [True] * n
    for members in comps.values():
        if len(members) == 1:
            continue
        # Keep the largest polygon of the group; fold the rest into its mask.
        keep = max(members, key=lambda k: areas[k])
        for k in members:
            if k != keep:
                segs[keep] = segs[keep].union(segs[k])         # fold pixels in (coverage preserved)
                keep_flags[k] = False                          # drop the redundant fragment + its outline
    kept_polygons = [polygons[i] for i in range(n) if keep_flags[i]]
    kept_segs = [segs[i] for i in range(n) if keep_flags[i]]
    return kept_polygons, kept_segs


def _log_thin_events(log, events):
    """Write the large-square fix's per-piece decisions (from thin_fat_detections) to the run log."""
    for e in events:
        log.decision(e["rule"], e["action"], e["bbox"], e["why"], e["result"])


def _fit_groups(det_list: list, groups: list, h: int, w: int, log=None):
    """Fit one polygon per group and rasterise them into a mask. Returns
    (final_mask, polygons). Curved fit is used when a group is long and bends;
    otherwise a single straight strip. Shared by stage 2 and the seam bridge so
    both produce identical polygons.

    After each group is fitted, any long piece of the group's own pixels that
    its polygons leave out gets a box of its own (see uncovered_pieces). With a
    log given, each box is counted ("leftover_polygons_added") and logged with
    its position."""
    final = np.zeros((h, w), dtype=np.uint8)
    polygons = []
    for grp in groups:
        all_coords = np.vstack([det_list[i]["coords"] for i in grp])
        x_span = int(all_coords[:, 1].max() - all_coords[:, 1].min())
        _curved = (x_span >= _CURVED_MIN_XSPAN
                   and _group_angle_spread(grp, det_list) >= _CURVED_MIN_ANGLE_SPREAD)
        if _curved:
            corner_sets = fit_curved_group(grp, det_list)
        else:
            corners, _, _ = fit_polygon(grp, det_list)
            corner_sets = [corners]
        if log is not None:
            log.decision("group_fitted", "kept",
                         [int(all_coords[:, 1].min()), int(all_coords[:, 0].min()),
                          int(all_coords[:, 1].max()), int(all_coords[:, 0].max())],
                         "%d touching detection(s) pointing the same way (within %.0f degrees) were fitted together"
                         % (len(grp), MAX_ANGLE_DEG),
                         "%d polygon(s), %s fit" % (len(corner_sets), "curved" if _curved else "straight"))
        whole = None if _curved else one_box(all_coords, corner_sets, h, w)
        if whole is not None:
            corner_sets = [whole]
            if log is not None:
                log.count("groups_given_one_box")
                xs_, ys_ = [q[0] for q in whole], [q[1] for q in whole]
                log.decision("one_box", "replaced", [min(xs_), min(ys_), max(xs_), max(ys_)],
                             "the fitted polygon left part of the detector's outline out, and the outline is one solid straight shape",
                             "one box around all of it")
        for corners in corner_sets:
            pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(final, [pts], 255)
            polygons.append(corners)
        for corners in uncovered_pieces(all_coords, corner_sets, h, w):
            pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(final, [pts], 255)
            polygons.append(corners)
            if log is not None:
                log.count("leftover_polygons_added")
                xs_, ys_ = [p[0] for p in corners], [p[1] for p in corners]
                (_, _), (_rw, _rh), _ = cv2.minAreaRect(np.array(corners, np.float32).reshape(-1, 1, 2))
                log.decision("leftover_polygon_added", "added", [min(xs_), min(ys_), max(xs_), max(ys_)],
                             "a piece of the group's own pixels %.0f px long (at least %d) and thicker than %d px "
                             "lay outside every fitted polygon" % (max(_rw, _rh), LEFTOVER_MIN_LEN_PX, LEFTOVER_OPEN_PX),
                             "got a box of its own, so the streak inside it is masked")
    return final, polygons


# --------------------------------------------------------------------------- #
# Stage 1b: phantom pruning
# --------------------------------------------------------------------------- #
# A "phantom" is a thin, dotted, usually perpendicular detection the model emits
# over EMPTY sky (a hair-thin spur off a trail tip, or a sparse dashed line in
# blank sky). Discriminator proven on real frames: it is a THIN part of the raw
# mask (survives subtracting the morphological opening, so it is not a solid
# trail body) AND has NO real light under it in the source (brightness barely
# above the local sky). Real trails and real crossings are solid + bright and
# sit on actual light, so they are never touched.
_PHANTOM_SIG = 12          # source must beat local sky by this to be a real streak
_PHANTOM_OPEN_R = 6        # parts thinner than ~2*R px are "thin" (spurs / lines)
_PHANTOM_MIN_INK = 12      # min phantom pixels in a bridged line
_PHANTOM_MIN_EXTENT = 40   # min bounding extent of a bridged line
_PHANTOM_KEEP_FRAC = 0.20  # drop a detection if < this fraction survives trimming
# Holding one full-frame mask per detection is a speed shortcut that costs memory in proportion
# to (detections x frame size): about 53 x 44 MP = 2.3 GB, which stays on the fast path. At 102 MP (a Fujifilm GFX100)
# the same 50 detections are 5 GB on top of everything else, and a v2.98 user's laptop ran out
# of memory right here (Sentry 2026-10-07). Past this many bytes the stage builds masks one at a
# time instead of keeping them all; the answers are identical, only the speed differs.
_PHANTOM_MASK_CACHE_BYTES = int(2.5 * 1024 ** 3)


def _max_channel_gray(image: np.ndarray) -> np.ndarray:
    """The brightest channel of each pixel, as an 8-bit grey image.

    Same values as image.max(2).astype(np.uint8). For an ordinary 8-bit colour
    frame the maximum of the three channel planes is worked out directly: 9 ms
    against 144 ms on a 22 MP frame (measured 2026-11-17), and 1.4 of the 8.3
    seconds phantom pruning took on 9 frames. Anything else (16-bit, one channel,
    more channels) keeps the original expression.
    """
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
        return np.maximum(np.maximum(image[:, :, 0], image[:, :, 1]), image[:, :, 2])
    return image.max(2).astype(np.uint8) if image.ndim == 3 else image.astype(np.uint8)


def _pred_box(pred, h: int, w: int):
    """A box (r0, r1, c0, c1) that contains every lit pixel of this detection's mask.

    Taken from the box the detection was made with (the tile it came from) when it
    carries one; otherwise worked out from the outline points the mask is drawn from.
    Either way no pass over the frame is needed. The filled shape can never reach past its own outline points,
    so the box is at least as big as the lit pixels (it may be a little bigger,
    which is harmless: callers only use it to skip empty frame area). Whenever the
    outline is not available, or the mask had to be resized to the frame, the box is
    the whole frame, which is always safe. Measured 2026-11-18: sweeping each of 949
    detections across the full frame twice took 4.3 of the 11 s phantom pruning took.
    """
    whole = (0, h, 0, w)
    try:
        hint = getattr(pred, "box", None)
        if hint is not None:
            r0, r1, c0, c1 = (int(v) for v in hint)
            r0, c0 = max(0, r0), max(0, c0)
            r1, c1 = min(h, r1), min(w, c1)
            return (r0, r1, c0, c1) if (r1 > r0 and c1 > c0) else (0, 0, 0, 0)
        m = pred.mask
        seg = getattr(m, "segmentation", None)
        if not seg:
            return whole
        fh, fw = int(m.full_shape[0]), int(m.full_shape[1])
        if (fh, fw) != (h, w):
            return whole
        pts = np.concatenate([np.array(q).reshape(-1, 2).round().astype(int) for q in seg])
        c0 = max(0, int(pts[:, 0].min()))
        c1 = min(w, int(pts[:, 0].max()) + 1)
        r0 = max(0, int(pts[:, 1].min()))
        r1 = min(h, int(pts[:, 1].max()) + 1)
        if r1 <= r0 or c1 <= c0:
            return (0, 0, 0, 0)
        return (r0, r1, c0, c1)
    except Exception:
        return whole


def _union_of_masks(masks, h: int, w: int, boxes=None) -> np.ndarray:
    """A 0/1 uint8 image that is 1 wherever any of the masks is non-zero.

    Same array as setting union[m > 0] = 1 for each mask in turn, but each mask
    is OR-ed in place (40 ms against 158 ms for 60 masks on a 22 MP frame,
    measured 2026-11-17) and the 0/1 image is made once at the end. None entries
    are skipped. Masks are (h, w) uint8, as _pred_to_mask returns. When boxes are
    given (one (r0, r1, c0, c1) per mask, each holding every lit pixel of its
    mask) only that part of each mask is OR-ed in; the answer is identical.
    """
    acc = np.zeros((h, w), np.uint8)
    for k, m in enumerate(masks):
        if m is None:
            continue
        if boxes is None:
            cv2.bitwise_or(acc, m, dst=acc)
        else:
            r0, r1, c0, c1 = boxes[k]
            if r1 > r0 and c1 > c0:
                a = acc[r0:r1, c0:c1]
                np.bitwise_or(a, m[r0:r1, c0:c1], out=a)
    return (acc > 0).astype(np.uint8)


def _union_pieces(union: np.ndarray, pieces) -> None:
    """OR the small-piece detections into the 0/1 `union` image, in place.
    `pieces` holds (piece, r0, c0) or None per detection."""
    for small in pieces:
        if small is None:
            continue
        piece, r0, c0 = small
        a = union[r0:r0 + piece.shape[0], c0:c0 + piece.shape[1]]
        np.bitwise_or(a, piece.view(np.uint8) if piece.flags["C_CONTIGUOUS"]
                      else piece.astype(np.uint8), out=a)


def _phantom_local_sky(gray: np.ndarray) -> np.ndarray:
    """Estimate the local sky level (the thin streak vanishes under a heavy
    median), at quarter resolution for speed, upsampled back."""
    sh, sw = max(1, gray.shape[0] // 4), max(1, gray.shape[1] // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 31)
    return cv2.resize(small, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)


def stage_prune_phantoms(state: PipelineState, cfg: StageConfig,
                         log: StageLog) -> PipelineState:
    """Stage 1b: remove thin, dotted phantom detections that sit on empty sky.

    WHAT IT IS FOR: the AI sometimes traces a faint dotted line across empty sky
    where there is no trail at all. Left alone, repair would paint over that
    stretch of sky for no reason. This stage finds those and removes them before
    anything downstream sees them.

    IF YOU ARE HERE FOR SPEED, READ THIS FIRST. This used to be the largest
    stage in detection, bigger than the AI inference itself (44% of detect on a
    44MP frame against 42% for inference), and it was invisible for months
    because the run summary had no row for it. Two rounds of work in August 2026
    took it to roughly a quarter of that: 10.30s to 4.25s over four 44MP frames.
    Both wins came from the same place, and neither changed a single output
    pixel:
      * per-component work now slices to the component's own bounding box,
        twice -- the label loop and the trim loop below it
      * detection masks are built ONCE per frame and shared with polygon
        fitting through state.pred_masks, instead of each stage building its own
    Whatever you try next, MEASURE BEFORE AND AFTER AND KEEP THE OUTPUT
    BYTE-IDENTICAL. This stage decides which detections are dropped, so a subtle
    change silently alters what gets cleaned, and nobody would see it until a
    user's sky came back wrong.

    Builds the union of the raw SAHI masks, keeps only the THIN parts (union
    minus its morphological opening) that have NO real light under them in the
    source, bridges those dots into lines, and removes only the elongated lines.
    The removed pixels are subtracted from every raw detection; a detection that
    loses almost all of its pixels is dropped entirely. Runs after tiled
    inference and before polygon fitting, so phantoms never reach the output or
    repair. Solid/bright real trails and real crossings are untouched."""
    preds = state.raw_detections
    if not preds:
        return state
    h, w = state.image.shape[:2]
    _tp = time.perf_counter()
    gray = _max_channel_gray(state.image)
    _st.add("phantom.grey_image", time.perf_counter() - _tp)
    _st.count("phantom.grey_image", "detections_in", len(preds))

    # Detections held as small pieces are never drawn full size. Only the others
    # (the SAHI path used when there is no foreground mask) need whole-frame masks.
    pieces = [_small_piece(p, h, w) for p in preds]
    n_full = sum(1 for s in pieces if s is None)
    lean = n_full * h * w > _PHANTOM_MASK_CACHE_BYTES
    if lean:
        # HUGE FRAME: never hold more than one detection's mask. The union is the same
        # either way; the masks are rebuilt below, and by the next stage, when needed.
        pred_masks = None
        _st.count("phantom.mask_build", "lean_one_at_a_time")
        _tp = time.perf_counter()
        acc = np.zeros((h, w), np.uint8)
        for p, small in zip(preds, pieces):
            m = None if small is not None else _pred_to_mask(p, h, w)
            if m is not None:
                r0, r1, c0, c1 = _pred_box(p, h, w)
                if r1 > r0 and c1 > c0:
                    a = acc[r0:r1, c0:c1]
                    np.bitwise_or(a, m[r0:r1, c0:c1], out=a)
            m = None
        union = (acc > 0).astype(np.uint8)
        del acc
        _union_pieces(union, pieces)
        _st.add("phantom.mask_build", time.perf_counter() - _tp)
    else:
        _tp = time.perf_counter()
        pred_masks = [None if small is not None else _pred_to_mask(p, h, w)
                      for p, small in zip(preds, pieces)]
        _st.add("phantom.mask_build", time.perf_counter() - _tp)
        _tp = time.perf_counter()
        boxes = [_pred_box(p, h, w) for p in preds]
        # The fast path needs a tile box; each detection without one is searched across the whole frame.
        _n_whole = sum(1 for b in boxes if b == (0, h, 0, w))
        _st.count("phantom.mask_merge", "boxed", len(boxes) - _n_whole)
        if _n_whole:
            _st.count("phantom.mask_merge", "whole_frame_fallback", _n_whole)
        union = _union_of_masks(pred_masks, h, w, boxes)
        _union_pieces(union, pieces)
        _st.add("phantom.mask_merge", time.perf_counter() - _tp)
    if union.sum() == 0:
        state.pred_masks = pred_masks if pred_masks is not None else []   # next stage builds
        return state

    _tp = time.perf_counter()
    sky = _phantom_local_sky(gray)
    real = (gray.astype(np.int16) - sky.astype(np.int16)) > _PHANTOM_SIG
    _st.add("phantom.sky_estimate", time.perf_counter() - _tp)
    _tp = time.perf_counter()
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (2 * _PHANTOM_OPEN_R + 1, 2 * _PHANTOM_OPEN_R + 1))
    core = cv2.morphologyEx(union, cv2.MORPH_OPEN, se)
    thin = (union > 0) & (core == 0)
    ph = (thin & (~real)).astype(np.uint8)
    _st.add("phantom.thin_parts", time.perf_counter() - _tp)
    # Only look at sky: never test or prune inside the foreground (sky-mask)
    # region, which also skips any tile that is 100% foreground.
    if state.foreground_mask is not None:
        fm = state.foreground_mask
        if fm.shape != (h, w):
            fm = cv2.resize(fm, (w, h), interpolation=cv2.INTER_NEAREST)
        ph[fm > 0] = 0
    if ph.sum() == 0:
        state.pred_masks = pred_masks if pred_masks is not None else []   # built already, or the next stage builds
        return state

    _tp = time.perf_counter()
    bridged = cv2.dilate(ph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(bridged)
    _st.add("phantom.bridge_and_label", time.perf_counter() - _tp)
    _st.count("phantom.bridge_and_label", "candidate_lines", max(0, n - 1))
    _tp = time.perf_counter()
    kill = np.zeros((h, w), bool)
    n_lines = 0
    phantom_records = []   # one per removed phantom line -> hard-negative training data
    for i in range(1, n):
        extent = max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
        # CHEAPEST TEST FIRST. A component that is too short is dropped without
        # touching a single pixel; only the survivors get examined.
        if extent < _PHANTOM_MIN_EXTENT:
            continue
        # WORK INSIDE THE COMPONENT'S OWN BOX, not across the whole frame.
        # This used to be `comp = (lab == i) & (ph > 0)`: two full-frame
        # comparisons per component. On a 44MP frame with 183 components that is
        # roughly 16 BILLION element operations to inspect blobs a few hundred
        # pixels across, and it was 57% of this stage -- itself the largest
        # stage in detection. The bounding box comes free from
        # connectedComponentsWithStats and the line above already reads it.
        # Same arithmetic, same result, a fraction of the memory traffic.
        x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        sub = (lab[y0:y0 + bh, x0:x0 + bw] == i) & (ph[y0:y0 + bh, x0:x0 + bw] > 0)
        ink = int(sub.sum())
        if ink < _PHANTOM_MIN_INK:
            continue
        kill[y0:y0 + bh, x0:x0 + bw] |= sub
        n_lines += 1
        if cfg.log_phantom_negatives:   # dev-only hard-negative mining
            cys, cxs = np.where(sub)
            cys = cys + y0
            cxs = cxs + x0
            phantom_records.append({
                "cx": int(cxs.mean()), "cy": int(cys.mean()),
                "bbox": [int(cxs.min()), int(cys.min()), int(cxs.max()), int(cys.max())],
                "area": ink,
                "note": "thin FP over empty sky; nothing to see here (hard negative)",
            })
    _st.add("phantom.judge_lines", time.perf_counter() - _tp)
    _st.count("phantom.judge_lines", "removed_as_phantom", n_lines)
    if not kill.any():
        state.pred_masks = pred_masks if pred_masks is not None else []   # built already, or the next stage builds
        return state

    _tp = time.perf_counter()
    new_preds = []
    new_masks = []
    n_dropped = n_trimmed = 0
    notkill = ~kill
    for _k, pred in enumerate(preds):
        small = pieces[_k]
        m = None
        if small is None:
            m = pred_masks[_k] if pred_masks is not None else _pred_to_mask(pred, h, w)
        if small is None and m is None:
            new_preds.append(pred)
            new_masks.append(None)
            continue
        # WORK INSIDE THE DETECTION'S OWN BOX. This loop used to sweep the WHOLE
        # photograph three times per detection: (m > 0).sum(), (m > 0) & notkill,
        # and trimmed.sum(). With 53 detections on a 44MP frame that is roughly
        # 7 billion element operations to weigh blobs a few hundred pixels
        # across, and it measured as a third of this stage. Every lit pixel is
        # inside the box by definition, so the counts are identical.
        #
        # THIS IS THE THIRD TIME THIS PATTERN HAS COST USERS -- sky_dots on
        # 2026-08-09, the component loop directly above on 2026-08-25, and this
        # one, which I walked straight past while fixing that one. See the sharp
        # edges list in ARCHITECTURE.md.
        # The box comes from the detection's outline points (see _pred_box): same
        # counts as the exact lit-pixel box, without two sweeps of the whole frame.
        # A detection whose box is empty or whose mask has no lit pixel is kept as is.
        r0, r1, c0, c1 = _pred_box(pred, h, w)
        window = None
        if r1 > r0 and c1 > c0:
            window = small[0] if small is not None else m[r0:r1, c0:c1]
        if window is None or not window.any():
            new_preds.append(pred)
            new_masks.append(None if lean else m)
            continue
        sub = window > 0
        orig = int(sub.sum())
        sub_kept = sub & notkill[r0:r1, c0:c1]
        kept = int(sub_kept.sum())
        if orig > 0 and kept < orig * _PHANTOM_KEEP_FRAC:
            n_dropped += 1
            continue
        if kept < orig:
            try:
                conf = float(pred.score.value)
            except Exception:
                conf = 0.5
            # The trimmed shape sits inside the box it was cut from, so it is kept
            # as that small piece (later stages look only there).
            new_preds.append(_SyntheticPred.from_piece(sub_kept, r0, c0, (h, w), conf))
            # Deliberately NOT cached: let the next stage derive this one the
            # normal way, so the cache can never disagree with what the pipeline
            # would have produced on its own.
            new_masks.append(None)
            n_trimmed += 1
        else:
            new_preds.append(pred)
            new_masks.append(None if lean else m)    # lean: let the next stage rebuild it

    state.raw_detections = new_preds
    state.pred_masks = new_masks
    _st.add("phantom.trim_detections", time.perf_counter() - _tp)
    _st.count("phantom.trim_detections", "dropped", n_dropped)
    _st.count("phantom.trim_detections", "trimmed", n_trimmed)
    log.count("phantom_lines", n_lines)
    log.count("detections_dropped", n_dropped)
    log.count("detections_trimmed", n_trimmed)
    if n_dropped or n_trimmed:
        log.event("phantoms_pruned", lines=n_lines, dropped=n_dropped, trimmed=n_trimmed)
    for rec in phantom_records:   # per-phantom location for hard-negative mining
        log.event("phantom_removed", **rec)
    return state


def stage_fit_polygons(state: PipelineState, cfg: StageConfig,
                       log: StageLog) -> PipelineState:
    """Stage 2: filter raw SAHI detections, group fragments that belong to the
    same trail, and fit a polygon per group (strip-based fit for curved trails).
    No gap bridging here -- that is a later, deliberate stage.

    WHAT COMES OUT: state.polygons (the corner sets a human would draw around
    each trail), state.polygon_segs (one mask per polygon, which repair walks),
    and state.final_mask (every trail pixel in one image). Everything after this
    point works from those, not from the AI's raw output.

    MASKS ARE BORROWED, NOT BUILT, where phantom pruning already made them (see
    PipelineState.pred_masks). This stage is the last reader, so it releases each
    mask as it takes it and clears the list at the end: holding all 53 of them to
    the end of the stage cost about 2.3 GB on a 44MP frame for no benefit. A
    cache entry of None, or a list whose length does not match the detections,
    means "build it here" -- the shortcut can never produce a different answer
    from doing the work."""
    preds = state.raw_detections
    h, w = state.image.shape[:2]
    final = np.zeros((h, w), dtype=np.uint8)
    if not preds:
        state.final_mask = final
        return state

    # Filter: crossing split -> parallel split -> gated props.
    # When the crossing splitter confirms a split (returns >1 piece), those
    # pieces bypass the aspect gate -- the splitter already validated them as
    # real trail arms. Short stubby tips would otherwise be killed.
    det_list = []
    _star_dropped = []          # pieces the star-size rule drops, kept for the mover rescue
    state.star_dropped = _star_dropped
    frame_px = h * w
    t_premask = t_scan = t_split = t_par = t_props = 0.0
    n_split_fired = 0
    n_kept_whole = 0
    rescued_blobs = []   # (crop_mask, row0, col0) of kept-whole crossing tangles
    # Reuse the masks phantom pruning already built for these same detections
    # rather than redrawing all 53 of them from their outlines a second time.
    # The lengths must match exactly or the pairing is meaningless, and a None
    # entry means "not cached" -- both fall back to building it here, so this is
    # only ever a shortcut, never a different answer.
    cached_masks = (state.pred_masks
                    if len(state.pred_masks) == len(preds) else [])
    for _i, pred in enumerate(preds):
        _t = time.perf_counter()
        m = cached_masks[_i] if cached_masks else None
        if cached_masks:
            # HAND THE MASK OVER, DO NOT KEEP A SECOND COPY OF THE LIST'S HOLD
            # ON IT. Sharing masks between the stages saves real time, but 53
            # detections on a 44MP frame is about 2.3 GB, and keeping all of it
            # alive until the stage ends is trading memory we may not have for
            # speed we already banked. Measured 2026-08-26: peak went UP after
            # the sharing change. `m` keeps this one alive for the iteration and
            # it is released when the next iteration rebinds m, so only one mask
            # is held at a time instead of all of them.
            cached_masks[_i] = None
        small = _small_piece(pred, h, w)
        if small is not None:
            m = small[0].astype(np.uint8) * 255       # the small piece only
        elif m is None:
            m = _pred_to_mask(pred, h, w)
        t_premask += time.perf_counter() - _t
        _st.add("fit.mask_build", time.perf_counter() - _t)
        if m is None:
            continue
        # Scan ONCE to find this detection's bounding box, then crop. The split
        # and props steps each re-scan, but now on the small crop instead of the
        # whole frame. frame_px=h*w keeps their area thresholds normalised to the
        # full frame, so the result is identical -- just without the redundant
        # full-frame scans. coords/centroid come back crop-local and are offset.
        # Find the bbox with axis reductions (np.any), not np.where: ~30x cheaper
        # (1.6ms vs 49ms on a 24MP mask) and the exact same box, so the crop and
        # all downstream results are byte-identical.
        _t = time.perf_counter()
        # The scan itself runs only inside the area the detection is known to sit in
        # (the tile it was made in; the whole frame when that is not known). The box
        # found is still the exact tightest one around the lit pixels, so the crop
        # handed on is identical. Measured 2026-11-18: the two whole-frame sweeps were
        # 1.9 of the 4.0 s this stage took on a 20-frame batch.
        br0, br1, bc0, bc1 = _pred_box(pred, h, w)
        _sm = m if small is not None else m[br0:br1, bc0:bc1]   # the box's own pixels
        rows = np.any(_sm, axis=1)
        if not rows.any():
            t_scan += time.perf_counter() - _t
            _st.add("fit.edge_scan", time.perf_counter() - _t)
            continue
        cols = np.any(_sm, axis=0)
        rr = np.where(rows)[0]
        cc = np.where(cols)[0]
        r0, r1 = int(rr[0]) + br0, int(rr[-1]) + br0
        c0, c1 = int(cc[0]) + bc0, int(cc[-1]) + bc0
        t_scan += time.perf_counter() - _t
        _st.add("fit.edge_scan", time.perf_counter() - _t)
        if (br0, br1, bc0, bc1) == (0, h, 0, w):
            _st.count("fit.edge_scan", "searched_whole_frame")     # no tile box known: the slow path
        else:
            _st.count("fit.edge_scan", "searched_tile_box")
        mc = _sm[r0 - br0:r1 + 1 - br0, c0 - bc0:c1 + 1 - bc0]
        off = np.array([r0, c0])
        _t = time.perf_counter()
        crossing_pieces = None
        if cfg.peel_crossings:
            # Crossing peel first: one rectangle per trail for K, L, V, T, 3+ trail and parallel tangles.
            # When it declines (a bend, a fork, a ragged chunk, too small) it returns the blob whole and
            # the older splitter below runs exactly as before.
            _tp = time.perf_counter()
            _peeled, _pinfo = peel_split(mc, frame_px=frame_px)
            _st.add("fit.peel_split", time.perf_counter() - _tp)
            _st.count("fit.peel_split", "blobs_tried")
            if len(_peeled) > 1:
                _st.count("fit.peel_split", "peeled_into_pieces", len(_peeled))
                crossing_pieces = _peeled
                log.count("crossings_peeled")
                log.decision("crossing_peel", "split", [c0, r0, c1, r1],
                             "the model's outline holds %d straight lines (trail width about %s px) and the "
                             "arms point %s degrees apart, or the blob shows real crossing evidence"
                             % (_pinfo["lines"], _pinfo["trail_width"], _pinfo["arm_angle_apart"]),
                             "cut into %d piece(s), one rectangle per trail" % len(_peeled),
                             area=int((mc > 0).sum()))
        if crossing_pieces is None:
            _tp = time.perf_counter()
            crossing_pieces = split_crossing(mc, frame_px=frame_px)
            _st.add("fit.split_crossing", time.perf_counter() - _tp)
            _st.count("fit.split_crossing", "blobs_tried")
        t_split += time.perf_counter() - _t
        is_confirmed_crossing = len(crossing_pieces) > 1
        if is_confirmed_crossing:
            _st.count("fit.split_crossing", "confirmed_crossings")
            n_split_fired += 1
        else:
            # Crossing rescue: multi-touch tangles (3+ trails through one blob)
            # defeat the spine+tips split, so split_crossing returns the blob
            # whole -- and a squat unsplit tangle then dies at the aspect gate,
            # deleting every real trail the model found inside it (143A8819:
            # all four trails masked at 0.81 confidence, all dropped). If the
            # blob still shows the splitter's own crossing evidence (2+ line
            # directions at a real angle, thin-trail fill that a flood can't
            # have), keep the model's mask EXACTLY as-is: the blob's own pixels
            # are painted into the final mask after polygon fitting (a tangle
            # has no faithful simple polygon -- a fitted quad both over-covers
            # and trims arms). The repair cleans a whole tangle fine -- it
            # borrows sky by star tracking and needs no per-trail separation.
            _t = time.perf_counter()
            _has_ev = has_crossing_evidence(mc, frame_px=frame_px)
            _st.add("fit.crossing_evidence", time.perf_counter() - _t)
            if _has_ev:
                _st.count("fit.crossing_evidence", "kept_whole")
                n_kept_whole += 1
                log.count("crossings_kept_whole")
                log.decision("crossing_kept_whole", "kept", [c0, r0, c1, r1],
                             "the model's outline shows two or more line directions at a real angle (a crossing "
                             "or tangle), which the splitter cannot cut into simple pieces",
                             "kept as one outline for now; see the crossing_bands event for what it was cut into",
                             area=int((mc > 0).sum()))
                rescued_blobs.append(((mc > 0).astype(np.uint8), r0, c0))
                t_split += time.perf_counter() - _t
                continue
            t_split += time.perf_counter() - _t
        for cm in crossing_pieces:
            _t = time.perf_counter()
            parallel_pieces = _try_split_parallel(cm, frame_px=frame_px)
            t_par += time.perf_counter() - _t
            _st.add("fit.parallel_split", time.perf_counter() - _t)
            if len(parallel_pieces) > 1:
                _st.count("fit.parallel_split", "split_into_pieces", len(parallel_pieces))
            for em in parallel_pieces:
                _t = time.perf_counter()
                props = _props_with_log(em, cfg, log,
                                        skip_aspect=is_confirmed_crossing,
                                        frame_px=frame_px,
                                        img=state.image[r0:r1 + 1, c0:c1 + 1],
                                        img_is_rgb=True,   # state.image is the RGB copy made at tiled inference
                                        offset=(r0, c0), dropped_out=_star_dropped)
                t_props += time.perf_counter() - _t
                _st.add("fit.props", time.perf_counter() - _t)
                _st.count("fit.props", "kept" if props is not None else "dropped")
                if props is not None:
                    props["coords"] = props["coords"] + off
                    props["centroid"] = props["centroid"] + off
                    props["conf"] = float(
                        getattr(getattr(pred, "score", None), "value", 0.0) or 0.0)
                    det_list.append(props)
    log.count("detections_passed", len(det_list))
    log.count("crossings_split", n_split_fired)
    # Per-step timing so the log shows what fired and how long (no probes needed).
    log.event("substep_timing", pred_to_mask_s=round(t_premask, 3),
              bbox_scan_s=round(t_scan, 3),
              split_crossing_s=round(t_split, 3),
              parallel_split_s=round(t_par, 3), props_s=round(t_props, 3))
    if not det_list and not rescued_blobs:
        state.det_list = det_list
        state.final_mask = final
        return state

    # Fat junction pieces (an X or V of thin lines read as one wide blob) would
    # become one big box ("large square") or a stray box between the real trails.
    # Cut them to thin bands, or drop them when thin neighbours already cover them.
    _thin_events = []
    _t = time.perf_counter()
    det_list, _thin = thin_fat_detections(det_list, h, w, events=_thin_events)
    _st.add("fit.thin_fat", time.perf_counter() - _t)
    for _k, _n in _thin.items():
        if _n:
            log.count("fat_" + _k, _n)
            _st.count("fit.thin_fat", _k, _n)
    _log_thin_events(log, _thin_events)

    # Group collinear, touching fragments into trails.
    _t = time.perf_counter()
    groups = group_detections(det_list) if det_list else []
    t_group = time.perf_counter() - _t
    _st.add("fit.group", t_group)
    _st.count("fit.group", "groups_made", len(groups))
    log.count("groups", len(groups))

    # One airplane's two sides share a group. Done here, not inside _fit_groups, so state.groups and
    # the seam pass see the same groups that were fitted.
    _n = len(groups)
    groups = join_overlapping_groups(det_list, groups, h, w)
    log.count("overlapping_groups_joined", _n - len(groups))

    # Fit one polygon per group (curved fit when the group is long and bends).
    _t = time.perf_counter()
    final, polygons = _fit_groups(det_list, groups, h, w, log=log)
    t_fit = time.perf_counter() - _t
    _st.add("fit.poly_fit", t_fit)
    log.event("fit_timing", group_s=round(t_group, 3), poly_fit_s=round(t_fit, 3))

    # Rescued crossing tangles enter the final mask as their EXACT model
    # pixels, with the blob's (lightly simplified) contour standing in as the
    # polygon so repair and the viewers treat it like any other region. This
    # keeps every arm the model masked (the fitted-quad path trimmed the 8819
    # vertical stub) without the quad's fat over-coverage.
    # When the tangle has two or more clear line directions it is painted as one
    # thin band per line (and a rectangle per band) instead of one fat blob.
    _t_resc = time.perf_counter()
    for _mb, _rb, _cb in rescued_blobs:
        _bands = bands_for_blob(_mb)
        _bbox = [_cb, _rb, _cb + _mb.shape[1] - 1, _rb + _mb.shape[0] - 1]
        if _bands:
            log.decision("crossing_bands", "thinned", _bbox,
                         "the kept-whole crossing has two or more line directions; one band per direction, "
                         "plus a band for any long outline piece no band covers",
                         "cut into %d thin band(s), each painted into the cleaning mask" % len(_bands))
            for _pb in _bands:
                final[_rb:_rb + _pb.shape[0], _cb:_cb + _pb.shape[1]][_pb > 0] = 255
                _ys, _xs = np.nonzero(_pb)
                _box = cv2.boxPoints(cv2.minAreaRect(
                    np.column_stack([_xs, _ys]).astype(np.float32)))
                polygons.append(
                    (_box + np.array([_cb, _rb])).round().astype(int).tolist())
            continue
        log.decision("crossing_bands", "kept", _bbox,
                     "the kept-whole crossing did not split into two usable line directions",
                     "painted into the cleaning mask as the model's exact outline")
        final[_rb:_rb + _mb.shape[0], _cb:_cb + _mb.shape[1]][_mb > 0] = 255
        _cnts, _ = cv2.findContours(_mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for _cn in _cnts:
            if cv2.contourArea(_cn) < 50:
                continue
            _cn = cv2.approxPolyDP(_cn, 2.0, True).reshape(-1, 2)
            if len(_cn) < 3:
                continue
            polygons.append((_cn + np.array([_cb, _rb])).tolist())
    if rescued_blobs:
        _st.add("fit.rescued_bands", time.perf_counter() - _t_resc)
        _st.count("fit.rescued_bands", "blobs", len(rescued_blobs))

    _t_fin = time.perf_counter()
    log.count("polygons", len(polygons))
    log.count("mask_components",
              max(0, cv2.connectedComponents(
                  (final > 0).astype(np.uint8))[0] - 1))
    state.det_list = det_list
    state.groups = groups
    # The shared masks have served their purpose: this is the last stage that
    # reads them, so let the memory go rather than carrying it through the rest
    # of the pipeline and back out to the caller.
    state.pred_masks = []
    state.polygons, state.polygon_segs = _polys_and_segs_deduped(polygons, h, w)
    state.final_mask = final
    _st.add("fit.finish", time.perf_counter() - _t_fin)
    return state


def stage_fallback_polys(state: PipelineState, cfg: StageConfig,
                         log: StageLog) -> PipelineState:
    """Stage 3: single-detection polygon for any group under the coverage
    threshold."""
    log.event("stub", note="fallback_polys not yet implemented")
    return state  # TODO: implement


def stage_link_gaps(state: PipelineState, cfg: StageConfig,
                    log: StageLog) -> PipelineState:
    """Stage 4: join collinear polygon fragments separated by a small gap."""
    log.event("stub", note="link_gaps not yet implemented")
    return state  # TODO: implement


# --- Stage 5 helpers: seam-gap bridge by re-inference ----------------------- #
#
# The shipped pipeline bridged seam gaps GEOMETRICALLY: if two fragments passed
# six similarity gates it merged them with no proof a trail spans the gap. That
# is what over-joins two genuinely separate trails (143A8740). Here the six
# gates are only a cheap pre-filter to decide WHERE to look; the bridge is made
# only when a fresh inference tile centered in the gap produces a detection that
# actually connects the two fragments. The model, not geometry, decides.

_BRIDGE_MAX_GAP   = 550    # px: max tip-to-tip distance to attempt a bridge
_BRIDGE_MAX_ANGLE = 12.0   # degrees: PCA on fragment blobs is noisy
_BRIDGE_MAX_WIDTH = 3.0     # ratio: same as grouper width gate
_BRIDGE_TIP_ANGLE = 20.0   # degrees: tip-to-tip vector must align with trail dir
_BRIDGE_CLIP_TOL  = 3       # px: facing edge must be within this of the seam line


def _group_tips(grp, det_list):
    """Find the two end points (tips) of a grouped trail and its overall
    direction.

    Inputs:
      grp      -- list of indices into det_list belonging to one trail group.
      det_list -- the full detection list; each entry has pixel `coords`, a
                  unit direction `u`, and an `area`.

    Returns (tip_min_rc, tip_max_rc, u_avg) as (row, col) arrays:
      tip_min / tip_max -- the two ends of the trail along its main axis.
      u_avg             -- area-weighted average unit direction of the group.

    Why it exists: Stage 5's seam bridge needs each fragment's two ends so it
    can measure tip-to-tip gaps between fragments. Used by _find_gap_bridge_tiles."""
    all_dets = [det_list[i] for i in grp]
    all_coords = np.vstack([d["coords"] for d in all_dets])
    # Average the per-detection directions, weighted by area, but flip any that
    # point the opposite way first (u and -u describe the same line) so they
    # reinforce instead of cancelling.
    u_sum = np.zeros(2)
    for d in all_dets:
        u = d["u"] if u_sum.dot(d["u"]) >= 0 else -d["u"]
        u_sum += u * d["area"]
    u_avg = u_sum / np.linalg.norm(u_sum)
    # Project every pixel onto the trail axis; the min and max projections mark
    # the two tips. t_c centres the projection on the centroid so the tips are
    # returned as actual row-col points back on the trail line.
    centroid = all_coords.mean(axis=0)
    t_c = float(centroid @ u_avg)
    t = all_coords @ u_avg
    tip_min = centroid + (float(t.min()) - t_c) * u_avg
    tip_max = centroid + (float(t.max()) - t_c) * u_avg
    return tip_min, tip_max, u_avg


def _find_gap_bridge_tiles(groups, det_list, h, w, tile_size):
    """Find pairs of trail fragments that are really one trail broken by a gap.

    Returns two lists:
      tiles      -- [(gi, gj, tile_x, tile_y), ...]: one re-inference tile per
                    qualifying pair, centered on the gap. This only chooses
                    WHERE to re-infer; it does not bridge.
      gap_misses -- [{cx, cy, tile, gap_px, frag_a_bbox, frag_b_bbox}, ...]: one
                    record per qualifying pair describing WHERE the detector
                    missed. A pair only qualifies after the geometric criteria
                    (matching angle, matching width, co-linear tips, a tile seam
                    inside the gap, tip-to-tip vector aligned with the trail)
                    prove the two fragments are a single real trail. So every
                    record is a spot where a real trail exists but the model
                    produced no detection in between -- a genuine model miss.
                    These are captured as TRAINING FEEDBACK: the highest-value
                    examples to add to the next training round so the model
                    learns to fire where it currently does not.
    """
    extra = []
    gap_misses = []
    seen = set()
    n = len(groups)
    _stride = int(tile_size * 0.8)

    def _tile_bounds_1d(size):
        """Collect every tile START and END coordinate along one dimension.
        These are the lines where the tile grid has a SEAM -- the spots where
        the model is most likely to have missed a trail. A candidate gap only
        bridges if a seam falls inside it (see x_seam / y_seam below)."""
        bounds = set()
        k = 0
        while True:
            left = k * _stride
            if left > size - tile_size:
                break
            bounds.add(left)
            bounds.add(min(left + tile_size, size))
            k += 1
        bounds.add(size - tile_size)
        bounds.add(size)
        return bounds

    x_bounds = _tile_bounds_1d(w)
    y_bounds = _tile_bounds_1d(h)

    for gi in range(n):
        for gj in range(gi + 1, n):
            di_list = [det_list[k] for k in groups[gi]]
            dj_list = [det_list[k] for k in groups[gj]]

            # Gate 1 (angle): the two fragments must point the same way. abs()
            # treats u and -u as equal; the min() picks the smaller of the angle
            # and its 180-complement so flipped directions still read as aligned.
            u_i = di_list[0]["u"]
            u_j = dj_list[0]["u"]
            cos_sim = min(abs(float(np.dot(u_i, u_j))), 1.0)
            adiff = min(np.degrees(np.arccos(cos_sim)),
                        180.0 - np.degrees(np.arccos(cos_sim)))
            if adiff > _BRIDGE_MAX_ANGLE:
                continue

            # Gate 2 (width): the two fragments must be of similar thickness. A
            # real trail keeps a consistent width; a 3x mismatch means different
            # objects. Median minor-axis is the per-fragment thickness.
            minor_i = float(np.median([d["minor"] for d in di_list]))
            minor_j = float(np.median([d["minor"] for d in dj_list]))
            if max(minor_i, minor_j) / max(min(minor_i, minor_j), 1) > _BRIDGE_MAX_WIDTH:
                continue

            all_i = np.vstack([det_list[k]["coords"] for k in groups[gi]])
            all_j = np.vstack([det_list[k]["coords"] for k in groups[gj]])

            # Facing tips: the two ends that sit nearest each other across the gap.
            tip_i_min, tip_i_max, _ = _group_tips(groups[gi], det_list)
            tip_j_min, tip_j_max, _ = _group_tips(groups[gj], det_list)
            combos = [
                (tip_i_min, tip_j_min), (tip_i_min, tip_j_max),
                (tip_i_max, tip_j_min), (tip_i_max, tip_j_max),
            ]
            # Gate 3 (gap length): of the four tip-pair combinations, take the
            # closest pair (best_a, best_b). If even that closest gap is wider
            # than _BRIDGE_MAX_GAP, the fragments are too far apart to bridge.
            best_dist, best_a, best_b = float("inf"), None, None
            for ta, tb in combos:
                d = float(np.linalg.norm(ta - tb))
                if d < best_dist:
                    best_dist, best_a, best_b = d, ta, tb
            if best_dist > _BRIDGE_MAX_GAP:
                continue

            # Lateral (perpendicular) offset measured ACROSS THE GAP at the facing
            # tips, not between the group centroids. A centroid-based offset blows
            # up when one fragment is far longer than the other: the long
            # fragment's centroid sits far down-trail, so a tiny angle difference
            # turns into a large perpendicular distance and wrongly rejects a
            # straight trail. The facing-tip offset stays local to the gap.
            diff = best_b - best_a
            along = float(np.dot(diff, u_i))
            perp = float(np.sqrt(max(float(np.dot(diff, diff)) - along ** 2, 0.0)))
            if perp > 0.9 * max(minor_i, minor_j):
                continue

            # Gate 4 (seam present): only bridge a gap that straddles a tile-grid
            # seam, because that is where the model's blind spot is. Build the
            # empty span between the two fragments' bounding boxes (x_lo..x_hi
            # horizontally, y_lo..y_hi vertically) and require a grid seam to fall
            # inside that span, within _BRIDGE_CLIP_TOL px of a fragment edge.
            min_c_i = float(all_i[:, 1].min()); max_c_i = float(all_i[:, 1].max())
            min_c_j = float(all_j[:, 1].min()); max_c_j = float(all_j[:, 1].max())
            min_r_i = float(all_i[:, 0].min()); max_r_i = float(all_i[:, 0].max())
            min_r_j = float(all_j[:, 0].min()); max_r_j = float(all_j[:, 0].max())
            x_lo = min(max_c_i, max_c_j); x_hi = max(min_c_i, min_c_j)
            y_lo = min(max_r_i, max_r_j); y_hi = max(min_r_i, min_r_j)
            x_seam = x_lo < x_hi and any(
                x_lo < b < x_hi
                and (abs(x_lo - b) <= _BRIDGE_CLIP_TOL or abs(x_hi - b) <= _BRIDGE_CLIP_TOL)
                for b in x_bounds)
            y_seam = y_lo < y_hi and any(
                y_lo < b < y_hi
                and (abs(y_lo - b) <= _BRIDGE_CLIP_TOL or abs(y_hi - b) <= _BRIDGE_CLIP_TOL)
                for b in y_bounds)
            if not (x_seam or y_seam):
                continue

            # Gate 5 (tip vector aligned): the line connecting the two facing
            # tips must point along the trail's direction, not sideways. This
            # rejects two parallel-but-offset trails (their tips line up across,
            # not along). u_avg is the combined trail direction (u_j flipped to
            # agree with u_i first); the tip-to-tip vector must be within
            # _BRIDGE_TIP_ANGLE degrees of it.
            tip_vec = best_b - best_a
            tip_len = float(np.linalg.norm(tip_vec))
            if tip_len < 1.0:
                continue
            tip_unit = tip_vec / tip_len
            u_j_oriented = u_j if float(np.dot(u_i, u_j)) >= 0 else -u_j
            u_avg = u_i + u_j_oriented
            u_avg_norm = float(np.linalg.norm(u_avg))
            if u_avg_norm < 1e-6:
                continue
            u_avg = u_avg / u_avg_norm
            tip_cos = min(abs(float(np.dot(tip_unit, u_avg))), 1.0)
            if float(np.degrees(np.arccos(tip_cos))) > _BRIDGE_TIP_ANGLE:
                continue

            # Place one re-inference tile centred on the gap midpoint, clamped so
            # the tile stays fully inside the frame.
            mid_rc = (best_a + best_b) / 2.0
            mid_y = int(round(float(mid_rc[0]))); mid_x = int(round(float(mid_rc[1])))
            new_tx = max(0, min(w - tile_size, mid_x - tile_size // 2))
            new_ty = max(0, min(h - tile_size, mid_y - tile_size // 2))
            pair_key = (gi, gj)
            if pair_key not in seen:
                seen.add(pair_key)
                extra.append((gi, gj, new_tx, new_ty))
                # Record this confirmed gap as a model MISS for training feedback.
                # All criteria above have passed, so we KNOW these two fragments
                # are one real trail; the detector simply fired nothing in the
                # stretch between them. cx/cy is the gap centre, and the two
                # fragment boxes pinpoint exactly where the model should have
                # detected a trail but did not.
                gap_misses.append({
                    "cx": mid_x, "cy": mid_y,
                    "tile": _tile_coord(mid_x, mid_y, _stride),
                    "gap_px": round(float(best_dist), 1),
                    "frag_a_bbox": [int(all_i[:, 1].min()), int(all_i[:, 0].min()),
                                    int(all_i[:, 1].max()), int(all_i[:, 0].max())],
                    "frag_b_bbox": [int(all_j[:, 1].min()), int(all_j[:, 0].min()),
                                    int(all_j[:, 1].max()), int(all_j[:, 0].max())],
                })
    return extra, gap_misses


def _targeted_tile_dets(model, img_rgb, tile_x, tile_y, tile_size, h, w,
                        cfg, log, rot90=False):
    """Run one direct YOLO tile (optionally 90-degree rotated to catch
    orientation-sensitive misses) and return detection props in global coords.
    Each segment is kept whole (no crossing/parallel split) so a gap-spanning
    detection stays intact and can connect the two fragments."""
    ty1, tx1 = tile_y, tile_x
    ty2, tx2 = min(h, tile_y + tile_size), min(w, tile_x + tile_size)
    crop_h, crop_w = ty2 - ty1, tx2 - tx1
    crop = img_rgb[ty1:ty2, tx1:tx2, ::-1].copy()   # RGB -> BGR for yolo
    if rot90:
        # Rotate the crop a quarter turn so a trail the model misses at its true
        # orientation gets a second chance at the rotated orientation. Width and
        # height swap after the rotation, hence pad_h/pad_w are swapped too.
        crop = np.ascontiguousarray(np.rot90(crop, 1))
        pad_h, pad_w = crop_w, crop_h
    else:
        pad_h, pad_w = crop_h, crop_w
    if pad_h < tile_size or pad_w < tile_size:
        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        padded[:pad_h, :pad_w] = crop
        crop = padded

    yolo = model.model
    conf = getattr(model, "confidence_threshold", 0.25)
    results = yolo.predict(source=crop, conf=conf, verbose=False, imgsz=tile_size)

    new_dets = []
    for r in results:
        if r.masks is None:
            continue
        confs = r.boxes.conf.tolist() if r.boxes is not None else []
        for seg_idx, seg_xy in enumerate(r.masks.xy):
            if len(seg_xy) < 3:
                continue
            seg_conf = float(confs[seg_idx]) if seg_idx < len(confs) else 0.0
            local = np.zeros((tile_size, tile_size), dtype=np.uint8)
            cv2.fillPoly(local, [np.array(seg_xy, dtype=np.int32)], 255)
            if rot90:
                # Undo the quarter turn (rot90 by 3 = -1) so the mask lines up
                # with the original, unrotated frame before pasting it back.
                local = np.ascontiguousarray(np.rot90(local[:pad_h, :pad_w], 3))
            global_mask = np.zeros((h, w), dtype=np.uint8)
            global_mask[ty1:ty2, tx1:tx2] = local[:crop_h, :crop_w]
            props = _props_with_log(global_mask, cfg, log, img=img_rgb, img_is_rgb=True)
            if props is not None:
                props["conf"] = seg_conf
                new_dets.append(props)
    return new_dets


def stage_seam_second_pass(state: PipelineState, cfg: StageConfig,
                           log: StageLog, model: Any) -> PipelineState:
    """Stage 5: bridge true seam gaps by re-inference. The six geometric gates
    pick candidate fragment pairs; a fresh tile is run in each gap; the new
    detections are added and the frame is re-grouped. Two fragments merge only
    if the model fires a detection that physically connects them across the gap
    (B10), and stay separate when it does not (143A8740)."""
    det_list = state.det_list
    groups = state.groups
    if model is None or not groups:
        return state
    h, w = state.image.shape[:2]
    img_rgb = state.image

    pairs, gap_misses = _find_gap_bridge_tiles(groups, det_list, h, w, cfg.tile_size)
    log.count("candidate_pairs", len(pairs))
    # Training-feedback log. Each confirmed gap is a place the detector should
    # have fired but did not. Record it in the run log (one "bridge_gap_miss"
    # event per gap) REGARDLESS of whether the follow-up re-inference below
    # manages to fill the gap -- the miss is real either way, and these are the
    # highest-value examples to add to the next training round. This mirrors how
    # the FP suppressor logs every false positive it removes; here we log every
    # real trail the model failed to detect. Pull these from the run log when
    # assembling the next training batch.
    for _m in gap_misses:
        log.event("bridge_gap_miss", **_m)
    if not pairs:
        return state

    new_dets = []
    seen_tiles = set()
    for gi, gj, tx, ty in pairs:
        if (tx, ty) in seen_tiles:
            continue
        seen_tiles.add((tx, ty))
        new_dets.extend(_targeted_tile_dets(model, img_rgb, tx, ty,
                                            cfg.tile_size, h, w, cfg, log))
        new_dets.extend(_targeted_tile_dets(model, img_rgb, tx, ty,
                                            cfg.tile_size, h, w, cfg, log, rot90=True))
    log.count("tiles_run", len(seen_tiles))
    # The re-run detections are kept whole (no crossing or parallel split), so a
    # junction comes back as a fat blob: thin it before it is grouped and boxed,
    # judged against what the frame already had.
    _thin_events = []
    new_dets, _thin = thin_fat_detections(new_dets, h, w, det_list, events=_thin_events)
    for _k, _n in _thin.items():
        if _n:
            log.count("fat_" + _k, _n)
    _log_thin_events(log, _thin_events)
    log.count("new_dets", len(new_dets))

    # Re-inference enrichment: when the model DID fire in a gap (e.g. B10), fold
    # those real pixels in and regroup, which physically connects the fragments
    # they span. When the model fired nothing (e.g. IMG_3540, model blind), this
    # adds nothing and the fragments stay split for now.
    if new_dets:
        groups_before = len(groups)
        det_list = list(det_list) + new_dets
        groups = group_detections(det_list)
        log.event("regroup", groups_before=groups_before, groups_after=len(groups))

    # Bridge on the criteria. Any candidate pair still unmerged after the step
    # above is a gap the 6 gates ALREADY confirmed is one real trail, the model
    # just couldn't see across it. The 6 gates ARE the decision (that is the
    # whole point of the bridge: it exists for detection failures), so merge the
    # two groups directly, like the original detect_trails bridge did. fit_groups
    # then spans the gap. Non-trail pairs (the telescope mount) never get here:
    # the 6 gates reject them, so they are not candidates. Re-find candidates on
    # the (possibly regrouped) set so indices are current.
    pairs2, _ = _find_gap_bridge_tiles(groups, det_list, h, w, cfg.tile_size)
    if pairs2:
        parent = list(range(len(groups)))
        def _bf(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        bridged = 0
        for gi, gj, _tx, _ty in pairs2:
            if _bf(gi) != _bf(gj):
                parent[_bf(gi)] = _bf(gj)
                bridged += 1
        comp = {}
        for idx, grp in enumerate(groups):
            comp.setdefault(_bf(idx), []).extend(grp)
        groups = list(comp.values())
        log.count("bridge_merges_on_criteria", bridged)

    _n = len(groups)
    groups = join_overlapping_groups(det_list, groups, h, w)
    log.count("overlapping_groups_joined", _n - len(groups))
    final, polygons = _fit_groups(det_list, groups, h, w, log=log)
    state.det_list = det_list
    state.groups = groups
    state.polygons, state.polygon_segs = _polys_and_segs_deduped(polygons, h, w)
    state.final_mask = final
    return state


# --- FP suppressor constants and helpers ---------------------------------- #

_SFP_PIXEL_DIFF_THRESH = 8.0   # mean abs pixel diff below this = "same content"
_SFP_MIN_MATCHES       = 1     # min neighbor matches to trigger suppression
_SFP_EDGE_PX           = 20    # frame edge veto zone (px)
_SFP_BRIGHT_RATIO      = 2.5   # 90th-pct inside / median surround; above = real trail


def _tile_coord(cx, cy, stride):
    """Convert a pixel position (cx, cy) to a human-readable tile label like
    'B10' for the logs. Row becomes a letter (A, B, C, ...), column becomes a
    1-based number, both derived by dividing the pixel position by the tile
    stride. Used so log entries name the same grid cell Bruce sees in the
    MaskViewR / Mask CheckR overlays."""
    col = int(cx) // stride
    row = int(cy) // stride
    return f"{chr(ord('A') + row)}{col + 1}"


def _is_bright_trail(comp_mask_crop, img_crop):
    """Return (is_bright, ratio): True if detection pixels are significantly
    brighter than the local sky background. Catches airplane nav lights,
    strobes, and bright satellite streaks regardless of color."""
    ys, xs = np.where(comp_mask_crop)
    if len(ys) == 0:
        return False, 0.0
    inside = img_crop[ys, xs].astype(np.float32)
    inside_bright = float(np.percentile(np.max(inside, axis=1), 90))
    m_u8 = comp_mask_crop.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    ring = (cv2.dilate(m_u8, kernel) > 0) & ~comp_mask_crop
    ry, rx = np.where(ring)
    if len(ry) == 0:
        return False, 0.0
    surrounding = img_crop[ry, rx].astype(np.float32)
    surround_med = float(np.median(np.max(surrounding, axis=1)))
    if surround_med < 1:
        return False, 0.0
    ratio = round(inside_bright / surround_med, 2)
    return ratio >= _SFP_BRIGHT_RATIO, ratio


def stage_suppress_fp(state: PipelineState, cfg: StageConfig,
                      log: StageLog, neighbour_frames: Any) -> PipelineState:
    """Suppress static false positives by comparing pixel content in each
    detection region against the same region in neighbour frames.

    A static object (telescope mount, tree branch, building edge) has nearly
    identical pixel content in every frame. A real trail is bright in the
    current frame but absent in most neighbours. For each detection component,
    we compute the mean absolute pixel difference inside the component mask
    between the current frame and each neighbour. If the difference is below
    a threshold for enough neighbours, the component is static and is removed.

    Three vetoes protect real trails from false suppression:
      1. Frame edge: bbox within 20px of any edge -> keep (trails exit frame,
         static objects don't).
      2. Bright trail: detection pixels significantly brighter than surrounding
         sky -> keep (nav light, strobe, bright streak).
      3. Low match count: fewer than _SFP_MIN_MATCHES neighbours match -> keep.

    Logging includes pixel coordinates, tile coordinate (B10 style), match
    count, similarity scores, and plain-English reason. Only written when a
    log_path is provided (dev runs), not in shipped app."""
    if neighbour_frames is None or len(neighbour_frames) == 0:
        log.event("skip", note="no neighbour frames provided")
        return state

    mask = state.final_mask
    if mask is None or mask.max() == 0:
        return state

    image = state.image  # RGB uint8
    h, w = mask.shape

    # Load neighbour images as RGB arrays.
    nb_images = []
    for nb in neighbour_frames:
        if isinstance(nb, np.ndarray):
            nb_img = nb
            if nb_img.ndim == 3 and nb_img.shape[2] == 3:
                pass  # already HxWx3
            else:
                loaded = _load_as_rgb(nb)
                if loaded is None:
                    continue
                nb_img = loaded[0]
        else:
            loaded = _load_as_rgb(nb)
            if loaded is None:
                continue
            nb_img = loaded[0]
        if nb_img.shape[:2] != (h, w):
            continue
        nb_images.append(nb_img)

    if not nb_images:
        log.event("skip", note="no valid neighbour images loaded")
        return state

    log.count("neighbours_loaded", len(nb_images))

    # Connected components of final mask.
    mask_u8 = (mask > 0).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8)

    to_suppress = np.zeros(mask.shape, dtype=bool)
    stride = int(cfg.tile_size * (1 - cfg.overlap))

    for cc_id in range(1, n_cc):
        x1 = int(cc_stats[cc_id, cv2.CC_STAT_LEFT])
        y1 = int(cc_stats[cc_id, cv2.CC_STAT_TOP])
        cw = int(cc_stats[cc_id, cv2.CC_STAT_WIDTH])
        ch = int(cc_stats[cc_id, cv2.CC_STAT_HEIGHT])
        x2, y2 = x1 + cw - 1, y1 + ch - 1
        area = int(cc_stats[cc_id, cv2.CC_STAT_AREA])
        comp_crop = (cc_labels[y1:y2 + 1, x1:x2 + 1] == cc_id)

        # Centroid from bbox-local crop.
        _loc_ys, _loc_xs = np.where(comp_crop)
        cx = int(_loc_xs.mean()) + x1
        cy = int(_loc_ys.mean()) + y1
        tile = _tile_coord(cx, cy, stride)

        # --- Veto 1: frame edge ------------------------------------------ #
        if (y1 <= _SFP_EDGE_PX - 1 or y2 >= h - _SFP_EDGE_PX
                or x1 <= _SFP_EDGE_PX - 1 or x2 >= w - _SFP_EDGE_PX):
            log.event("fp_veto_frame_edge", cx=cx, cy=cy, tile=tile,
                      bbox=[x1, y1, x2, y2], area=area,
                      detail=(f"bbox touches frame edge within {_SFP_EDGE_PX}px "
                              f"-- trails exit frame, static objects don't"))
            log.count("kept_frame_edge")
            continue

        # --- Compare pixel content against each neighbour ---------------- #
        current_patch = image[y1:y2 + 1, x1:x2 + 1].astype(np.float32)

        matched = []
        for ni, nb_img in enumerate(nb_images):
            nb_patch = nb_img[y1:y2 + 1, x1:x2 + 1].astype(np.float32)
            diff = np.abs(current_patch - nb_patch)
            # Mean absolute difference inside the component mask only.
            mean_diff = float(diff[comp_crop].mean())
            if mean_diff < _SFP_PIXEL_DIFF_THRESH:
                matched.append({"neighbor_idx": ni,
                                "mean_diff": round(mean_diff, 2)})

        if len(matched) < _SFP_MIN_MATCHES:
            log.count("kept_no_match")
            continue

        # --- Veto 2: bright trail ---------------------------------------- #
        img_crop = image[y1:y2 + 1, x1:x2 + 1]
        is_bright, bright_ratio = _is_bright_trail(comp_crop, img_crop)
        if is_bright:
            match_str = ", ".join(
                f"nb{m['neighbor_idx']} diff={m['mean_diff']}"
                for m in matched)
            log.event("fp_veto_bright_trail", cx=cx, cy=cy, tile=tile,
                      bbox=[x1, y1, x2, y2], area=area,
                      bright_ratio=bright_ratio,
                      match_count=len(matched), matched=matched,
                      detail=(f"Kept: {bright_ratio}x brighter than surroundings "
                              f"despite {len(matched)} neighbor match(es) "
                              f"({match_str}). Real trail."))
            log.count("kept_bright_trail")
            continue

        # --- Suppress this component ------------------------------------- #
        to_suppress[y1:y2 + 1, x1:x2 + 1] |= comp_crop
        match_str = ", ".join(
            f"nb{m['neighbor_idx']} diff={m['mean_diff']}"
            for m in matched)
        log.event("fp_suppressed", cx=cx, cy=cy, tile=tile,
                  bbox=[x1, y1, x2, y2], area=area,
                  match_count=len(matched), matched=matched,
                  detail=(f"Static FP at tile {tile}: content nearly identical "
                          f"in {len(matched)} neighbour(s) ({match_str}). "
                          f"cx={cx} cy={cy} area={area}px."))
        log.count("suppressed")

    # Apply all suppressions.
    if to_suppress.any():
        state.final_mask[to_suppress] = 0
        n_killed = max(0,
                       cv2.connectedComponents(to_suppress.astype(np.uint8))[0] - 1)
        log.count("components_suppressed", n_killed)

    return state


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

def stage_ground_filter(state: PipelineState, cfg: StageConfig,
                        log: StageLog) -> PipelineState:
    """Final stage: remove polygons that are outlines of the ground, not trails.

    A tree line or roof edge just outside the (deliberately rough) foreground mask
    gets read as a trail. It has dark ground on one side along its whole length and
    no bright thin line inside it. A real trail has sky on both sides, or a bright
    line in it (a real low trail on a horizon keeps the line). See ground_mark().
    The polygon, its repair segment and its pixels in the final mask all go; pixels
    shared with a polygon that stays are kept. Each drop is logged.
    """
    polys, segs = state.polygons, state.polygon_segs
    if not polys or state.final_mask is None or state.image is None:
        return state
    if len(segs) != len(polys):
        log.event("ground_filter_skipped", reason="polygon and segment lists differ",
                  polygons=len(polys), segments=len(segs))
        return state
    img = state.image
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    drop = []
    for i, p in enumerate(polys):
        mark, info = ground_mark(gray, p)
        if mark:
            drop.append(i)
            pts = np.asarray(p, dtype=np.int32).reshape(-1, 2)
            log.decision("ground_mark_dropped", "dropped",
                         [int(pts[:, 0].min()), int(pts[:, 1].min()),
                          int(pts[:, 0].max()), int(pts[:, 1].max())],
                         "dark ground along one side (the dimmer side is only %.0f%% as bright as the other, "
                         "cutoff %.0f%%) and no bright line inside it (height %s, cutoff %.1f)"
                         % (100 * (info["side_ratio"] or 0), 100 * GROUND_CHUNK_RATIO,
                            "%.1f" % info["ridge"] if info["ridge"] is not None else "n/a", GROUND_RIDGE_MIN),
                         "polygon and its pixels removed from the cleaning mask",
                         side_ratio=info["side_ratio"], ridge=info["ridge"])
    log.count("polygons_checked", len(polys))
    log.count("ground_marks_dropped", len(drop))
    if not drop:
        return state
    keep = [i for i in range(len(polys)) if i not in set(drop)]
    kept_union = np.zeros(state.final_mask.shape[:2], dtype=bool)
    dropped_only = np.zeros_like(kept_union)
    for target, which in ((kept_union, keep), (dropped_only, drop)):
        for i in which:
            seg = segs[i]
            if isinstance(seg, BoxMask):
                target[seg.slices] |= seg.piece > 0
            else:
                target |= seg > 0
    dropped_only &= ~kept_union
    state.final_mask[dropped_only] = 0
    state.polygons = [polys[i] for i in keep]
    state.polygon_segs = [segs[i] for i in keep]
    return state


def detect_frame(model: Any,
                 image: np.ndarray,
                 foreground_mask: Optional[np.ndarray] = None,
                 neighbour_frames: Any = None,
                 frame_name: str = "frame",
                 cfg: Optional[StageConfig] = None,
                 log_path: Optional[str] = None) -> PipelineState:
    """Run the full detection pipeline on one frame and return the final state
    (state.final_mask is the trail mask). Each enabled stage runs in order and
    appends its record to the per-frame log. If log_path is given, the JSONL
    record is appended there."""
    cfg = cfg or StageConfig()
    flog = FrameLog(frame_name=frame_name)
    state = PipelineState(image=image, foreground_mask=foreground_mask)

    if cfg.tiled_inference:
        with flog.stage("tiled_inference") as s:
            state = stage_tiled_inference(state, cfg, s, model)
    if cfg.prune_phantoms:
        with flog.stage("prune_phantoms") as s:
            state = stage_prune_phantoms(state, cfg, s)
    if cfg.fit_polygons:
        with flog.stage("fit_polygons") as s:
            state = stage_fit_polygons(state, cfg, s)
    if cfg.fallback_polys:
        with flog.stage("fallback_polys") as s:
            state = stage_fallback_polys(state, cfg, s)
    if cfg.link_gaps:
        with flog.stage("link_gaps") as s:
            state = stage_link_gaps(state, cfg, s)
    if cfg.seam_second_pass:
        with flog.stage("seam_second_pass") as s:
            state = stage_seam_second_pass(state, cfg, s, model)
    if cfg.suppress_fp:
        with flog.stage("suppress_fp") as s:
            state = stage_suppress_fp(state, cfg, s, neighbour_frames)
    if cfg.ground_filter:
        with flog.stage("ground_filter") as s:
            state = stage_ground_filter(state, cfg, s)

    # Expose per-stage timing so callers (e.g. astro_clean_v5) can report where
    # detection time goes without re-parsing the JSONL.
    state.stage_seconds = {st["stage"]: st.get("seconds", 0.0)
                           for st in flog.stages}
    # Full per-stage records (seconds + counts + events) so callers can record
    # what fired and how long in their own run log without a separate log file.
    state.stage_log = flog.stages

    if log_path:
        with open(log_path, "a") as f:
            f.write(flog.to_jsonl() + "\n")

    return state
