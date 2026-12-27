#!/usr/bin/env python3
"""The cleaning engine — finds the trails in a batch of frames and paints them out.

This is where the actual image work happens. It is a COMMAND-LINE PROGRAM, not a
library: the desktop app (star_trail_cleanr.py) runs it as a separate process,
once per batch of up to 20 frames, and reads its printed output to drive the
progress bar. Nothing here draws any interface.

WHAT IT DOES TO ONE BATCH
  1. Load the batch, plus one neighbour frame on each side (the repair needs the
     frames either side to borrow clean pixels from).
  2. Detect trails: a YOLO segmentation model looks at each frame in 640x640
     tiles, and the results are merged into one mask per frame. Anything below
     the horizon is excluded when the user has painted a foreground mask.
  3. Repair each trail with Star Bridge: take the same patch of sky from the
     frame before and the frame after, morph between them, and lay that over the
     trail. The stars underneath survive because they really were there in the
     neighbouring frames, a few pixels along.
  4. Write a cleaned copy of every frame in the batch. Originals are never
     touched.

WHY BATCHES OF 20
The repair assumes the sky has barely moved between a frame and its neighbours.
Over more than a few minutes the stars rotate far enough that borrowed pixels no
longer line up, so the app cuts the sequence into batches and runs this engine
once per batch.

THE CONTRACT WITH THE APP (both sides must agree, or users get nothing)
  - `--frame-manifest` is the authoritative, de-duplicated, capture-time-ordered
    list of frames. When it is given it is used VERBATIM; this program does not
    re-derive the order. `--start` and `--batch` index into that list.
  - `--expected-width/height/bitdepth` describe the frames the app decided to
    keep. Anything else in the folder is filtered out here.
  - Progress is reported by printing lines the app parses. Changing that output
    format changes the progress bar.
  - Exit non-zero on failure, with a message that says what a person should do
    about it -- this text can end up in front of a user.

RUN IT BY HAND (useful for debugging one batch):
    python3 astro_clean_v5.py <folder> -o <out> --model assets/best.pt \
        --start 0 --batch 20

See ARCHITECTURE.md for how this fits the rest, and modules/detect_trails.py and
modules/repair.py for the two halves of the actual work.
"""
import sys, os
# Apple Silicon: torchvision::nms is not implemented for the MPS (GPU)
# device in the PyTorch version we ship, so YOLO warmup crashes during
# inference for every Apple Silicon Mac user that lets the model run on
# MPS. PYTORCH_ENABLE_MPS_FALLBACK=1 tells PyTorch to silently use the
# CPU for ops that aren't implemented on MPS. Negligible perf hit on
# small ops like NMS, fixes the crash. Must be set BEFORE any torch
# import (including those pulled in by ultralytics / sahi).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# The detection engine (ultralytics, pulled in by sahi) monkey-patches PIL's
# image opener so the FIRST time any image fails to open it tries to pip-INSTALL
# a missing add-on ("pi-heif") at RUNTIME. In our frozen app that install runs
# the app itself as the installer, which relaunches/hangs it -- a zombie that
# won't quit and blocks restart. It only ever fired on RAW, because only RAW
# makes PIL's open fail. Forbid the engine from auto-downloading anything: the
# failed open then raises cleanly (we catch it) instead of hanging, and any
# future "auto-install" surprise is closed off too. Must be set BEFORE
# ultralytics is imported -- its AUTOINSTALL flag is read at import time.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
# matplotlib (pulled in transitively by ultralytics) scans the OS font set when
# it loads and logs an ERROR for any installed Type1/AFM font with a
# non-standard header — e.g. old Adobe fonts on some Macs ("Value error parsing
# header in AFM"). We never draw with matplotlib, so that complaint is pure
# noise, but Sentry's default logging integration promotes any ERROR-level log
# into a reported event, producing false crash reports. Silencing the
# matplotlib logger to CRITICAL drops the font-scan chatter at the source (it
# never reaches stderr or Sentry). Must run before ultralytics imports.
import logging
logging.getLogger("matplotlib").setLevel(logging.CRITICAL)
"""
astro_clean_v5.py — trail detection and repair worker

ROLE IN THE APP
---------------
This script runs as a subprocess, not directly. Star Trail CleanR (the GUI in
star_trail_cleanr.py) spawns this file via --cleanr-worker for each 20-frame batch.
It reads raw frames from disk, finds every airplane and satellite trail in each frame,
removes them, writes cleaned replacements, and logs per-frame results to a JSONL file.
The GUI monitors stdout for progress updates while this worker runs.

THE TWO STEPS
-------------
Step 1 — DETECT (modules/detect_pipeline.py, which internally uses
         modules/trail_grouper.py for grouping/polygon fitting; a few helpers
         come from modules/detect_trails.py)
  The YOLO model (Trail DetectoR) was trained to recognize the pixel shape of a trail
  in a single astrophotography frame. Because our frames are large (often 6000x4000+)
  and the model works on 640x640 tiles, we use SAHI (Slicing Aided Hyper Inference)
  to divide each frame into overlapping tiles, run the model on each tile, then stitch
  all results back to full-frame coordinates. The grouper fuses tile-boundary fragments
  that belong to the same physical trail into one clean detection polygon.

  The foreground/sky mask is supplied to the worker as a file (--foreground-mask):
  white = foreground to exclude. The worker loads it and inverts it to a sky mask,
  which is then applied to each detection mask so that foreground false positives are
  discarded before they reach the repair step. (The mask itself is built upstream in
  the GUI, not in this file.)

  The static FP suppressor runs after detection. It looks at each detected region and
  checks whether the same pixel region is detected in neighboring frames too. If a
  "trail" shows up in the same location across many frames, it's a static object (a
  bright edge, a roofline, an illuminated antenna) — not a moving trail. Those
  detections are removed before repair.

Step 2 — REPAIR (modules/repair.py)
  For each detected trail, Star Bridge synthesizes what the frame would look like
  without it. It tracks bright star features from the frame before (N-1) to the frame
  after (N+1) using Lucas-Kanade sparse optical flow, measures how far the stars moved
  between those two neighbors, then shifts each neighbor by half that motion and
  averages them. The result is a synthetic version of frame N with the stars in the
  right position and the trail gone. Only the masked trail pixels are replaced — the
  rest of the frame is untouched.

  First/last frame fallback: only one neighbor is available, so that neighbor is
  used directly (no blending).

  Tracking failure fallback: if too few stars are found or their displacements are
  implausible, the trail pixels are painted with the local sky color plus matched
  grain (the "crayon" fill), sampled from the surrounding sky. Only when there is too
  little nearby sky to sample does it fall back to pure black. Either way the fill is
  invisible-or-near-invisible in a lighten-max composite because the real star pixel
  from another frame wins.

KEY ASSUMPTIONS
---------------
- Fixed tripod: all users shoot on non-tracking mounts. The foreground is
  pixel-perfect static in every frame. Stars move; everything else stays still.
- Trails span 2-20 consecutive frames for both airplanes and satellites.
- Source files are predominantly full-resolution TIFFs (not JPEGs). Performance
  decisions should treat TIFF as the primary case.
- Batch size is capped at 20 frames. Beyond that, accumulated star rotation
  between the first and last frame of a batch becomes large enough to degrade
  the Star Bridge repair quality.
- The GUI passes one extra frame before and after each batch (overlap frames)
  so repair can stitch trails that cross batch boundaries.
"""

import argparse
import os
import shutil
import time
import cv2
import numpy as np
from pathlib import Path
from typing import List

from modules.detect_trails import (
    load_model, apply_sky_mask, filter_small_components
)
from modules import detect_pipeline as dp
from modules.box_mask import BoxMask
from modules import step_timer, step_guide
from modules.static_filter_helpers import is_bright_trail_boxed, drop_rejected_segments
from modules.trail_grouper import detection_props
from modules.repair import repair_frame
from modules.run_logger import RunLogger

# Star Bridge repair combine mode. "single_shift" is the SHIPPED default
# (v2.49-beta, 2026-06-10): borrow one colour-matched neighbor shifted into
# place -- no averaging, so faint stars keep full brightness instead of washing
# out. Confirmed better than the old "average" (blend both warped neighbors) by
# Bruce's side-by-side review across multiple real datasets. "average" remains
# available via the STC_REPAIR_COMBINE env var for comparison runs.
REPAIR_COMBINE = os.environ.get("STC_REPAIR_COMBINE", "single_shift")


def _raw_labeled_from_state(state, h, w):
    """Build the raw-SAHI labeled mask (pixel value = prediction index 1..N) from
    a new-pipeline state, matching the (final_mask, raw_labeled) contract that the
    legacy detect_frame_polygon returns. Used so MaskViewR's yellow raw layer and
    the run log keep working when the new pipeline is the detector."""
    raw = np.zeros((h, w), dtype=np.uint8)
    for ri, pred in enumerate(state.raw_detections or []):
        label_id = min(ri + 1, 255)
        small = dp._small_piece(pred, h, w)
        if small is not None:                  # paint inside the detection's own box
            piece, r0, c0 = small
            raw[r0:r0 + piece.shape[0], c0:c0 + piece.shape[1]][piece] = label_id
            continue
        try:
            bm = pred.mask.bool_mask
        except AttributeError:
            continue
        if not isinstance(bm, np.ndarray):
            continue
        bm_bool = bm.astype(bool) if bm.dtype != np.bool_ else bm
        if bm_bool.shape == (h, w):
            raw[bm_bool] = label_id
        else:
            rz = cv2.resize(bm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            raw[rz > 0] = label_id
    return raw
from modules.io_safe import robust_imread, robust_imread_diag, robust_imwrite, is_single_channel
from modules.frame_list import dedupe_frames, natural_key, IMAGE_EXTS, RAW_EXTS, is_turbo_picture
from modules.workspace import WORKSPACE_NAME   # the run-artifact folder (in the output folder)


def _source_metadata(path):
    """Read (exif_bytes, icc_profile, dpi) from a frame's ORIGINAL source file.

    JPEG/TIFF are read straight from the file. RAW files cannot be opened by PIL
    at all -- and merely asking PIL to try would trip the detection engine's
    patched opener into a runtime pi-heif auto-install that hangs the app (see
    the YOLO_AUTOINSTALL note at the top of this file). So for RAW we read the
    metadata from the JPEG preview the RAW file embeds, which carries the capture
    date and shoot settings (verified on Canon CR3 and Fuji RAF). A RAW whose
    preview is a bitmap, or any unreadable file, yields (None, None, None) so the
    frame still cleans with no date rather than failing. Never raises.
    """
    try:
        from PIL import Image as _PILImage
        ext = os.path.splitext(str(path))[1].lower()
        if ext in RAW_EXTS:
            import rawpy
            import io as _io
            with rawpy.imread(str(path)) as _r:
                _thumb = _r.extract_thumb()
            if not str(_thumb.format).endswith("JPEG"):
                return (None, None, None)
            _src = _io.BytesIO(_thumb.data)
        else:
            _src = str(path)
        with _PILImage.open(_src) as _im:
            try:
                _e = _im.getexif()
                _exif = _e.tobytes() if _e else None
            except Exception:
                _exif = _im.info.get("exif")
            return (_exif, _im.info.get("icc_profile"), _im.info.get("dpi"))
    except Exception:
        return (None, None, None)


# ── Black-box recorder ──────────────────────────────────────────────────────
# A crash breadcrumb the worker forces to disk after every frame at every stage.
# If the OS hard-kills the whole app (e.g. a macOS low-memory force-quit, which
# leaves no Python exception and no Sentry trace), the last line on disk still
# shows exactly which frame and stage we died on, and how much memory was left
# at that moment. The GUI rotates this file each run and folds an abnormal
# previous run's tail into the Star Log. Every write is wrapped so logging can
# never itself break a run.
_CRUMB_PATH = os.path.join(
    os.path.expanduser("~"), ".star_trail_cleanr", "last_run_progress.log")


def _crumb(stage, idx=None, total=None, name="", extra=""):
    """Append one flushed+fsync'd breadcrumb line. Never raises."""
    try:
        pos = f"{idx}/{total}" if idx is not None else ""
        mem = ""
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / (1024 ** 3)
            avail = psutil.virtual_memory().available / (1024 ** 3)
            mem = f"| proc {rss:.2f}G | free {avail:.2f}G "
        except Exception:
            pass
        line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {stage} {pos} | "
                f"{name} {mem}{extra}".rstrip() + "\n")
        os.makedirs(os.path.dirname(_CRUMB_PATH), exist_ok=True)
        with open(_CRUMB_PATH, "a") as _f:
            _f.write(line)
            _f.flush()
            os.fsync(_f.fileno())
    except Exception:
        pass


def _init_worker_sentry():
    """Initialize Sentry in the worker subprocess if the GUI passed a DSN.

    The GUI sets STC_SENTRY_DSN in the worker's environment ONLY when the
    user has opted into crash reporting AND a DSN was baked into the build.
    If the env var is missing or empty, this is a no-op — Sentry stays
    inactive and the worker has no reporting hookup. This preserves the
    opt-in privacy contract end-to-end.

    Worker-side Sentry catches unhandled exceptions inside the processing
    loop (detect, repair, file I/O). Crashes that die before this init runs
    are still reported by the GUI's stderr-capture safety net.
    """
    dsn = os.environ.get("STC_SENTRY_DSN", "")
    if not dsn:
        return
    try:
        import sentry_sdk
        version = "?"
        try:
            base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
            with open(os.path.join(base, "version.txt")) as vf:
                version = vf.read().strip()
        except Exception:
            pass
        sentry_sdk.init(
            dsn=dsn,
            traces_sample_rate=0,
            send_default_pii=False,
            release=f"star-trail-cleanr@{version}",
        )
        sentry_sdk.set_tag("component", "worker")
        # Pillow logs its refusals via logging.error, and Sentry's logging
        # integration turns those into crash reports. io_safe deliberately lets
        # readers fail in turn (OpenCV, then tifffile, then Pillow), so a file
        # only one of them can open is normal and must not page us. A file NO
        # reader can open still reports, via the worker's own error path with
        # the full per-reader diagnosis.
        from sentry_sdk.integrations.logging import ignore_logger
        for _lg in ("PIL", "PIL.TiffImagePlugin", "PIL.Image"):
            ignore_logger(_lg)
    except Exception:
        pass


_init_worker_sentry()


def _scrub_paths_from_diag(fp, diag):
    """Reader error text often quotes the file's full path ("cannot identify image file
    '/Users/jane/...'"). A path usually holds the person's own name, so before the text
    goes into a crash report every trace of the folder is removed and only the file name
    is kept. Windows quotes paths in forms the app does not hold itself (doubled
    backslashes, forward slashes, another casing, 8.3 short names), so this does not rely
    on one exact spelling: it removes the folder in every spelling it can build, then each
    folder name on its own wherever it appears (any casing), then cuts whatever
    path-shaped text is left down to its last piece."""
    import re
    text = str(diag or "(none)")
    try:
        full = str(fp)
        folder = str(fp.parent)
        spellings = set()
        for base in (full, os.path.realpath(full)):
            for v in (base, base.replace("\\", "\\\\"), base.replace("\\", "/"), base.replace("/", "\\")):
                spellings.add(v)
        for v in sorted(spellings, key=len, reverse=True):
            text = re.sub(re.escape(v), fp.name, text, flags=re.I)
        spellings = set()
        for base in (folder, os.path.realpath(folder)):
            for v in (base, base.replace("\\", "\\\\"), base.replace("\\", "/"), base.replace("/", "\\")):
                if v and v not in ("/", ".", "\\"):
                    spellings.add(v)
        for v in sorted(spellings, key=len, reverse=True):
            text = re.sub(re.escape(v), "...", text, flags=re.I)
        # each folder name on its own (a name can survive when the path around it was spelled
        # some other way); short pieces such as "C:" or "a" are left, they identify no one
        for part in re.split(r"[\\/]+", folder + "/" + os.path.realpath(folder)):
            if len(part) >= 4 and part.lower() != fp.name.lower():
                text = re.sub(re.escape(part), "...", text, flags=re.I)
    except Exception:
        pass
    # Anything path-shaped that is still here (a short 8.3 form such as C:\Users\RUNNER~1\...)
    # is cut down to its last piece.
    text = re.sub(r"(?:[A-Za-z]:[\\/]+|/)(?:[^\s'\"<>|*?/\\]+[\\/]+)+([^\s'\"<>|*?/\\]*)",
                  r"\1", text)
    return text


def _capture_unreadable_file_to_sentry(fp, diag):
    """Fire a Sentry warning event when a file gets skipped because no reader
    could decode it. Best-effort — silently no-ops if Sentry isn't initialized.

    Fingerprint groups every skip into one Sentry issue so a tester with many
    bad files doesn't flood the inbox; individual events still carry the
    per-file path, size, extension, and reader diagnoses for triage.
    """
    try:
        import sentry_sdk
        import platform as _plat
        size_bytes = -1
        mtime = None
        try:
            st = fp.stat()
            size_bytes = st.st_size
            mtime = st.st_mtime
        except Exception:
            pass
        with sentry_sdk.push_scope() as scope:
            scope.set_tag("event_type", "worker_unreadable_file")
            scope.set_tag("file_extension", fp.suffix.lower() or "(none)")
            scope.set_tag("os", _plat.system())
            scope.set_tag("os_release", _plat.release())
            # File NAME only, never the folder path: a path usually holds the person's own
            # name, and the consent text promises no personal info.
            scope.set_extra("file_name", fp.name)
            scope.set_extra("file_size_bytes", size_bytes)
            scope.set_extra("file_mtime", mtime)
            scope.set_extra("reader_diagnosis", _scrub_paths_from_diag(fp, diag))
            scope.fingerprint = ["worker_unreadable_file"]
            sentry_sdk.capture_message(
                "Worker skipped unreadable file",
                level="warning",
            )
    except Exception:
        pass


def _prompt_gui_for_bad_file(fp, diag):
    """Ask the GUI what to do with an unreadable file. Blocks reading stdin
    until the GUI writes back a single-line response.

    Emits a `STC_BAD_FILE_PROMPT:` sentinel with a JSON payload (path, name,
    diagnosis) on stdout, then reads one line from stdin. Expected response
    is "CONTINUE" (skip this frame) or "STOP" (graceful run end). If stdin is
    closed or anything goes wrong, default to STOP — safer than guessing the
    user's intent.
    """
    import json
    payload = {
        "path": str(fp),
        "name": fp.name,
        "diagnosis": diag or "",
    }
    print(f"STC_BAD_FILE_PROMPT: {json.dumps(payload)}", flush=True)
    try:
        line = sys.stdin.readline()
    except Exception:
        return "STOP"
    if not line:
        return "STOP"
    response = line.strip().upper()
    return "CONTINUE" if response == "CONTINUE" else "STOP"


def _filter_by_resolution(files: List[Path],
                          expected_width: int = None,
                          expected_height: int = None) -> List[Path]:
    """Keep only files matching the expected (or dominant) resolution.
    Uses PIL header-only reads, no full image decode. Silent (no per-file output).

    JPG+TIFF duplicate removal is NO LONGER done here. It now happens once on
    the full folder list (via dedupe_jpg_tiff) before any index slicing, in both
    load_with_neighbors / load_frame_files and the GUI, so the GUI's batch plan
    and the worker's slicing stay aligned. Removing it per-slice was the cause of
    the misaligned batches and the sub-3 final-batch crash.
    """
    if len(files) <= 1:
        return files

    # Use the shared size helper, NOT PIL directly: PIL can't open a camera RAW
    # (CR2/NEF/ARW/...), so a PIL-only check returns None for every RAW frame and
    # drops the entire batch as "different resolution". image_size handles RAW
    # (rawpy), TIFF (tifffile fallback), and JPG/PNG (PIL). Returns (w, h)/None.
    from modules.io_safe import image_size as _hdr_size

    if expected_width and expected_height:
        target = (expected_width, expected_height)
    else:
        sample = files[:min(10, len(files))]
        sizes = [s for s in (_hdr_size(fp) for fp in sample) if s is not None]
        if not sizes:
            return files
        from collections import Counter
        target = Counter(sizes).most_common(1)[0][0]

    # A failed size read (None) is NOT a size mismatch. Retry it once after a
    # short pause -- a file that is briefly unavailable (cloud-synced or busy
    # folder, drive hiccup) must not be thrown away as "different size".
    # Sentry 7819644016: all 20 frames of one batch were dropped this way though
    # the app's own pre-run scan had read every one of them fine.
    filtered = []
    wrong_sizes = []
    unreadable = 0
    for fp in files:
        sz = _hdr_size(fp)
        if sz is None:
            time.sleep(0.5)
            sz = _hdr_size(fp)
        if sz == target:
            filtered.append(fp)
        elif sz is None:
            unreadable += 1
        else:
            wrong_sizes.append(sz)
    _filter_by_resolution.last_unreadable = unreadable
    _filter_by_resolution.last_wrong_sizes = wrong_sizes
    if wrong_sizes:
        word = "frame" if len(wrong_sizes) == 1 else "frames"
        print(f"  Skipped {len(wrong_sizes)} {word} with different resolution")
    if unreadable:
        word = "frame" if unreadable == 1 else "frames"
        print(f"  Skipped {unreadable} {word} whose size could not be read")
    return filtered


def load_frame_files(frame_dir: Path, start: int, batch: int,
                     expected_width: int = None,
                     expected_height: int = None,
                     prefer_raw: bool = True) -> List[Path]:
    """Return the sorted list of image file paths for one batch (no neighbors).

    Lists every image in `frame_dir`, drops twin copies of the same frame (a
    JPG/TIFF/RAW pair of one shot) using the same RAW-vs-JPG/TIFF preference the
    GUI uses, THEN slices `[start : start+batch]`. Deduping before slicing is what
    keeps the worker's frame numbering aligned with the GUI's batch plan. Finally
    drops any frame whose resolution doesn't match the rest. `batch <= 0` means
    "take everything from start to the end". Inputs: `start`/`batch` are frame
    indices into the deduped, sorted list; `expected_width`/`expected_height`
    pin the target resolution (skips auto-detection); `prefer_raw` picks RAW over
    JPG/TIFF when both exist for the same shot.

    Note: this helper is the no-neighbor variant; the actual run uses
    load_with_neighbors so repair can see one frame on each side.
    """
    files = sorted((p for p in frame_dir.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and not is_turbo_picture(p.name)),
                   key=natural_key)
    # Drop twins (JPG/TIFF/RAW of the same frame) on the FULL list before
    # slicing, so frame indices match the GUI's (which dedups the same way,
    # with the same RAW-vs-JPG/TIFF preference, before planning batches).
    files = dedupe_frames(files, prefer_raw=prefer_raw)
    sliced = files[start:start + batch] if batch > 0 else files[start:]
    return _filter_by_resolution(sliced, expected_width, expected_height)


def list_sequence_files(frame_dir: Path, prefer_raw: bool = True, ordered_files=None):
    """Every frame of the whole run, in run order: the GUI's manifest verbatim when given,
    else the sorted, de-twinned folder listing (same rule as the batch plan)."""
    if ordered_files is not None:
        return [Path(p) for p in ordered_files]
    all_sorted = sorted((p for p in frame_dir.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and not is_turbo_picture(p.name)),
                        key=natural_key)
    # Drop twins on the FULL list before slicing/indexing, so frame numbers
    # match the GUI's batch plan (which dedups identically, same preference, up front).
    return dedupe_frames(all_sorted, prefer_raw=prefer_raw)


def load_with_neighbors(frame_dir: Path, start: int, batch: int,
                        expected_width: int = None,
                        expected_height: int = None,
                        prefer_raw: bool = True,
                        ordered_files=None):
    """Load batch frames plus one neighbor on each side for repair context.

    Returns (all_files, core_start, core_end) where all_files includes
    up to one extra frame before and after, and core_start/core_end
    mark the indices of the actual batch frames within all_files.

    When `ordered_files` is given (the GUI's per-run frame manifest), it is the
    canonical de-duped, capture-time-ordered list and is used verbatim, so the
    worker never re-derives order and the two sides cannot disagree.
    """
    all_sorted = list_sequence_files(frame_dir, prefer_raw, ordered_files)
    total = len(all_sorted)

    end = start + batch if batch > 0 else total
    end = min(end, total)

    # Extend by one frame on each side if available
    ext_start = max(0, start - 1)
    ext_end = min(total, end + 1)

    sliced = all_sorted[ext_start:ext_end]
    n_before_filter = len(sliced)
    sliced = _filter_by_resolution(sliced, expected_width, expected_height)
    # How many the resolution filter threw away, so the caller can say WHY a
    # batch came up empty instead of just reporting the count.
    load_with_neighbors.last_dropped = n_before_filter - len(sliced)
    load_with_neighbors.last_total = total

    core_start = start - ext_start
    core_end = core_start + (end - start)
    core_end = min(core_end, len(sliced))

    return sliced, core_start, core_end


def _resolve_target_dtype(frames, expected_bitdepth):
    """Pick the one dtype every frame in a batch should share.

    A folder can legitimately hold both 8-bit and 16-bit frames (e.g. most
    frames have a 16-bit TIFF/RAW twin we keep, but a few tail frames exist only
    as an 8-bit JPG). The hot-pixel, sky-mask and Star Bridge steps all assume a
    single dtype per batch, so the loader brings every frame to one target.

    Prefers the sequence-wide majority the GUI computed and passed as
    `expected_bitdepth` (8 or 16) so every batch normalizes to the same depth and
    the output stays consistent. When that isn't given (worker run standalone),
    falls back to this batch's own majority, with ties going to 16-bit so frames
    are never needlessly down-converted.
    """
    if expected_bitdepth == 16:
        return np.uint16
    if expected_bitdepth == 8:
        return np.uint8
    n16 = sum(1 for f in frames if f.dtype == np.uint16)
    n8 = sum(1 for f in frames if f.dtype == np.uint8)
    return np.uint16 if n16 >= n8 else np.uint8


def _match_bitdepth(img, target_dtype):
    """Return `img` converted to `target_dtype` (np.uint8 or np.uint16), or the
    same array unchanged when it already matches (the caller relies on identity
    to count how many frames were actually converted).

    8-bit -> 16-bit scales by 257 to fill the range (255 -> 65535); 16-bit ->
    8-bit drops the low byte. These are the exact conversions the save path
    already uses, so a normalized frame and a frame natively at that depth look
    identical downstream.
    """
    if img.dtype == target_dtype:
        return img
    if img.dtype.kind == "f":
        # 32-bit float TIFFs hold 0.0-1.0; scale to the target's full range.
        top = 65535.0 if target_dtype == np.uint16 else 255.0
        return np.clip(np.rint(img * top), 0, top).astype(target_dtype)
    if target_dtype == np.uint16:
        return img.astype(np.uint16) * 257
    return (img >> 8).astype(np.uint8)


_CENTROID_MOTION_PX = 20   # centroid offset above which a neighbor is a different object
_BRIGHT_TRAIL_RATIO  = 2.5  # 90th-pct inside brightness / median surrounding; above = real trail


def _is_bright_trail(comp_pixels, img_bgr):
    """Return (is_bright, ratio): True if mask pixels stand out from surroundings.

    Compares the 90th-percentile max-channel brightness of pixels inside the
    component mask against the median brightness of a surrounding ring. Any color
    (red, white, green) triggers the veto as long as the pixels are significantly
    brighter than the local sky background.
    """
    if img_bgr is None:
        return False, 0.0
    ys, xs = np.where(comp_pixels)
    if len(ys) == 0:
        return False, 0.0
    inside = img_bgr[ys, xs].astype(np.float32)
    inside_bright = float(np.percentile(np.max(inside, axis=1), 90))
    m = comp_pixels.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    ring = (cv2.dilate(m, kernel) > 0) & ~comp_pixels
    ry, rx = np.where(ring)
    if len(ry) == 0:
        return False, 0.0
    surrounding = img_bgr[ry, rx].astype(np.float32)
    surround_med = float(np.median(np.max(surrounding, axis=1)))
    if surround_med < 1:
        return False, 0.0
    ratio = round(inside_bright / surround_med, 2)
    return ratio >= _BRIGHT_TRAIL_RATIO, ratio


STATIC_FP_MIN_MATCHES = 3   # neighbouring frames a detection must match before it counts as a fixed object


def _suppress_static_fps(masks_all, core_start, core_end,
                         iou_threshold=0.70, min_matches=1,
                         raw_masks_all=None, frames_all=None, debug_out=None,
                         timing_out=None, removed_out=None):
    """Remove detection components that are static false positives.

    PURPOSE: The AI sometimes detects fixed foreground objects (building edges,
    rooflines, fence posts) as airplane trails because they are long, thin, and
    high-contrast against the sky. These false positives appear at the SAME pixel
    position in every frame. Real trails MOVE between frames, so even a trail that
    spans many frames never sits at the same pixel position twice; a static
    foreground object sits at exactly the same position in every frame. Suppression
    keys on same-position recurrence (high IoU at a near-identical centroid), not on
    how many frames a detection spans.

    HOW IT WORKS: For each detected component in a core frame N, we check the 8
    surrounding frames {N-4, N-3, N-2, N-1, N+1, N+2, N+3, N+4}. This covers any
    pair of frames that could serve as N-2 and N+2 of some center point (max
    distance = 4). The component counts as 1 occurrence (itself); if it also
    matches any 1 neighbor at iou_threshold IoU, the total is 2 and it is
    suppressed. The intermediate frames between the two matching frames do not
    need to fire.

    SPATIAL OPTIMIZATION: Neighbor comparisons use only the component's bounding
    box region instead of the full frame.  All pixels of a component lie within
    their own bbox, so (comp_pixels & nb_hit) is equivalent to
    (comp_pixels[bbox] & nb_hit[bbox]).  For a 6000x4000 frame with a 400x12
    trail bbox, this reduces each comparison from 24 million pixel ops to ~4 800 --
    roughly a 5 000x reduction per check.  Neighbor boolean masks are also
    precomputed once before the outer loop so the (mask > 0) conversion is not
    repeated for every component.

    Each neighbor is checked against BOTH the fitted polygon mask AND the raw SAHI
    hit map (raw_masks_all). A static FP that passes elongation filters in some
    frames but not others still leaves raw SAHI evidence in the skipped frames.
    Using both sources closes the gap.

    WHY IoU: Intersection over Union measures whether two detections are the same
    object. For the same physical object in two frames the IoU is 70-98% because
    the regions are similar in size and position. For a large merged detection that
    merely contains a small unrelated patch from a neighboring frame, the union is
    huge and the IoU is tiny (2-3%) even when the small patch is mostly inside the
    large one. Forward/reverse overlap ratios cannot distinguish this case because
    they use each region's own area as the denominator rather than the union.
    Validated values: Sompting Church rooflines 78-97%, cx=1802 skip-frame FP 73%,
    Green Park real trail (false suppression with prior logic) 2.4%.

    WHY ±4 WINDOW: Any two frames that are the N-2 and N+2 of some center point
    are at most 4 apart. Checking ±4 ensures that any such pair can see each other
    and trigger mutual suppression, even when the frames between them are empty.
    Real trails cannot reach 70% IoU with a static foreground object because they
    are moving -- their pixel position changes every frame.

    TWO VETOES prevent suppression of real trails even when IoU fires:

    Veto 1 -- Bright/distinctive pixels: if the detection pixels are significantly
    brighter than the local sky background (ratio >= _BRIGHT_TRAIL_RATIO), the
    component is a real trail (nav light, strobe, or bright streak) and is kept.
    This catches red, white, green, and any other bright airplane lights. Requires
    frames_all to be passed; skipped otherwise.

    Veto 3 -- Frame edge: if the component's bbox touches any image edge within
    20px, suppression is skipped entirely. Trails go off the page; static
    foreground objects (rooflines, fence posts, building edges) do not. This
    is the same 20px threshold used by the edge rescue in filter_masks_with_props
    and applies the same reasoning: proximity to the frame boundary is strong
    evidence of a real trail, not a fixed object.

    Veto 2 -- Centroid motion: when a neighbor matches at IoU >= iou_threshold,
    the centroid of the neighbor's pixels inside the component bounding box is
    compared to the component centroid. If the offset exceeds _CENTROID_MOTION_PX,
    the neighbor is at a different position and is NOT counted as a static match.
    This prevents two different airplanes on the same flight path from mutually
    suppressing each other.
    """
    # Precompute per-component records for every frame so the inner compare loop
    # can do a fast bbox-overlap check before touching any pixels.  Each record
    # stores the component's bbox, area, cropped boolean pixels, and source tag.
    # This replaces the prior full-frame OR mask: instead of slicing a 6000x4000
    # array for every (query component, neighbor frame) pair, we iterate a small
    # list (~5-15 items) and skip with four integer comparisons when bboxes don't
    # overlap -- zero numpy work for the common case of a real trail with no
    # neighbor at the same location.
    _t0_pre = time.perf_counter()
    _nb_comps = {}  # frame_idx -> list of {x1,y1,x2,y2,area,crop,source}
    for _fi in range(len(masks_all)):
        _m = masks_all[_fi]
        _src = "polygon"
        _use = (_m > 0).astype(np.uint8) if (_m is not None and _m.max() > 0) else None
        if _use is None and raw_masks_all is not None:
            _r = raw_masks_all[_fi] if _fi < len(raw_masks_all) else None
            if _r is not None and _r.max() > 0:
                _use = (_r > 0).astype(np.uint8)
                _src = "raw_sahi"
        if _use is None:
            _nb_comps[_fi] = []
            continue
        _nc, _lbl, _stats, _ = cv2.connectedComponentsWithStats(_use)
        _comps = []
        for _ci in range(1, _nc):
            _cx1 = int(_stats[_ci, cv2.CC_STAT_LEFT])
            _cy1 = int(_stats[_ci, cv2.CC_STAT_TOP])
            _cw  = int(_stats[_ci, cv2.CC_STAT_WIDTH])
            _ch  = int(_stats[_ci, cv2.CC_STAT_HEIGHT])
            _cx2, _cy2 = _cx1 + _cw - 1, _cy1 + _ch - 1
            _ca  = int(_stats[_ci, cv2.CC_STAT_AREA])
            _crop = (_lbl[_cy1:_cy2 + 1, _cx1:_cx2 + 1] == _ci)
            _comps.append((_cx1, _cy1, _cx2, _cy2, _ca, _crop, _src))
        _nb_comps[_fi] = _comps
    if timing_out is not None:
        timing_out["sfp_precompute_s"] = time.perf_counter() - _t0_pre

    # Pass 1: identify every component to suppress using the ORIGINAL unmodified masks.
    # All overlap checks happen before any mask is zeroed, so later frames see the
    # same reference masks as earlier frames. The prior single-pass approach zeroed
    # masks in order, causing the last 2 frames in a batch to lose their reference
    # points (already-zeroed earlier frames), which prevented suppression there.
    suppress_maps  = {}  # frame_idx -> bool array of pixels to zero
    debug_by_frame = {}  # frame_idx -> [suppressed records] for log
    kept_by_veto   = {}  # frame_idx -> [veto records] for log

    _t0_cmp = time.perf_counter()
    for i in range(core_start, core_end):
        mask = masks_all[i]
        if mask.max() == 0:
            continue

        h_mask, w_mask = mask.shape
        to_suppress = np.zeros(mask.shape, dtype=bool)

        for (x1, y1, x2, y2, comp_area, comp_crop, _) in _nb_comps.get(i, []):
            if comp_area == 0:
                continue

            # Centroid from bbox-local crop -- no full-frame array needed.
            _ys_loc, _xs_loc = np.where(comp_crop)
            cx = int(_xs_loc.mean()) + x1
            cy = int(_ys_loc.mean()) + y1

            # Frame-edge veto: trails go off the page -- static foreground
            # objects do not. If the bbox touches any image edge within 20px,
            # this is a trail entering or exiting the frame, not a static FP.
            if y1 <= 19 or y2 >= h_mask - 20 or x1 <= 19 or x2 >= w_mask - 20:
                kept_by_veto.setdefault(i, []).append({
                    "area": comp_area,
                    "cx": cx, "cy": cy,
                    "bbox": [x1, y1, x2, y2],
                    "veto": "frame_edge",
                    "reason": (
                        f"Suppression skipped: bbox touches frame edge within 20px "
                        f"(x1={x1} y1={y1} x2={x2} y2={y2}, frame {w_mask}x{h_mask}). "
                        f"Trails go off the page -- static foreground objects do not."
                    ),
                })
                continue

            matched_neighbors = []
            for ni in [i - 4, i - 3, i - 2, i - 1, i + 1, i + 2, i + 3, i + 4]:
                if ni < 0 or ni >= len(masks_all):
                    continue
                # Accumulate the union of all overlapping neighbor components
                # into a query-bbox-sized boolean array.  A static FP detected
                # as multiple fragments in a neighbor frame still triggers
                # suppression because the fragments are OR'd together before
                # IoU is computed -- same result as the original full-frame OR.
                _union_in_bbox = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=bool)
                _first_src = None
                # The neighbour pieces that really touch this detection, kept WHOLE. The overlap
                # is worked out on the box around the detection for speed, but the union area and
                # the centre must come from the whole pieces, or a small detection inside a much
                # longer neighbour scores 100 percent overlap (true: a few percent) and is thrown
                # away as 'static'.
                _touching = []
                for (_nx1, _ny1, _nx2, _ny2, _na, _ncrop, _nsrc) in _nb_comps.get(ni, []):
                    # Fast bbox overlap test -- O(1), no numpy.
                    if _nx2 < x1 or _nx1 > x2 or _ny2 < y1 or _ny1 > y2:
                        continue
                    # Overlap region in global coordinates.
                    _ox1, _oy1 = max(x1, _nx1), max(y1, _ny1)
                    _ox2, _oy2 = min(x2, _nx2), min(y2, _ny2)
                    _nb_slice = _ncrop[_oy1 - _ny1:_oy2 - _ny1 + 1,
                                       _ox1 - _nx1:_ox2 - _nx1 + 1]
                    _union_in_bbox[_oy1 - y1:_oy2 - y1 + 1,
                                   _ox1 - x1:_ox2 - x1 + 1] |= _nb_slice
                    if (_nb_slice & comp_crop[_oy1 - y1:_oy2 - y1 + 1,
                                              _ox1 - x1:_ox2 - x1 + 1]).any():
                        _touching.append((_nx1, _ny1, _na, _ncrop))
                    if _first_src is None:
                        _first_src = _nsrc
                _intersection = int((comp_crop & _union_in_bbox).sum())
                if _intersection == 0:
                    continue
                _union_area = int(sum(_t[2] for _t in _touching))   # whole pieces, not the cut-down box
                _iou = _intersection / (comp_area + _union_area - _intersection)
                if _iou < iou_threshold:
                    continue
                # Centroid motion veto: union centroid in the query bbox must
                # be close to the query component centroid.
                _wsum = _sx = _sy = 0.0
                for (_tx1, _ty1, _ta, _tcrop) in _touching:
                    _tyy, _txx = np.where(_tcrop)
                    _sx += float(_txx.mean() + _tx1) * _ta
                    _sy += float(_tyy.mean() + _ty1) * _ta
                    _wsum += _ta
                if _wsum > 0:
                    _nb_cx_f = _sx / _wsum
                    _nb_cy_f = _sy / _wsum
                    _centroid_dist = float(np.sqrt((cx - _nb_cx_f) ** 2
                                                   + (cy - _nb_cy_f) ** 2))
                    if _centroid_dist > _CENTROID_MOTION_PX:
                        continue
                matched_neighbors.append({
                    "frame_idx": ni,
                    "source": _first_src or "polygon",
                    "iou_pct": round(_iou * 100, 1),
                    "local_nb_area": _union_area,
                })

            if len(matched_neighbors) >= min_matches:
                # Bright-trail veto: if pixels inside the component are
                # significantly brighter than the surrounding sky, it is a
                # real trail (nav light, strobe, or bright streak) -- keep it
                # regardless of the neighbor match count.
                if frames_all is not None and i < len(frames_all):
                    # Looked at on a crop around the component, not the whole photograph
                    # (modules/static_filter_helpers.py): same answer, 1.9 s a batch faster.
                    _tv = time.perf_counter()
                    is_bright, bright_ratio = is_bright_trail_boxed(
                        comp_crop, (x1, y1, x2, y2), frames_all[i], _BRIGHT_TRAIL_RATIO)
                    step_timer.add("static.bright_trail_veto", time.perf_counter() - _tv)
                    step_timer.count("static.bright_trail_veto", "kept_as_bright" if is_bright else "judged_static")
                    if is_bright:
                        match_desc = "; ".join(
                            f"frame {m['frame_idx']} via {m['source']} (IoU {m['iou_pct']}%)"
                            for m in matched_neighbors
                        )
                        kept_by_veto.setdefault(i, []).append({
                            "area": comp_area,
                            "cx": cx, "cy": cy,
                            "bbox": [x1, y1, x2, y2],
                            "match_count": len(matched_neighbors),
                            "matched_neighbors": matched_neighbors,
                            "veto": "bright_trail",
                            "bright_ratio": bright_ratio,
                            "reason": (
                                f"Kept despite {len(matched_neighbors)} neighbor match(es) "
                                f"({match_desc}): detection pixels are {bright_ratio}x "
                                f"brighter than surroundings -- real trail "
                                f"(nav light, strobe, or bright streak)."
                            ),
                        })
                        continue  # do not suppress

                to_suppress[y1:y2 + 1, x1:x2 + 1] |= comp_crop
                match_desc = "; ".join(
                    f"frame {m['frame_idx']} via {m['source']} (IoU {m['iou_pct']}%)"
                    for m in matched_neighbors
                )
                reason = (
                    f"Matched {match_desc} at IoU >= {iou_threshold*100:.0f}%. "
                    f"Same pixel position in {len(matched_neighbors)} neighboring "
                    f"frame(s) within ±4 window -- consistent with static foreground "
                    f"object (roofline, fence post, building edge). "
                    f"cx={cx} cy={cy} area={comp_area}px."
                )
                debug_by_frame.setdefault(i, []).append({
                    "area": comp_area,
                    "cx": cx, "cy": cy,
                    "bbox": [x1, y1, x2, y2],
                    "match_count": len(matched_neighbors),
                    "matched_neighbors": matched_neighbors,
                    "reason": reason,
                })

        if to_suppress.any():
            suppress_maps[i] = to_suppress

    if timing_out is not None:
        timing_out["sfp_compare_s"] = time.perf_counter() - _t0_cmp

    # Pass 2: apply all suppressions now that overlap checks are complete.
    # removed_out (when given) receives {frame_index: boolean removed-pixel map}
    # so the caller can apply the SAME verdict to its per-polygon lists -- the
    # repair step and the _polys.json export read those lists, and without this
    # they kept cleaning/exporting detections the suppressor had rejected
    # (the GoPro plume: rejected on 21 straight frames, yet repaired and
    # uploaded to CVAT on all 21 -- todo #94).
    _t0_apply = time.perf_counter()
    suppressed_count = 0
    for i, to_suppress in suppress_maps.items():
        masks_all[i][to_suppress] = 0
        if removed_out is not None:
            removed_out[i] = to_suppress
        n_cc, _ = cv2.connectedComponents(to_suppress.astype(np.uint8))
        suppressed_count += max(0, n_cc - 1)
    if timing_out is not None:
        timing_out["sfp_apply_s"] = time.perf_counter() - _t0_apply

    if debug_out is not None:
        debug_out["suppressed_by_frame"] = debug_by_frame
        debug_out["kept_by_veto_by_frame"] = kept_by_veto

    return suppressed_count


def main():
    """Entry point for one batch. Parses command-line arguments, runs the full
    detect-then-repair pipeline on the requested frame range, and writes cleaned
    frames to the output folder.

    This is the whole job the worker subprocess does. The GUI launches one of
    these per 20-frame batch with the input/output folders, the model path, and
    the batch window (--start / --batch). There are no return values: progress and
    results are printed to stdout (the GUI parses lines like FRAME_TRAIL_COUNT and
    BATCH_TRAIL_COUNT), and the process exits non-zero on fatal errors.

    The flow, top to bottom:
      1. Parse args and set up output folders + (dev-only) the JSONL run logger.
      2. Define the nested output-writing / EXIF helpers (closures over args).
      3. Load the batch frames plus one neighbor on each side, reading EXIF/ICC,
         stripping alpha, applying orientation, evening out any mixed bit depth
         to one target, and bailing on mixed portrait/landscape shapes.
      4. Optional hot-pixel repair on the foreground (only when a mask is given).
      5. Step 1 — detect trails per frame via the SAHI pipeline, then run the
         static-FP suppressor (1c) and edge rescue (1d).
      6. Step 2 — Star Bridge repair each detected trail and write each frame.
      7. Print timing + summary and close the logger.

    Many helpers below are defined INSIDE main() on purpose: they close over
    `args`, `output_dir`, `cleaned_dir`, and the per-run `_stamp` string, so they
    can't be module-level functions without threading all of that through.
    """
    step_timer.reset()      # this batch's own step times and counts (modules/step_timer.py)
    parser = argparse.ArgumentParser(
        description="astro_clean_v5 — YOLO-based airplane trail removal")
    parser.add_argument("input_dir")
    parser.add_argument("-o", "--output-dir", required=True)
    parser.add_argument("--model", required=True, help="Path to YOLO .pt model")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--frame-manifest", default=None,
                        help="Path to a file listing the exact ordered frame "
                             "paths (one per line) the GUI planned. When given, "
                             "the worker uses this order verbatim instead of "
                             "re-listing the folder, so the two stay in lockstep.")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--dilate", type=int, default=1)
    parser.add_argument("--device", default="auto",
                        help="Inference device: auto, cuda, mps, cpu "
                             "(default auto picks cuda > mps > cpu)")
    parser.add_argument("--min-area", type=int, default=1000,
                        help="Min trail component area in pixels (default 1000)")
    parser.add_argument("--legacy-size-gate", action="store_true",
                        help="Use the old fixed pixel-area floor (--min-area) instead of the star-size rule "
                             "(keep a detection if red, longer than the longest star, or fatter than a star; "
                             "star size measured per set). For A/B comparisons.")
    parser.add_argument("--no-mover-rescue", action="store_true",
                        help="Turn off the mover rescue (Step 1e), which keeps a star-sized dash that has no "
                             "partner in the neighbouring frames because it moved. For A/B comparisons.")
    parser.add_argument("--no-peel-crossings", action="store_true",
                        help="Turn off the crossing peel (one rectangle per trail where trails cross) and "
                             "use only the older spine-and-tips splitter. For A/B comparisons.")
    parser.add_argument("--foreground-mask", type=str, default=None,
                        help="Path to foreground mask (white=foreground to exclude)")
    parser.add_argument("--gap-fill", action="store_true",
                        help="Gap Fill: fold the in-between steps of the star motion into each "
                             "cleaned frame just before it is written, so stars are short dashes "
                             "and a stack of the frames has no gaps (modules/gapfill.py). Off by "
                             "default; takes about 3-4 s a frame.")
    parser.add_argument("--dev-skip-ai", action="store_true",
                        help="DEVELOPER TEST ONLY: skip the AI detection entirely (empty mask for every "
                             "frame) so only the second look, repair and write steps run. For timing a "
                             "possible Turbo mode. The app never sets this.")
    parser.add_argument("--no-second-look", action="store_true",
                        help="Turn OFF the second look for long lines (for A/B tests only). It is on "
                             "for every clean: each frame is compared with the one before and after to "
                             "catch long thin lines (satellites, planes) the AI missed, and they are "
                             "added to the cleaning mask (modules/neighbor_net.py). A supplement to "
                             "the AI, not a replacement.")
    parser.add_argument("--remove-specks", action="store_true",
                        help="Remove sky hot pixels and colored specks from every photo "
                             "before Gap Fill and before it is written")
    parser.add_argument("--speck-map", type=str, default=None,
                        help="Path of the whole-run hot-pixel speck map (read if it exists, built "
                             "from photos spread across the run and saved if not); used with "
                             "--remove-specks")
    parser.add_argument("--skip-boundary", type=int, default=0,
                        help="Skip first/last N frames from output (default 0)")
    parser.add_argument("--hot-pixel-map", type=str, default=None,
                        help="Path to hot pixel map file (load if exists, save if not)")
    parser.add_argument("--save-masks", action="store_true",
                        help="Save detection masks to <output>/STC Extras/masks/")
    parser.add_argument("--save-detections", action="store_true",
                        help="Save ONLY the per-frame detection polygons "
                             "(<stem>_polys.json) to <output>/STC Extras/masks/, no "
                             "PNGs. Feeds the Red Trail Map.")
    parser.add_argument("--twin-prefer", choices=["raw", "nonraw"], default="raw",
                        help="When a frame exists as both a RAW and a JPG/TIFF, "
                             "which to process. Mirrors the GUI's one-time prompt; "
                             "default RAW.")
    parser.add_argument("--output-format", choices=["jpg", "tif8", "tif16"],
                        default="jpg",
                        help="Output file format (default jpg)")
    parser.add_argument("--jpeg-quality", type=int, default=95,
                        help="JPEG quality 60-100 (default 95)")
    parser.add_argument("--expected-width", type=int, default=None,
                        help="Expected image width — when provided, skips per-batch resolution detection")
    parser.add_argument("--expected-height", type=int, default=None,
                        help="Expected image height")
    parser.add_argument("--expected-bitdepth", type=int, choices=[8, 16], default=None,
                        help="Target storage bit depth (8 or 16). Frames not at "
                             "this depth are converted so each batch is uniform. "
                             "The GUI passes the sequence-wide majority; when "
                             "omitted the worker uses the batch's own majority.")
    parser.add_argument("--run-log-ts", default=None,
                        help="Shared run-log timestamp from the app so every batch of one "
                             "run appends to ONE run_log_<ts>.jsonl instead of one file per "
                             "batch. Omitted on a standalone run -> the engine stamps its own.")
    args = parser.parse_args()

    _crumb("BATCHSTART", extra=f"start={args.start} count={args.batch}")

    # Dev flag: auto-enable mask saving when ~/.star_trail_cleanr/.dev_save_masks exists
    if not args.save_masks and (Path.home() / ".star_trail_cleanr" / ".dev_save_masks").exists():
        args.save_masks = True

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # ── Never write into the photo folder ────────────────────────────────────
    # Cleaned frames are saved under their originals' names, so an output folder
    # that is also a source folder would overwrite the originals. Checked against
    # the input folder AND the folder of every listed frame, before anything at all
    # is written. The app refuses this too; this is the second lock (2026-12-14).
    from modules.io_safe import same_folder
    _source_dirs = {str(input_dir)}
    if args.frame_manifest:
        from modules.frame_list import read_manifest
        _source_dirs |= {os.path.dirname(os.path.abspath(str(f)))
                         for f in read_manifest(args.frame_manifest)}
    if any(same_folder(output_dir, d) for d in _source_dirs):
        print(
            f"\nERROR: The output folder is the same folder as your photos:\n  {output_dir}\n\n"
            "Saving there would write over your original photos. Pick a different "
            'output folder, such as a "cleaned" folder inside your photo folder.',
            flush=True,
        )
        sys.exit(2)

    # ── Can we actually write where we were told to? Ask now, not in 20 minutes ──
    # Every later step assumes the output folder exists and accepts files: the run
    # log folder below, cleaned_dir, masks_dir, and every frame written. Each of
    # those was an unguarded mkdir, so an unwritable folder produced a raw Python
    # traceback -- and it did so AFTER the frames were loaded and detection had
    # run, throwing away the slowest part of the job to report something knowable
    # in the first second. (Found 2026-09-08 while reproducing Sean's write
    # failure: pointing a run at a read-only folder crashed in pathlib.mkdir.)
    #
    # The probe is a real create-write-delete, not a permissions inspection: on
    # Windows an ACL can look permissive and still refuse, and a network share can
    # accept the folder and reject the file. Only writing proves writability.
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        _probe = output_dir / ".stc_write_probe"
        _probe.write_bytes(b"stc")
        _probe.unlink()
    except (PermissionError, OSError) as _err:
        print(
            f"\nERROR: Cannot write to the output folder:\n  {output_dir}\n\n"
            "The folder may be on a read-only drive, synced by OneDrive, or you "
            "may not have permission to write there. Pick a different output "
            "folder and try again.\n\n"
            f"(Detail: {type(_err).__name__}: {_err})",
            flush=True,
        )
        sys.exit(2)

    # ── Dev-only run logger ───────────────────────────────────────────────────
    # Written to {output_dir}/STC Extras/run_log_{timestamp}.jsonl.
    # Dev-only: sys.frozen is True in the frozen bundle, so users never get this file.
    _is_dev = not getattr(sys, "frozen", False)
    if _is_dev:
        _ws_dir = output_dir / WORKSPACE_NAME
        _ws_dir.mkdir(parents=True, exist_ok=True)
        # Use the app-supplied run timestamp so every batch of one run appends to
        # the same file; fall back to our own stamp for a standalone run.
        _log_ts = args.run_log_ts or time.strftime("%Y-%m-%d_%H-%M-%S")
        logger = RunLogger(str(_ws_dir / f"run_log_{_log_ts}.jsonl"))
    else:
        logger = None

    def _write_output(stem: str, img: np.ndarray, icc_profile=None, exif_bytes=None, dpi=None, src=None):
        """Save one cleaned frame, turning a write failure into a clear user message.

        Wraps _write_output_inner so that a write failure prints a plain-English
        instruction and exits cleanly with code 2 instead of dumping a raw
        traceback. `stem` is the output filename without extension; `img` is the
        BGR image array; `icc_profile`/`exif_bytes`/`dpi` are metadata to embed.

        THE MESSAGE DEPENDS ON WHETHER ANY FRAME GOT THROUGH, and that distinction
        is the whole point of the counter below. Sentry 2026-09-08 (Sean, Windows,
        writing to a D: drive): the run wrote five frames and then failed on the
        sixth with "Invalid argument", and we told him the folder might be
        read-only, synced by OneDrive, or open in another app. All three were
        impossible -- five files had just landed in that same folder. He was sent
        hunting the wrong thing.

        Nothing written yet really is a permissions/sync problem. Failing partway
        means the drive stopped accepting files: full, disconnected, or blocked by
        security software. Free space at that moment is the number that separates
        them, so it is reported rather than guessed at -- the same text reaches the
        user on screen and us in the crash report, so it has to be true for both.
        """
        from PIL import Image
        try:
            _r = _write_output_inner(stem, img, icc_profile=icc_profile,
                                     exif_bytes=exif_bytes, dpi=dpi, src=src)
            _write_output.written += 1
            return _r
        except (PermissionError, OSError) as _err:
            _done = _write_output.written
            try:
                import shutil as _sh
                _free = _sh.disk_usage(str(cleaned_dir)).free
                _free_txt = f"{_free / 1_073_741_824:.1f} GB free on that drive"
            except Exception:
                _free_txt = "could not read the free space on that drive"
            if _done == 0:
                _why = ("The output folder may be on a read-only drive, synced by "
                        "OneDrive, or a file there may be open in another app. "
                        "Pick a different output folder and try again.")
            else:
                _why = (f"{_done} frame(s) were written to this folder first, so it "
                        "is not a permissions problem. The drive stopped accepting "
                        "files partway through: it may be full, it may have "
                        "disconnected, or security software may be blocking it. "
                        "Check the free space, then try a folder on your main "
                        "internal drive.")
            print(
                f"\nERROR: Cannot write cleaned frame to:\n  {output_dir}\n\n"
                f"{_why}\n\n"
                f"(Detail: {type(_err).__name__}: {_err}; "
                f"{_done} frame(s) already written; {_free_txt})",
                flush=True,
            )
            sys.exit(2)

    _write_output.written = 0     # frames successfully written this batch

    def _grey_plane(rgb: np.ndarray):
        """The single channel to write back when the source frames were black and
        white, or None to write colour as usual.

        The reader promotes a one-channel file to three so the pipeline can work
        on it, and writing those three back would hand a telescope user files
        three times the size of the ones they gave us. Star Bridge borrows from
        neighbouring frames that were equally grey, so the channels come out
        identical -- but this CHECKS rather than assuming, because writing a real
        colour photo as one channel would throw away data that is actually there.
        """
        if not _mono_source or rgb.ndim != 3 or rgb.shape[2] != 3:
            return None
        if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
                and np.array_equal(rgb[:, :, 1], rgb[:, :, 2])):
            return None
        return np.ascontiguousarray(rgb[:, :, 0])

    def _write_output_inner(stem: str, img: np.ndarray, icc_profile=None, exif_bytes=None, dpi=None, src=None):
        """Encode and write one cleaned frame in the chosen output format.

        Branches on args.output_format:
          - "jpg": down-shift 16-bit to 8-bit if needed, convert BGR->RGB, save via
            PIL with no chroma subsampling and the (size-fitted) EXIF.
          - "tif8": same 8-bit path but written as TIFF; retries without EXIF if
            libtiff rejects the EXIF block.
          - "tif16": full 16-bit RGB written via tifffile, because PIL has no native
            16-bit RGB save mode. 8-bit inputs are scaled up by *257 to fill 16 bits.
        ICC profile and DPI are embedded when supplied. After writing, stamps the
        Software string into the macOS Finder comment. `img` is a BGR array;
        OpenCV/PIL color order conversions happen here.

        Both TIFF branches write a single greyscale channel instead of three when
        the source frames were black and white (see `_grey_plane`), so telescope
        subs and mono-camera frames come back the size they went in. JPEG is
        always written as RGB.
        """
        from PIL import Image
        _tenc = time.perf_counter()
        if args.output_format == "jpg":
            out = img if img.dtype == np.uint8 else (img >> 8).astype(np.uint8)
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)   # no mode=: Pillow 13 removed it; RGB is inferred
            save_kwargs = {"quality": int(args.jpeg_quality), "subsampling": 0}
            if icc_profile:
                save_kwargs["icc_profile"] = icc_profile
            _jpeg_exif = _fit_exif_for_jpeg(exif_bytes)
            if _jpeg_exif:
                save_kwargs["exif"] = _jpeg_exif
            if dpi:
                save_kwargs["dpi"] = dpi
            out_path = str(cleaned_dir / (stem + ".jpg"))
            pil.save(out_path, "JPEG", **save_kwargs)
            # An Insta360 .insp source keeps the camera's own data: its header blocks
            # and trailer are copied onto the cleaned picture and the file is named
            # .insp (see modules/insp_carry.py). A source that is not a well-formed
            # .insp, or any failure, leaves the plain .jpg just written.
            if src is not None and str(src).lower().endswith(".insp"):
                from modules.insp_carry import carry_insta360
                _insp_path = str(cleaned_dir / (stem + ".insp"))
                if carry_insta360(str(src), out_path, _insp_path):
                    out_path = _insp_path
                else:
                    print(f"  NOTE: could not read the Insta360 data in "
                          f"{os.path.basename(str(src))}; wrote a plain .jpg for it.",
                          flush=True)
        elif args.output_format == "tif8":
            out = img if img.dtype == np.uint8 else (img >> 8).astype(np.uint8)
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            _grey = _grey_plane(rgb)
            pil = (Image.fromarray(_grey) if _grey is not None
                   else Image.fromarray(rgb))
            save_kwargs = {}
            if icc_profile:
                save_kwargs["icc_profile"] = icc_profile
            _tiff_exif = _fit_exif_for_tiff(exif_bytes)
            if _tiff_exif:
                save_kwargs["exif"] = _tiff_exif
            if dpi:
                save_kwargs["dpi"] = dpi
            out_path = str(cleaned_dir / (stem + ".tif"))
            try:
                pil.save(out_path, "TIFF", **save_kwargs)
            except RuntimeError:
                save_kwargs.pop("exif", None)
                pil.save(out_path, "TIFF", **save_kwargs)
        else:  # tif16
            # PIL has no first-class 16-bit RGB image mode, so its fromarray
            # raises KeyError on uint16 RGB arrays. Use tifffile (a scientific
            # TIFF library, pinned explicitly in build_helper.py) to write
            # the file. Lazy import keeps it out of the JPG / tif8 hot path.
            import tifffile
            if img.dtype == np.uint16:
                out = img
            else:
                out = img.astype(np.uint16) * 257
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            _grey = _grey_plane(rgb)
            if _grey is not None:
                rgb = _grey
            extratags = []
            if icc_profile:
                # TIFF tag 34675 = InterColorProfile (ICC). 'B' = byte array.
                extratags.append((34675, 'B', len(icc_profile), icc_profile, False))
            # tifffile (unlike the JPEG / tif8 PIL path) does NOT embed the EXIF
            # block, so the capture date was dropped for EVERY source on 16-bit
            # TIFF -- the exact format RAW shooters are told to use for full bit
            # depth. Carry the human-meaningful tags across as standard TIFF
            # tags. Wrapped so a malformed EXIF block can never break the write.
            try:
                if exif_bytes:
                    from PIL import Image as _PILImage
                    _ex = _PILImage.Exif(); _ex.load(exif_bytes)
                    # THE SHUTTER TIME FIRST, and this order matters. 306 is the
                    # file's own date, which an editor stamps when it EXPORTS the
                    # file -- not when the picture was taken. Copying that was
                    # putting an export stamp on the cleaned frame and throwing
                    # the real capture time away, because the shutter time
                    # (DateTimeOriginal, 0x9003) lives in the EXIF sub-block that
                    # this writer cannot carry across.
                    #
                    # Cheryl's frames came out of Camera Raw two days after the
                    # shoot, seconds apart and NOT in shooting order, so the
                    # cleaned files claimed to be taken then. Her Star Log showed
                    # the export date, and her timelapse played 001, 002, 004,
                    # 003 -- a visible stumble Bruce spotted (2026-08-30).
                    #
                    # 306 is defined as the date the image was created, so for a
                    # photograph the shutter is the honest value to put there.
                    try:
                        _sub = _ex.get_ifd(0x8769)
                    except Exception:
                        _sub = {}
                    _dt = _sub.get(0x9003) or _ex.get(306)
                    _mk = _ex.get(271)      # Make
                    _md = _ex.get(272)      # Model
                    if _dt:
                        extratags.append((306, 's', 0, str(_dt), True))
                        # Also written where a photo's capture time BELONGS, so
                        # anything that looks for the shutter time specifically
                        # (our own frame ordering, exiftool, Lightroom) finds it
                        # rather than falling back to the file date.
                        extratags.append((0x9003, 's', 0, str(_dt), True))
                    if _mk:
                        extratags.append((271, 's', 0, str(_mk), True))
                    if _md:
                        extratags.append((272, 's', 0, str(_md), True))
            except Exception:
                pass
            # Orientation normal: pixels are turned upright before write, so the
            # source's rotate tag must not ride along (would double-rotate).
            extratags.append((274, 'H', 1, 1, True))
            tiff_kwargs = {
                # "minisblack" = a single greyscale channel, black at zero. A
                # black-and-white source is written back the way it arrived.
                "photometric": "minisblack" if _grey is not None else "rgb",
                "software": _stamp,
                "extratags": extratags,
            }
            if dpi:
                # tifffile expects (xres, yres) floats and a unit string.
                tiff_kwargs["resolution"] = (float(dpi[0]), float(dpi[1]))
                tiff_kwargs["resolutionunit"] = "inch"
            out_path = str(cleaned_dir / (stem + ".tif"))
            tifffile.imwrite(out_path, rgb, **tiff_kwargs)
        step_timer.add("write.encode", time.perf_counter() - _tenc)
        step_timer.count("write.encode", "frames_" + str(args.output_format))
        _tfc = time.perf_counter()
        _write_finder_comment(out_path)       # queued; stamped for the whole batch at once
        step_timer.add("write.finder_comment_queue", time.perf_counter() - _tfc)
    cleaned_dir = output_dir
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = (output_dir / WORKSPACE_NAME / "masks"
                 if (args.save_masks or args.save_detections) else None)
    if masks_dir:
        masks_dir.mkdir(parents=True, exist_ok=True)

    # ── Load foreground mask → invert to sky mask ─────────────────────────
    sky_mask = None
    fg_mask = None
    if args.foreground_mask:
        fg_mask = robust_imread(args.foreground_mask, cv2.IMREAD_GRAYSCALE)
        if fg_mask is None:
            print(f"  WARN: foreground mask could not be loaded - continuing without it: {args.foreground_mask}")
        else:
            sky_mask = cv2.bitwise_not(fg_mask)
            print(f"  Applying sky mask")

    # ── Load frames ───────────────────────────────────────────────────────
    _ordered = None
    if args.frame_manifest:
        from modules.frame_list import read_manifest
        _ordered = read_manifest(args.frame_manifest)
    frame_files_all, core_start, core_end = load_with_neighbors(
        input_dir, args.start, args.batch,
        args.expected_width, args.expected_height,
        prefer_raw=(args.twin_prefer == "raw"),
        ordered_files=_ordered)
    frame_files = frame_files_all[core_start:core_end]  # core batch files
    n = len(frame_files)
    n_all = len(frame_files_all)
    if n < 3:
        # Say WHAT HAPPENED, not just the count. Two users lost a day to this on
        # 2026-08-11 (Sentry): the message read "need >= 3 frames (got 0)", which
        # tells nobody that the app had handed itself a frame list that did not
        # match its own batch plan. If the resolution filter is what emptied the
        # batch, name that -- it is the difference between a mystery and a
        # sentence a person can act on.
        dropped = getattr(load_with_neighbors, "last_dropped", 0)
        if dropped:
            _unr = getattr(_filter_by_resolution, "last_unreadable", 0)
            _wrong = getattr(_filter_by_resolution, "last_wrong_sizes", [])
            _seen = ", ".join(sorted({f"{w}x{h}" for w, h in _wrong})[:5])
            _parts = []
            if _wrong:
                _parts.append(f"{len(_wrong)} were a different size ({_seen})")
            if _unr:
                _parts.append(f"{_unr} could not be read")
            print(f"ERROR: none of the frames in this batch could be used "
                  f"(expected {args.expected_width}x{args.expected_height}) -- "
                  f"{'; '.join(_parts) or str(dropped) + ' were skipped'}, "
                  f"leaving {n}. This batch cannot be cleaned.")
        else:
            print(f"ERROR: this batch has only {n} frame(s); cleaning needs at "
                  f"least 3 (each frame is repaired using its neighbours).")
        sys.exit(1)

    # Grab ICC profile + DPI from the first core frame so output inherits the color
    # profile (Adobe RGB, ProPhoto, etc.) instead of being tagged as raw sRGB. These
    # are constant across a sequence. EXIF (capture date/time, exposure, lens, GPS) is
    # read PER FRAME at write time from each frame's own file — never shared across the
    # batch — so every cleaned frame keeps its own original capture metadata.
    # _source_metadata reads RAW from its embedded preview (PIL can't open a RAW
    # directly, and asking it to would trip the engine's pi-heif auto-install
    # hang); JPEG/TIFF read from the file. ICC may be absent on a RAW preview,
    # leaving output tagged sRGB, which is correct for a RAW preview.
    _, icc_profile, dpi = _source_metadata(frame_files_all[core_start])

    # Build the Software-tag stamp that goes into every cleaned file's EXIF.
    # Format: "Star Trail CleanR v<app> / Trail Detector v<model> / www.startrailcleanr.com"
    def _resolve_app_version():
        """Read the app version string from version.txt for the EXIF Software stamp.

        Looks beside the executable in the frozen bundle (sys._MEIPASS) or beside
        this source file when running live. Returns "?" if the file is missing or
        unreadable so the stamp still builds.
        """
        try:
            base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
            with open(os.path.join(base, "version.txt")) as vf:
                return vf.read().strip()
        except Exception:
            return "?"

    def _resolve_model_version():
        """Return the trained detector version (e.g. "v4") for the EXIF Software stamp.

        Asks model_update.local_model_version() for the installed model release tag
        (like "model-v4") and extracts the numeric part as "vN". Falls back to the
        raw tag, then "?", on any failure.
        """
        try:
            from modules.model_update import local_model_version
            import re
            tag = local_model_version()
            m = re.match(r"^model-v(\d+(?:\.\d+)?)", tag or "")
            return f"v{m.group(1)}" if m else (tag or "?")
        except Exception:
            return "?"

    _stamp = f"Star Trail CleanR v{_resolve_app_version()} / Trail Detector {_resolve_model_version()} / www.startrailcleanr.com"

    def _stamp_exif(source_bytes):
        """Return EXIF bytes with Software stamp added. Preserves all source EXIF unchanged."""
        try:
            from PIL import Image as _PILImage
            ex = _PILImage.Exif()
            if source_bytes:
                ex.load(source_bytes)
            ex[0x0131] = _stamp  # Software tag — shown in Lightroom, Photoshop, and EXIF viewers
            ex[0x0112] = 1       # Orientation = normal. Pixels are turned upright on read,
                                 # so the source's rotate tag must NOT ride along, or the
                                 # viewer would rotate already-upright pixels (double rotation).
            return ex.tobytes()
        except Exception:
            return source_bytes

    def _frame_exif_bytes(path):
        """Read a single frame's OWN EXIF bytes from its source file. For RAW the
        EXIF is read from the file's embedded preview (PIL cannot open a RAW
        directly); for JPEG/TIFF, from the file itself. Returns None when no EXIF
        is available. Called once per output frame so each cleaned file inherits
        ITS OWN capture date/time, exposure, and camera — never the batch
        leader's. Only the Software comment and orientation tag are added on top
        (see _stamp_exif)."""
        return _source_metadata(path)[0]

    def _volume_keeps_xattrs(out_path: str) -> bool:
        """Can this folder's drive store an extended attribute WITHOUT leaving a
        hidden companion file behind?

        Tested by doing it, not by guessing from the filesystem's name: write a
        throwaway file in the folder, tag it, and look for the "._" twin macOS
        creates when it has nowhere native to put the tag. Both files are removed
        either way. Answered once per folder -- a run writes hundreds of frames
        and the answer cannot change between them.

        Any surprise counts as "no". Declining to write a cosmetic comment costs
        the user nothing; littering their drive with files that every frame count
        in the app would then have to see past costs them a run.

        Uses the /usr/bin/xattr TOOL, not os.setxattr -- the latter does not exist
        on macOS (it is Linux-only), so an earlier version of this probe raised
        every time and would have quietly switched the comment off for every Mac
        user rather than only the ones who needed it off."""
        folder = os.path.dirname(out_path) or "."
        cache = _volume_keeps_xattrs.__dict__.setdefault("_cache", {})
        if folder in cache:
            return cache[folder]
        ok = False
        probe = os.path.join(folder, ".stc_xattr_probe")
        twin = os.path.join(folder, "._.stc_xattr_probe")
        try:
            import subprocess as _sp
            with open(probe, "wb") as _f:
                _f.write(b"x")
            _r = _sp.run(["/usr/bin/xattr", "-w",
                          "com.apple.metadata:kMDItemFinderComment", "probe", probe],
                         capture_output=True, timeout=5)
            ok = _r.returncode == 0 and not os.path.exists(twin)
        except Exception:
            ok = False
        finally:
            for _p in (probe, twin):
                try:
                    os.remove(_p)
                except OSError:
                    pass
        if not ok:
            print("  note: this drive cannot store file comments without leaving "
                  "hidden companion files, so the app/version stamp is skipped",
                  flush=True)
        cache[folder] = ok
        return ok

    _finder_queue = []      # files waiting for their Finder comment (stamped together after the batch)

    def _write_finder_comment(out_path: str) -> None:
        """Stamp the app and version into the file's Finder Comments field, so a
        cleaned frame carries its own provenance. macOS only; a no-op elsewhere.

        SKIPPED ON DRIVES THAT CANNOT HOLD IT, and that matters more than the
        comment does. A Finder comment is an extended attribute. On exFAT, FAT and
        most network shares there is nowhere native to keep one, so macOS invents
        a hidden companion file called "._" plus the original name -- same
        extension, sorts first. A user cleaning 399 frames to a portable drive
        ended up with 399 real photos and 399 lookalikes, which doubled every
        frame count and crashed the timelapse renderer (Jon B, 2026-08-30).

        The listing rule (frame_list.is_image_name) now ignores those files, so
        this is the second line of defence rather than the only one -- but leaving
        litter across a user's drive for a cosmetic stamp is not a trade worth
        making. If the volume cannot store the attribute, the comment is dropped
        and nothing else changes."""
        if sys.platform != 'darwin':
            return
        if not _volume_keeps_xattrs(out_path):
            step_timer.count("write.finder_comment_queue", "skipped_drive_cannot_hold_it")
            return
        _finder_queue.append(out_path)

    def _flush_finder_comments() -> None:
        """Stamp every queued file with ONE Finder launch for the whole batch.

        The comment used to be set by starting a separate AppleScript process for each
        frame (170 to 210 ms each, measured 2026-11-18: 1.0 to 1.7 s a batch of 6 to 8
        frames). The same comment now goes on the same files in one launch. If that one
        launch fails, it falls back to one file at a time, as before."""
        paths = list(_finder_queue)
        _finder_queue.clear()
        if not paths:
            return
        import subprocess as _sp
        _safe = _stamp.replace('"', '').replace('\\', '')

        def _q(path):
            """Escape a path for use inside a double-quoted AppleScript string."""
            return path.replace('\\', '\\\\').replace('"', '\\"')
        _t = time.perf_counter()
        _ok = False
        try:
            script = 'tell application "Finder"\n' + "".join(
                f'set comment of (POSIX file "{_q(p)}" as alias) to "{_safe}"\n' for p in paths
            ) + 'end tell\n'
            r = _sp.run(['osascript', '-'], input=script, text=True,
                        capture_output=True, timeout=10 + 1.0 * len(paths))
            _ok = (r.returncode == 0)
        except Exception:
            _ok = False
        if _ok:
            step_timer.count("batch.finder_comments", "stamped_in_one_launch", len(paths))
        else:
            step_timer.count("batch.finder_comments", "one_launch_failed_fell_back_to_each_file")
            for p in paths:
                try:
                    _sp.run(['osascript', '-e',
                             f'tell application "Finder" to set comment of (POSIX file "{p}" as alias) to "{_safe}"'],
                            capture_output=True, timeout=5)
                    step_timer.count("batch.finder_comments", "stamped_one_file")
                except Exception:
                    step_timer.count("batch.finder_comments", "failed_one_file")
        step_timer.add("batch.finder_comments", time.perf_counter() - _t)

    def _fit_exif_for_jpeg(exif_bytes):
        """Ensure EXIF fits in JPEG's 65535-byte APP1 limit. Customer data takes priority.
        Falls back: full EXIF > MakerNote-stripped EXIF > no EXIF (never crashes).
        MakerNote (0x927C) is manufacturer binary data no standard tool can read.
        """
        _JPEG_EXIF_MAX = 65000
        if not exif_bytes or len(exif_bytes) <= _JPEG_EXIF_MAX:
            return exif_bytes
        try:
            from PIL import Image as _PILImage
            ex = _PILImage.Exif()
            ex.load(exif_bytes)
            ex.pop(0x927C, None)
            trimmed = ex.tobytes()
            if len(trimmed) <= _JPEG_EXIF_MAX:
                return trimmed
        except Exception:
            pass
        return None  # save without EXIF rather than crash; originals are untouched

    def _fit_exif_for_tiff(exif_bytes):
        """Strip every tag that describes HOW the source file stored its pixels,
        plus MakerNote, before copying EXIF onto a TIFF we encode ourselves.

        We re-encode the pixels, so any tag describing the source's storage is a
        lie about our file. Two kinds of harm: some make libtiff refuse the save
        outright ("RuntimeError: Error setting from dictionary"), and some are
        accepted and silently corrupt the result.

        THE ONE THAT CORRUPTED FILES (Steven Labkoff, 2026-08-23): Lightroom
        exports TIFFs compressed with a horizontal PREDICTOR (tag 317). We write
        our 8-bit TIFFs UNCOMPRESSED (since v2.26, for Sequator), but 317 rode
        along in the copied EXIF, so the file said "these rows are differenced"
        over data that never was. Any reader that honours the tag runs a
        cumulative sum along every row and renders a screenful of static.
        Photoshop and Lightroom honour it. Finder's preview and StarStaX ignore
        it when compression is NONE, which is why the same file looked perfect
        in one place and destroyed in another, on 600 frames.

        It hit 8-bit only because the 16-bit path writes via tifffile and does
        not embed EXIF at all.

        So the rule is not "strip what libtiff complains about" but "strip
        everything about encoding, keep only what describes the PHOTOGRAPH"
        (capture time, camera, lens, exposure). Returns cleaned bytes; on any
        error returns the original so the save still runs.
        """
        if not exif_bytes:
            return exif_bytes
        # Tags describing the SOURCE file's storage. None of them can be
        # inherited by a file whose pixels we encode ourselves.
        _TIFF_STRUCTURAL = {
            256,  # ImageWidth
            257,  # ImageLength
            258,  # BitsPerSample
            259,  # Compression
            262,  # PhotometricInterpretation
            273,  # StripOffsets
            277,  # SamplesPerPixel
            278,  # RowsPerStrip
            279,  # StripByteCounts
            284,  # PlanarConfiguration
            317,  # Predictor — THE static-image bug; see the docstring
            320,  # ColorMap — palette data for a palette image, which ours is not
            322,  # TileWidth
            323,  # TileLength
            324,  # TileOffsets
            325,  # TileByteCounts
            338,  # ExtraSamples — describes alpha channels our RGB output lacks
            339,  # SampleFormat — int/float layout of the source's samples
            0x927C,  # MakerNote — proprietary binary with source-file offsets
        }
        try:
            from PIL import Image as _PILImage
            ex = _PILImage.Exif()
            ex.load(exif_bytes)
            for tag in _TIFF_STRUCTURAL:
                ex.pop(tag, None)
            return ex.tobytes()
        except Exception:
            return exif_bytes

    print(f"Loading {n} frames...")
    frames_all = []
    files_kept = []
    skipped = []
    skipped_before_core = 0
    skipped_in_core = 0
    _tread = time.perf_counter()
    _raw_decode_s = 0.0   # cumulative RAW debayer time (rawpy); 0 for JPG/TIFF
    _raw_decode_n = 0
    # Black-and-white sources (telescope subs converted from FITS, mono astro
    # cameras) are promoted to three channels by the reader so the pipeline can
    # work on them. Remember what the FILE was, so the writer can hand back a
    # greyscale TIFF instead of one three times the size. Counted over core
    # frames only -- those are the frames this batch writes.
    _mono_src_n = 0
    _core_loaded_n = 0
    # A few frames are read at once; they come back here one at a time, in file order,
    # so everything below (progress lines, bad-file prompt, counters) is unchanged.
    from modules.parallel_read import read_frames_in_order
    _decode_secs = {}      # each frame's own read time, noted by the reader itself

    def _read_one(_p):
        """Read one frame from disk and record how long the decode took."""
        _t = time.perf_counter()
        _r = robust_imread_diag(_p, cv2.IMREAD_UNCHANGED)
        _decode_secs[_p] = time.perf_counter() - _t
        return _r

    for fi, (fp, img, diag) in enumerate(read_frames_in_order(frame_files_all, _read_one)):
        is_core = core_start <= fi < core_end
        is_before_core = fi < core_start
        _crumb("LOAD", fi + 1, len(frame_files_all), fp.name)
        if fp.suffix.lower() in RAW_EXTS and img is not None:
            # RAW frames are debayered with rawpy, which is far slower than
            # decoding a JPG/TIFF. Track it so the per-frame cost of RAW input
            # is visible in the run log instead of hidden in total load time.
            # Frames are read a few at a time, so these add up to more than the
            # wall time of the read step.
            _raw_decode_s += _decode_secs.get(fp, 0.0)
            _raw_decode_n += 1
        if img is None:
            # Best-effort developer telemetry — captured before we ask the GUI
            # so we still have data even if the user clicks Stop.
            _capture_unreadable_file_to_sentry(fp, diag)

            # Log the per-file detail to the Star Log scroll for support emails.
            print(
                "\n  Bad file:\n"
                f"    {fp}\n"
                "  Reason:\n"
                f"{diag}",
                flush=True,
            )

            decision = _prompt_gui_for_bad_file(fp, diag)
            if decision == "STOP":
                print(
                    "\n  Run stopped at user's request. Partial output (the "
                    "frames cleaned so far) is preserved in the output folder.",
                    flush=True,
                )
                sys.exit(0)

            # CONTINUE: skip this frame, keep loading the rest of the batch.
            if is_before_core:
                skipped_before_core += 1
            elif is_core:
                skipped_in_core += 1
            skipped.append((fp, diag))
            continue

        # EXIF orientation (sideways / portrait shots) is now applied centrally
        # in robust_imread for every format and flag, so `img` is already upright
        # here. The cleaned file's orientation tag is reset to normal at save time
        # (see _stamp_exif), so viewers never re-rotate — fixes the double-rotation
        # that turned portrait-shot output 90 degrees off.

        # Some TIFFs carry an embedded alpha channel. IMREAD_UNCHANGED preserves
        # it, producing (H,W,4) arrays that crash Star Bridge repair when mixed
        # with normal (H,W,3) neighbor frames. Strip the alpha here.
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3]
            if alpha.min() < 255:
                print(
                    f"  Warning: {fp.name} has a transparency layer that was ignored."
                    f" If you masked this image intentionally, re-export it as a"
                    f" standard RGB TIFF and try again.",
                    flush=True,
                )
            else:
                print(f"  Note: stripped alpha channel from {fp.name} - RGB data is intact", flush=True)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        if is_core:
            core_pos = fi - core_start + 1
            h, w = img.shape[:2]
            _core_loaded_n += 1
            # Report the channels the FILE has, not the promoted array's three,
            # or a greyscale source would read back as colour in the Star Log.
            _mono = is_single_channel(fp)
            if _mono:
                _mono_src_n += 1
            ch = 1 if _mono else (img.shape[2] if img.ndim == 3 else 1)
            print(f"  loading {core_pos}/{n}: {fp.name} ({w}x{h}, {ch}ch)", flush=True)

        frames_all.append(img)
        files_kept.append(fp)
    _read_s = time.perf_counter() - _tread

    # Every core frame black and white -> hand the cleaned frames back the same
    # way. One colour frame in the batch and we write colour for all of them, so
    # a mixed folder can never come out half one thing and half the other.
    _mono_source = _core_loaded_n > 0 and _mono_src_n == _core_loaded_n
    if _mono_source:
        print("  These frames are black and white. They are cleaned normally "
              "and saved black and white.", flush=True)

    # Rebind to kept-only lists with adjusted core pointers so downstream
    # indexing stays correct even when one or more files were skipped.
    frame_files_all = files_kept
    core_start -= skipped_before_core
    core_end -= skipped_before_core + skipped_in_core
    frame_files = frame_files_all[core_start:core_end]
    n = len(frame_files)
    n_all = len(frame_files_all)

    if n < 1:
        print(
            "\nERROR: every frame in this batch was unreadable, so there is\n"
            "nothing to clean. See the per-file reasons above."
        )
        sys.exit(1)

    frames = frames_all[core_start:core_end]
    h, w = frames[0].shape[:2]
    if skipped:
        print(
            f"\n  Note: {len(skipped)} file(s) skipped because they couldn't\n"
            f"  be read. The cleaned output will have gap(s) at those\n"
            f"  positions. Continuing with {n} frame(s).",
            flush=True,
        )
    print(f"  {n} frames loaded ({w}x{h})", flush=True)
    if _raw_decode_n:
        print(
            f"  RAW debayer: {_raw_decode_s:.1f}s for {_raw_decode_n} frame(s) "
            f"({_raw_decode_s / _raw_decode_n:.2f}s/frame)",
            flush=True,
        )
        if logger is not None:
            logger.log({
                "type": "raw_decode_timing",
                "frames": _raw_decode_n,
                "total_s": round(_raw_decode_s, 3),
                "avg_s": round(_raw_decode_s / _raw_decode_n, 3),
            })

    # Even out mixed bit depths instead of refusing the run. A folder can
    # legitimately hold both 8-bit and 16-bit frames -- most often when most
    # frames have a 16-bit TIFF/RAW twin we keep, but a few tail frames exist
    # only as an 8-bit JPG. Every frame (core + neighbors) is brought to one
    # target depth: the sequence-wide majority the GUI passes via
    # --expected-bitdepth, or this batch's own majority when run standalone.
    # This replaces an older hard stop that aborted the WHOLE run on the first
    # mixed batch -- which was usually the last one, after every earlier batch
    # had already been cleaned, leaving the user a half-finished job and a
    # message that wrongly blamed them for keeping jpg+tif copies (the one case
    # our up-front twin-merge already handles).
    _target_dtype = _resolve_target_dtype(frames_all, args.expected_bitdepth)
    _n_normalized = 0
    for _i in range(len(frames_all)):
        _conv = _match_bitdepth(frames_all[_i], _target_dtype)
        if _conv is not frames_all[_i]:
            frames_all[_i] = _conv
            _n_normalized += 1
    if _n_normalized:
        _depth_label = "16-bit" if _target_dtype == np.uint16 else "8-bit"
        print(f"  Evened out {_n_normalized} frame(s) to {_depth_label} so the "
              f"whole batch is one format.", flush=True)
    # Re-point the core view at the (possibly replaced) arrays.
    frames = frames_all[core_start:core_end]

    # The foreground mask, hot-pixel step and Star Bridge repair all assume every
    # frame in the batch shares one shape. A mixed portrait/landscape batch (or a
    # mask painted for the other orientation) would otherwise crash deep in the
    # hot-pixel step with an opaque OpenCV "sizes do not match" error. Stop early
    # with a plain message instead.
    shapes = {f.shape[:2] for f in frames_all}
    if len(shapes) > 1:
        print("\nERROR: this batch mixes portrait and landscape frames. "
              "Run the portrait frames and the landscape frames as separate "
              "batches -- each orientation needs its own foreground mask because "
              "the framing is different.")
        sys.exit(1)
    # An empty foreground mask (nothing painted) means "exclude nothing" -- treat
    # it as no mask. It then never blocks on a shape mismatch and never reaches
    # the size-sensitive hot-pixel / sky-mask steps.
    if fg_mask is not None and not np.any(fg_mask):
        print("  Note: foreground mask is empty (nothing painted); "
              "running without it.", flush=True)
        fg_mask = None
        sky_mask = None
    if fg_mask is not None and fg_mask.shape[:2] != (h, w):
        # Same shape, different size: the mask is right, just painted at another
        # resolution (a real user painted on a half-size frame the run then
        # skipped -- Sentry, 2026-08-03). A mask is a stencil, so scaling it to
        # fit loses nothing that matters. Only a genuine shape difference (e.g.
        # portrait mask on landscape frames) still stops the run.
        mh, mw = fg_mask.shape[:2]
        if mh > 0 and h > 0 and abs((mw / mh) - (w / h)) < 0.01:
            fg_mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if sky_mask is not None and sky_mask.shape[:2] != (h, w):
                sky_mask = cv2.resize(sky_mask, (w, h),
                                      interpolation=cv2.INTER_NEAREST)
            print(f"  Note: the foreground mask was painted at {mw}x{mh}; "
                  f"scaled it to match these {w}x{h} frames.", flush=True)
        else:
            print("\nERROR: the foreground mask does not match these frames "
                  f"(mask is {mw}x{mh}, frames are {w}x{h}). "
                  "It was likely painted for a different orientation or image size. "
                  "Re-create the foreground mask for these frames, then try again.")
            sys.exit(1)

    # 16-bit handling
    is_16bit = frames_all[0].dtype == np.uint16
    if is_16bit:
        frames_8bit_all = [(f >> 8).astype(np.uint8) for f in frames_all]
        frames_8bit = frames_8bit_all[core_start:core_end]
    else:
        frames_8bit_all = frames_all
        frames_8bit = frames

    _thot = time.perf_counter()
    if fg_mask is not None:
        from modules.hot_pixels import build_hot_pixel_map

        # Stuck-pixel detection convicts a pixel on COLOUR: one channel towering
        # over the other two is a sensor defect, while a star is roughly neutral
        # (build_hot_pixel_map requires both the brightness pattern AND the colour
        # imbalance). Black-and-white frames have no channels to disagree, so the
        # colour half can never fire and the map always comes back empty. Say so
        # rather than let it look like a clean bill of health.
        if _mono_source:
            print("  Skipping stuck-pixel repair: it tells a defect from a star "
                  "by their colours, and these frames are black and white.",
                  flush=True)

        # Build THIS batch's stuck-pixel map, then accumulate it into the shared
        # map file so detections build up across batches instead of freezing on
        # batch 1 (a stuck pixel that only shows up later still gets caught).
        hot_map = build_hot_pixel_map(frames_8bit)
        _tm = time.perf_counter()
        if args.hot_pixel_map and os.path.isfile(args.hot_pixel_map):
            prev = robust_imread(args.hot_pixel_map, cv2.IMREAD_GRAYSCALE)
            if prev is not None and prev.shape[:2] == hot_map.shape[:2]:
                hot_map = cv2.bitwise_or(hot_map, prev)
        if args.hot_pixel_map and int((hot_map > 0).sum()) > 0:
            robust_imwrite(args.hot_pixel_map, hot_map)
        step_timer.add("hotpix.map_merge_and_save", time.perf_counter() - _tm)

        # Foreground (ground) stuck pixels are repaired here, per frame, with the
        # plain inpaint (the textured ground hides it). SKY stuck pixels are NOT
        # touched here -- they are cleaned once, at the end, on the finished
        # star-trail stack (make_star_trail), and only when the user asked for a
        # star trail. The map saved above is the running union so that end step
        # has the complete set of stuck-pixel locations.
        dilated = None
        _tg = time.perf_counter()
        if hot_map.max() > 0:
            from modules.hot_pixels import ground_looks_like_scenery
            _scenery, _gflags, _gdens, _sdens = ground_looks_like_scenery(
                hot_map, fg_mask)
            if _scenery:
                # The ground never moves, so its texture and colour noise look
                # "stuck" in every frame. Painting over those spots leaves smooth
                # blobs that the lighten-max stack turns into dark dots.
                if args.start == 0:
                    print(f"  Stuck pixels, ground: left alone because {_gflags:,} "
                          "spots on the ground looked like stuck pixels. That many "
                          "means the ground is textured scenery, not sensor "
                          "defects, and painting over them would leave smooth "
                          "dark dots in your star trail. The sky is handled "
                          "separately.", flush=True)
            else:
                dilated = cv2.dilate(hot_map,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                dilated = cv2.bitwise_and(dilated, fg_mask)
        step_timer.add("hotpix.ground_check", time.perf_counter() - _tg)
        if hot_map.max() > 0:
            step_timer.count("hotpix.ground_check", "left_alone_looks_like_scenery" if _scenery else "ground_repaint_planned")

        _tr = time.perf_counter()
        _repainted = False
        if dilated is not None and dilated.max() > 0:
            _repainted = True
            step_timer.count("hotpix.repaint", "frames", len(frames))
            step_timer.count("hotpix.repaint", "ground_pixels", int(np.count_nonzero(dilated)))
            if is_16bit:
                # The frames are already in memory, so they are used directly
                # (this used to read every frame off the disk a second time).
                from modules.hot_pixels import repaint_ground_stuck_pixels_16bit
                for i in range(len(frames)):
                    frames[i] = repaint_ground_stuck_pixels_16bit(frames[i], dilated)
                frames_8bit = [(f >> 8).astype(np.uint8) for f in frames]
            else:
                for i in range(len(frames)):
                    frames[i] = cv2.inpaint(frames[i], dilated, 3, cv2.INPAINT_NS)
                frames_8bit = frames

            for j, idx in enumerate(range(core_start, core_end)):
                frames_all[idx] = frames[j]
                frames_8bit_all[idx] = frames_8bit[j]
        if _repainted:
            step_timer.add("hotpix.repaint", time.perf_counter() - _tr)
    _hotpix_s = time.perf_counter() - _thot

    # Sky hot pixels and colored specks, removed from every photo BEFORE Gap Fill (which
    # would otherwise drag each one along with the stars into a dash). Found once per batch
    # on the batch's own photos, then replaced in all of them (modules/frame_specks.py).
    _speck_total_s = 0.0
    if args.remove_specks:
        from modules.frame_specks import SpeckFixer
        _tsp = time.perf_counter()
        _fixer = SpeckFixer()
        _run_map = None
        if args.speck_map:
            # The whole-run map: photos spread across the night, so even a slow sky (stars
            # moving a fraction of a pixel a photo) cannot hide a stuck pixel. Built once, by
            # whichever batch finds no saved map, and read by every batch after it.
            if os.path.isfile(args.speck_map):
                _m = robust_imread(args.speck_map, cv2.IMREAD_GRAYSCALE)
                if _m is not None and _m.shape[:2] == frames_all[0].shape[:2]:
                    _run_map = _m > 0
            else:
                from modules.frame_specks import build_sequence_map
                _seq_files = list_sequence_files(
                    input_dir, prefer_raw=(args.twin_prefer == "raw"), ordered_files=_ordered)
                _hw = frames_all[0].shape[:2]

                def _read8(_i):
                    _im = robust_imread(str(_seq_files[_i]), cv2.IMREAD_UNCHANGED)
                    if _im is None or _im.shape[:2] != _hw:
                        return None
                    if _im.dtype == np.uint16:
                        _im = (_im >> 8).astype(np.uint8)
                    elif _im.dtype != np.uint8:
                        return None
                    if _im.ndim == 2:
                        _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2BGR)
                    return _im[:, :, :3]
                print("  Looking for hot pixels across the whole run...", flush=True)
                _seq_notes = []
                with step_timer.step("frame_specks.run_map"):
                    _run_map = build_sequence_map(_read8, len(_seq_files), fg_mask, _seq_notes)
                if _run_map is not None:
                    print(f"  Whole-run hot pixel check: {int(_run_map.sum())} pixels marked", flush=True)
                else:
                    print("  Whole-run hot pixel check: nothing marked ("
                          + ("; ".join(dict.fromkeys(_seq_notes)) or "none found") + ")", flush=True)
                # Saved even when empty, so the batches after this one do not repeat the search.
                try:
                    robust_imwrite(args.speck_map, ((_run_map if _run_map is not None
                                                     else np.zeros(_hw, bool)).astype(np.uint8) * 255))
                except Exception:
                    pass
        if _fixer.find(frames_8bit_all, fg_mask, _run_map):
            for _k in range(len(frames_all)):
                _fixer.apply(frames_all[_k])
                if is_16bit:
                    _fixer.apply(frames_8bit_all[_k])
            step_timer.count("frame_specks.apply", "frames", len(frames_all))
        _speck_total_s = time.perf_counter() - _tsp
        step_timer.add("frame_specks.total", _speck_total_s)
        print("  " + _fixer.summary(), flush=True)

    # Resolution scaling for min_area filter.
    # The min-area threshold (smallest detection kept) is calibrated for a
    # reference sensor (5472x3648, a common ~20MP body). On a larger sensor a real
    # trail covers proportionally more pixels, so scale the threshold up by the
    # frame's pixel count relative to that reference. max(args.min_area, ...) means
    # smaller sensors keep the unscaled floor rather than dropping below it.
    REF_PIXELS = 5472 * 3648
    sc_area = (w * h) / REF_PIXELS
    min_area_scaled = max(args.min_area, int(args.min_area * sc_area))

    # Star-size rule (replaces the fixed area floor above when the stars can be measured): a detection is
    # kept if red, longer than the longest star, or fatter than a star. Measured from this batch's own frames.
    star_size = None
    _star_size_s = 0.0
    if not args.legacy_size_gate:
        try:
            from modules.star_size import measure_star_size
            _tss = time.perf_counter()
            star_size = measure_star_size(frames_8bit_all, fg_mask)
            _star_size_s = time.perf_counter() - _tss
        except Exception as _e:   # never block a run on the measurement; fall back to the old rule
            print(f"  Star size could not be measured ({_e}); using the fixed size floor.", flush=True)
            star_size = None
    if star_size:
        print(f"  Star size measured: longest {star_size['length']:.1f}px, fattest {star_size['width']:.1f}px "
              f"({star_size['stars']} stars) -> keeping red, longer-than-star or fatter-than-star detections",
              flush=True)
    else:
        print(f"  Star size rule off ({'legacy gate requested' if args.legacy_size_gate else 'too few stars to measure'}); "
              f"using the fixed size floor ({min_area_scaled}px area).", flush=True)
    _star_len = star_size["length"] if star_size else None
    _star_wid = star_size["width"] if star_size else None

    t_total = time.time()

    # ── Step 1: Detect trails (YOLO) ────────────────────────────────────
    print("\nStep 1 - detecting trails", flush=True)
    print("  Loading AI trail detector...", flush=True)
    _tload = time.perf_counter()
    model, _device_used = load_model(str(args.model), args.confidence, args.device)
    _model_load_s = time.perf_counter() - _tload
    from modules.cpu_threads import use_cores_for_cpu_run
    _cpu_threads = use_cores_for_cpu_run(_device_used)
    if _cpu_threads:
        print(f"  Processor run: AI step using {_cpu_threads} threads.", flush=True)
    # The AI library turned OpenCV's threading off when it was imported; turn it back on
    # (this has to come after the model is loaded, which is what imports it).
    from modules.cpu_threads import restore_opencv_threads
    restore_opencv_threads()

    # SAY WHAT IS ACTUALLY HAPPENING -- when it works as well as when it does
    # not. Bruce, 2026-08-23: "we want to let the user know when something fails,
    # but better when it works as advertised. and if it fails what we need to do
    # to fix it." A user with a 3080 Ti spent a 9-hour run squinting at Task
    # Manager trying to work out whether his card was being used at all.
    #
    # This is printed by the WORKER, the process that actually loaded the model,
    # so it reports the truth rather than what the app expected. The machine
    # -readable marker on the next line is what the app records for the run
    # summary and the usage report. Only the first batch says it out loud; the
    # marker goes on every batch so a mid-run fallback cannot hide.
    print(f"STC_DEVICE:{_device_used}", flush=True)
    if args.start == 0:
        if _device_used == "cuda":
            _card = ""
            try:
                from modules.nvidia_detect import detect_nvidia
                _out, _detail = detect_nvidia()
                if _out == "yes" and _detail:
                    _card = " (" + str(_detail).split(" (driver")[0] + ")"
            except Exception:
                pass
            print(f"  Using your NVIDIA graphics card{_card}.", flush=True)
        elif _device_used == "mps":
            print("  Using your Mac's graphics processor.", flush=True)
        else:
            print("  Using the processor. See the note above if this machine "
                  "has a graphics card.", flush=True)

    masks_all = []
    raw_masks_all = []
    segs_all = []           # per-frame polygon segment lists for independent repair
    corners_all = []        # per-frame polygon corner coordinate lists for JSON export
    edge_candidates_all = []  # per-frame lists of edge-touching detections that failed elongation
    star_dropped_all = []     # per-frame lists of pieces the star-size rule dropped (for Step 1e, the mover rescue)
    detect_infos = []  # buffered per-frame detect data; written after static FP pass
    running_trail_total = 0

    _timing = {}

    def _tacc(key, elapsed):
        """Accumulate timing for one named step into the _timing dict.

        Each entry is [call_count, total_seconds]; this adds one call and the given
        `elapsed` seconds. Used throughout the batch so the end-of-run timing table
        can show calls / total / average per pipeline step.
        """
        if key in _timing:
            _timing[key][0] += 1
            _timing[key][1] += elapsed
        else:
            _timing[key] = [1, elapsed]

    # Startup cost, measured not guessed: reading frames off the drive, building
    # the hot-pixel map, and loading the model (this batch's subprocess). The
    # first-inference warmup shows up as the first frame's tiled_inference.
    _tacc("frame_read_s", _read_s)
    _tacc("hot_pixel_s", _hotpix_s)
    _tacc("model_load_s", _model_load_s)
    _tacc("star_size_s", _star_size_s)
    if _speck_total_s > 0:
        _tacc("speck_removal_s", _speck_total_s)      # the Remove hot pixels box (own stage in the Star Log)

    # New modular pipeline is THE detector -- no fallback. Stages 3/4
    # (fallback_polys, link_gaps) are not built yet -> off. The static FP
    # suppressor runs as Step 1c below, so the pipeline's own one stays off.
    new_cfg = dp.StageConfig(
        tile_size=args.tile_size, overlap=args.overlap,
        fit_polygons=True, fallback_polys=False, link_gaps=False,
        seam_second_pass=True, suppress_fp=False,
        prune_phantoms=True,
        star_len_px=_star_len, star_width_px=_star_wid,
        # Drop polygons that outline the ground (a tree line or roof edge just
        # outside the rough foreground mask) instead of a trail; each drop is
        # logged with its position and scores.
        ground_filter=True,
        # Cut a tangle of crossing trails into one rectangle per trail (K, L, V, T, 3+ trails,
        # parallel trails) before the older splitter runs; each split is logged with its position.
        peel_crossings=not args.no_peel_crossings,
        # Hard-negative phantom logging is dev-only (Bruce's source runs), never
        # in the shipped frozen bundle. sys.frozen is True only in the bundle.
        log_phantom_negatives=not getattr(sys, "frozen", False),
    )

    for i, fp in enumerate(frame_files_all):
        is_neighbor = i < core_start or i >= core_end
        dbg = {} if logger is not None else None

        edge_cands = []
        frame_segs = []
        frame_corners = []
        _crumb("DETECT", i + 1, len(frame_files_all), fp.name)
        if getattr(args, "dev_skip_ai", False):
            # DEVELOPER TEST ONLY (--dev-skip-ai): no AI detection at all. Every frame starts with an
            # empty mask, so only the later steps (second look, repair, write) do any work. Used to
            # time and judge a possible "Turbo" mode. Never set by the app.
            star_dropped_all.append([])
            edge_candidates_all.append(edge_cands)
            masks_all.append(np.zeros((h, w), dtype=np.uint8))
            raw_masks_all.append(np.zeros((h, w), dtype=np.uint8))
            segs_all.append([])
            corners_all.append([])
            if dbg is not None:
                dbg.update({"frame": fp.stem, "frame_idx": i, "is_neighbor": is_neighbor,
                            "detect_skipped": "developer switch --dev-skip-ai"})
            detect_infos.append(dbg)
            continue
        _t0 = time.perf_counter()
        state = dp.detect_frame(model=model, image=frames_8bit_all[i],
                                foreground_mask=fg_mask, frame_name=fp.stem,
                                cfg=new_cfg)
        _tacc("new_pipeline_s", time.perf_counter() - _t0)
        star_dropped_all.append(list(getattr(state, "star_dropped", None) or []))
        for _sname, _ssec in state.stage_seconds.items():
            _tacc(f"dp_{_sname}_s", _ssec)
        if dbg is not None:
            # Record per-stage timing + what fired (counts/events) in this frame's
            # log record, so a real run answers "what fired / how long" directly.
            dbg["detect_stages"] = state.stage_log
        mask = state.final_mask
        frame_segs = list(state.polygon_segs)
        frame_corners = list(state.polygons)
        _tr = time.perf_counter()
        raw_labeled = _raw_labeled_from_state(state, *mask.shape[:2]) \
            if mask is not None else None
        step_timer.add("batch.raw_labeled_map", time.perf_counter() - _tr)
        edge_candidates_all.append(edge_cands)
        if mask is None:
            masks_all.append(np.zeros((h, w), dtype=np.uint8))
            raw_masks_all.append(np.zeros((h, w), dtype=np.uint8))
            segs_all.append([])
            corners_all.append([])
            if dbg is not None:
                dbg.update({"frame": fp.stem, "frame_idx": i,
                            "is_neighbor": is_neighbor,
                            "detect_error": "detect_frame returned None mask"})
            detect_infos.append(dbg)
            continue

        sky_px_removed = 0
        if sky_mask is not None:
            before_px = int((mask > 0).sum())
            _t0 = time.perf_counter()
            mask = apply_sky_mask(mask, sky_mask)
            _tacc("apply_sky_mask_s", time.perf_counter() - _t0)
            sky_px_removed = before_px - int((mask > 0).sum())
            # New pipeline doesn't sky-mask its predictions (it only skips fully
            # foreground tiles), so trim each repair segment to sky here and drop
            # any that vanish -- keeps repair off the foreground. Corners stay
            # index-aligned with segs for the _polys.json export.
            _tr = time.perf_counter()
            if frame_segs:
                kept_segs, kept_corners = [], []
                _sky = (sky_mask if sky_mask.shape == mask.shape
                        else cv2.resize(sky_mask, (mask.shape[1], mask.shape[0]),
                                        interpolation=cv2.INTER_NEAREST))
                for _si, _seg in enumerate(frame_segs):
                    _sm = _seg                       # an empty piece stays empty
                    if _seg.piece.size:
                        _sm = BoxMask(apply_sky_mask(_seg.piece, _sky[_seg.slices]),
                                      _seg.r0, _seg.c0, _seg.shape)
                    if _sm.any():
                        kept_segs.append(_sm)
                        if _si < len(frame_corners):
                            kept_corners.append(frame_corners[_si])
                frame_segs = kept_segs
                frame_corners = kept_corners
            step_timer.add("batch.sky_trim_segments", time.perf_counter() - _tr)

        small_dbg = {} if dbg is not None else None
        if min_area_scaled > 0 and mask.max() > 0:
            _t0 = time.perf_counter()
            mask = filter_small_components(mask, frames_8bit_all[i], min_area_scaled,
                                           debug_out=small_dbg,
                                           star_len=_star_len, star_width=_star_wid)
            _tacc("filter_small_s", time.perf_counter() - _t0)

        masks_all.append(mask)
        raw_masks_all.append(raw_labeled if raw_labeled is not None
                             else np.zeros((h, w), dtype=np.uint8))
        segs_all.append(frame_segs)
        if frame_segs:
            step_timer.count("batch.trail_mask_store", "trail_masks", len(frame_segs))
            step_timer.count("batch.trail_mask_store", "kilobytes_held",
                             sum(_s.nbytes for _s in frame_segs) // 1024)
            step_timer.count("batch.trail_mask_store", "kilobytes_if_full_frame",
                             len(frame_segs) * mask.size // 1024)
        corners_all.append(frame_corners)
        if is_neighbor:
            print(f"  detecting neighbor: {fp.name}", flush=True)
        else:
            core_num = i - core_start + 1
            print(f"  detecting {core_num}/{n}: {fp.name}", flush=True)

        if dbg is not None:
            dbg.update({
                "frame":                  fp.stem,
                "frame_idx":              i,
                "is_neighbor":            is_neighbor,
                "sky_mask_pixels_removed": sky_px_removed,
                "small_filter":           small_dbg or {},
            })
        detect_infos.append(dbg)

    print("\nStep 1c - removing static false positives...", flush=True)
    static_fp_dbg = {} if logger is not None else None
    _sfp_timing = {}
    _sfp_removed = {}
    _t0 = time.perf_counter()
    # A fixed object (roofline, fence post) sits at the same pixel in nearly every neighbouring frame, so it
    # needs to match at least 3 of them. One match is also what a satellite train on a single track or a plane
    # crossing the same spot looks like, and those are real trails.
    n_static = _suppress_static_fps(masks_all, core_start, core_end,
                                    min_matches=STATIC_FP_MIN_MATCHES,
                                    raw_masks_all=raw_masks_all,
                                    frames_all=frames_all,
                                    debug_out=static_fp_dbg,
                                    timing_out=_sfp_timing,
                                    removed_out=_sfp_removed)
    _tacc("static_fp_s", time.perf_counter() - _t0)
    for _k, _v in _sfp_timing.items():
        _tacc(_k, _v)
    if n_static:
        print(f"  Suppressed {n_static} static detection(s) present in 2+ neighboring frames",
              flush=True)
    else:
        print("  No static false positives found", flush=True)

    # Apply the suppressor's verdict to the per-polygon lists too. Repair
    # iterates segs_all (one Star Bridge pass per polygon) and the _polys.json
    # export writes corners_all, so a polygon left in these lists gets cleaned
    # and uploaded to CVAT even though its pixels were just erased from the
    # mask (todo #94: 29 rejected outlines reached CVAT training review, and
    # repair kept "fixing" spots the suppressor rejected). A polygon is dropped
    # when at least half its pixels were suppressed -- the suppressor removes
    # whole components, so affected polygons lose essentially all their pixels;
    # untouched polygons lose none. segs and corners are index-aligned pairs
    # (same contract as the sky-mask trim above).
    _sfp_polys_removed = {}
    _tr = time.perf_counter()
    if _sfp_removed:
        for _fi, _rm in _sfp_removed.items():
            if _fi >= len(segs_all) or not segs_all[_fi]:
                continue
            # Counted inside each outline's own box and where the removed pixels are, not across the whole photograph for
            # every outline (modules/static_filter_helpers.py): same decision, 3.8 s faster.
            _dr_stats = {}
            _kept_s, _kept_c, _n_drop = drop_rejected_segments(
                segs_all[_fi], corners_all[_fi], _rm, _dr_stats)
            for _k, _v in _dr_stats.items():
                if _v:
                    step_timer.count("batch.drop_rejected_polygons",
                                     "counted_in_own_box" if _k == "boxed" else "counted_whole_frame", _v)
            step_timer.count("batch.drop_rejected_polygons", "outlines_checked", len(segs_all[_fi]))
            if _n_drop:
                segs_all[_fi] = _kept_s
                corners_all[_fi] = _kept_c
                _sfp_polys_removed[_fi] = _n_drop
                step_timer.count("batch.drop_rejected_polygons", "outlines_dropped", _n_drop)
        _total_polys_dropped = sum(_sfp_polys_removed.values())
        if _total_polys_dropped:
            print(f"  Removed {_total_polys_dropped} rejected polygon(s) from the "
                  f"repair and export lists", flush=True)
    step_timer.add("batch.drop_rejected_polygons", time.perf_counter() - _tr)

    # Step 1d - Edge rescue: recover trails that were clipped at the frame boundary.
    #
    # The elongation filter rejects detections whose bounding box is too square
    # (aspect ratio < 2:1), because real trails are long and thin. But a trail
    # that exits the frame at any edge gets clipped to a short stub that fails
    # this test even though it is real. The grouper flags these as "edge
    # candidates" instead of discarding them entirely.
    #
    # Here we check each edge candidate against the post-suppression masks of
    # neighboring frames (within ±4). If 2 or more neighboring frames contain
    # a mask component whose major-axis direction matches the candidate within
    # 15 degrees, the candidate is reinstated: its pixels are merged into the
    # frame's mask so repair can fill it in.
    #
    # Running AFTER the static FP suppressor means rescued candidates are checked
    # against already-cleaned neighbor masks -- static objects that got suppressed
    # in neighbor frames won't accidentally rescue a matching edge stub.
    _EDGE_WINDOW      = 4    # check up to 4 frames before and after
    _EDGE_SLOPE_TOL   = 15.0 # degrees -- how closely slopes must match
    _EDGE_MIN_MATCHES = 1    # 1 neighbor suffices: static FPs were already removed
                             # by the suppressor above; raw fallback handles the
                             # case where every frame has a stub that failed elongation
    _t0 = time.perf_counter()
    n_rescued = 0
    if any(len(ec) > 0 for ec in edge_candidates_all):
        print("\nStep 1d - rescuing edge-clipped detections...", flush=True)
        try:
            for i, cands in enumerate(edge_candidates_all):
                if not cands:
                    continue
                for cand in cands:
                    match_count = 0
                    for offset in range(-_EDGE_WINDOW, _EDGE_WINDOW + 1):
                        if offset == 0:
                            continue
                        j = i + offset
                        if j < 0 or j >= len(masks_all):
                            continue
                        nb_mask = masks_all[j]
                        if nb_mask.max() == 0:
                            # Fitted mask is empty in this neighbor -- fall back to
                            # raw SAHI hits. If the trail stub also failed elongation
                            # in every neighboring frame (circular dependency), the
                            # raw hits still confirm the trail's slope and location.
                            raw_nb = raw_masks_all[j] if j < len(raw_masks_all) else None
                            if raw_nb is not None and raw_nb.max() > 0:
                                nb_mask = (raw_nb > 0).astype(np.uint8) * 255
                            else:
                                continue
                        # Split the neighbor mask into individual components and
                        # check each one for a slope match with the edge candidate.
                        n_labels, labeled = cv2.connectedComponents(
                            (nb_mask > 0).astype(np.uint8))
                        for lbl_id in range(1, n_labels):
                            comp = (labeled == lbl_id).astype(np.uint8) * 255
                            nb_props = detection_props(comp, min_aspect=0.0)
                            if nb_props is None:
                                continue
                            cos_sim = min(abs(float(np.dot(cand["u"], nb_props["u"]))), 1.0)
                            adiff = min(np.degrees(np.arccos(cos_sim)),
                                        180.0 - np.degrees(np.arccos(cos_sim)))
                            if adiff <= _EDGE_SLOPE_TOL:
                                match_count += 1
                                break  # one matching component per frame is enough
                    if match_count >= _EDGE_MIN_MATCHES:
                        masks_all[i] = np.maximum(masks_all[i], cand["mask"])
                        n_rescued += 1
        except Exception as e:
            # Edge rescue is a best-effort step. If it fails for any reason
            # (unexpected mask shape, bad coords, etc.) we log the error and
            # continue with whatever masks were already restored. Detection and
            # repair still run; only the clipped-trail recovery is skipped.
            print(f"  WARN: edge rescue failed and was skipped ({e})", flush=True)
        if n_rescued:
            print(f"  Restored {n_rescued} edge-clipped detection(s) confirmed by "
                  f"{_EDGE_MIN_MATCHES}+ neighboring frames", flush=True)
        else:
            print("  No edge-clipped detections qualified for rescue", flush=True)

    _tacc("edge_rescue_s", time.perf_counter() - _t0)

    # Step 1e - Mover rescue: keep a star-sized dash that MOVED.
    #
    # The star-size rule dropped these as "a star" (small, thin, not red). A plane's white strobe dash is
    # that size, and leaves a dotted line in the stack (Silvana, Tree and Trails, frames 1586-1596). A star
    # shows up again within 15 px in the next frame (that is how its size was measured); a dash has moved
    # farther. A dropped piece with no blob within 15 px in any neighbouring frame is therefore not a star:
    # it is added to the mask, to the repair polygons and to the export, like any detected trail.
    # Runs after the static suppressor and the edge rescue, and the small-piece filter does not see it
    # again. Each rescue is logged with its position and the distance to the nearest blob in each neighbour.
    _t0 = time.perf_counter()
    mover_logs = {}
    n_movers = 0
    if (not args.no_mover_rescue) and _star_len and any(len(sd) > 0 for sd in star_dropped_all):
        from modules.mover_rescue import find_movers, polygon_for, partner_radius
        _mover_radius = partner_radius((star_size or {}).get("shift"))
        try:
            for i, dropped in enumerate(star_dropped_all):
                if not dropped or i >= len(masks_all):
                    continue
                nbs = [frames_8bit_all[j] for j in (i - 1, i + 1) if 0 <= j < len(frames_8bit_all)]
                movers, checked = find_movers(dropped, frames_8bit_all[i], nbs, sky_mask, radius=_mover_radius)
                entry = {"checked": checked, "rescued": []}
                for mv in movers:
                    cxi, cyi = int(mv["cx"]), int(mv["cy"])
                    if masks_all[i][min(cyi, h - 1), min(cxi, w - 1)] > 0:
                        continue                    # already inside a cleaning mask: nothing to add
                    corners = polygon_for(mv["piece"])
                    seg = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(seg, [np.array(corners, np.int32).reshape(-1, 1, 2)], 255)
                    if sky_mask is not None:
                        seg = apply_sky_mask(seg, sky_mask)
                    if not (seg > 0).any():
                        continue
                    masks_all[i] = np.maximum(masks_all[i], seg)
                    segs_all[i].append(BoxMask.from_full(seg))
                    corners_all[i].append(corners)
                    n_movers += 1
                    entry["rescued"].append({
                        "reason": "mover_rescued", "action": "added",
                        "bbox": [int(c) for c in mv["piece"]["bbox"]],
                        "why": mv["why"],
                        "result": "added to the cleaning mask, the repair polygons and the export as a box",
                        "partner_px": mv["partner_px"]})
                mover_logs[i] = entry
        except Exception as e:
            print(f"  WARN: mover rescue failed and was skipped ({e})", flush=True)
        if n_movers:
            print(f"\nStep 1e - kept {n_movers} moving dash(es) the star-size rule would have dropped "
                  f"(no partner in the neighbouring frames)", flush=True)
    _tacc("mover_rescue_s", time.perf_counter() - _t0)

    # Step 1f - Second look for long lines (on unless --no-second-look). A satellite or plane is in THIS frame and in
    # neither neighbour, so frame minus neighbours leaves it standing while the stars cancel
    # (modules/neighbor_net.py). Only lines the AI has not already marked are added, and only on the sky.
    # Added like a rescued mover: into the mask, the repair outlines and the export. Each is logged.
    _t0 = time.perf_counter()
    if not getattr(args, "no_second_look", False):
        from modules import neighbor_net
        _grey = {}

        def _g(j):
            if j not in _grey:
                _grey[j] = neighbor_net._as_gray8(frames_8bit_all[j])    # brightest channel, once per frame
                for _old in [k for k in _grey if k < j - 2]:
                    del _grey[_old]
            return _grey[j]

        n_second = 0
        n_second_failed = 0
        for i in range(core_start, min(core_end, len(frames_8bit_all))):
            try:
                _p = _g(i - 1) if i - 1 >= 0 else None
                _n = _g(i + 1) if i + 1 < len(frames_8bit_all) else None
                _pieces = neighbor_net.find_pieces(_g(i), _p, _n, sky_mask)
            except Exception as e:
                n_second_failed += 1
                print(f"  WARN: second look skipped frame {frame_files_all[i].name} ({e})", flush=True)
                continue
            _added_here = None                                       # everything the second look added on this frame
            for _pc in _pieces:
                _bx0, _by0, _bx1, _by1 = _pc[:4]
                try:
                    # Fixed 2026-12-22: a line the AI marked only in part used to be skipped WHOLE, and a
                    # second piece of the same satellite was blocked by the first. Now the part that is
                    # already covered is subtracted and every unmarked stretch of 100 px or more is added.
                    _pm = neighbor_net.piece_mask(_g(i), _p, _n, _pc, sky_mask=sky_mask)
                    if _pm is None:
                        continue
                    _r0, _c0, _piece = _pm
                    _hh, _ww = _piece.shape
                    _tails = neighbor_net.uncovered_parts(_piece, masks_all[i][_r0:_r0 + _hh, _c0:_c0 + _ww])
                    if not _tails:
                        step_timer.count("neighbor.find", "pieces_already_marked")
                        continue
                    for _sub in _tails:
                        seg = np.zeros((h, w), dtype=np.uint8)
                        seg[_r0:_r0 + _hh, _c0:_c0 + _ww] = _sub
                        if sky_mask is not None:
                            seg = apply_sky_mask(seg, sky_mask)
                        if not (seg > 0).any():
                            continue
                        _cnt, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        _pts = np.concatenate(_cnt).reshape(-1, 2)
                        corners = [[int(x), int(y)] for x, y in cv2.boxPoints(cv2.minAreaRect(_pts))]
                        _new_mask = np.maximum(masks_all[i], seg)           # build all three first ...
                        _new_box = BoxMask.from_full(seg)
                        masks_all[i] = _new_mask                            # ... then add them together
                        segs_all[i].append(_new_box)
                        corners_all[i].append(corners)
                        _added_here = seg if _added_here is None else np.maximum(_added_here, seg)
                        n_second += 1
                        step_timer.count("neighbor.find", "pieces_added")
                        print(f"  Second look: frame {frame_files_all[i].name}: added a line "
                              f"{int(_pc[4])} px long at x {_bx0}-{_bx1}, y {_by0}-{_by1}", flush=True)
                        try:
                            if logger is not None:
                                logger.log({
                                    "type": "second_look_added",
                                    "frame": frame_files_all[i].stem,
                                    "frame_idx": i,
                                    "bbox": [int(_bx0), int(_by0), int(_bx1), int(_by1)],
                                    "length_px": int(_pc[4]),
                                    "level": int(_pc[5]),
                                    "mask_pixels": int((seg > 0).sum()),
                                    "corners": corners,
                                })
                        except Exception as e:
                            print(f"  WARN: could not write the second look log record ({e})", flush=True)
                except Exception as e:
                    n_second_failed += 1
                    step_timer.count("neighbor.find", "pieces_failed")
                    print(f"  WARN: second look skipped one line on frame {frame_files_all[i].name} ({e})", flush=True)
            if _added_here is not None:
                # Close narrow gaps between the lines added on this frame and the marking beside them (a faint stretch
                # of one satellite can dip under the brightness cut between two pieces; Francesco frame 19, 2026-12-23).
                try:
                    for _gr0, _gc0, _patch in neighbor_net.gap_fill_patches(_added_here, masks_all[i]):
                        seg = np.zeros((h, w), dtype=np.uint8)
                        seg[_gr0:_gr0 + _patch.shape[0], _gc0:_gc0 + _patch.shape[1]] = _patch
                        if sky_mask is not None:
                            seg = apply_sky_mask(seg, sky_mask)
                        if not (seg > 0).any():
                            continue
                        _cnt, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        _pts = np.concatenate(_cnt).reshape(-1, 2)
                        corners = [[int(x), int(y)] for x, y in cv2.boxPoints(cv2.minAreaRect(_pts))]
                        _new_mask = np.maximum(masks_all[i], seg)
                        _new_box = BoxMask.from_full(seg)
                        masks_all[i] = _new_mask
                        segs_all[i].append(_new_box)
                        corners_all[i].append(corners)
                        step_timer.count("neighbor.find", "gaps_closed")
                        _gx, _gy = _pts[:, 0], _pts[:, 1]
                        print(f"  Second look: frame {frame_files_all[i].name}: closed a gap in a line at "
                              f"x {int(_gx.min())}-{int(_gx.max())}, y {int(_gy.min())}-{int(_gy.max())}", flush=True)
                        try:
                            if logger is not None:
                                logger.log({
                                    "type": "second_look_added",
                                    "gap_fill": True,
                                    "frame": frame_files_all[i].stem,
                                    "frame_idx": i,
                                    "bbox": [int(_gx.min()), int(_gy.min()), int(_gx.max()), int(_gy.max())],
                                    "length_px": int(np.hypot(_gx.max() - _gx.min(), _gy.max() - _gy.min())),
                                    "level": 0,
                                    "mask_pixels": int((seg > 0).sum()),
                                    "corners": corners,
                                })
                        except Exception as e:
                            print(f"  WARN: could not write the second look log record ({e})", flush=True)
                except Exception as e:
                    n_second_failed += 1
                    print(f"  WARN: second look could not close gaps on frame {frame_files_all[i].name} ({e})", flush=True)
        if n_second_failed:
            print(f"  WARN: second look skipped {n_second_failed} frame(s) or line(s) because of errors; "
                  f"everything it did add is complete", flush=True)
        if n_second:
            print(f"\nStep 1f - second look added {n_second} long line(s) the AI had not marked", flush=True)
    _tacc("second_look_s", time.perf_counter() - _t0)

    # Write all detect records now that static FP suppression is complete.
    # final_trail_components is computed here (post-suppression) from masks_all.
    _tr = time.perf_counter()
    if logger is not None:
        _sfp_by_frame  = (static_fp_dbg or {}).get("suppressed_by_frame", {})
        _veto_by_frame = (static_fp_dbg or {}).get("kept_by_veto_by_frame", {})

        def _fp_in_sky(cx, cy):
            """Is the point (cx, cy) over open sky rather than foreground?

            Used to tag each suppressed false positive in the run log: a FP over sky
            is a genuine miss worth harvesting as a hard-negative training example,
            while a FP on the foreground (wall, tree, building) is expected and not
            training material. Returns True when the foreground mask is 0 at that
            pixel. With no mask we can't tell, so default to True (treat as sky).
            """
            if fg_mask is None or cx is None or cy is None:
                return True
            yy = min(fg_mask.shape[0] - 1, max(0, int(cy)))
            xx = min(fg_mask.shape[1] - 1, max(0, int(cx)))
            return bool(fg_mask[yy, xx] == 0)

        _harvest_sky = _harvest_fg = _harvest_miss = 0
        for _i, _dbg in enumerate(detect_infos):
            if _dbg is None:
                continue
            _m = masks_all[_i] if _i < len(masks_all) else None
            if _m is not None and _m.max() > 0:
                _ncc, _ = cv2.connectedComponents((_m > 0).astype(np.uint8))
                _dbg["final_trail_components"] = max(0, _ncc - 1)
            else:
                _dbg["final_trail_components"] = 0
            # Tag every suppressed false positive sky-vs-foreground at log time,
            # so future analysis never has to re-derive it from the mask.
            _sfp = _sfp_by_frame.get(_i, [])
            for _d in _sfp:
                _sky = _fp_in_sky(_d.get("cx"), _d.get("cy"))
                _d["in_sky"] = _sky
                _d["note"] = ("over open sky -- genuine false positive, hard-negative candidate"
                              if _sky else
                              "on foreground (wall/tree/building) -- expected, not training material")
                if _sky:
                    _harvest_sky += 1
                else:
                    _harvest_fg += 1
            if _i in mover_logs:
                _dbg["mover_checked"] = mover_logs[_i]["checked"]
                _dbg["mover_rescued"] = mover_logs[_i]["rescued"]
            _dbg["static_fp_suppressed"]    = _sfp
            _dbg["static_fp_kept_by_veto"]  = _veto_by_frame.get(_i, [])
            if _i in _sfp_polys_removed:
                # How many polygons the verdict pulled out of the repair/export
                # lists on this frame (todo #94) -- proof in the log that
                # rejected detections no longer reach repair, MaskViewR, or CVAT.
                _dbg["suppressed_polys_removed"] = _sfp_polys_removed[_i]
            for _st in (_dbg.get("detect_stages") or []):
                for _ev in (_st.get("events") or []):
                    if _ev.get("reason") == "bridge_gap_miss":
                        _harvest_miss += 1
            _dbg["type"] = "detect"
            logger.log(_dbg)

        logger.log({
            "type": "harvest",
            "_doc": "Training examples this batch produced. sky_false_positives = hard negatives; "
                    "missed_trails_bridged = hard positives; foreground false positives are skipped.",
            "sky_false_positives": _harvest_sky,
            "foreground_false_positives": _harvest_fg,
            "missed_trails_bridged": _harvest_miss,
        })

    step_timer.add("batch.run_log_detect_records", time.perf_counter() - _tr)
    _tr = time.perf_counter()
    masks_per_frame = masks_all[core_start:core_end]
    trail_frames = sum(1 for m in masks_per_frame if m.max() > 0)
    # Count individual trails (connected components) across all frames in this batch
    batch_trail_count = 0
    for m in masks_per_frame:
        if m.max() == 0:
            continue
        n_cc, _ = cv2.connectedComponents((m > 0).astype(np.uint8))
        batch_trail_count += max(0, n_cc - 1)  # subtract background

    print(f"  Step 1 complete - {trail_frames}/{n} frames have trails", flush=True)
    step_timer.add("batch.count_trails", time.perf_counter() - _tr)
    _tr = time.perf_counter()

    if masks_dir:
        import json as _json
        raw_masks_per_frame = raw_masks_all[core_start:core_end]
        corners_per_frame = corners_all[core_start:core_end]
        for fp, mask, raw_mask, frm_corners in zip(
                frame_files, masks_per_frame, raw_masks_per_frame, corners_per_frame):
            # PNG mask dumps are the dev (--save-masks) path only. The Red Trail
            # Map needs just the polygon JSON, so --save-detections skips the PNGs.
            if args.save_masks:
                robust_imwrite(masks_dir / (fp.stem + ".png"), mask)
                if raw_mask.max() > 0:
                    robust_imwrite(masks_dir / (fp.stem + "_raw.png"), raw_mask)
            if frm_corners:
                h_fr, w_fr = mask.shape
                polys_data = {
                    "frame": fp.stem,
                    "width": w_fr,
                    "height": h_fr,
                    "polygons": [{"id": idx, "corners": c}
                                 for idx, c in enumerate(frm_corners)],
                }
                (masks_dir / (fp.stem + "_polys.json")).write_text(
                    _json.dumps(polys_data))

    step_timer.add("batch.save_mask_files", time.perf_counter() - _tr)

    # ── Step 2: Repair ────────────────────────────────────────────────────
    sb = args.skip_boundary
    print(f"\nStep 2 - cleaning frames (skipping first/last {sb})", flush=True)

    # Build neighbor_masks aligned with frames_all so repair_frame can check
    # whether each neighbor frame has a trail at the component being repaired.
    # Boundary frames (before/after core) have no mask — leave as None.
    neighbor_masks = [None] * len(frames_all)
    for _j, _m in enumerate(masks_all):
        _abs = _j
        if 0 <= _abs < len(frames_all):
            neighbor_masks[_abs] = _m

    # Gap Fill (--gap-fill): every frame that is written gets the in-between steps of the
    # star motion folded in first. The motion is tracked on the ORIGINAL frames (this one
    # and the next; the last frame of the run uses the pair before it).
    gapfiller = None
    _gf_ground = None
    if getattr(args, "gap_fill", False):
        from modules.gapfill import GapFiller

        def _free_bytes():
            try:
                import psutil
                return float(psutil.virtual_memory().available)
            except Exception:
                return None
        gapfiller = GapFiller(available_bytes=_free_bytes)
        if fg_mask is not None and fg_mask.shape[:2] == frames_all[0].shape[:2]:
            _gf_ground = fg_mask > 0

    def _gap_fill(frame, i_core):
        """`frame` with the gaps closed when Gap Fill is on; otherwise `frame` itself."""
        if gapfiller is None:
            return frame
        _tg0 = time.perf_counter()
        try:
            return _gap_fill_inner(frame, i_core)
        finally:
            _tacc("gap_fill_s", time.perf_counter() - _tg0)     # its own stage in the Star Log

    def _gap_fill_inner(frame, i_core):
        _ab = i_core + core_start
        if _ab + 1 < len(frames_all):
            _ra, _rb = frames_all[_ab], frames_all[_ab + 1]
        elif _ab >= 1:
            _ra, _rb = frames_all[_ab - 1], frames_all[_ab]
        else:
            return frame
        return gapfiller.fill(frame, _ra, _rb, _gf_ground)

    n_repaired = 0
    running_trail_total = 0
    total_trail = 0
    for i, (fp, img, mask) in enumerate(zip(frame_files, frames, masks_per_frame)):
        _crumb("CLEAN", i + 1, n, fp.name)
        _tr = time.perf_counter()
        trail_px = int((mask > 0).sum())
        total_trail += trail_px
        if trail_px > 0:
            n_cc, _ = cv2.connectedComponents((mask > 0).astype(np.uint8))
            trail_count = max(0, n_cc - 1)
        else:
            trail_count = 0
        trail_label = f"{trail_count} trail{'s' if trail_count != 1 else ''}"
        skip = (sb > 0) and (i < sb or i >= n - sb)
        step_timer.add("batch.count_trails_per_frame", time.perf_counter() - _tr)

        if not skip:
            # Read THIS frame's own EXIF (capture date/time, exposure, lens, GPS) from its
            # source file and add only our Software comment + orientation tag. Per frame —
            # so cleaned frames never inherit a neighbor's capture time.
            _tr = time.perf_counter()
            frame_exif = _stamp_exif(_frame_exif_bytes(fp))
            step_timer.add("batch.read_frame_exif", time.perf_counter() - _tr)
            if trail_px > 0:
                repair_dbg = {} if logger is not None else None
                _t0 = time.perf_counter()
                cleaned = repair_frame(img, mask, i + core_start,
                                       frames_all,
                                       neighbor_masks=neighbor_masks,
                                       polygon_segs=segs_all[i + core_start],
                                       combine=REPAIR_COMBINE,
                                       debug_out=repair_dbg)
                _rep_s = time.perf_counter() - _t0
                _tacc("repair_s", _rep_s)
                # Repair's own parts, so the timing summary can itemise them and
                # state what is left over (keys arrive as "track_s", "paste_s"...).
                if repair_dbg:
                    for _rk, _rv in (repair_dbg.get("timing") or {}).items():
                        _tacc("rp_" + _rk, float(_rv))
                cleaned = _gap_fill(cleaned, i)
                _tw = time.perf_counter()
                _write_output(fp.stem, cleaned, icc_profile=icc_profile, exif_bytes=frame_exif, dpi=dpi, src=fp)
                _tacc("write_s", time.perf_counter() - _tw)
                n_repaired += 1
                if logger is not None:
                    repair_dbg["type"] = "repair"
                    repair_dbg["frame"] = fp.stem
                    repair_dbg["frame_idx"] = i + core_start
                    repair_dbg["trail_px"] = trail_px
                    repair_dbg["repair_sec"] = round(_rep_s, 3)
                    logger.log(repair_dbg)
            else:
                _write_img = _gap_fill(img, i)
                _tw = time.perf_counter()
                _write_output(fp.stem, _write_img, icc_profile=icc_profile, exif_bytes=frame_exif, dpi=dpi, src=fp)
                _tacc("write_s", time.perf_counter() - _tw)
                if logger is not None:
                    logger.log({"type": "repair", "frame": fp.stem,
                                "frame_idx": i + core_start,
                                "trail_px": 0, "components": []})

        print(f"  cleaning {i+1}/{n}: {fp.name} - {trail_label}", flush=True)
        running_trail_total += trail_count
        print(f"FRAME_TRAIL_COUNT: {running_trail_total}", flush=True)

    if gapfiller is not None:
        print(f"  Gap Fill: {gapfiller.filled} frames filled "
              f"({gapfiller.between_total} in-between steps folded in), "
              f"{gapfiller.skipped} left as they were"
              + (f" ({'; '.join(gapfiller.notes)})" if gapfiller.notes else ""), flush=True)
    _flush_finder_comments()        # one Finder launch for the whole batch (macOS only)

    def _fmt_s(s):
        """Format a duration in seconds as a short human string for the timing table.

        Picks the most readable unit: "Nm SSs" for a minute or more, "N.Ns" for one
        second or more, and "Nms" for sub-second times.
        """
        m, sec = divmod(int(s), 60)
        if m:
            return f"{m}m {sec:02d}s"
        if s >= 1.0:
            return f"{s:.1f}s"
        return f"{s * 1000:.0f}ms"

    # Everything the steps recorded themselves (modules/step_timer.py): merge their
    # seconds into the table above, and keep what fired for the "what happened" block.
    _snap = step_timer.snapshot()
    _timing_gaps = {}
    for _nm, (_calls, _secs) in _snap["steps"].items():
        _timing["st_" + _nm + "_s"] = [_calls, _secs]

    if _timing:
        _STEP_ORDER = [
            ("new_pipeline_s",          "detect (new pipeline)"),
            ("dp_tiled_inference_s",    "  tiled_inference (SAHI)"),
            ("dp_fit_polygons_s",       "  fit_polygons"),
            ("dp_seam_second_pass_s",   "  seam_second_pass"),
            ("dp_fallback_polys_s",     "  fallback_polys"),
            ("dp_link_gaps_s",          "  link_gaps"),
            ("dp_suppress_fp_s",        "  suppress_fp (pipeline)"),
            ("apply_sky_mask_s",  "apply_sky_mask"),
            ("filter_small_s",    "filter_small_comps"),
            ("static_fp_s",          "static_fp_suppressor"),
            ("sfp_precompute_s",     "  sfp_precompute"),
            ("sfp_compare_s",        "  sfp_compare"),
            ("sfp_apply_s",          "  sfp_apply"),
            ("edge_rescue_s",        "edge_rescue"),
            ("repair_s",          "repair_frame"),
        ]
        print("\nTiming summary:")
        print(f"  {'Step':<26} {'Calls':>6}  {'Total':>8}  {'Avg':>8}")
        _listed = set()
        for _key, _label in _STEP_ORDER:
            _listed.add(_key)
            if _key not in _timing:
                print(f"  {_label:<26} {'0':>6}  {'--':>8}  {'--':>8}")
                continue
            _cnt, _tot = _timing[_key]
            _avg = _tot / _cnt if _cnt else 0.0
            print(f"  {_label:<26} {_cnt:>6}  {_fmt_s(_tot):>8}  {_fmt_s(_avg):>8}")

        # ANYTHING THAT RAN AND IS NOT IN THE LIST ABOVE. The list is written by
        # hand, so a stage added to the pipeline later has no row and its time
        # simply disappears from every report -- while still counting inside its
        # parent, which makes the parent look mysteriously slow.
        #
        # That is not hypothetical. `prune_phantoms` has been the LARGEST stage
        # in detection (44% of it on a 44MP frame, more than the AI inference
        # itself) and appeared in no summary, no Star Log and no support
        # conversation. A user spent two rounds of emails helping us chase a
        # slowdown while nearly half of detect was invisible (Kari Tuomi,
        # 2026-08-25). Timing you cannot see is worse than no timing, because it
        # sends you looking in the wrong place.
        for _key in sorted(_timing):
            if _key in _listed:
                continue
            _cnt, _tot = _timing[_key]
            _avg = _tot / _cnt if _cnt else 0.0
            if _key.startswith("dp_"):
                _name = "  " + _key[3:-2]
            elif _key.startswith("rp_"):
                _name = "  repair: " + _key[3:-2]   # a part of repair_frame
            elif _key.startswith("st_"):
                _name = "  " + _key[3:-2]           # a step recorded by modules/step_timer.py
            else:
                _name = _key[:-2]
            print(f"  {_name:<26} {_cnt:>6}  {_fmt_s(_tot):>8}  {_fmt_s(_avg):>8}")

        # And prove the parts add up. A gap here means time is going somewhere
        # nothing measures, which is the state this whole section exists to
        # prevent from ever being invisible again.
        _parent = _timing.get("new_pipeline_s", (0, 0.0))[1]
        _kids = sum(v[1] for k, v in _timing.items() if k.startswith("dp_"))
        if _parent > 0:
            _gap = _parent - _kids
            print(f"  {'  (detect unaccounted)':<26} {'':>6}  {_fmt_s(max(0.0, _gap)):>8}  "
                  f"{100.0 * _gap / _parent:>7.0f}%")
        # The same proof for repair. Until 2026-11-16 repair reported six parts
        # that added up to about a third of its time; the rest (one whole-frame
        # scan per trail piece, mostly) showed nowhere.
        _rparent = _timing.get("repair_s", (0, 0.0))[1]
        _rkids = sum(v[1] for k, v in _timing.items() if k.startswith("rp_"))
        if _rparent > 0 and _rkids > 0:
            _rgap = _rparent - _rkids
            print(f"  {'  (repair unaccounted)':<26} {'':>6}  {_fmt_s(max(0.0, _rgap)):>8}  "
                  f"{100.0 * _rgap / _rparent:>7.0f}%")
        # The same proof for every other stage that records its own steps.
        _GAP_PARENTS = (("phantom", "dp_prune_phantoms_s", "phantom pruning"),
                        ("fit", "dp_fit_polygons_s", "fit_polygons"),
                        ("hotpix", "hot_pixel_s", "stuck-pixel step"),
                        ("write", "write_s", "frame writing"))
        for _grp, _pkey, _plabel in _GAP_PARENTS:
            _pt = _timing.get(_pkey, (0, 0.0))[1]
            _u = step_timer.unaccounted(_pt, _snap, _grp)
            if _u is not None:
                _timing_gaps[_grp] = round(_u[1], 1)
                print(f"  {'  (' + _plabel + ' unaccounted)':<26} {'':>6}  {_fmt_s(max(0.0, _u[0])):>8}  "
                      f"{_u[1]:>7.0f}%")
        # The whole batch: what "Done in" covers, against the steps inside it.
        _inside = ("new_pipeline_s", "apply_sky_mask_s", "filter_small_s",
                   "static_fp_s", "edge_rescue_s", "repair_s", "write_s")
        _batch_wall = time.time() - t_total
        _batch_kids = sum(_timing.get(k, (0, 0.0))[1] for k in _inside)
        # Steps recorded under "batch." sit between the big stages (labelling, trimming,
        # saving files, reading EXIF); they count toward what "Done in" covers.
        _batch_kids += sum(v[1] for k, v in _snap["steps"].items()
                           if step_timer.group_of(k) == "batch" and step_timer.is_top_level(k))
        if _batch_wall > 0 and _batch_kids > 0:
            _bgap = _batch_wall - _batch_kids
            _timing_gaps["batch"] = round(100.0 * _bgap / _batch_wall, 1)
            print(f"  {'  (batch unaccounted)':<26} {'':>6}  {_fmt_s(max(0.0, _bgap)):>8}  "
                  f"{100.0 * _bgap / _batch_wall:>7.0f}%")
        _outside = sum(_timing.get(k, (0, 0.0))[1]
                       for k in ("frame_read_s", "hot_pixel_s", "model_load_s", "star_size_s"))
        print(f"  {'  (before the clock starts)':<26} {'':>6}  {_fmt_s(_outside):>8}  "
              f"(read, stuck-pixel step, model load, star size)")

        # What fired and what it did: the counts each step noted, one line per step.
        if _snap["counts"]:
            print("\nWhat fired (steps that noted what they did):")
            for _nm in sorted(_snap["counts"]):
                _bits = ", ".join(f"{k} {v:,}" for k, v in sorted(_snap["counts"][_nm].items()))
                print(f"  {_nm:<26} {_bits}")

    # One line the app reads to add up where a whole run's time went (opt-in anonymous report).
    def _sec(k):
        """Seconds spent in timing step `k`, rounded to a tenth (0 when it never ran)."""
        return round(_timing.get(k, (0, 0.0))[1], 1)
    try:
        import json as _json2
        print("BATCH_STEP_SECONDS: " + _json2.dumps({
            "read": _sec("frame_read_s"), "stuck_pixels": _sec("hot_pixel_s"),
            "model_load": _sec("model_load_s"), "star_size": _sec("star_size_s"),
            "detect": _sec("new_pipeline_s"), "ai": _sec("dp_tiled_inference_s"),
            "phantoms": _sec("dp_prune_phantoms_s"), "polygons": _sec("dp_fit_polygons_s"),
            "static_filter": _sec("static_fp_s"), "repair": _sec("repair_s"),
            "write": _sec("write_s")}), flush=True)
    except Exception:
        pass
    # The whole batch's numbers for the run timing block in the Star Log (modules/run_timing_report.py):
    # every timer's calls and seconds, what each step noted it did, and the batch's total seconds
    # (the engine clock plus read, stuck-pixel, model load and star size, which run before it starts).
    try:
        import json as _json3
        _outside_s = sum(_timing.get(k, (0, 0.0))[1]
                         for k in ("frame_read_s", "hot_pixel_s", "model_load_s", "star_size_s"))
        print("BATCH_STEP_DETAIL: " + _json3.dumps({
            "batch_seconds": round((time.time() - t_total) + _outside_s, 2),
            "timing": {k: [v[0], round(v[1], 3)] for k, v in _timing.items()},
            "counts": _snap["counts"]}), flush=True)
    except Exception:
        pass

    elapsed = time.time() - t_total
    mins, secs = divmod(int(elapsed), 60)
    per_frame = elapsed / n
    pf_m, pf_s = divmod(int(per_frame), 60)
    time_str = f"{mins}m {secs}s" if mins else f"{secs}s"
    pf_str = f"{pf_m}m {pf_s}s" if pf_m else f"{pf_s}s"
    print(f"\nDone in {time_str}  ({pf_str}/frame)")
    print(f"  {n_repaired}/{n} frames repaired")
    print(f"  avg trail px/frame: {total_trail // n}")
    print(f"BATCH_TRAIL_COUNT: {batch_trail_count}", flush=True)
    print(f"BATCH_FRAME_COUNT: {n}", flush=True)
    _crumb("BATCHOK", extra=f"{n_repaired}/{n} cleaned")
    print(f"\nOutput: {output_dir}")

    if logger is not None:
        logger.log({
            "type":                 "summary",
            "input_dir":            str(input_dir),
            "output_dir":           str(output_dir),
            "batch_start":          args.start,
            "batch_size":           args.batch,
            "total_frames":         n,
            "trail_frames":         trail_frames,
            "total_trail_components": batch_trail_count,
            "frames_repaired":      n_repaired,
            "elapsed_sec":          round(elapsed, 1),
            "model":                str(args.model),
            "confidence":           args.confidence,
            "dilate":               args.dilate,
            "min_area":             args.min_area,
            "min_area_scaled":      min_area_scaled,
            "star_size":            star_size,
            "size_gate":            "star-size rule" if star_size else "fixed area floor",
            # Per-step timing for the whole batch so the log shows where time went
            # (detection vs repair vs image write vs suppressor vs filters).
            "timing":               {k: {"calls": v[0], "total_s": round(v[1], 2),
                                         "avg_s": round(v[1] / v[0], 3) if v[0] else 0.0}
                                     for k, v in sorted(_timing.items())},
            # What each step noted it did (modules/step_timer.py), and how much of each
            # parent stage its steps leave unexplained, in percent.
            "step_counts":          _snap["counts"],
            # What each timed step is for, in plain words, so this log explains itself.
            "step_guide":           {_n: {"label": _g[0], "purpose": _g[1], "counts": _g[2]}
                                     for _n, _g in step_guide.STEPS.items() if _n in _snap["steps"] or _n in _snap["counts"]},
            "timing_gaps_percent":  _timing_gaps,
        })
        logger.close()


if __name__ == "__main__":
    main()
