#!/usr/bin/env python3
"""cvat_to_masks.py — Export CVAT annotations to binary mask PNGs + polygon metadata.

What this is
------------
A maintained CVAT/training-data pipeline utility. It turns Bruce's reviewed trail
polygons (stored in the local CVAT server) into the binary mask PNGs that the YOLO
training pipeline consumes, plus a small per-frame metadata JSON used for filtering
and analysis. This is the "pull reviewed CVAT polygons -> training masks" step.

For each task (see TASK_CONFIG below):
  - Fetches reviewed polygon annotations from CVAT (first N frames per decided count)
  - Renders EVERY reviewed polygon to binary mask PNGs, whatever its size or colour
  - Saves per-frame polygon metadata JSON (long_axis, angle_deg, is_red, tile_count)
  - Counts reviewed polygons against drawn ones and fails the run on any shortfall
  - Lists what it does not export (non-polygon marks, polygons past the frame limit)

Never add a size or colour filter here. A reviewed polygon is a confirmed trail; leaving
one out of the mask teaches the model that the trail is empty sky (the old 60 px rule did
that to about 4,000 polygons in the v5/v6 data).

How to run
----------
No arguments. Run it directly:  python3 tools/cvat_to_masks.py
It loops over every task in TASK_CONFIG, querying the local CVAT server at
http://localhost:8080 (auth: user bherwig2, password read from
~/.star_trail_cleanr/cvat_credentials). To change which tasks/frames are exported,
edit the TASK_CONFIG dictionary. Source images and all output live on the T7 Shield
external drive, so that drive must be mounted.

Output on T7:
  labels/task_<id>/masks/<stem>.png        (binary 0/255 mask, one per frame with polygons)
  labels/task_<id>/poly_meta/<stem>.json   (list of polygons + their measurements)
"""

import base64
import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.io_safe import robust_imread  # EXIF-aware reader (matches CVAT's orientation)

# ── Config ────────────────────────────────────────────────────────────────────

CVAT_URL  = "http://localhost:8080"
CVAT_USER = "bherwig2"
T7_LABELS = Path("/Volumes/T7 Shield/AI Projects/Star Trail CleanR/labels")
T7_IMAGES = Path("/Volumes/T7 Shield/AI Projects/Star Trail CleanR/star trail images")

TILE_SIZE = 640
OVERLAP   = 0.2

# Task ID → (image folder name on T7, max frames to use)
# v5 retrain DATASETS (full frames). Folder is under "star trail images" unless it's an
# absolute path (out-of-root sets: Bombay, Jeff Fishman). Count = all reviewed frames.
TASK_CONFIG = {
    77: ("Warren Hatch - Stroudt's Preserve",                        57),   # JPG-only task; replaces doubled task 36
    78: ("Warren Hatch - Barnegat Light - Camera 2",                149),   # JPG-only task; replaces doubled task 35
    39: ("borrego_springs_1",                                         5),
    40: ("Bruce Herwig Joshua Tree 6.26 80 sec exposure Star Trail", 89),
    41: ("Thomas Jackson Star Trails Borrego",                      301),
    54: ("Thomas Jackson GoPro_G0088569",                           900),
    55: ("Thomas Jackson GoPro_G0037688",                           308),   # frames 1-8 missing on disk; 9-308 = 300 real frames
    56: ("Katrina Brown - Full Size Star Trails",                   709),
    59: ("/Volumes/T7 Shield/Photos/Astrophotography/_2026/26.6 Bombay Beach - Soly/Star Trail Canon 6D/ST Export Originals", 118),
    60: ("/Volumes/T7 Shield/AI Projects/Star Trail CleanR/star trail images/Jeff Fishman/cleaned", 6),
    # ── v6 roster (added 2026-10-31). Limits: Bruce's 2026 sets use the FIRST 300 frames
    # (task 64 Spain: first 250); older sets keep their v4/v5 limits. ──
    1:  ("Bruce Herwig - Joshua Tree - Juniper and Monolith",        400),
    2:  ("Bruce Herwig - first star trail data",                     135),
    5:  ("Silvana Della Camera - Tree and Trails",                   251),
    8:  ("Bruce Herwig - Borrego - Gomphothere",                     154),
    9:  ("Silvana Della Camera - Lighthouse",                        608),
    15: ("Greg Meyer Arizona Brightened",                            400),
    19: ("Pioneertown 6mm Fisheye Training",                         112),
    21: ("Cheryl Hanscom Wilcox - Milky Way 101",                    101),
    22: ("Silvana Della Camera - Boardwalk",                          64),
    26: ("Silvana Della Camera - River Reflection",                   98),
    29: ("Sean Parker - Arizona Star Trails",                        206),
    31: ("Cheryl Hanscom Wilcox - Alabama Hills",                    192),
    32: ("borrego_springs_1",                                        400),
    33: ("Shiu Wan - 2013_11_30 Green Park Star Trail",               99),
    34: ("Shiu Wan - 2023-03-14 Sompting Church",                     52),
    62: ("Ajay Talwar - India -fisheye",                             300),
    63: ("Antonio Pena - All Sky 072326",                            300),
    64: ("Glenn Tetley - Spain Sky",                                 250),
    65: ("Kajan Gnanasakthy - star trail",                           300),
    66: ("Jon Bertsch - Lake Mead - Gold Butte NM",                  158),
    67: ("Shiu Wan - 2016_12_04 St Brides Church Star Trail",        300),
    68: ("/Volumes/T7 Shield/Photos/Astrophotography/_2026/26.8 Star Trail UofR Memorial Chapel/EOS R Left Side/Before",                                 300),
    69: ("/Volumes/T7 Shield/Photos/Astrophotography/_2026/26.8 Star Trail UofR Memorial Chapel/Canon 6D Right Side/Before",                             300),
    70: ("/Volumes/T7 Shield/Photos/Astrophotography/_2026/26.4 Astro Adventure Joshua Tree Borrego Death Valley/Joshua Tree/Star Trails/JPGS", 300),
    76: ("Sean Parker - AZ Aurora",                                  300),
}

# ── CVAT auth ─────────────────────────────────────────────────────────────────

def _password():
    """Read the CVAT password from the credentials file (~/.star_trail_cleanr/cvat_credentials)."""
    return (Path.home() / ".star_trail_cleanr" / "cvat_credentials").read_text().strip()

def _headers():
    """Build the HTTP Basic Auth header for CVAT requests from the username and stored password."""
    creds = base64.b64encode(f"{CVAT_USER}:{_password()}".encode()).decode()
    return {"Authorization": f"Basic {creds}"}

def cvat_get(path):
    """GET the given CVAT API path and return the parsed JSON response."""
    req = urllib.request.Request(f"{CVAT_URL}{path}", headers=_headers())
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())

# ── Geometry helpers ──────────────────────────────────────────────────────────

def long_axis(points):
    """Return the polygon's longest dimension in pixels.

    `points` is CVAT's flat [x0, y0, x1, y1, ...] vertex list. Measures the
    maximum distance between any two vertices, which for a thin trail polygon is
    effectively its length. Recorded in the metadata only; it filters nothing.
    """
    xs = points[0::2]; ys = points[1::2]
    pts = list(zip(xs, ys))
    max_d = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if d > max_d:
                max_d = d
    return max_d


def poly_angle(points):
    """Return long-axis angle in degrees (0-90) from horizontal."""
    xs = points[0::2]; ys = points[1::2]
    pts = np.array(list(zip(xs, ys)), dtype=np.float32)
    if len(pts) < 2:
        return 0.0
    rect = cv2.minAreaRect(pts.reshape(-1, 1, 2))
    angle = abs(rect[2]) % 90
    return float(angle)


def tile_origins(w, h):
    """Return the (x-origins, y-origins) of the 640px tile grid for a w x h image.

    Mirrors the detection pipeline's tiling: 640px tiles stepping by TILE_SIZE *
    (1 - OVERLAP), with a final tile snapped flush to the right/bottom edge so the
    whole image is covered. tile_count() uses these origins to count how many tiles
    a polygon touches.
    """
    stride = int(TILE_SIZE * (1 - OVERLAP))
    xs = list(range(0, w - TILE_SIZE, stride))
    if not xs or xs[-1] + TILE_SIZE < w:
        xs.append(max(0, w - TILE_SIZE))
    ys = list(range(0, h - TILE_SIZE, stride))
    if not ys or ys[-1] + TILE_SIZE < h:
        ys.append(max(0, h - TILE_SIZE))
    return xs, ys


def tile_count(points, img_w, img_h):
    """Count how many 640px tiles the polygon has pixels in."""
    xs_p = points[0::2]; ys_p = points[1::2]
    pts = np.array(list(zip(xs_p, ys_p)), dtype=np.int32)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    tile_xs, tile_ys = tile_origins(img_w, img_h)
    count = 0
    for ty in tile_ys:
        for tx in tile_xs:
            if mask[ty:ty + TILE_SIZE, tx:tx + TILE_SIZE].any():
                count += 1
    return count


def is_red(points, img):
    """Return True if the polygon region contains red nav-light pixels."""
    xs_p = points[0::2]; ys_p = points[1::2]
    pts = np.array(list(zip(xs_p, ys_p)), dtype=np.int32)
    pmask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillPoly(pmask, [pts], 255)
    pixels = img[pmask > 0]
    if len(pixels) == 0:
        return False
    b = float(pixels[:, 0].mean())
    g = float(pixels[:, 1].mean())
    r = float(pixels[:, 2].mean())
    return r > 80 and r > g * 1.5 and r > b * 1.5

# ── Per-frame processing ──────────────────────────────────────────────────────

def load_image(img_path):
    """Load an image as 8-bit BGR (EXIF orientation applied), or None if unreadable.

    Uses robust_imread so the pixel orientation matches what CVAT stored its polygons
    against: sideways-shot photos carry an EXIF rotate flag, and CVAT imports them
    upright. Reading them upright here too keeps polygons on-canvas instead of landing
    off the edge (the Thomas Jackson Borrego 4000x6000-vs-6000x4000 bug). A 4-channel
    (BGRA) image is reduced to BGR; is_red() and mask sizing rely on the result.
    """
    img = robust_imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def process_task(task_id):
    """Export one CVAT task's polygons to mask PNGs and metadata JSON.

    Looks up the task's image folder and frame cap from TASK_CONFIG, then:
      - finds the task's job and the first `max_frames` frame filenames
      - pulls all polygon annotations and groups them by frame index
      - for each frame, renders every polygon into one binary mask and records
        per-polygon metadata (cvat_id, long_axis, angle_deg, is_red, tile_count)
      - writes masks/<stem>.png and poly_meta/<stem>.json under labels/task_<id>/ on T7

    Progress (frames processed, polygons drawn) is printed on one line.
    Returns a summary dict; a missing image folder prints a note and returns None.
    """
    folder_name, max_frames = TASK_CONFIG[task_id]
    img_dir = Path(folder_name) if Path(folder_name).is_absolute() else T7_IMAGES / folder_name

    if not img_dir.exists():
        print(f"  Task {task_id}: image folder not found — {img_dir}")
        return

    out_masks = T7_LABELS / f"task_{task_id}" / "masks"
    out_meta  = T7_LABELS / f"task_{task_id}" / "poly_meta"
    out_masks.mkdir(parents=True, exist_ok=True)
    out_meta.mkdir(parents=True, exist_ok=True)

    # Get job
    jobs   = cvat_get(f"/api/jobs?task_id={task_id}")
    job_id = jobs["results"][0]["id"]
    job_count = len(jobs["results"])     # only the first job is read; main() fails on more

    # Get frame filenames
    meta_data    = cvat_get(f"/api/jobs/{job_id}/data/meta")
    all_frames   = meta_data.get("frames", [])
    frames_to_use = all_frames[:max_frames]

    # Get annotations
    ann    = cvat_get(f"/api/jobs/{job_id}/annotations")
    shapes = ann.get("shapes", [])

    # Group polygons by frame index, and count everything that will not be exported
    by_frame = {}
    other_marks = {}
    past_limit = 0
    for s in shapes:
        if s.get("type") != "polygon":
            kind = str(s.get("type"))
            other_marks[kind] = other_marks.get(kind, 0) + 1
            continue
        if s["frame"] >= len(frames_to_use):
            past_limit += 1
            continue
        by_frame.setdefault(s["frame"], []).append(s)
    if ann.get("tracks"):
        other_marks["track"] = len(ann["tracks"])
    reviewed = sum(len(v) for v in by_frame.values())

    # Collapse to one entry per frame STEM, merging duplicate jpg/tif twins of the same
    # shot. Stroudt's keeps both a .jpg and a pixel-identical .tif in CVAT, and trails
    # were drawn on either copy; we want ONE training frame per shot carrying the union
    # of those trails, so the trainer never sees the same image twice (the duplication
    # that bloated v4). For every other dataset each stem is unique, so this is a no-op.
    by_stem = {}
    stem_order = []
    for frame_idx, frame_info in enumerate(frames_to_use):
        polys = by_frame.get(frame_idx, [])
        if not polys:
            continue
        stem = Path(frame_info["name"]).stem
        if stem not in by_stem:
            by_stem[stem] = []
            stem_order.append(stem)
        by_stem[stem].extend(polys)

    # Index source files by stem (case-insensitive), preferring jpg over tif/png so a
    # duplicate pair always renders on the jpg. Look in the folder and a TIFF/ subfolder
    # (Stroudt's keeps its tifs one level down).
    ext_pref = {".jpg": 0, ".jpeg": 0, ".png": 1, ".tif": 2, ".tiff": 2}
    src_index = {}
    search_dirs = [img_dir]
    if (img_dir / "TIFF").is_dir():
        search_dirs.append(img_dir / "TIFF")
    for d in search_dirs:
        for p in d.iterdir():
            e = p.suffix.lower()
            if e not in ext_pref:
                continue
            key = p.stem.lower()
            cur = src_index.get(key)
            if cur is None or ext_pref[e] < ext_pref[cur.suffix.lower()]:
                src_index[key] = p

    drawn = 0
    off_picture = []
    frames_with_polys = 0
    masks_written = 0
    source_missing = []

    for si, stem in enumerate(stem_order):
        polys = by_stem[stem]
        frames_with_polys += 1

        src = src_index.get(stem.lower())
        img = load_image(src) if src else None
        if img is None:
            source_missing.append(stem)      # reviewed polys but no source image -> reported, never silent
            continue
        h, w = img.shape[:2]

        mask_out  = np.zeros((h, w), dtype=np.uint8)
        poly_meta = []

        for s in polys:
            pts   = s["points"]
            xs, ys = pts[0::2], pts[1::2]
            if max(xs) < 0 or max(ys) < 0 or min(xs) >= w or min(ys) >= h:
                off_picture.append(s["id"])   # nothing would be drawn -> counted as a shortfall
                continue

            la    = long_axis(pts)
            red   = is_red(pts, img)
            angle  = poly_angle(pts)
            tc     = tile_count(pts, w, h)

            # Render to mask
            int_pts = np.array(
                [(int(x), int(y)) for x, y in zip(pts[0::2], pts[1::2])],
                dtype=np.int32,
            )
            cv2.fillPoly(mask_out, [int_pts], 255)

            poly_meta.append({
                "cvat_id":   s["id"],
                "long_axis": round(la, 1),
                "angle_deg": round(angle, 1),
                "is_red":    red,
                "tile_count": tc,
            })

        if mask_out.any() and cv2.imwrite(str(out_masks / f"{stem}.png"), mask_out):
            masks_written += 1
            drawn += len(poly_meta)      # counted only once the mask is really on disk
        (out_meta / f"{stem}.json").write_text(json.dumps(poly_meta, indent=2))

        sys.stdout.write(
            f"\r  Task {task_id} — frame {si+1}/{len(stem_order)} "
            f"polygons drawn {drawn}    "
        )
        sys.stdout.flush()

    print(f"\r  Task {task_id} done — {drawn} of {reviewed} reviewed polygons drawn, "
          f"{masks_written} masks, {len(source_missing)} source-missing ({out_masks})")
    return {"task": task_id, "frames_with_polys": frames_with_polys,
            "masks_written": masks_written, "source_missing": source_missing,
            "reviewed": reviewed, "drawn": drawn, "off_picture": off_picture,
            "past_limit": past_limit, "other_marks": other_marks, "job_count": job_count}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    """Run the export for every task in TASK_CONFIG (in ascending task-id order).

    Prints a header with the output root, then calls
    process_task() per task, catching and printing any per-task error so one bad
    task doesn't abort the rest. Exits 1 if any task produced nothing, any source
    image is missing, any reviewed polygon was not drawn, or a task has a second job.
    """
    print("cvat_to_masks.py — building training masks from CVAT")
    print(f"Output root: {T7_LABELS}")
    print("Every reviewed polygon is exported (no size or colour filter)")
    print("=" * 60)

    summaries = []
    for task_id in sorted(TASK_CONFIG):
        folder_name, max_frames = TASK_CONFIG[task_id]
        print(f"\nTask {task_id}: {folder_name} ({max_frames} frames)")
        try:
            summ = process_task(task_id)
            if summ:
                summaries.append(summ)
        except Exception as e:
            print(f"  ERROR: {e}")

    skipped = sorted(set(TASK_CONFIG) - {x["task"] for x in summaries})
    if skipped:
        print(f"\nFAIL: {len(skipped)} task(s) produced NOTHING (image folder missing or error): {skipped}")

    # ── count-check reconcile (catches the TJ-14-class silent shortfall) ──
    print("\n" + "=" * 60)
    print("RECONCILE (count-check):")
    problems = []
    for s in summaries:
        miss = len(s["source_missing"])
        print(f"  task {s['task']:>3}: {s['frames_with_polys']:>4} frames w/ polys  "
              f"{s['masks_written']:>4} masks  {miss:>3} source-missing"
              + ("   <-- PROBLEM" if miss else ""))
        if miss:
            problems.append(s)
    if problems:
        print("\nFAIL: reviewed frames whose SOURCE IMAGE was not found (masks NOT written):")
        for s in problems:
            print(f"  task {s['task']}: {len(s['source_missing'])} missing, e.g. {s['source_missing'][:5]}")
        print("Fix the source-folder mapping before tiling -- otherwise those frames are lost.")
    else:
        print("OK: every reviewed frame matched a source image. No silent drops.")

    short = [s for s in summaries if s["drawn"] != s["reviewed"]]
    total_reviewed = sum(s["reviewed"] for s in summaries)
    total_drawn = sum(s["drawn"] for s in summaries)
    print(f"\nPOLYGONS: {total_drawn} drawn of {total_reviewed} reviewed")
    for s in short:
        off = s["off_picture"]
        print(f"FAIL: task {s['task']}: {s['reviewed'] - s['drawn']} reviewed polygon(s) NOT drawn"
              + (f"; off the picture, CVAT ids {off[:5]}" if off else ""))
    split = [s["task"] for s in summaries if s["job_count"] > 1]
    if split:
        print(f"FAIL: task(s) with more than one job (only the first was read): {split}")

    # ── listed, not failed: marks this export does not take ──
    for s in summaries:
        if s["other_marks"]:
            marks = ", ".join(f"{n} {kind}" for kind, n in sorted(s["other_marks"].items()))
            print(f"NOT EXPORTED: task {s['task']}: non-polygon marks: {marks}")
        if s["past_limit"]:
            print(f"NOT EXPORTED: task {s['task']}: {s['past_limit']} polygon(s) past its frame limit")

    print("\nDone.")
    if skipped or problems or short or split:
        sys.exit(1)


if __name__ == "__main__":
    main()
