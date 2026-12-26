"""turbo_scoreboard.py -- grade TURBO against the reviewed trail outlines.

Runs TURBO's own finder (fast_preview.fast_stack) over a run of consecutive frames
and compares what it blacked out with the reviewed outline masks exported from CVAT
(labels_v7_nofilter/task_N/masks). Writes, per run:

  summary.txt      caught / partly / missed, by shape, and why the misses happened
  trails.csv       one row per reviewed trail
  misses.jpg       a picture of every trail not fully caught: original with the
                   outline (green) beside what TURBO removed (red)

Reads originals only. Changes nothing.

Usage:
  python3 tools/turbo_scoreboard.py --task 29                  # busiest 10-frame window
  python3 tools/turbo_scoreboard.py --task 29 --frames 25
  python3 tools/turbo_scoreboard.py --task 29 --start 071A7600
"""
import argparse
import collections
import csv
import os
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fast_preview as fp  # noqa: E402
from modules.workspace import find_workspace  # noqa: E402

T7 = "/Volumes/T7 Shield/AI Projects/Star Trail CleanR"
LABELS = T7 + "/labels_v7_nofilter"
PHOTOS = T7 + "/star trail images"
# Which photo folder each review task came from (matched by file name and picture size).
# Tasks not listed are altered training copies with no matching originals.
TASKS = {
    1: "Bruce Herwig - Joshua Tree - Juniper and Monolith",
    2: "Bruce Herwig - first star trail data",
    5: "Silvana Della Camera - Tree and Trails",
    8: "Bruce Herwig - Borrego - Gomphothere",
    9: "Silvana Della Camera - Lighthouse",
    15: "Greg Meyer Arizona Brightened",
    19: "Pioneertown 6mm Fisheye Training",
    21: "Cheryl Hanscom Wilcox - Milky Way 101",
    22: "Silvana Della Camera - Boardwalk",
    26: "Silvana Della Camera - River Reflection",
    29: "Sean Parker - Arizona Star Trails",
    31: "Cheryl Hanscom Wilcox - Alabama Hills",
    32: "borrego_springs_1",
    40: "Bruce Herwig Joshua Tree 6.26 80 sec exposure Star Trail",
    54: "Thomas Jackson GoPro_G0088569",
    55: "Thomas Jackson GoPro_G0037688",
    56: "Katrina Brown - Full Size Star Trails",
    62: "Ajay Talwar - India -fisheye",
    64: "Glenn Tetley - Spain Sky",
    65: "Kajan Gnanasakthy - star trail",
    69: "borrego_springs_1",
    76: "Sean Parker - AZ Aurora",
    77: "Warren Hatch - Stroudt's Preserve",
    78: "Warren Hatch - Barnegat Light - Camera 2",
}
CONTEXT = 2          # unscored frames on each side, so TURBO sees real neighbours
BIN = 16             # pixels of trail length per coverage step


def natural(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def photos(folder):
    names = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".tif", ".tiff")) and not f.startswith(".")]
    return [os.path.join(folder, f) for f in sorted(names, key=natural)]


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def gt_mask(task, path):
    p = f"{LABELS}/task_{task}/masks/{stem(path)}.png"
    return cv2.imread(p, 0) if os.path.exists(p) else None


def components(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    return lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 60], stats


def pick_window(task, files, count, start):
    reviewed = [os.path.exists(f"{LABELS}/task_{task}/masks/{stem(f)}.png") for f in files]
    runs = [i for i in range(len(files) - count + 1) if all(reviewed[i:i + count])]
    if not runs:
        raise SystemExit(f"task {task} has no {count} reviewed frames in a row")
    if start:
        matches = [i for i, f in enumerate(files) if stem(f) == start]
        if not matches or matches[0] not in runs:
            raise SystemExit(f"{start} does not begin {count} reviewed frames in a row")
        return matches[0]
    trails = {}
    for i, f in enumerate(files):
        if reviewed[i]:
            trails[i] = len(components(gt_mask(task, f))[1])
    return max(runs, key=lambda s: sum(trails[s + k] for k in range(count)))


def analyse(comp, origin, diff, removed, foreground, noise, rejected, gray):
    """One reviewed trail. `comp` is its mask cropped at `origin` (x0, y0)."""
    x0, y0 = origin
    h, w = comp.shape
    # Nothing inside the painted foreground is scored: TURBO never removes there, by design.
    masked = 0.0
    if foreground is not None:
        sky = np.where(foreground[y0:y0 + h, x0:x0 + w] > 0, 0, comp).astype(np.uint8)
        masked = 1.0 - np.count_nonzero(sky) / max(1, np.count_nonzero(comp))
        if masked > .5 or np.count_nonzero(sky) < 60:
            return None                 # mostly ground: not a trail to be graded
        comp = sky
    ys, xs = np.nonzero(comp)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    centre = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    along = (pts - centre) @ vt[0]
    across = (pts - centre) @ vt[1]
    length = float(along.max() - along.min()) + 1
    width = len(xs) / length

    bins = ((along - along.min()) // BIN).astype(int)
    gone = removed[y0:y0 + h, x0:x0 + w][ys, xs] > 0
    # "Lit" means brighter than the sky right beside this trail (glow near the ground is noisier).
    ax0, ay0 = max(0, x0 - 24), max(0, y0 - 24)
    around = np.zeros((min(diff.shape[0], y0 + h + 24) - ay0, min(diff.shape[1], x0 + w + 24) - ax0), np.uint8)
    around[y0 - ay0:y0 - ay0 + h, x0 - ax0:x0 - ax0 + w] = comp
    ring = (cv2.dilate(around, np.ones((31, 31), np.uint8)) > 0) & (around == 0)
    sky = diff[ay0:ay0 + around.shape[0], ax0:ax0 + around.shape[1]]
    soft = cv2.blur(sky, (3, 3))
    level = max(6, 2 * noise, float(np.percentile(soft[ring], 98)) if ring.any() else 0)
    d = soft[y0 - ay0:y0 - ay0 + h, x0 - ax0:x0 - ax0 + w][ys, xs]
    ids = np.unique(bins)
    # The reviewed outline is drawn past both ends of the trail: do not score that padding.
    pad = min(width / 2, length / 4)
    core = np.unique(bins[(along > along.min() + pad) & (along < along.max() - pad)])
    peak = np.array([np.percentile(d[bins == b], 97) for b in ids])
    lit = ids[peak > level]
    light_share = len(lit) / len(ids)
    lit_core = np.intersect1d(lit, core)
    scored = lit_core if len(lit_core) >= 3 else core if len(core) else ids
    covered = float(np.mean([gone[bins == b].any() for b in scored]))

    tags = []
    if length < 150:
        tags.append("short")
    centres = [(np.mean(along[bins == b]), np.mean(across[bins == b])) for b in ids]
    if len(centres) >= 6 and length > 200:
        a, c_ = np.array(centres).T
        curve = np.polyfit(a, c_, 2)
        if abs(curve[0]) * (length / 2) ** 2 > max(8, width / 2):
            tags.append("curved")
    # Dashes sit on the centre line; looking only there keeps nearby stars out of the count.
    # The cut is halfway between this trail's own gaps and its own flashes.
    mid = np.abs(across) <= max(6, width / 4)
    fine = ((along[mid] - along.min()) // 3).astype(int)
    profile = np.array([d[mid][fine == b].max() for b in np.unique(fine)], float)
    base, top = np.percentile(profile, [25, 90])
    if len(profile) > 10 and top - base >= 8 and top >= 2 * base:
        on = profile > (base + top) / 2
        edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
        starts, ends = edges[::2], edges[1::2]
        if len(starts) >= 4 and on.mean() < .6:
            spacing = np.diff((starts + ends) / 2)
            usual = np.median(spacing)
            # Flashing lights repeat at a steady spacing; stray stars do not.
            if np.mean(np.abs(spacing - usual) <= .3 * usual) >= .6:
                tags.append("dashed")
    if np.median(peak) < level + 5:
        tags.append("faint")

    reason = ""
    if covered < .8:
        near = cv2.dilate(comp, np.ones((9, 9), np.uint8))
        votes = collections.Counter()
        for rule, ax, ay, bx, by in rejected:
            if rule.startswith("added by"):
                continue
            n = int(max(2, np.hypot(bx - ax, by - ay) // 4))
            sx = np.linspace(ax, bx, n).astype(int) - x0
            sy = np.linspace(ay, by, n).astype(int) - y0
            inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
            hits = int(np.sum(near[sy[inside], sx[inside]] > 0))
            if hits >= max(5, .15 * n):
                votes[rule] += hits
        if light_share < .25:
            reason = "no light left after comparing with the neighbour frames"
        elif votes:
            reason = votes.most_common(1)[0][0]
        elif covered >= .2:
            reason = "only part of it was proposed"
        else:
            reason = "never proposed as a line"
    verdict = "caught" if covered >= .8 else "partly" if covered >= .2 else "missed"
    return dict(verdict=verdict, covered=round(covered, 2), length=int(length), width=int(width),
                brightness=int(np.median(peak)), tags=", ".join(tags), why=reason,
                masked=round(masked, 2))


def crop_pair(bgr, comp_full, removed, box, caption):
    x, y, w, h = box
    cx, cy = x + w // 2, y + h // 2
    side = max(w, h) + 120
    sx = side
    sy = max(int(side * .7), h + 80)
    x0, y0 = max(0, min(cx - sx // 2, bgr.shape[1] - sx)), max(0, min(cy - sy // 2, bgr.shape[0] - sy))
    view = bgr[y0:y0 + sy, x0:x0 + sx].copy()
    left, right = view.copy(), view.copy()
    cnts, _ = cv2.findContours(cv2.dilate(comp_full[y0:y0 + sy, x0:x0 + sx], np.ones((15, 15), np.uint8)),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left, cnts, -1, (0, 255, 0), max(1, side // 450))
    right[removed[y0:y0 + sy, x0:x0 + sx] > 0] = (0, 0, 255)
    scale = min(700 / view.shape[1], 440 / view.shape[0])

    def fit(img):
        s = cv2.resize(img, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        out = np.zeros((440, 700, 3), np.uint8)
        out[:s.shape[0], :s.shape[1]] = s
        return out

    bar = np.zeros((44, 1410, 3), np.uint8)
    cv2.putText(bar, caption, (8, 30), 0, .65, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, np.hstack([fit(left), np.zeros((440, 10, 3), np.uint8), fit(right)])])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", type=int, required=True, choices=sorted(TASKS))
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--start", default="", help="file name (no extension) of the first scored frame")
    ap.add_argument("--out", default="runs/turbo_tests/scoreboard")
    ap.add_argument("--link", action="store_true", help="turn on the frame-to-frame linking trial")
    args = ap.parse_args(argv)
    cv2.setNumThreads(1)

    folder = f"{PHOTOS}/{TASKS[args.task]}"
    files = photos(folder)
    s = pick_window(args.task, files, args.frames, args.start)
    lo, hi = max(0, s - CONTEXT), min(len(files), s + args.frames + CONTEXT)
    run = files[lo:hi]
    first = s - lo

    ws = find_workspace(folder)
    mask_path = os.path.join(ws, "foreground_mask.png") if ws else None
    kept = {}

    def report(i, removed, noise, rejected):
        if first <= i < first + args.frames:
            packed = None if removed is None else cv2.imencode(".png", removed)[1]
            kept[i] = (packed, noise, rejected)

    start_time = time.perf_counter()
    fp.fast_stack(run, mask_path, report=report, link_frames=args.link)
    seconds = (time.perf_counter() - start_time) / len(run)

    rows, pictures, outside, ground_only = [], [], 0, 0
    for i in range(first, first + args.frames):
        packed, noise, rejected = kept[i]
        frame = fp.load(run[i])
        bgr, gray = frame[0], frame[1]
        before = fp.load(run[i - 1 if i else 1])[1]
        after = fp.load(run[i + 1 if i < len(run) - 1 else i - 1])[1]
        diff = cv2.subtract(gray, cv2.max(before, after))
        removed = (np.zeros_like(gray) if packed is None else cv2.imdecode(packed, 0))
        foreground = fp.ground(mask_path, gray.shape)[0]
        truth = gt_mask(args.task, run[i])
        if truth.shape != gray.shape:
            raise SystemExit(f"{stem(run[i])}: outline is a different size from the photo")
        lab, ids, stats = components(truth)
        outside += int(np.sum((removed > 0) & (cv2.dilate(truth, np.ones((31, 31), np.uint8)) == 0)))
        for k, cid in enumerate(ids, 1):
            x, y, w, h = stats[cid, :4]
            comp = (lab[y:y + h, x:x + w] == cid).astype(np.uint8) * 255
            row = dict(frame=stem(run[i]), trail=k, x=int(x), y=int(y))
            graded = analyse(comp, (x, y), diff, removed, foreground, noise, rejected, gray)
            if graded is None:
                ground_only += 1
                continue
            row.update(graded)
            row["noise_level"] = noise
            rows.append(row)
            if row["verdict"] != "caught":
                full = np.zeros_like(truth)
                full[y:y + h, x:x + w] = comp
                caption = (f"{row['frame']} trail {k}: {row['verdict'].upper()} ({int(row['covered'] * 100)}%) - "
                           f"{row['why']}" + (f"  [{row['tags']}]" if row["tags"] else ""))
                pictures.append(crop_pair(bgr, full, removed, (x, y, w, h), caption))

    name = f"task{args.task}_{stem(files[s])}_{args.frames}" + ("_link" if args.link else "")
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    if rows:
        with open(os.path.join(out, "trails.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)

    total = len(rows)
    by = collections.Counter(r["verdict"] for r in rows)
    lines = [f"TURBO scoreboard: {TASKS[args.task]}",
             f"Frames {stem(files[s])} to {stem(files[s + args.frames - 1])} ({args.frames}), noise level "
             f"{min(r['noise_level'] for r in rows) if rows else '-'}"
             f"-{max(r['noise_level'] for r in rows) if rows else '-'}",
             f"Reviewed trails: {total} (left out as painted foreground: {ground_only})",
             f"  caught (80% of length or more): {by['caught']}",
             f"  partly (20% to 80%):            {by['partly']}",
             f"  missed (under 20%):             {by['missed']}",
             f"Removed pixels away from any reviewed outline: {outside:,} "
             f"({outside / args.frames:,.0f} per frame)",
             f"Time: {seconds:.2f} s per frame",
             ("Lines added by frame linking: "
              + str(sum(r[0] == "added by frame linking" for k in kept.values() for r in k[2])))
             if args.link else "Frame linking: off", "",
             "By shape (not fully caught / all):"]
    tags = collections.Counter(t for r in rows for t in r["tags"].split(", ") if t)
    bad = collections.Counter(t for r in rows if r["verdict"] != "caught" for t in r["tags"].split(", ") if t)
    lines += [f"  {t}: {bad[t]} / {n}" for t, n in tags.most_common()]
    lines += ["", "Why not fully caught:"]
    lines += [f"  {n}  {why}" for why, n in
              collections.Counter(r["why"] for r in rows if r["why"]).most_common()]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    if pictures:
        for page in range(0, len(pictures), 8):
            suffix = "" if page == 0 else f"_{page // 8 + 1}"
            cv2.imwrite(os.path.join(out, f"misses{suffix}.jpg"), np.vstack(pictures[page:page + 8]),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(text)
    print("Saved in", os.path.abspath(out))


if __name__ == "__main__":
    main()
