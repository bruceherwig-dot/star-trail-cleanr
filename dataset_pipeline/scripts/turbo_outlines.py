"""TURBO-first outlines for CVAT uploads: ONE outline per trail.

TURBO (fast_preview.py) removes thin straight lines without the AI. For each photo
this finds every straight line in what is NEW in that photo (compared with the
photo before and after), only where TURBO removed something, and draws one thin
outline around each. An AI outline is kept only where the lines do not account for
it. Existing CVAT tasks are never touched by this module.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.crossing_peel import peel_split
from modules.step_timer import count, step

MIN_LINE = 60         # shortest line that gets an outline, pixels
HALF_WIDTH = 6.0      # half the width of a line's outline
END_PAD = 4.0         # extra length at each end
ON_LINE = 2.5         # a ridge point this close to a line belongs to it
TRIES = 700           # random point pairs tried for each line
GAP = 40              # a break longer than this ends a line
COVER = 0.5           # lines must run through this much of an AI outline's length to replace it
LIT = 4               # new light brighter than this counts
MIN_EXTRA_LEN = 60    # a leftover TURBO piece shorter than this is not added
EXTRA_NEAR_AI = 0.2   # a piece this close to an outline AND running its way is already outlined
EXTRA_INSIDE_AI = 0.8 # this much inside the outlines: already outlined
SLIVER_LEN = 150      # a short outline lying across another is listed for a person to check


def turbo_masks(paths, fg_mask_path=None):
    """Run TURBO over the whole set (shooting order). Returns {photo stem: removed mask}."""
    import fast_preview as fp

    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    masks, faint = {}, {}
    real_faint = fp.faint_lines

    def keep_faint(*args, **kwargs):
        found = real_faint(*args, **kwargs)
        faint.update(found)
        return found

    def report(i, removed, noise, log):
        if removed is not None:
            masks[stems[i]] = removed.copy()

    def progress(done, total):
        if done % 20 == 0 or done == total:
            print(f"  TURBO {done}/{total}", flush=True)

    fp.faint_lines = keep_faint          # the faint red lines are added after the report
    try:
        with step("cvat.turbo_run"):
            stack = fp.fast_stack(paths, fg_mask_path, progress, report=report, link_frames=True)
    finally:
        fp.faint_lines = real_faint
    ground = fp.ground(fg_mask_path, stack.shape[:2])[0]
    for i, segments in faint.items():
        m = masks.get(stems[i])
        if m is None:
            m = masks[stems[i]] = np.zeros(stack.shape[:2], np.uint8)
        for p0, p1 in segments:
            cv2.line(m, tuple(int(v) for v in np.round(p0)), tuple(int(v) for v in np.round(p1)), 255, 7)
        if ground is not None:
            cv2.subtract(m, ground, m)
        count("cvat.turbo_run", "faint_red_lines", len(segments))
    return masks


def _frame(corners):
    """Centre, axis, across-axis, length and width of an outline's tightest box."""
    (cx, cy), (w, h), a = cv2.minAreaRect(np.array(corners, np.float32))
    if h > w:
        w, h, a = h, w, a + 90
    u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    return np.array([cx, cy]), u, np.array([-u[1], u[0]]), float(w), float(h)


def _turn(a, b):
    """Degrees between the long axes of two outlines."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(_frame(a)[1] @ _frame(b)[1]))))))


def _touches_same_way(box, outline, shape):
    """Does this outline overlap the box AND run the same way?"""
    if _turn(box, outline) > 5.0:
        return False
    area, _ = cv2.intersectConvexConvex(cv2.convexHull(np.array(box, np.float32)),
                                        cv2.convexHull(np.array(outline, np.float32)))
    return area > 0


def is_duplicate(short, long):
    """`short` lies almost entirely along `long`."""
    centre, u, v, length, width = _frame(long)
    c2, u2, _, l2, _ = _frame(short)
    if l2 > length or _turn(short, long) > 2.0:
        return False
    ends = [c2 - u2 * l2 / 2 - centre, c2 + u2 * l2 / 2 - centre]
    if max(abs(float(e @ v)) for e in ends) > min(max(width / 2, 3.0), 8.0):
        return False
    lo, hi = sorted(float(e @ u) for e in ends)
    return min(hi, length / 2) - max(lo, -length / 2) >= 0.9 * (hi - lo)


def drop_duplicates(outlines, lines=()):
    """The trail lines all stay; any other outline that only repeats one is left out."""
    kept = list(lines)
    with step("cvat.turbo_dedupe"):
        for q in sorted(outlines, key=lambda q: -_frame(q)[3]):
            if any(is_duplicate(q, k) for k in kept):
                count("cvat.turbo_dedupe", "duplicate_left_out")
            else:
                kept.append(q)
    return kept


def turbo_only(ai_outlines, mask):
    """One box per TURBO line that no AI outline accounts for. Crossing lines are cut apart."""
    covered = np.zeros(mask.shape, np.uint8)
    for corners in ai_outlines:
        cv2.fillPoly(covered, [np.round(np.array(corners, float)).astype(np.int32)], 255)
    near = cv2.dilate(covered, np.ones((31, 31), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        if np.hypot(w, h) < MIN_EXTRA_LEN:
            continue
        pad = 4
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        sub = labels[y0:y + h + pad, x0:x + w + pad] == i
        blob = sub.astype(np.uint8) * 255
        with step("cvat.turbo_split"):
            pieces, info = peel_split(blob, frame_px=mask.size)
        count("cvat.turbo_split", info["reason"])
        for piece in pieces:
            ys, xs = np.nonzero(piece)
            if len(xs) == 0:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(np.column_stack([xs + x0, ys + y0]).astype(np.float32)))
            if _frame(box)[3] < MIN_EXTRA_LEN:
                continue
            share = (near[ys + y0, xs + x0] > 0).mean()
            if share >= EXTRA_INSIDE_AI or (share >= EXTRA_NEAR_AI
                                            and any(_touches_same_way(box, a, near.shape) for a in ai_outlines)):
                count("cvat.turbo_split", "piece_already_outlined")
                continue
            found.append([[float(px), float(py)] for px, py in box])
    return found


def new_light(photo, before, after):
    """What is in this photo and in neither neighbour (brightest colour channel)."""
    d = cv2.subtract(photo, cv2.max(before, after))
    return d.max(axis=2) if d.ndim == 3 else d


def _ridge_points(light, mask):
    """Centre points of thin bright threads, only where TURBO removed something."""
    d = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 1.0)
    ridge = np.zeros(d.shape, bool)
    for dx, dy in ((4, 0), (0, 4), (3, 3), (3, -3), (4, 2), (2, 4), (4, -2), (2, -4)):
        n1, n2 = np.roll(d, (dy, dx), (0, 1)), np.roll(d, (-dy, -dx), (0, 1))
        ridge |= (d - np.maximum(n1, n2)) > 2.5
    core = d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1.5
    ys, xs = np.nonzero(ridge & core & (d > LIT) & (mask > 0))
    return np.column_stack([xs, ys]).astype(float)


def _lines_through(pts, rng):
    """Peel straight lines off a cloud of ridge points, longest first."""
    free = np.ones(len(pts), bool)
    found = []
    while free.sum() >= MIN_LINE and len(found) < 40:
        idx = np.flatnonzero(free)
        best = None
        for _ in range(TRIES):
            i = rng.choice(idx)
            gap = pts[idx] - pts[i]
            far = np.hypot(gap[:, 0], gap[:, 1])
            partners = idx[(far > 40) & (far < 200)]
            if not len(partners):
                continue
            j = rng.choice(partners)
            u = (pts[j] - pts[i]) / np.linalg.norm(pts[j] - pts[i])
            rel = pts - pts[i]
            on = np.flatnonzero(np.abs(rel @ np.array([-u[1], u[0]])) <= ON_LINE)
            if free[on].sum() < MIN_LINE or (best is not None and free[on].sum() <= len(best)):
                continue
            # unbroken runs along the line; points other lines already took still carry it
            t = rel[on] @ u
            order = np.argsort(t)
            on, t = on[order], t[order]
            for run in np.split(on, np.flatnonzero(np.diff(t) > GAP) + 1):
                mine = run[free[run]]
                if len(mine) >= MIN_LINE and (best is None or len(mine) > len(best)):
                    best = mine
        if best is None:
            break
        centre = pts[best].mean(0)
        u = np.linalg.svd(pts[best] - centre, full_matrices=False)[2][0]
        v = np.array([-u[1], u[0]])
        t = (pts[best] - centre) @ u
        a, b = t.min(), t.max()
        if b - a >= MIN_LINE:
            found.append([[float(p[0]), float(p[1])] for p in
                          (centre + u * (a - END_PAD) - v * HALF_WIDTH,
                           centre + u * (b + END_PAD) - v * HALF_WIDTH,
                           centre + u * (b + END_PAD) + v * HALF_WIDTH,
                           centre + u * (a - END_PAD) + v * HALF_WIDTH)])
        rel = pts - centre
        taken = ((np.abs(rel @ v) <= ON_LINE + 1) & (rel @ u >= a - 10) & (rel @ u <= b + 10))
        taken[best] = True
        free &= ~taken
    return found


def trail_lines(light, mask):
    """One thin outline for every straight trail TURBO removed something on."""
    rng = np.random.default_rng(1)          # the same photo always gives the same outlines
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    lines = []
    with step("cvat.turbo_lines"):
        for i in range(1, n):
            x, y, w, h, _area = stats[i]
            if np.hypot(w, h) < MIN_LINE:
                continue
            x0, y0 = max(x - 8, 0), max(y - 8, 0)
            box = (slice(y0, y + h + 8), slice(x0, x + w + 8))
            pts = _ridge_points(light[box], (labels[box] == i).astype(np.uint8))
            for q in _lines_through(pts, rng):
                lines.append([[px + x0, py + y0] for px, py in q])
    count("cvat.turbo_lines", "lines", len(lines))
    return lines


def accounted_for(ai, lines, light):
    """True when the trail lines explain this AI outline, so it adds nothing."""
    centre, u, v, length, width = _frame(ai)
    s = np.arange(-length / 2, length / 2 + 1)
    o = np.arange(-width / 2 - 2, width / 2 + 3)
    grid = (centre + s[None, :, None] * u + o[:, None, None] * v).astype(np.float32)
    inside = np.zeros(light.shape[:2], np.uint8)
    for q in lines:
        cv2.fillPoly(inside, [np.round(np.array(q)).astype(np.int32)], 1)
    taken = cv2.remap(inside, grid[..., 0], grid[..., 1], cv2.INTER_NEAREST) > 0
    # A trail TURBO never saw, crossed by a line or two, is mostly uncovered: keep it.
    if taken.any(0).mean() < COVER:
        return False
    # is there another straight thread of light inside the AI outline that no line covers?
    hull = np.zeros(light.shape[:2], np.uint8)
    cv2.fillPoly(hull, [np.round(np.array(ai)).astype(np.int32)], 1)
    x, y, w, h = cv2.boundingRect(hull)
    box = (slice(max(y - 8, 0), y + h + 8), slice(max(x - 8, 0), x + w + 8))
    loose = hull[box] & (1 - cv2.dilate(inside[box], np.ones((7, 7), np.uint8)))
    return not _lines_through(_ridge_points(light[box], loose), np.random.default_rng(1))


def turbo_first(ai_outlines, mask, light, check=None):
    """The outlines to upload for one photo. `check`, if a list, collects the AI outlines
    that were kept but look doubtful (short, or lying on a trail line) for a person to see."""
    if mask is None or light is None:
        count("cvat.turbo_pick", "ai_kept", len(ai_outlines))
        return list(ai_outlines)
    lines = trail_lines(light, mask)
    kept = []
    with step("cvat.turbo_pick"):
        for ai in ai_outlines:
            if accounted_for(ai, lines, light):
                count("cvat.turbo_pick", "ai_replaced")
            else:
                kept.append(ai)
                count("cvat.turbo_pick", "ai_kept")
                hull = cv2.convexHull(np.array(ai, np.float32))
                if check is not None and (_frame(ai)[3] < SLIVER_LEN or any(
                        cv2.intersectConvexConvex(hull, cv2.convexHull(np.array(q, np.float32)))[0] > 0
                        for q in lines)):
                    check.append(ai)
        # TURBO finds too faint or too coloured to leave a ridge still get an outline
        extra = turbo_only(lines + kept, mask)
        count("cvat.turbo_pick", "lines", len(lines))
        count("cvat.turbo_pick", "other_turbo_finds", len(extra))
    return drop_duplicates(kept + extra, lines)


class Night:
    """TURBO's results for one set, ready to give each photo its outlines."""

    def __init__(self, paths, fg_mask_path=None):
        self.paths = paths
        self.index = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(paths)}
        self.masks = turbo_masks(paths, fg_mask_path)

    def light(self, stem):
        i, n = self.index[stem], len(self.paths)
        a = i - 1 if i else i + 2
        b = i + 1 if i < n - 1 else i - 2
        photo, before, after = (cv2.imread(self.paths[k], cv2.IMREAD_COLOR) for k in (i, a, b))
        return new_light(photo, before, after)

    def outlines(self, stem, ai_outlines, check=None):
        mask = self.masks.get(stem)
        if mask is None:
            return turbo_first(ai_outlines, None, None)
        light = self.light(stem)
        if light.shape != mask.shape:
            raise SystemExit(f"photo {stem}: picture {light.shape} and TURBO mask {mask.shape} differ")
        return turbo_first(ai_outlines, mask, light, check)
