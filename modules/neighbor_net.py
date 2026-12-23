"""Second look for long lines: a net that catches long thin lines the AI missed.

WHAT IT DOES. A satellite or airplane crosses the sky once, so its line is in THIS frame and in
neither the frame before nor the frame after. The stars are in all three, a few pixels apart. So:
take this frame, subtract the frame before and the frame after (each widened by a few pixels so a
star that moved a little cancels itself), keep only what is brighter than BOTH, then keep only the
shapes that are long and thin. Stars leave small blobs and fall away; a line stays.

WHAT IT IS NOT. It is a supplement to the AI detector, not a replacement, and it is aimed at the BIG
lines: only long lines count. A faint line that is also short looks like noise, and a short bright
dash is as likely to be a light on the ground as a trail, so those are left to the AI. It also cannot
see a line that sits in the same place in a neighbouring frame (none of the 149 lines in 222 real
frames did, but a very slow satellite could). The trained model stays the main detector.

THE LENGTH RULE (the part most worth knowing). A piece counts when its length (the diagonal of its box)
is at least 7.3% of the photo's long side at any brightness, or at least 4.4% and bright enough
(level 30 or more). These are fractions, not pixel counts, so the rule means the same on a 4000 pixel
photo and an 8000 pixel one. It is the same with or without a sky mask; the mask only blanks the ground.
Tested 2026-12-21 on nine camera sets, comparing four rules (lines the model's saved masks did not cover):
  * fixed pixel lengths: also flagged horizon dashes (Jackson GoPro 5, Katrina Brown 9, Greg Meyer 1);
  * fixed pixel lengths plus a brightness bar: found NOTHING on Francesco shrunk to 73%;
  * scaled lengths with a short bright shortcut: more horizon junk on a 4000 pixel camera (14);
  * scaled lengths, long lines only (this rule): the three satellites on Francesco at both sizes
    (frames 50, 54, 55), and 0 extra on Jackson, Greg Meyer, Sean Parker and Jon Bertsch.
The Katrina Brown pieces it drops are short dashes at the horizon, on the ground.

WHY IT IS BUILT THIS WAY (all measured on real sets, 2026-12-21):
  * Full size, never shrunk (Bruce's standing rule), judged on the detector's own 640 pixel grid so a
    line is seen the same way the detector sees it.
  * Fixed 3 pixel slack. Widening it to the measured star shift HIDES faint lines (tested on five sets
    whose stars move 1 to 14 pixels a frame); 3 pixels was as good or better everywhere.
  * No sky blur: the subtraction already cancels the sky glow.
  * No straight line (Hough) test: any long thin connected shape counts, so wavy and zigzag long
    lines are caught too (a straight-line test missed all of those).
  * Real result, Francesco Gerardi 220 frames: found exactly the three satellites the model misses
    (frames 50, 54, 55) and nothing else the model's masks do not cover. The sky mask matters: bushes
    and wavy painted lines on the ground gave false alarms on other sets.

CHANGES 2026-12-22 (from a Codex review, runs/codex_review_second_look/report.md, all measured):
  * SPEED: grey picture made with a split-and-max (20 times faster, same pixels), brightness measured only
    for shapes long enough to count, and the noise number skipped on squares that are mostly zero (the
    answer is provably the same). Same pieces and masks on 40 real frames; the step went from 9.0 s to
    1.3 s per batch of 20 frames of 5472 by 3648 (0.07 s a frame, about 1.5% of a clean).
  * A LINE THE AI MARKED ONLY IN PART used to be skipped whole, and the second piece of a long satellite
    was blocked by the first (Francesco frame 54: the mask stopped at x 1158, the satellite runs to 1601).
    uncovered_parts() now subtracts what is already marked and adds every unmarked stretch of 100 px or more.
  * THE MASK IS THE LINE ONLY: piece_mask keeps the long island and what touches it, not stray stars in
    the box, and blanks the ground before and after the widening when it is given the sky mask.
  * NEIGHBOUR OF ANOTHER SIZE is ignored; a sky mask of the wrong size is an error. The engine adds each
    line all-or-nothing, and one bad frame or line cannot stop the rest.
  * KNOWN LIMITS (parked): the length bars are judged per 640 pixel square, so on photos over about 8,700
    pixels a faint long line can fall below the bar; overlapping squares can return one line as several
    pieces (harmless now: the covered part is subtracted).

HOW TO SEE WHEN IT FIRES. The engine prints one line per addition ("Second look: frame ... added a
line N px long at x ..., y ...") and "Step 1f" with the total. The timing table shows `neighbor.find`
(seconds, calls) and its counts: squares looked at, thin shapes seen, pieces returned, pieces added,
pieces skipped because the AI had already marked them. `--no-second-look` turns it off for A/B tests.
The standing tests are tests/test_neighbor_net.py.

TIMER AND COUNTS (modules/step_timer.py, explained in modules/step_guide.py): "neighbor.find" records
every call's seconds, and counts the squares looked at, the thin shapes seen, and the pieces
returned (the engine adds pieces added and pieces already marked). TIMERS ONLY OBSERVE; they never change what is found.
"""
import cv2
import numpy as np

from . import step_timer as _st

TILE = 640          # the detector's own square
STRIDE = 512        # step between squares (128 pixel overlap, like the detector)
SLACK = 3           # pixels the neighbours are widened by, so a star that moved a little cancels
# HOW LONG A LINE MUST BE is a fraction of the photo's long side, not a fixed pixel count, so the same
# rule works on a 4000 pixel photo and an 8000 pixel one. The fractions are the ones tuned on 5472 pixel
# photos (400 and 240 pixels). Only long lines count: this is a net for the big lines the AI missed, and
# a short bright shortcut let in horizon lights and ground dashes (tested 2026-12-21 on nine camera sets).
LONG_FRACTION = 400 / 5472.0   # a piece this long (diagonal of its box) counts at any brightness
MID_FRACTION = 240 / 5472.0    # a piece this long counts only if it is also bright enough
MID_LEVEL = 30                 # how bright (90th percentile of the difference) a mid length piece must be
MIN_LINE_PX = 100              # the bars never drop below this, so a tiny photo cannot get a tiny bar
JOIN_GAP = 20                  # a shorter or fainter shape this close to a piece that passed is part of the same line
BRIDGE_GAP = 120               # ...or this far from it, when it lies on the same straight line (below)
BRIDGE_ANGLE = 4.0             # degrees: how far the two directions may differ for a bridged join
BRIDGE_OFFSET = 10             # pixels: how far the shape may sit from the counted line's path
GAP_FILL_MIN_PX = 20            # ...but only a patch of at least this many pixels
GAP_FILL_PX = 15               # a gap this narrow (or narrower) between a line the second look added and the marking beside it is closed
THIN_AREA_PER_LENGTH = 34   # a thin shape has fewer than this many pixels per pixel of length
MAX_AREA = 30000    # anything bigger is a smear or a cloud, not a line


def _tile_starts(size, tile, stride):
    """Left or top edge of every square along one axis, plus one flush with the far edge."""
    starts = []
    x = 0
    while x + tile <= size:
        starts.append(x)
        x += stride
    if not starts or starts[-1] + tile < size:
        starts.append(max(size - tile, 0))
    return starts


def _as_gray8(img):
    """The brightest channel of an 8-bit picture: a coloured line (cyan, red) shows up whatever its colour."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (a >> 8).astype(np.uint8) if a.dtype == np.uint16 else np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[2] == 3 and a.flags["C_CONTIGUOUS"]:
        b, g, r = cv2.split(a)                 # same answer as a.max(axis=2), about 20 times faster
        return cv2.max(cv2.max(b, g), r)
    return a.max(axis=2)


def _geometry(shape_mask, ox, oy):
    """Centre, direction and ends of one thin shape: (cx, cy, dx, dy, t0, t1). dx and dy are a unit vector along the shape;
    t0 and t1 are where its nearest and farthest pixels sit along that direction, measured from the centre. None if it has
    too few points."""
    ys, xs = np.nonzero(shape_mask)
    if len(xs) < 5:
        return None
    if len(xs) > 600:
        keep = np.linspace(0, len(xs) - 1, 600).astype(int)
        xs, ys = xs[keep], ys[keep]
    pts = np.column_stack([xs + ox, ys + oy]).astype(np.float32)
    dx, dy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    t = (pts[:, 0] - cx) * dx + (pts[:, 1] - cy) * dy
    return float(cx), float(cy), float(dx), float(dy), float(t.min()), float(t.max())


def _on_same_line(a, b):
    """True when two shapes (geometry from _geometry) lie on one straight line with a gap of at most BRIDGE_GAP between
    their facing ends: same direction within BRIDGE_ANGLE, and each centre within BRIDGE_OFFSET of the other's path.
    The gap is measured between the ends of the actual pixels along the line, not between boxes."""
    if a is None or b is None:
        return False
    ax, ay, adx, ady, a0, a1 = a
    bx, by, bdx, bdy, b0, b1 = b
    if abs(adx * bdx + ady * bdy) < np.cos(np.radians(BRIDGE_ANGLE)):
        return False
    gx, gy = bx - ax, by - ay
    if abs(gx * ady - gy * adx) > BRIDGE_OFFSET or abs(gx * bdy - gy * bdx) > BRIDGE_OFFSET:
        return False
    along = gx * adx + gy * ady                      # b's centre along a's direction
    sign = 1.0 if (adx * bdx + ady * bdy) >= 0 else -1.0
    lo, hi = (along + b0, along + b1) if sign > 0 else (along - b1, along - b0)
    gap = max(a0 - hi, lo - a1, 0.0)
    return gap <= BRIDGE_GAP


def find_pieces(frame, prev_frame, next_frame, sky_mask=None):
    """Long thin shapes in `frame` that neither neighbour explains.

    frame, prev_frame, next_frame: full size pictures, 8 bit (H, W, 3) or (H, W). One neighbour may be
    None (the first or last frame of a run); with no neighbour at all nothing can be said and the answer
    is an empty list.
    sky_mask: optional (H, W) array, nonzero = sky. The difference is blanked outside it BEFORE shapes
    are measured, so a ground line cannot join a sky line.

    Returns a list of pieces, each (x0, y0, x1, y1, extent_px, level): the box of one shape, how long it
    is, and how bright it is.
    """
    neighbours = [n for n in (prev_frame, next_frame) if n is not None]
    if not neighbours:
        return []
    with _st.step("neighbor.find") as s:
        cur = _as_gray8(frame)
        ker = np.ones((SLACK, SLACK), np.uint8)
        diff = None
        for n in neighbours:
            g = _as_gray8(n)
            if g.shape != cur.shape:
                continue                                              # a neighbour of another size says nothing about this frame
            d = cv2.subtract(cur, cv2.dilate(g, ker))                 # brighter here than around the same spot there
            diff = d if diff is None else cv2.min(diff, d)            # and brighter than BOTH neighbours
        if diff is None:
            return []
        if sky_mask is not None:
            if np.asarray(sky_mask).shape[:2] != cur.shape:
                raise ValueError(f"sky mask is {np.asarray(sky_mask).shape[:2]} but the frame is {cur.shape}")
            diff = cv2.bitwise_and(diff, diff, mask=(np.asarray(sky_mask) > 0).astype(np.uint8))
        h, w = diff.shape
        long_bar = max(MIN_LINE_PX, LONG_FRACTION * max(h, w))
        mid_bar = max(MIN_LINE_PX, MID_FRACTION * max(h, w))
        pieces = []
        geo = {}           # centre and direction of each piece and held shape (for the straight-line join)
        held = []          # thin shapes too short or too faint to count alone: kept in case they continue a piece that counts
        for y in _tile_starts(h, TILE, STRIDE):
            for x in _tile_starts(w, TILE, STRIDE):
                s.count("squares_looked_at")
                t = cv2.GaussianBlur(diff[y:y + TILE, x:x + TILE], (0, 0), 1.5)
                if t.max() < 8:
                    continue                                          # nothing anywhere near bright enough
                if np.count_nonzero(t) * 2 < t.size:
                    mad = 1e-3                                        # most of the square is exactly zero: median and MAD are both 0 (same number, much cheaper)
                else:
                    mad = np.median(np.abs(t.astype(np.int16) - np.median(t))) * 1.4826 + 1e-3
                b = (t > max(6, 3.5 * mad)).astype(np.uint8)
                b = cv2.dilate(b, np.ones((5, 5), np.uint8))          # bridge small gaps so a wavy line stays one piece
                n_comp, lab, st, _ = cv2.connectedComponentsWithStats(b)
                for i in range(1, n_comp):
                    xx, yy, cw, ch, area = st[i]
                    extent = float(np.hypot(cw, ch))
                    if not (area / max(1.0, extent) < THIN_AREA_PER_LENGTH and area < MAX_AREA):
                        continue                                      # too fat: a star cluster or a smear
                    s.count("thin_shapes_seen")
                    if extent < MIN_LINE_PX:
                        continue                                      # too short to be part of anything worth adding
                    m = lab[yy:yy + ch, xx:xx + cw] == i
                    level = float(np.percentile(t[yy:yy + ch, xx:xx + cw][m], 90))
                    piece = (x + xx, y + yy, x + xx + cw, y + yy + ch, extent, level)
                    geo[piece] = _geometry(m, x + xx, y + yy)
                    if extent >= long_bar or (extent >= mid_bar and level >= MID_LEVEL):
                        pieces.append(piece)
                    else:
                        held.append(piece)
        # A line that crosses the edge between two squares is cut in two, and the cut-off part can be too
        # short or too faint to pass alone (Francesco frame 50, 2026-12-23: 505 px passed, the other 292 px
        # at level 25 did not, and it stayed in the picture as a 150 px stub). A held shape that touches a
        # piece that passed is the same line, so it counts too. Repeats so a chain of pieces all join.
        joined = 0
        grew = True
        while grew and held:
            grew = False
            for hp in held[:]:
                near = [q for q in pieces
                        if hp[0] <= q[2] + JOIN_GAP and hp[2] >= q[0] - JOIN_GAP
                        and hp[1] <= q[3] + JOIN_GAP and hp[3] >= q[1] - JOIN_GAP]
                bridged = None
                if not near:
                    # Not touching: it still joins when it lies on the same straight line as a counted piece, up to
                    # BRIDGE_GAP away (a very faint stretch with a gap in it: Francesco frame 5, 2026-12-23). Only the
                    # shape's own box is added (never a box spanning the gap, which pulled in unrelated lines in
                    # Codex's review), and it becomes an anchor itself so a second gap further on can be bridged too.
                    for q in pieces:
                        if _on_same_line(geo.get(hp), geo.get(q)):
                            bridged = q
                            break
                    if bridged is None:
                        continue
                    held.remove(hp)
                    pieces.append(hp)
                    joined += 1
                    grew = True
                    continue
                held.remove(hp)
                grew = True
                area_hp = max(1, (hp[2] - hp[0]) * (hp[3] - hp[1]))
                inside = any(min(hp[2], q[2]) > max(hp[0], q[0]) and min(hp[3], q[3]) > max(hp[1], q[1])
                             and (min(hp[2], q[2]) - max(hp[0], q[0])) * (min(hp[3], q[3]) - max(hp[1], q[1])) >= 0.8 * area_hp
                             for q in near)
                if not inside:                                        # not already inside the piece it touches (the overlap of two squares)
                    pieces.append(hp)
                    joined += 1
        s.count("pieces_returned", len(pieces))
        if joined:
            s.count("pieces_joined_to_a_counted_line", joined)
        return pieces


def piece_mask(frame, prev_frame, next_frame, piece, pad=6, sky_mask=None):
    """A tight mask of the bright pixels of one piece, for repair to clean.

    Returns (r0, c0, mask) where mask is a small uint8 array (255 on the line) whose top-left corner is
    row r0, column c0 of the frame, or None when nothing is left. Uses the same difference as
    find_pieces, measured only inside the piece's box (plus `pad`), keeps the pixels well above the
    noise, then widens them by a few pixels so repair covers the line's soft edge.

    Only the line itself is kept (fixed 2026-12-22 after a Codex review): the box can also hold a
    leftover star or a bit of ground, so every separate bright island in it is looked at and only the
    long ones, plus anything touching them (a gap in a faint line), survive. If `sky_mask` is given
    (nonzero = sky) the ground is blanked BEFORE the difference is widened and again AFTER, so the
    widening cannot leak ground into the mask.
    """
    x0, y0, x1, y1, extent, level = piece
    cur = _as_gray8(frame)
    h, w = cur.shape
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad + 1, w), min(y1 + pad + 1, h)
    ker = np.ones((SLACK, SLACK), np.uint8)
    sky = None
    if sky_mask is not None:
        sky = (np.asarray(sky_mask)[Y0:Y1, X0:X1] > 0).astype(np.uint8)
    diff = None
    for n in (prev_frame, next_frame):
        if n is None:
            continue
        g = _as_gray8(n)
        if g.shape != cur.shape:
            continue                                  # a neighbour of another size says nothing about this frame
        d = cv2.subtract(cur[Y0:Y1, X0:X1], cv2.dilate(g[Y0:Y1, X0:X1], ker))
        diff = d if diff is None else cv2.min(diff, d)
    if diff is None:
        return None
    if sky is not None:
        diff = cv2.bitwise_and(diff, diff, mask=sky)
    t = cv2.GaussianBlur(diff, (0, 0), 1.5)
    b = (t > max(6.0, 0.35 * level)).astype(np.uint8)
    b = cv2.dilate(b, np.ones((7, 7), np.uint8))
    if sky is not None:
        b = cv2.bitwise_and(b, sky)
    if not b.any():
        return None
    n_comp, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n_comp > 2:                                    # more than one island: keep the line, drop the strays
        seed_len = max(30.0, 0.15 * float(extent))
        seeds = np.zeros(n_comp, bool)
        for i in range(1, n_comp):
            seeds[i] = np.hypot(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= seed_len
        if seeds.any():
            near = cv2.dilate(seeds[lab].astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            keep = np.zeros(n_comp, bool)
            keep[np.unique(lab[near])] = True         # islands that touch the dilated seeds
            keep[0] = False
            b = keep[lab].astype(np.uint8)
    if not b.any():
        return None
    return Y0, X0, (b * 255).astype(np.uint8)


def uncovered_parts(piece, covered, min_len=None, margin=15):
    """The stretches of a piece's mask that nothing has marked yet.

    piece: the small mask from piece_mask (255 on the line). covered: a same-size array, nonzero where the
    cleaning mask already covers (the AI's outlines, or an earlier piece of the same line).
    The covered part is widened by `margin` pixels (the AI's outline is not as wide as ours, so its edges
    must not count as "new"), subtracted, and every leftover stretch at least `min_len` long (default
    MIN_LINE_PX) is returned as its own small mask, grown back to touch the covered part so no gap is left
    between the old outline and the new one. An empty list means the line is already marked.
    (Fixed 2026-12-22: a line the AI marked only in part used to be skipped whole, and the second piece of
    a long satellite was blocked by the first. Frame 54 of Francesco's set stopped at x 1158 of 1601.)
    """
    if min_len is None:
        min_len = MIN_LINE_PX
    k = np.ones((margin, margin), np.uint8)
    have = (np.asarray(covered) > 0).astype(np.uint8)
    left = ((np.asarray(piece) > 0) & ~(cv2.dilate(have, k) > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(left)
    parts = []
    for i in range(1, n):
        if np.hypot(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) < min_len:
            continue
        grow = cv2.dilate((lab == i).astype(np.uint8), np.ones((margin + 5, margin + 5), np.uint8)) > 0   # a little past the margin: the new stretch overlaps the old outline by a few pixels, no seam
        parts.append((((np.asarray(piece) > 0) & grow).astype(np.uint8)) * 255)
    return parts


def gap_fill_patches(added, covered, size=GAP_FILL_PX):
    """Small patches that close the narrow gaps between the lines the second look added to one frame and the
    marking already beside them (2026-12-23: Francesco frame 19 left 11 px of a satellite streak unmarked
    between two pieces of the same line; each piece's mask only reaches a few pixels past its own box and the
    line dips under the brightness cut in between).

    added: full-frame array, nonzero where the second look added marking on this frame.
    covered: full-frame array, nonzero wherever the frame is marked now (the AI's outlines and `added`).
    The marked area is closed with a square window `size` px wide, which fills any gap narrower than that, and
    only the new pixels within `size` px of `added` are kept, so nothing the AI marked is changed and nothing
    far from the second look's lines is painted. Returns a list of (row0, col0, patch) with patch a small
    uint8 array (255 on the pixels to add), one per separate patch; the list is empty when nothing needs closing.
    """
    add = (np.asarray(added) > 0)
    if not add.any():
        return []
    ys, xs = np.nonzero(add)
    h, w = add.shape
    r0, r1 = max(int(ys.min()) - size, 0), min(int(ys.max()) + size + 1, h)
    c0, c1 = max(int(xs.min()) - size, 0), min(int(xs.max()) + size + 1, w)
    marked = ((np.asarray(covered)[r0:r1, c0:c1] > 0) | add[r0:r1, c0:c1]).astype(np.uint8)
    closed = cv2.morphologyEx(marked, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))   # a SQUARE window: a round one only fills the middle of a slot
    near = cv2.dilate(add[r0:r1, c0:c1].astype(np.uint8), np.ones((2 * size + 1, 2 * size + 1), np.uint8)) > 0   # within `size` px of a line the second look added
    extra = ((closed > 0) & (marked == 0) & near).astype(np.uint8)
    if not extra.any():
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats(extra)
    patches = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < GAP_FILL_MIN_PX:
            continue                                   # a speck of a few pixels is not worth a mask or a log record
        x, y, bw, bh = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        patches.append((r0 + int(y), c0 + int(x), ((lab[y:y + bh, x:x + bw] == i).astype(np.uint8)) * 255))
    return patches
