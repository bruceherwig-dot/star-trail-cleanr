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
    (frames 50, 54, 55) and nothing else the model's masks do not cover. About 0.3 seconds a frame in
    the module at 5472 by 3648 (about 0.48 s with the mask work, around 12% of a clean). The sky mask
    matters: bushes and wavy painted lines on the ground gave false alarms on other sets.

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
    return a if a.ndim == 2 else a.max(axis=2)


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
            d = cv2.subtract(cur, cv2.dilate(_as_gray8(n), ker))      # brighter here than around the same spot there
            diff = d if diff is None else cv2.min(diff, d)            # and brighter than BOTH neighbours
        if sky_mask is not None:
            diff = cv2.bitwise_and(diff, diff, mask=(np.asarray(sky_mask) > 0).astype(np.uint8))
        h, w = diff.shape
        long_bar = max(MIN_LINE_PX, LONG_FRACTION * max(h, w))
        mid_bar = max(MIN_LINE_PX, MID_FRACTION * max(h, w))
        pieces = []
        for y in _tile_starts(h, TILE, STRIDE):
            for x in _tile_starts(w, TILE, STRIDE):
                s.count("squares_looked_at")
                t = cv2.GaussianBlur(diff[y:y + TILE, x:x + TILE], (0, 0), 1.5)
                if t.max() < 8:
                    continue                                          # nothing anywhere near bright enough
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
                    m = lab[yy:yy + ch, xx:xx + cw] == i
                    level = float(np.percentile(t[yy:yy + ch, xx:xx + cw][m], 90))
                    if extent >= long_bar or (extent >= mid_bar and level >= MID_LEVEL):
                        pieces.append((x + xx, y + yy, x + xx + cw, y + yy + ch, extent, level))
        s.count("pieces_returned", len(pieces))
        return pieces


def piece_mask(frame, prev_frame, next_frame, piece, pad=6):
    """A tight mask of the bright pixels of one piece, for repair to clean.

    Returns (r0, c0, mask) where mask is a small uint8 array (255 on the line) whose top-left corner is
    row r0, column c0 of the frame, or None when nothing is left. Uses the same difference as
    find_pieces, measured only inside the piece's box (plus `pad`), keeps the pixels well above the
    noise, then widens them by a few pixels so repair covers the line's soft edge.
    """
    x0, y0, x1, y1, _extent, level = piece
    cur = _as_gray8(frame)
    h, w = cur.shape
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad + 1, w), min(y1 + pad + 1, h)
    ker = np.ones((SLACK, SLACK), np.uint8)
    diff = None
    for n in (prev_frame, next_frame):
        if n is None:
            continue
        g = _as_gray8(n)
        d = cv2.subtract(cur[Y0:Y1, X0:X1], cv2.dilate(g[Y0:Y1, X0:X1], ker))
        diff = d if diff is None else cv2.min(diff, d)
    if diff is None:
        return None
    t = cv2.GaussianBlur(diff, (0, 0), 1.5)
    b = (t > max(6.0, 0.35 * level)).astype(np.uint8)
    b = cv2.dilate(b, np.ones((7, 7), np.uint8))
    if not b.any():
        return None
    return Y0, X0, (b * 255).astype(np.uint8)
