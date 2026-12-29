"""TURBO's rule for faint red trails that are too short or too weak in any one photo.

A plane's red light can leave only a short, faint piece in each photo. Three pieces in three
photos in a row, each carrying on from the last along one straight line, are a trail. Once
there are three, the next one is predicted (same line, the length following the trend: big,
medium, small, smaller) and looked for there, and only there, at a much lower bar; the same
backwards. A red or orange star also chains end to end, so a line that travels the way the
stars do, at their pace, is left alone.
"""
import cv2
import numpy as np

LEVEL = 4       # how much redder than the neighbouring photos a piece must be, at least
MINLEN = 8      # shortest piece, pixels
GAP = 25        # longest jump from one piece to the next, pixels
ANGLE = 8       # most a piece may turn from the one before, degrees (twice this for short ones)
PHOTOS = 3      # photos in a row before it counts as a trail
MOTION_HALF = 384   # half the square the star movement is measured in (fast_preview.star_motion)


def red_light(frame, before, after, ground, new=None):
    """How much redder `frame` is than either neighbour (colour frames), ground left out.
    `new` is the light in neither neighbour, where the caller has already worked it out."""
    if new is None:
        new = cv2.subtract(frame, cv2.max(before, after))
    blue, green, red = cv2.split(new)
    out = cv2.subtract(red, cv2.max(blue, green))
    if ground is not None:
        cv2.subtract(out, ground, out)
    return out


def pieces(red, ground):
    """The short straight red pieces that are in this photo and in neither neighbour. `red` is
    red_light() of the whole photo, ground included."""
    # The level is judged from the whole photo, ground included: judged from the sky alone it
    # came out so low on a grainy night that the whole photo was given up as noise.
    level = max(LEVEL, int(2 * np.percentile(red[::7, ::7], 99.5)))
    spot = cv2.compare(red, level, cv2.CMP_GE)
    if ground is not None:
        cv2.subtract(spot, ground, spot)
    spot = cv2.morphologyEx(spot, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(spot)
    out = []
    if n > 5000:        # a whole noisy picture, not pieces of a trail
        return out
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) < MINLEN * .7 or area < 10:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        points = np.stack([xs + x, ys + y], 1).astype(float)
        middle = points.mean(0)
        rel = points - middle
        u = np.linalg.svd(rel, full_matrices=False)[2][0]
        along, across = rel @ u, rel @ np.array([-u[1], u[0]])
        length = np.ptp(along)
        if length < MINLEN or across.std() > 1.8 or length < 2.5 * (np.abs(across).max() + 1):
            continue
        out.append((middle + along.min() * u, middle + along.max() * u))
    return out


def _follows(p, q, way):
    """Piece q (next photo) carries on past one end of p, in the same straight line, the same
    way the chain has been travelling (`way`, or None at its start)."""
    up = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    uq = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
    turn = ANGLE if np.linalg.norm(q[1] - q[0]) > GAP else 2 * ANGLE
    if abs(up @ uq) < np.cos(np.radians(turn)):
        return False
    step = (q[0] + q[1]) / 2 - (p[0] + p[1]) / 2
    u = up if step @ up > 0 else -up
    if way is not None and step @ way <= 0:
        return False
    if abs(step @ np.array([-u[1], u[0]])) > 4:
        return False
    lead = max(p[0] @ u, p[1] @ u)
    back, front = sorted((q[0] @ u, q[1] @ u))
    return -6 <= back - lead <= GAP and front - lead >= 4


def chains(found):
    """`found[i]` holds the pieces of photo i. Returns lines through PHOTOS or more photos in
    a row, each a list of (photo, end, other end). A piece is used once."""
    length = [[1] * len(ps) for ps in found]
    before = [[None] * len(ps) for ps in found]
    for i in range(1, len(found)):
        for k, q in enumerate(found[i]):
            for j, p in enumerate(found[i - 1]):
                if length[i - 1][j] + 1 <= length[i][k]:
                    continue
                h = before[i - 1][j]
                way = None if h is None else (p[0] + p[1]) / 2 - (found[i - 2][h][0] + found[i - 2][h][1]) / 2
                if _follows(p, q, way):
                    length[i][k], before[i][k] = length[i - 1][j] + 1, j
    used = set()
    out = []
    for i in range(len(found) - 1, -1, -1):
        for k in range(len(found[i])):
            if length[i][k] >= PHOTOS and (i, k) not in used:
                chain, a, b = [], i, k
                while b is not None:
                    chain.append((a, b))
                    a, b = a - 1, before[a][b]
                used.update(chain)
                out.append([(a, *found[a][b]) for a, b in chain[::-1]])
    return out


def goes_with_the_stars(chain, grey, n, star_motion):
    """An orange star travels the same way, at the same pace, as the stars around it."""
    mids = [(e0 + e1) / 2 for _, e0, e1 in chain]
    step = (mids[-1] - mids[0]) / (chain[-1][0] - chain[0][0])
    moves = []
    for (i, _, _), m in zip(chain, mids):
        if 0 < i < n - 1:
            a, z = grey(i - 1), grey(i + 1)
            # Only the square star_motion() looks at is worked on, not the whole photo.
            y0 = max(0, min(int(m[1]) - MOTION_HALF, a.shape[0] - 2 * MOTION_HALF))
            x0 = max(0, min(int(m[0]) - MOTION_HALF, a.shape[1] - 2 * MOTION_HALF))
            a = a[y0:y0 + 2 * MOTION_HALF, x0:x0 + 2 * MOTION_HALF]
            z = z[y0:y0 + 2 * MOTION_HALF, x0:x0 + 2 * MOTION_HALF]
            # Ground and hot pixels did not move: taken out, each way, before measuring.
            moves.append(star_motion(cv2.subtract(a, z), cv2.subtract(z, a),
                                     int(m[0]) - x0, int(m[1]) - y0) / 2)
    if not moves:
        return False
    d = np.median(moves, axis=0)
    a, b = np.linalg.norm(step), np.linalg.norm(d)
    if b < 1.5:                         # too little movement to judge (next to the pole)
        return False
    return abs(step @ d) / (a * b) > np.cos(np.radians(12)) and .5 < a / b < 2


def predict(chain, n, red):
    """The pieces just past both ends of `chain`: same line, about as long as the trend says,
    looked for at a much lower bar. `red(i)` is red_light() for photo i."""
    mids = [(e0 + e1) / 2 for _, e0, e1 in chain]
    u = mids[-1] - mids[0]
    u = u / np.linalg.norm(u)
    lengths = [abs((e1 - e0) @ u) for _, e0, e1 in chain]
    found = []
    for step in (1, -1):                # forwards in time, then backwards
        way = u * step
        order = list(range(len(chain)))[::step]
        ratio = np.clip((lengths[order[-1]] / max(lengths[order[0]], 1)) ** (1 / (len(chain) - 1)), .6, 1.4)
        i, e0, e1 = chain[order[-1]]
        tip = e0 if e0 @ way > e1 @ way else e1
        length, misses = lengths[order[-1]], 0
        while misses < 2:
            i += step
            length *= ratio
            if not 0 <= i < n or length < 4:
                break
            s = np.arange(-6, min(length * 1.4, 200) + GAP / 2, 1.0)
            light = red(i)

            def strip(off):
                points = (tip + s[:, None] * way + off * np.array([-way[1], way[0]])).astype(np.float32)
                return cv2.remap(light, points[:, 0][None], points[:, 1][None], cv2.INTER_LINEAR)[0].astype(float)
            centre = np.max([strip(o) for o in (-2, -1, 0, 1, 2)], axis=0)
            sides = np.max([strip(o) for o in (-8, -6, 6, 8)], axis=0)
            lit = np.flatnonzero(centre - sides >= 2)
            runs = np.split(lit, np.flatnonzero(np.diff(lit) > 5) + 1) if len(lit) else []
            runs = [r for r in runs if len(r) >= 4 and len(r) >= .5 * (r[-1] - r[0] + 1) and s[r[0]] <= GAP]
            if not runs:
                misses += 1
                tip = tip + way * length
                continue
            run = max(runs, key=len)
            found.append((i, tip + s[run[0]] * way, tip + s[run[-1]] * way))
            tip = tip + s[run[-1]] * way
            length, misses = max(length if misses else len(run), 4), 0
    return found


def with_gaps(chain, more):
    """Every line to remove, as {photo: [(end, end), ...]}: the pieces found, the predicted ones,
    and the small gap between each pair of neighbours (taken from both their photos)."""
    way = (chain[-1][1] + chain[-1][2]) / 2 - (chain[0][1] + chain[0][2]) / 2
    ordered = sorted(chain + more, key=lambda t: t[0])
    out = {}
    for i, p0, p1 in ordered:
        out.setdefault(i, []).append((p0, p1))
    for (i, p0, p1), (j, q0, q1) in zip(ordered, ordered[1:]):
        lead = max((p0, p1), key=lambda e: e @ way)
        back = min((q0, q1), key=lambda e: e @ way)
        if (back - lead) @ way > 0 and np.linalg.norm(back - lead) <= GAP:
            out.setdefault(i, []).append((lead, back))
            out.setdefault(j, []).append((lead, back))
    return out
