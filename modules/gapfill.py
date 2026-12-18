"""Gap Fill: close the gaps between the stars in a frame.

Between two shots the stars jump several pixels, so a star trail made of the shots is a
row of dots with gaps. Gap Fill tracks how the stars moved between a frame and its
neighbour, builds a few IN-BETWEEN versions of the frame (the frame moved part of the way
along that motion) and folds them into the frame, the brightest pixel winning. The frame
then shows each star as a short dash instead of a dot, and a stack of such frames is solid.

Asked for by Francesco Gerardi (2026-12-13), who stacks the cleaned photos in After Effects.
The cleaning engine calls fold_into_frame() on each cleaned frame just before it is
written (the "Gap Fill" box on the Main page, --gap-fill), so the star trail and video,
which are stacked from the frames as they land, come out filled with no extra pass.

The motion tracking here (flow_gray, pair_flow) is also what Smooth & Thicken uses to make
its in-between frames (make_share_clip.py imports it from here).

HOW EACH FRAME IS FOLDED. The motion comes from the ORIGINAL frames (a frame and the
next one; the last frame of a run uses the pair before it), which the engine has loaded
anyway. The in-between versions are made from the frame being written, so a trail that
was just repaired is not brought back. Only star light is folded in: a pixel of an
in-between version counts only when it stands clearly above the local sky, so the empty
sky is not lifted (folding whole frames also folds their grain, and the brightest of
several grains lifts the sky and leaves faint ghost patches).

HOW MANY IN-BETWEEN VERSIONS comes from the tracked motion of each pair (the 90th
percentile of the star steps, so the fast edges of the sky are covered too): stars move a
few pixels a frame near the pole and well over ten at the edge of a wide lens.
"""
import numpy as np
import cv2

from modules import step_timer

TARGET_PX = 1.5            # wanted spacing of the star dots after folding, in pixels
MAX_BETWEEN = 8            # most in-between versions folded into one frame
SKIP_BELOW = 1.5           # a star step at or below this already overlaps: nothing to fill
STAR_MAX_AREA = 250        # biggest bright blob (pixels, tracking picture) still counted as a star
SAMPLE_PAIRS = 20          # pairs measured before a run to fix its one star step
MIN_STAR_DOTS = 8          # fewest star-sized dots needed to measure the step
STRIP_ROWS = 512          # rows warped at a time, so a whole in-between frame never exists
BYTES_PER_PX = 70          # working memory per pixel of an 8-bit frame (motion field, frames, copy)
STAR_SIGMA = 3.0           # a folded-in pixel must stand this many grain-widths above the sky


def flow_gray(im):
    """8-bit picture the motion tracker works on: the frame softened a little, with
    faint stars lifted so they have an edge to follow. Only used to FIND motion."""
    if im.dtype == np.uint16:
        im = (im >> 8).astype(np.uint8)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2.5).astype(np.float32)
    # The lift below assumes a dark sky (up to about 32 on a 0-255 scale). On a
    # BRIGHT sky (Francesco Gerardi's frames, sky near 73, 2026-12-15) it turned the
    # whole sky white, every star vanished, the tracker found no motion at all
    # (measured 0.0 px where the stars really moved 6 px) and no in-between frames
    # were made. So the sky level is measured locally (a coarse blur, which the
    # sparse stars hardly move) and anything above 24 over it is taken off first. For
    # skies up to 32 the offset stays exactly 8, so a dark sky comes out as before.
    h, w = g.shape
    small = cv2.resize(g, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR)
    off = np.maximum(np.float32(8.0), sky - np.float32(24.0))
    return np.clip(255.0 * np.sqrt(np.clip(g - off, 0, None) / 60.0), 0, 255).astype(np.uint8)


def pair_flow(prev, cur):
    """(h, w, 2) float32: how far each pixel's content moved from `prev` to `cur`,
    tracked on the full-size frames (never a shrunken copy)."""
    return cv2.calcOpticalFlowFarneback(flow_gray(prev), flow_gray(cur), None,
                                        0.5, 4, 21, 5, 7, 1.5, 0)


def between_count(step_px):
    """In-between versions to fold into a frame, given the star step in pixels: enough
    to bring the spacing down to TARGET_PX, none when the stars already overlap,
    never more than MAX_BETWEEN."""
    if not step_px or step_px <= TARGET_PX:
        return 0
    n = int(np.ceil(float(step_px) / TARGET_PX)) - 1
    return int(min(max(n, 0), MAX_BETWEEN))


def pair_step_px(flow, nxt, ground=None):
    """(step, magnitude): the 90th percentile of how far the stars moved in this pair
    of frames, and the per-pixel motion size. `step` is None when too few stars could
    be followed to say. Only star-sized bright dots count (STAR_MAX_AREA pixels or less in
    the tracking picture): a big bright thing that moves on its own, such as a lit flag
    flapping on a pole (lighthouse set, 2026-12-16: it made the step read 6 to 47 pixels
    where the stars moved under 1), must not set how the stars are folded."""
    mag = np.hypot(flow[..., 0], flow[..., 1])
    t = flow_gray(nxt)
    h, w = t.shape
    # On a bright sky (sky near 73) the whole tracking picture is above 90, so a star
    # must also stand clearly above the LOCAL sky, or the sky is one giant "blob".
    small = cv2.resize(t.astype(np.float32), (max(1, w // 16), max(1, h // 16)),
                       interpolation=cv2.INTER_AREA)
    sky = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR)
    bright = ((t >= 90) & (t.astype(np.float32) > sky + 40.0)).astype(np.uint8)
    if ground is not None and getattr(ground, "shape", None) == bright.shape:
        # Only the SKY is looked at (Bruce, 2026-12-18, Jackson set): a car's tail light or
        # a flashlight in the painted foreground is a star-sized bright dot that moves on its
        # own, and counting it inflated the star step and drew wobbly extra copies.
        bright[ground] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    # One value per star-sized dot (its average motion), then the 90th percentile over
    # the dots, so a flapping flag's many small fringe bits cannot outvote the stars.
    area = stats[:, cv2.CC_STAT_AREA]
    mag_sum = np.bincount(labels.ravel(), weights=mag.ravel(), minlength=n)
    dots = np.nonzero((area <= STAR_MAX_AREA) & (np.arange(n) > 0))[0]
    per_dot = mag_sum[dots] / area[dots]
    per_dot = per_dot[per_dot > 0.5]
    if per_dot.size < MIN_STAR_DOTS:
        return None, mag
    return float(np.percentile(per_dot, 90)), mag


def sample_step(n_frames, load, pairs=SAMPLE_PAIRS, ground=None):
    """One star step for a whole run: the median of the step measured on `pairs` frame
    pairs spread evenly from the 5% to the 95% point of the run. `load(i)` returns frame
    i (or None). None when too few pairs could be measured. Done once, before any frame
    is filled, so every frame gets the same in-between count."""
    if n_frames < 3:
        return None
    picks = sorted({int(round(f)) for f in np.linspace(0.05 * (n_frames - 2),
                                                       0.95 * (n_frames - 2), pairs)})
    steps = []
    for i in picks:
        a, b = load(i), load(i + 1)
        if a is None or b is None or a.shape != b.shape:
            continue
        step, _ = pair_step_px(pair_flow(a, b), b, ground)
        if step is not None:
            steps.append(step)
    return float(np.median(steps)) if len(steps) >= 3 else None


def star_gate(im):
    """(sky, limit) for `im`: the local sky level as a full-size float32 map on a
    0-255 scale (a coarse blur, which the sparse stars hardly move), and how far above
    it a pixel must stand to count as star light (the frame's own grain, measured, times
    STAR_SIGMA; never under 3 levels)."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if im.dtype == np.uint16:
        g *= np.float32(1.0 / 257.0)
    h, w = g.shape
    small = cv2.resize(g, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR)
    grain = (g - cv2.GaussianBlur(g, (0, 0), 1.5))[::4, ::4]
    sigma = 1.4826 * float(np.median(np.abs(grain - np.median(grain))))
    return sky, max(3.0, STAR_SIGMA * sigma)


def fold_between(cur, flow, mag, count, cap, ground=None):
    """`cur` with `count` in-between versions folded in (brightest pixel wins). The
    in-between versions are `cur` moved q/(count+1) of the way along `flow`, built a
    strip of rows at a time. A motion bigger than `cap` pixels (not a star, or a
    failed track) is shortened to it so it cannot smear. `ground` (True = ground) is
    put back from `cur`, so a painted foreground stays exactly as it was. Only star
    light is folded in (see the module note); the empty sky stays the frame's own,
    apart from a sparse scatter of grain peaks (its mean moves by about 0.3 of 255)."""
    out = cur.copy()
    if count <= 0:
        return out
    if cap > 0 and float(mag.max()) > cap:
        flow = flow * np.minimum(1.0, cap / np.maximum(mag, 1e-6)).astype(np.float32)[..., None]
    h, w = cur.shape[:2]
    sky, limit = star_gate(cur)
    scale = np.float32(1.0 / 257.0) if cur.dtype == np.uint16 else np.float32(1.0)
    xs = np.arange(w, dtype=np.float32)
    box = np.ones((3, 3), np.uint8)
    for q in range(1, count + 1):
        t = q / float(count + 1)
        for y0 in range(0, h, STRIP_ROWS):
            y1 = min(h, y0 + STRIP_ROWS)
            mx = xs[None, :] - np.float32(t) * flow[y0:y1, :, 0]
            my = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(t) * flow[y0:y1, :, 1]
            warped = cv2.remap(cur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            gw = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32) * scale
            star = cv2.dilate(((gw - sky[y0:y1]) > limit).astype(np.uint8), box) > 0
            warped[~star] = 0
            np.maximum(out[y0:y1], warped, out=out[y0:y1])
    if ground is not None:
        out[ground] = cur[ground]
    return out


def memory_needed(h, w, dtype):
    """Rough bytes of working memory to gap-fill one h-by-w frame."""
    return float(h) * float(w) * BYTES_PER_PX * (2.0 if dtype == np.uint16 else 1.0)


class GapFiller:
    """Folds the in-between steps into frames as the engine writes them.

    `fill(frame, ref_a, ref_b, ground)` returns `frame` with the gaps closed, where
    `ref_a`, `ref_b` are two consecutive ORIGINAL frames to track the star motion
    between (the frame and the next one; for the last frame of a run, the one before
    and the frame itself, so the motion is carried forward). It never raises: if
    anything goes wrong the frame is returned as it came, and `notes` says why, so a
    gap-fill problem can never stop a cleaning run or lose a frame.

    It remembers the last pair's step so a frame whose stars cannot be measured (too
    few found) is filled like its neighbour, not skipped."""

    def __init__(self, available_bytes=None, locked_step=None):
        self.available = available_bytes      # callable returning free bytes, or None
        # `locked_step`: one star step for the WHOLE run (see sample_step), so every frame
        # gets the same number of in-between copies and one odd pair (a plane trail, a
        # flapping flag) cannot change a single frame. None = measure each pair itself.
        self.locked_step = locked_step
        self.last_count = 0
        self.last_cap = 12.0
        self.notes = []                       # plain-English reasons a frame was left as it was
        self.filled = 0
        self.skipped = 0
        self.between_total = 0

    def _skip(self, why):
        self.skipped += 1
        step_timer.count("gapfill.fold", "skipped")
        if why not in self.notes:
            self.notes.append(why)

    def fill(self, frame, ref_a, ref_b, ground=None):
        try:
            if ref_a is None or ref_b is None or ref_a.shape != ref_b.shape \
                    or frame.shape[:2] != ref_a.shape[:2]:
                self._skip("a neighbouring frame was missing or a different size")
                return frame
            if self.available is not None:
                avail = self.available()
                need = memory_needed(frame.shape[0], frame.shape[1], frame.dtype)
                if avail is not None and need > 0.9 * avail:
                    self._skip(f"not enough free memory (needs about {need / 1e9:.1f} GB free)")
                    return frame
            with step_timer.step("gapfill.flow"):
                flow = pair_flow(ref_a, ref_b)
                step, mag = pair_step_px(flow, ref_b, ground)
            if self.locked_step is not None:
                step = self.locked_step
            if step is None:
                count, cap = self.last_count, self.last_cap
                step_timer.count("gapfill.flow", "step_not_measured")
            else:
                count, cap = between_count(step), max(12.0, 2.5 * step)
                self.last_count, self.last_cap = count, cap
            if count <= 0:
                step_timer.count("gapfill.fold", "stars_already_overlap")
                return frame
            with step_timer.step("gapfill.fold"):
                out = fold_between(frame, flow, mag, count, cap, ground)
            self.filled += 1
            self.between_total += count
            return out
        except Exception as e:      # never let gap filling stop a run
            self._skip(f"{type(e).__name__}: {e}")
            return frame
