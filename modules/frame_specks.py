"""Remove sky hot pixels and colored specks from every photo, before Gap Fill.

Plain English: a stuck sensor pixel sits on the same spot in every photo while the
stars drift past it. Gap Fill follows the stars, so it drags a stuck pixel along
with them and turns it into a short dash (measured: specks still bright in the
finished star trail went from 14 to 29). Taking the specks out of each photo first
avoids that.

HOW: a pixel that stands well above the median of its own 7x7 neighbourhood, judged
against that photo's noise, in 80% of the batch's photos, at the very same spot, is a
sensor defect: a star passes through any pixel once. (The first version used the stack-based
finder the Star Trail tab uses, sky_dots.find_speck_map; on a bright sky it caught 48 of 167
real stuck pixels, because it picks its candidates from the finished stack with fixed brightness
cutoffs. This test caught 167 of 167.) Shapes too big for a defect, the ground, and spots where
a star would barely move are left alone. Every marked pixel is then replaced in every photo.

WHY THE FILL COPIES REAL SKY (the August 2026 lesson, see sky_dots.py): filling a speck
with a smooth sky value leaves a spot that has no grain, and the lighten-max stack
turns it into a hole darker than the sky around it (the maximum of many noisy samples is
higher than one smooth one). So each speck pixel is replaced by a real pixel copied from
the sky 3 to 6 pixels away, a different one in every photo, which keeps the grain. A
donor that is brighter than the sky around it (a star) is not used, so the fill cannot
duplicate a star. Measured on 21 frames: no dark holes, and 3 of 89 specks left bright.

It never raises. Any problem leaves the photos exactly as they were and says why in
`notes`.
"""
import contextlib
import io

import cv2
import numpy as np

from modules import step_timer

MIN_FRAMES = 5          # persistence over fewer photos is not evidence of anything
DONORS = 12             # candidate donor pixels kept per speck pixel
RING_LO, RING_HI = 3, 6  # donors come from this far (Chebyshev) from the speck pixel
MAX_SPECK_PIXELS = 60000   # more than this is not specks, it is something else
PERSIST_FRACTION = 0.8     # a stuck pixel stands out in this share of the batch's photos
MIN_EXCESS = 14            # levels (0-255) above the 7x7 median; weaker is not visible in a stack
NOISE_SIGMAS = 4.5         # and at least this many of the photo's own noise
MAX_GROWN_AREA = 150       # a speck grown by 2 px that is still bigger than this is not a speck
SEQ_SAMPLE = 30            # photos spread across the whole run for the run-wide map
MIN_SEQ_FRAMES = 12        # fewer photos than this in the run (or readable) is not enough
PCT = 60                   # which share of the ring 3-4 px out is used for the halo test (50 = the median)
GLOW_MIN = 8.0             # the ring 3-4 px out (its upper quarter) must be this many levels above the sky 7-9 px out to count as a halo
GLOW_FRACTION = 0.5        # and above this share of the spot's own height over the sky
MIN_STAR_TRAVEL_PX = 3.0   # a star would move at least this far over the batch, else abstain


def _add_hits(hits, frame, mean_sum=None):
    """Count, for every pixel, one more photo in which it stands out from its own surroundings
    (more than MIN_EXCESS levels, and more than NOISE_SIGMAS of this photo's noise, above the
    median of its 7x7 neighbourhood)."""
    g = frame.max(axis=2) if frame.ndim == 3 else frame
    ex = g.astype(np.int16) - cv2.medianBlur(g, 7).astype(np.int16)
    # this photo's own noise: robust spread of the excess over a thin sample of rows
    samp = ex[::8, ::8].ravel()
    sigma = 1.4826 * float(np.median(np.abs(samp - np.median(samp))))
    hits += (ex > max(MIN_EXCESS, NOISE_SIGMAS * sigma)).astype(np.uint8)
    if mean_sum is not None:
        mean_sum += g


def _drop_glowing(keep, lab, cen, mean_img, raw_area):
    """Clear `keep` for every spot that has a glow around it in the average photo.

    A stuck pixel is a sharp dot on ordinary sky. A star that barely moves (near the pole, or
    simply a slow sky) is a core with a halo: the pixels 2 to 4 px out are well above the sky
    6 to 8 px out. Averaging the photos blurs away every star that moved, so what is left
    glowing is a star that stayed. Returns how many were dropped."""
    h, w = mean_img.shape
    dropped = 0
    for i in np.nonzero(keep)[0]:
        cx, cy = int(round(cen[i, 0])), int(round(cen[i, 1]))
        y0, y1, x0, x1 = max(0, cy - 10), min(h, cy + 11), max(0, cx - 10), min(w, cx + 11)
        crop = mean_img[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
        core = float(crop[d <= 1].max())
        outer = float(np.median(crop[(d >= 7) & (d <= 9)]))
        inner = float(np.percentile(crop[(d >= 3) & (d <= 4)], PCT))
        if core - outer <= 0:
            continue
        if inner - outer > max(GLOW_MIN, GLOW_FRACTION * (core - outer)):
            keep[i] = False
            dropped += 1
    return dropped


def _speck_map_from_hits(hits, need, fg_mask, notes, read_motion_frame, span, mean_img=None):
    """Turn the per-pixel counts into the final speck map (bool), applying every guard.

    `read_motion_frame(i)` returns photo i of the run, and `span` is how many photos apart
    the first and last photo that were counted are (a star moves step x span over them)."""
    from modules import sky_dots
    h, w = hits.shape
    core = (hits >= need).astype(np.uint8)
    if not core.any():
        notes.append("no stuck pixels stand out")
        return None
    # Shapes are judged on the core grown by 2 px, so the fragments around the edge of a big
    # bright object (a star, scenery) join into ONE big shape instead of passing as small ones.
    grown = cv2.dilate(core, np.ones((5, 5), np.uint8))
    nlab, lab_g, st_g, _ = cv2.connectedComponentsWithStats(grown, 8)
    lab = np.where(core > 0, lab_g, 0)
    raw_area = np.bincount(lab.ravel(), minlength=nlab)
    keep = np.zeros(nlab, bool)
    big = 0
    for i in range(1, nlab):
        if raw_area[i] == 0:
            continue
        if raw_area[i] > sky_dots.MAX_DEFECT_AREA or st_g[i, cv2.CC_STAT_AREA] > MAX_GROWN_AREA:
            big += 1
        else:
            keep[i] = True
    if big:
        notes.append(f"{big} shapes too big for a stuck pixel were left alone")
    ys_, xs_ = np.nonzero(lab)
    ids_ = lab[ys_, xs_]
    cen = np.zeros((nlab, 2))
    cen[:, 0] = np.bincount(ids_, weights=xs_, minlength=nlab) / np.maximum(raw_area, 1)
    cen[:, 1] = np.bincount(ids_, weights=ys_, minlength=nlab) / np.maximum(raw_area, 1)
    if mean_img is not None:
        dropped = _drop_glowing(keep, lab, cen, mean_img, raw_area)
        if dropped:
            notes.append(f"{dropped} spots with a star-like glow around them were left alone")
    # sky motion: protect anything a star could still be sitting on after the whole span
    motion = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            motion = sky_dots._sky_motion(list(range(read_motion_frame.count)),
                                          read_motion_frame, (h, w))
    except Exception:
        motion = None
    if motion is not None and span > 0:
        idx = np.nonzero(keep)[0]
        pts = np.column_stack([cen[idx, 0], cen[idx, 1], np.ones(len(idx))])
        q = pts @ motion
        travelled = np.hypot(q[:, 0] - pts[:, 0], q[:, 1] - pts[:, 1]) * span
        slow = idx[travelled < MIN_STAR_TRAVEL_PX]
        if len(slow):
            keep[slow] = False
            notes.append(f"{len(slow)} spots where a star would barely move were left alone")
    speck = keep[lab] & (core > 0)
    if fg_mask is not None and fg_mask.shape[:2] == (h, w):
        speck &= (fg_mask <= 127)
    if not speck.any():
        notes.append("no specks left after the safety checks")
        return None
    speck_u8 = speck.astype(np.uint8) * 255
    if fg_mask is None:
        speck_u8 = sky_dots._foreground_guard(speck_u8, None, h, w)
    # grow by one pixel so the demosaic fringe goes with the speck, as the stack finder does
    speck_u8 = cv2.dilate(speck_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if fg_mask is not None and fg_mask.shape[:2] == (h, w):
        speck_u8[fg_mask > 127] = 0
    return speck_u8 > 0


class _Reader:
    """A photo reader that also says how many photos there are (what _sky_motion asks for)."""

    def __init__(self, fn, count):
        self.fn = fn
        self.count = count

    def __call__(self, i):
        return self.fn(i)


def find_persistent_specks(frames8, fg_mask=None, notes=None):
    """The specks in this batch of photos, as a boolean map (or None when there is nothing
    to remove or it is not safe).

    A stuck pixel is a property of the sensor: it stands above the sky right around it in
    nearly every photo of the batch, at the very same pixel. A star passes through any
    pixel once, so it cannot. So: for every photo, how far each pixel stands above the median
    of its 7x7 neighbourhood, judged against that photo's own noise; keep the pixels that
    clear the bar in 80% of the batch. Measured on a bright-sky set (2026-12-16) this found
    167 of 167 real stuck pixels where the stack-based finder in sky_dots.py found 48:
    that one picks its candidates from the finished stack with fixed brightness cutoffs
    (32 and 90), and on a bright sky the whole stack is above them, so nothing stands out.

    Guards, because removing nothing beats removing the wrong thing:
      - a shape bigger than a sensor defect (MAX_DEFECT_AREA) is a star or scenery: left alone;
      - the ground (foreground mask) is left to the ground step;
      - a spot where the sky's measured motion over the batch is under 3 px could be a
        star that barely moves (near the pole): left alone;
      - specks that clump into a solid shape mean scenery: nothing is touched.
    A batch is only 20 photos, so on a slow sky (stars moving a fraction of a pixel a photo)
    most spots are ambiguous; build_sequence_map below looks across the whole night instead.
    """
    notes = notes if notes is not None else []
    n = len(frames8)
    h, w = frames8[0].shape[:2]
    need = max(4, int(np.ceil(PERSIST_FRACTION * n)))
    hits = np.zeros((h, w), np.uint8)
    msum = np.zeros((h, w), np.float32)
    for f in frames8:
        _add_hits(hits, f, msum)
    reader = _Reader(lambda i: frames8[i], n if n >= 3 else 0)
    return _speck_map_from_hits(hits, need, fg_mask, notes, reader, n - 1, msum / n)


def build_sequence_map(read_frame8, n_total, fg_mask=None, notes=None, k=SEQ_SAMPLE):
    """The specks that stand out in nearly every one of ~30 photos spread across the WHOLE run.

    Same test as the batch finder, but over a span of hours instead of minutes: a star has
    moved hundreds of pixels by then, so even on a slow sky (0.1 px a photo) a stuck pixel is
    unmistakable, and a barely-moving pole star is the only thing left to protect. Built once
    per run (the engine saves it next to the hot-pixel map) so every batch agrees, which also
    avoids the speck set changing from batch to batch.

    `read_frame8(i)` returns photo i of the run as 8-bit (or None for an unreadable one).
    Returns (bool map or None). Never raises."""
    notes = notes if notes is not None else []
    try:
        if n_total < MIN_SEQ_FRAMES:
            notes.append(f"only {n_total} photos in the run; the batch test alone is used")
            return None
        idx = np.unique(np.linspace(0, n_total - 1, min(k, n_total)).round().astype(int))
        hits = None
        msum = None
        used = []
        for i in idx.tolist():
            f = read_frame8(i)
            if f is None:
                continue
            if hits is None:
                hits = np.zeros(f.shape[:2], np.uint8)
                msum = np.zeros(f.shape[:2], np.float32)
            elif f.shape[:2] != hits.shape:
                continue
            _add_hits(hits, f, msum)
            used.append(i)
        if hits is None or len(used) < MIN_SEQ_FRAMES:
            notes.append("too few photos could be read for a whole-run check")
            return None
        need = int(np.ceil(PERSIST_FRACTION * len(used)))
        reader = _Reader(read_frame8, n_total)
        return _speck_map_from_hits(hits, need, fg_mask, notes, reader, used[-1] - used[0],
                                    msum / len(used))
    except Exception as e:
        notes.append(f"whole-run check stopped ({type(e).__name__})")
        return None


def _donor_table(speck, seed=1234):
    """For every speck pixel, DONORS offsets whose target is real sky: inside the
    picture, 3 to 6 px away, and not itself a speck. Returns (ys, xs, dy, dx) with
    dy, dx shaped (N, DONORS); pixels with no usable donor are left out."""
    h, w = speck.shape
    ys, xs = np.nonzero(speck)
    rng = np.random.default_rng(seed)
    offs = [(dy, dx) for dy in range(-RING_HI, RING_HI + 1)
            for dx in range(-RING_HI, RING_HI + 1)
            if max(abs(dy), abs(dx)) >= RING_LO]
    offs = np.array(offs, np.int32)
    keep_y, keep_x, out = [], [], []
    for y, x in zip(ys.tolist(), xs.tolist()):
        ty = y + offs[:, 0]
        tx = x + offs[:, 1]
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
        ok[ok] = ~speck[ty[ok], tx[ok]]
        good = offs[ok]
        if len(good) == 0:
            continue
        pick = good[rng.permutation(len(good))[:DONORS]]
        if len(pick) < DONORS:                      # pad by repeating, keeps the table square
            pick = np.resize(pick, (DONORS, 2))
        keep_y.append(y)
        keep_x.append(x)
        out.append(pick)
    if not out:
        return None
    d = np.stack(out)
    return (np.array(keep_y), np.array(keep_x), d[:, :, 0], d[:, :, 1])


class SpeckFixer:
    """find() once per batch on the 8-bit frames, then apply() to every photo."""

    def __init__(self):
        self.notes = []
        self.table = None
        self.pixels = 0
        self.specks = 0
        self._rng = np.random.default_rng(99)

    @property
    def ready(self):
        return self.table is not None

    def find(self, frames8, fg_mask=None, run_map=None):
        """Look for specks in these photos. True when there is something to remove.

        `run_map` is the whole-run map (build_sequence_map), added to what this batch shows."""
        self.table = None
        try:
            n = len(frames8)
            if n < MIN_FRAMES:
                self.notes.append(f"only {n} photos in this batch, too few to tell specks from stars")
                return False
            h, w = frames8[0].shape[:2]
            if any(f.shape[:2] != (h, w) for f in frames8):
                self.notes.append("photos differ in size")
                return False
            if fg_mask is not None and fg_mask.shape[:2] != (h, w):
                fg_mask = None
            with step_timer.step("frame_specks.find"):
                speck = find_persistent_specks(frames8, fg_mask, self.notes)
            if run_map is not None and run_map.shape[:2] == (h, w):
                speck = run_map.copy() if speck is None else (speck | run_map)
            if speck is None:
                return False
            self.pixels = int(speck.sum())
            if self.pixels == 0:
                self.notes.append("no specks found")
                return False
            if self.pixels > MAX_SPECK_PIXELS:
                self.notes.append(f"{self.pixels:,} marked pixels is too many to be specks; left alone")
                return False
            self.specks = int(cv2.connectedComponents(speck.astype(np.uint8), connectivity=8)[0] - 1)
            self.table = _donor_table(speck)
            if self.table is None:
                self.notes.append("no clean sky next to the specks to copy from")
                return False
            step_timer.count("frame_specks.find", "speck_pixels", self.pixels)
            return True
        except Exception as e:          # includes SkyDotsBail: never block a run
            try:
                from modules.sky_dots import SkyDotsBail
                if isinstance(e, SkyDotsBail):
                    self.notes.append("the specks clumped like scenery; left alone")
                    return False
            except Exception:
                pass
            self.notes.append(f"speck finder stopped ({type(e).__name__}); photos left as they were")
            return False

    def apply(self, frame):
        """Replace the marked pixels in `frame` (in place) and return it."""
        if self.table is None or frame is None:
            return frame
        try:
            ys, xs, dy, dx = self.table
            h, w = frame.shape[:2]
            n = len(ys)
            if frame.ndim == 2:
                view = frame[:, :, None]
            else:
                view = frame
            cy = np.clip(ys[:, None] + dy, 0, h - 1)
            cx = np.clip(xs[:, None] + dx, 0, w - 1)
            cand = view[cy, cx].astype(np.int32)                 # (N, DONORS, C)
            bright = cand.max(axis=2)                            # (N, DONORS)
            ref = np.median(bright, axis=1)                      # sky level around each speck
            per_level = 257 if frame.dtype == np.uint16 else 1
            margin = 20 * per_level
            pick = self._rng.integers(0, DONORS, n)
            idx = np.arange(n)
            chosen = bright[idx, pick]
            too_bright = chosen > ref + margin                   # a star, not sky: use the median-like donor
            if too_bright.any():
                near = np.abs(bright - ref[:, None]).argmin(axis=1)
                pick = np.where(too_bright, near, pick)
            view[ys, xs] = cand[idx, pick].astype(frame.dtype)
            return frame
        except Exception as e:
            self.notes.append(f"a photo could not be fixed ({type(e).__name__})")
            return frame

    def summary(self):
        """One plain line for the Star Log."""
        if self.ready:
            return (f"Specks: {self.specks} hot pixels and colored specks removed "
                    f"from every photo ({self.pixels} pixels)")
        why = "; ".join(dict.fromkeys(self.notes)) or "none found"
        return f"Specks: nothing removed ({why})"
