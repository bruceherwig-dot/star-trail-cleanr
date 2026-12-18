"""Gap Fill (2026-12-15), asked for by Francesco Gerardi.

With the "Gap Fill" box ticked, the cleaning engine folds the in-between steps of the star
motion into each cleaned frame just before it writes it, so stars are short dashes and the
frames (and the star trail stacked from them) have no gaps. These lock: how many in-between
frames are made, that the motion tracker works on a BRIGHT sky (it found no motion at all on
Francesco's frames, sky near 73, because the sky went white) and is unchanged on a dark one,
that only star light is folded in (the empty sky stays as cleaned), that a painted ground
stays put, that a problem never loses a frame, and that the box, the engine flag and the
write hook are all wired. Offline.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules import gapfill as G  # noqa: E402


def _stars(h, w, n, seed=3):
    rng = np.random.RandomState(seed)
    return np.c_[rng.randint(40, w - 120, n), rng.randint(40, h - 40, n)]


def _frame(h, w, pts, dx, sky=73, grain=3.0, seed=0, amp=130.0):
    """Sky of level `sky` with grain, and a soft star at every point moved `dx` px right."""
    rng = np.random.RandomState(seed)
    g = sky + rng.randn(h, w).astype(np.float32) * grain
    yy, xx = np.mgrid[0:h, 0:w]
    for (x, y) in pts:
        g += amp * np.exp(-(((xx - (x + dx)) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2)))
    g = np.clip(g, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def _text(name):
    return (REPO / name).read_text(encoding="utf-8")


def test_how_many_in_between_frames():
    c = G.between_count
    assert c(None) == 0 and c(0) == 0, "an unmeasured step makes none"
    assert c(G.SKIP_BELOW) == 0 and c(G.TARGET_PX) == 0
    assert c(6.4) == 4, "a 6 px step needs enough frames to reach the wanted spacing"
    assert c(500.0) == G.MAX_BETWEEN, "never more than the cap"
    counts = [c(s) for s in (2, 4, 6, 8, 12)]
    assert counts == sorted(counts), "a bigger step never gets fewer frames"


def test_the_tracker_is_unchanged_on_a_dark_sky():
    """Skies up to about 32 keep an offset of exactly 8, the figure the Smooth & Thicken
    gap filler was approved with, so a dark sky comes out as it always did."""
    import cv2
    im = _frame(160, 240, _stars(160, 240, 12), 0, sky=24)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2.5).astype(np.float32)
    old = np.clip(255.0 * np.sqrt(np.clip(g - 8.0, 0, None) / 60.0), 0, 255).astype(np.uint8)
    new = G.flow_gray(im)
    assert np.abs(new.astype(int) - old.astype(int)).max() <= 1, "dark sky: same picture as before"


def test_the_tracker_finds_the_motion_on_a_bright_sky():
    """Francesco's frames: sky near 73. The old lift turned the whole sky white, the
    tracker saw 0.0 px of motion where the stars moved 6, and nothing was filled."""
    pts = _stars(300, 500, 40)
    a = _frame(300, 500, pts, 0, seed=1)
    b = _frame(300, 500, pts, 6, seed=2)
    assert np.median(G.flow_gray(b)) < 200, "the bright sky is no longer a white wall"
    flow = G.pair_flow(a, b)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    at_stars = np.array([mag[y, x + 3] for (x, y) in pts])
    assert 4.5 < np.median(at_stars) < 7.5, f"star motion found, got {np.median(at_stars):.2f} px"
    step, _ = G.pair_step_px(flow, b)
    assert step is not None and step > 2.0, "the step is measured too"


def test_a_big_moving_bright_thing_does_not_set_the_star_step():
    """Lighthouse set (2026-12-16): a lit flag flapping 15 px a frame made the star step
    read 6 to 47 px where the stars moved under 1, so 8 wobbly copies were folded in.
    Only star-sized dots may set the step."""
    h, w = 400, 600
    pts = _stars(h, w, 40)
    a = _frame(h, w, pts, 0, seed=1)
    b = _frame(h, w, pts, 1, seed=2)          # stars barely move
    a[250:380, 420:560] = 255                 # a big bright flag-like patch ...
    b[250:380, 435:575] = 255                 # ... that jumps 15 px
    flow = G.pair_flow(a, b)
    step, _ = G.pair_step_px(flow, b)
    assert step is None or step < 4.0, f"the flag must not set the step, got {step}"


def test_one_sampled_step_gives_every_frame_the_same_copy_count():
    """The gap movement must not change from one frame to the next: the step is sampled on
    pairs spread across the run before filling, and a locked step overrides each pair."""
    pts = _stars(200, 300, 30)
    frames = [_frame(200, 300, pts, 6 * i, seed=i) for i in range(12)]
    st = G.sample_step(len(frames), lambda i: frames[i] if 0 <= i < len(frames) else None, pairs=6)
    assert st is not None and 4.0 < st < 8.0, f"sampled step {st}"
    assert G.sample_step(2, lambda i: None) is None
    gf = G.GapFiller(locked_step=st)
    outs = [gf.fill(frames[i], frames[i], frames[i + 1]) for i in range(4)]
    assert gf.filled == 4 and gf.between_total == 4 * G.between_count(st)


def test_smooth_and_thicken_uses_the_same_tracker():
    """One tracker for both features, so the bright-sky fix reaches Smooth & Thicken too."""
    src = _text("make_share_clip.py")
    assert "from modules.gapfill import flow_gray as _flow_gray, pair_flow as _pair_flow" in src


def test_only_star_light_is_folded_in_and_the_sky_is_untouched():
    h, w = 120, 300
    cur = _frame(h, w, [(60, 40), (140, 80)], 0, seed=5)
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = 8.0                       # everything moves 8 px right
    mag = np.hypot(flow[..., 0], flow[..., 1])
    out = G.fold_between(cur, flow, mag, 3, 30.0)
    assert (out >= cur).all(), "folding never darkens anything"
    mid = out[40, 62:67, 0].astype(int)
    assert mid.min() > cur[40, 62:67, 0].max() + 20 or mid.max() > 100, "the dash is filled in"
    far = out[:, 220:, :].astype(int)        # empty sky, no star
    ref = cur[:, 220:, :].astype(int)
    assert (far != ref).mean() < 0.03, "only a sparse scatter of grain peaks changes"
    assert (far - ref).mean() < 0.3, "the empty sky is not lifted"
    assert (out != cur).mean() < 0.05, "only a sliver of the frame (the stars) changes"


def test_a_painted_ground_stays_exactly_as_it_was():
    h, w = 100, 240
    cur = _frame(h, w, [(50, 20), (70, 80)], 0, seed=7)
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = 8.0
    mag = np.hypot(flow[..., 0], flow[..., 1])
    ground = np.zeros((h, w), bool)
    ground[60:, :] = True
    out = G.fold_between(cur, flow, mag, 3, 30.0, ground=ground)
    assert np.array_equal(out[60:], cur[60:]), "the ground is the cleaned frame, untouched"
    assert (out[:60] != cur[:60]).any(), "the sky above it was filled"


def test_a_wild_motion_is_held_to_the_cap():
    h, w = 80, 200
    cur = _frame(h, w, [(30, 40)], 0, seed=9)
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = 500.0                      # a failed track
    mag = np.hypot(flow[..., 0], flow[..., 1])
    out = G.fold_between(cur, flow, mag, 3, 12.0)
    assert (out >= cur).all()
    assert out[40, 48:, 0].max() <= cur[40, 48:, 0].max() + 5, "no smear far from the star"


def test_sixteen_bit_frames_are_folded_too():
    h, w = 120, 300
    cur = _frame(h, w, [(60, 40)], 0, seed=11).astype(np.uint16) * 257
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = 8.0
    mag = np.hypot(flow[..., 0], flow[..., 1])
    out = G.fold_between(cur, flow, mag, 3, 30.0)
    assert out.dtype == np.uint16 and (out >= cur).all()
    assert (out != cur).any(), "the dash is filled in on 16 bits as well"


def test_the_filler_fills_a_frame_and_remembers_the_step():
    pts = _stars(420, 900, 120)
    a = _frame(420, 900, pts, 0, seed=1)
    b = _frame(420, 900, pts, 6, seed=2)
    gf = G.GapFiller()
    out = gf.fill(a, a, b)
    assert out.shape == a.shape and gf.filled == 1 and gf.between_total >= 3
    assert int(out.astype(int).sum()) > int(a.astype(int).sum()), "the dashes add light"
    assert gf.last_count == gf.between_total


def test_stars_that_already_overlap_are_left_alone():
    pts = _stars(420, 900, 120)
    a = _frame(420, 900, pts, 0, seed=1)
    b = _frame(420, 900, pts, 0.5, seed=2)
    gf = G.GapFiller()
    out = gf.fill(a, a, b)
    assert np.array_equal(out, a) and gf.filled == 0


def test_a_problem_never_loses_a_frame():
    """Missing neighbour, different size, too little memory, or an error inside: the
    frame comes back exactly as given and the reason is noted."""
    pts = _stars(200, 400, 40)
    a = _frame(200, 400, pts, 0)
    b = _frame(200, 400, pts, 6, seed=2)
    gf = G.GapFiller()
    assert gf.fill(a, None, b) is a
    assert gf.fill(a, a, b[:100]) is a
    low = G.GapFiller(available_bytes=lambda: 1000.0)
    assert low.fill(a, a, b) is a and "memory" in " ".join(low.notes)

    def _raise():
        raise RuntimeError("x")
    boom = G.GapFiller(available_bytes=_raise)
    assert boom.fill(a, a, b) is a and boom.skipped == 1


def test_the_box_the_flag_and_the_write_hook_are_wired():
    gui = _text("star_trail_cleanr.py")
    # Moved to the Star Trail tab on 2026-12-17: the Main page has no Gap Fill box any more
    # (see test_star_trail_frames_options.py). The engine and worker still support the flag.
    assert 'cmd.append("--gap-fill")' in gui, "the worker still hands it to the engine"
    assert "gap_fill=self._gapfill_chk.isChecked()" not in gui, "the Main page no longer sets it"
    eng = _text("astro_clean_v5.py")
    assert '"--gap-fill"' in eng and "from modules.gapfill import GapFiller" in eng
    assert "cleaned = _gap_fill(cleaned, i)" in eng, "repaired frames are filled before the write"
    assert "_write_img = _gap_fill(img, i)" in eng, "untouched frames are filled too"
    assert eng.index("cleaned = _gap_fill(cleaned, i)") < eng.index(
        "_write_output(fp.stem, cleaned,"), "the fold comes before the write"
    assert eng.index("_write_img = _gap_fill(img, i)") < eng.index(
        "_write_output(fp.stem, _write_img,")


def test_with_the_box_off_the_engine_writes_the_frame_itself():
    eng = _text("astro_clean_v5.py")
    a = eng.index("def _gap_fill(frame, i_core):")
    assert "if gapfiller is None:\n            return frame" in eng[a:a + 400]
    assert 'getattr(args, "gap_fill", False)' in eng


def test_the_time_estimate_counts_gap_fill_and_does_not_save_it():
    gui = _text("star_trail_cleanr.py")
    assert "_GAP_FILL_SEC_PER_MP = 0.18" in gui
    assert "seeded_sec_per_frame += _gap_fill_spf" in gui, "the up-front estimate includes it"
    a = gui.index("_gap_fill_spf = (")
    assert 'getattr(self, "gap_fill", False)' in gui[a:a + 250], "only when the box is ticked"
    assert "final_sec_per_frame - _extra_spf" in gui, "the saved speed leaves it out"
    assert "else _gap_fill_spf" in gui, "and falls back to the model only if nothing was measured"
    # 20 MP frame, machine like the measured one: about 3.6 s a frame, 13 min over 222
    assert abs(0.18 * 20 - 3.6) < 0.01 and 12.5 < 222 * 3.6 / 60 < 14


def test_the_star_step_looks_at_the_sky_only_never_the_foreground():
    """Bruce, 2026-12-18 (Jackson set): car tail lights and a flashlight in the painted foreground
    are star-sized bright dots that move on their own. They must not set the star step."""
    h, w = 240, 320
    pts = _stars(h, w, 70)
    im = _frame(h, w, pts, dx=0.0, seed=1)
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = 1.0                       # the stars move one pixel
    ground = np.zeros((h, w), bool)
    ground[190:, :] = True                   # the foreground is the bottom of the picture
    for k in range(12):                      # twelve tail lights in the foreground, moving 30 px
        y, x = 200 + 3 * (k % 4), 20 + 24 * k
        im[y - 2:y + 3, x - 2:x + 3] = 255
        flow[y - 3:y + 4, x - 3:x + 4, 0] = 30.0
    wrong, _ = G.pair_step_px(flow, im)
    right, _ = G.pair_step_px(flow, im, ground)
    assert wrong is not None and wrong > 10, wrong        # without the mask the lights win
    assert right is not None and right < 3, right          # with it only the stars count
