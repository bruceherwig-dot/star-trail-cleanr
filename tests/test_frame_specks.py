"""Hot-pixel removal in every photo, before Gap Fill (modules/frame_specks.py).

Smoke tests on synthetic frames plus source-text wiring checks. They guard the three
promises: the specks go, nothing else changes, and a problem never costs a photo.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules import frame_specks  # noqa: E402
from modules.frame_specks import SpeckFixer, _donor_table  # noqa: E402


def _sky(h=120, w=160, level=70, seed=3, dtype=np.uint8):
    rng = np.random.default_rng(seed)
    base = rng.normal(level, 4, (h, w, 3))
    if dtype == np.uint16:
        base = base * 257
    return np.clip(base, 0, np.iinfo(dtype).max).astype(dtype)


def _ready_fixer(speck):
    fx = SpeckFixer()
    fx.table = _donor_table(speck)
    fx.pixels = int(speck.sum())
    return fx


def _speck_mask(h=120, w=160, pts=((60, 80), (30, 40))):
    m = np.zeros((h, w), bool)
    for y, x in pts:
        m[y:y + 2, x:x + 2] = True
    return m


def test_apply_replaces_the_speck_and_touches_nothing_else():
    speck = _speck_mask()
    f = _sky()
    f[speck] = (200, 90, 90)
    before = f.copy()
    out = _ready_fixer(speck).apply(f)
    assert out is f, "the fix is made in place"
    assert (out[speck].max(axis=1) < 120).all(), "the speck is gone"
    assert np.array_equal(out[~speck], before[~speck]), "no other pixel may change"


def test_the_fill_keeps_the_grain_so_the_stack_has_no_holes():
    # A smooth fill leaves a spot darker than the lighten-max of many noisy frames.
    speck = _speck_mask()
    fx = _ready_fixer(speck)
    stack = None
    for s in range(30):
        f = _sky(seed=s)
        f[speck] = (200, 90, 90)
        fx.apply(f)
        stack = f if stack is None else np.maximum(stack, f)
    ring = _sky(seed=0)   # untouched sky of the same statistics, 30-frame max for comparison
    plain = None
    for s in range(30):
        g = _sky(seed=s)
        plain = g if plain is None else np.maximum(plain, g)
    assert stack[speck].mean() > plain[~speck].mean() - 6, "a hole darker than its sky"
    assert ring is not None


def test_a_star_in_the_donor_area_is_not_copied_over_the_speck():
    speck = _speck_mask(pts=((60, 80),))
    f = _sky()
    f[56:66, 84:90] = (250, 250, 250)      # a bright star just beside the speck, covering some donors
    f[speck] = (200, 90, 90)
    out = _ready_fixer(speck).apply(f)
    # Donors far brighter than the sky must not be used while sky ones exist: most of the
    # 12 candidates are plain sky, so every filled pixel stays near sky level (about 70).
    assert out[speck].max(axis=1).max() < 120


def test_sixteen_bit_and_gray_frames_work():
    speck = _speck_mask()
    f16 = _sky(dtype=np.uint16)
    f16[speck] = (60000, 20000, 20000)
    out = _ready_fixer(speck).apply(f16)
    assert out.dtype == np.uint16 and out[speck].max() < 40000
    g = _sky()[:, :, 0].copy()
    g[speck] = 230
    out = _ready_fixer(speck).apply(g)
    assert out.shape == g.shape and out[speck].max() < 150


def test_a_speck_pixel_with_no_clean_neighbours_is_left_alone_not_crashed():
    speck = np.ones((20, 20), bool)               # everything marked: nothing to copy from
    assert _donor_table(speck) is None
    fx = SpeckFixer()
    f = _sky(20, 20)
    assert fx.apply(f) is f                       # not ready: returned untouched


def test_too_few_photos_and_bad_input_never_raise():
    fx = SpeckFixer()
    assert fx.find([_sky()] * 3) is False and fx.notes
    fx = SpeckFixer()
    assert fx.find([_sky(), _sky(h=100), _sky(), _sky(), _sky(), _sky()]) is False
    fx = SpeckFixer()
    assert fx.find([_sky(seed=s) for s in range(6)]) in (True, False)   # whatever it finds, no crash
    assert "nothing removed" in fx.summary() or fx.ready


def _batch(n=10, h=400, w=500, hot=((70, 90),), stars=True, seed=0):
    """Noisy sky, a stuck pixel that is bright in every photo, and a star that moves 6 px a photo."""
    out = []
    for k in range(n):
        f = _sky(h, w, seed=seed + k)
        for y, x in hot:
            f[y:y + 2, x:x + 2] = (150, 120, 160)
        if stars:
            f[40:43, 20 + 6 * k:23 + 6 * k] = (200, 200, 200)
        out.append(f)
    return out


def _no_motion_check(monkeypatch_target=None):
    import modules.sky_dots as sd
    old = sd._sky_motion
    sd._sky_motion = lambda *a, **k: np.array([[1, 0], [0, 1], [6, 0]], float)   # 6 px a photo
    return sd, old


def test_the_finder_marks_the_stuck_pixel_and_not_the_moving_star():
    sd, old = _no_motion_check()
    try:
        m = frame_specks.find_persistent_specks(_batch(), None)
    finally:
        sd._sky_motion = old
    assert m is not None
    assert m[70:72, 90:92].all(), "the stuck pixel is found"
    assert not m[38:46, :].any(), "the moving star is not"
    assert m.sum() < 60, "only the speck and its one-pixel fringe"


def test_find_then_apply_removes_it_in_every_photo():
    sd, old = _no_motion_check()
    try:
        fx = SpeckFixer()
        frames = _batch()
        assert fx.find(frames, None) is True
    finally:
        sd._sky_motion = old
    assert fx.specks == 1 and "1 hot pixels" in fx.summary()
    for f in frames:
        fx.apply(f)
        assert f[70:72, 90:92].max() < 130, "the speck is gone from every photo"


def test_a_spot_where_a_star_would_barely_move_is_left_alone():
    import modules.sky_dots as sd
    old = sd._sky_motion
    sd._sky_motion = lambda *a, **k: np.array([[1, 0], [0, 1], [0.1, 0]], float)   # near the pole
    try:
        notes = []
        assert frame_specks.find_persistent_specks(_batch(), None, notes) is None
    finally:
        sd._sky_motion = old
    assert any("barely move" in n for n in notes)


def test_the_ground_is_left_to_the_ground_step():
    sd, old = _no_motion_check()
    try:
        ground = np.zeros((400, 500), np.uint8)
        ground[60:, :] = 255
        assert frame_specks.find_persistent_specks(_batch(), ground) is None
    finally:
        sd._sky_motion = old


def test_a_shape_too_big_for_a_stuck_pixel_is_left_alone():
    sd, old = _no_motion_check()
    try:
        notes = []
        frames = _batch(hot=())
        patch = np.random.default_rng(7).integers(90, 250, (20, 20, 3)).astype(np.uint8)
        for f in frames:
            f[60:80, 100:120] = patch                    # a textured 20x20 object, same in every photo
        assert frame_specks.find_persistent_specks(frames, None, notes) is None
        assert any("too big" in n for n in notes)
    finally:
        sd._sky_motion = old


def test_a_dim_speck_below_the_visibility_floor_is_ignored():
    sd, old = _no_motion_check()
    try:
        frames = _batch(hot=(), stars=False)
        for f in frames:
            f[70:72, 90:92] = (82, 82, 82)               # about 12 over the sky: noise-level
        assert frame_specks.find_persistent_specks(frames, None) is None
    finally:
        sd._sky_motion = old


def test_far_too_many_marked_pixels_are_not_treated_as_specks():
    sd, old = _no_motion_check()
    cap = frame_specks.MAX_SPECK_PIXELS
    frame_specks.MAX_SPECK_PIXELS = 3
    try:
        fx = SpeckFixer()
        assert fx.find(_batch(), None) is False
        assert "too many" in fx.summary()
    finally:
        frame_specks.MAX_SPECK_PIXELS = cap
        sd._sky_motion = old


def _slow_sky():
    import modules.sky_dots as sd
    old = sd._sky_motion
    sd._sky_motion = lambda *a, **k: np.array([[1, 0], [0, 1], [0.2, 0]], float)   # 0.2 px a photo
    return sd, old


def test_a_slow_sky_hides_specks_from_one_batch_but_not_from_the_whole_run():
    sd, old = _slow_sky()
    try:
        frames = _batch(n=40)
        notes = []
        assert frame_specks.find_persistent_specks(frames[:8], None, notes) is None, \
            "8 photos of a slow sky: a star could be sitting still, so it abstains"
        assert any("barely move" in n for n in notes)
        seq_notes = []
        m = frame_specks.build_sequence_map(lambda i: frames[i], len(frames), None, seq_notes)
        assert m is not None and m[70:72, 90:92].all(), "across the whole run it is unmistakable"
    finally:
        sd._sky_motion = old


def test_the_run_map_is_added_to_what_the_batch_finds():
    run = np.zeros((400, 500), bool)
    run[200:202, 300:302] = True
    frames = [_sky(400, 500, seed=s) for s in range(6)]       # nothing stands out in the batch
    fx = SpeckFixer()
    assert fx.find(frames, None, run) is True
    assert fx.specks == 1


def test_the_run_map_never_raises_and_skips_unreadable_photos():
    notes = []
    assert frame_specks.build_sequence_map(lambda i: None, 100, None, notes) is None and notes
    assert frame_specks.build_sequence_map(lambda i: _sky(), 5, None, []) is None   # run too short
    def boom(i):
        raise RuntimeError("disk")
    assert frame_specks.build_sequence_map(boom, 100, None, []) is None


def test_the_engine_and_the_gui_share_one_run_map_file_per_run():
    eng = (ROOT / "astro_clean_v5.py").read_text(encoding="utf-8")
    assert '"--speck-map"' in eng and "build_sequence_map" in eng
    assert "def list_sequence_files(" in eng
    gui = (ROOT / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert 'workspace_path(output_folder, "speck_map.png")' in gui
    assert 'cmd.extend(["--speck-map", speck_map_file])' in gui
    assert gui.index("os.remove(speck_map_file)") < gui.index('cmd.extend(["--speck-map"'), \
        "the old map is cleared before any batch can read it"


def test_a_slow_star_with_a_halo_is_left_alone_but_a_sharp_speck_is_not():
    rng = np.random.default_rng(5)
    frames = []
    for i in range(20):
        f = np.full((400, 500, 3), 60, np.uint8) + rng.integers(0, 4, (400, 500, 3), dtype=np.uint8)
        cv2.circle(f, (150, 200), 9, (170, 170, 170), -1)     # a bright star that barely moves
        cv2.GaussianBlur(f, (0, 0), 2.5, dst=f)               # soft edges, so a halo
        f[199:202, 149:152] = 215                             # a slightly brighter centre
        f[300:302, 350:352] = (255, 255, 255)                 # a sharp stuck pixel on plain sky
        f[40 + i * 15, 60 + i * 9] = 220                      # a moving star keeps the motion check honest
        frames.append(f)
    sdm, old = _no_motion_check()
    try:
        m = frame_specks.find_persistent_specks(frames, np.zeros((400, 500), np.uint8), [])
    finally:
        sdm._sky_motion = old
    assert m is not None and m[300:302, 350:352].any(), "the sharp speck on plain sky is marked"
    assert not m[185:216, 135:166].any(), "the haloed star is not"


def test_the_star_trail_tab_adds_the_whole_run_finder_to_its_own():
    import modules.sky_dots as sd
    sdm, old = _no_motion_check()
    try:
        frames = _batch(n=20)
        paths = [f"p{i}" for i in range(20)]
        stack = frames[0].copy()
        for f in frames[1:]:
            np.maximum(stack, f, out=stack)
        base = np.zeros((400, 500), np.uint8)
        out = sd._add_persistent_specks(base, paths, lambda p: frames[int(p[1:])], stack, None, (400, 500))
        assert out[70:72, 90:92].all(), "the stuck pixel the old finder never saw is now in the map"
        assert not out[38:46, :].any(), "and the moving star is not"
    finally:
        sdm._sky_motion = old


def test_that_addition_never_raises_and_hands_back_the_map_on_trouble():
    import modules.sky_dots as sd
    base = np.zeros((50, 50), np.uint8)
    base[3, 3] = 255
    def boom(p):
        raise RuntimeError("disk")
    out = sd._add_persistent_specks(base, ["a"] * 30, boom, np.zeros((50, 50, 3), np.uint8), None, (50, 50))
    assert out is base or np.array_equal(out, base)


def test_remove_specks_uses_it_before_filling_and_the_star_log_names_the_new_stages():
    src = (ROOT / "modules" / "sky_dots.py").read_text(encoding="utf-8")
    body = src[src.index("def remove_specks("):]
    assert body.index("_add_persistent_specks(") < body.index("_fill_specks(")
    guide = (ROOT / "modules" / "step_guide.py").read_text(encoding="utf-8")
    assert '"gap_fill_s"' in guide and '"speck_removal_s"' in guide
    eng = (ROOT / "astro_clean_v5.py").read_text(encoding="utf-8")
    assert '_tacc("gap_fill_s"' in eng and '_tacc("speck_removal_s"' in eng


def test_the_saved_speed_takes_back_the_measured_extra_time_not_the_model():
    gui = (ROOT / "star_trail_cleanr.py").read_text(encoding="utf-8")
    assert 'for _xk in ("gap_fill_s", "speck_removal_s")' in gui
    assert "extra_seconds_run / est_batches_done_frames" in gui


def test_the_engine_removes_specks_before_gap_fill_and_only_when_asked():
    src = (ROOT / "astro_clean_v5.py").read_text(encoding="utf-8")
    assert '"--remove-specks"' in src
    assert "if args.remove_specks:" in src
    assert src.index("if args.remove_specks:") < src.index("_gap_fill(cleaned, i)"), \
        "specks must be taken out before Gap Fill runs"


def test_the_main_screen_box_is_wired_to_the_engine_and_the_estimator():
    src = (ROOT / "star_trail_cleanr.py").read_text(encoding="utf-8")
    # The Main page box moved to the Star Trail tab on 2026-12-17; the worker still passes it on.
    assert 'QCheckBox("Remove hot pixels (takes longer to render)")' not in src
    assert "remove_specks=self._specks_chk.isChecked()" not in src
    assert 'cmd.append("--remove-specks")' in src
    assert "_SPECKS_SEC_PER_MP" in src and 'getattr(self, "remove_specks", False)' in src


def test_the_star_trail_tab_still_runs_through_the_split_out_finder():
    src = (ROOT / "modules" / "sky_dots.py").read_text(encoding="utf-8")
    assert "def find_speck_map(" in src
    assert "find_speck_map(paths, read_frame, big, fg_mask, run_map)" in src


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception:
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)
