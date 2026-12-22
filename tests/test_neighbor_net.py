"""The neighbour-difference net ("Second look for long lines") finds a long thin line that is in
this frame but in neither neighbour, and stays quiet otherwise.

What the module must offer (the contract these tests pin down):
    find_pieces(frame, prev_frame, next_frame, sky_mask=None)
        frame, prev_frame, next_frame: 8-bit images (H, W, 3) or (H, W), full size
        sky_mask: optional (H, W) array, nonzero = sky; pieces outside it are dropped
        returns a list of pieces, each (x0, y0, x1, y1, extent_px, level)

Why these cases (all learned on Francesco Gerardi's frames, 2026-12-21):
  * a bright thin line in one frame only is found                  (the three missed satellites)
  * a star field whose stars shift a few pixels between frames     (21,000 to 60,000 pixels change
    produces nothing                                                in EVERY real frame; the shape
                                                                    filter is what keeps it quiet)
  * a line that is in the neighbour too, in the same place, is     (the pass is a net for lines
    not reported                                                    only this frame has)
  * a line in the foreground is ignored when a sky mask is given   (bushes and ground gave all the
                                                                    false alarms on other sets)
Offline, synthetic frames, no model, no disk.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

H, W = 700, 1300          # bigger than one 640 square, so the tile walk is exercised


def _stars(seed, shift):
    """A noisy dark sky with 300 small stars; `shift` moves them sideways like the sky turning."""
    rng = np.random.default_rng(seed)
    img = (rng.random((H, W)) * 10 + 20).astype(np.uint8)
    ys = rng.integers(10, H - 10, 300)
    xs = rng.integers(10, W - 20, 300)
    for y, x in zip(ys, xs):
        img[y - 1:y + 2, x + shift:x + shift + 3] = 200
    return img


def _three_frames():
    # same star positions, moving 3 px a frame (the standard real-sky shift in the tests we ran)
    return _stars(1, 0), _stars(1, 3), _stars(1, 6)


def _draw_line(img, x0, y0, x1, y1, level=180, thick=2):
    n = int(np.hypot(x1 - x0, y1 - y0))
    for t in np.linspace(0, 1, n):
        x, y = int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)
        img[max(y - thick // 2, 0):y + thick // 2 + 1, max(x - thick // 2, 0):x + thick // 2 + 1] = level


def _hits(pieces, x0, y0, x1, y1):
    """True when some piece's box overlaps the box (x0, y0, x1, y1)."""
    return any(px0 <= x1 and px1 >= x0 and py0 <= y1 and py1 >= y0
               for (px0, py0, px1, py1, *_rest) in pieces)


def test_a_long_thin_line_in_one_frame_only_is_found():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 700, 330)                # 500 px, near-horizontal, only in the middle frame
    pieces = find_pieces(c, p, n)
    assert _hits(pieces, 200, 300, 700, 330), f"the planted line was not found: {pieces}"


def test_a_star_field_with_no_line_gives_no_pieces():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    assert find_pieces(c, p, n) == [], "stars that moved a few pixels must not be reported"


def test_a_line_that_is_in_the_neighbour_too_is_not_reported():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 700, 330)
    _draw_line(n, 200, 300, 700, 330)                # same place in the next frame: not unique to this one
    pieces = find_pieces(c, p, n)
    assert not _hits(pieces, 200, 300, 700, 330), f"a line the neighbour also has was reported: {pieces}"


def test_a_line_outside_the_sky_mask_is_ignored():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    _draw_line(c, 200, 600, 700, 640)                # low in the frame: the "ground"
    sky = np.ones((H, W), np.uint8)
    sky[550:, :] = 0
    assert not _hits(find_pieces(c, p, n, sky_mask=sky), 200, 600, 700, 640)
    assert _hits(find_pieces(c, p, n), 200, 600, 700, 640), "without a mask the same line IS found"


def test_the_mask_for_a_found_line_covers_it_and_is_tight():
    from modules.neighbor_net import find_pieces, piece_mask
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 700, 330)
    piece = find_pieces(c, p, n)[0]
    r0, c0, m = piece_mask(c, p, n, piece)
    full = np.zeros((H, W), np.uint8)
    full[r0:r0 + m.shape[0], c0:c0 + m.shape[1]] = m
    assert full[315, 450] > 0, "the middle of the planted line is inside the mask"
    assert (full > 0).sum() < 500 * 25, "the mask hugs the line, it is not the whole box"


def test_the_second_look_is_on_for_everyone_with_a_developer_off_switch():
    gui = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")
    eng = (REPO / "astro_clean_v5.py").read_text(encoding="utf-8")
    assert 'QCheckBox("Second look' not in gui and "second_look_enabled" not in gui, \
        "no user-facing box: it is part of every clean"
    assert "_SECOND_LOOK_SEC_PER_MP" in gui, "the time estimate counts it"
    assert '"--no-second-look", action="store_true"' in eng, "developer-only off switch"
    assert 'not getattr(args, "no_second_look", False)' in eng, "on unless switched off"
    assert eng.index("Step 1f - Second look") > eng.index('_tacc("mover_rescue_s"'), "after the mover rescue"
    assert eng.index("Step 1f - Second look") < eng.index("corners_per_frame = corners_all[core_start:core_end]"), "before repair"
    assert "frame_files_all[i].name" in eng and "added a line" in eng, "each addition is logged"


def test_each_addition_is_written_to_the_developer_run_log_and_explained_in_its_legend():
    from modules.run_logger import LOG_LEGEND
    eng = (REPO / "astro_clean_v5.py").read_text(encoding="utf-8")
    start = eng.index("Step 1f - Second look")
    block = eng[start:eng.index("_tacc(\"second_look_s\"", start)]
    assert '"type": "second_look_added"' in block, "an addition writes a run-log record"
    for field in ('"frame"', '"bbox"', '"length_px"', '"level"', '"corners"'):
        assert field in block, f"the record says {field}"
    assert "second_look_added" in LOG_LEGEND["record_types"], "the log's own legend explains the record"


def test_how_long_a_line_must_be_scales_with_the_photo():
    from modules.neighbor_net import find_pieces, LONG_FRACTION, MID_FRACTION
    p, c, n = _three_frames()                         # 1300 px wide: bars are 95 and 57 px, floored at 100
    _draw_line(c, 300, 300, 370, 310)                 # 70 px: too short for this photo
    assert not _hits(find_pieces(c, p, n), 300, 300, 370, 310)
    big = lambda im: np.pad(im, ((0, 2300), (0, 4700)), mode="edge")   # a 6000 px wide photo
    P, C, N = big(p), big(c), big(n)
    _draw_line(C, 800, 300, 1200, 330)                # 400 px: long enough at 6000 px
    _draw_line(C, 2000, 300, 2300, 310)               # 300 px: needs to be bright
    assert _hits(find_pieces(C, P, N), 800, 300, 1200, 330)
    assert LONG_FRACTION > MID_FRACTION


def test_a_faint_long_line_is_found():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    _draw_line(c, 200, 500, 700, 530, level=45)       # 500 px, faint: long lines count at any brightness
    pieces = find_pieces(c, p, n)
    assert _hits(pieces, 200, 500, 700, 530), "a long faint line is found, as frame 50's satellite is"
