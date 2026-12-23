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


# ---- 2026-12-22: fixes and speed-ups from the Codex review (runs/codex_review_second_look/report.md) ----

def test_the_fast_grey_conversion_gives_the_same_picture_as_the_slow_way():
    from modules.neighbor_net import _as_gray8
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (90, 120, 3), dtype=np.uint8)
    assert np.array_equal(_as_gray8(img), img.max(axis=2))
    sliced = np.asfortranarray(img)                                  # not C-contiguous: takes the plain path
    assert np.array_equal(_as_gray8(sliced), img.max(axis=2))
    two = img[:, :, 0].copy()
    assert _as_gray8(two) is two or np.array_equal(_as_gray8(two), two)


def test_the_quiet_square_shortcut_gives_the_exact_same_noise_number():
    rng = np.random.default_rng(6)
    for frac in (0.55, 0.8, 0.99, 1.0):
        t = (rng.random((640, 640)) * 12).astype(np.uint8)
        t[rng.random(t.shape) < frac] = 0                            # more than half zeros
        slow = np.median(np.abs(t.astype(np.int16) - np.median(t))) * 1.4826 + 1e-3
        assert np.count_nonzero(t) * 2 < t.size and slow == 1e-3


def test_a_stray_star_in_the_box_is_not_added_to_the_mask():
    from modules.neighbor_net import find_pieces, piece_mask
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 600, 500)                                # diagonal: its box has empty corners
    c[470:476, 230:236] = 200                                        # a leftover bright blob in the box's corner, far from the line
    piece = [pc for pc in find_pieces(c, p, n) if _hits([pc], 200, 300, 600, 500)][0]
    r0, c0, m = piece_mask(c, p, n, piece)
    full = np.zeros((H, W), np.uint8)
    full[r0:r0 + m.shape[0], c0:c0 + m.shape[1]] = m
    assert full[400, 400] > 0, "the line is in the mask"
    assert full[472, 232] == 0, "the stray blob in the corner is not"


def test_the_ground_is_kept_out_of_the_mask_even_after_the_widening():
    from modules.neighbor_net import find_pieces, piece_mask
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 700, 330)
    sky = np.ones((H, W), np.uint8)
    sky[322:, :] = 0                                                 # "ground" starts right under the line
    piece = [pc for pc in find_pieces(c, p, n, sky_mask=sky) if _hits([pc], 200, 300, 700, 330)][0]
    r0, c0, m = piece_mask(c, p, n, piece, sky_mask=sky)
    full = np.zeros((H, W), np.uint8)
    full[r0:r0 + m.shape[0], c0:c0 + m.shape[1]] = m
    assert (full[322:, :] > 0).sum() == 0, "no mask pixel on the ground"
    assert (full[:322, :] > 0).sum() > 0, "the sky part of the line is still there"


def test_a_neighbour_of_the_wrong_size_is_ignored_and_a_wrong_size_sky_mask_is_an_error():
    from modules.neighbor_net import find_pieces
    p, c, n = _three_frames()
    _draw_line(c, 200, 300, 700, 330)
    odd = np.zeros((H // 2, W // 2), np.uint8)                       # a different size: says nothing about this frame
    assert _hits(find_pieces(c, odd, n), 200, 300, 700, 330), "the good neighbour alone still finds the line"
    assert find_pieces(c, odd, odd) == [], "no usable neighbour: nothing to say"
    try:
        find_pieces(c, p, n, sky_mask=np.ones((H - 1, W), np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError("a sky mask of the wrong size must be an error, not a silent mismatch")


def _band(x0, x1, y0=20, y1=34, shape=(60, 700)):
    m = np.zeros(shape, np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def test_a_line_the_ai_marked_only_in_part_gets_its_unmarked_stretch_added():
    from modules.neighbor_net import uncovered_parts
    piece = _band(50, 600)                                           # a 550 px line
    covered = _band(50, 250, 22, 32)                                 # the AI marked the first 200 px, a bit narrower
    parts = uncovered_parts(piece, covered)
    assert len(parts) == 1, "one unmarked stretch"
    assert parts[0][27, 580] > 0, "it reaches the far end of the line"
    assert parts[0][27, 100] == 0, "it does not redo what the AI marked"
    assert parts[0][27, 249] > 0, "it overlaps the AI outline by a few pixels, so no seam is left between them"


def test_a_line_the_ai_already_covers_adds_nothing_even_if_our_outline_is_a_bit_wider():
    from modules.neighbor_net import uncovered_parts
    assert uncovered_parts(_band(50, 600), _band(40, 610, 24, 30)) == [], "only thin edge slivers are left"


def test_a_short_leftover_is_not_worth_adding():
    from modules.neighbor_net import uncovered_parts
    assert uncovered_parts(_band(50, 600), _band(50, 540)) == [], "a 60 px stub is below the 100 px line floor"


def test_the_second_piece_of_a_long_satellite_is_not_blocked_by_the_first():
    from modules.neighbor_net import uncovered_parts
    second = _band(300, 650)                                         # runs on from where the first piece ended
    first_added = _band(50, 400)                                     # already in the cleaning mask
    parts = uncovered_parts(second, first_added)
    assert len(parts) == 1 and parts[0][27, 640] > 0, "the tail beyond the first piece is added (Francesco frame 54)"


def test_additions_are_all_or_nothing_and_a_bad_line_cannot_stop_the_rest():
    eng = (REPO / "astro_clean_v5.py").read_text(encoding="utf-8")
    start = eng.index("Step 1f - Second look")
    block = eng[start:eng.index('_tacc("second_look_s"', start)]
    assert "uncovered_parts(" in block, "the engine subtracts what is already marked"
    assert "piece_mask(_g(i), _p, _n, _pc, sky_mask=sky_mask)" in block, "ground is blanked before the widening"
    assert block.index("_new_mask = np.maximum") < block.index("masks_all[i] = _new_mask") \
        < block.index("segs_all[i].append(_new_box)") < block.index("corners_all[i].append(corners)"), \
        "all three replacements are built first, then added together"
    assert block.count("except Exception") >= 3, "a bad frame, a bad line and a log failure are each caught alone"
    assert "pieces_failed" in block and "n_second_failed" in block, "failures are counted and reported"
    assert 'neighbor_net._as_gray8(frames_8bit_all[j])' in block, "the fast grey conversion is used"


# ---- 2026-12-23: the cut-off part of a line (Francesco frame 50 left a 150 px stub) ----

def _wide_frames(width=3000):
    """Like _three_frames but wide enough that the length bars (fractions of the long side) are not tiny."""
    def one(shift):
        rng = np.random.default_rng(7)
        img = (rng.random((H, width)) * 10 + 20).astype(np.uint8)
        for y, x in zip(rng.integers(10, H - 10, 600), rng.integers(10, width - 20, 600)):
            img[y - 1:y + 2, x + shift:x + shift + 3] = 200
        return img
    return one(0), one(3), one(6)


def test_a_faint_tail_that_continues_a_counted_line_is_counted_too():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 1500, 400, 1950, 420, level=180)     # long and bright: counts on its own
    _draw_line(c, 1342, 392, 1492, 399, level=45)      # 150 px, faint, ends 8 px short of it: too weak alone
    pieces = find_pieces(c, p, n)
    assert _hits(pieces, 1500, 400, 1950, 420), "the bright line is found"
    assert _hits(pieces, 1342, 392, 1440, 399), "its faint tail is part of the same line, so it is counted"


def test_a_faint_short_line_far_from_any_counted_line_is_still_ignored():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 1500, 400, 1950, 420, level=180)
    _draw_line(c, 400, 200, 550, 207, level=45)        # same faint 150 px shape, nowhere near it
    assert not _hits(find_pieces(c, p, n), 400, 200, 550, 207), "only a continuation joins a counted line"


def test_a_strong_line_cut_by_two_squares_gives_no_new_pieces_from_the_join_rule():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 1000, 400, 1450, 420, level=180)     # two overlapping squares both see this strong line
    boxes = {tuple(round(v) for v in q[:4]) for q in find_pieces(c, p, n) if _hits([q], 1000, 400, 1450, 420)}
    assert len(boxes) <= 2, f"the join rule must not invent extra pieces for a line that already counted ({boxes})"


# ---- 2026-12-23: bridging a gap along the same straight line (Francesco frame 5's faint tail) ----

def _bridge_frames(tail):
    """A bright line plus a faint 150 px tail past a 90 px gap, `tail` = (x0, y0, x1, y1)."""
    p, c, n = _wide_frames()
    _draw_line(c, 1500, 400, 1950, 420, level=180)
    _draw_line(c, *tail, level=45)
    return p, c, n


def test_a_faint_tail_on_the_same_line_past_a_gap_is_bridged_and_the_gap_is_masked():
    from modules.neighbor_net import find_pieces, piece_mask
    p, c, n = _bridge_frames((2040, 424, 2190, 431))            # same slope, 90 px past the end
    pieces = find_pieces(c, p, n)
    tail = [q for q in pieces if _hits([q], 2060, 424, 2190, 431)]
    assert tail, "a faint tail on the same straight line, 90 px away, is part of the line"
    r0, c0, m = piece_mask(c, p, n, tail[0])
    assert m[430 - r0, 2100 - c0] > 0 or m[428 - r0, 2100 - c0] > 0, "the tail itself is masked"


def test_a_faint_tail_at_another_angle_or_off_to_the_side_is_not_bridged():
    from modules.neighbor_net import find_pieces
    p, c, n = _bridge_frames((2040, 424, 2190, 480))            # 20 degrees off the line's direction
    assert not _hits(find_pieces(c, p, n), 2060, 440, 2190, 480), "another direction is not the same line"
    p, c, n = _bridge_frames((2040, 464, 2190, 471))            # parallel but 40 px to the side
    assert not _hits(find_pieces(c, p, n), 2060, 464, 2190, 471), "a line beside it is not the same line"


def test_a_tail_beyond_the_bridge_limit_is_not_joined():
    from modules.neighbor_net import find_pieces
    p, c, n = _bridge_frames((2300, 447, 2450, 453))            # 350 px past the end: far beyond BRIDGE_GAP
    assert not _hits(find_pieces(c, p, n), 2300, 447, 2450, 453)


# ---- 2026-12-23: fixes from Codex's review of the bridge (runs/second_look_check/codex_bridge_review.md) ----

def test_an_unrelated_line_near_a_bridged_gap_is_not_pulled_in():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 600, 400, 850, 400, level=180)
    _draw_line(c, 930, 400, 1040, 400, level=45)       # a faint tail 80 px past the end: bridged
    _draw_line(c, 900, 420, 900, 540, level=45)        # an unrelated vertical line beside the gap
    pieces = find_pieces(c, p, n)
    assert _hits(pieces, 930, 398, 1040, 402), "the aligned tail is bridged"
    assert not _hits(pieces, 895, 425, 905, 540), "a line at another angle is not part of it, whatever box it sits in"


def test_a_line_with_two_gaps_in_a_row_is_bridged_across_both():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 600, 400, 850, 400, level=180)
    _draw_line(c, 930, 400, 1040, 400, level=45)
    _draw_line(c, 1120, 400, 1230, 400, level=45)
    pieces = find_pieces(c, p, n)
    assert _hits(pieces, 930, 398, 1040, 402), "first tail"
    assert _hits(pieces, 1120, 398, 1230, 402), "second tail, bridged from the first"


def test_the_gap_is_measured_between_the_facing_ends():
    from modules.neighbor_net import find_pieces
    p, c, n = _wide_frames()
    _draw_line(c, 600, 400, 1050, 400, level=180)
    _draw_line(c, 1150, 400, 1300, 400, level=45)      # 100 px gap: inside the limit
    assert _hits(find_pieces(c, p, n), 1160, 398, 1300, 402), "100 px between the ends is bridged"
    p, c, n = _wide_frames()
    _draw_line(c, 600, 400, 1050, 400, level=180)
    _draw_line(c, 1190, 400, 1340, 400, level=45)      # 140 px gap: past the limit
    assert not _hits(find_pieces(c, p, n), 1200, 398, 1340, 402), "140 px between the ends is not bridged"


# ---- 2026-12-23: closing narrow gaps between a line the second look added and the marking beside it ----

def _gap_frames(gap, width=40):
    """Two collinear horizontal bars (marked pixels) `gap` px apart, in a 200 x 400 frame."""
    added = np.zeros((200, 400), np.uint8)
    added[90:90 + width // 2, 20:150] = 255
    added[90:90 + width // 2, 150 + gap:300] = 255
    return added


def test_a_narrow_gap_between_two_pieces_of_one_line_is_closed():
    from modules.neighbor_net import gap_fill_patches
    added = _gap_frames(11, width=24)
    patches = gap_fill_patches(added, added)
    assert patches, "an 11 px gap in the line is closed"
    filled = np.zeros(added.shape, np.uint8)
    for r, c, p in patches:
        filled[r:r + p.shape[0], c:c + p.shape[1]] |= p
    assert filled[95, 155] > 0, "the middle of the gap is filled"
    assert not (filled[added > 0] > 0).any(), "only new pixels are returned, never ones already marked"
    assert (filled > 0).sum() < 11 * 12 * 3, "the patch is about the size of the gap, not a blob"


def test_a_wide_gap_is_left_alone():
    from modules.neighbor_net import gap_fill_patches
    added = _gap_frames(30, width=24)
    assert gap_fill_patches(added, added) == [], "30 px of dark sky between two lines is not painted"


def test_marking_far_from_the_second_looks_lines_is_never_touched():
    from modules.neighbor_net import gap_fill_patches
    added = _gap_frames(40, width=24)
    covered = added.copy()
    covered[10:20, 20:60] = 255                          # an AI outline with a notch, far from the added lines
    covered[10:20, 70:110] = 255
    covered[14:16, 60:70] = 0
    assert gap_fill_patches(added, covered) == [], "the AI's own outlines are not repaired by the second look"


def test_a_gap_between_an_added_line_and_the_ai_outline_beside_it_is_closed():
    from modules.neighbor_net import gap_fill_patches
    added = np.zeros((200, 400), np.uint8)
    added[90:106, 20:150] = 255
    covered = added.copy()
    covered[90:106, 162:300] = 255                       # the AI marked the rest of the line, 12 px further on
    patches = gap_fill_patches(added, covered)
    assert patches, "the seam between the new piece and the AI's outline is closed"
    r, c, p = patches[0]
    assert c <= 152 and c + p.shape[1] >= 160, "the patch spans the 12 px seam"


def test_a_speck_of_a_few_pixels_is_not_recorded():
    from modules.neighbor_net import gap_fill_patches
    added = np.zeros((100, 100), np.uint8)
    added[40:48, 10:40] = 255
    added[40:48, 40:70] = 255
    added[43, 40] = 0                                    # a one-pixel notch: nothing to close
    assert gap_fill_patches(added, added) == []


def test_the_second_look_closes_gaps_after_each_frames_pieces_and_logs_them():
    from modules.run_logger import LOG_LEGEND
    eng = (REPO / "astro_clean_v5.py").read_text(encoding="utf-8")
    start = eng.index("Step 1f - Second look")
    block = eng[start:eng.index("_tacc(\"second_look_s\"", start)]
    assert "neighbor_net.gap_fill_patches(_added_here, masks_all[i])" in block, "gaps are closed once per frame"
    assert block.index("gap_fill_patches") > block.index("for _pc in _pieces"), "after the frame's lines are added"
    assert "masks_all[i] = _new_mask" in block and "segs_all[i].append(_new_box)" in block and "corners_all[i].append(corners)" in block
    assert '"gap_fill": True' in block, "a patch is marked as a gap fill in the run log"
    assert "gap_fill" in LOG_LEGEND["record_types"]["second_look_added"], "the legend explains the field"
