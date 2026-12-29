"""The scoreboard hook in fast_preview must not change the TURBO picture, and the
grading must call a covered trail caught and an untouched one missed."""
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fast_preview as fp  # noqa: E402
import turbo_scoreboard as sb  # noqa: E402


def _frames(folder):
    rng = np.random.default_rng(1)
    paths = []
    for i in range(5):
        img = rng.integers(10, 16, (400, 600, 3)).astype(np.uint8)
        if i == 2:
            cv2.line(img, (100, 100), (450, 260), (200, 200, 200), 3)
        p = os.path.join(folder, f"f{i}.png")
        cv2.imwrite(p, img)
        paths.append(p)
    return paths


def test_report_does_not_change_the_picture():
    with tempfile.TemporaryDirectory() as d:
        paths = _frames(d)
        seen = {}
        plain = fp.fast_stack(paths)
        graded = fp.fast_stack(paths, report=lambda i, m, t, log: seen.__setitem__(i, (m, t, log)))
        assert np.array_equal(plain, graded)
        assert sorted(seen) == list(range(5))
        assert seen[2][0] is not None and seen[2][0][180, 275] > 0


def test_verdicts():
    comp = np.zeros((60, 400), np.uint8)
    comp[15:45, 10:390] = 255
    diff = np.zeros((60, 400), np.uint8)
    diff[28:32, 40:360] = 100
    hit = np.zeros_like(diff)
    hit[26:34, 40:360] = 255
    caught = sb.analyse(comp, (0, 0), diff, hit, None, 3, [], diff)
    missed = sb.analyse(comp, (0, 0), diff, np.zeros_like(diff), None, 3,
                        [("too wide", 40, 30, 360, 30)], diff)
    assert caught["verdict"] == "caught" and caught["why"] == ""
    assert missed["verdict"] == "missed" and missed["why"] == "too wide"


def test_painted_foreground_is_not_scored():
    comp = np.zeros((60, 400), np.uint8)
    comp[15:45, 10:390] = 255
    diff = np.zeros((60, 400), np.uint8)
    diff[28:32, 40:360] = 100
    hit = np.zeros_like(diff)
    hit[26:34, 40:250] = 255                 # removed only up to where the ground starts
    ground = np.zeros_like(diff)
    ground[:, 250:] = 255
    part = sb.analyse(comp, (0, 0), diff, hit, ground, 3, [], diff)
    assert part["verdict"] == "caught" and 0 < part["masked"] < .5
    ground[:, 100:] = 255
    assert sb.analyse(comp, (0, 0), diff, hit, ground, 3, [], diff) is None


def test_frame_linking_follows_a_faint_line():
    import fast_preview as fp
    rng = np.random.default_rng(1)
    diff = rng.poisson(1.0, (600, 1200)).astype(np.uint8)
    seed = [[100, 300, 300, 300, 8]]                 # the line found in the frame before
    assert fp.follow(seed, diff.copy(), 3) == []     # nothing there: nothing added
    cv2.line(diff, (340, 300), (640, 300), 9, 3)     # faint continuation
    found = fp.follow(seed, diff, 3)
    assert len(found) == 1
    x, y, X, Y, _ = found[0]
    assert abs(y - 300) <= 3 and abs(Y - 300) <= 3 and x < 360 and X > 620


def test_orange_smooth_sky_is_not_glow_but_fire_is():
    import fast_preview as fp
    sky = np.full((300, 300, 3), (90, 100, 180), np.uint8)       # smooth orange-pink sky
    line = [100, 150, 200, 150, 5]
    assert not fp.glow(sky, line)
    sky[86:214:8] = (20, 40, 255)
    sky[90:214:8] = (20, 20, 120)                                # uneven, like flames
    assert fp.glow(sky, line)


def test_following_walks_round_a_curve():
    import fast_preview as fp
    diff = np.random.default_rng(2).poisson(1.0, (900, 900)).astype(np.uint8)
    seed = [[150, 700, 250, 690, 8]]                 # the straight start of the trail
    assert fp.walk(seed, diff.copy(), 3) == []       # nothing there: nothing added
    cv2.ellipse(diff, (200, 295), (400, 400), 0, 0, 90, 40, 3)     # an arc turning upward
    found = fp.walk(seed, diff, 3)
    assert found and min(min(q[1], q[3]) for q in found) < 450     # well up the curve


def test_an_arc_joining_trails_is_taken_and_a_star_is_spared():
    import fast_preview as fp
    rng = np.random.default_rng(5)
    stars = rng.integers(40, 860, (250, 2))

    def sky(shift):
        im = np.full((900, 900), 30, np.uint8)
        for x, y in stars:                       # short star trails, all moving alike
            cv2.line(im, (int(x) + shift, int(y)), (int(x) + shift + 12, int(y)), 120, 3)
        return im
    before, frame, after = sky(-20), sky(0), sky(20)
    cv2.ellipse(frame, (380, 450), (90, 90), 0, -60, 60, 250, 4)        # the turning plane
    ends = [(425, 372), (425, 528)]
    prev = [[500, 300, *ends[0], 6]]
    nxt = [[*ends[1], 500, 600, 6]]
    def run(prev, nxt):
        triple = (before, frame, after)
        shapes = fp.find_shapes(triple, None)
        return fp.joined_shapes(triple, shapes, fp.anchor_ends(shapes, prev), fp.anchor_ends(shapes, nxt))
    found = run(prev, nxt)
    assert found is not None and found[450, 470] == 255
    assert run(prev, []) is None   # one side only
    # A bright star joined the same way is left alone: it is there again before and after.
    for im, shift in ((before, -20), (frame, 0), (after, 20)):
        cv2.line(im, (200 + shift, 200), (290 + shift, 200), 250, 5)
    again = run([[100, 200, 196, 200, 6]], [[294, 200, 400, 200, 6]])
    assert again is None


def test_a_caught_line_vouches_along_a_run_of_missed_dashes():
    import fast_preview as fp
    dash = lambda x: (None, None, np.array([x, 100.0]), np.array([x + 100.0, 100.0]))
    first, second = [dash(100)], [dash(208)]            # two missed dashes, back to back
    before = [[20, 100, 92, 100, 6]]                    # caught in the photo before the first
    after = [[316, 100, 400, 100, 6]]                   # caught in the photo after the second
    back1 = fp.anchor_ends(first, before)
    ahead2 = fp.anchor_ends(second, after)
    ahead1 = fp.anchor_ends(first, [], second, ahead2)
    back2 = fp.anchor_ends(second, [], first, back1)
    assert back1[0] == [1, 0] and ahead1[0] == [0, 2]
    assert back2[0] == [2, 0] and ahead2[0] == [0, 1]
    assert fp.anchor_ends(first, [], second, [[0, 0]])[0] == [0, 0]     # nothing to vouch for it


def test_a_short_red_row_is_a_plane_unless_it_hugs_a_star():
    import cv2
    import fast_preview as fp
    sky = np.full((200, 200, 3), 40, np.uint8)
    new = np.zeros_like(sky)
    for k in range(4):
        cv2.circle(new, (60 + 5 * k, 60 + 6 * k), 2, (0, 0, 120), -1)
    assert len(fp.red_dot_rows(sky, sky, new, None)) == 1
    star = sky.copy()
    cv2.line(star, (63, 58), (78, 76), (230, 230, 230), 3)      # a star right beside the dots
    assert fp.red_dot_rows(star, star, new, None) == []

if __name__ == "__main__":
    test_report_does_not_change_the_picture()
    test_verdicts()
    test_painted_foreground_is_not_scored()
    test_frame_linking_follows_a_faint_line()
    test_orange_smooth_sky_is_not_glow_but_fire_is()
    test_following_walks_round_a_curve()
    test_an_arc_joining_trails_is_taken_and_a_star_is_spared()
    test_a_caught_line_vouches_along_a_run_of_missed_dashes()
    test_a_short_red_row_is_a_plane_unless_it_hugs_a_star()
    print("ok")
