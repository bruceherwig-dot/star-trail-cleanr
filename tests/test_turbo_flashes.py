"""TURBO: coloured flashes are proof of a plane, and a painted mask must not change how
noisy a frame is judged to be."""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _sky(seed=1):
    return np.random.RandomState(seed).randint(8, 16, size=(800, 1200, 3)).astype(np.uint8)


def _flashes(img, colour, step=60, n=8):
    for i in range(n):
        x, y = 150 + i * step, 200 + i * step // 3
        cv2.circle(img, (x, y), 4, colour, -1)
    return img


def test_a_beating_row_of_red_or_green_flashes_is_found():
    import fast_preview as fp
    for colour in ((20, 20, 220), (20, 220, 20)):
        rows = fp.red_planes(_sky(2), _flashes(_sky(3), colour), _sky(4), None)
        assert len(rows) == 1, colour
        x, y, X, Y, half = rows[0]
        assert min(x, X) <= 150 and max(x, X) >= 570 and half >= 8


def test_red_that_stays_put_is_not_a_plane():
    import fast_preview as fp
    lit = _flashes(_sky(3), (20, 20, 220))
    assert fp.red_planes(lit, lit, lit, None) == []


def test_white_dots_and_uneven_red_dots_are_left_alone():
    import fast_preview as fp
    assert fp.red_planes(_sky(2), _flashes(_sky(3), (220, 220, 220)), _sky(4), None) == []
    scattered = _sky(3)
    for x in (150, 175, 420, 450, 800, 1120):
        cv2.circle(scattered, (x, 300), 4, (20, 20, 220), -1)
    assert fp.red_planes(_sky(2), scattered, _sky(4), None) == []


def test_flashes_on_the_painted_ground_are_ignored():
    import fast_preview as fp
    ground = np.zeros((800, 1200), np.uint8)
    ground[150:500] = 255
    assert fp.red_planes(_sky(2), _flashes(_sky(3), (20, 20, 220)), _sky(4), ground) == []


def test_the_noise_level_does_not_depend_on_the_mask():
    import fast_preview as fp
    rng = np.random.RandomState(5)
    before, after = [rng.randint(8, 12, size=(400, 600)).astype(np.uint8) for _ in range(2)]
    now = before.copy()
    now[:200] += rng.randint(0, 20, size=(200, 600)).astype(np.uint8)    # noisy sky, quiet ground
    ground = np.zeros((400, 600), np.uint8)
    ground[200:] = 255
    assert fp.seeds(before, now, after, ground)[0] == fp.seeds(before, now, after, None)[0]


def test_a_mask_never_makes_a_frame_noisier():
    import fast_preview as fp
    rng = np.random.RandomState(6)
    before, after = [rng.randint(8, 12, size=(400, 600)).astype(np.uint8) for _ in range(2)]
    now = before.copy()
    now[200:] += rng.randint(0, 20, size=(200, 600)).astype(np.uint8)    # noisy ground, quiet sky
    ground = np.zeros((400, 600), np.uint8)
    ground[200:] = 255
    assert fp.seeds(before, now, after, ground)[0] == 2


def test_a_beat_that_keeps_doubling_is_not_a_plane():
    import fast_preview as fp
    assert not fp.even(np.array([30., 60., 120., 240.]))
    assert fp.even(np.array([60., 61., 120., 59., 62.]))          # one missed flash
    assert fp.even(np.array([50., 55., 60., 66., 72., 79.]))      # plane coming closer


def test_thin_streaks_are_not_flashes():
    import fast_preview as fp
    streaks = _sky(3)
    for i in range(8):
        cv2.line(streaks, (150 + i * 60, 200 + i * 20), (150 + i * 60, 214 + i * 20), (20, 20, 220), 1)
    assert fp.red_planes(_sky(2), streaks, _sky(4), None) == []


def _grey_sky():
    return np.zeros((800, 1200), np.uint8)


def test_the_second_line_beside_a_trail_is_found():
    import fast_preview as fp
    new = _grey_sky()
    cv2.line(new, (100, 200), (1100, 400), 60, 3)
    cv2.line(new, (100, 225), (1100, 440), 30, 3)        # spreading slightly apart
    lines = fp.companions(new, [[100, 200, 1100, 400, 8]])
    covered = np.zeros_like(new)
    for x, y, X, Y, h in lines:
        cv2.line(covered, (x, y), (X, Y), 255, 2 * h)
    partner = np.zeros_like(new)
    cv2.line(partner, (100, 225), (1100, 440), 255, 1)
    assert (covered[partner > 0] > 0).mean() > .9


def test_stars_beside_a_trail_are_not_a_second_line():
    import fast_preview as fp
    new = _grey_sky()
    cv2.line(new, (100, 200), (1100, 200), 60, 3)
    for x in range(120, 1100, 90):
        cv2.line(new, (x, 225), (x + 30, 232), 80, 3)
    assert fp.companions(new, [[100, 200, 1100, 200, 8]]) == []


def test_a_long_star_trail_beside_a_plane_is_left_alone():
    import fast_preview as fp
    rng = np.random.RandomState(7)
    stars = [(rng.randint(-200, 1200), rng.randint(0, 800)) for _ in range(120)]
    frames = []
    for n in range(3):
        img = _grey_sky()
        for x, y in stars:
            cv2.line(img, (x + n * 65, y), (x + n * 65 + 60, y), 70, 3)
        cv2.line(img, (300 + n * 200, 425), (500 + n * 200, 425), 90, 3)   # one long star trail
        frames.append(img)
    frames[1] = frames[1].copy()
    cv2.line(frames[1], (100, 400), (1100, 400), 90, 3)                    # the plane
    new = cv2.subtract(frames[1], cv2.max(frames[0], frames[2]))
    lines = fp.companions(new, [[100, 400, 1100, 400, 8]], tuple(frames))
    assert not any(q[1] > 412 for q in lines), lines
