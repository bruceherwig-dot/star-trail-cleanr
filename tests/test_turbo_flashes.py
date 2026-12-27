"""TURBO: coloured flashes are proof of a plane, and a painted mask must not change how
noisy a frame is judged to be."""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import fast_preview as fp  # noqa: E402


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


def _half_diff(*lines):
    r = np.zeros((600, 800), np.uint8)
    for x, y, X, Y, level, wide in lines:
        cv2.line(r, (x, y), (X, Y), level, wide)
    return r


def test_a_glowing_dash_longer_than_any_star_is_found():
    r = _half_diff((200, 300, 240, 280, 30, 21), (200, 300, 240, 280, 160, 3))   # glow, then centre
    found = fp.bright_dashes(r, 4, 1.0)
    assert len(found) == 1, found
    x, y, X, Y, radius = found[0]
    assert abs((x + X) / 2 - 440) <= 4 and abs((y + Y) / 2 - 580) <= 4 and 6 <= radius <= 11


def test_a_dash_no_longer_than_a_few_stars_is_left_alone():
    r = _half_diff((200, 300, 240, 280, 160, 3))                  # about 90 pixels full size
    assert fp.bright_dashes(r, 4, 55.0) == []                     # stars 55 long: could be one
    assert len(fp.bright_dashes(r, 4, 20.0)) == 1


def test_dots_faint_streaks_and_blobs_are_not_dashes():
    r = _half_diff((100, 100, 104, 100, 200, 3),                  # a star dot
                   (200, 200, 260, 200, 30, 3),                   # faint streak
                   (400, 400, 440, 400, 200, 25))                 # a fat bright blob
    assert fp.bright_dashes(r, 4, 1.0) == []


def test_the_star_length_is_read_from_how_far_the_sky_moves(tmp_path=None):
    import tempfile
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as folder:
        stars = rng.integers(0, [2000, 1400], (4000, 2))
        frames = []
        for i in range(8):
            img = np.full((1200, 1700), 20, np.uint8)
            for x, y in stars:
                cv2.circle(img, (int(x) - 6 * i, int(y)), 2, 220, -1)
            frames.append(str(Path(folder) / f"{i:03d}.png"))
            cv2.imwrite(frames[-1], img)
        length = fp.star_length(frames, None)
        assert length is not None and 5 <= length <= 11, length      # dots 6 wide; some touch
        blank = str(Path(folder) / "blank.png")
        cv2.imwrite(blank, np.full((1200, 1700), 20, np.uint8))
        assert fp.star_length([blank] * 8, None) is None          # nothing to measure


def test_long_stars_are_measured_on_the_stars_themselves():
    import tempfile
    rng = np.random.default_rng(7)
    img = np.full((1200, 1700), 20, np.uint8)
    for x, y in rng.integers(20, [1650, 1150], (600, 2)):
        cv2.line(img, (int(x), int(y)), (int(x) + 24, int(y) + 8), 220, 3)    # 25 pixel stars
    cv2.line(img, (100, 100), (900, 400), 255, 3)                              # one plane
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "long.png")
        cv2.imwrite(path, img)
        length = fp.star_length([path] * 6, None)        # nothing moves: the photos alone decide
    assert length is not None and 24 <= length <= 60, length


def test_a_photo_of_another_size_does_not_break_the_star_measurement():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for i, size in enumerate([(900, 1200)] * 3 + [(1200, 900)] * 5):
            paths.append(str(Path(folder) / f"{i}.png"))
            cv2.imwrite(paths[-1], np.full(size, 20, np.uint8))
        assert fp.star_length(paths, np.zeros((900, 1200), np.uint8)) is None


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


def test_stars_close_together_that_move_with_the_sky_are_not_a_dash():
    seen = []
    real = fp.moves_like_stars
    r = np.zeros((300, 300), np.uint8)
    cv2.line(r, (80, 150), (140, 150), 200, 3)
    full = np.zeros((600, 600), np.uint8)
    try:
        fp.moves_like_stars = lambda triple, xs, ys: seen.append((xs.mean(), ys.mean())) or True
        assert fp.bright_dashes(r, 2, 20, (full, full, full)) == []
        fp.moves_like_stars = lambda triple, xs, ys: False
        assert len(fp.bright_dashes(r, 2, 20, (full, full, full))) == 1
    finally:
        fp.moves_like_stars = real
    assert abs(seen[0][0] - 220) < 6 and abs(seen[0][1] - 300) < 6, seen   # asked at full size


def test_the_painted_mask_has_the_last_word():
    src = Path(fp.__file__).read_text(encoding="utf-8")
    after_keep = src[src.index("m[yy, xx] = 0"):src.index("removed = m")]
    assert "c.subtract(m, g, m)" in after_keep
