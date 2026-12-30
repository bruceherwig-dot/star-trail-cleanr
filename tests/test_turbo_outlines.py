"""TURBO-first CVAT outlines: which outline gets uploaded. Synthetic masks, no CVAT, no photos."""
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "dataset_pipeline" / "scripts"))

# The dataset scripts and the app's imaging libraries are needed; skip quietly without them.
try:
    import cv2
    import numpy as np
    import turbo_outlines as T
except ImportError:
    T = None

WIDE = [[100, 480], [900, 480], [900, 520], [100, 520]]      # an AI outline, 40 px wide


def _mask(*lines):
    m = np.zeros((1200, 1200), np.uint8)
    for p0, p1 in lines:
        cv2.line(m, p0, p1, 255, 9)
    return m


def _size(corners):
    (_, _), (w, h), _ = cv2.minAreaRect(np.array(corners, np.float32))
    return max(w, h), min(w, h)


def _night(*lines):
    """(TURBO mask, new light) for some trails on a dark sky."""
    light = np.zeros((1200, 1200), np.uint8)
    for p0, p1 in lines:
        cv2.line(light, p0, p1, 60, 3)
    return _mask(*lines), light


def test_one_thin_outline_replaces_a_wide_ai_outline_and_its_fragments():
    if T is None:
        return
    fragments = [WIDE, [[300, 490], [420, 490], [420, 515], [300, 515]]]
    out = T.turbo_first(fragments, *_night(((100, 505), (900, 505))))
    assert len(out) == 1, out
    length, width = _size(out[0])
    assert length > 780 and width < 16, (length, width)


def test_crossing_trails_get_one_outline_each():
    if T is None:
        return
    out = T.turbo_first([], *_night(((200, 200), (900, 900)), ((200, 900), (900, 200))))
    assert len(out) == 2 and all(_size(c)[0] > 900 for c in out), [_size(c) for c in out]


def test_two_lines_side_by_side_get_two_outlines():
    if T is None:
        return
    out = T.turbo_first([], *_night(((100, 488), (900, 488)), ((100, 512), (900, 512))))
    assert len(out) == 2, out


def test_ai_outline_is_kept_when_the_trail_goes_further_than_turbo_saw():
    if T is None:
        return
    mask, _ = _night(((100, 500), (500, 500)))
    _, light = _night(((100, 500), (900, 500)))
    assert WIDE in T.turbo_first([WIDE], mask, light)


def test_ai_outline_turbo_never_saw_is_kept():
    if T is None:
        return
    assert WIDE in T.turbo_first([WIDE], *_night(((100, 900), (900, 900))))


def test_no_turbo_mask_keeps_everything():
    if T is None:
        return
    assert T.turbo_first([WIDE], None, None) == [WIDE]


def test_ground_mask_leaves_long_thin_outlines_in_the_sky_alone():
    if T is None:
        return
    try:
        import cvat_upload_from_polys as U
    except (ImportError, FileNotFoundError):      # no CVAT password file on this machine
        return
    sky = np.ones((2000, 2000), np.uint8)
    sky[1500:] = 0
    thin = [[100, 400], [1800, 900], [1796, 912], [96, 412]]
    out, trimmed = U.clip_to_sky(thin, sky)
    assert out == [[float(x), float(y)] for x, y in thin] and not trimmed, out
    crossing = [[900, 100], [912, 100], [912, 1900], [900, 1900]]      # runs into the ground
    out, trimmed = U.clip_to_sky(crossing, sky)
    assert out is not None and trimmed and max(y for _, y in out) <= 1500, out


def test_only_a_clear_duplicate_is_left_out():
    if T is None:
        return
    long = [[100, 495], [900, 495], [900, 505], [100, 505]]
    inside = [[300, 494], [500, 494], [500, 506], [300, 506]]
    beyond = [[800, 495], [1100, 495], [1100, 505], [800, 505]]
    beside = [[300, 515], [500, 515], [500, 525], [300, 525]]
    assert T.drop_duplicates([long, inside]) == [long]
    assert len(T.drop_duplicates([long, beyond, beside])) == 3
