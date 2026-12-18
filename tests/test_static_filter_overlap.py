"""The static-object filter must measure overlap against the WHOLE neighbouring shape.

Found 2026-12-17 (Codex review, reproduced here). To keep it fast, the filter cut every
neighbour's detection down to the box around the detection being judged, then computed
the overlap from that cut-down piece. A small detection sitting inside a much longer
one in the neighbouring frames therefore scored 100 percent overlap (the true overlap
was about 5 percent) and was thrown away as a "static object" even though a long moving
trail is exactly what that situation looks like. A genuinely static object, the same
size and place in every frame, must still be removed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

H = W = 600


def _blank():
    return np.zeros((H, W), np.uint8)


def _frames(query, neighbour):
    """9 frames, the one under test is index 4; frames 3 and 5 carry `neighbour`."""
    masks = [_blank() for _ in range(9)]
    masks[4] = query
    masks[3] = neighbour.copy()
    masks[5] = neighbour.copy()
    return masks


def _suppress(masks):
    from astro_clean_v5 import _suppress_static_fps
    _suppress_static_fps(masks, 4, 5, min_matches=1)
    return masks


def _bar(x1, x2, y1=300, y2=309):
    m = _blank()
    m[y1:y2 + 1, x1:x2 + 1] = 255
    return m


def test_a_small_detection_inside_a_much_longer_one_is_kept():
    small = _bar(290, 309)            # 20 x 10
    long_ = _bar(100, 499)            # 400 x 10, contains the small one
    masks = _suppress(_frames(small, long_))
    assert masks[4].any(), "the small detection was suppressed as 'static' (true overlap is 5 percent)"


def test_a_genuinely_static_object_is_still_removed():
    same = _bar(290, 309)
    masks = _suppress(_frames(same, same))
    assert not masks[4].any(), "an object at the same size and place in every frame must go"


def test_a_static_object_split_into_pieces_in_the_neighbours_is_still_removed():
    q = _bar(290, 329)
    nb = _bar(290, 309) | _bar(312, 329)          # the same object, found as two pieces
    masks = _suppress(_frames(q, nb))
    assert not masks[4].any()


def test_a_long_detection_over_a_short_neighbour_is_kept():
    long_ = _bar(100, 499)
    small = _bar(290, 309)
    masks = _suppress(_frames(long_, small))
    assert masks[4].any()
