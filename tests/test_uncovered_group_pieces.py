"""A long piece of a detection that its fitted polygon leaves out must get a polygon of its own.

Found 2026-11-04 on Joshua Tree frame 3030. The model drew one outline around a steep diagonal and a
bright streak joined to it by a thin neck. A group gets ONE fitted polygon, along its dominant
direction, so the lobe lay outside it: 8,147 outlined pixels, 462 reached the cleaning mask, nothing
was logged. uncovered_pieces() finds long pieces no polygon covers; ordinary outline slack is ignored.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules.trail_grouper import uncovered_pieces, one_box, join_overlapping_groups  # noqa: E402

H, W = 600, 700


def _coords(mask):
    ys, xs = np.nonzero(mask)
    return np.column_stack([ys, xs])


def _thick(mask, p0, p1, width):
    cv2.line(mask, p0, p1, 1, width)


def _poly_around(p0, p1, half):
    """A rectangle (corner list) of the given half-width around a straight line."""
    a = np.array(p0, float)
    b = np.array(p1, float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]]) * half
    return [(a + n).round().astype(int).tolist(), (b + n).round().astype(int).tolist(),
            (b - n).round().astype(int).tolist(), (a - n).round().astype(int).tolist()]


def test_a_side_lobe_outside_the_fitted_polygon_gets_its_own_box():
    blob = np.zeros((H, W), np.uint8)
    _thick(blob, (100, 560), (420, 40), 30)          # the long diagonal
    _thick(blob, (300, 330), (600, 250), 34)         # a bright streak off to the side, joined by overlap
    polygon = _poly_around((100, 560), (420, 40), 20)    # one polygon along the dominant direction
    boxes = uncovered_pieces(_coords(blob), [polygon], H, W)
    assert boxes, "the side lobe was left outside every polygon"
    cov = np.zeros((H, W), np.uint8)
    for b in boxes + [polygon]:
        cv2.fillPoly(cov, [np.array(b, np.int32).reshape(-1, 1, 2)], 1)
    line = np.zeros((H, W), np.uint8)
    cv2.line(line, (330, 330), (570, 255), 1, 1)
    assert cov[line > 0].mean() > 0.9, "the streak inside the lobe is still uncovered"


def test_a_group_its_polygon_already_covers_gets_nothing_extra():
    blob = np.zeros((H, W), np.uint8)
    _thick(blob, (100, 560), (420, 40), 30)
    polygon = _poly_around((100, 560), (420, 40), 20)
    assert uncovered_pieces(_coords(blob), [polygon], H, W) == []


def test_thin_outline_slack_is_not_turned_into_boxes():
    """A polygon a little narrower than the outline leaves only fringe, which must be ignored."""
    blob = np.zeros((H, W), np.uint8)
    _thick(blob, (100, 560), (420, 40), 34)
    polygon = _poly_around((100, 560), (420, 40), 14)    # slack of a few px each side
    assert uncovered_pieces(_coords(blob), [polygon], H, W) == []


def test_nothing_to_do_without_polygons():
    blob = np.zeros((H, W), np.uint8)
    _thick(blob, (100, 560), (420, 40), 30)
    assert uncovered_pieces(_coords(blob), [], H, W) == []


def test_one_box_holds_the_whole_outline_of_a_solid_straight_group():
    """A narrow box down a wide airplane outline is replaced by one box around all of it."""
    for h, w in ((4000, 6000), (7000, 10500)):
        blob = np.zeros((h, w), np.uint8)
        blob[1000:1120, 500:1500] = 1
        ys, xs = np.nonzero(blob)
        narrow = [[500, 1030], [1499, 1030], [1499, 1070], [500, 1070]]
        box = one_box(np.column_stack([ys, xs]), [narrow], h, w)
        assert box is not None
        cov = np.zeros((h, w), np.uint8)
        cv2.fillPoly(cov, [np.array(box, np.int32).reshape(-1, 1, 2)], 1)
        assert cov[blob > 0].all()


def test_one_box_is_refused_for_arms_and_for_boxes_that_already_fit():
    blob = np.zeros((600, 800), np.uint8)
    blob[100:130, 100:700] = 1
    blob[100:500, 100:130] = 1                      # an L: a box round it would be mostly clean sky
    ys, xs = np.nonzero(blob)
    arm = [[100, 100], [699, 100], [699, 129], [100, 129]]
    assert one_box(np.column_stack([ys, xs]), [arm], 600, 800) is None
    ys, xs = np.nonzero(blob[100:130, 130:700])
    fitted = [[0, 0], [569, 0], [569, 29], [0, 29]]
    assert one_box(np.column_stack([ys, xs]), [fitted], 600, 800) is None


def _det(mask):
    ys, xs = np.nonzero(mask)
    return {"coords": np.column_stack([ys, xs])}


def test_two_barely_touching_parallel_outlines_share_a_group_in_any_order():
    a, b = np.zeros((600, 900), np.uint8), np.zeros((600, 900), np.uint8)
    a[200:240, 100:800] = 1
    b[239:279, 100:800] = 1
    for dets in ([_det(a), _det(b)], [_det(b), _det(a)]):
        assert sorted(join_overlapping_groups(dets, [[0], [1]], 600, 900)[0]) == [0, 1]


def test_crossing_gapped_or_slightly_angled_outlines_stay_apart():
    a, cross, gapped, angled = (np.zeros((600, 900), np.uint8) for _ in range(4))
    a[200:240, 100:800] = 1
    cross[50:550, 440:470] = 1
    gapped[260:300, 100:800] = 1
    cv2.fillPoly(angled, [np.array([[100, 230], [800, 258], [800, 298], [100, 270]], np.int32)], 1)
    for other in (cross, gapped, angled):
        assert len(join_overlapping_groups([_det(a), _det(other)], [[0], [1]], 600, 900)) == 2


def test_a_shallow_curve_is_not_given_one_box():
    curve = np.zeros((600, 1200), np.uint8)
    xs = np.arange(100, 1100)
    ys = (300 + 60 * np.sin((xs - 100) / 1000 * np.pi)).astype(int)
    for x, y in zip(xs, ys):
        curve[y - 30:y + 30, x] = 1
    narrow = [[100, 290], [1099, 290], [1099, 310], [100, 310]]
    assert one_box(_det(curve)["coords"], [narrow], 600, 1200) is None
