"""Faint red pieces joined across photos, the next one predicted, and orange stars left alone."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from modules import faint_red as fr


def _piece(x0, x1, y=100.0):
    return (np.array([float(x0), y]), np.array([float(x1), y]))


def test_three_pieces_in_a_row_make_a_trail_and_two_do_not():
    found = [[_piece(10, 50)], [_piece(52, 80)], [_piece(82, 100)]]
    chains = fr.chains(found)
    assert [c[0] for c in chains[0]] == [0, 1, 2]
    assert fr.chains(found[:2]) == []


def test_a_piece_going_back_does_not_join():
    assert fr.chains([[_piece(52, 80)], [_piece(82, 100)], [_piece(54, 78)]]) == []


def test_the_next_shorter_piece_is_looked_for_and_found():
    chain = fr.chains([[_piece(10, 70)], [_piece(72, 112)], [_piece(114, 140)]])[0]

    def red(i):
        light = np.zeros((200, 300), np.uint8)
        if i == 3:
            light[99:102, 142:159] = 3      # far too faint to be found by itself
        return light
    more = fr.predict(chain, 6, red)
    assert [i for i, _, _ in more] == [3]
    assert 140 <= more[0][1][0] <= 144 and 156 <= more[0][2][0] <= 160


def test_a_line_moving_with_the_stars_is_left_alone():
    chain = fr.chains([[_piece(10, 30)], [_piece(31, 50)], [_piece(51, 70)]])[0]
    grey = lambda i: np.zeros((200, 300), np.uint8)
    step = chain[1][1][0] - chain[0][1][0]

    def stars_move(dx, dy):
        return lambda a, z, x, y: np.array([2.0 * dx, 2.0 * dy])     # over two photos
    assert fr.goes_with_the_stars(chain, grey, 3, stars_move(step, 0))
    assert not fr.goes_with_the_stars(chain, grey, 3, stars_move(0, step))


def test_restacking_mixed_8_and_16_bit_photos_keeps_one_scale(monkeypatch=None):
    import tempfile
    import cv2
    import fast_preview as fp
    folder = Path(tempfile.mkdtemp())
    frames = []
    for i in range(5):
        deep = i == 0
        photo = np.full((200, 300, 3), 40 * 257 if deep else 40, np.uint16 if deep else np.uint8)
        frames.append(str(folder / f"{i}.{'tif' if deep else 'png'}"))
        cv2.imwrite(frames[-1], photo)
    keep = fp.faint_lines
    fp.faint_lines = lambda *a: {2: [(np.array([50.0, 100.0]), np.array([150.0, 100.0]))]}
    try:
        out = fp.fast_stack(frames, None, link_frames=True)
    finally:
        fp.faint_lines = keep
    assert out.dtype == np.uint16
    assert int(out[100, 100, 0]) == 40 * 257 == int(out[20, 20, 0])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
