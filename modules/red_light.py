"""The shared "is this a red light?" test.

Aircraft carry red navigation lights and stars do not look like them. The star-size rule and the
small-piece filter both ask this before dropping a small detection, so a plane's light survives.
"""
import numpy as np
import cv2

from modules.repair import TRAIL_WARM_MARGIN

RED_CLUMP_MARGIN = 30     # a pixel is clearly warm when its red-minus-blue beats the local sky's by this much
RED_CLUMP_MIN_PX = 10     # ... and a piece is red when at least this many of its pixels are


def _is_red(mask, frame_bgr):
    """True if the seg's CORE reads warmer than the sky around it (aircraft nav light).

    A detection's outline is much bigger than the light inside it, so the middle value of every pixel in
    the outline is mostly dark sky and a small red light never passed. This judges the brightest fifth of
    the outline's pixels instead, and compares them with a ring of sky just outside the outline, so a
    uniformly orange twilight sky does not make every detection look red."""
    if frame_bgr is None or frame_bgr.ndim < 3:
        return False
    m = (mask > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0 or h == 0:
        return False
    sub_m = m[y:y + h, x:x + w] > 0
    px = frame_bgr[y:y + h, x:x + w][sub_m].astype(np.float32)
    if len(px) == 0:
        return False
    bright = px.sum(axis=1)
    core = px[bright >= np.percentile(bright, 80)]
    b = float(np.median(core[:, 0])); r = float(np.median(core[:, 2]))
    # Local sky: a ring around the outline, inside a window padded by 20 px (clipped to the array).
    pad = 20
    H, W = m.shape[:2]
    y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
    win = m[y0:y1, x0:x1]
    ring = cv2.dilate(win, np.ones((31, 31), np.uint8)) > 0
    ring &= ~(cv2.dilate(win, np.ones((7, 7), np.uint8)) > 0)
    sky_rb = 0.0
    if int(ring.sum()) >= 30:
        sp = frame_bgr[y0:y1, x0:x1][ring].astype(np.float32)
        sky_rb = float(np.median(sp[:, 2]) - np.median(sp[:, 0]))
    if ((r - b) - sky_rb) > TRAIL_WARM_MARGIN and r > 60:
        return True
    # Second way to be red: a CLUMP of clearly warm pixels. A small red light sits inside a model outline
    # that is mostly dark sky, so even the brightest fifth of the outline is mostly NOT red and its middle
    # value reads neutral (Silvana Tree and Trails 1553-1567: 18 red pixels in a 328 pixel outline, middle
    # value R-B 12, so the whole plane's red light was dropped as a star). Count the warm pixels directly.
    # The first test above is kept as it was, so nothing that was red stops being red.
    warm = ((px[:, 2] - px[:, 0]) - sky_rb > RED_CLUMP_MARGIN) & (px[:, 2] > 60)
    return int(warm.sum()) >= RED_CLUMP_MIN_PX
