"""A trail's mask held as the small piece it covers, plus where that piece sits.

A finished trail used to be a whole-frame mask, one per trail, kept for the whole
20-frame batch until repair had run: on a busy 22 MP set that was 17.5 GB of a
30.7 GB peak, nearly all of it empty (measured 2026-12-04). A BoxMask holds only
the box with the trail in it. Whoever needs the whole frame draws it for as long
as it is needed (`full()`, or `paste` into a buffer it reuses).
"""
import numpy as np


class BoxMask:
    """`piece` is a 2-D mask (0 = not trail) whose top-left corner is at row r0,
    column c0 of a frame of size `shape`. Everything outside the piece is 0. The
    piece may be empty (zero size) for a mask with nothing in it."""
    __slots__ = ("piece", "r0", "c0", "shape")

    def __init__(self, piece, r0, c0, shape):
        self.piece = piece
        self.r0 = int(r0)
        self.c0 = int(c0)
        self.shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def from_full(cls, mask):
        """The tightest piece of a whole-frame mask (a copy, so the frame can go)."""
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size == 0:
            return cls(np.zeros((0, 0), mask.dtype), 0, 0, mask.shape)
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        cols = np.flatnonzero(mask[r0:r1].any(axis=0))
        c0, c1 = int(cols[0]), int(cols[-1]) + 1
        return cls(mask[r0:r1, c0:c1].copy(), r0, c0, mask.shape)

    @property
    def slices(self):
        """The (rows, columns) slices of the frame the piece covers."""
        ph, pw = self.piece.shape
        return slice(self.r0, self.r0 + ph), slice(self.c0, self.c0 + pw)

    @property
    def nbytes(self):
        return self.piece.nbytes

    def any(self):
        return bool(self.piece.any())

    def full(self):
        """A new whole-frame mask with these pixels."""
        out = np.zeros(self.shape, self.piece.dtype)
        out[self.slices] = self.piece
        return out

    def paste(self, buffer):
        """Write the piece into a whole-frame buffer that is all zero."""
        buffer[self.slices] = self.piece

    def clear(self, buffer):
        """Undo paste(), leaving the buffer all zero again."""
        buffer[self.slices] = 0

    def union(self, other):
        """A new BoxMask holding the larger value of the two at every pixel."""
        if other.piece.size == 0:
            return BoxMask(self.piece.copy(), self.r0, self.c0, self.shape)
        if self.piece.size == 0:
            return BoxMask(other.piece.copy(), other.r0, other.c0, other.shape)
        r0 = min(self.r0, other.r0)
        c0 = min(self.c0, other.c0)
        r1 = max(self.r0 + self.piece.shape[0], other.r0 + other.piece.shape[0])
        c1 = max(self.c0 + self.piece.shape[1], other.c0 + other.piece.shape[1])
        out = np.zeros((r1 - r0, c1 - c0), self.piece.dtype)
        for m in (self, other):
            a = out[m.r0 - r0:m.r0 - r0 + m.piece.shape[0], m.c0 - c0:m.c0 - c0 + m.piece.shape[1]]
            np.maximum(a, m.piece, out=a)
        return BoxMask(out, r0, c0, self.shape)
