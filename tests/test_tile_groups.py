"""The detector sends tiles to the graphics chip in small groups and survives running out of memory.

Sentry PYTHON-1A (2026-11-30): a 16 GB MacBook Air on 42 MP Sony RAW frames died with
"MPS backend out of memory" because every tile of a frame (about 176) went to the chip in
one load. These tests use a stand-in model that runs out of memory above a set load size,
so they need no real model or graphics chip.
"""
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from modules import detect_pipeline as dp          # noqa: E402
from modules import step_timer                     # noqa: E402


class FakeYolo:
    """Returns each tile's own label; raises the Apple out-of-memory error above `limit` tiles."""

    def __init__(self, limit, cpu_ok=True):
        self.limit = limit
        self.cpu_ok = cpu_ok
        self.loads = []          # (size, device)

    def predict(self, source, conf, verbose, imgsz, device=None):
        self.loads.append((len(source), device))
        if device != "cpu" and len(source) > self.limit:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 8.78 GiB). "
                               "Tried to allocate 1.57 GiB on shared pool.")
        return [f"r{t}" for t in source]


def test_tiles_go_in_groups_and_keep_their_order():
    y = FakeYolo(limit=10_000)
    out = dp._predict_tiles(y, list(range(176)), 0.25, 640)
    assert out == [f"r{i}" for i in range(176)]
    assert max(n for n, _ in y.loads) == dp.TILE_GROUP
    assert sum(n for n, _ in y.loads) == 176


def test_out_of_memory_shrinks_the_group_and_loses_no_tile():
    y = FakeYolo(limit=3)
    out = dp._predict_tiles(y, list(range(50)), 0.25, 640)
    assert out == [f"r{i}" for i in range(50)]
    assert all(d is None for _, d in y.loads)          # stayed on the graphics chip
    assert y.loads[-1][0] <= 3


def test_one_tile_too_big_moves_to_the_processor():
    step_timer.reset()
    y = FakeYolo(limit=0)
    out = dp._predict_tiles(y, list(range(5)), 0.25, 640)
    assert out == [f"r{i}" for i in range(5)]
    assert any(d == "cpu" for _, d in y.loads)
    first_cpu = next(k for k, (_, d) in enumerate(y.loads) if d == "cpu")
    assert all(d == "cpu" for _, d in y.loads[first_cpu:])   # switched once, stayed switched
    counts = step_timer.snapshot()
    assert "gpu_out_of_memory_moved_to_processor" in str(counts)


def test_other_errors_are_not_swallowed():
    class Broken:
        def predict(self, **kw):
            raise ValueError("bad tile")
    try:
        dp._predict_tiles(Broken(), [1, 2], 0.25, 640)
    except ValueError:
        return
    raise AssertionError("a non-memory error must still stop the run")


def test_cuda_out_of_memory_is_recognised():
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    assert dp._is_gpu_out_of_memory(OutOfMemoryError("CUDA out of memory"))
    assert dp._is_gpu_out_of_memory(RuntimeError("MPS backend out of memory"))
    assert not dp._is_gpu_out_of_memory(RuntimeError("shape mismatch"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
