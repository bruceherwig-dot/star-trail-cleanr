"""The "before" side of the before/after uses only the frames the run cleaned.

THE BUG THIS EXISTS FOR (2026-12-13). Bruce cleaned 22 frames of a 1,560-frame
folder (borrego_springs_1). Cleaning took 49 s, then the screen sat on "Finishing
your star trail and video..." for another 2m 20s: the before-stack builder read
EVERY original in the folder, twice each, because it started before the run had
settled its frame list. The "before" picture also showed 1,560 frames of trails
against 22 cleaned ones, so the comparison did not match.

Now the run sends its exact frame list (CleanerWorker.frames_planned), the window
hands it to the stacker thread, and build_before stacks only those originals,
through the same listing as the cleaned side (one per shot, same test-shot skip).
"""
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

GUI = (REPO / "star_trail_cleanr.py").read_text(encoding="utf-8")


def _folder(n):
    import cv2
    d = Path(tempfile.mkdtemp())
    for i in range(n):
        img = np.full((40, 60, 3), 20, np.uint8)
        img[20, i % 60] = 250
        cv2.imwrite(str(d / f"IMG_{4000 + i}.jpg"), img)
    return d


def test_before_stack_reads_only_the_run_frames():
    import make_share_clip as msc
    from modules.share_stacker import ShareStacker
    orig = _folder(60)
    run = sorted(str(p) for p in orig.glob("*.jpg"))[10:32]          # a 22-frame test run
    st = ShareStacker(str(orig), str(orig / "cleaned"), want_video=False,
                      want_original_star=True)
    st.build_before(run_frames=run)
    wanted = set(run)
    same_as_cleaned_side = msc._list_frames(str(orig), keep=lambda p: p in wanted)
    assert st.before_frames_read == len(same_as_cleaned_side), \
        "the before side goes through the same listing (and test-shot skip) as the cleaned side"
    assert st.before_frames_read <= 22, \
        f"read {st.before_frames_read} originals for a 22-frame run"


def test_without_a_list_the_whole_folder_is_still_stacked():
    """The fallback (no list ever arrived) keeps the old behaviour, so nothing breaks."""
    import make_share_clip as msc
    from modules.share_stacker import ShareStacker
    orig = _folder(30)
    st = ShareStacker(str(orig), str(orig / "cleaned"), want_video=False,
                      want_original_star=True)
    st.build_before()
    assert st.before_frames_read == len(msc._list_frames(str(orig)))


def test_the_run_sends_its_list_and_the_window_forwards_it():
    i_manifest = GUI.index("write_manifest(_mf.name, frames)")
    i_emit = GUI.index("self.frames_planned.emit(")
    assert i_manifest < i_emit, "the list is sent once it is settled, next to the manifest"
    assert "self.worker.frames_planned.connect(self._on_frames_planned)" in GUI
    assert re.search(r"def _on_frames_planned\(self, frames\):[\s\S]{0,400}set_run_frames\(frames\)", GUI)


def test_the_stacker_thread_waits_for_the_list_before_building():
    body = GUI[GUI.index("class ShareStackThread"):GUI.index("class ShareRenderThread")]
    i_wait = body.index('msg[0] == "frames"')
    i_build = body.index("build_before(should_abort=self._abort_check,")
    assert i_wait < i_build
    assert "run_frames=run_frames" in body
    assert "timeout=60" in body, "never hang: fall back to the whole folder if no list arrives"
