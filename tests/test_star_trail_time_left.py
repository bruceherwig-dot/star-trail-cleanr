"""The Star Trail tab shows "about Xm left" beside its running timer (Francesco Gerardi, 2026-12-18).
It must be sensible with Gap Fill and hot pixel removal ticked, round up, and never lie at the ends."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SRC = (Path(__file__).resolve().parent.parent / "star_trail_cleanr.py").read_text(encoding="utf-8")


def _fn():
    m = re.search(r"def time_left_text\(.*?\n\n\nclass StarTrailPanel", SRC, re.S)
    ns = {}
    exec(m.group(0).rsplit("\n\n\nclass StarTrailPanel", 1)[0], ns)
    return ns["time_left_text"]


def test_early_on_it_uses_the_remembered_step_times():
    f = _fn()
    # a short remembered build is nearly done almost at once
    assert f(2, 0, 7) == "almost done"
    assert f(2, 0, 30) == "about 30s left"
    # Gap Fill + hot pixels ticked: remembered 150 s + 350 s = 500 s, 20 s in
    assert f(20, 3, 500) == "about 8m left"


def test_later_it_follows_the_real_pace():
    f = _fn()
    # 60 s in and 50 percent along means 120 s in all, 60 s left
    assert f(60, 50, 9999) == "about 1m left"
    # 100 s in and 25 percent along means 400 s in all, 300 s left
    assert f(100, 25, 9999) == "about 5m left"


def test_it_rounds_up_and_says_almost_done_at_the_end():
    f = _fn()
    assert f(61, 50, 0) == "about 2m left"      # 61 s left rounds UP
    assert f(115, 95, 0) == "almost done"
    assert f(30, 100, 50) == ""


def test_it_is_wired_into_the_running_timer():
    assert "time_left_text(elapsed, self._bar.value()" in SRC
    assert "self._plan_total = total_secs" in SRC


def test_remembered_step_times_are_per_frame_for_gap_fill_hot_pixels_and_the_rest():
    """A step timed on 700 frames must not overstate a 126-frame run, so each phase is
    remembered per frame and every ticked step (Gap Fill, saved frames, growing trail,
    hot pixels, the stack itself) is scaled by this run's frame count."""
    assert 'saved_secs[_k + "_pf"] = float(_v) / _nf' in SRC
    for key in ('_est(self._stack_key,', '_est("gapfill",', '_est("save",', '_est("accum",', '_est("hotpix",'):
        assert key in SRC, key


def test_the_progress_bar_is_styled_so_its_text_always_shows():
    """The Mac's built-in bar left the timer text invisible (2026-12-18). The Star Trail tab's bar
    now has its own style: dark text, a light track and a light fill."""
    i = SRC.index("# Styled by hand: the Mac's built-in bar left the timer")
    block = SRC[i:i + 900]
    assert "setStyleSheet" in block and "color: #1f2937" in block and "setFixedHeight" in block


def test_the_two_blue_setup_buttons_keep_a_margin_around_their_words():
    """Bruce, 2026-12-18: 'Open Cleaned Folder' and 'Star Trail & Timelapse' touched their edges."""
    for name in ("_setup_open_btn", "_setup_timelapse_btn"):
        i = SRC.index(f"self.{name} = QPushButton(")
        block = SRC[i:i + 700]
        assert "padding: 0 18px" in block and "font-size: 20px" in block, name
    assert "results_row.addWidget(self._setup_open_btn, 1)" in SRC      # they sit on the "Clean My Stars!" heading line (2026-12-23)
    assert "results_row.addWidget(self._setup_timelapse_btn, 1)" in SRC


def test_leftover_scratch_folders_are_purged_but_nothing_else():
    """A Stop kills the builder before it can tidy up (Bruce, 2026-12-18). Only our exact scratch
    folder names go; a person's own folders and files stay."""
    import os
    import tempfile
    m = re.search(r"def purge_scratch_folders\(.*?\n\n\ndef time_left_text", SRC, re.S)
    ns = {"os": os}
    exec(m.group(0).rsplit("\n\n\ndef time_left_text", 1)[0], ns)
    d = tempfile.mkdtemp()
    keep = ["gapfill_scratch", "gapfill_scratch_toolongname123", "my_stack_scratch_abcd1234",
            "photos", "STC_star_trail_comet.jpg"]
    gone = ["gapfill_scratch_pqeock82", "stack_scratch_7if09dbx", "gapfill_scratch_zgyu59ty"]
    for n in keep[:4] + gone:
        os.makedirs(os.path.join(d, n))
        open(os.path.join(d, n, "1.jpg"), "w").write("x")
    open(os.path.join(d, keep[4]), "w").write("x")
    assert ns["purge_scratch_folders"](d) == 3
    assert sorted(os.listdir(d)) == sorted(keep)
    assert ns["purge_scratch_folders"]("/no/such/folder") == 0


def test_scratch_is_purged_on_finish_or_stop_on_close_and_before_a_new_build():
    # a Stop kills the builder, which fires the finish handler, so three calls cover all four cases
    assert SRC.count("self._purge_scratch()") >= 3
