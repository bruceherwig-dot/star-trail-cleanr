"""The TURBO log (modules/turbo_log.py): one per run, finished, failed or stopped, saved in
<cleaned>/STC Extras under its own name so it never pushes a DEEP CLEAN Star Log away."""
import datetime
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_fast_preview import _night, _window_for_done_tests


def _logs(cleaned):
    return sorted(Path(cleaned, "STC Extras").glob("turbo_log_*.txt"))


def _start(w, done=4, total=9):
    w._fast_run = {"start": datetime.datetime.now(), "done": done, "total": total,
                   "folder": w._fast_folder, "output": w._fast_output}


def test_the_real_worker_reports_its_timings_and_the_log_shows_them():
    import json
    import subprocess
    from modules import turbo_log
    from modules.frame_list import write_manifest
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        paths, _ = _night(td)
        write_manifest(str(td / "list.txt"), paths)
        run = subprocess.run([sys.executable, str(REPO / "fast_preview.py"), "--manifest", str(td / "list.txt"),
                              "--folder", str(td), "--output", str(td / "out")],
                             capture_output=True, text=True, timeout=200)
        assert run.returncode == 0, run.stdout + run.stderr
        sent = [l for l in run.stdout.splitlines() if l.startswith("FASTPREVIEW_STATS ")]
        stats = json.loads(sent[-1].split(" ", 1)[1])
        for name in ("turbo.load", "turbo.find", "turbo.remove_and_stack", "turbo.save"):
            assert name in stats["steps"], (name, list(stats["steps"]))
        assert stats["frames"] == 9 and stats["width"] == 1500 and stats["mask"] is False
        text = "\n".join(turbo_log.render(
            start=datetime.datetime.now(), seconds=75, outcome="Finished", header=[],
            photo_folder="in", output_folder="out", camera={}, done=9, total=9, stats=stats))
        for words in ("Finding trails", "Reading photos", "1m 15s", "1500 x 1000, 8-bit", "turbo.noise"):
            assert words in text, (words, text)


def test_finished_failed_and_stopped_runs_each_write_a_log():
    import qt_offscreen
    for how in ("finished", "failed", "stopped"):
        S, app, w, tmp = _window_for_done_tests()
        try:
            _start(w)
            if how == "finished":
                w._on_fast_done(str(tmp / "TURBO.jpg"), "5")
            elif how == "failed":
                w._on_fast_failed("something broke")
            else:
                w._stop_fast_preview()
            logs = _logs(w._fast_output)
            assert len(logs) == 1, (how, logs)
            text = logs[0].read_text(encoding="utf-8")
            if how == "finished":
                assert "Finished" in text and "9 of 9" in text and "_TURBO_" in text, text
            elif how == "failed":
                assert "Did not finish" in text and "something broke" in text and "4 of 9" in text, text
            else:
                assert "Stopped by you" in text and "4 of 9" in text, text
        finally:
            qt_offscreen.join_qt_threads(w, app)


def test_a_log_that_cannot_be_written_stops_nothing():
    import qt_offscreen
    S, app, w, tmp = _window_for_done_tests()
    try:
        blocker = Path(tempfile.mkdtemp()) / "afile"
        blocker.write_text("in the way")
        w._fast_output = str(blocker / "sub")
        _start(w)
        w._on_fast_failed("something broke")
        assert "did not finish" in w._error_label.text()
    finally:
        qt_offscreen.join_qt_threads(w, app)


def test_turbo_logs_are_tidied_without_moving_the_deep_clean_log():
    from modules.workspace import archive_old_logs
    with tempfile.TemporaryDirectory() as td:
        names = ["star_log_2026-12-01_10-00-00.txt", "turbo_log_2026-12-02_10-00-00.txt",
                 "turbo_log_2026-12-03_10-00-00.txt", "turbo_log_2026-12-03_10-00-00_2.txt"]
        for n in names:
            Path(td, n).write_text("x")
        archive_old_logs(td)
        assert sorted(p.name for p in Path(td).glob("*.txt")) == [names[0], names[3]]
        assert sorted(p.name for p in Path(td, "Archive").iterdir()) == names[1:3]
