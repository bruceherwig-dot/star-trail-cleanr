"""The release watcher (scripts/watch_ci.py): decides what is GitHub's fault and what is ours.

These are the rules that stopped Bruce having to ask for updates and to nurse stalled Mac builds
(v3.27 to v3.29). Pure functions only; nothing here talks to GitHub.
"""
import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parent.parent / "scripts" / "watch_ci.py"
_spec = importlib.util.spec_from_file_location("watch_ci", _p)
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)


def test_github_upload_error_page_is_not_our_fault():
    assert w.is_outside_world_failure("##[error]<!DOCTYPE html>\n<!-- Hello future GitHubber")


def test_network_timeouts_are_not_our_fault():
    assert w.is_outside_world_failure("urllib.error.URLError: <urlopen error timed out>")
    assert w.is_outside_world_failure("The runner has received a shutdown signal")


def test_a_code_error_is_not_treated_as_outside_world():
    assert not w.is_outside_world_failure("ModuleNotFoundError: No module named 'skimage'")
    assert not w.is_outside_world_failure("AssertionError: smoke test failed")
    assert not w.is_outside_world_failure("")


def test_a_job_waiting_five_minutes_is_stalled_and_a_newer_one_is_not():
    now = 10_000
    seen = {"build-mac": now - 301, "publish-appcast": now - 60}
    assert w.stalled_jobs(seen, now) == ["build-mac"]
    assert w.stalled_jobs({"build-mac": now - 299}, now) == []


def test_release_is_not_shipped_until_all_five_release_jobs_are_green():
    green = [{"name": n, "status": "completed", "conclusion": "success"} for n in w.REQUIRED_FOR_RELEASE]
    assert w.missing_for_release(green) == []
    red = [dict(j) for j in green]
    red[3]["conclusion"] = "failure"          # publish-appcast-mirror
    assert w.missing_for_release(red) == ["publish-appcast-mirror"]
    assert "sync-changelog" in w.missing_for_release(green[:-1])


def test_a_cancelled_job_with_no_steps_never_got_a_runner():
    assert w.never_started({"name": "build-mac", "conclusion": "cancelled", "steps": []})
    assert not w.never_started({"name": "build-mac", "steps": [{"name": "Build"}]})


def test_bad_jobs_lists_only_finished_failures():
    jobs = [
        {"name": "a", "status": "completed", "conclusion": "success"},
        {"name": "b", "status": "completed", "conclusion": "cancelled"},
        {"name": "c", "status": "in_progress", "conclusion": ""},
        {"name": "d", "status": "completed", "conclusion": "failure"},
    ]
    assert [j["name"] for j in w.bad_jobs(jobs)] == ["b", "d"]
