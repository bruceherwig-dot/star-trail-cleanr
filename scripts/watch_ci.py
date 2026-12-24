#!/usr/bin/env python3
"""Watch a Star Trail CleanR release build, and fix the failures that are not our fault.

Run it through `bash scripts/watch_ci.sh` (the standard entry point). It watches one run of
build.yml and stays SILENT while things are running. It prints only:
  - one start line,
  - each thing it did to heal the run (cancel + rerun a stalled job, rerun a failed job),
  - one final line.

What it heals by itself (up to MAX_HEALS times in total):
  1. A job that has waited QUEUED for STALL_SECONDS (5 minutes) with no runner (the Apple Silicon
     Mac stall on v3.27 to v3.29): it cancels the run and reruns the cancelled and failed jobs.
  2. A job GitHub cancelled with no steps run (no runner ever came).
  3. A failed job whose log shows an outside-world error, not a code error (GitHub upload returned
     a web error page, a network timeout, a runner that lost contact). It reruns the failed jobs.

What it never heals: a job that failed for a reason in our code. It stops and says which job.

For a release tag it only says "shipped" when release, mirror-installers, publish-appcast,
publish-appcast-mirror and sync-changelog are all green. A green build alone is not "shipped".

Exit codes: 0 = shipped (or, for a non-release run, succeeded), 1 = needs a human (printed why),
2 = still running when --max-minutes ran out (not a failure).
"""
import json
import re
import subprocess
import sys
import time

REPO = "bruceherwig-dot/star-trail-cleanr"
WORKFLOW = "build.yml"
STALL_SECONDS = 5 * 60
MAX_HEALS = 3
POLL_SECONDS = 45

# A release is only "shipped" when all of these finished green.
REQUIRED_FOR_RELEASE = [
    "release",
    "mirror-installers",
    "publish-appcast",
    "publish-appcast-mirror",
    "sync-changelog",
]

# Signs in a failed job's log that the failure came from outside our code.
OUTSIDE_WORLD_PATTERNS = [
    r"<!DOCTYPE html>",                     # GitHub answered an upload with a web error page
    r"urlopen error timed out",
    r"Connection reset by peer",
    r"Connection timed out",
    r"Bad Gateway",
    r"Service Unavailable",
    r"Gateway Time-?out",
    r"received a shutdown signal",
    r"lost communication with the server",
    r"The operation was canceled",
    r"Failed to download action",
    r"TLS handshake timeout",
]
_OUTSIDE = re.compile("|".join(OUTSIDE_WORLD_PATTERNS), re.IGNORECASE)

BAD_CONCLUSIONS = ("failure", "cancelled", "timed_out", "startup_failure")


def is_outside_world_failure(log_text):
    """True when a failed job's log looks like GitHub or the network, not our code."""
    return bool(_OUTSIDE.search(log_text or ""))


def stalled_jobs(queued_since, now, stall_seconds=STALL_SECONDS):
    """Names of jobs that have been queued for at least stall_seconds. queued_since: name -> time."""
    return sorted(n for n, t in queued_since.items() if now - t >= stall_seconds)


def missing_for_release(jobs):
    """Release jobs that are not green. jobs: list of {name, status, conclusion}."""
    by_name = {j["name"]: j for j in jobs}
    out = []
    for name in REQUIRED_FOR_RELEASE:
        j = by_name.get(name)
        if not j or j.get("status") != "completed" or j.get("conclusion") != "success":
            out.append(name)
    return out


def bad_jobs(jobs):
    return [j for j in jobs if j.get("status") == "completed" and j.get("conclusion") in BAD_CONCLUSIONS]


def never_started(job):
    """A job that finished without running a single step (no runner ever came)."""
    return not job.get("steps")


def gh(*args, check=True):
    p = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip())
    return p.stdout


def run_info(run_id):
    return json.loads(gh("run", "view", str(run_id), "--repo", REPO,
                         "--json", "status,conclusion,headBranch,headSha,url,jobs"))


def say(msg):
    print("%s  %s" % (time.strftime("%H:%M"), msg), flush=True)


def wait_until_completed(run_id, seconds=240):
    end = time.time() + seconds
    while time.time() < end:
        if run_info(run_id)["status"] == "completed":
            return True
        time.sleep(5)
    return False


def heal(run_id, reason, dry_run):
    say("HEAL: %s" % reason)
    if dry_run:
        say("(dry run: would cancel if still running, then rerun the failed jobs)")
        return True
    if run_info(run_id)["status"] != "completed":
        gh("run", "cancel", str(run_id), "--repo", REPO, check=False)
        if not wait_until_completed(run_id):
            say("The run would not finish cancelling.")
            return False
    gh("run", "rerun", str(run_id), "--repo", REPO, "--failed")
    end = time.time() + 90
    while time.time() < end:          # wait for GitHub to show the run as running again
        if run_info(run_id)["status"] != "completed":
            break
        time.sleep(3)
    return True


def main(argv):
    run_id = ""
    max_minutes = 0
    dry_run = False
    args = list(argv)
    while args:
        a = args.pop(0)
        if a == "--max-minutes":
            max_minutes = int(args.pop(0))
        elif a.startswith("--max-minutes="):
            max_minutes = int(a.split("=", 1)[1])
        elif a == "--dry-run":
            dry_run = True
        elif a.isdigit():
            run_id = a
        else:
            print("Unknown argument: %s (expected a run number, --max-minutes N or --dry-run)" % a)
            return 1

    if not run_id:
        out = json.loads(gh("run", "list", "--repo", REPO, "--workflow", WORKFLOW,
                            "--limit", "1", "--json", "databaseId"))
        if not out:
            print("No runs of %s found." % WORKFLOW)
            return 1
        run_id = str(out[0]["databaseId"])

    info = run_info(run_id)
    tag = info["headBranch"]
    is_release = tag.startswith("v")
    say("Watching %s at %s (run %s). Quiet until something needs doing, then one final line."
        % (tag, info["headSha"][:7], run_id))

    start = time.time()
    heals = 0
    queued_since = {}
    while True:
        try:
            info = run_info(run_id)
        except RuntimeError as e:
            say("gh error, will retry: %s" % e)
            time.sleep(POLL_SECONDS)
            continue
        jobs = info["jobs"]
        now = time.time()

        if info["status"] == "completed":
            if info["conclusion"] == "success":
                if is_release:
                    missing = missing_for_release(jobs)
                    if missing:
                        say("NOT SHIPPED: green run but these release jobs are not green: %s"
                            % ", ".join(missing))
                        return 1
                    say("SHIPPED %s: installers built, release published, mirror, both update feeds "
                        "and the changelog sync are all green. (healed %d time%s)"
                        % (tag, heals, "" if heals == 1 else "s"))
                else:
                    say("Build succeeded (not a release tag). (healed %d time%s)"
                        % (heals, "" if heals == 1 else "s"))
                return 0
            bad = bad_jobs(jobs)
            names = ", ".join(j["name"] for j in bad) or "none listed"
            outside = [j for j in bad if j["conclusion"] == "cancelled" and never_started(j)]
            others = [j for j in bad if j not in outside]
            reason_ok = True
            if others:
                try:
                    log = gh("run", "view", run_id, "--repo", REPO, "--log-failed", check=False)
                except RuntimeError:
                    log = ""
                reason_ok = is_outside_world_failure(log)
            if not bad or not reason_ok:
                say("NEEDS YOU: %s failed for a reason that looks like our code, not GitHub. Log: %s"
                    % (names, info["url"]))
                return 1
            if heals >= MAX_HEALS:
                say("NEEDS YOU: still failing after %d automatic reruns (%s). %s"
                    % (heals, names, info["url"]))
                return 1
            heals += 1
            if not heal(run_id, "%s failed from outside our code; rerunning (try %d of %d)"
                        % (names, heals, MAX_HEALS), dry_run):
                return 1
            if dry_run:
                return 1
            queued_since.clear()
            continue

        # Still running: look for jobs stuck waiting for a runner.
        current = {j["name"] for j in jobs if j.get("status") == "queued"}
        for n in list(queued_since):
            if n not in current:
                del queued_since[n]
        for n in current:
            queued_since.setdefault(n, now)
        stuck = stalled_jobs(queued_since, now)
        if stuck:
            if heals >= MAX_HEALS:
                say("NEEDS YOU: %s still has no runner after %d reruns. %s"
                    % (", ".join(stuck), heals, info["url"]))
                return 1
            heals += 1
            if not heal(run_id, "%s waited 5 minutes for a runner; cancelling and rerunning (try %d of %d)"
                        % (", ".join(stuck), heals, MAX_HEALS), dry_run):
                return 1
            if dry_run:
                return 1
            queued_since.clear()
            continue

        if max_minutes and now - start >= max_minutes * 60:
            say("Still running after %d minutes (not a failure)." % max_minutes)
            return 2
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
