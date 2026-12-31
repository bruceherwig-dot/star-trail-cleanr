"""Email Support (Settings): the person's note plus their latest logs, sent to our
server, which emails it on with their address as the reply-to.

Unlike the anonymous usage report, this is sent only when the person presses
Send, carries their email address, and includes log files (which hold folder
names). It always reports whether it went through: no silent failure.
"""
import datetime
import glob
import json
import os
import urllib.request

from modules import usage_report

ENDPOINT = "https://api.startrailcleanr.com/support.php"
_TIMEOUT_S = 30
_MAX_LOG_BYTES = 150_000        # the end of a log is the part that matters

# The newest of each of these in the cleaned folder's STC Extras, then the app's own.
_RUN_LOGS = ("star_log_*.txt", "turbo_log_*.txt", "startrail_log_*.txt", "timelapse_log_*.txt")
_APP_LOGS = ("app_errors.log", "last_run_progress.log")


def _tail(path):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - _MAX_LOG_BYTES))
        return f.read().decode("utf-8", "replace")


def gather_logs(workspaces, app_dir=None):
    """[{"name", "text"}] for the newest log of each kind across the `workspaces`
    (STC Extras folders), plus the app's error and progress logs."""
    app_dir = app_dir or os.path.join(os.path.expanduser("~"), ".star_trail_cleanr")
    paths = []
    for pattern in _RUN_LOGS:
        found = []
        for ws in workspaces:
            if ws and os.path.isdir(ws):
                found += glob.glob(os.path.join(glob.escape(ws), pattern))
                found += glob.glob(os.path.join(glob.escape(ws), "Archive", pattern))
        if found:
            paths.append(max(found, key=os.path.getmtime))
    paths += [os.path.join(app_dir, n) for n in _APP_LOGS]
    logs = []
    for p in paths:
        try:
            logs.append({"name": os.path.basename(p), "text": _tail(p)})
        except OSError:
            pass        # not written yet, or unreadable: send what there is
    return logs


def write_job_log(workspace, kind, outcome, lines):
    """A short log for one star trail or timelapse job: <kind>_log_<date_time>.txt.
    Never writes over an older one."""
    now = datetime.datetime.now()
    os.makedirs(workspace, exist_ok=True)
    stem = os.path.join(workspace, f"{kind}_log_{now:%Y-%m-%d_%H-%M-%S}")
    path, n = stem + ".txt", 2
    while os.path.exists(path):
        path, n = f"{stem}_{n}.txt", n + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join([f"{kind} {now:%Y-%m-%d %H:%M:%S}: {outcome}"] + list(lines)) + "\n")
    return path


def send(email, message, facts, logs):
    """POST the note. Returns True only when the server says it mailed it."""
    secret = usage_report._get_secret()
    if not secret:
        return False
    body = json.dumps({"email": email, "message": message, "facts": facts,
                       "logs": logs}).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT, data=body, method="POST",
        headers={"Content-Type": "application/json", "X-STC-Key": secret,
                 "User-Agent": "StarTrailCleanR-Support"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S,
                                    context=usage_report._ssl_context()) as resp:
            return resp.status == 200 and resp.read().strip() == b"sent"
    except Exception:
        return False
