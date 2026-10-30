"""Start a long TA job from the web UI and report on it: the daily history check
(ta_scan.py, about an hour), the hourly one (ta_scan_hourly.py, about 25 minutes) and the
hourly bar update (intraday_fetch.py --top-up). One run of each at a time (a lock file with
the pid and its start time), no scan during a chunked training run, progress read from the
job's own log."""
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(BASE, "logs")
JOBS_N = os.environ.get("GTRADE_TA_JOBS", "5")
# kind: (command, progress line -> (done, total), the job's own last line, refused in training)
JOBS = {
    "ta": (["ta_scan.py", "--jobs", JOBS_N], r"\[ta_scan\] progress (\d+)/(\d+)", "[ta_scan] done", True),
    "ta1h": (["ta_scan_hourly.py", "--jobs", JOBS_N], r"\[ta_scan\] progress (\d+)/(\d+)", "[ta_scan] done", True),
    "topup": (["intraday_fetch.py", "--top-up"], r"\[(\d+)/(\d+)\]", "mode top_up:", False),
    "rl": (["train_rl.py"], r"\[train_rl\] step (\d+)/(\d+)", "[train_rl] done", True),
}
# Windows process flags by value: the names exist in subprocess only on Windows, and the
# tests run this path on Linux CI too
NEW_PROCESS_GROUP, NO_WINDOW, DETACHED = 0x00000200, 0x08000000, 0x00000008
_START = threading.Lock()       # two tabs pressing the button together start one job


def _paths(kind):
    """(lock file, log file) of a job; "ta" keeps the names it had before the others came."""
    stem = "ta_scan" if kind == "ta" else "ta_job_" + kind
    return os.path.join(BASE, stem + ".lock"), os.path.join(LOGS, stem + "_ui.log")


def _training_active():
    import data_engine
    return data_engine._training_looks_active()[0]


def _read_lock(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _alive(lock):
    """The locked pid still runs AND is the process we started (a reused pid is not)."""
    import psutil
    try:
        if lock.get("created") is None:       # its start time could not be read: the pid decides
            return psutil.pid_exists(lock["pid"])
        return abs(psutil.Process(lock["pid"]).create_time() - lock["created"]) < 2
    except (psutil.Error, KeyError, TypeError):
        return False


def status(kind="ta"):
    _cmd, progress, last_line, _guard = JOBS[kind]
    lock_path, log_path = _paths(kind)
    lock = _read_lock(lock_path)
    running = bool(lock) and _alive(lock)
    if lock and not running:
        try:
            os.remove(lock_path)
        except OSError:
            pass
    done = total = None
    error = None
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        m = re.match(progress, ln)
        if m:
            done, total = int(m[1]), int(m[2])
    if any(ln.startswith("Traceback") for ln in lines):
        error = next((ln for ln in reversed(lines) if ln.strip()), None)
    # the job's own last line: a scan prints progress N/N before its pooled stage and write
    finished = any(ln.startswith(last_line) for ln in lines)
    stage = "verdicts" if any(ln.startswith("[ta_scan] verdicts") for ln in lines) else None
    return {"kind": kind, "running": running, "started": (lock or {}).get("started") if running else None,
            "done": done, "total": total, "stage": stage, "error": error, "finished": finished,
            "stopped": bool(lines) and not running and not finished and not error, "log": log_path}


def start(kind="ta"):
    """(started, why not)."""
    cmd, _progress, _last, guard = JOBS[kind]
    lock_path, log_path = _paths(kind)
    with _START:
        if status(kind)["running"]:
            return False, "it is already running"
        if guard and _training_active():
            return False, "a training run is active: start the scan after it"
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        # no console of its own, and none for a pool's workers (DETACHED_PROCESS gave each
        # worker a visible window and lost their "refused" lines)
        flags = (NEW_PROCESS_GROUP | NO_WINDOW) if os.name == "nt" else 0
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=BASE,
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            import psutil
            created = psutil.Process(proc.pid).create_time()
        except Exception:
            created = None
        with open(lock_path, "w", encoding="utf-8") as f:
            json.dump({"pid": proc.pid, "created": created,
                       "started": datetime.now().strftime("%Y-%m-%d %H:%M")}, f)
        return True, ""
