"""Start the TA history check (ta_scan.py, about an hour) from the web UI and report on it:
one run at a time (a lock file with the pid and its start time), never during a chunked
training run, progress read from the scan's own log."""
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = os.path.join(BASE, "ta_scan.lock")
LOG = os.path.join(BASE, "logs", "ta_scan_ui.log")
JOBS = os.environ.get("GTRADE_TA_JOBS", "5")
_START = threading.Lock()       # two tabs pressing the button together start one scan


def _training_active():
    import data_engine
    return data_engine._training_looks_active()[0]


def _read_lock():
    try:
        with open(LOCK, encoding="utf-8") as f:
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


def status():
    lock = _read_lock()
    running = bool(lock) and _alive(lock)
    if lock and not running:
        try:
            os.remove(LOCK)
        except OSError:
            pass
    done = total = None
    error = None
    try:
        with open(LOG, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        m = re.match(r"\[ta_scan\] progress (\d+)/(\d+)", ln)
        if m:
            done, total = int(m[1]), int(m[2])
    if any(ln.startswith("Traceback") for ln in lines):
        error = next((ln for ln in reversed(lines) if ln.strip()), None)
    # the scan's own last line: progress N/N is printed before the pooled stage and the write
    finished = any(ln.startswith("[ta_scan] done") for ln in lines)
    return {"running": running, "started": (lock or {}).get("started") if running else None,
            "done": done, "total": total, "error": error, "finished": finished,
            "stopped": bool(lines) and not running and not finished and not error, "log": LOG}


def start():
    """(started, why not)."""
    with _START:
        if status()["running"]:
            return False, "a scan is already running"
        if _training_active():
            return False, "a training run is active: start the scan after it"
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        # no console of its own, and none for the pool's workers (DETACHED_PROCESS gave each
        # worker a visible window and lost their "refused" lines)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(LOG, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", "ta_scan.py", "--jobs", JOBS], cwd=BASE,
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            import psutil
            created = psutil.Process(proc.pid).create_time()
        except Exception:
            created = None
        with open(LOCK, "w", encoding="utf-8") as f:
            json.dump({"pid": proc.pid, "created": created,
                       "started": datetime.now().strftime("%Y-%m-%d %H:%M")}, f)
        return True, ""
