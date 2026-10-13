"""The web UI starts the TA history check: one at a time, never during training, with its
progress read from the scan's own log."""
import json

import pytest

from core.ta import scan_runner as sr


@pytest.fixture
def where(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "LOCK", str(tmp_path / "ta_scan.lock"))
    monkeypatch.setattr(sr, "LOG", str(tmp_path / "ta_scan_ui.log"))
    monkeypatch.setattr(sr, "_training_active", lambda: False)
    started = []

    class FakeProc:
        pid = 4242

    def popen(cmd, **kw):
        started.append(cmd)
        return FakeProc()
    monkeypatch.setattr(sr.subprocess, "Popen", popen)
    monkeypatch.setattr(sr, "_alive", lambda lock: lock.get("pid") == 4242)
    return tmp_path, started


def test_a_scan_starts_once_and_a_second_start_is_refused_while_it_runs(where):
    _tmp, started = where
    ok, _why = sr.start()
    assert ok and len(started) == 1 and "ta_scan.py" in " ".join(started[0])
    ok2, why2 = sr.start()
    assert not ok2 and "running" in why2 and len(started) == 1
    assert sr.status()["running"]


def test_a_lock_left_by_a_dead_process_is_cleared(where):
    tmp, started = where
    (tmp / "ta_scan.lock").write_text(json.dumps({"pid": 1, "started": "x"}))
    assert not sr.status()["running"]
    ok, _ = sr.start()
    assert ok and len(started) == 1


def test_no_scan_starts_during_training(where, monkeypatch):
    _tmp, started = where
    monkeypatch.setattr(sr, "_training_active", lambda: True)
    ok, why = sr.start()
    assert not ok and "training" in why and not started


def test_progress_and_the_last_error_come_from_the_log(where):
    tmp, _ = where
    (tmp / "ta_scan_ui.log").write_text(
        "[ta_scan] progress 25/847\n[ta_scan] NOVO refused: broken\n[ta_scan] progress 50/847\n"
        "Traceback (most recent call last):\nValueError: boom\n")
    st = sr.status()
    assert st["done"] == 50 and st["total"] == 847
    assert st["error"] == "ValueError: boom"


def test_the_lock_holds_only_for_the_process_that_was_started(monkeypatch):
    import psutil

    class P:
        def __init__(self, pid):
            if pid != 7:
                raise psutil.NoSuchProcess(pid)

        def create_time(self):
            return 1000.0
    monkeypatch.setattr(psutil, "Process", P)
    assert sr._alive({"pid": 7, "created": 1000.5})
    assert not sr._alive({"pid": 7, "created": 5.0})        # the pid was reused by another process
    assert not sr._alive({"pid": 8, "created": 1000.0})
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: pid == 7)
    assert sr._alive({"pid": 7, "created": None})           # start time unknown: the pid decides


def test_a_run_counts_as_finished_only_with_the_scans_own_last_line(where):
    tmp, _ = where
    log = tmp / "ta_scan_ui.log"
    log.write_text("[ta_scan] progress 847/847\n")          # killed in the pooled stage
    st = sr.status()
    assert not st["finished"] and st["done"] == 847
    log.write_text("[ta_scan] progress 847/847\n[ta_scan] done\n")
    assert sr.status()["finished"]


def test_the_scan_runs_without_console_windows(where, monkeypatch):
    seen = {}
    monkeypatch.setattr(sr.subprocess, "Popen", lambda cmd, **kw: seen.update(kw) or type("P", (), {"pid": 4242})())
    monkeypatch.setattr(sr.os, "name", "nt")
    sr.start()
    assert seen["creationflags"] & sr.subprocess.CREATE_NO_WINDOW
    assert not seen["creationflags"] & sr.subprocess.DETACHED_PROCESS
