"""The web UI starts the TA history check: one at a time, never during training, with its
progress read from the scan's own log."""
import json

import pytest

from core.ta import scan_runner as sr


@pytest.fixture
def where(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE", str(tmp_path))
    monkeypatch.setattr(sr, "LOGS", str(tmp_path))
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
    assert seen["creationflags"] & sr.NO_WINDOW and seen["creationflags"] & sr.NEW_PROCESS_GROUP
    assert not seen["creationflags"] & sr.DETACHED


def test_the_flag_values_are_windows_own():
    import subprocess
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        assert (sr.NO_WINDOW, sr.NEW_PROCESS_GROUP, sr.DETACHED) == (
            subprocess.CREATE_NO_WINDOW, subprocess.CREATE_NEW_PROCESS_GROUP, subprocess.DETACHED_PROCESS)


def test_each_job_has_its_own_lock_and_command(where):
    _tmp, started = where
    assert sr.start("ta1h")[0] and sr.start("topup")[0] and sr.start("ta")[0]
    cmds = [" ".join(c) for c in started]
    assert "ta_scan_hourly.py" in cmds[0] and "intraday_fetch.py --top-up" in cmds[1] and "ta_scan.py" in cmds[2]
    assert not sr.start("ta1h")[0] and len(started) == 3
    assert len({sr._paths(k)[0] for k in sr.JOBS}) == len(sr.JOBS) and len({sr._paths(k)[1] for k in sr.JOBS}) == len(sr.JOBS)


def test_the_bar_update_runs_during_training_but_a_scan_does_not(where, monkeypatch):
    _tmp, started = where
    monkeypatch.setattr(sr, "_training_active", lambda: True)
    assert sr.start("topup")[0]
    assert not sr.start("ta1h")[0] and len(started) == 1


def test_the_bar_update_reports_progress_and_its_own_last_line(where):
    tmp, _ = where
    log = tmp / "ta_job_topup_ui.log"
    log.write_text("[1/847] VIX          12 rows|[2/847] DXY          skip|".replace("|", chr(10)))
    st = sr.status("topup")
    assert (st["done"], st["total"], st["finished"]) == (2, 847, False)
    log.write_text("[847/847] ZVEZ         3 rows||mode top_up: 800 fetched, 47 skipped, 0 error(s)|".replace("|", chr(10)))
    assert sr.status("topup")["finished"]


def test_the_pooled_stage_after_the_last_asset_is_reported(where):
    # after "progress N/N" the scan tests the patterns over all assets with no counter of its
    # own: the status names that stage so the page does not look stuck at N / N
    tmp, _ = where
    log = tmp / "ta_scan_ui.log"
    log.write_text("[ta_scan] progress 846/846\n")
    assert sr.status()["stage"] is None
    log.write_text("[ta_scan] progress 846/846\n[ta_scan] verdicts\n")
    st = sr.status()
    assert st["stage"] == "verdicts" and st["done"] == 846 and not st["finished"]


def test_the_stage_line_is_the_one_the_scans_print():
    import ta_scan
    assert ta_scan.STAGE_VERDICTS == "[ta_scan] verdicts"
