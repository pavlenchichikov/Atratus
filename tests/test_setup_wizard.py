"""Tests for setup_wizard.py and WebUI /setup endpoints."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import setup_wizard


def test_ensure_default_configs_preserves_existing(tmp_path: Path):
    (tmp_path / ".env.example").write_text("KEY=default\n", encoding="utf-8")
    (tmp_path / "watchlist.example.json").write_text('{"assets": []}\n', encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=user_custom\n", encoding="utf-8")

    created = setup_wizard.ensure_default_configs(tmp_path)
    assert created == ["watchlist.json"]
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "KEY=user_custom\n"
    assert (tmp_path / "watchlist.json").exists()


def test_inspect_readiness_empty_and_initialized(tmp_path: Path):
    empty = setup_wizard.inspect_readiness(tmp_path)
    assert empty["is_initialized"] is False
    assert empty["lite_done"] == 0
    assert empty["full_done"] == 0

    # Create minimal lite artifacts
    (tmp_path / ".env").write_text("ENV=1\n", encoding="utf-8")
    db = tmp_path / "market.db"
    with sqlite3.connect(db) as con:
        for i in range(22):
            con.execute(f"CREATE TABLE asset_{i} (Date TEXT, close REAL)")
        con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT)")
        con.execute("INSERT INTO prediction_log VALUES ('2026-12-25', 'YNDX', 'BUY')")
        con.commit()

    ss_dir = tmp_path / "models" / "session_split"
    ss_dir.mkdir(parents=True)
    (ss_dir / "meta.json").write_text("{}", encoding="utf-8")
    for i in range(10):
        (ss_dir / f"m_{i}.txt").write_text("x", encoding="utf-8")

    ready = setup_wizard.inspect_readiness(tmp_path)
    assert ready["is_initialized"] is True
    assert ready["steps_ready"]["configs"] is True
    assert ready["steps_ready"]["market_db"] is True
    assert ready["steps_ready"]["session_split"] is True
    assert ready["steps_ready"]["first_predict"] is True


def test_run_setup_checkpoints_and_resume(tmp_path: Path, monkeypatch):
    (tmp_path / ".env.example").write_text("A=1\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run(cmd, check=False, cwd=None, env=None):
        calls.append(cmd)
        # Fail on the second subprocess step (session_split) on first run
        if len(calls) == 2:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(setup_wizard.subprocess, "run", fake_run)

    rc1 = setup_wizard.run_setup("lite", base_dir=tmp_path, lang="en")
    assert rc1 == 1
    st1 = setup_wizard.load_state(tmp_path)
    assert st1["status"] == "failed"
    assert st1["steps"]["configs"]["status"] == "done"
    assert st1["steps"]["market_db"]["status"] == "done"
    assert st1["steps"]["session_split"]["status"] == "failed"

    # Second run resumes from session_split (skips configs and market_db)
    rc2 = setup_wizard.run_setup("lite", base_dir=tmp_path, lang="en")
    assert rc2 == 0
    st2 = setup_wizard.load_state(tmp_path)
    assert st2["status"] == "completed"
    # market_db ran once (call 0), session_split failed (call 1) then succeeded (call 2),
    # followed by vol_regime (3), levels (4), first_predict (5) => 6 total subprocess calls.
    assert len(calls) == 6


def test_build_status_payload_and_eta(tmp_path: Path):
    payload = setup_wizard.build_status_payload(tmp_path)
    assert "preflight" in payload
    assert "readiness" in payload
    assert "profiles" in payload
    assert set(payload["profiles"].keys()) == {"lite", "full", "live"}
    assert payload["profiles"]["lite"]["est_remaining_min"] > 0


def test_webapp_setup_routes():
    from fastapi.testclient import TestClient

    import webapp

    client = TestClient(webapp.app)
    r_page = client.get("/setup")
    assert r_page.status_code == 200
    assert "First-Time Setup Wizard" in r_page.text

    r_api = client.get("/api/setup/status")
    assert r_api.status_code == 200
    data = r_api.json()
    assert "preflight" in data
    assert "readiness" in data
    assert "profiles" in data
    assert "running" in data
