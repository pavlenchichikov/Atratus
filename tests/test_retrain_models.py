"""Unit tests for retrain_models.py, WebUI retrain endpoints, and expanded universe."""

from __future__ import annotations

import json
import py_compile
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import config
import retrain_models
import webapp

REPO = Path(__file__).resolve().parent.parent


def test_expanded_universe_size_and_moex_coverage():
    assert len(config.FULL_ASSET_MAP) >= 1900
    assert len(config.MOEX_ASSETS) >= 400
    assert len(config.MOEX_FORTS_ASSETS) >= 60
    assert len(config.MOEX_BONDS_ASSETS) >= 30
    assert "GMKN" in config.FULL_ASSET_MAP
    assert "DOMRF" in config.FULL_ASSET_MAP
    assert "BTCUSDF" in config.MOEX_FORTS_ASSETS
    assert config.moex_iss_board("BTCUSDF") == ("futures", "forts", "RFUD")
    assert config.moex_iss_board("OFZ26238") == ("stock", "bonds", "TQOB")


def test_inspect_coverage_on_temp_db(tmp_path):
    db = tmp_path / "market.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE sber (Date TEXT, Close REAL)")
    con.executemany(
        "INSERT INTO sber VALUES (?, ?)",
        [(f"2026-01-{i:02d}", 300.0 + i) for i in range(1, 26)],
    )
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT)")
    con.execute("INSERT INTO prediction_log VALUES ('2026-01-25', 'SBER')")
    con.commit()
    con.close()

    cov = retrain_models.inspect_asset_training_coverage(tmp_path)
    assert cov["total_assets"] == len(config.FULL_ASSET_MAP)
    assert cov["initialized_daily"] == 1
    assert cov["new_count"] == cov["total_assets"] - 1
    assert "SBER" not in cov["new_assets"]
    assert "RUS" in cov["by_market_counts"]
    assert set(retrain_models.VALID_SCOPES) <= set(cov["eta_minutes"].keys())


def test_build_command_plan_scopes(tmp_path):
    # assets scope
    plan_assets = retrain_models.build_command_plan(
        scope="assets", assets="SBER,NVDA,BTC", base_dir=tmp_path
    )
    joined = [" ".join(cmd) for _, cmd in plan_assets]
    assert any("data_engine.py --assets SBER,NVDA,BTC --fast" in c for c in joined)
    assert any("intraday_fetch.py --top-up --assets SBER,NVDA,BTC" in c for c in joined)
    assert any("ta_scan.py --assets SBER,NVDA,BTC" in c for c in joined)
    assert any("ta_scan_hourly.py --assets SBER,NVDA,BTC" in c for c in joined)
    assert any("train_levels.py --assets SBER,NVDA,BTC" in c for c in joined)
    assert any("predict.py --assets SBER,NVDA,BTC" in c for c in joined)

    # market scope
    plan_mkt = retrain_models.build_command_plan(scope="market", market="RUS", base_dir=tmp_path)
    joined_mkt = [" ".join(cmd) for _, cmd in plan_mkt]
    assert any("core.session_split --train --market RUS" in c for c in joined_mkt)
    assert any("core.session_split --oof --market RUS" in c for c in joined_mkt)
    assert any("train_timing.py --signal session --by-market" in c for c in joined_mkt)

    # new scope chunks large lists cleanly
    plan_new = retrain_models.build_command_plan(scope="new", base_dir=tmp_path)
    assert any(cmd[0] == "data_engine.py" and "--new-only" in cmd for _, cmd in plan_new)


def test_retrain_cli_status_json(capsys):
    rc = retrain_models.main(["--status", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_assets"] == len(config.FULL_ASSET_MAP)


def test_webapp_retrain_status_endpoint():
    client = TestClient(webapp.app)
    resp = client.get("/api/models/retrain/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_assets"] == len(config.FULL_ASSET_MAP)
    assert "running" in data and "eta_minutes" in data

    bad = client.post("/api/models/retrain/start", json={"scope": "assets", "assets": ""})
    assert bad.status_code == 400


def test_macos_hub_gui_compiles():
    py_compile.compile(str(REPO / "installer" / "macos" / "hub_gui.py"), doraise=True)


def test_radar_renders_collapsible_groups_and_fold_toggle(tmp_path, monkeypatch):
    import performance_tracker
    from core import dashboard, experience, signal_noise, track_record

    db = str(tmp_path / "market.db")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE prediction_log ("
        "date TEXT, asset TEXT, signal TEXT, probability REAL, "
        "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL)"
    )
    con.execute(
        "INSERT INTO prediction_log VALUES "
        "('2026-06-10','BTC','BUY',0.62,NULL,NULL,0.62,NULL)"
    )
    con.commit()
    con.close()

    monkeypatch.setattr(track_record, "DB_PATH", db)
    monkeypatch.setattr(performance_tracker, "DB_PATH", db)
    monkeypatch.setattr(performance_tracker, "_ENGINE", None)
    monkeypatch.setattr(experience, "DB_PATH", db)
    monkeypatch.setattr(signal_noise, "DB_PATH", db)
    dashboard.cache_clear()

    client = TestClient(webapp.app)
    resp = client.get("/radar")
    assert resp.status_code == 200
    assert '<details class="panel group' in resp.text
    assert 'id="radar-fold-all"' in resp.text
