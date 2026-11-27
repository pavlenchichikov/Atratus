"""Tests for 80%+ stack live reconciliation, confluence matrix, and drift quarantine."""

import json
import sqlite3

from fastapi.testclient import TestClient

import webapp
from core import research_audit, track_record


def _seed_audit_db(db_path: str, base_dir: str, *, post_adopt_trades: bool = True, inverted: bool = True):
    with open(f"{base_dir}/levels_policy.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "adopted": "2026-11-20T12:00:00",
                "qualified_assets": ["AAPL", "BTC"],
                "gate": {
                    "verdict": "ADOPT",
                    "test_trades": 400,
                    "qualified_assets": ["AAPL", "BTC"],
                    "metrics": {
                        "win_rate_base": 62.0,
                        "win_rate_cand": 82.5,
                        "mean_ret_cand": 0.0135,
                    },
                },
            },
            fh,
        )

    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE prediction_log (
            date TEXT, asset TEXT, signal TEXT, probability REAL,
            actual_next_ret REAL, correct INTEGER, sig_shown TEXT
        );
        CREATE TABLE recommendation_log (
            date TEXT, asset TEXT, hit_first TEXT, actual_ret REAL
        );
        CREATE TABLE ta_signal_stats (
            asset TEXT, signal TEXT, horizon INTEGER, proven INTEGER, hits1 INTEGER, n1 INTEGER
        );
        CREATE TABLE ta_signal_log (
            date TEXT, asset TEXT, signal TEXT, side INTEGER, horizon INTEGER,
            actual_ret REAL, correct INTEGER
        );
        CREATE TABLE hourly_recommendations_log (
            date TEXT, asset TEXT, consensus TEXT, hit INTEGER, pnl_bp REAL
        );
        CREATE TABLE session_timing_log (
            date TEXT, asset TEXT, pos INTEGER
        );
        """
    )

    # Seed 60 rows for EURUSD (FOREX MAJORS) with poor live WR (< 46%) -> SNIPER-ONLY quarantine
    for i in range(60):
        d = f"2026-10-{(i % 28) + 1:02d}"
        win = 1 if i < 20 else 0  # 33.3% WR
        prob = 0.72 if (i % 2 == 0) else 0.54
        if inverted and prob >= 0.65:
            win = 0
        ret = 0.005 if win else -0.006
        conn.execute(
            "INSERT INTO prediction_log VALUES (?, 'EURUSD', 'BUY', ?, ?, ?, 'BUY')",
            (d, prob, ret, win),
        )

    # Seed 25 rows for AAPL (calibrated winning class + confluence)
    for i in range(25):
        d = f"2026-11-{(i % 25) + 1:02d}"
        win = 1 if i < 21 else 0  # 84% WR
        prob = 0.75 if win else 0.53
        ret = 0.012 if win else -0.005
        conn.execute(
            "INSERT INTO prediction_log VALUES (?, 'AAPL', 'BUY', ?, ?, ?, 'BUY')",
            (d, prob, ret, win),
        )
        if i < 10:
            conn.execute("INSERT INTO session_timing_log VALUES (?, 'AAPL', 1)", (d,))

    # Pre-adoption & post-adoption recommendation_log
    for i in range(20):
        conn.execute(
            "INSERT INTO recommendation_log VALUES ('2026-10-10', 'EURUSD', ?, -0.004)",
            ("target" if i < 12 else "stop",),
        )
    if post_adopt_trades:
        for i in range(12):
            hit = "target" if i < 10 else "stop"  # 83.3% post-adoption sniper live WR
            conn.execute(
                "INSERT INTO recommendation_log VALUES ('2026-11-22', 'AAPL', ?, 0.015)",
                (hit,),
            )

    # TA stats & live log: proven=1 gets 90% live WR; proven=0 gets 40% noise WR
    conn.execute("INSERT INTO ta_signal_stats VALUES ('AAPL', 'rsi_bull', 5, 1, 45, 50)")
    conn.execute("INSERT INTO ta_signal_stats VALUES ('EURUSD', 'noisy_sig', 5, 0, 20, 50)")
    for i in range(10):
        d = f"2026-11-{(i % 10) + 1:02d}"
        c = 1 if i < 9 else 0
        conn.execute(
            "INSERT INTO ta_signal_log VALUES (?, 'AAPL', 'rsi_bull', 1, 5, 0.014, ?)",
            (d, c),
        )
    for i in range(20):
        conn.execute(
            "INSERT INTO ta_signal_log VALUES ('2026-10-15', 'EURUSD', 'noisy_sig', 1, 5, -0.003, ?)",
            (1 if i < 8 else 0,),
        )

    # Universal RL 1H live log
    for i in range(15):
        conn.execute(
            "INSERT INTO hourly_recommendations_log VALUES ('2026-11-24', 'AAPL', 'STRONG LONG', ?, 240.0)",
            (1 if i < 13 else 0,),
        )
    for i in range(10):
        conn.execute(
            "INSERT INTO hourly_recommendations_log VALUES ('2026-11-24', 'BTC', 'RL LONG (DPG)', ?, 95.0)",
            (1 if i < 9 else 0,),
        )

    conn.commit()
    conn.close()


def test_wilson_lower_bound_properties():
    assert research_audit.wilson_lower_bound(0, 0) is None
    lb_small = research_audit.wilson_lower_bound(8, 10)
    lb_large = research_audit.wilson_lower_bound(800, 1000)
    assert lb_small is not None and lb_large is not None
    assert 0.0 < lb_small < lb_large < 80.0


def test_compute_stack_audit_pillars_confluence_and_quarantine(tmp_path):
    db_file = str(tmp_path / "audit.db")
    _seed_audit_db(db_file, str(tmp_path), post_adopt_trades=True, inverted=True)

    conn = sqlite3.connect(db_file)
    try:
        res = research_audit.compute_stack_audit(conn, base=str(tmp_path), db_path=db_file)
    finally:
        conn.close()

    pillars = {p["id"]: p for p in res["pillars_80"]}
    assert pillars["sniper_levels"]["holdout_wr"] == 82.5
    assert pillars["sniper_levels"]["live_wr"] == 83.3
    assert pillars["sniper_levels"]["verdict"] == "PASS 80%+"

    assert pillars["proven_ta"]["holdout_wr"] == 90.0
    assert pillars["proven_ta"]["live_wr"] == 90.0
    assert pillars["proven_ta"]["baseline_wr"] < 60.0
    assert pillars["proven_ta"]["lift_pp"] > 25.0

    assert pillars["universal_rl_1h"]["live_wr"] == 88.0
    assert pillars["universal_rl_1h"]["strong_wr"] == 86.7

    conf = res["confluence_matrix"]
    assert len(conf) >= 5
    raw_wr = conf[0]["win_rate"]
    rl_rows = [c for c in conf if "Universal RL" in c["layer"]]
    assert rl_rows and all(c["win_rate"] > raw_wr + 20.0 for c in rl_rows)

    drift = res["drift_quarantine"]
    assert drift["quarantine_groups"] >= 1
    forex_grp = [g for g in drift["groups"] if "FOREX" in g["group"]]
    assert forex_grp and forex_grp[0]["status"] == "SNIPER-ONLY"
    assert any(a["asset"] == "EURUSD" for a in drift["quarantine_assets"])


def test_research_page_renders_80_stack_panels(tmp_path, monkeypatch):
    db_file = str(tmp_path / "ui_audit.db")
    _seed_audit_db(db_file, str(tmp_path), post_adopt_trades=True, inverted=True)
    research_audit._AUDIT_CACHE.clear()
    monkeypatch.setattr(track_record, "DB_PATH", db_file)
    monkeypatch.setattr(webapp, "BASE_DIR", str(tmp_path))

    client = TestClient(webapp.app)
    api = client.get("/api/research").json()
    assert api["stack_80"] is not None
    assert len(api["stack_80"]["pillars_80"]) == 4

    page = client.get("/research")
    assert page.status_code == 200
    assert "80%+ Precision Stack" in page.text
    assert "Multi-Layer Confluence Matrix" in page.text
    assert "Asset-Class Calibration" in page.text
    assert "SNIPER-ONLY" in page.text


def test_asset_signal_journal_shows_stood_aside_for_resolved_wait(tmp_path, monkeypatch):
    from core import signal_noise

    db_file = str(tmp_path / "mtss_j.db")
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE mtss (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    for i in range(70):
        d = f"2026-09-{(i % 28) + 1:02d}" if i < 28 else (
            f"2026-10-{((i - 28) % 28) + 1:02d}" if i < 56 else f"2026-11-{(i - 56) + 1:02d}"
        )
        px = 170.0 + (i % 5) * 2.5
        conn.execute("INSERT INTO mtss VALUES (?, ?, ?, ?, ?, 1000)", (d, px, px + 1.5, px - 1.5, px))
    conn.execute(
        """CREATE TABLE prediction_log (
            date TEXT, asset TEXT, signal TEXT, probability REAL,
            actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL, sig_shown TEXT
        )"""
    )
    # Resolved WAIT row (actual_next_ret known, correct is None) + Pending WAIT row (actual_next_ret is None)
    conn.execute("INSERT INTO prediction_log VALUES ('2026-11-13', 'MTSS', 'WAIT', 0.52, -0.025, NULL, 0.52, 0.52, 'WAIT')")
    conn.execute("INSERT INTO prediction_log VALUES ('2026-11-14', 'MTSS', 'WAIT', 0.51, NULL, NULL, 0.51, 0.51, 'WAIT')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(track_record, "DB_PATH", db_file)
    monkeypatch.setattr(signal_noise, "DB_PATH", db_file)
    client = TestClient(webapp.app)
    r = client.get("/asset/MTSS")
    assert r.status_code == 200
    assert "Move vs band" in r.text
    assert "clean move" in r.text
    assert "stood aside" in r.text
    assert r.text.count("awaiting check") == 1

