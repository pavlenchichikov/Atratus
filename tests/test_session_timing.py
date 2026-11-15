"""Tests for core/session_timing.py: the Sessions page's own timing policy (stub DB, stub frames)."""
import json
import sqlite3

import numpy as np
import pandas as pd

from core import session_split as ss
from core import session_timing as st
from core import timing_policy as tp


def _today(day, probs):
    return pd.DataFrame({"date": pd.Timestamp(day), "market": "RUS", "target": "day", "asset": list(probs),
                         "prob": list(probs.values()), "q": 0.5, "size_q": np.nan, "calm": False})


def _setup(tmp_path, monkeypatch, params):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({"version": 2, "signal": "session", "params": None, "by_market": {"RUS": params}}),
                   encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({"A": 100 * 1.01 ** np.arange(40), "B": np.full(40, 50.0)}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    return str(tmp_path / "market.db"), idx


def test_step_logs_once_and_carries_the_state_to_the_next_day(tmp_path, monkeypatch):
    db, idx = _setup(tmp_path, monkeypatch, {"entry_margin": 0.02})
    d1, d2 = str(idx[30].date()), str(idx[31].date())
    assert st.step(_today(d1, {"A": 0.60, "B": 0.51}), db, log=None) == 2
    assert st.step(_today(d1, {"A": 0.60, "B": 0.51}), db, log=None) == 0          # once per market and day
    st.step(_today(d2, {"A": 0.58, "B": 0.51}), db, log=None)
    rows = sqlite3.connect(db).execute(f"SELECT date, asset, action, pos, state FROM {st.TABLE} ORDER BY date, asset"
                                       ).fetchall()
    a1, b1, a2, _ = rows
    assert a1[2] == "ENTER:+1" and a1[3] == 1          # 0.60 clears 0.5 + 0.02
    assert b1[2] == "STAY_OUT" and b1[3] == 0          # 0.51 does not
    assert a2[2] == "HOLD" and json.loads(a2[4])["seg_ret"] > 0.009   # the 1% move since d1 is in the state


def test_no_session_policy_writes_nothing(tmp_path, monkeypatch):
    db, idx = _setup(tmp_path, monkeypatch, {})
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(tmp_path / "absent.json"))
    assert st.step(_today(str(idx[30].date()), {"A": 0.9}), db, log=None) == 0


def test_scored_charges_legs_on_changes_and_scores_held_bars():
    log = pd.DataFrame({"date": ["d1", "d2", "d3"], "market": "RUS", "asset": "A", "prob": 0.6,
                        "action": ["ENTER:+1", "HOLD", "EXIT"], "reason": "ok", "pos": [1, 1, 0]})
    C = pd.DataFrame({"A": [100.0, 102.0, 101.0, 105.0]}, index=["d1", "d2", "d3", "d4"])
    s = st.scored(log, {"RUS": C}).set_index("date")
    cost = st._cost("RUS")
    assert np.isclose(s.loc["d1", "net"], 0.02 - cost)                 # entry leg + the move to d2
    assert np.isclose(s.loc["d2", "net"], 101 / 102 - 1)               # held, no leg
    assert np.isclose(s.loc["d3", "net"], -cost)                       # exit leg, flat after


def test_split_counts_policy_positions_on_each_markets_newest_day(tmp_path, monkeypatch):
    db, idx = _setup(tmp_path, monkeypatch, {"entry_margin": 0.02})
    st.step(_today(str(idx[30].date()), {"A": 0.60, "B": 0.51}), db, log=None)
    s = st.split(db)
    assert s["source"] == "policy"
    allc = s["cards"][0]
    assert allc["name"] == "All markets" and (allc["LONG"], allc["SHORT"], allc["FLAT"], allc["total"]) == (1, 0, 1, 2)


def test_split_falls_back_to_day_calls_without_a_policy(tmp_path):
    db = str(tmp_path / "market.db")
    con = sqlite3.connect(db)
    con.execute(f"CREATE TABLE {ss.TABLE_ALL} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, prob REAL, "
                "q REAL, strong INTEGER, written_at TEXT)")
    con.executemany(f"INSERT INTO {ss.TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)",
                    [("d1", "EU", "day", a, "", 0.5, q, 0, "") for a, q in (("A", 0.9), ("B", 0.2), ("C", 0.7))])
    con.commit()
    s = st.split(db)
    assert s["source"] == "calls" and (s["cards"][0]["LONG"], s["cards"][0]["SHORT"]) == (2, 1)


def test_step_uses_cross_sectional_q_when_policy_input_is_q(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {"entry_margin": 0.40, "entry_margin_short": 0.52, "flip_margin": 0.42}},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({"A": 100 * 1.005 ** np.arange(40), "B": np.full(40, 50.0)}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    day = str(idx[30].date())
    # Narrow raw probs (0.512 vs 0.498) would never clear 0.5 + 0.40, but q=0.96 does!
    frame = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "day",
        "asset": ["A", "B"], "prob": [0.512, 0.498], "q": [0.96, 0.20],
        "size_q": np.nan, "calm": False,
    })
    assert st.step(frame, db, log=None) == 2
    rows = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    assert rows == {"A": 1, "B": 0}


def test_step_enforces_min_z_edge_on_standardized_day_probabilities(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {"entry_margin": 0.35, "entry_margin_short": 0.52, "min_z_edge": 1.50}},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({k: 100 * 1.002 ** np.arange(40) for k in ("A", "B", "C", "D", "E")}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    day = str(idx[30].date())
    # Outlier A has z > +1.9 (clears min_z_edge=1.50), while B also has q=0.80 (>0.85? give B q=0.90, z=0.40) -> blocked!
    frame = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "day",
        "asset": ["A", "B", "C", "D", "E"],
        "prob": [0.75, 0.52, 0.50, 0.49, 0.48],
        "q": [0.98, 0.90, 0.60, 0.40, 0.20],
        "z": [1.95, 0.40, -0.45, -0.80, -1.10],
        "size_q": np.nan, "calm": False,
    })
    assert st.step(frame, db, log=None) == 5
    rows = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    assert rows["A"] == 1 and rows["B"] == 0


def test_retired_market_closes_open_positions_and_hides_from_active_strip(tmp_path, monkeypatch):
    db, idx = _setup(tmp_path, monkeypatch, {"entry_margin": 0.02})
    d1, d2 = str(idx[30].date()), str(idx[31].date())
    st.step(_today(d1, {"A": 0.60, "B": 0.51}), db, log=None)
    # Retire RUS by switching by_market to US only
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({"version": 2, "signal": "session", "params": None,
                               "by_market": {"US": {"entry_margin": 0.02}}}), encoding="utf-8")
    assert st.step(_today(d2, {"A": 0.60, "B": 0.51}), db, log=None) == 1
    row = sqlite3.connect(db).execute(
        f"SELECT action, reason, pos FROM {st.TABLE} WHERE date = ? AND asset = 'A'", (d2,)
    ).fetchone()
    assert row == ("EXIT", "retired", 0)
    assert st.summary(db) == {}


def test_overnight_synergy_and_conflict_filter(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {"entry_margin": 0.40, "entry_margin_short": 0.44, "min_z_edge": 1.35}},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({k: 100 * 1.005 ** np.arange(40) for k in ("A", "B", "C")}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    day = str(idx[30].date())
    day_df = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "day",
        "asset": ["A", "B", "C"], "prob": [0.58, 0.61, 0.50],
        "q": [0.86, 0.92, 0.50], "z": [1.25, 2.00, 0.00],
        "size_q": np.nan, "calm": False,
    })
    ov_df = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "overnight",
        "asset": ["A", "B", "C"], "prob": [0.59, 0.42, 0.50],
        "prob_rank_pct": [0.90, 0.10, 0.50],
        "size_q": np.nan, "calm": False,
    })
    frame = pd.concat([day_df, ov_df], ignore_index=True)
    assert st.step(frame, db, log=None) == 3
    rows = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    # Concordant overnight boosts borderline A (q=0.86, z=1.25 -> 0.92, 1.425) to ENTER:+1;
    # Conflicting overnight (q_ov=0.10) blocks B (q=0.92, z=2.0) to STAY_OUT (0).
    assert rows["A"] == 1 and rows["B"] == 0 and rows["C"] == 0


def test_rebuild_log_replays_chronologically(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {"entry_margin": 0.40, "entry_margin_short": 0.44, "min_hold_days": 2}},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({"A": 100 * 1.01 ** np.arange(40), "B": np.full(40, 50.0)}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    d1, d2 = str(idx[30].date()), str(idx[31].date())
    with sqlite3.connect(db) as con:
        con.execute(f"CREATE TABLE {ss.TABLE_ALL} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, "
                    "prob REAL, q REAL, strong INTEGER, written_at TEXT)")
        con.executemany(
            f"INSERT INTO {ss.TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (d2, "RUS", "day", "A", "BUY", 0.56, 0.80, 0, ""),
                (d2, "RUS", "day", "B", "SELL", 0.48, 0.40, 0, ""),
                (d1, "RUS", "day", "A", "BUY", 0.62, 0.95, 1, ""),
                (d1, "RUS", "day", "B", "SELL", 0.49, 0.40, 0, ""),
                (d1, "RUS", "overnight", "A", "BUY", 0.60, 0.90, 0, ""),
            ],
        )
        st._ensure(con)
        con.execute(
            f"INSERT INTO {st.TABLE} VALUES (?,?,?,?,?,?,?,?,?)",
            ("2025-01-01", "RUS", "STALE", 0.5, "HOLD", "ok", 1, json.dumps(dict(tp.FRESH_STATE)), ""),
        )
        con.commit()
    res = st.rebuild_log(db_path=db, log=None)
    assert "STALE" not in set(res["asset"])
    assert len(res) == 4
    r_a1 = res[(res["date"] == d1) & (res["asset"] == "A")].iloc[0]
    r_a2 = res[(res["date"] == d2) & (res["asset"] == "A")].iloc[0]
    assert r_a1["action"] == "ENTER:+1" and r_a1["pos"] == 1
    assert r_a2["action"] == "HOLD" and r_a2["pos"] == 1 and json.loads(r_a2["state"])["seg_ret"] > 0.009
