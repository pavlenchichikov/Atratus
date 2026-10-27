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
