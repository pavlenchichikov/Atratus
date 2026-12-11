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


def test_v3_overnight_weight_and_min_z_without_legacy_perturbation(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {
            "entry_margin": 0.40, "entry_margin_short": 0.52,
            "min_z_edge": 1.8, "ov_weight": 0.5, "ov_min_z": 1.2,
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    C = pd.DataFrame({k: 100 * 1.005 ** np.arange(40) for k in ("A", "B", "C")}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    day = str(idx[30].date())
    day_df = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "day",
        "asset": ["A", "B", "C"], "prob": [0.60, 0.58, 0.45],
        "q": [0.95, 0.92, 0.20], "z": [1.80, 1.90, -1.00],
        "size_q": np.nan, "calm": False,
    })
    # A has z_ov=2.0 -> z_eff=1.9 >= 1.8 and z_ov >= 1.2 -> ENTER:+1
    # B has z_ov=0.8 -> fails ov_min_z=1.2 and z_eff=1.35 < 1.8 -> STAY_OUT
    ov_df = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "overnight",
        "asset": ["A", "B", "C"], "prob": [0.62, 0.55, 0.45],
        "q": [0.95, 0.70, 0.20], "z": [2.00, 0.80, -1.00],
        "size_q": np.nan, "calm": False,
    })
    frame = pd.concat([day_df, ov_df], ignore_index=True)
    assert st.step(frame, db, log=None) == 3
    rows = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    assert rows["A"] == 1 and rows["B"] == 0 and rows["C"] == 0


def test_step_caps_concurrent_entries_by_max_open_per_side_ranking_z_edge(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {
            "entry_margin": 0.35, "entry_margin_short": 0.52,
            "min_z_edge": 1.0, "max_open_per_side": 2,
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    assets = ["A1", "A2", "A3", "A4"]
    C = pd.DataFrame({k: 100 * 1.005 ** np.arange(40) for k in assets}, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    day = str(idx[30].date())
    frame = pd.DataFrame({
        "date": pd.Timestamp(day), "market": "RUS", "target": "day",
        "asset": assets,
        "prob": [0.60, 0.65, 0.62, 0.58],
        "q": [0.95, 0.99, 0.97, 0.90],
        "z": [1.5, 2.4, 2.0, 1.2],
        "size_q": np.nan, "calm": False,
    })
    assert st.step(frame, db, log=None) == 4
    rows = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    assert rows == {"A2": 1, "A3": 1, "A1": 0, "A4": 0}


def test_breadth_trend_align_and_exit_z_floor(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {
            "entry_margin": 0.35, "entry_margin_short": 0.52,
            "min_z_edge": 1.5, "ov_weight": 0.0, "ov_min_z": -1.0,
            "long_breadth_min": 0.45, "trend_align": 1, "min_hold_days": 1,
            "max_hold_days": 8, "flip_margin": 0.42, "exit_hysteresis": 0.10, "exit_z_floor": 0.5,
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=65, freq="D")
    # Asset UP trends above 50d SMA; asset DN trends below 50d SMA (so breadth = 0.50 >= 0.45)
    C = pd.DataFrame({
        "UP": 100.0 * 1.01 ** np.arange(65),
        "DN": 100.0 * 0.99 ** np.arange(65),
    }, index=idx)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db = str(tmp_path / "market.db")
    d1, d2 = str(idx[60].date()), str(idx[61].date())
    f1 = pd.DataFrame({
        "date": pd.Timestamp(d1), "market": "RUS", "target": "day",
        "asset": ["UP", "DN"], "prob": [0.65, 0.65], "q": [0.95, 0.95], "z": [2.0, 2.0],
        "size_q": np.nan, "calm": False,
    })
    assert st.step(f1, db, log=None) == 2
    r1 = dict(sqlite3.connect(db).execute(f"SELECT asset, pos FROM {st.TABLE} WHERE date=?", (d1,)).fetchall())
    # UP is above 50d SMA -> ENTER:+1; DN is below 50d SMA -> blocked by trend_align -> 0
    assert r1 == {"UP": 1, "DN": 0}
    # Day 2: UP q=0.52 passes flip_margin & exit_hysteresis, but z drops to 0.1 < exit_z_floor=0.5 -> EXIT
    f2 = pd.DataFrame({
        "date": pd.Timestamp(d2), "market": "RUS", "target": "day",
        "asset": ["UP", "DN"], "prob": [0.51, 0.49], "q": [0.52, 0.40], "z": [0.1, -0.1],
        "size_q": np.nan, "calm": False,
    })
    st.step(f2, db, log=None)
    row_up2 = sqlite3.connect(db).execute(
        f"SELECT action, reason, pos FROM {st.TABLE} WHERE date=? AND asset='UP'", (d2,)
    ).fetchone()
    assert row_up2 == ("EXIT", "hysteresis", 0)
    s = st.summary(db)
    assert s["total"]["held"] == 1 and s["total"]["hits"] == 1 and s["total"]["hit"] == 1.0


def test_step_swing_gates_and_graceful_missing_hl_plus_closed_trade_summary(tmp_path, monkeypatch):
    pol = tmp_path / "timing_policy_session.json"
    pol.write_text(json.dumps({
        "version": 2, "signal": "session", "input": "q", "params": None,
        "by_market": {"RUS": {
            "entry_margin": 0.0, "entry_margin_short": 0.52,
            "min_z_edge": 1.0, "ibs_max": 0.25, "rsi2_max": 95.0,
            "trend_ma200": 1, "mkt_trend_ma": 2, "min_atr": 0.004,
            "take_profit_atr": 1.0, "min_hold_days": 3, "max_hold_days": 10,
            "exit_hysteresis": 0.52, "flip_margin": 0.52, "exit_z_floor": -1.0,
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(tp, "SESSION_POLICY_PATH", str(pol))
    idx = pd.date_range("2026-01-01", periods=120, freq="D")
    base_up = 100.0 * 1.006 ** np.arange(120)
    C = pd.DataFrame({"A": base_up.copy(), "B": base_up.copy()}, index=idx)
    C.iloc[115] = [C["A"].iloc[115], C["B"].iloc[115]]
    # Day 116 jumps +4% so take_profit hits after 1 bar on A, while B also opens Day 117 and stays open at tail
    C.loc[idx[116]:, "A"] *= 1.04
    H = C * 1.02
    L = C * 0.99  # IBS = (1.0 - 0.99) / 0.03 = 0.333 > 0.25 unless overridden below
    H.iloc[115, 0] = C.iloc[115, 0] * 1.03  # A low IBS on day 115 -> enters
    L.iloc[115, 0] = C.iloc[115, 0] * 0.999
    # Day 117: B gets low IBS too, enters open trade at end of log
    H.iloc[117, 1] = C.iloc[117, 1] * 1.03
    L.iloc[117, 1] = C.iloc[117, 1] * 0.999

    # First check graceful skip when H/L omitted from stubbed frames
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy()})
    db_no_hl = str(tmp_path / "no_hl.db")
    f_test = pd.DataFrame({
        "date": pd.Timestamp(idx[115].date()), "market": "RUS", "target": "day",
        "asset": ["A", "B"], "prob": [0.70, 0.70], "q": [0.95, 0.95], "z": [2.0, 2.0],
        "size_q": np.nan, "calm": False,
    })
    st.step(f_test, db_no_hl, log=None)
    pos_no_hl = dict(sqlite3.connect(db_no_hl).execute(f"SELECT asset, pos FROM {st.TABLE}").fetchall())
    assert pos_no_hl == {"A": 1, "B": 1}

    # Now with H/L: day 115 enters only A (B has IBS=0.333 > 0.25), day 116 exits A on take_profit, day 117 enters B (open)
    monkeypatch.setattr(ss, "frames", lambda db, m, start=None: {"C": C.copy(), "H": H.copy(), "L": L.copy()})
    db = str(tmp_path / "market.db")
    for k, q_a in [(115, 0.95), (116, 0.60), (117, 0.55)]:
        q_b = 0.95
        z_a = 2.0 if k == 115 else 0.5
        z_b = 2.0
        fr = pd.DataFrame({
            "date": pd.Timestamp(idx[k].date()), "market": "RUS", "target": "day",
            "asset": ["A", "B"], "prob": [0.70, 0.70], "q": [q_a, q_b], "z": [z_a, z_b],
            "size_q": np.nan, "calm": False,
        })
        st.step(fr, db, log=None)
    rows = sqlite3.connect(db).execute(
        f"SELECT date, asset, action, reason, pos FROM {st.TABLE} ORDER BY date, asset"
    ).fetchall()
    a115 = next(r for r in rows if r[1] == "A" and r[0] == str(idx[115].date()))
    b115 = next(r for r in rows if r[1] == "B" and r[0] == str(idx[115].date()))
    a116 = next(r for r in rows if r[1] == "A" and r[0] == str(idx[116].date()))
    b117 = next(r for r in rows if r[1] == "B" and r[0] == str(idx[117].date()))
    assert a115[2] == "ENTER:+1" and b115[2:] == ("STAY_OUT", "pullback", 0)
    assert a116[2:] == ("EXIT", "take_profit", 0)
    assert b117[2] == "ENTER:+1"

    s = st.summary(db)
    # Only A's completed round trip should be counted (B is still open on last logged day 117)
    assert s["total"]["trades"] == 1
    assert s["total"]["trade_wins"] == 1
    assert s["total"]["trade_hit"] == 1.0
    assert s["total"]["trade_bp"] > 300.0
    assert s["total"]["profit_factor"] == 99.0


def test_eval_same_tp_baseline_and_gate_session_policy_alpha_check():
    import train_timing as tt

    rng = np.random.default_rng(7)
    n_bars = 160
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B").to_numpy()
    test_by_asset = {}
    for k in range(8):
        # Random small negative/flat background returns, plus genuine strong positive alpha every 20th bar
        ret = rng.normal(-0.0005, 0.006, size=n_bars)
        q = np.full(n_bars, 0.55)
        z = np.zeros(n_bars)
        for i in range(5, n_bars - 10, 20):
            q[i] = 0.96
            z[i] = 2.4
            ret[i] = 0.025
        test_by_asset[f"A{k}"] = {
            "probs": q, "z_edge": z, "z_ov": np.zeros(n_bars),
            "mkt_r21": np.full(n_bars, 0.01), "mkt_breadth": np.full(n_bars, 0.65),
            "mkt_breadth50": np.full(n_bars, 0.65),
            "above_ma50": np.ones(n_bars, dtype=bool), "above_ma200": np.ones(n_bars, dtype=bool),
            "mkt_above_ma50": np.ones(n_bars, dtype=bool), "mkt_above_ma200": np.ones(n_bars, dtype=bool),
            "ibs": np.full(n_bars, 0.10), "rsi2": np.full(n_bars, 5.0),
            "mkt_next_ret": np.zeros(n_bars), "next_ret": ret,
            "atr": np.full(n_bars, 0.015), "taleb_hi": np.zeros(n_bars, dtype=bool),
            "buy_thr": 0.5, "sell_thr": 0.5, "risky": False, "is_forex": False,
            "dates": dates, "market": "US",
        }

    # Barrier policy with NO entry alpha (enters nearly every bar) -> rejected vs same-TP baseline!
    no_alpha_params = {
        **tp.SESSION_DEFAULT_PARAMS,
        "entry_margin": 0.0, "entry_margin_short": 0.52, "min_z_edge": 0.0,
        "exit_hysteresis": 0.52, "flip_margin": 0.52, "exit_z_floor": -1.0,
        "take_profit_atr": 1.0, "max_hold_days": 8, "cooldown_days": 1, "min_hold_days": 1,
    }
    base_tp = tt.eval_same_tp_baseline(test_by_asset, no_alpha_params)
    assert base_tp["closed_trades"] > 0
    g_no = tt.gate_session_policy(test_by_asset, no_alpha_params)
    assert g_no["verdict"] == "HOLD"

    # High-conviction z>=2.0 policy capturing the >=78% alpha events -> beats same-TP baseline -> ADOPT!
    alpha_params = {**no_alpha_params, "min_z_edge": 2.0}
    g_yes = tt.gate_session_policy(test_by_asset, alpha_params)
    assert g_yes["verdict"] == "ADOPT"
    assert g_yes["trade_hit"] >= 0.78
    assert g_yes["trade_bp"] > g_yes["tp_ref_bp"] + 10.0


def test_vectorized_closed_trades_matches_reference():
    import pytest

    import train_timing as tt

    def _ref_closed_trades(sides, next_ret, dates, cost):
        out = []
        cur_side, gross, hold, broken, entry_date = 0, 1.0, 0, False, None
        n = min(len(sides), len(next_ret))
        for i in range(n):
            npos = int(sides[i])
            if cur_side != 0 and npos != cur_side:
                if not broken and hold > 0:
                    net = (gross - 1.0) - 2.0 * cost
                    if np.isfinite(net) and abs(net) <= 1.0:
                        out.append((entry_date, cur_side, hold, float(net)))
                cur_side, gross, hold, broken, entry_date = 0, 1.0, 0, False, None
            if npos != 0:
                if cur_side == 0:
                    cur_side, gross, hold, broken = npos, 1.0, 0, False
                    entry_date = dates[i] if dates is not None else i
                hold += 1
                r = float(next_ret[i])
                if np.isfinite(r) and abs(r) <= 0.45:
                    gross *= (1.0 + cur_side * r)
                else:
                    broken = True
        return out

    # Covers flat runs, long->flat, direct +1 -> -1 flip, |r|>0.45 glitch, NaN bar, and unclosed open tail
    sides = np.array([0, 1, 1, -1, -1, 0, 1, 1, 0, -1, 0, 1, 1, 1], dtype=int)
    next_ret = np.array([0.01, 0.02, 0.01, -0.015, -0.01, 0.0, 0.60, 0.01, 0.0, np.nan, 0.0, 0.03, 0.01, 0.02])
    dates = pd.date_range("2024-01-01", periods=len(sides), freq="B").to_numpy()

    for dt_arg in (dates, None):
        got = tt._closed_trades(sides, next_ret, dt_arg, 0.0025)
        ref = _ref_closed_trades(sides, next_ret, dt_arg, 0.0025)
        assert len(got) == len(ref) == 2
        for (d1, s1, h1, n1), (d2, s2, h2, n2) in zip(got, ref):
            assert d1 == d2 and s1 == s2 and h1 == h2
            assert n1 == pytest.approx(n2, abs=1e-12)

    assert tt._closed_trades(np.zeros(10, dtype=int), np.zeros(10), dates, 0.0025) == []
    assert tt._closed_trades(np.ones(5, dtype=int), np.full(5, 0.01), dates[:5], 0.0025) == []


def test_active_filter_count_and_locked_refine_dims():
    import train_timing as tt

    anchor = {
        **tp._SWING_LS,
        "min_z_edge": 2.0,
        "trend_ma200": 1,
        "take_profit_atr": 1.0,
        "max_hold_days": 15,
    }
    assert tt._active_filter_count(anchor) == 2
    dims = tt._active_refine_dims(anchor)
    dim_map = {spec[0]: spec for spec in dims}
    assert set(dim_map) == {"min_z_edge", "take_profit_atr", "max_hold_days"}
    assert dim_map["take_profit_atr"] == ("take_profit_atr", 0.45, 2.0, False)

    # Inactive neutral filters (e.g., ibs_max, rsi2_max, min_atr, ov_min_z) must not appear in refine dims
    assert "ibs_max" not in dim_map
    assert "rsi2_max" not in dim_map
    assert "min_atr" not in dim_map


def test_fit_session_policy_locks_inactive_neutral_params():
    import train_timing as tt

    rng = np.random.default_rng(19)
    n_bars = 120
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B").to_numpy()
    by_asset = {}
    for k in range(6):
        ret = rng.normal(0.0005, 0.008, size=n_bars)
        q = np.full(n_bars, 0.52)
        z = np.zeros(n_bars)
        for i in range(5, n_bars - 10, 15):
            q[i] = 0.96
            z[i] = 2.6
            ret[i] = 0.030
        by_asset[f"S{k}"] = {
            "probs": q, "z_edge": z, "z_ov": np.zeros(n_bars),
            "mkt_r21": np.full(n_bars, 0.01), "mkt_breadth": np.full(n_bars, 0.65),
            "mkt_breadth50": np.full(n_bars, 0.65),
            "above_ma50": np.ones(n_bars, dtype=bool), "above_ma200": np.ones(n_bars, dtype=bool),
            "mkt_above_ma50": np.ones(n_bars, dtype=bool), "mkt_above_ma200": np.ones(n_bars, dtype=bool),
            "ibs": np.full(n_bars, 0.50), "rsi2": np.full(n_bars, 50.0),
            "mkt_next_ret": np.zeros(n_bars), "next_ret": ret,
            "atr": np.full(n_bars, 0.015), "taleb_hi": np.zeros(n_bars, dtype=bool),
            "buy_thr": 0.5, "sell_thr": 0.5, "risky": False, "is_forex": False,
            "dates": dates, "market": "RUS",
        }
    n_anchors = len(tp.SESSION_ANCHORS)
    fitted = tt.fit_session_policy(by_asset, budget=n_anchors + 8, seed=42, val_by_asset=by_asset)
    assert set(fitted) == {spec[0] for spec in tp.SESSION_PARAM_SPECS}
    # Inactive threshold params not in refine dims must stay cleanly locked at their winning anchor value
    assert fitted["confirm_days"] == 1
    assert fitted["min_hold_days"] == 1
    assert fitted["cooldown_days"] in (1, 2, 3)

    # Also verify eval_session_slice fast=True matches fast=False on held_hit and closed-trade metrics
    st_fast = tt.eval_session_slice(by_asset, fitted, fast=True)
    st_slow = tt.eval_session_slice(by_asset, fitted, fast=False)
    assert st_fast["closed_trades"] == st_slow["closed_trades"]
    assert st_fast["trade_hit"] == st_slow["trade_hit"]
    assert st_fast["hit"] == st_slow["hit"]
