"""Tests for additive data fetchers, orthogonal feature builders, HAR/S&R overlay, and Confluence v2."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

import crypto_perp_fetch
import event_calendar_fetch
import macro_stress_fetch
from core import confluence_engine, levels, session_split, vol_regime


def _init_temp_db(tmp_path):
    db = str(tmp_path / "test_market.db")
    with closing(sqlite3.connect(db)) as con:
        con.execute(event_calendar_fetch.DDL)
        con.execute(crypto_perp_fetch.DDL)
        con.execute(macro_stress_fetch.DDL)
        con.execute(
            "CREATE TABLE finra_shvol (date TEXT, asset TEXT, short REAL, total REAL, PRIMARY KEY (date, asset))"
        )
        con.execute(
            "CREATE TABLE moex_macro (date TEXT, series TEXT, open REAL, high REAL, low REAL, close REAL, "
            "PRIMARY KEY (date, series))"
        )
        con.commit()
    return db


def test_event_calendar_shield_and_pead(tmp_path):
    db = _init_temp_db(tmp_path)
    with closing(sqlite3.connect(db)) as con:
        con.executemany(
            "INSERT INTO event_calendar (date, asset, event_type, detail) VALUES (?, ?, ?, ?)",
            [
                ("2026-12-16", "AAPL", "EARNINGS", "Q4 Earnings"),
                ("2026-12-16", "SBER", "EX_DIV", "MOEX div 33 RUB"),
                ("2026-12-12", "MSFT", "EARNINGS", "Recent Earnings"),
            ],
        )
        con.commit()

    emap = event_calendar_fetch.load_event_map(as_of_date="2026-12-15", db_path=db)
    aapl = event_calendar_fetch.event_for_asset("AAPL", "US", emap)
    assert aapl["event_risk"] == "HIGH"
    assert aapl["days_to_earnings"] == 1
    assert "Earnings in 1d" in aapl["note"]

    sber = event_calendar_fetch.event_for_asset("SBER", "RUS", emap)
    assert sber["event_risk"] == "HIGH"
    assert sber["days_to_exdiv"] == 1

    msft = event_calendar_fetch.event_for_asset("MSFT", "US", emap)
    assert msft["pead_window"] is True

    # Missing table read-only safety
    empty_db = str(tmp_path / "empty.db")
    sqlite3.connect(empty_db).close()
    emap_empty = event_calendar_fetch.load_event_map(as_of_date="2026-12-09", db_path=empty_db)
    assert "GLOBAL" in emap_empty
    assert any("FOMC" in m for m in emap_empty["GLOBAL"]["macro_events"])


def test_crypto_perp_crowding_and_session_frames(tmp_path):
    db = _init_temp_db(tmp_path)
    dates = pd.date_range("2026-09-01", periods=40, freq="D")
    rows = []
    for i, d in enumerate(dates):
        fr = 0.0001 if i < 39 else 0.0025
        rows.append((d.strftime("%Y-%m-%d"), "BTC", fr / 3.0, fr, 100000.0 + i * 500.0, 5e9, 1.15))
    with closing(sqlite3.connect(db)) as con:
        con.executemany(
            "INSERT INTO crypto_perp "
            "(date, asset, funding_rate, funding_8h_sum, open_interest, oi_value_usd, taker_buy_ratio) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()

    snap = crypto_perp_fetch.latest_crypto_perp(db)
    assert "BTC" in snap
    assert snap["BTC"]["crowding"] == "CROWDED_LONG"
    assert snap["BTC"]["funding_z30"] >= 2.0

    C = pd.DataFrame({"BTC": np.linspace(60000, 70000, len(dates))}, index=dates)
    pf = session_split.crypto_perp_frames(C, db_path=db)
    assert set(pf.keys()) == set(session_split.CRYPTO_PERP)
    assert np.isfinite(pf["perp_fr_z30"]["BTC"].iloc[-1])


def test_macro_stress_backwardation_and_vol_regime_summary(tmp_path):
    db = _init_temp_db(tmp_path)
    dates = pd.date_range("2026-09-01", periods=45, freq="B")
    rows = []
    moex_rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        v9 = 14.0 if i < 44 else 26.0
        v3 = 18.0 if i < 44 else 21.0
        hyg = 80.0 if i < 40 else 75.0
        ief = 95.0
        rows.extend([
            (ds, "VIX9D", v9),
            (ds, "VIX", (v9 + v3) * 0.5),
            (ds, "VIX3M", v3),
            (ds, "VVIX", 90.0 if i < 44 else 135.0),
            (ds, "HYG", hyg),
            (ds, "IEF", ief),
        ])
        rvi = 25.0 if i < 44 else 48.0
        rgbi = 110.0 if i < 40 else 106.0
        moex_rows.extend([
            (ds, "RVI", rvi, rvi, rvi, rvi),
            (ds, "RGBI", rgbi, rgbi, rgbi, rgbi),
            (ds, "CNYRUB", 12.5, 12.6, 12.4, 12.5),
        ])
    with closing(sqlite3.connect(db)) as con:
        con.executemany("INSERT INTO macro_stress VALUES (?, ?, ?)", rows)
        con.executemany("INSERT INTO moex_macro VALUES (?, ?, ?, ?, ?, ?)", moex_rows)
        con.commit()

    ms = macro_stress_fetch.latest_macro_stress(db)
    assert ms["available"] is True
    assert ms["backwardation"] is True
    assert ms["regime"] == "BACKWARDATION_STORM"

    summary = vol_regime.leading_stress_summary(db)
    assert summary["global"]["backwardation"] is True
    assert summary["moex"]["rus_storm"] is True


def test_session_split_finra_and_moex_frames(tmp_path):
    db = _init_temp_db(tmp_path)
    dates = pd.date_range("2026-08-01", periods=70, freq="B")
    finra_rows = []
    for i, d in enumerate(dates):
        sr = 0.42 if i < 69 else 0.72
        finra_rows.append((d.strftime("%Y-%m-%d"), "aapl", sr * 1000.0, 1000.0))
    with closing(sqlite3.connect(db)) as con:
        con.executemany("INSERT INTO finra_shvol VALUES (?, ?, ?, ?)", finra_rows)
        con.commit()

    C = pd.DataFrame({"AAPL": np.linspace(200.0, 220.0, len(dates))}, index=dates)
    r = np.log(C / C.shift(1))
    ff = session_split.finra_frames(C, r, db_path=db)
    assert set(ff.keys()) == set(session_split.FINRA)
    assert ff["finra_sr_z60"]["AAPL"].iloc[-1] > 2.0

    crowd = session_split.latest_finra_crowding(db_path=db)
    assert crowd["AAPL"]["crowding"] == "HEAVY_SHORT"


def test_levels_structural_overlay_har_and_sr():
    bars = []
    px = 100.0
    for i in range(60):
        # Create a clear resistance swing around 104.0 and support around 96.0
        wave = 4.0 * np.sin(i / 4.0)
        cl = px + wave
        bars.append({
            "date": f"2026-01-{(i % 28) + 1:02d}",
            "open": cl - 0.5,
            "high": cl + 1.5,
            "low": cl - 1.5,
            "close": cl,
        })
    ov = levels.structural_overlay(
        close=103.2,
        stop=101.2,
        side=1,
        bars=bars,
        sr_levels=[96.0, 104.0],
    )
    assert ov["har_typical_pct"] is not None
    assert ov["nearest_resistance"] == 104.0
    assert ov["room_to_barrier_r"] == 0.4
    assert ov["blocked_by_sr"] is True


def test_confluence_v2_calibration_and_backward_compat(tmp_path, monkeypatch):
    db = _init_temp_db(tmp_path)
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE ta_signal_log (date TEXT, asset TEXT, signal TEXT, side INT, horizon INT)")
        con.execute("INSERT INTO ta_signal_log VALUES ('2026-12-14', 'AAPL', 'vcp_coil_trend_long', 1, 20)")
        con.execute("CREATE TABLE rel_model_log (date TEXT, asset TEXT, grp TEXT, h INT, prob REAL, rank INT, n INT, third TEXT)")
        con.execute("INSERT INTO rel_model_log VALUES ('2026-12-14', 'AAPL', 'US', 20, 0.72, 10, 100, 'top')")
        con.execute("CREATE TABLE guru_log (date TEXT, asset TEXT, council_verdict TEXT, council_pct REAL, munger_score INT)")
        con.execute("INSERT INTO guru_log VALUES ('2026-12-14', 'AAPL', 'BUY', 82.0, 2)")
        con.commit()

    from core import dashboard, hybrid_rank

    monkeypatch.setattr(hybrid_rank, "latest", lambda _db=None: {"US": [{"asset": "AAPL", "rank": 5, "score": 0.9}]})
    monkeypatch.setattr(vol_regime, "latest", lambda _db=None: {"counts": {"calm": 80, "rough": 5}, "macro_stress": {"global": {}, "moex": {}}})
    monkeypatch.setattr(dashboard, "vol_storm_map", lambda _db=None: {})
    monkeypatch.setattr(
        dashboard,
        "rl_recommendations",
        lambda _db=None: {"AAPL": {"side": 1, "intraday": {"available": True, "decision": "WAIT PULLBACK", "wait_adv_bp": 42.0}}},
    )

    sessions_data = {
        "timing": {"assets": {"AAPL": {"action": "LONG", "pos": 1, "held": 3, "net_bp": 45.0}}},
        "assets": {
            "AAPL": {
                "market": "US",
                "today": [{"side": "BUY", "target": "overnight", "conf": 0.88, "strong": True}],
            }
        },
    }

    res = confluence_engine.get_high_conviction_confluence(db_path=db, sessions_data=sessions_data)
    assert res["total"] == 1
    assert len(res["high_conviction"]) == 1
    assert len(res["tier1"]) == 1
    sig = res["signals"][0]
    assert sig["tier"] == "TIER_1"
    assert sig["calibrated_prob"] >= 0.88
    assert sig["ta_aligned"] is True
    assert sig["guru_verdict"] == "BUY"
    assert "Proven TA (vcp_coil_trend_long)" in sig["confluence_reasons"]


def test_macro_context_store_and_rl_feature_shapes(tmp_path):
    from core import intraday_exec_rl as ier
    from core import macro_context as mc
    from core import timing_dpg as dpg
    from core import timing_iql as iql

    db = _init_temp_db(tmp_path)
    dates = pd.date_range("2026-10-01", periods=45, freq="B")
    with closing(sqlite3.connect(db)) as con:
        rows = []
        for d in dates:
            ds = d.strftime("%Y-%m-%d")
            rows.extend([
                (ds, "VIX9D", 24.0),
                (ds, "VIX3M", 20.0),
                (ds, "HYG", 78.0),
                (ds, "IEF", 95.0),
                (ds, "CRYPTO_FNG", 18.0),
                (ds, "STABLECOIN_MCAP", 2.0e11),
            ])
        con.executemany("INSERT INTO macro_stress VALUES (?, ?, ?)", rows)
        con.execute("INSERT INTO event_calendar VALUES ('2026-12-01', 'AAPL', 'EARNINGS', 'Q4')")
        con.commit()

    store = mc.MacroContextStore(db)
    ctx = store.features_for_dates("AAPL", "US", [d.strftime("%Y-%m-%d") for d in dates])
    assert set(ctx.keys()) == set(mc.CONTEXT_NAMES)
    assert len(ctx["macro_stress_c"]) == len(dates)
    assert np.all(np.isfinite(ctx["macro_stress_c"]))

    # Verify DPG extracts 16 features including the 4 universal context channels
    n = len(dates)
    series = {
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "probs": np.full(n, 0.65),
        "buy_thr": 0.55,
        "sell_thr": 0.45,
        "atr": np.full(n, 0.02),
        "close": np.linspace(100.0, 110.0, n),
        "taleb_hi": np.zeros(n, dtype=bool),
        "next_ret": np.zeros(n),
        **ctx,
    }
    X_dpg = dpg.extract_dpg_features(series)
    assert X_dpg.shape == (n, len(dpg.DPG_FEATURE_NAMES))
    assert len(dpg.DPG_FEATURE_NAMES) == 16

    # Verify IQL state row has 23 state features (19 base + 4 universal context)
    feat_iql = iql.iql_series_features(series)
    row = iql.iql_state_only_row(feat_iql, n - 1, {"pos": 0, "days_held": 0, "seg_ret": 0.0, "seg_peak": 0.0}, 1)
    assert len(row) == len(iql.IQL_STATE_NAMES) == 23

    # Verify 1H Snell state matrix has 24 features (20 base + 4 universal context)
    df_sess = pd.DataFrame({
        "bar_idx": [0, 1, 2],
        "f_pos": [0.0, 0.5, 1.0],
        "len_med": [6.0, 6.0, 6.0],
        "f_loc": [0.5, 0.4, 0.6],
        "f_d_prev_hi": [0.1, 0.1, 0.1],
        "f_d_prev_lo": [-0.1, -0.1, -0.1],
        "f_r1": [0.0, 0.1, -0.1],
        "f_r3": [0.0, 0.1, 0.0],
        "f_r6": [0.0, 0.1, 0.0],
        "f_r_open": [0.0, 0.1, 0.0],
        "f_gap": [0.0, 0.0, 0.0],
        "f_prev_ret": [0.1, 0.1, 0.1],
        "f_trend5": [0.2, 0.2, 0.2],
        "f_rv6": [1.0, 1.0, 1.0],
        "f_bar_range": [1.0, 1.0, 1.0],
        "f_path_eff": [0.5, 0.5, 0.5],
        "f_vol_rel": [1.0, 1.0, 1.0],
        "f_dow": [2.0, 2.0, 2.0],
    })
    X_exec = ier.build_session_State_matrix(df_sess, q=1, sig_strength=0.6, ctx={"macro_stress_c": 0.5, "event_risk_f": 1.0})
    assert X_exec.shape == (3, len(ier.EXEC_FEATURE_NAMES))
    assert len(ier.EXEC_FEATURE_NAMES) == 24
    assert float(X_exec[0, -1]) == 1.0

