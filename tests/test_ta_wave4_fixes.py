"""Wave 4 review fixes, one test per finding."""
import sqlite3
import threading

import numpy as np
import pandas as pd

import ta_scan
from core import recommendation
from core.ta import data_check, evaluate, live, patterns, signals, signals_patterns, trend
from tests.test_ta_data_check import _stock


def test_one_bad_print_is_cut_not_a_reason_to_refuse_the_asset():
    df = _stock(seed=4)
    df.iloc[500, :4] *= 5.5                   # one x5.5 print, back the next day (VXD 2021-07-13)
    out, status = data_check.clean_history(df)
    assert status == "ok" and out.index[0] >= df.index[501]
    df2 = _stock(seed=4)
    df2.iloc[500, :4] *= 2.5                  # below the jump limit: winsorized, not refused
    assert data_check.clean_history(df2)[1] == "ok"


def test_close_only_history_still_feeds_the_trend_systems(tmp_path):
    path = str(tmp_path / "market.db")
    df = _stock(n=1200)
    df.iloc[:600, df.columns.get_loc("high")] = df["close"].iloc[:600]
    df.iloc[:600, df.columns.get_loc("low")] = df["close"].iloc[:600]
    df = df.reset_index(names="Date")
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(path) as con:
        df.to_sql("aaa", con, index=False)
    *_rows, status, extra = ta_scan._asset_rows_unsafe((path, "AAA", [5], ()))
    assert status == "ok" and len(extra["trend"]) == 1200


def test_proven_map_gives_the_proof_bar_not_the_drift(tmp_path):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, horizon, bar, drift0, drift1, proven)")
    con.execute("INSERT INTO ta_signal_stats VALUES ('XX', 'trend_donchian_55_20', 20, NULL, 0.5, 0.5, 1)")
    assert live.proven_map(con, "XX") == {("trend_donchian_55_20", 20): None}
    assert not live.suspended([False] * 40, None)


def _close(values):
    return pd.Series(values, dtype=float, index=pd.bdate_range("2015-01-01", periods=len(values)))


def test_the_donchian_exit_is_tomorrows_level_and_cross_systems_show_none():
    c = _close(np.r_[np.full(60, 100.0), np.linspace(101, 130, 40)])
    assert trend.state(c, "donchian_55_20")["exit"] == c.iloc[-20:].min()
    up = _close(np.linspace(100, 200, 400))
    assert trend.state(up, "sma_50_200")["exit"] is None
    assert trend.state(up, "ema_20_100")["exit"] is None
    st = trend.state(up, "donchian_55_20_sma200")
    from core.ta.indicators import sma
    assert st["exit"] == max(up.iloc[-20:].min(), float(sma(up, 200).iloc[-1]))


def test_a_breakout_is_recorded_once():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, 3000)))
    d = signals.prepare(pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c,
                                      "volume": 1.0}, index=pd.bdate_range("2010-01-01", periods=3000)))
    geo = []
    patterns.swing_shapes(d, geometry=geo)
    keys = [(g["name"], g["bar"], g["side"]) for g in geo]
    assert len(keys) == len(set(keys)) > 0


def test_a_pooled_ticket_does_not_quote_the_assets_thin_record():
    nums = recommendation.ta_ticket_numbers({"hit": 0.33, "n": 9, "bar": None, "evidence": "ALL Sharpe 0.5"})
    assert nums["record"]["hit"] is None and nums["record"]["source"] == "pooled"


def test_the_shape_memo_never_hands_one_frame_the_shapes_of_another():
    frames = []
    for k in range(6):
        rng = np.random.default_rng(k)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 450)))
        frames.append(signals.prepare(pd.DataFrame(
            {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0},
            index=pd.bdate_range("2024-01-01", periods=450))))
    want = [patterns.swing_shapes(f)["double_top_bottom"] for f in frames]
    bad = []

    def work(i):
        for _ in range(30):
            got = signals_patterns._shapes(frames[i])["double_top_bottom"]
            if not np.array_equal(got, want[i]):
                bad.append(i)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad


def test_trade_r_reports_the_target_hit_itself():
    hi = np.array([10, 10.5, 12.2, 10.0])
    lo = np.array([10, 9.5, 9.6, 9.0])
    cl = np.array([10, 10.2, 12.0, 9.5])
    # the caller must not infer the hit from r == up after a division (11% of floats differ)
    assert evaluate.trade_r(hi, lo, cl, 0, 1, 0.7 * 3.1, 2.0, with_hit=True) == (0.7 * 3.1, True)
    assert evaluate.trade_r(hi, lo, cl, 0, 1, 5.0, 0.3, with_hit=True)[1] is False


def test_live_pattern_events_skip_breakouts_the_test_excluded():
    # price already beyond the measured target on the breakout bar: the test drops it
    g = {"name": "double_top_bottom", "bar": 0, "side": 1, "level": 100.0, "stop": 95.0, "target": 101.0}
    assert evaluate.tradable(g, close=102.0, atr=1.0) is None
    assert evaluate.tradable({**g, "target": 106.0}, close=102.0, atr=1.0) is not None


def test_trend_inputs_start_after_the_warm_up():
    c = _close(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 900))))
    d = signals.prepare(pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0}))
    fr = ta_scan._pooled_inputs(d, None)["trend"]
    assert fr.iloc[:trend.WARM_UP].isna().all().all() and fr.iloc[trend.WARM_UP + 5:].notna().any().all()


def test_the_ta_page_survives_a_pattern_with_one_half_empty(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import webapp
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {
        "signals": [], "levels": [], "scanned_at": "x", "trend": [{"scope": "ALL", "system": "x", "kind": "edge",
        "label": "X", "n_assets": 1, "sharpe": None, "sharpe0": None, "sharpe1": None, "bench": None,
        "bench0": None, "bench1": None, "maxdd": None, "bench_maxdd": None, "sharpe_low_cost": None,
        "q": None, "proven": 0}],
        "patterns": [{"signal": "s", "label": "S", "n": 40, "edge": 0.1, "edge0": None, "edge1": 0.1,
                      "hit": 0.3, "placebo_hit": 0.2, "q": 0.5, "proven": 0}]})
    assert TestClient(webapp.app).get("/ta").status_code == 200


def test_the_card_gives_no_verdict_on_a_corrupt_asset(tmp_path):
    path = str(tmp_path / "market.db")
    df = _stock(n=900)
    c = df["close"].to_numpy().copy()
    c[::2] *= 1.04
    df["close"] = c
    df = df.reset_index(names="Date")
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(path) as con:
        df.to_sql("btc", con, index=False)
        con.execute("CREATE TABLE ta_trend_stats (scope, system, kind, sharpe, bench, maxdd, bench_maxdd, "
                    "sharpe_low_cost, proven)")
        con.execute("INSERT INTO ta_trend_stats VALUES ('CRYPTO', 'donchian_55_20', 'edge', 1, 0.5, -0.1, "
                    "-0.2, 1, 1)")
    rows = live.trend_panel("BTC", path)
    assert rows and not any(r["proven"] for r in rows)


def test_unclassified_assets_get_no_class_of_their_own():
    assert "OTHER" not in ta_scan._class_scopes(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"])
