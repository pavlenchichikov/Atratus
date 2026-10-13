"""Wave 4: trend systems and patterns with the trend as TA signals, judged pooled, written
onto the asset rows the card, the tickets and the journal already read."""
import sqlite3
from itertools import pairwise

import numpy as np
import pandas as pd

import ta_scan
from core.ta import evaluate as ev
from core.ta import patterns, signals


def _frame(path, wick=0.2):
    c = pd.Series(path, dtype=float, index=pd.bdate_range("2019-01-01", periods=len(path)))
    return signals.prepare(pd.DataFrame({"open": c, "high": c + wick, "low": c - wick,
                                         "close": c, "volume": 1.0}))


def _legs(points, step=1.0):
    out = []
    for a, b in pairwise(points):
        n = max(2, int(abs(b - a) / step))
        out.extend(np.linspace(a, b, n, endpoint=False))
    out.append(points[-1])
    return out


def test_trend_systems_and_patterns_with_the_trend_are_registered():
    s = signals.SIGNALS
    assert s["trend_donchian_55_20"].family == "system"
    assert "filter_sma200" not in s and "trend_filter_sma200" not in s
    assert s["double_top_bottom_trend_short"].family == "pattern"
    assert s["head_shoulders_trend_long"].family == "pattern"


def test_a_pattern_breakout_records_its_stop_and_measured_target():
    path = [100] * 40 + _legs([100, 120, 108, 130, 108, 120, 96])
    geo = []
    patterns.swing_shapes(_frame(path), geometry=geo)
    hs = [g for g in geo if g["name"] == "head_shoulders"]
    assert len(hs) == 1 and hs[0]["side"] == -1
    assert abs(hs[0]["stop"] - 120.2) < 0.5          # the right shoulder's high
    assert hs[0]["target"] < 108 - 20                  # the neckline minus the shape's height


def test_with_trend_keeps_only_events_on_the_side_of_the_200_day_trend():
    from core.ta.signals_patterns import with_trend
    close = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 300)])
    events = np.zeros(600, dtype=int)
    events[[250, 260, 560, 570]] = [1, -1, 1, -1]
    long_ = with_trend(events, close, 1)
    short = with_trend(events, close, -1)
    assert list(np.flatnonzero(long_)) == [250] and list(np.flatnonzero(short)) == [570]


def test_trade_r_counts_target_stop_both_and_expiry():
    hi = np.array([10, 10.5, 12.2, 10.0])
    lo = np.array([10, 9.5, 8.9, 9.0])
    cl = np.array([10, 10.2, 12.0, 9.5])
    assert ev.trade_r(hi, lo, cl, 0, 1, 2.0, 1.0) == -1.0           # bar 2 touches both: stop
    assert ev.trade_r(hi, lo, cl, 0, 1, 2.0, 2.0) == 2.0            # target first
    assert abs(ev.trade_r(hi, lo, cl, 0, 1, 5.0, 5.0, expiry=2) - 2.0) < 1e-9   # close at expiry


def _trending_db(tmp_path, names, flat=()):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    for k, name in enumerate(names):
        rng = np.random.default_rng(200 + k)
        n = 2600
        mu = np.repeat(rng.choice([-0.003, 0.003], n // 150 + 1), 150)[:n]
        c = 100 * np.exp(np.cumsum(rng.normal(mu, 0.01)))
        hi, lo = (c, c) if name in flat else (c * 1.006, c * 0.994)
        pd.DataFrame({"Date": pd.bdate_range("2014-01-01", periods=n).strftime("%Y-%m-%d"),
                      "open": c, "high": hi, "low": lo, "close": c, "volume": 1000.0}
                     ).to_sql(name.lower(), con, index=False)
    con.commit()
    con.close()
    return path


CRYPTO6 = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"]


def test_scan_proves_trend_by_class_and_marks_the_asset_rows(tmp_path):
    path = _trending_db(tmp_path, CRYPTO6)
    r = ta_scan.scan(path, assets=CRYPTO6, horizons=[5], holds={})
    con = sqlite3.connect(path)
    scopes = {s for (s,) in con.execute("SELECT DISTINCT scope FROM ta_trend_stats")}
    row = con.execute("SELECT proven, scope, evidence, bar, horizon FROM ta_signal_stats "
                      "WHERE asset='ETH' AND signal='trend_donchian_55_20'").fetchall()
    own = con.execute("SELECT DISTINCT scope FROM ta_signal_stats WHERE signal='rsi_2'").fetchall()
    con.execute("SELECT count(*) FROM ta_pattern_stats").fetchone()
    con.close()
    assert {"CRYPTO", "ALL"} <= scopes and r["trend_proven"] > 0
    assert len(row) == 1
    proven, scope, evidence, bar, h = row[0]
    assert proven == 1 and scope == "CRYPTO" and "Sharpe" in evidence and bar is None and h == 20
    assert own == [("asset",)]


def test_a_close_only_asset_still_gets_trend_rows_only(tmp_path):
    path = _trending_db(tmp_path, ["BTC", "ETH"], flat=("ETH",))
    ta_scan.scan(path, assets=["BTC", "ETH"], horizons=[5], holds={})
    con = sqlite3.connect(path)
    fams = {f for (f,) in con.execute("SELECT DISTINCT family FROM ta_signal_stats WHERE asset='ETH'")}
    con.close()
    assert fams == {"system"}
