"""Wave 7: candle and bar patterns judged like chart patterns (with the trend, volume,
pooled, their own BH family), a gap-and-go bar pattern, and the ABCD swing pattern."""
import numpy as np
import pandas as pd

import ta_scan
from core.ta import evaluate as ev
from core.ta import patterns, signals
from core.ta.indicators import sma
from tests.test_ta_wave4 import _frame, _legs


def test_candle_and_bar_patterns_get_trend_and_volume_variants():
    for base in ("engulfing", "hammer", "star", "inside_bar_break", "nr7_break", "gap_go"):
        for side in ("long", "short"):
            s = signals.SIGNALS[f"cdl_{base}_trend_{side}"]
            assert s.family == "candle"
            assert signals.SIGNALS[f"cdl_{base}_trend_{side}_vol"].needs_volume
            assert f"cdl_{base}_trend_{side}" in ta_scan.POOLED


def test_bar_geometry_stops_beyond_the_pattern_bars_and_targets_two_r():
    c = np.array([100, 101, 99, 102, 103.0])
    d = signals.prepare(pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0},
                                     index=pd.bdate_range("2020-01-01", periods=5)))
    ev_ = np.array([0, 0, 0, 1, 0])
    (g,) = ev.bar_geometry(d, ev_, "cdl_engulfing")
    assert g["bar"] == 3 and g["side"] == 1 and g["stop"] == 98.0 and g["bar_pattern"]
    assert g["target"] == 102 + 2 * (102 - 98)


def test_a_bar_pattern_is_confirmed_by_volume_alone():
    vol = np.r_[np.full(40, 100.0), 160.0]
    g = {"bar": 40, "target": 100.5, "level": 100.0, "bar_pattern": True}
    assert ev.confirmed(g, vol, atr=3.0)
    assert not ev.confirmed(g, np.r_[np.full(40, 100.0), 120.0], atr=3.0)


def _recs(key, mean, n, seed):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2015-01-01", periods=n, freq="D")
    side = -1 if "short" in key else 1
    return [(key, side, float(r), 0.0, False, 0.0, day) for r, day in zip(rng.normal(mean, 1.0, n), days)]


def test_candle_records_have_their_own_family():
    recs = _recs("wedge_trend_long", 0.1, 500, 1) + _recs("cdl_hammer_trend_long", 0.1, 800, 2)
    st = ev.pooled_patterns(recs)
    assert st["family_trend_long"]["n"] == 500 and st["family_cdl_trend_long"]["n"] == 800


def test_candle_tests_do_not_dilute_the_chart_pattern_bh():
    rng = np.random.default_rng(0)
    extras = {}
    for k, name in enumerate(["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"]):
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))),
                      index=pd.bdate_range("2020-01-01", periods=900))
        d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
        x = ta_scan._pooled_inputs(d, None)
        day = pd.Timestamp("2021-01-01") + pd.Timedelta(days=k)
        x["patterns"] = [("wedge_trend_short", -1, float(r), 0.0, False, 0.0, day + pd.Timedelta(days=j))
                         for j, r in enumerate(rng.normal(0.25, 1.0, 60))]
        x["patterns"] += [(f"cdl_c{i}_trend_long", 1, float(r), 0.0, False, 0.0, day + pd.Timedelta(days=j))
                          for i in range(8) for j, r in enumerate(rng.normal(0.0, 1.0, 40))]
        extras[name] = x
    _t, pats = ta_scan._pooled(extras, {a: 0.005 for a in extras}, 0.05, "now")
    chart = [r for r in pats if not r["signal"].startswith(("cdl_", "family_cdl")) and r["kind"] != "sides"
             and r["scope"] == "ALL"]
    assert [r["q"] for r in chart] == ev.bh([r["p"] for r in chart], 0.05)


def test_gap_and_go_follows_a_real_gap_only():
    c = np.r_[np.linspace(100, 110, 60), np.full(5, 113.0)]
    o = np.r_[c[0], c[:-1]]
    o[60] = 112.6                                   # session opens far above the last close
    d = signals.prepare(pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.2,
                                      "low": np.minimum(o, c) - 0.2, "close": c, "volume": 1.0},
                                     index=pd.bdate_range("2020-01-01", periods=65)))
    out = signals.SIGNALS["gap_go"].fn(d).to_numpy()
    assert np.flatnonzero(out).tolist() == [60] and out[60] == 1


def test_an_abcd_fires_at_d_with_its_stop_at_d():
    path = [130] * 40 + _legs([130, 100, 118, 88, 110])        # AB 30, BC 18 (0.6), CD 30
    geo = []
    out = patterns.swing_shapes(_frame(path), geometry=geo)["abcd"]
    assert (out == 1).sum() == 1
    g = next(x for x in geo if x["name"] == "abcd")
    assert abs(g["stop"] - 87.8) < 0.05 and g["target"] > g["stop"]


def test_live_candle_variant_is_the_base_event_taken_with_the_trend():
    rng = np.random.default_rng(8)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, 900)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.004, 900))
    d = signals.prepare(pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004,
                                      "low": np.minimum(o, c) * 0.996, "close": c, "volume": 1.0},
                                     index=pd.bdate_range("2019-01-01", periods=900)))
    base = signals.SIGNALS["engulfing"].fn(d).to_numpy()
    var = signals.SIGNALS["cdl_engulfing_trend_long"].fn(d).to_numpy()
    up = (d.close > sma(d.close, 200)).to_numpy()
    assert set(np.flatnonzero(var)) <= set(np.flatnonzero((base == 1) & up))
    assert (var != 0).sum() > 0


def test_overlapping_trades_of_one_asset_month_count_as_one_cluster():
    rng = np.random.default_rng(3)
    recs = []
    for m in range(60):                               # 60 asset-months, 10 near-copies each
        day = pd.Timestamp("2016-01-01") + pd.DateOffset(months=m)
        v = float(rng.normal(0.15, 1.0))
        recs += [("wedge_trend_long", 1, v + float(rng.normal(0, 0.05)), 0.0, False, 0.0,
                  day + pd.Timedelta(days=j), "AAA") for j in range(10)]
    st = ev.pooled_patterns(recs)["wedge_trend_long"]
    naive = st["edge"] / (np.std([r[2] for r in recs], ddof=1) / np.sqrt(len(recs)))
    assert st["t"] < naive / 2                        # about sqrt(10) smaller, not n = 600 independent


def test_a_candle_member_needs_its_own_t_of_1_96_to_be_carried_by_its_family():
    rows = [{"signal": "family_cdl_trend_long", "kind": "family", "n": 5000, "edge": 0.1, "edge0": 0.1,
             "edge1": 0.1, "t": 5.0, "p": 1e-7},
            {"signal": "cdl_hammer_trend_long", "kind": "pattern", "n": 300, "edge": 0.12, "edge0": 0.1,
             "edge1": 0.14, "t": 1.6, "p": 0.055, "shrunk": 0.1, "shrunk_sd": 0.02,
             "family": "family_cdl_trend_long"},
            {"signal": "wedge_trend_long", "kind": "pattern", "n": 300, "edge": 0.12, "edge0": 0.1,
             "edge1": 0.14, "t": 1.6, "p": 0.055, "shrunk": 0.1, "shrunk_sd": 0.02,
             "family": "family_trend_long"},
            {"signal": "family_trend_long", "kind": "family", "n": 5000, "edge": 0.1, "edge0": 0.1,
             "edge1": 0.1, "t": 5.0, "p": 1e-7}]
    for r in rows:
        r["q"] = 0.2 if r["kind"] == "pattern" else 1e-6
    ta_scan._prove_patterns(rows, 0.05)
    by = {r["signal"]: r for r in rows}
    assert not by["cdl_hammer_trend_long"]["proven"] and by["wedge_trend_long"]["proven"]
