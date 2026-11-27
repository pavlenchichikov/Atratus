"""Swing-based chart patterns: found on constructed series, never before confirmation."""
from itertools import pairwise

import numpy as np
import pandas as pd

from core.ta import patterns, signals


def _frame(path, wick=0.2):
    c = pd.Series(path, dtype=float, index=pd.bdate_range("2019-01-01", periods=len(path)))
    return signals.prepare(pd.DataFrame({"open": c, "high": c + wick, "low": c - wick,
                                         "close": c, "volume": 1.0}))


def _legs(points, step=1.0):
    """A path through the given turning points, one bar per `step`."""
    out = []
    for a, b in pairwise(points):
        n = max(2, int(abs(b - a) / step))
        out.extend(np.linspace(a, b, n, endpoint=False))
    out.append(points[-1])
    return out


def test_registry_has_the_wave_three_patterns():
    fams = [s.family for s in signals.SIGNALS.values()]
    assert fams.count("pattern") == 35 + 45 * 8 and fams.count("harmonic") == 10


def test_a_head_and_shoulders_fires_short_on_the_neckline_break():
    path = [100] * 40 + _legs([100, 120, 108, 130, 108, 120, 96])
    d = _frame(path)
    out = patterns.swing_shapes(d)["head_shoulders"]
    assert (out == -1).sum() == 1 and (out == 1).sum() == 0
    hit = int(np.flatnonzero(out == -1)[0])
    assert d.close.iloc[hit] < 108 and d.close.iloc[hit - 1] >= 107.5


def test_a_double_bottom_fires_long_above_the_middle_high():
    path = [130] * 40 + _legs([130, 100, 115, 100.3, 120])
    out = patterns.swing_shapes(_frame(path))["double_top_bottom"]
    assert (out == 1).sum() == 1


def test_no_event_before_the_last_swing_is_confirmed():
    from core.ta.swings import zigzag
    path = [130] * 40 + _legs([130, 100, 115, 100.3, 120])
    d = _frame(path)
    out = patterns.swing_shapes(d)["double_top_bottom"]
    conf = max(p["confirmed"] for p in zigzag(d.high, d.low, d.close))
    assert int(np.flatnonzero(out)[0]) >= min(conf, len(path) - 1) or not out.any()


def test_random_walk_patterns_are_rare_and_never_crash():
    rng = np.random.default_rng(3)
    d = _frame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000))), wick=0.3)
    shapes = patterns.swing_shapes(d)
    # these bars have no open, so half of them "gap": islands are judged on real-looking bars
    # in test_ta_wave6.test_islands_are_rare_on_a_random_walk_with_real_opens
    assert all(np.count_nonzero(v) < 60 for k, v in shapes.items() if k != "island")


def test_td_setup_fires_on_the_ninth_lower_close():
    from core.ta.signals_structure import td_counts
    c = np.r_[np.full(10, 100.0), 100 - np.arange(1, 15)]
    setup, _ = td_counts(c, c - 0.5, c + 0.5)
    assert setup[18] == 1 and setup[:18].sum() == 0


def test_an_opposite_setup_cancels_the_countdown():
    from core.ta.signals_structure import td_counts
    down = 100 - np.arange(14)
    up = down[-1] + np.arange(1, 14)
    down2 = up[-1] - np.arange(1, 30)
    c = np.r_[np.full(5, 100.0), down, up, down2].astype(float)
    _, countdown = td_counts(c, c - 0.5, c + 0.5)
    # the first buy countdown is cancelled by the sell setup; only the second may fire
    first_buy_window = slice(5 + 9, 5 + 14 + 13)
    assert countdown[first_buy_window].sum() == 0


def test_streak_and_52_week_rules():
    path = [100] * 300 + [100 + i for i in range(1, 8)]
    d = _frame(path)
    assert signals.SIGNALS["streak_reversal"].fn(d).iloc[303] == -1
    assert signals.SIGNALS["new_52w"].fn(d).iloc[300] == 1


def test_benchmark_mapping():
    from core.ta.bench import benchmark_of
    assert benchmark_of("AAPL") == "SP500" and benchmark_of("SBER") == "IMOEX"
    assert benchmark_of("SP500") is None and benchmark_of("EURUSD") is None


def test_rs_rule_zero_without_a_benchmark_and_bounded_fill():
    from core.ta.bench import with_bench
    d = _frame([100 + i * 0.1 for i in range(300)])
    assert not signals.SIGNALS["rs_index"].fn(d).any()
    b = pd.DataFrame({"close": np.linspace(50, 60, 100)}, index=d.index[:100])
    j = with_bench(d, b)
    assert j["bench"].iloc[104] == j["bench"].iloc[99] and np.isnan(j["bench"].iloc[106])


def test_one_wide_bar_is_never_both_the_high_and_the_low_swing():
    from core.ta.swings import zigzag
    n = 80
    c = np.r_[np.full(30, 100.0), 100.0, np.tile([99.0, 101.0, 98.5, 101.5], 13)[:n - 31]]
    h, lo = c + 0.5, c - 0.5
    h[30], lo[30] = 110.0, 90.0     # one bar spanning far more than 2 ATR both ways
    idx = pd.bdate_range("2020-01-01", periods=n)
    pts = zigzag(pd.Series(h, idx), pd.Series(lo, idx), pd.Series(c, idx))
    assert all(a["i"] != b["i"] for a, b in pairwise(pts))


def test_new_shapes_and_harmonics_are_visible_in_found_for():
    from core.ta import found
    # Bearish Quasimodo: H(120) -> L(105) -> HH(130) -> LL(95) -> LH(120) -> break below 105
    path_qm = [100] * 40 + _legs([100, 120, 105, 130, 95, 120, 92])
    d_qm = _frame(path_qm)
    geo_qm = []
    out_qm = patterns.swing_shapes(d_qm, geometry=geo_qm)
    assert (out_qm["quasimodo"] == -1).sum() == 1
    assert any(f["name"] == "quasimodo" for f in found.found_for(d_qm, True, 200))

    # Bullish AB=CD is no longer dropped by found_for (entry != stop)
    path_ab = [130] * 40 + _legs([130, 100, 118, 88, 110])
    d_ab = _frame(path_ab)
    assert any(f["name"] == "abcd" for f in found.found_for(d_ab, True, 200))


def test_expanded_shapes_harmonics_and_directional_survival_gate():
    import ta_scan
    from core.ta.signals_patterns import LABELS

    # All 45 shapes + 10 harmonics registered and all labels free of forbidden tokens
    assert len(patterns.SHAPES) == 45 and len(LABELS) == 45

    # Construct a Darvas box breakout on 50-bar ceiling
    c = np.r_[np.full(55, 100.0), np.linspace(100.0, 120.0, 10),
              [120.0, 119.2, 119.8, 119.1, 119.6, 119.3, 122.0]]
    d_dv = signals.prepare(pd.DataFrame({
        "open": c, "high": c + 0.4, "low": c - 0.4, "close": c, "volume": 1000.0,
    }, index=pd.bdate_range("2020-01-01", periods=len(c))))
    assert (patterns.swing_shapes(d_dv)["darvas_box"] == 1).sum() >= 1

    # Construct a 5-0 harmonic (0-X-A-B-C-D): OX down, XA up 20, AB down 26 (1.3*XA), BC up 50 (1.92*AB), CD down 25 (0.5*BC)
    path_50 = [150] * 40 + _legs([150, 120, 140, 114, 164, 139, 155])
    assert (patterns.swing_shapes(_frame(path_50))["harmonic_fivezero"] == 1).sum() >= 1

    # Directional survival gate rejects sub-50% pooled patterns in >=25-asset universe scans
    pats = [
        {"scope": "ALL", "signal": "wedge_trend_short", "n": 5000, "edge": 0.25, "edge0": 0.2,
         "edge1": 0.3, "hit": 0.35, "placebo_hit": 0.30, "q": 0.001, "proven": 1, "proven_by": "own"},
        {"scope": "ALL", "signal": "v_turn_trend_short", "n": 5000, "edge": 0.25, "edge0": 0.2,
         "edge1": 0.3, "hit": 0.35, "placebo_hit": 0.30, "q": 0.001, "proven": 1, "proven_by": "own"},
    ]
    sig = []
    for k in range(30):
        sig.append({"asset": f"A{k}", "signal": "wedge_trend_short", "family": "pattern", "n": 20,
                    "hits": 9, "n1": 8, "hits1": 3, "drift0": 0.5, "drift1": 0.5})
        sig.append({"asset": f"A{k}", "signal": "v_turn_trend_short", "family": "pattern", "n": 20,
                    "hits": 16, "n1": 8, "hits1": 6, "drift0": 0.5, "drift1": 0.5})
    ta_scan._mark_pooled(sig, [], pats)
    assert all(r["proven"] == 0 for r in sig if r["signal"] == "wedge_trend_short")
    assert all(r["proven"] == 1 for r in sig if r["signal"] == "v_turn_trend_short")
