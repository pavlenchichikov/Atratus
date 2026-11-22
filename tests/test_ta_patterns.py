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
    assert fams.count("pattern") == 21 + 216 and fams.count("harmonic") == 6  # 21 shapes + 27 x 2 modes x 2 sides x (plain, volume)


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
