"""Wave 6: every chart pattern in the pooled with-trend test. New shapes (channel, diamond,
V-turn, rounding top/bottom, island reversal), and stop/target geometry for flags and
harmonics so they can be judged like the rest."""
import numpy as np
import pandas as pd

from core.ta import patterns, signals
from tests.test_ta_wave4 import _frame, _legs


def _bars(close, high=None, low=None):
    c = pd.Series(close, dtype=float, index=pd.bdate_range("2019-01-01", periods=len(close)))
    h = c + 0.2 if high is None else pd.Series(high, index=c.index, dtype=float)
    lo = c - 0.2 if low is None else pd.Series(low, index=c.index, dtype=float)
    return signals.prepare(pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": 1.0}))


def _shapes(d):
    geo = []
    return patterns.swing_shapes(d, geometry=geo), geo


def test_a_parallel_rising_channel_broken_down_fires_short():
    out, _ = _shapes(_frame([100] * 40 + _legs([100, 110, 104, 114, 108, 118, 112, 100])))
    assert (out["channel"] == -1).sum() == 1 and (out["wedge"] != 0).sum() == 0


def test_a_diamond_top_fires_short_below_its_last_low():
    out, _ = _shapes(_frame([100] * 40 + _legs([100, 110, 104, 116, 98, 112, 103, 108, 95])))
    assert (out["diamond"] == -1).sum() == 1


def test_a_v_bottom_fires_long_above_where_the_fall_began():
    path = ([90] * 30 + list(np.linspace(90, 100, 10)) + list(np.linspace(100, 84, 6))
            + list(np.linspace(85, 106, 7)) + [106] * 10)
    out, geo = _shapes(_frame(path))
    assert (out["v_turn"] == 1).sum() == 1
    g = next(x for x in geo if x["name"] == "v_turn")
    assert g["stop"] < 85 and g["target"] > 110


def test_a_rounding_bottom_fires_long_over_its_rim():
    x = np.linspace(-1, 1, 60)
    path = [100] * 40 + list(100 - 20 * (1 - x ** 2)) + list(np.linspace(100.5, 110, 15))
    out, geo = _shapes(_frame(path))
    hits = np.flatnonzero(out["rounding"] == 1)
    assert len(hits) == 1 and 99 <= hits[0] <= 103
    g = next(x for x in geo if x["name"] == "rounding")
    assert g["stop"] < 82 and g["target"] > 115


def test_an_island_top_fires_short_on_the_gap_down():
    c = np.r_[np.full(40, 100.0), np.full(3, 103.0), np.full(10, 99.0)]
    out, geo = _shapes(_bars(c))
    assert np.flatnonzero(out["island"] == -1).tolist() == [43]
    g = next(x for x in geo if x["name"] == "island")
    assert abs(g["stop"] - 103.2) < 1e-9


def test_a_flag_records_its_stop_and_pole_target():
    path = [100] * 40 + list(np.linspace(100, 112, 10)) + [111.6, 111.8, 111.5, 111.9, 111.7] + [113, 114]
    out, geo = _shapes(_frame(path))
    assert (out["flag"] == 1).sum() == 1
    g = next(x for x in geo if x["name"] == "flag")
    assert g["side"] == 1 and abs(g["stop"] - 111.3) < 1e-9 and g["target"] > g["level"] + 10


def test_a_harmonic_records_its_d_as_the_stop():
    path = [130] * 40 + _legs([130, 100, 130, 111.46, 120, 106.42, 125])
    _out, geo = _shapes(_frame(path))
    g = next(x for x in geo if x["name"] == "harmonic_gartley")
    assert g["side"] == 1 and abs(g["stop"] - 106.22) < 0.05 and g["target"] > g["stop"]


def test_every_shape_has_with_trend_and_volume_variants():
    for name in ("flag", "harmonic_bat", "channel", "diamond", "v_turn", "rounding", "island"):
        for side in ("long", "short"):
            assert f"{name}_trend_{side}" in signals.SIGNALS
            assert f"{name}_trend_{side}_vol" in signals.SIGNALS


def _events_reproduced_on_the_cut(rule, d, cuts):
    """An event at bar s must already be there when the data ends at s (no look-ahead)."""
    full = rule(d)
    for t in cuts:
        part = rule(d.iloc[:t])
        if not np.array_equal(np.asarray(part)[:t], np.asarray(full)[:t]):
            return False
    return True


def test_new_shapes_never_look_ahead_and_the_check_catches_a_one_bar_peek():
    rng = np.random.default_rng(4)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, 700)))
    hi, lo = c * (1 + np.abs(rng.normal(0, 0.006, 700))), c * (1 - np.abs(rng.normal(0, 0.006, 700)))
    gaps = rng.choice(700, 40, replace=False)
    c[gaps] *= 1.03
    hi[gaps] *= 1.03
    lo[gaps] *= 1.03
    d = _bars(c, hi, lo)
    cuts = list(range(250, 700, 37))
    for name in ("rounding", "island", "v_turn", "flag", "channel", "diamond"):
        assert _events_reproduced_on_the_cut(lambda x, n=name: patterns.swing_shapes(x)[n], d, cuts), name
    # positive control: a rule that reads the next close must fail the same check
    peek = lambda x: np.sign(x.close.shift(-1) - x.close).fillna(0).to_numpy()
    assert not _events_reproduced_on_the_cut(peek, d, cuts)


def test_a_flag_fires_once_per_move():
    path = ([100] * 40 + list(np.linspace(100, 112, 10)) + [111.6, 111.8, 111.5, 111.9, 111.7]
            + [113, 111.9, 112.0, 113.2, 113.5, 114])
    out, _ = _shapes(_frame(path))
    assert (out["flag"] == 1).sum() == 1


def test_no_islands_on_an_asset_that_gaps_every_morning():
    # a foreign listing (BYD, EWY): each US session opens far from the last close on the home
    # market's move, then barely moves; every bar is a "gap", none is an island reversal
    rng = np.random.default_rng(6)
    n = 300
    o, c = np.empty(n), np.empty(n)
    last = 100.0
    for t in range(n):
        o[t] = last + rng.choice([-1, 1]) * rng.uniform(1.0, 2.0)
        c[t] = o[t] + rng.normal(0, 0.1)
        last = c[t]
    hi, lo = np.maximum(o, c) + 0.05, np.minimum(o, c) - 0.05
    d = signals.prepare(pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1.0},
                                     index=pd.bdate_range("2019-01-01", periods=n)))
    assert (patterns.swing_shapes(d)["island"] == 0).all()


def test_a_channel_breaks_its_sloped_rail_not_the_last_swing_high():
    inside = [100] * 40 + _legs([100, 110, 104, 114, 108, 118, 112]) + list(np.linspace(112.5, 119, 7))
    out, _ = _shapes(_frame(inside))                # 119 tops the last high (118), not the rising rail
    assert (out["channel"] == 1).sum() == 0
    broken = [100] * 40 + _legs([100, 110, 104, 114, 108, 118, 112]) + list(np.linspace(112.5, 130, 10))
    out, geo = _shapes(_frame(broken))
    assert (out["channel"] == 1).sum() == 1
    g = next(x for x in geo if x["name"] == "channel")
    assert g["level"] > 118.5 and g["stop"] < g["level"]


def test_v_turn_and_island_targets_use_their_own_height():
    path = ([90] * 30 + list(np.linspace(90, 100, 10)) + list(np.linspace(100, 84, 6))
            + list(np.linspace(85, 106, 7)) + [106] * 10)
    _out, geo = _shapes(_frame(path))
    g = next(x for x in geo if x["name"] == "v_turn")
    assert abs((g["target"] - g["level"]) - (g["level"] - g["stop"])) < 0.5     # one V depth
    c = np.r_[np.full(40, 100.0), np.full(3, 103.0), np.full(10, 99.0)]
    _out, geo = _shapes(_bars(c))
    g = next(x for x in geo if x["name"] == "island")
    assert abs(g["level"] - 102.8) < 1e-9 and abs(g["target"] - (102.8 - 0.4)) < 1e-9


def test_close_only_bars_and_tiny_gaps_make_no_island():
    c = np.r_[np.full(40, 100.0), np.full(3, 103.0), np.full(10, 99.0)]
    flat = _bars(c, high=c, low=c)                  # close-only bars: every move is a "gap"
    assert (patterns.swing_shapes(flat)["island"] == 0).all()
    c2 = np.r_[np.full(40, 100.0), np.full(3, 100.45), np.full(10, 99.0)]   # gap up of 0.05, ATR ~0.4
    small = _bars(c2, high=c2 + 0.2, low=c2 - 0.2)  # a gap of a fraction of the bar size
    assert (patterns.swing_shapes(small)["island"] == 0).all()


def test_islands_are_rare_on_a_random_walk_with_real_opens():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000)))
    o = np.r_[100.0, c[:-1]] * np.exp(rng.normal(0, 0.002, 2000))    # opens near the last close
    wick = np.abs(rng.normal(0, 0.004, (2, 2000)))
    hi, lo = np.maximum(o, c) * (1 + wick[0]), np.minimum(o, c) * (1 - wick[1])
    d = signals.prepare(pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1.0},
                                     index=pd.bdate_range("2019-01-01", periods=2000)))
    assert np.count_nonzero(patterns.swing_shapes(d)["island"]) < 10
