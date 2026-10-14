"""Wave 10: the placebo is drawn from bars like the signal bar (same direction, same range
tercile in ATR), so a pattern is credited only with what it adds over "a big up / down bar"."""
import numpy as np
import pandas as pd

from core.ta import evaluate as ev
from core.ta.indicators import atr


def _walk(n=900, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    w = np.abs(rng.normal(0, 0.01, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w), "low": np.minimum(o, c) * (1 - w),
                         "close": c, "volume": 1.0}, index=pd.bdate_range("2015-01-01", periods=n))


def _picks(d, g, **kw):
    picks, orig = [], ev._trade_r_many

    def spy(hi_w, lo_w, cl, idx, *a, **k):
        picks.extend(int(j) for j in np.ravel(idx))      # per breakout: its bar, then the placebo
        return orig(hi_w, lo_w, cl, idx, *a, **k)
    ev._trade_r_many = spy
    try:
        ev.pattern_trades(d, [g], **kw)
    finally:
        ev._trade_r_many = orig
    return picks


def _geo(d, i):
    c = float(d.close.iloc[i])
    return {"name": "wedge", "bar": i, "side": 1, "level": c, "stop": c * 0.97, "target": c * 1.06}


def test_the_placebo_comes_from_bars_like_the_signal_bar():
    d = _walk()
    key = ev.bar_key(d)
    i = 700
    picks = _picks(d, _geo(d, i))
    assert len(picks) == 1 + ev.PLACEBO_K and all(key[j] == key[i] for j in picks)


def test_bar_key_is_direction_and_range_tercile():
    d = _walk()
    key = ev.bar_key(d)
    up = (d.close >= d.open).to_numpy()
    assert set(np.unique(key)) <= {0, 1, 2, 3, 10, 11, 12, 13}
    assert ((key >= 10) == up)[30:].all()


def test_an_outer_key_is_combined_with_the_bar_key():
    d = _walk(3000)
    hour = np.arange(len(d)) % 3
    key = hour * 100 + ev.bar_key(d, group=hour)
    i = 2400
    picks = _picks(d, _geo(d, i), match=hour)
    assert picks and all(key[j] == key[i] for j in picks)


def test_the_three_range_terciles_rise_with_the_range():
    d = _walk()
    terc = ev.bar_key(d)[30:] % 10
    rng = ((d.high - d.low) / atr(d.high, d.low, d.close)).to_numpy()[30:]
    assert set(terc) == {0, 1, 2}
    assert rng[terc == 0].max() <= rng[terc == 1].min() and rng[terc == 1].max() <= rng[terc == 2].min()


def test_a_bar_without_a_range_is_not_a_big_bar():
    # a flat stale start (high == low == close) has ATR 0 and a 0/0 range; it must get its
    # own cell, not join the big bars where breakouts sit
    d = _walk()
    d.iloc[:120, :4] = 100.0
    assert (ev.bar_key(d)[30:120] % 10 == 3).all()


def test_terciles_are_cut_within_each_outer_group():
    # hourly: the open hour has big bars, midday small ones; a global cut would leave the
    # cells "open hour, small bar" nearly empty and drop their signals
    d = _walk(1200)
    grp = np.arange(len(d)) % 2
    d.loc[grp == 1, "high"] = d.loc[grp == 1, ["open", "close"]].max(axis=1) * 1.05
    key = ev.bar_key(d, group=grp)
    for g in (0, 1):
        assert set(key[30:][grp[30:] == g] % 10) == {0, 1, 2}


def test_mean_of_equals_numpy_mean_to_the_bit():
    rng = np.random.default_rng(3)
    for n in list(range(1, 13)) * 300:
        xs = list(rng.normal(0, 1, n) * 10.0 ** rng.integers(-6, 4, n))
        assert ev._mean_of(xs) == float(np.mean(xs))
