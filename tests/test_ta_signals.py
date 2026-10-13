"""Signals: every rule is causal, fires on events only, and survives short or flat data."""
import numpy as np
import pandas as pd
import pytest

from core.ta import events, signals


def _ohlcv(n=600, seed=1, flat=False):
    rng = np.random.default_rng(seed)
    c = np.full(n, 100.0) if flat else 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    o = np.r_[c[0], c[:-1]]
    spread = 0 if flat else np.abs(rng.normal(0, 0.008, n)) * c
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread,
                         "low": np.minimum(o, c) - spread, "close": c,
                         "volume": rng.integers(1000, 5000, n).astype(float)}, index=idx)


def test_cross_and_first_fire_once():
    a = pd.Series([0, 1, 2, 3, 2, 1, 0.0])
    b = pd.Series([1.5] * 7)
    assert events.cross_up(a, b).tolist() == [False, False, True, False, False, False, False]
    assert events.cross_down(a, b).tolist() == [False] * 5 + [True, False]
    cond = pd.Series([False, True, True, False, True])
    assert events.first(cond).tolist() == [False, True, False, False, True]


def test_registry_has_the_wave_one_signals():
    trend = [n for n, s in signals.SIGNALS.items() if s.family == "trend"]
    osc = [n for n, s in signals.SIGNALS.items() if s.family == "oscillator"]
    assert len(trend) == 23 and len(osc) == 17


@pytest.mark.parametrize("name", sorted(signals.SIGNALS))
def test_every_signal_is_causal(name):
    df = _ohlcv()
    full = signals.SIGNALS[name].fn(df)
    for t in (320, 451, 599):
        part = signals.SIGNALS[name].fn(df.iloc[:t + 1])
        assert part.iloc[-1] == full.iloc[t], (name, t)


def test_the_causality_check_catches_a_look_ahead_rule():
    df = _ohlcv()

    def peek(d):
        return events.sides(d["close"].shift(-1) > d["close"], d["close"].shift(-1) < d["close"])
    full = peek(df)
    caught = any(peek(df.iloc[:t + 1]).iloc[-1] != full.iloc[t] for t in (320, 451, 599))
    assert caught


def test_signals_are_events_not_states():
    table = signals.signal_table(_ohlcv(), has_volume=True)
    # a state rule would be non-zero on long runs of bars; an event rule rarely twice in a row
    for name in table:
        x = table[name].to_numpy()
        repeats = np.sum((x[1:] != 0) & (x[1:] == x[:-1]))
        assert repeats <= max(3, 0.05 * np.count_nonzero(x)), name


def test_short_and_flat_data_give_zeros_without_errors():
    for df in (_ohlcv(n=60), _ohlcv(n=300, flat=True)):
        table = signals.signal_table(df, has_volume=True)
        assert set(np.unique(table.to_numpy())) <= {-1, 0, 1}
    flat = signals.signal_table(_ohlcv(n=300, flat=True), has_volume=True)
    assert not flat.to_numpy().any()
