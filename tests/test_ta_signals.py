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
    from core.ta.signals_stats import CALENDAR
    for df in (_ohlcv(n=60), _ohlcv(n=300, flat=True)):
        table = signals.signal_table(df, has_volume=True)
        assert set(np.unique(table.to_numpy())) <= {-1, 0, 1}
    flat = signals.signal_table(_ohlcv(n=300, flat=True), has_volume=True)
    assert not flat.drop(columns=list(CALENDAR)).to_numpy().any()


def _family(name):
    return [n for n, s in signals.SIGNALS.items() if s.family == name]


def test_wave_two_volatility_and_volume_families():
    assert len(_family("volatility")) == 8 and len(_family("volume")) == 9
    assert all(signals.SIGNALS[n].needs_volume for n in _family("volume"))


def test_volume_rules_are_skipped_without_volume():
    table = signals.signal_table(_ohlcv(), has_volume=False)
    assert not set(_family("volume")) & set(table.columns)


def test_volume_rules_survive_gaps_of_zero_volume():
    df = _ohlcv()
    df.loc[df.index[200:260], "volume"] = 0.0
    table = signals.signal_table(df, has_volume=True)
    assert set(np.unique(table[_family("volume")].to_numpy())) <= {-1, 0, 1}


def test_divergence_family_and_a_constructed_bullish_divergence():
    from core.ta.signals_divergence import divergence
    assert len(_family("divergence")) == 5
    # two falling lows in price, the indicator's second low higher than its first
    price = [100 - i for i in range(20)] + [80 + i for i in range(10)] + \
            [90 - 1.5 * i for i in range(14)] + [69 + i for i in range(12)]
    c = pd.Series(price, dtype=float, index=pd.bdate_range("2020-01-01", periods=len(price)))
    d = pd.DataFrame({"open": c, "high": c + 0.3, "low": c - 0.3, "close": c, "volume": 1.0})
    ind_ = pd.Series(np.r_[np.linspace(50, 20, 20), np.linspace(20, 45, 10),
                           np.linspace(45, 30, 14), np.linspace(30, 50, 12)], index=c.index)
    out = divergence(d, ind_)
    assert (out == 1).sum() == 1 and (out == -1).sum() == 0


def test_divergence_with_too_few_swings_is_zero():
    from core.ta.signals_divergence import divergence
    d = _ohlcv(n=40)
    assert not divergence(d, d["close"]).any()


def _bars(rows):
    """rows: (open, high, low, close); 30 calm bars first so ATR exists."""
    calm = [(100, 100.5, 99.5, 100)] * 30
    o, h, lo, c = zip(*(calm + rows))
    idx = pd.bdate_range("2021-01-01", periods=len(o))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx)


def test_candle_family_size():
    from core.ta.signals_bars import BAR_BASES
    base = [n for n in _family("candle") if not n.startswith("cdl_")]
    assert len(base) == 28 and len(BAR_BASES) == 30
    assert len(_family("candle")) == 28 + 30 * 8

    # Construct a pin bar at a 15-bar low after a downtrend and an ID/NR4 breakout
    fall = [(100 - i, 100.3 - i, 99.5 - i, 99.7 - i) for i in range(16)]
    pin = fall + [(84.5, 84.7, 81.0, 84.4)]  # long lower wick >= 2.5x tiny body, >= 65% range
    assert signals.SIGNALS["pin_bar"].fn(signals.prepare(_bars(pin))).iloc[-1] == 1

    base_bars = [(100, 101.0, 99.0, 100.2), (100.2, 102.0, 98.0, 100.5),
                 (100.5, 100.8, 100.2, 100.6), (100.7, 102.5, 100.5, 102.3)]
    assert signals.SIGNALS["id_nr4"].fn(signals.prepare(_bars(base_bars))).iloc[-1] == 1


def test_a_bullish_engulfing_after_a_fall_fires_long():
    fall = [(100 - i, 100.2 - i, 98.8 - i, 99 - i) for i in range(6)]
    df = _bars(fall + [(94.5, 94.6, 93.8, 94.0), (93.9, 95.6, 93.7, 95.5)])
    assert signals.SIGNALS["engulfing"].fn(signals.prepare(df)).iloc[-1] == 1


def test_zero_range_bars_fire_no_candle():
    df = _bars([(100, 100, 100, 100)] * 10)
    table = signals.signal_table(df, has_volume=True)
    assert not table[_family("candle")].iloc[30:].to_numpy().any()


def test_statistical_family_and_calendar_rules():
    from core.ta.signals_stats import CALENDAR
    assert len(_family("statistical")) == 9
    df = _ohlcv(n=300)
    d = signals.prepare(df)
    mon = signals.SIGNALS["dow_mon"].fn(d)
    assert (mon[d.index.dayofweek == 0] == 1).all() and not mon[d.index.dayofweek != 0].any()
    tom = signals.SIGNALS["turn_of_month"].fn(d)
    last_bday = (d.index + pd.offsets.BDay(1)).month != d.index.month
    assert (tom[last_bday] == 1).all() and not tom[~last_bday].any()
    assert set(CALENDAR) <= set(_family("statistical"))


def test_gap_fill_fades_the_gap():
    df = _bars([(100, 100.5, 99.5, 100), (103, 103.5, 102.5, 103)])   # gap up of 3 ATR
    assert signals.SIGNALS["gap_fill"].fn(signals.prepare(df)).iloc[-1] == -1
