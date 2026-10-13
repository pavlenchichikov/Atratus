"""Findings of the wave-2 review: event semantics, round-number steps, Chandelier, calendar rules."""
import numpy as np
import pandas as pd
import pytest

from core.ta import events, levels, signals
from core.ta import indicators as ind
from tests.test_ta_signals import _ohlcv


def test_vwap_cross_fires_only_on_a_cross_of_vwap():
    d = signals.prepare(_ohlcv(n=3000, seed=4))
    w = ind.vwap(d.high, d.low, d.close, d.volume)
    crosses = int((events.cross_up(d.close, w) | events.cross_down(d.close, w)).sum())
    fired = int((signals.SIGNALS["vwap_cross"].fn(d) != 0).sum())
    assert fired <= crosses


@pytest.mark.parametrize("price,step", [(1.08, 0.02), (285.0, 5.0), (150.0, 2.0),
                                        (65000.0, 1000.0), (0.0934, 0.001)])
def test_round_steps_are_about_one_to_two_percent(price, step):
    assert levels.round_step(price) == pytest.approx(step)


def test_round_numbers_skip_a_missing_close():
    df = _ohlcv(n=50)
    df.loc[df.index[20], "close"] = np.nan
    assert levels.level_table(df)["round_numbers"][20] == []


def test_chandelier_leaves_a_long_when_the_long_stop_breaks_even_in_a_wide_range():
    # one spike high and one spike low make the 22-bar range wider than 6 ATR: every
    # close sits above the short stop AND below the long stop. A long must still exit.
    n = 60
    c = pd.Series([100.0] * n)
    h, lo = c + 1, c - 1
    h.iloc[30], lo.iloc[31] = 200.0, 0.0
    d = ind.chandelier(h, lo, c)
    assert (d.iloc[33:52] == -1).any() and (d.iloc[33:52] == 1).any()


def test_halloween_is_gone_and_turn_of_month_fires_on_the_last_business_day():
    from core.ta.signals_stats import CALENDAR
    assert "halloween" not in signals.SIGNALS and "halloween" not in CALENDAR
    idx = pd.bdate_range("2026-01-26", "2026-02-06")
    d = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)
    tom = signals.SIGNALS["turn_of_month"].fn(d)
    assert list(tom[tom == 1].index.strftime("%Y-%m-%d")) == ["2026-01-30"]


def test_calendar_rules_are_scored_at_one_bar_only(tmp_path):
    import sqlite3

    import ta_scan
    from tests.test_ta_scan import _db
    path = _db(tmp_path, [("AAA", 1000.0)])
    ta_scan.scan(path, assets=["AAA"], horizons=[1, 5], holds={})
    con = sqlite3.connect(path)
    hs = {h for (h,) in con.execute("SELECT DISTINCT horizon FROM ta_signal_stats WHERE signal='dow_mon'")}
    con.close()
    assert hs == {1}


def test_point_events_on_consecutive_bars_both_count():
    calm = [(100, 100.5, 99.5, 100)] * 30
    rows = calm + [(100, 104, 99.8, 103.8), (103.8, 108, 103.6, 107.8)]   # two wide up bars
    o, h, lo, c = zip(*rows)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0},
                      index=pd.bdate_range("2021-01-01", periods=len(o)))
    out = signals.SIGNALS["wide_bar_follow"].fn(signals.prepare(df))
    assert out.iloc[-2] == 1 and out.iloc[-1] == 1
