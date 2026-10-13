"""Levels: causal, the known pivot formulas, and swings confirmed only after the move."""
import pandas as pd
import pytest

from core.ta import levels, swings
from tests.test_ta_signals import _ohlcv


def test_zigzag_confirms_a_high_only_after_a_two_atr_drop():
    c = pd.Series([100 + i for i in range(30)] + [129 - 3 * i for i in range(20)], dtype=float)
    pts = swings.zigzag(c + 0.5, c - 0.5, c, k=2.0, n=5)
    top = next(p for p in pts if p["kind"] == "H")
    assert top["i"] == 29 and top["confirmed"] > 29


def test_weekly_classic_pivots_use_the_previous_week():
    idx = pd.bdate_range("2026-01-05", periods=10)          # Mon..Fri, Mon..Fri
    df = pd.DataFrame({"open": 10.0, "high": [12, 13, 14, 13, 12, 20, 20, 20, 20, 20],
                       "low": [8, 9, 9, 9, 10, 15, 15, 15, 15, 15],
                       "close": [11, 12, 13, 12, 11, 18, 18, 18, 18, 18], "volume": 1.0}, index=idx)
    table = levels.level_table(df)
    p = (14 + 8 + 11) / 3
    lv = table["pivot_classic"][6]                         # Tuesday of week 2
    assert lv[0] == pytest.approx(p) and lv[1] == pytest.approx(2 * p - 8)
    assert table["pivot_classic"][3] == []                 # week 1 has no previous week


@pytest.mark.parametrize("kind", sorted(levels.LEVEL_KINDS))
def test_every_level_kind_is_causal(kind):
    df = _ohlcv()
    full = levels.level_table(df)[kind]
    for t in (320, 451, 599):
        part = levels.level_table(df.iloc[:t + 1])[kind]
        assert part[-1] == pytest.approx(full[t]), (kind, t)


def test_short_data_gives_empty_levels():
    table = levels.level_table(_ohlcv(n=10))
    assert all(len(v) == 10 for v in table.values())


def test_twenty_level_kinds_and_volume_kinds_dropped_without_volume():
    assert len(levels.LEVEL_KINDS) == 20
    t = levels.level_table(_ohlcv(n=400), has_volume=False)
    assert not levels.VOLUME_KINDS & set(t)


def test_round_steps_for_small_and_large_prices():
    assert levels.round_step(0.0934) == pytest.approx(0.001)
    assert levels.round_step(285.0) == pytest.approx(5.0)
    assert levels.round_step(65000.0) == pytest.approx(1000.0)
    assert levels.round_step(0.0) > 0


def test_prev_day_and_unfilled_gap_levels():
    idx = pd.bdate_range("2026-03-02", periods=6)
    df = pd.DataFrame({"open": [10, 10, 12, 12, 12, 12], "high": [10.5, 10.5, 12.5, 12.5, 12.5, 12.5],
                       "low": [9.5, 9.5, 11.5, 11.5, 11.5, 11.5], "close": [10, 10, 12, 12, 12, 12],
                       "volume": 1.0}, index=idx)
    t = levels.level_table(df)
    assert t["prev_day_hl"][3] == pytest.approx([12.5, 11.5])
    assert 10.5 in t["unfilled_gaps"][5]           # the gap up from 10.5 to 11.5 is still open
