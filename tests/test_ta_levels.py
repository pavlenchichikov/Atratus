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
