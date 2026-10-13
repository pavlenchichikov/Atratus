"""DeMark TD Sequential and market-structure rules."""
import numpy as np
import pandas as pd

from core.ta import indicators as ind
from core.ta.events import cross_down, cross_up, first, sides
from core.ta.signals import register
from core.ta.swings import zigzag


def td_counts(close, low, high):
    c, lo, hi = (np.asarray(x, dtype=float) for x in (close, low, high))
    n = len(c)
    setup = np.zeros(n, dtype="int8")
    cd = np.zeros(n, dtype="int8")
    buy = sell = 0
    count_side, count = 0, 0
    for t in range(4, n):
        buy = buy + 1 if c[t] < c[t - 4] else 0
        sell = sell + 1 if c[t] > c[t - 4] else 0
        if buy == 9:
            setup[t] = 1
            count_side, count = 1, 0          # starts a buy countdown, cancels a sell one
        elif sell == 9:
            setup[t] = -1
            count_side, count = -1, 0
        elif count_side and t >= 2:
            if count_side == 1 and c[t] <= lo[t - 2] or count_side == -1 and c[t] >= hi[t - 2]:
                count += 1
            if count == 13:
                cd[t] = count_side
                count_side, count = 0, 0
    return setup, cd


@register("td_setup", "structure", "TD Sequential setup 9")
def _td_setup(d):
    return pd.Series(td_counts(d.close, d.low, d.high)[0], index=d.index)


@register("td_countdown", "structure", "TD Sequential countdown 13")
def _td_countdown(d):
    return pd.Series(td_counts(d.close, d.low, d.high)[1], index=d.index)


@register("break_of_structure", "structure", "Break of structure against the trend")
def _break_of_structure(d):
    c = d.close.to_numpy(dtype=float)
    out = np.zeros(len(c), dtype="int8")
    hs, ls = [], []
    pts = zigzag(d.high, d.low, d.close)
    j = 0
    armed = None                       # (side, level)
    for t in range(len(c)):
        while j < len(pts) and pts[j]["confirmed"] <= t:
            (hs if pts[j]["kind"] == "H" else ls).append(pts[j]["price"])
            j += 1
            if len(hs) >= 2 and len(ls) >= 2:
                if hs[-1] > hs[-2] and ls[-1] > ls[-2]:
                    armed = (-1, ls[-1])          # uptrend: losing the last low breaks it
                elif hs[-1] < hs[-2] and ls[-1] < ls[-2]:
                    armed = (1, hs[-1])
                else:
                    armed = None
        if armed and ((armed[0] == -1 and c[t] < armed[1]) or (armed[0] == 1 and c[t] > armed[1])):
            out[t] = armed[0]
            armed = None
    return pd.Series(out, index=d.index)


@register("streak_reversal", "structure", "Four bars one way (fade)")
def _streak_reversal(d):
    up, dn = d.close > d.close.shift(1), d.close < d.close.shift(1)

    def run(x):
        return x & x.shift(1, fill_value=False) & x.shift(2, fill_value=False) & x.shift(3, fill_value=False)
    return sides(first(run(dn)), first(run(up)))


@register("new_52w", "structure", "New 52-week high / low")
def _new_52w(d):
    hh = d.high.rolling(252, min_periods=252).max().shift(1)
    ll = d.low.rolling(252, min_periods=252).min().shift(1)
    return sides(first(d.close > hh), first(d.close < ll))


@register("rs_index", "structure", "Relative strength vs its index crosses its SMA 50")
def _rs_index(d):
    if "bench" not in d or d["bench"].isna().all():
        return pd.Series(0, index=d.index, dtype="int8")
    rs = d.close / d["bench"].where(d["bench"] != 0)
    m = ind.sma(rs, 50)
    return sides(cross_up(rs, m), cross_down(rs, m))
