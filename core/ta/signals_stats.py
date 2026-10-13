"""Statistical and calendar effects. Calendar rules fire on dates, not prices."""
import pandas as pd

from core.ta import indicators as ind
from core.ta.events import first, sides
from core.ta.signals import register

# Scored at one bar only: a longer hold from any weekday spans every weekday.
CALENDAR = ("dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri", "turn_of_month")


def _on(d, mask):
    return sides(pd.Series(mask, index=d.index), pd.Series(False, index=d.index))


def _dow(k):
    def rule(d):
        return _on(d, d.index.dayofweek == k)
    return rule


for _k, _name in enumerate(("mon", "tue", "wed", "thu", "fri")):
    register(f"dow_{_name}", "statistical", f"Buy at {_name.title()}day's close")(_dow(_k))


@register("turn_of_month", "statistical", "Turn of the month: buy at the last business day's close")
def _turn_of_month(d):
    # the last business day is known from the calendar, not from later prices
    nxt = d.index + pd.offsets.BDay(1)
    return _on(d, (nxt.month != d.index.month))


@register("mean_reversion_z", "statistical", "Close beyond 2 z of SMA 20 (fade)")
def _mean_reversion_z(d):
    sd = d.close.rolling(20, min_periods=20).std(ddof=0)
    z = (d.close - ind.sma(d.close, 20)) / sd.where(sd != 0)
    return sides(first(z < -2), first(z > 2))


@register("gap_fill", "statistical", "Fade an opening gap above 0.5 ATR")
def _gap_fill(d):
    a = ind.atr(d.high, d.low, d.close).shift(1)
    gap = d.open - d.close.shift(1)
    return sides(gap < -0.5 * a, gap > 0.5 * a)


@register("wide_bar_follow", "statistical", "Follow a bar wider than 2 ATR")
def _wide_bar_follow(d):
    wide = (d.high - d.low) > 2 * ind.atr(d.high, d.low, d.close).shift(1)
    return sides(wide & (d.close > d.open), wide & (d.close < d.open))
