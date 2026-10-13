"""Volatility and range rules: squeezes, channel breaks, range expansion."""
from core.ta import indicators as ind
from core.ta.events import first, sides
from core.ta.signals import _cross, register


@register("bb_squeeze", "volatility", "Bollinger squeeze release")
def _bb_squeeze(d):
    _, up, lo, width = ind.bollinger(d.close)
    squeezed = width.rolling(5, min_periods=5).min() <= width.rolling(120, min_periods=120).min() * 1.0001
    return sides(first(squeezed & (d.close > up)), first(squeezed & (d.close < lo)))


@register("bb_reentry", "volatility", "Back inside Bollinger after a close outside")
def _bb_reentry(d):
    _, up, lo, _ = ind.bollinger(d.close)
    return sides((d.close.shift(1) < lo.shift(1)) & (d.close > lo),
                 (d.close.shift(1) > up.shift(1)) & (d.close < up))


@register("keltner_break", "volatility", "Keltner(20, 2 ATR) breakout")
def _keltner_break(d):
    _, up, lo = ind.keltner(d.high, d.low, d.close)
    return sides(first(d.close > up), first(d.close < lo))


@register("ttm_squeeze", "volatility", "TTM squeeze fires (simplified: Keltner 2 ATR, side by SMA 20)")
def _ttm_squeeze(d):
    _, bu, bl, _ = ind.bollinger(d.close)
    _, ku, kl = ind.keltner(d.high, d.low, d.close)
    inside = (bu < ku) & (bl > kl)
    fired = inside.shift(1, fill_value=False) & ~inside
    up = d.close > ind.sma(d.close, 20)
    return sides(fired & up, fired & ~up)


@register("nr7_break", "volatility", "Breakout after the narrowest bar of 7")
def _nr7_break(d):
    rng = d.high - d.low
    nr7 = (rng == rng.rolling(7, min_periods=7).min()).shift(1, fill_value=False)
    return sides(nr7 & (d.close > d.high.shift(1)), nr7 & (d.close < d.low.shift(1)))


@register("inside_bar_break", "volatility", "Inside-bar breakout")
def _inside_bar_break(d):
    inside = ((d.high < d.high.shift(1)) & (d.low > d.low.shift(1))).shift(1, fill_value=False)
    return sides(inside & (d.close > d.high.shift(1)), inside & (d.close < d.low.shift(1)))


@register("atr_expansion", "volatility", "True range above 2x its 20-bar median")
def _atr_expansion(d):
    tr = ind.true_range(d.high, d.low, d.close)
    wide = tr > 2 * tr.rolling(20, min_periods=20).median().shift(1)
    return sides(wide & (d.close > d.open), wide & (d.close < d.open))


@register("chandelier", "volatility", "Chandelier Exit(22, 3) flip")
def _chandelier(d):
    return _cross(ind.chandelier(d.high, d.low, d.close), 0)
