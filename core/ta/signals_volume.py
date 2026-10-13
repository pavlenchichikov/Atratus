"""Volume rules; registered with needs_volume, so assets without real volume skip them."""
from core.ta import indicators as ind
from core.ta.events import cross_down, cross_up, first, sides
from core.ta.signals import _cross, register


@register("obv_break", "volume", "OBV 20-bar breakout", needs_volume=True)
def _obv_break(d):
    o = ind.obv(d.close, d.volume)
    return sides(first(o > o.rolling(20, min_periods=20).max().shift(1)),
                 first(o < o.rolling(20, min_periods=20).min().shift(1)))


@register("mfi_zone", "volume", "MFI(14) back out of 20 / 80", needs_volume=True)
def _mfi_zone(d):
    m = ind.mfi(d.high, d.low, d.close, d.volume)
    return sides(cross_up(m, 20), cross_down(m, 80))


@register("cmf_sign", "volume", "Chaikin Money Flow(20) changes sign", needs_volume=True)
def _cmf_sign(d):
    return _cross(ind.cmf(d.high, d.low, d.close, d.volume), 0)


@register("chaikin_osc", "volume", "Chaikin Oscillator crosses zero", needs_volume=True)
def _chaikin_osc(d):
    return _cross(ind.chaikin_osc(d.high, d.low, d.close, d.volume), 0)


@register("force_zero", "volume", "Force Index(13) crosses zero", needs_volume=True)
def _force_zero(d):
    return _cross(ind.force_index(d.close, d.volume), 0)


@register("eom_zero", "volume", "Ease of Movement(14) crosses zero", needs_volume=True)
def _eom_zero(d):
    return _cross(ind.eom(d.high, d.low, d.volume), 0)


@register("klinger", "volume", "Klinger crosses its signal", needs_volume=True)
def _klinger(d):
    return _cross(*ind.klinger(d.high, d.low, d.close, d.volume))


@register("vwap_cross", "volume", "Close vs 20-bar VWAP on above-median volume", needs_volume=True)
def _vwap_cross(d):
    w = ind.vwap(d.high, d.low, d.close, d.volume)
    busy = d.volume > d.volume.rolling(20, min_periods=20).median()
    return sides(cross_up(d.close, w) & busy, cross_down(d.close, w) & busy)


@register("volume_spike", "volume", "Volume above 3x its 20-bar median", needs_volume=True)
def _volume_spike(d):
    spike = d.volume > 3 * d.volume.rolling(20, min_periods=20).median().shift(1)
    return sides(spike & (d.close > d.open), spike & (d.close < d.open))
