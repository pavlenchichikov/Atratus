"""Divergences: price makes a new extreme at a swing, the indicator does not."""
import numpy as np
import pandas as pd

from core.ta import indicators as ind
from core.ta.signals import register
from core.ta.swings import zigzag


def divergence(d, series):
    vals = series.to_numpy(dtype=float)
    out = np.zeros(len(d), dtype="int8")
    last = {"L": None, "H": None}
    for p in zigzag(d.high, d.low, d.close, k=2.0, n=14):
        prev = last[p["kind"]]
        last[p["kind"]] = p
        if prev is None or np.isnan(vals[p["i"]]) or np.isnan(vals[prev["i"]]):
            continue
        if p["kind"] == "L" and p["price"] < prev["price"] and vals[p["i"]] > vals[prev["i"]]:
            out[p["confirmed"]] = 1
        elif p["kind"] == "H" and p["price"] > prev["price"] and vals[p["i"]] < vals[prev["i"]]:
            out[p["confirmed"]] = -1
    return pd.Series(out, index=d.index)


@register("rsi_div", "divergence", "RSI(14) divergence")
def _rsi_div(d):
    return divergence(d, ind.rsi(d.close))


@register("macd_div", "divergence", "MACD divergence")
def _macd_div(d):
    return divergence(d, ind.macd(d.close)[0])


@register("stoch_div", "divergence", "Stochastic divergence")
def _stoch_div(d):
    return divergence(d, ind.stoch(d.high, d.low, d.close)[0])


@register("obv_div", "divergence", "OBV divergence", needs_volume=True)
def _obv_div(d):
    return divergence(d, ind.obv(d.close, d.volume))


@register("mfi_div", "divergence", "MFI divergence", needs_volume=True)
def _mfi_div(d):
    return divergence(d, ind.mfi(d.high, d.low, d.close, d.volume))
