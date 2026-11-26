"""Candle and bar patterns taken with the 200-day trend, plain and volume-confirmed, as TA
signals judged pooled like the chart patterns (their own BH family), plus gap-and-go.

A candle pattern has no swings: its stop sits beyond the pattern's last bars and its
target is two stop distances away (core.ta.evaluate.bar_geometry)."""
import numpy as np
import pandas as pd

from core.ta import signals_candles, signals_volatility  # noqa: F401  (the bases, registered first)
from core.ta.signals import SIGNALS, Signal, register

BAR_BASES = ("engulfing", "harami", "hammer", "shooting_star", "doji_extreme", "star",
             "soldiers_crows", "piercing", "tweezer", "marubozu", "three_inside", "kicker",
             "abandoned_baby", "three_methods", "outside_bar", "nr7_break", "inside_bar_break",
             "gap_go", "pin_bar", "three_outside", "fakey", "belt_hold", "tasuki_gap", "mat_hold",
             "separating_lines", "tri_star", "railroad_tracks", "id_nr4", "fvg_impulse", "turtle_sweep")
GAP_ATR, GAP_JUMPS = 0.5, 3.0      # the island rule's notion of a real gap


@register("gap_go", "candle", "Gap and go: follow a real opening gap")
def _gap_go(d):
    """A bar whose whole range sits beyond the last bar's range by >= 0.5 ATR and >= 3x the
    asset's usual opening jump (a foreign listing gaps every morning): a gap still unfilled
    at the close. Both bars must have a range."""
    from core.ta.indicators import atr
    o, h, lo, c = (d[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    a = atr(d.high, d.low, d.close).to_numpy()
    jump = (pd.Series(np.abs(o - np.r_[np.nan, c[:-1]])).rolling(60, min_periods=20).median()
            .shift().to_numpy())
    ranged = h > lo
    out = np.zeros(len(c), dtype=int)
    for t in range(1, len(c)):
        if not (ranged[t] and ranged[t - 1] and a[t] > 0 and jump[t] >= 0):
            continue
        up, dn = lo[t] - h[t - 1], lo[t - 1] - h[t]
        for side, size in ((1, up), (-1, dn)):
            if size >= GAP_ATR * a[t] and size >= GAP_JUMPS * jump[t]:
                out[t] = side
    return pd.Series(out, index=d.index)


_MEMO = (None, None)


def _computed(d):
    """({base: (events, tradable bars, tradable volume-confirmed bars)}, trend) for this frame."""
    global _MEMO
    key = (id(d), len(d), d.index[-1] if len(d) else None, float(d.close.sum()),
           float(d.high.sum()), float(d.low.sum()),
           float(d["volume"].sum()) if "volume" in d else 0.0)
    memo = _MEMO
    if memo[0] == key:
        return memo[1]
    from core.ta.evaluate import bar_geometry, confirmed, tradable
    from core.ta.indicators import atr, sma
    a = atr(d.high, d.low, d.close).to_numpy()
    close = d.close.to_numpy(dtype=float)
    vol = d["volume"].to_numpy(dtype=float) if "volume" in d else np.zeros(len(d))
    by_base = {}
    for base in BAR_BASES:
        ev = SIGNALS[base].fn(d).fillna(0).to_numpy().astype(int)
        geo = bar_geometry(d, ev, base)
        ok = {g["bar"] for g in geo if tradable(g, close[g["bar"]], a[g["bar"]]) is not None}
        ok_vol = {g["bar"] for g in geo if g["bar"] in ok and confirmed(g, vol, a[g["bar"]])}
        by_base[base] = (ev, ok, ok_vol)
    trend = np.sign((d.close - sma(d.close, 200)).to_numpy())
    val = (by_base, trend)
    _MEMO = (key, val)
    return val


def _variant(base, side, vol, counter=False):
    def rule(d):
        by_base, trend = _computed(d)
        ev, ok, ok_vol = by_base[base]
        keep_set = ok_vol if vol else ok
        out = np.zeros(len(trend), dtype="int8")
        if keep_set:
            want_tr = -side if counter else side
            nz = np.flatnonzero((ev == side) & (trend == want_tr))
            hits = [int(i) for i in nz if int(i) in keep_set]
            if hits:
                out[hits] = side
        return pd.Series(out, index=d.index)
    return rule


for _base in BAR_BASES:
    _label = SIGNALS[_base].label if _base in SIGNALS else _base
    for _mode, _word in (("trend", "with"), ("counter", "against")):
        for _side, _tag in ((1, "long"), (-1, "short")):
            _c = _mode == "counter"
            SIGNALS[f"cdl_{_base}_{_mode}_{_tag}"] = Signal(
                f"cdl_{_base}_{_mode}_{_tag}", "candle", f"{_label}, {_tag} {_word} the 200-day trend",
                _variant(_base, _side, False, _c))
            SIGNALS[f"cdl_{_base}_{_mode}_{_tag}_vol"] = Signal(
                f"cdl_{_base}_{_mode}_{_tag}_vol", "candle",
                f"{_label}, {_tag} {_word} the 200-day trend, volume-confirmed",
                _variant(_base, _side, True, _c), needs_volume=True)
