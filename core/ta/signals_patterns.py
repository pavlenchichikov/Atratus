"""Chart patterns and harmonics as TA signals (swing-based, event on breakout)."""
import numpy as np
import pandas as pd

from core.ta import patterns
from core.ta.indicators import sma
from core.ta.signals import SIGNALS, Signal

LABELS = {
    "head_shoulders": "Head and shoulders / inverse", "double_top_bottom": "Double top / bottom",
    "triple_top_bottom": "Triple top / bottom", "triangle_ascending": "Ascending triangle",
    "triangle_descending": "Descending triangle", "triangle_symmetric": "Symmetric triangle",
    "wedge": "Rising / falling wedge", "rectangle": "Rectangle", "broadening": "Broadening formation",
    "cup_handle": "Cup and handle", "channel": "Channel (parallel rails) breakout",
    "diamond": "Diamond", "v_turn": "V-turn", "rounding": "Rounding bottom / top",
    "island": "Island reversal", "flag": "Flag / pennant after an impulse",
    "pennant": "Pennant (converging impulse triangle)", "three_drives": "Three drives",
    "wolfe": "Wolfe wave", "quasimodo": "Quasimodo (over-and-under)",
    "abcd": "AB = CD",
    "harmonic_gartley": "Gartley", "harmonic_bat": "Bat",
    "harmonic_butterfly": "Butterfly", "harmonic_crab": "Crab",
    "harmonic_shark": "Shark", "harmonic_cypher": "Cypher",
}


_MEMO = (None, None)       # one (key, value) tuple: replaced whole, so threads never mix


def _computed(d):
    """(shapes, tradable breakout bars) of this frame, once for all its pattern signals."""
    global _MEMO
    key = (id(d), len(d), d.index[-1] if len(d) else None, float(d.close.sum()),
           float(d.high.sum()), float(d.low.sum()),
           float(d["volume"].sum()) if "volume" in d else 0.0)
    memo = _MEMO
    if memo[0] == key:
        return memo[1]
    from core.ta.evaluate import confirmed, tradable
    from core.ta.indicators import atr
    geo = []
    shapes = patterns.swing_shapes(d, geometry=geo)
    a = atr(d.high, d.low, d.close).to_numpy()
    close = d.close.to_numpy(dtype=float)
    vol = d["volume"].to_numpy(dtype=float) if "volume" in d else np.zeros(len(d))
    ok = {(g["name"], g["bar"]) for g in geo if tradable(g, close[g["bar"]], a[g["bar"]]) is not None}
    ok_vol = {(g["name"], g["bar"]) for g in geo
              if (g["name"], g["bar"]) in ok and confirmed(g, vol, a[g["bar"]])}
    val = (shapes, ok, ok_vol)
    _MEMO = (key, val)
    return val


def _shapes(d):
    return _computed(d)[0]


def _shape(name):
    def rule(d):
        return pd.Series(_shapes(d)[name], index=d.index)
    return rule


def with_trend(events, close, side, counter=False):
    """The events of `side` taken where the close is on that side of its 200-day SMA.
    Found 10-13 over 176k breakouts: a pattern with the trend beats a random entry in
    the same trend, against the trend it loses (+0.05 against -0.13 ATR). counter=True takes
    them where the close is on the other side (a reversal against the trend), judged apart."""
    ev = np.asarray(events)
    c = pd.Series(np.asarray(close, dtype=float))
    trend = np.sign((c - sma(c, 200)).to_numpy())
    return np.where((ev == side) & (trend == (-side if counter else side)), side, 0)


def _with_trend(name, side, vol=False, counter=False):
    def rule(d):
        shapes, ok, ok_vol = _computed(d)
        ok = ok_vol if vol else ok
        ev = with_trend(shapes[name], d.close.to_numpy(), side, counter)
        # only breakouts the pooled test takes (stop and target at sane distances)
        keep = np.array([(name, i) in ok for i in range(len(ev))]) if ev.any() else False
        return pd.Series(np.where(keep, ev, 0), index=d.index)
    return rule


for _name, _label in LABELS.items():
    fam = "harmonic" if _name.startswith("harmonic") else "pattern"
    SIGNALS[_name] = Signal(_name, fam, _label, _shape(_name))

WITH_TREND = list(LABELS)        # every shape, harmonics and the flag included
MODE_WORDS = {"trend": "with", "counter": "against"}
for _name in WITH_TREND:
    for _mode, _word in MODE_WORDS.items():
        for _side, _tag in ((1, "long"), (-1, "short")):
            _c = _mode == "counter"
            SIGNALS[f"{_name}_{_mode}_{_tag}"] = Signal(
                f"{_name}_{_mode}_{_tag}", "pattern", f"{LABELS[_name]}, {_tag} {_word} the 200-day trend",
                _with_trend(_name, _side, counter=_c))
            SIGNALS[f"{_name}_{_mode}_{_tag}_vol"] = Signal(
                f"{_name}_{_mode}_{_tag}_vol", "pattern",
                f"{LABELS[_name]}, {_tag} {_word} the 200-day trend, volume-confirmed",
                _with_trend(_name, _side, vol=True, counter=_c), needs_volume=True)
