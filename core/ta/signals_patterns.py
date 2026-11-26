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
    "head_shoulders_complex": "Complex head and shoulders",
    "vcp_coil": "VCP volatility contraction coil",
    "dragon": "Dragon reversal",
    "adam_eve": "Adam and Eve double bottom / top",
    "measured_move": "Measured move continuation",
    "ross_hook": "1-2-3 reversal / Ross hook",
    "expanding_wedge": "Expanding broadening wedge",
    "bump_run": "Bump and run reversal",
    "scallop": "Ascending / descending J-scallop",
    "wyckoff_spring": "Wyckoff spring / upthrust trap",
    "darvas_box": "Darvas momentum box",
    "tower": "Tower top / bottom",
    "pipe_reversal": "Pipe top / bottom",
    "gap_runaway": "Runaway / measuring gap",
    "harmonic_gartley": "Gartley", "harmonic_bat": "Bat",
    "harmonic_butterfly": "Butterfly", "harmonic_crab": "Crab",
    "harmonic_shark": "Shark", "harmonic_cypher": "Cypher",
    "harmonic_deepcrab": "Deep Crab", "harmonic_altbat": "Alternate Bat",
    "harmonic_nenstar": "Nen Star", "harmonic_fivezero": "5-0 harmonic",
}


_MEMO = (None, None)       # one (key, value) tuple: replaced whole, so threads never mix


def _computed(d):
    """(shapes, ok_by_name, ok_vol_by_name, trend) of this frame, cached once for all pattern signals."""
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
    ok_by, ok_vol_by = {}, {}
    for g in geo:
        i = g["bar"]
        if tradable(g, close[i], a[i]) is not None:
            nm = g["name"]
            ok_by.setdefault(nm, set()).add(i)
            if confirmed(g, vol, a[i]):
                ok_vol_by.setdefault(nm, set()).add(i)
    trend = np.sign((d.close - sma(d.close, 200)).to_numpy())
    val = (shapes, ok_by, ok_vol_by, trend)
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
        shapes, ok_by, ok_vol_by, trend = _computed(d)
        keep_set = (ok_vol_by if vol else ok_by).get(name)
        out = np.zeros(len(trend), dtype="int8")
        if keep_set:
            want_tr = -side if counter else side
            nz = np.flatnonzero((shapes[name] == side) & (trend == want_tr))
            hits = [int(i) for i in nz if int(i) in keep_set]
            if hits:
                out[hits] = side
        return pd.Series(out, index=d.index)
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
