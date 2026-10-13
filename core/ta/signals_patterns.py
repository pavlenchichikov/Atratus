"""Chart patterns and harmonics as TA signals (swing-based, event on breakout)."""
import pandas as pd

from core.ta import patterns
from core.ta.signals import SIGNALS, Signal

LABELS = {
    "head_shoulders": "Head and shoulders / inverse", "double_top_bottom": "Double top / bottom",
    "triple_top_bottom": "Triple top / bottom", "triangle_ascending": "Ascending triangle",
    "triangle_descending": "Descending triangle", "triangle_symmetric": "Symmetric triangle",
    "wedge": "Rising / falling wedge", "rectangle": "Rectangle", "broadening": "Broadening formation",
    "cup_handle": "Cup and handle", "harmonic_gartley": "Gartley", "harmonic_bat": "Bat",
    "harmonic_butterfly": "Butterfly", "harmonic_crab": "Crab",
}


def _shape(name):
    def rule(d):
        return pd.Series(patterns.swing_shapes(d)[name], index=d.index)
    return rule


for _name, _label in LABELS.items():
    fam = "harmonic" if _name.startswith("harmonic") else "pattern"
    SIGNALS[_name] = Signal(_name, fam, _label, _shape(_name))


def _flag(d):
    return pd.Series(patterns.flag(d), index=d.index)


SIGNALS["flag"] = Signal("flag", "pattern", "Flag / pennant after an impulse", _flag)
