"""Trend systems as TA signals: an event on the bar a position opens. Judged by money,
pooled per asset class, in ta_scan (a hit-rate test cannot see them)."""
import pandas as pd

from core.ta import trend
from core.ta.signals import SIGNALS, Signal


def _entries(name):
    def rule(d):
        return pd.Series(trend.entries(trend.positions(d.close, name)).to_numpy(), index=d.index)
    return rule


for _name, (_label, _fn) in trend.SYSTEMS.items():
    SIGNALS[f"trend_{_name}"] = Signal(f"trend_{_name}", "system", _label, _entries(_name))
