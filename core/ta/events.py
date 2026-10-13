"""Turning indicator series into events: the bar a condition first holds."""
import pandas as pd


def _as_series(x, like):
    return x if isinstance(x, pd.Series) else pd.Series(float(x), index=like.index)


def cross_up(a, b):
    b = _as_series(b, a)
    return ((a > b) & (a.shift(1) <= b.shift(1))).fillna(False)


def cross_down(a, b):
    b = _as_series(b, a)
    return ((a < b) & (a.shift(1) >= b.shift(1))).fillna(False)


def first(cond):
    cond = cond.fillna(False).astype(bool)
    return cond & ~cond.shift(1, fill_value=False)


def sides(long, short):
    lg = long.fillna(False).astype(bool)
    sh = short.fillna(False).astype(bool)
    return (lg.astype("int8") - sh.astype("int8")).where(~(lg & sh), 0).astype("int8")
