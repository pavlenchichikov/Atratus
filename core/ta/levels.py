"""Level kinds: for every bar, the prices a trader would draw at that bar's close."""
import numpy as np
import pandas as pd

from core.ta.indicators import atr
from core.ta.signals import prepare
from core.ta.swings import zigzag

LEVEL_KINDS = {
    "pivot_classic": "Classic pivots (prev week)", "pivot_camarilla": "Camarilla pivots",
    "pivot_woodie": "Woodie pivots", "pivot_fib": "Fibonacci pivots",
    "pivot_demark": "DeMark pivots", "fib_retracement": "Fibonacci retracement of last swing",
    "sr_cluster": "Support / resistance clusters (250 bars)", "donchian_20": "Donchian 20 bounds",
    "prev_week_hl": "Previous week high / low", "prev_month_hl": "Previous month high / low",
}


def _prev_period(d, freq):
    """O/H/L/C of the previous complete calendar period, aligned to each bar."""
    key = d.index.to_period(freq)
    agg = d.groupby(key).agg(open=("open", "first"), high=("high", "max"),
                             low=("low", "min"), close=("close", "last"))
    prev = agg.shift(1)
    return prev.reindex(key).set_axis(d.index)


def _pivots(w):
    H, L, C, O = w["high"], w["low"], w["close"], w["open"]
    rng = H - L
    p = (H + L + C) / 3
    wp = (H + L + 2 * C) / 4
    x = np.where(C < O, H + 2 * L + C, np.where(C > O, 2 * H + L + C, H + L + 2 * C))
    x = pd.Series(x, index=w.index)
    return {
        "pivot_classic": [p, 2 * p - L, 2 * p - H, p + rng, p - rng],
        "pivot_camarilla": [C + 1.1 * rng / 4, C + 1.1 * rng / 2, C - 1.1 * rng / 4, C - 1.1 * rng / 2],
        "pivot_woodie": [wp, 2 * wp - L, 2 * wp - H, wp + rng, wp - rng],
        "pivot_fib": [p, p + 0.382 * rng, p + 0.618 * rng, p - 0.382 * rng, p - 0.618 * rng],
        "pivot_demark": [x / 4, x / 2 - L, x / 2 - H],
    }


def _rows(series_list, n):
    out = [[] for _ in range(n)]
    arrs = [s.to_numpy(dtype=float) for s in series_list]
    for i in range(n):
        vals = [float(a[i]) for a in arrs if not np.isnan(a[i])]
        out[i] = vals if len(vals) == len(arrs) else []
    return out


def level_table(df):
    d = prepare(df)
    n = len(d)
    table = {k: [[] for _ in range(n)] for k in LEVEL_KINDS}
    if n == 0:
        return table
    week = _prev_period(d, "W")
    for kind, ser in _pivots(week).items():
        table[kind] = _rows(ser, n)
    month = _prev_period(d, "M")
    table["prev_week_hl"] = _rows([week["high"], week["low"]], n)
    table["prev_month_hl"] = _rows([month["high"], month["low"]], n)
    table["donchian_20"] = _rows([d.high.rolling(20, min_periods=20).max(),
                                  d.low.rolling(20, min_periods=20).min()], n)
    a = atr(d.high, d.low, d.close).to_numpy()
    pts = zigzag(d.high, d.low, d.close)
    known = []                     # swings confirmed so far, in confirmation order
    j = 0
    for i in range(n):
        while j < len(pts) and pts[j]["confirmed"] <= i:
            known.append(pts[j])
            j += 1
        if len(known) >= 2:
            p1, p2 = known[-2]["price"], known[-1]["price"]
            hi_, lo_ = max(p1, p2), min(p1, p2)
            table["fib_retracement"][i] = [hi_ - r * (hi_ - lo_) for r in (0.382, 0.5, 0.618)]
        recent = sorted(p["price"] for p in known if i - p["i"] <= 250)
        if recent and not np.isnan(a[i]):
            clusters, cur = [], [recent[0]]
            for x in recent[1:]:
                if x - cur[-1] <= 0.5 * a[i]:
                    cur.append(x)
                else:
                    clusters.append(cur)
                    cur = [x]
            clusters.append(cur)
            table["sr_cluster"][i] = [float(np.mean(c)) for c in clusters if len(c) >= 2]
    return table
