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

LEVEL_KINDS.update({
    "fib_extension": "Fibonacci extensions 127.2 / 161.8 of the last swing",
    "prev_day_hl": "Last bar high / low", "week52_hl": "52-week high / low",
    "round_numbers": "Round numbers", "sma_dynamic": "SMA 50 / 200",
    "anchored_vwap": "VWAP anchored at the last swing", "ichimoku_cloud": "Ichimoku cloud edges",
    "bollinger_bands": "Bollinger bands", "volume_poc": "Volume point of control (60 bars)",
    "unfilled_gaps": "Unfilled gaps (60 bars)",
})
VOLUME_KINDS = {"anchored_vwap", "volume_poc"}


def round_step(price):
    """The smallest 1-2-5 round step at least 1% of the price: 1.08 -> 0.02,
    285 -> 5, 65000 -> 1000. Coarser steps put the levels beyond the 3 ATR the
    proof looks at, so the kind tested nothing."""
    if not price or price <= 0 or np.isnan(price):
        return 1.0
    target = price * 0.01
    base = 10 ** np.floor(np.log10(target))
    return float(next(base * m for m in (1, 2, 5, 10) if base * m >= target * (1 - 1e-12)))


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


def level_table(df, has_volume=True):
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
    from core.ta import indicators as ind
    table["prev_day_hl"] = _rows([d.high, d.low], n)
    table["week52_hl"] = _rows([d.high.rolling(252, min_periods=252).max(),
                                d.low.rolling(252, min_periods=252).min()], n)
    table["sma_dynamic"] = _rows([ind.sma(d.close, 50), ind.sma(d.close, 200)], n)
    _tenkan, _kijun, span_a, span_b = ind.ichimoku(d.high, d.low, d.close)
    table["ichimoku_cloud"] = _rows([span_a, span_b], n)
    _, bu, bl, _ = ind.bollinger(d.close)
    table["bollinger_bands"] = _rows([bu, bl], n)
    closes = d.close.to_numpy(dtype=float)
    for i in range(n):
        if np.isnan(closes[i]):
            continue
        step = round_step(closes[i])
        base = np.floor(closes[i] / step) * step
        table["round_numbers"][i] = [float(base), float(base + step)]
    H, L, V = d.high.to_numpy(), d.low.to_numpy(), d.volume.to_numpy(dtype=float)
    tp = ((d.high + d.low + d.close) / 3).to_numpy()
    for i in range(n):
        gaps = []
        for j in range(max(1, i - 59), i + 1):
            if L[j] > H[j - 1] and L[j:i + 1].min() > H[j - 1]:
                gaps.append(float(H[j - 1]))
            elif H[j] < L[j - 1] and H[j:i + 1].max() < L[j - 1]:
                gaps.append(float(L[j - 1]))
        table["unfilled_gaps"][i] = gaps
        if has_volume and i >= 59:
            lo_, hi_ = L[i - 59:i + 1].min(), H[i - 59:i + 1].max()
            if hi_ > lo_:
                bins = np.linspace(lo_, hi_, 25)
                idx = np.clip(np.searchsorted(bins, tp[i - 59:i + 1]) - 1, 0, 23)
                vol = np.bincount(idx, weights=V[i - 59:i + 1], minlength=24)
                k = int(np.argmax(vol))
                table["volume_poc"][i] = [float((bins[k] + bins[k + 1]) / 2)] if vol[k] > 0 else []
    a = atr(d.high, d.low, d.close).to_numpy()
    pts = zigzag(d.high, d.low, d.close)
    known = []                     # swings confirmed so far, in confirmation order
    j = 0
    for i in range(n):
        while j < len(pts) and pts[j]["confirmed"] <= i:
            known.append(pts[j])
            j += 1
        if known and has_volume:
            a0 = known[-1]["i"]
            w = V[a0:i + 1]
            table["anchored_vwap"][i] = [float((tp[a0:i + 1] * w).sum() / w.sum())] if w.sum() > 0 else []
        if len(known) >= 2:
            p1, p2 = known[-2]["price"], known[-1]["price"]
            hi_, lo_ = max(p1, p2), min(p1, p2)
            table["fib_retracement"][i] = [hi_ - r * (hi_ - lo_) for r in (0.382, 0.5, 0.618)]
            up = known[-1]["kind"] == "H"
            span = hi_ - lo_
            table["fib_extension"][i] = ([hi_ + r * span for r in (0.272, 0.618)] if up
                                         else [lo_ - r * span for r in (0.272, 0.618)])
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
    if not has_volume:
        for k in VOLUME_KINDS:
            table.pop(k, None)
    return table
