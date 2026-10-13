"""Is a TA signal or level worth anything on this asset? Proof against the drift,
the break-even after costs, a 70/30 split and the number of tests made."""
import numpy as np
from scipy.stats import binom, norm

from core.recommendation import acc_needed, typical_move, wilson_lower


def thin(positions, h):
    """Keep an event only h bars after the previous kept one: overlapping
    outcomes would count one move several times."""
    out, last = [], None
    for p in positions:
        if last is None or p - last >= h:
            out.append(p)
            last = p
    return out


def _drift(close, h, lo, hi):
    """Share of h-bar moves up, among bars lo..hi whose outcome is inside lo..hi."""
    i = np.arange(lo, max(lo, hi - h))
    if len(i) == 0:
        return None
    mv = close[i + h] - close[i]
    mv = mv[mv != 0]
    return float(np.mean(mv > 0)) if len(mv) else None


def _part(close, events, side, h, cost, lo, hi, min_n):
    ev = [e for e in events if lo <= e and e + h < hi]
    out = np.sign(close[[e + h for e in ev]] - close[ev]) if ev else np.array([])
    keep = (out != 0) & ~np.isnan(out)    # a missing close is no outcome, not a miss
    sides = side[ev][keep] if ev else np.array([])
    right = (out[keep] == sides) if ev else np.array([], dtype=bool)
    n, hits = len(right), int(np.sum(right))
    up = _drift(close, h, lo, hi)
    drift = None if up is None or n == 0 else float(np.mean(np.where(sides > 0, up, 1 - up)))
    # the break-even of the whole part, not of its last 250 bars
    need = acc_needed(cost, typical_move(list(close[lo:hi]), h, window=hi - lo))
    bar = max(x for x in (drift, need, 0.5) if x is not None)
    lower = wilson_lower(hits, n)
    return {"n": n, "hits": hits, "drift": drift, "need": need, "bar": bar, "lower": lower,
            "pass": bool(n >= min_n and lower is not None and lower > bar)}


def signal_stats(close, side, h, cost, split=0.7, min_n=30):
    close = np.asarray(close, dtype=float)
    side = np.asarray(side, dtype=int)
    events = thin(list(np.flatnonzero(side)), h)
    s = int(len(close) * split)
    p0 = _part(close, events, side, h, cost, 0, s, min_n)
    p1 = _part(close, events, side, h, cost, s, len(close), min_n)
    whole = _part(close, events, side, h, cost, 0, len(close), min_n)
    p = float(binom.sf(whole["hits"] - 1, whole["n"], whole["bar"])) if whole["n"] else 1.0
    out = {"n": whole["n"], "hits": whole["hits"], "bar": whole["bar"], "p": p}
    for tag, part in (("0", p0), ("1", p1)):
        out |= {f"n{tag}": part["n"], f"hits{tag}": part["hits"], f"drift{tag}": part["drift"],
                f"need{tag}": part["need"], f"lower{tag}": part["lower"], f"pass{tag}": part["pass"]}
    return out


def bh(pvals, alpha=0.05):
    """Benjamini-Hochberg q-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def normal_sf(z):
    return float(norm.sf(z))


def level_outcome(side, level, a, H, L, C, t, h):
    """Over bars t+1..t+h: touched? and if so, held (bounce 0.5 ATR) before a close 0.5 ATR beyond?"""
    end = min(t + h, len(C) - 1)
    for j in range(t + 1, end + 1):
        touched = L[j] <= level if side > 0 else H[j] >= level
        if not touched:
            continue
        for k in range(j, end + 1):
            broke = C[k] <= level - 0.5 * a if side > 0 else C[k] >= level + 0.5 * a
            if broke:
                return True, False
            bounced = H[k] >= level + 0.5 * a if side > 0 else L[k] <= level - 0.5 * a
            if bounced:
                return True, True
        return True, False
    return False, None


# Placebo distance buckets: 0.1 ATR wide up to 3 ATR, the placebo level at each
# bucket's MIDDLE. Placing it at the bucket's far edge compared a level at 0.26
# ATR with a placebo at 0.50 ATR, and the hold rate climbs ~5 points per 0.1 ATR
# that close to the price, so near levels were judged against an easier bar.
BUCKET = 0.1
N_BUCKETS = 30


def _bucket(dist_atr):
    return min(N_BUCKETS, max(1, int(np.ceil(dist_atr / BUCKET))))


def _samples(lo, hi, h, warm=60):
    return range(max(lo, warm), hi - h, max(1, h))


def placebo_rates(H, L, C, A, h, lo, hi):
    """Held share for an arbitrary level at each distance bucket and side."""
    held, touched = {}, {}
    for t in _samples(lo, hi, h):
        if np.isnan(A[t]):
            continue
        for b in range(1, N_BUCKETS + 1):
            for side in (1, -1):
                lvl = C[t] - side * (b - 0.5) * BUCKET * A[t]
                tch, hld = level_outcome(side, lvl, A[t], H, L, C, t, h)
                if tch:
                    touched[(side, b)] = touched.get((side, b), 0) + 1
                    held[(side, b)] = held.get((side, b), 0) + int(bool(hld))
    return {k: held.get(k, 0) / v for k, v in touched.items() if v}


def _level_part(df_arrays, levels_per_bar, h, lo, hi, min_n, rates):
    H, L, C, A = df_arrays
    n = held = 0
    expect = []
    for t in _samples(lo, hi, h):
        if np.isnan(A[t]) or not levels_per_bar[t]:
            continue
        below = [x for x in levels_per_bar[t] if C[t] - 3 * A[t] <= x < C[t]]
        above = [x for x in levels_per_bar[t] if C[t] < x <= C[t] + 3 * A[t]]
        for side, cands in ((1, below), (-1, above)):
            if not cands:
                continue
            lvl = max(cands) if side > 0 else min(cands)
            tch, hld = level_outcome(side, lvl, A[t], H, L, C, t, h)
            if not tch:
                continue
            n += 1
            held += int(bool(hld))
            expect.append(rates.get((side, _bucket(abs(C[t] - lvl) / A[t])), 0.5))
    placebo = float(np.mean(expect)) if expect else None
    lower = wilson_lower(held, n)
    ok = bool(n >= min_n and lower is not None and placebo is not None and lower > placebo)
    return {"n": n, "held": held, "placebo": placebo, "lower": lower, "pass": ok,
            "expect": expect}


def level_arrays(df):
    """(high, low, close, atr) as float arrays, shared by every level kind of an asset."""
    from core.ta.indicators import atr
    from core.ta.signals import prepare
    d = prepare(df)
    H, L, C = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    return H, L, C, atr(d.high, d.low, d.close).to_numpy()


def level_stats(df, levels_per_bar, h, split=0.7, min_n=30, arrays=None, rates=None):
    """`arrays` and `rates` may be passed in: they depend only on the asset and h,
    so a scan computes them once instead of once per level kind."""
    arrays = arrays if arrays is not None else level_arrays(df)
    H, L, C, A = arrays
    s = int(len(C) * split)
    if rates is None:
        rates = placebo_rates(H, L, C, A, h, 0, len(C))
    p0 = _level_part(arrays, levels_per_bar, h, 0, s, min_n, rates)
    p1 = _level_part(arrays, levels_per_bar, h, s, len(C), min_n, rates)
    whole = _level_part(arrays, levels_per_bar, h, 0, len(C), min_n, rates)
    e = np.asarray(whole["expect"])
    if len(e):
        z = (whole["held"] - e.sum()) / max(1e-9, float(np.sqrt(np.sum(e * (1 - e)))))
        p = normal_sf(z)
    else:
        p = 1.0
    out = {"n": whole["n"], "held": whole["held"], "placebo": whole["placebo"], "p": p}
    for tag, part in (("0", p0), ("1", p1)):
        out |= {f"n{tag}": part["n"], f"held{tag}": part["held"], f"placebo{tag}": part["placebo"],
                f"lower{tag}": part["lower"], f"pass{tag}": part["pass"]}
    return out
