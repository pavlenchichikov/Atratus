"""Is a TA signal or level worth anything on this asset? Proof against the drift,
the break-even after costs, a 70/30 split and the number of tests made."""
import numpy as np
import pandas as pd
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


def _part(close, events, side, h, cost, lo, hi, min_n, z=1.96, base=None):
    ev = [e for e in events if lo <= e and e + h < hi]
    out = np.sign(close[[e + h for e in ev]] - close[ev]) if ev else np.array([])
    keep = (out != 0) & ~np.isnan(out)    # a missing close is no outcome, not a miss
    sides = side[ev][keep] if ev else np.array([])
    right = (out[keep] == sides) if ev else np.array([], dtype=bool)
    n, hits = len(right), int(np.sum(right))
    if base is None:
        up = _drift(close, h, lo, hi)
        need = acc_needed(cost, typical_move(list(close[lo:hi]), h, window=hi - lo))
    else:
        up, need = base
    drift = None if up is None or n == 0 else float(np.mean(np.where(sides > 0, up, 1 - up)))
    # the break-even of the whole part, not of its last 250 bars
    bar = max(x for x in (drift, need, 0.5) if x is not None)
    lower = wilson_lower(hits, n)
    eff_z = 1.96 if n >= 60 else z
    gate_lo = wilson_lower(hits, n, z=eff_z) if eff_z != 1.96 else lower
    return {"n": n, "hits": hits, "drift": drift, "need": need, "bar": bar, "lower": lower,
            "pass": bool(n >= min_n and gate_lo is not None and gate_lo > bar)}


def signal_bases(close, h, cost, split=0.7):
    """Precompute (drift_up, breakeven_acc) once per (asset, h) for split halves and whole."""
    close = np.asarray(close, dtype=float)
    s = int(len(close) * split)
    out = {}
    for tag, lo, hi in (("0", 0, s), ("1", s, len(close)), ("w", 0, len(close))):
        up = _drift(close, h, lo, hi)
        need = acc_needed(cost, typical_move(list(close[lo:hi]), h, window=hi - lo))
        out[tag] = (up, need)
    return out


def signal_stats(close, side, h, cost, split=0.7, min_n=30, bases=None):
    close = np.asarray(close, dtype=float)
    side = np.asarray(side, dtype=int)
    events = thin(list(np.flatnonzero(side)), h)
    s = int(len(close) * split)
    min_n1 = max(10, round(min_n * (1.0 - split)))
    bases = bases or {}
    p0 = _part(close, events, side, h, cost, 0, s, min_n, z=1.96, base=bases.get("0"))
    p1 = _part(close, events, side, h, cost, s, len(close), min_n1, z=1.0, base=bases.get("1"))
    whole = _part(close, events, side, h, cost, 0, len(close), min_n, z=1.96, base=bases.get("w"))
    if not whole["pass"]:
        p1["pass"] = False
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
    n = len(C)
    h = int(h)
    if h <= 0 or n <= 1:
        return {}
    idx = np.array([t for t in _samples(lo, min(hi, n), h) if not np.isnan(A[t]) and t + h < n], dtype=int)
    if len(idx) == 0:
        return {}
    win = np.lib.stride_tricks.sliding_window_view
    Hw = win(H[1:], h)[idx][:, None, :]
    Lw = win(L[1:], h)[idx][:, None, :]
    Cw = win(C[1:], h)[idx][:, None, :]
    c_t = C[idx][:, None, None]
    a_t = A[idx][:, None, None]
    buckets = np.arange(1, N_BUCKETS + 1, dtype=float)[None, :, None]
    offsets = (buckets - 0.5) * BUCKET * a_t
    half_a = 0.5 * a_t
    k_grid = np.arange(h, dtype=int)[None, None, :]
    out = {}
    for side in (1, -1):
        lvl = c_t - side * offsets
        if side > 0:
            tch = Lw <= lvl
            brk = Cw <= lvl - half_a
            bnc = Hw >= lvl + half_a
        else:
            tch = Hw >= lvl
            brk = Cw >= lvl + half_a
            bnc = Lw <= lvl - half_a
        has_tch = tch.any(axis=2)
        j0 = tch.argmax(axis=2)[..., None]
        after = k_grid >= j0
        brk_a = brk & after
        bnc_a = bnc & after
        first_brk = np.where(brk_a.any(axis=2), brk_a.argmax(axis=2), h)
        first_bnc = np.where(bnc_a.any(axis=2), bnc_a.argmax(axis=2), h)
        hld = has_tch & (first_bnc < first_brk)
        t_cnt = has_tch.sum(axis=0)
        h_cnt = hld.sum(axis=0)
        for b in range(N_BUCKETS):
            if t_cnt[b]:
                out[(side, b + 1)] = float(h_cnt[b] / t_cnt[b])
    return out


def _level_part(df_arrays, levels_per_bar, h, lo, hi, min_n, rates, z=1.96):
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
    gate_lo = wilson_lower(held, n, z=z) if z != 1.96 else lower
    ok = bool(n >= min_n and gate_lo is not None and placebo is not None and gate_lo > placebo)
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
    min_n1 = max(10, round(min_n * (1.0 - split)))
    p0 = _level_part(arrays, levels_per_bar, h, 0, s, min_n, rates, z=1.96)
    p1 = _level_part(arrays, levels_per_bar, h, s, len(C), min_n1, rates, z=1.0)
    whole = _level_part(arrays, levels_per_bar, h, 0, len(C), min_n, rates, z=1.96)
    if not whole["pass"]:
        p1["pass"] = False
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


# ---- pooled judgements (wave 4): rare events and trend systems cannot be proven per asset ----

POOLED_H = 20          # horizon of the journal rows of pooled signals
# Volume confirmation, chosen 10-13 on breakouts before 2022-07-27 only and checked once on
# the later 30%: holdout +0.128 ATR a trade (t 3.4) against +0.037 unfiltered; it turns
# long patterns with the trend from 0.00 to +0.175 (holdout +0.144).
VOL_RATIO = 1.5        # breakout-bar volume against the mean of the 20 bars before
MIN_HEIGHT_ATR = 3.0   # pattern height (the measured move) in ATR
VOL_CHOSEN_BEFORE = "2022-07-27"   # the filter was chosen on breakouts before this date
MODES = ("trend", "counter")     # with the 200-day trend, or against it (classical reversal use)
FAMILIES = tuple(f"_{m}_{s}{v}" for m in MODES for s in ("long", "short") for v in ("", "_vol"))
MIN_OWN_T = 1.0        # a pattern proven via its family must still lean its own way
MIN_SIDE_T = 1.645     # a side carried by its shape's both-sides test: one-sided 5% itself (10-13:
                       # at 1.0 a null side next to a real one was carried ~9% of the time)
MIN_OWN_T_CDL = 1.96   # candle members share trades (two bases on one bar = one trade): the
                       # family lends them less, so they must nearly stand alone
MIN_PATTERN_EDGE = 0.08  # minimum economic edge in ATR over matched placebo after execution friction
EXPIRY = 40            # bars a pattern trade may last
PLACEBO_K = 20


def trade_r(hi, lo, cl, i, side, up, dn, expiry=EXPIRY, with_hit=False):
    """Result in price units of a trade entered on close i: +up when the target is touched
    first, -dn when the stop is, else the close at expiry. A bar touching both is a stop.
    with_hit: (result, target touched first)."""
    c0, end = cl[i], min(len(cl) - 1, i + expiry)
    out, hit = side * (cl[end] - c0), False
    for j in range(i + 1, end + 1):
        fav = (hi[j] - c0) if side > 0 else (c0 - lo[j])
        adv = (c0 - lo[j]) if side > 0 else (hi[j] - c0)
        if adv >= dn:
            out = -dn
            break
        if fav >= up:
            out, hit = up, True
            break
    return (out, hit) if with_hit else out


def _trade_r_many(hi_w, lo_w, cl, idx, side, up, dn, expiry=EXPIRY):
    """trade_r(with_hit=True) for many entries at once (arrays of one shape), each with a
    full window (idx + expiry < len(cl)); hi_w / lo_w are the bar windows (j + 1 .. j +
    expiry) per bar. Same arithmetic as trade_r, so the results are equal to the bit."""
    c0 = cl[idx][..., None]
    h, lo_ = hi_w[idx], lo_w[idx]
    long_ = (side > 0)[..., None]
    fav = np.where(long_, h - c0, c0 - lo_)
    adv = np.where(long_, c0 - lo_, h - c0)
    stop, tgt = adv >= dn[..., None], fav >= up[..., None]
    first_stop = np.where(stop.any(-1), stop.argmax(-1), expiry)
    first_tgt = np.where(tgt.any(-1), tgt.argmax(-1), expiry)
    hit = first_tgt < first_stop          # a bar touching both is a stop
    expired = (first_stop == expiry) & (first_tgt == expiry)
    out = np.where(hit, up, np.where(expired, side * (cl[idx + expiry] - cl[idx]), -dn))
    return out, hit


def tradable(g, close, atr):
    """(target, stop) distances in ATR of a breakout, or None when the test does not take
    it: no stop, or a target or stop nearer than 0.2 or beyond 15 ATR (price already past
    the measured target, a stop on the wrong side)."""
    if g.get("stop") is None or not atr > 0:
        return None
    up = g["side"] * (g["target"] - close) / atr
    dn = g["side"] * (close - g["stop"]) / atr
    return (up, dn) if 0.2 <= up <= 15 and 0.2 <= dn <= 15 else None


def confirmed(g, volume, atr):
    """The breakout bar trades VOL_RATIO x its 20-bar mean volume and the pattern is at
    least MIN_HEIGHT_ATR tall (a candle or bar pattern has no height: volume alone).
    False without volume data."""
    i = g["bar"]
    if i < 20 or not atr > 0:
        return False
    base = float(np.mean(volume[i - 20:i]))
    tall = g.get("bar_pattern") or abs(g["target"] - g["level"]) >= MIN_HEIGHT_ATR * atr
    return base > 0 and volume[i] >= VOL_RATIO * base and bool(tall)


BAR_SPAN = 3           # a candle or bar pattern's stop sits beyond its last 3 bars
BAR_R = 2.0            # and its target is 2 stop distances away (it has no measured move)


def bar_geometry(d, events, name):
    """Stop/target geometry for candle and bar patterns, which have no swings: entry on the
    signal bar's close, stop beyond the extreme of the pattern's bars, target BAR_R x the
    stop distance."""
    hi, lo, cl = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    out = []
    for t in np.flatnonzero(np.asarray(events)):
        side = int(np.sign(events[t]))
        a = max(0, t - BAR_SPAN + 1)
        stop = lo[a:t + 1].min() if side > 0 else hi[a:t + 1].max()
        out.append({"name": name, "bar": int(t), "side": side, "level": float(cl[t]),
                    "stop": float(stop), "target": float(cl[t] + side * BAR_R * abs(cl[t] - stop)),
                    "bar_pattern": True, "points": [], "draw": "box",
                    "box": [int(a), int(t), float(lo[a:t + 1].min()), float(hi[a:t + 1].max())]})
    return out


def bar_key(d, group=None):
    """One key per bar: direction (10 = up, 0 = down) plus the tercile of its range in ATR
    (0 small .. 2 big; 3 = no range, e.g. ATR 0 on a flat stale stretch). A breakout bar is
    usually a big bar, and a big bar alone moves price on; matching the placebo on this key
    credits a pattern only with what its shape adds. group (an integer per bar, e.g. the
    hour) cuts the terciles within each group: the opening hour's bars are big by nature,
    and one global cut would leave "open hour, small bar" nearly empty."""
    from core.ta.indicators import atr
    rng = ((d["high"] - d["low"]) / atr(d.high, d.low, d.close)).to_numpy(dtype=float)
    ok = np.isfinite(rng)
    terc = np.full(len(d), 3)
    groups = np.zeros(len(d), dtype=int) if group is None else np.asarray(group)
    for g in np.unique(groups):
        m = ok & (groups == g)
        if m.sum() > 30:
            lo, hi = np.percentile(rng[m], [100 / 3, 200 / 3])
            terc[m] = np.where(rng[m] < lo, 0, np.where(rng[m] < hi, 1, 2))
        else:
            terc[m] = 1
    return (d["close"] >= d["open"]).to_numpy().astype(int) * 10 + terc


MIN_POOL = 50          # placebo bars a breakout needs in its cell (trend, bar key, match)


def pattern_trades(d, geometry, split=0.7, seed=0, match=None, min_pool=MIN_POOL):
    """One record per breakout: its R (in ATR) and the mean R of PLACEBO_K random entries
    of the same side in the same trend state, same stop and target distances in ATR. Taken
    with the 200-day trend it is "<name>_trend_<side>", against it "<name>_counter_<side>".
    Records: (signal, side, r, r_placebo, hit, hit_placebo, date). The placebo bars are
    also like the signal bar (bar_key: direction, range tercile; 10-14: 42 daily proofs fell
    to 34 and hourly candle fades from 96 to 22 once matched). match (one key per bar, e.g.
    the integer hour of day on hourly bars) narrows it further, so a time-of-day drift is not
    credited to the pattern either. A breakout with fewer than min_pool placebo bars in its
    cell is not tested: the hourly scan lowers it, since hour x bar key cuts cells 24 times
    finer and the PLACEBO_K draws need no more than a few dozen bars."""
    from core.ta.indicators import atr, sma
    hi, lo, cl = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    vol = d["volume"].to_numpy(dtype=float) if "volume" in d else np.zeros(len(d))
    has_vol = float((vol > 0).mean()) >= 0.9
    a = atr(d.high, d.low, d.close).to_numpy()
    trend = np.sign((d.close - sma(d.close, 200)).to_numpy())
    n = len(cl)
    pool = np.arange(30, n - EXPIRY)
    key = bar_key(d) if match is None else np.asarray(match) * 100 + bar_key(d, group=match)
    rng = np.random.default_rng(seed)
    out = []
    if n <= EXPIRY:
        return out
    # the placebo cells (trend, key), each in bar order, cut once rather than per breakout
    cells = {}
    for tr, k, j in zip(trend[pool], key[pool], pool):
        cells.setdefault((tr, k), []).append(j)
    cells = {c: np.asarray(v) for c, v in cells.items()}
    # first pass: which breakouts are tested and their placebo draws (the draws in the old
    # order, so the seed gives the same placebo); second: all their trades in a few arrays
    took = []
    for g in geometry:
        i, side = g["bar"], g["side"]
        if i + EXPIRY >= n or trend[i] not in (1, -1):     # no trend state yet (NaN) or on the line
            continue
        mode = "trend" if trend[i] == side else "counter"
        dist = tradable(g, cl[i], a[i])
        if dist is None:
            continue
        up, dn = dist
        same = cells.get((trend[i], key[i]))
        if same is None or len(same) < min_pool:
            continue
        took.append((g, mode, up, dn, rng.choice(same, PLACEBO_K)))
    if not took:
        return out
    win = np.lib.stride_tricks.sliding_window_view
    hi_w, lo_w = win(hi[1:], EXPIRY), win(lo[1:], EXPIRY)     # row j: bars j + 1 .. j + EXPIRY
    bars = np.array([t[0]["bar"] for t in took])
    dates = list(d.index[bars])
    for s in range(0, len(took), 2048):                         # ~50 MB of windows a chunk
        part = took[s:s + 2048]
        idx = np.column_stack((bars[s:s + len(part)], [t[4] for t in part]))   # entry, then placebo
        side = np.array([t[0]["side"] for t in part])[:, None]
        ups, dns = (np.array([t[k] for t in part])[:, None] for k in (2, 3))
        res, hits = _trade_r_many(hi_w, lo_w, cl, idx, side, ups * a[idx], dns * a[idx])
        r, rp = res[:, 0] / a[idx[:, 0]], (res[:, 1:] / a[idx[:, 1:]]).mean(1)
        hp = hits[:, 1:].mean(1)
        for k, (g, mode, *_rest) in enumerate(part):
            i = g["bar"]
            tag = "long" if g["side"] > 0 else "short"
            rec = (f"{g['name']}_{mode}_{tag}", g["side"], float(r[k]), float(rp[k]),
                   bool(hits[k, 0]), float(hp[k]), dates[s + k])
            out.append(rec)
            if has_vol and confirmed(g, vol, a[i]):
                out.append((rec[0] + "_vol", *rec[1:]))
    return out


def _family_of(sig):
    """The family suffix of a pooled signal; candle and bar patterns form their own
    families ("_cdl_trend_long" ...), apart from the chart patterns."""
    f = next((f for f in FAMILIES if sig.endswith(f)), None)
    if f and sig.startswith(("cdl_", "family_cdl")):
        return "_cdl" + f
    return f


def _mean_of(xs):
    """float(np.mean(xs)) to the bit, without numpy's call cost on the millions of short
    lists a family pools: under 8 values numpy adds them one by one from 0.0, as here
    (sum() would not do: since Python 3.12 it compensates and can differ in the last bit)."""
    if len(xs) >= 8:
        return float(np.mean(xs))
    s = 0.0
    for x in xs:
        s += x
    return float(s / len(xs))


def pooled_patterns(records, min_n=30, split=0.7, by_month=False):
    """{signal: stats} over all assets' pattern_trades records (an optional 8th element is
    the asset). Halves are cut at one date for all assets, the split quantile of the plain
    records' dates. A volume-confirmed row is judged ONLY on breakouts after
    VOL_CHOSEN_BEFORE: earlier ones chose the filter. A family counts a breakout bar once
    when several shapes share it (same asset, date and side: their R are averaged).

    t is cluster-robust by (asset, calendar month): trades of one asset opened days apart
    overlap for most of their 40 bars and are not independent (10-13: naive t was 1.3-1.45x
    too large on candles). Records without an asset are treated as independent. by_month
    clusters by calendar month alone: within one asset class the assets move together, so
    breakouts on the same days of ten correlated names are one market event.

    Each shape also gets a both-sides row ("<shape>_<mode>_both[_vol]", kind "sides"): its long
    and short trades in one test, twice the sample. The sides share no trade."""
    if not records:
        return {}
    plain = [x[6] for x in records if not x[0].endswith("_vol")] or [x[6] for x in records]
    cut = pd.Series(plain).quantile(split)
    chosen = pd.Timestamp(VOL_CHOSEN_BEFORE)
    by, fam_rows = {}, {}
    # ~10M hourly records share a few hundred signal names and some 10^4 bar dates: what
    # each name and date implies is worked out once (10-14: a 6-minute pooled stage)
    sigs, days, names = {}, {}, {}
    for k, rec in enumerate(records):
        sig, side, r, rp, hit, hp, day = rec[:7]
        asset = rec[7] if len(rec) > 7 else None
        info = sigs.get(sig)
        if info is None:
            fam = _family_of(sig)
            info = sigs[sig] = (sig.endswith("_vol"), _both_of(sig), fam and "family" + fam)
        vol, both, fam = info
        dk = (day, getattr(day, "tzinfo", None))      # one instant in two zones has two months
        dinfo = days.get(dk)
        if dinfo is None:
            ts = pd.Timestamp(day)
            dinfo = days[dk] = (ts.tz_localize(None) < chosen, ts.year, ts.month, int(day >= cut))
        early, year, month, half = dinfo
        if vol and early:
            continue
        if asset is None:
            cluster = str(("#", k))
        else:
            ck = (year, month) if by_month else (asset, year, month)
            cluster = names.get(ck)
            if cluster is None:
                cluster = names[ck] = str(ck)     # _cluster_var groups by the str of the key
        row = (r - rp, hit, hp, half, cluster)
        by.setdefault(sig, []).append(row)
        if both:
            by.setdefault(both, []).append(row)
        if fam:
            key = (asset, day, side) if asset is not None else ("#", k)
            fam_rows.setdefault(fam, {}).setdefault(key, []).append(row)
    for fam, groups in fam_rows.items():
        by[fam] = [(_mean_of([g[0] for g in rows]), any(g[1] for g in rows),
                    _mean_of([g[2] for g in rows]), rows[0][3], rows[0][4])
                   for rows in groups.values()]
    out = {}
    for sig, rows in by.items():
        if len(rows) < min_n:
            continue
        dlt = np.array([x[0] for x in rows])
        half = np.array([x[3] for x in rows])
        sd = dlt.std(ddof=1)
        var = _cluster_var(dlt, [x[4] for x in rows])
        t = float(dlt.mean() / np.sqrt(var)) if var > 0 else 0.0
        out[sig] = {"n": len(rows), "edge": float(dlt.mean()),
                    "edge0": float(dlt[half == 0].mean()) if (half == 0).any() else float("nan"),
                    "edge1": float(dlt[half == 1].mean()) if (half == 1).any() else float("nan"),
                    "hit": float(np.mean([x[1] for x in rows])),
                    "placebo_hit": float(np.mean([x[2] for x in rows])),
                    "t": t, "p": float(norm.sf(t)), "var": float(max(var, sd * sd / len(dlt))),
                    "kind": ("family" if sig.startswith("family_")
                             else "sides" if any(f"_{m}_both" in sig for m in MODES) else "pattern")}
    _shrink(out)
    return out


def _both_of(sig):
    """The both-sides row of a pattern's side row, None for family rows."""
    if sig.startswith("family_"):
        return None
    for m in MODES:
        for s in ("long", "short"):
            if f"_{m}_{s}" in sig:
                return sig.replace(f"_{m}_{s}", f"_{m}_both")
    return None


def other_side(sig):
    """The same shape, mode and confirmation on the other side."""
    import re
    return re.sub(r"_(trend|counter)_(long|short)",
                  lambda m: f"_{m.group(1)}_{'short' if m.group(2) == 'long' else 'long'}", sig, count=1)


def _cluster_var(x, clusters):
    """Variance of the mean of x with errors clustered (CR1): sum over clusters of the
    squared sum of deviations, over n^2, with the G/(G-1) small-sample factor."""
    n = len(x)
    dev = pd.Series(x - x.mean()).groupby(pd.Series(clusters, dtype=object).astype(str).to_numpy()).sum()
    g = len(dev)
    if g < 2:
        return float(np.var(x, ddof=1) / n) if n > 1 else 0.0
    return float((dev ** 2).sum() / n ** 2 * g / (g - 1))


def _shrink(stats):
    """Empirical Bayes: each pattern's edge pulled toward its family's mean by how noisy it
    is against how much the family's members really differ (DerSimonian-Laird tau2, which
    weights members by precision so a noisy rare member cannot erase the spread). The
    posterior sd carries the family mean's own uncertainty."""
    for fam in (*FAMILIES, *("_cdl" + f for f in FAMILIES)):
        members = [k for k, v in stats.items() if v["kind"] == "pattern" and _family_of(k) == fam]
        if len(members) < 2:
            continue
        m = np.array([stats[k]["edge"] for k in members])
        v = np.array([max(stats[k]["var"], 1e-12) for k in members])
        w0 = 1 / v
        mu0 = float(np.sum(w0 * m) / np.sum(w0))
        q_stat = float(np.sum(w0 * (m - mu0) ** 2))
        c = float(np.sum(w0) - np.sum(w0 ** 2) / np.sum(w0))
        tau2 = max((q_stat - (len(m) - 1)) / c, 0.0) if c > 0 else 0.0
        w = 1 / (v + tau2)
        mu, var_mu = float(np.sum(w * m) / np.sum(w)), float(1 / np.sum(w))
        for k, mi, vi in zip(members, m, v):
            b = vi / (vi + tau2) if tau2 > 0 else 1.0
            stats[k]["shrunk"] = float(b * mu + (1 - b) * mi)
            stats[k]["shrunk_sd"] = float(np.sqrt((1 - b) * vi + b * b * var_mu))
            stats[k]["family"] = "family" + fam
