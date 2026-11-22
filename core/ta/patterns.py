"""Chart patterns on confirmed swings. A shape is judged once its last swing is
confirmed, and fires on the first close beyond its support or resistance within
EXPIRY bars; a recognisable shape that never breaks fires nothing."""
import numpy as np
import pandas as pd

from core.ta.indicators import atr
from core.ta.swings import zigzag

EXPIRY = 40
HARMONICS = {   # (AB/XA range, BC/AB range, AD/XA range)
    "harmonic_gartley": ((0.568, 0.668), (0.382, 0.886), (0.736, 0.836)),
    "harmonic_bat": ((0.382, 0.5), (0.382, 0.886), (0.836, 0.936)),
    "harmonic_butterfly": ((0.736, 0.836), (0.382, 0.886), (1.27, 1.618)),
    "harmonic_crab": ((0.382, 0.618), (0.382, 0.886), (1.568, 1.668)),
    "harmonic_shark": ((0.382, 0.618), (1.13, 1.618), (0.886, 1.13)),
    "harmonic_cypher": ((0.382, 0.618), (1.13, 1.414), (0.736, 0.836)),
}
SHAPES = ("head_shoulders", "double_top_bottom", "triple_top_bottom", "triangle_ascending",
          "triangle_descending", "triangle_symmetric", "wedge", "rectangle", "broadening",
          "cup_handle", "channel", "diamond", "v_turn", "rounding", "island", "flag",
          "pennant", "three_drives", "wolfe", "quasimodo", "abcd", *HARMONICS)
# drawing in the web UI: the pivots that form each shape and how to join them ("rails": a
# line through the highs and one through the lows; "zigzag": pivot to pivot)
PIVOTS = {"head_shoulders": 5, "triple_top_bottom": 5, "diamond": 6, "v_turn": 2, "double_top_bottom": 3,
          "triangle_ascending": 4, "triangle_descending": 4, "triangle_symmetric": 4, "wedge": 4,
          "rectangle": 4, "broadening": 4, "cup_handle": 4, "three_drives": 6, "wolfe": 5, "quasimodo": 5}
RAILS = {"triangle_ascending", "triangle_descending", "triangle_symmetric", "wedge", "rectangle",
         "broadening", "channel", "pennant"}
V_BARS, V_DEPTH = 10, 4.0      # a V: a swing of >= 4 ATR within 10 bars, then a break back
ROUND_W, ROUND_R2 = 60, 0.8    # a rounding bottom/top: a 60-bar parabola that fits (R2 >= 0.8)
ISLAND_MAX = 10                # an island: at most 10 bars between the two gaps
GAP_ATR = 0.5                  # a gap counts from half an ATR, between bars that have a range
GAP_JUMPS = 3.0                # and from 3x the asset's usual opening jump (median of 60 bars):
                               # a foreign listing gaps every morning on its home market's move


def _break(out, close, start, res, sup, long_ok=True, short_ok=True):
    """First close beyond res (long) or sup (short) in [start, start + EXPIRY]; returns
    that bar or None. A level the confirming bar had already closed beyond is a stale
    break, not a breakout: that side does not fire."""
    prev = close[start - 1]
    long_ok = long_ok and not (res is not None and prev > res)
    short_ok = short_ok and not (sup is not None and prev < sup)
    for t in range(start, min(start + EXPIRY + 1, len(close))):
        if long_ok and res is not None and close[t] > res:
            out[t] = 1
            return t
        if short_ok and sup is not None and close[t] < sup:
            out[t] = -1
            return t
    return None


def _near(a, b, tol):
    return abs(a - b) <= tol


def swing_shapes(d, geometry=None):
    """{shape: +1/-1/0 per bar}. With a `geometry` list, each breakout also appends
    {name, bar, side, level, stop, target, points, draw}: stop = the shape's last swing on
    the other side, target = the level plus the shape's height (the measured move); points
    [[bar, price, "H"|"L"], ...] are the pivots that form it, for drawing only."""
    close = d.close.to_numpy(dtype=float)
    A = atr(d.high, d.low, d.close).to_numpy()
    out = {k: np.zeros(len(close), dtype="int8") for k in SHAPES}
    pts = zigzag(d.high, d.low, d.close)
    seen = set()            # overlapping swing windows can find the same breakout twice
    for k in range(len(pts)):
        last = pts[k]
        conf = last["confirmed"]
        if np.isnan(A[conf]):
            continue
        tol = 0.5 * A[conf]
        start = conf + 1
        s = pts[max(0, k - 5):k + 1]
        p = [x["price"] for x in s]
        kinds = "".join(x["kind"] for x in s)

        def fire(name, res, sup, s=s, p=p, height=None, **kw):
            t = _break(out[name], close, start, res, sup, **kw)
            if t is None or geometry is None or (name, t) in seen:
                return
            seen.add((name, t))
            side = int(out[name][t])
            level = res if side > 0 else sup
            opp = [x["price"] for x in s if x["kind"] == ("L" if side > 0 else "H")]
            geometry.append({"name": name, "bar": t, "side": side, "level": float(level),
                             "stop": float(opp[-1]) if opp else None,
                             "target": float(level + side * (height or (max(p) - min(p)))),
                             **_drawing(name, s[-PIVOTS[name]:])})
        if len(s) >= 5:
            a, b, c, e, f = p[-5:]                    # H L H L H  or  L H L H L
            if kinds.endswith("HLHLH") and c > a + tol and c > f + tol and _near(a, f, 2 * tol):
                neck_lo = min(b, e) if _near(b, e, tol) else (e if abs(e - b) <= 0.45 * (c - min(b, e)) else min(b, e))
                fire("head_shoulders", None, neck_lo, long_ok=False)
            if kinds.endswith("LHLHL") and c < a - tol and c < f - tol and _near(a, f, 2 * tol):
                neck_hi = max(b, e) if _near(b, e, tol) else (e if abs(e - b) <= 0.45 * (max(b, e) - c) else max(b, e))
                fire("head_shoulders", neck_hi, None, short_ok=False)
            if kinds.endswith("HLHLH") and _near(a, c, tol) and _near(c, f, tol):
                fire("triple_top_bottom", None, min(b, e), long_ok=False)
            if kinds.endswith("LHLHL") and _near(a, c, tol) and _near(c, f, tol):
                fire("triple_top_bottom", max(b, e), None, short_ok=False)
            # Quasimodo (Over-and-Under): H-L-HH-LL-LH (short) or L-H-LL-HH-HL (long)
            if (kinds.endswith("HLHLH") and c > a + tol and e < b - tol
                    and _near(f, a, 1.2 * tol) and f < c - tol):
                fire("quasimodo", None, b, height=c - e, long_ok=False)
            if (kinds.endswith("LHLHL") and c < a - tol and e > b + tol
                    and _near(f, a, 1.2 * tol) and f > c + tol):
                fire("quasimodo", b, None, height=e - c, short_ok=False)
            # Wolfe Wave (1-2-3-4-5 converging wedge reversal towards 1-4 ray)
            if (kinds.endswith("LHLHL") and c < a - tol and f < c - tol
                    and e < b - tol and a < e < b and (b - e) > (a - c) * 0.3
                    and ("wolfe", conf) not in seen):
                out["wolfe"][conf] = 1
                seen.add(("wolfe", conf))
                if geometry is not None:
                    entry_w = float(close[conf]) if close[conf] != float(f) else float(f + 0.25 * A[conf])
                    tgt_w = float(max(e, entry_w + abs(e - f)))
                    geometry.append({"name": "wolfe", "bar": conf, "side": 1, "level": entry_w,
                                     "stop": float(f), "target": tgt_w,
                                     **_drawing("wolfe", s[-5:])})
            if (kinds.endswith("HLHLH") and c > a + tol and f > c + tol
                    and e > b + tol and b < e < a and (e - b) > (c - a) * 0.3
                    and ("wolfe", conf) not in seen):
                out["wolfe"][conf] = -1
                seen.add(("wolfe", conf))
                if geometry is not None:
                    entry_w = float(close[conf]) if close[conf] != float(f) else float(f - 0.25 * A[conf])
                    tgt_w = float(min(e, entry_w - abs(f - e)))
                    geometry.append({"name": "wolfe", "bar": conf, "side": -1, "level": entry_w,
                                     "stop": float(f), "target": tgt_w,
                                     **_drawing("wolfe", s[-5:])})
            x_, a_, b_, c_, d_ = p[-5:]
            xa, ab, bc, ad = abs(a_ - x_), abs(b_ - a_), abs(c_ - b_), abs(d_ - a_)
            if xa > 0 and ab > 0:
                for name, (r1, r2, r3) in HARMONICS.items():
                    if (r1[0] <= ab / xa <= r1[1] and r2[0] <= bc / ab <= r2[1]
                            and r3[0] <= ad / xa <= r3[1]):
                        side = 1 if last["kind"] == "L" else -1
                        out[name][conf] = side
                        if geometry is not None and (name, conf) not in seen:
                            seen.add((name, conf))
                            # stop beyond D, entry at confirmation close, target 0.618 retracement of AD
                            entry_h = float(close[conf]) if close[conf] != float(d_) else float(d_ + side * 0.25 * A[conf])
                            tgt_h = float(d_ + side * 0.618 * ad)
                            if side * (tgt_h - entry_h) < 0.25 * A[conf]:
                                tgt_h = float(entry_h + side * max(0.618 * ad, 0.5 * A[conf]))
                            geometry.append({"name": name, "bar": conf, "side": side, "level": entry_h,
                                             "stop": float(d_), "target": tgt_h,
                                             **_drawing(name, s[-5:])})
            if len(s) >= 6 and kinds[-6:] in ("HLHLHL", "LHLHLH"):
                six = s[-6:]
                hs6 = [x["price"] for x in six if x["kind"] == "H"]
                ls6 = [x["price"] for x in six if x["kind"] == "L"]
                if (hs6[1] > max(hs6[0], hs6[2]) + tol and ls6[1] < min(ls6[0], ls6[2]) - tol):
                    fire("diamond", hs6[2], ls6[2], height=max(hs6) - min(ls6))   # widening, then narrowing
                # Three Drives (3 symmetric drives with fib extensions 1.13..1.786)
                p6 = [x["price"] for x in six]
                if kinds[-6:] == "LHLHLH" and ("three_drives", conf) not in seen:
                    d1, c1, d2, c2, d3 = p6[1], p6[2], p6[3], p6[4], p6[5]
                    leg1, leg2 = d1 - c1, d2 - c2
                    if (d2 > d1 + tol and d3 > d2 + tol and leg1 > 0 and leg2 > 0
                            and _near(leg1, leg2, 1.5 * tol)
                            and 1.13 <= (d2 - c1) / leg1 <= 1.786
                            and 1.13 <= (d3 - c2) / leg2 <= 1.786):
                        out["three_drives"][conf] = -1
                        seen.add(("three_drives", conf))
                        if geometry is not None:
                            entry_td = float(close[conf]) if close[conf] != float(d3) else float(d3 - 0.25 * A[conf])
                            tgt_td = float(min(c2, entry_td - 0.618 * (d3 - p6[0])))
                            geometry.append({"name": "three_drives", "bar": conf, "side": -1, "level": entry_td,
                                             "stop": float(d3), "target": tgt_td,
                                             **_drawing("three_drives", six)})
                elif kinds[-6:] == "HLHLHL" and ("three_drives", conf) not in seen:
                    d1, c1, d2, c2, d3 = p6[1], p6[2], p6[3], p6[4], p6[5]
                    leg1, leg2 = c1 - d1, c2 - d2
                    if (d2 < d1 - tol and d3 < d2 - tol and leg1 > 0 and leg2 > 0
                            and _near(leg1, leg2, 1.5 * tol)
                            and 1.13 <= (c1 - d2) / leg1 <= 1.786
                            and 1.13 <= (c2 - d3) / leg2 <= 1.786):
                        out["three_drives"][conf] = 1
                        seen.add(("three_drives", conf))
                        if geometry is not None:
                            entry_td = float(close[conf]) if close[conf] != float(d3) else float(d3 + 0.25 * A[conf])
                            tgt_td = float(max(c2, entry_td + 0.618 * (p6[0] - d3)))
                            geometry.append({"name": "three_drives", "bar": conf, "side": 1, "level": entry_td,
                                             "stop": float(d3), "target": tgt_td,
                                             **_drawing("three_drives", six)})
        if len(s) >= 4:
            pa, pb, pc, pd_ = p[-4:]
            ab_, bc_, cd_ = abs(pb - pa), abs(pc - pb), abs(pd_ - pc)
            if (ab_ > 0 and 0.382 <= bc_ / ab_ <= 0.886 and 0.9 <= cd_ / ab_ <= 1.1
                    and (pb - pa) * (pd_ - pc) > 0 and ("abcd", conf) not in seen):
                # AB = CD: the second leg repeats the first; reversal at D like a harmonic
                side = 1 if last["kind"] == "L" else -1
                out["abcd"][conf] = side
                seen.add(("abcd", conf))
                if geometry is not None:
                    entry_ab = float(close[conf]) if close[conf] != float(pd_) else float(pd_ + side * 0.25 * A[conf])
                    span_ab = abs(pd_ - pa)
                    tgt_ab = float(pd_ + side * 0.618 * span_ab)
                    if side * (tgt_ab - entry_ab) < 0.25 * A[conf]:
                        tgt_ab = float(entry_ab + side * max(0.618 * span_ab, 0.5 * A[conf]))
                    geometry.append({"name": "abcd", "bar": conf, "side": side, "level": entry_ab,
                                     "stop": float(pd_), "target": tgt_ab,
                                     **_drawing("abcd", s[-4:])})
        if len(s) >= 2:
            x0, x1 = s[-2], s[-1]
            if x1["i"] - x0["i"] <= V_BARS and abs(x0["price"] - x1["price"]) >= V_DEPTH * A[conf]:
                depth = abs(x0["price"] - x1["price"])
                if x0["kind"] == "H":       # a sharp fall: long back above where it began
                    fire("v_turn", x0["price"], None, height=depth, short_ok=False)
                else:                       # a sharp rise: short back below where it began
                    fire("v_turn", None, x0["price"], height=depth, long_ok=False)
        if len(s) >= 3:
            a, b, c = p[-3:]
            if kinds.endswith("HLH") and _near(a, c, tol):
                fire("double_top_bottom", None, b, long_ok=False)
            if kinds.endswith("LHL") and _near(a, c, tol):
                fire("double_top_bottom", b, None, short_ok=False)
        if len(s) >= 4:
            hs = [x["price"] for x in s[-4:] if x["kind"] == "H"]
            ls = [x["price"] for x in s[-4:] if x["kind"] == "L"]
            if len(hs) == 2 and len(ls) == 2:
                h1, h2 = hs
                l1, l2 = ls
                flat_h, flat_l = _near(h1, h2, tol), _near(l1, l2, tol)
                rising_l, falling_h = l2 > l1 + tol, h2 < h1 - tol
                rising_h, falling_l = h2 > h1 + tol, l2 < l1 - tol
                res, sup = max(h1, h2), min(l1, l2)
                if flat_h and rising_l:
                    fire("triangle_ascending", res, None, short_ok=False)
                if flat_l and falling_h:
                    fire("triangle_descending", None, sup, long_ok=False)
                if falling_h and rising_l:
                    fire("triangle_symmetric", h2, l2)
                if rising_h and rising_l and (l2 - l1) > (h2 - h1):
                    fire("wedge", None, l2, long_ok=False)
                if falling_h and falling_l and (h1 - h2) > (l1 - l2):
                    fire("wedge", h2, None, short_ok=False)
                if flat_h and flat_l:
                    fire("rectangle", res, sup)
                if rising_h and falling_l:
                    fire("broadening", h2, l2)
                if (rising_h and rising_l or falling_h and falling_l) and _near(h2 - h1, l2 - l1, tol):
                    _channel_break(out["channel"], close, start,
                                   [x for x in s[-4:] if x["kind"] == "H"],
                                   [x for x in s[-4:] if x["kind"] == "L"], geometry, seen)
                if (kinds.endswith("HLHL") and _near(h1, h2, tol) and h1 - l1 >= 3 * A[conf]
                        and l2 > l1 + 0.5 * (h1 - l1)):
                    fire("cup_handle", max(h1, h2), None, short_ok=False)
                elif len(s) >= 6 and kinds.endswith("HLHLHL"):
                    h0, l0 = s[-6]["price"], min(s[-5]["price"], s[-3]["price"])
                    if (_near(h0, h2, 1.5 * tol) and h2 - l0 >= 3 * A[conf]
                            and l2 > l0 + 0.5 * (h2 - l0)):
                        fire("cup_handle", max(h0, h2), None,
                             s=[s[-6], s[-5] if s[-5]["price"] <= s[-3]["price"] else s[-3], s[-2], s[-1]],
                             height=h2 - l0, short_ok=False)
    _one_per_move(out["channel"], "channel", geometry)
    _rounding(d, out["rounding"], A, geometry)
    _island(d, out["island"], A, geometry)
    out["flag"] = flag(d, geometry=geometry, A=A)
    out["pennant"] = pennant(d, geometry=geometry, A=A)
    return out


def _drawing(name, pivots):
    return {"points": [[int(x["i"]), float(x["price"]), x["kind"]] for x in pivots],
            "draw": "rails" if name in RAILS else "zigzag"}


def _one_per_move(out, name, geometry):
    """Keep a break only if no break of the same side came in the EXPIRY bars before it;
    walked in time order, so a kept event depends on earlier ones only (no look-ahead)."""
    last = {1: -10 ** 9, -1: -10 ** 9}
    drop = set()
    for t in np.flatnonzero(out):
        side = int(out[t])
        if t - last[side] <= EXPIRY:
            out[t] = 0
            drop.add(int(t))
        else:
            last[side] = t
    if geometry is not None and drop:
        geometry[:] = [g for g in geometry if not (g["name"] == name and g["bar"] in drop)]


def _channel_break(out, close, start, hsw, lsw, geometry, seen):
    """A close beyond a channel's SLOPED rail (each rail through its two swings, projected
    to the bar), first within EXPIRY bars; a rail already crossed on the confirming bar is a
    stale break. Stop at the other rail, target one channel width beyond the broken one."""
    (ih1, h1), (ih2, h2) = [(x["i"], x["price"]) for x in hsw]
    (il1, l1), (il2, l2) = [(x["i"], x["price"]) for x in lsw]
    sh, sl = (h2 - h1) / max(ih2 - ih1, 1), (l2 - l1) / max(il2 - il1, 1)

    def rails(t):
        return h2 + sh * (t - ih2), l2 + sl * (t - il2)
    if not 1 <= start < len(close):
        return
    up0, lo0 = rails(start - 1)
    long_ok, short_ok = close[start - 1] <= up0, close[start - 1] >= lo0
    for t in range(start, min(start + EXPIRY + 1, len(close))):
        up, lo = rails(t)
        side = 1 if long_ok and close[t] > up else -1 if short_ok and close[t] < lo else 0
        if not side:
            continue
        out[t] = side
        if geometry is not None and ("channel", t) not in seen:
            seen.add(("channel", t))
            level, other = (up, lo) if side > 0 else (lo, up)
            geometry.append({"name": "channel", "bar": t, "side": side, "level": float(level),
                             "stop": float(other), "target": float(level + side * abs(up - lo)),
                             **_drawing("channel", sorted(hsw + lsw, key=lambda x: x["i"]))})
        return


def _rounding(d, out, A, geometry):
    """A ROUND_W-bar parabola of closes before bar t (R2 >= ROUND_R2, vertex in the middle
    40%, depth >= 3 ATR) fires on the first close beyond its rim (the extreme of its first
    10 bars). Stop at the bowl's extreme, target the depth again beyond the rim."""
    c = d.close.to_numpy(dtype=float)
    n = len(c)
    last = -ROUND_W
    for w, r2_min in ((ROUND_W, ROUND_R2), (40, 0.78), (85, 0.78)):
        if n <= w + 1:
            continue
        x = np.linspace(-1, 1, w)
        X = np.c_[np.ones(w), x, x * x]
        win = np.lib.stride_tricks.sliding_window_view(c, w)[:-1]     # row j = bars j .. j+w-1
        coef = win @ np.linalg.pinv(X).T
        fit = coef @ X.T
        ss = ((win - win.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        r2 = 1 - ((win - fit) ** 2).sum(axis=1) / np.where(ss > 0, ss, np.nan)
        rim_span = max(6, w // 6)
        for j in range(len(win)):
            t = j + w
            a2, a1 = coef[j, 2], coef[j, 1]
            if out[t] != 0 or abs(t - last) < 40 or not r2[j] >= r2_min or a2 == 0 or abs(-a1 / (2 * a2)) > 0.4:
                continue
            if not A[t - 1] > 0:
                continue
            side = 1 if a2 > 0 else -1
            rim = win[j, :rim_span].max() if side > 0 else win[j, :rim_span].min()
            ext = win[j].min() if side > 0 else win[j].max()
            if side * (rim - ext) < 3 * A[t - 1]:
                continue
            if side * (c[t] - rim) > 0 and side * (c[t - 1] - rim) <= 0:
                out[t], last = side, t
                if geometry is not None:
                    ks = np.linspace(0, w - 1, 9).astype(int)       # the fitted bowl, for drawing
                    geometry.append({"name": "rounding", "bar": t, "side": side, "level": float(rim),
                                     "stop": float(ext), "target": float(rim + (rim - ext)),
                                     "points": [[int(j + k), float(fit[j, k]), ""] for k in ks], "draw": "curve"})


def _island(d, out, A, geometry):
    """A gap, at most ISLAND_MAX bars, and a gap back the other way that leaves those bars
    alone: short on the gap down from an island top, long on the gap up from an island
    bottom. Stop beyond the island, target one stop distance."""
    h, lo, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    o = d["open"].to_numpy(dtype=float) if "open" in d else c
    ranged = h > lo           # a close-only bar makes every move look like a gap
    jump = (pd.Series(np.abs(o - np.r_[np.nan, c[:-1]])).rolling(60, min_periods=20).median()
            .shift().to_numpy())          # the usual opening jump, bars before t only

    def big(size, t):       # no usual-jump history yet: no gap can be judged
        return jump[t] >= 0 and size >= GAP_ATR * A[t] and size >= GAP_JUMPS * jump[t]

    def gap_up(t):            # bar t opens a real gap above bar t-1
        return ranged[t] and ranged[t - 1] and big(lo[t] - h[t - 1], t)

    def gap_down(t):
        return ranged[t] and ranged[t - 1] and big(lo[t - 1] - h[t], t)

    for t in range(2, len(c)):
        if not A[t] > 0:
            continue
        for side in (-1, 1):
            if side < 0 and not gap_down(t) or side > 0 and not gap_up(t):
                continue
            for g in range(t - 1, max(0, t - 1 - ISLAND_MAX), -1):
                isl_lo, isl_hi = lo[g:t].min(), h[g:t].max()
                if side < 0 and gap_up(g) and isl_lo > h[g - 1] and h[t] < isl_lo:
                    level, stop = isl_lo, isl_hi
                elif side > 0 and gap_down(g) and isl_hi < lo[g - 1] and lo[t] > isl_hi:
                    level, stop = isl_hi, isl_lo
                else:
                    continue
                out[t] = side
                if geometry is not None:     # level = the island's edge the gap left behind
                    geometry.append({"name": "island", "bar": t, "side": side, "level": float(level),
                                     "stop": float(stop), "target": float(level + side * (isl_hi - isl_lo)),
                                     "points": [], "draw": "box",
                                     "box": [int(g), int(t - 1), float(isl_lo), float(isl_hi)]})
                break


def flag(d, impulse_bars=10, pause_bars=5, geometry=None, A=None):
    """Impulse of at least 3 ATR within `impulse_bars`, then `pause_bars` of range under half
    of it; fires on the first close beyond the pause in the impulse's direction. Stop at the
    pause's other side, target the pole again from the break."""
    c, h, lo = (d[k].to_numpy(dtype=float) for k in ("close", "high", "low"))
    A = atr(d.high, d.low, d.close).to_numpy() if A is None else A
    out = np.zeros(len(c), dtype="int8")
    t0 = impulse_bars + pause_bars
    last = {1: -10 ** 9, -1: -10 ** 9}     # one flag per move: no refire within a flag's span
    for t in range(t0, len(c)):
        if np.isnan(A[t - pause_bars - 1]):
            continue
        p0, p1 = t - pause_bars, t - 1
        imp = c[p0 - 1] - c[p0 - 1 - impulse_bars]
        hi_p, lo_p = h[p0:p1 + 1].max(), lo[p0:p1 + 1].min()
        if abs(imp) < 3 * A[p0 - 1] or (hi_p - lo_p) > 0.5 * abs(imp):
            continue
        if imp > 0 and c[t] > hi_p and t - last[1] > t0:
            out[t] = 1
        elif imp < 0 and c[t] < lo_p and t - last[-1] > t0:
            out[t] = -1
        else:
            continue
        last[int(out[t])] = t
        if geometry is not None:
            side = int(out[t])
            level, stop = (hi_p, lo_p) if side > 0 else (lo_p, hi_p)
            a0 = p0 - 1 - impulse_bars          # the pole, then the pause as a box
            geometry.append({"name": "flag", "bar": t, "side": side, "level": float(level),
                             "stop": float(stop), "target": float(level + side * abs(imp)),
                             "points": [[int(a0), float(c[a0]), ""], [int(p0 - 1), float(c[p0 - 1]), ""]],
                             "draw": "zigzag", "box": [int(p0), int(p1), float(lo_p), float(hi_p)]})
    return out


def pennant(d, impulse_bars=10, pause_bars=6, geometry=None, A=None):
    """Impulse of >= 3 ATR within `impulse_bars`, followed by a converging `pause_bars`
    consolidation triangle (second half range narrower than first half, lower highs and
    higher lows); fires on the first close beyond the converging pause in the impulse's
    direction. Stop at the opposite side of the pennant, target one pole length."""
    c, h, lo = (d[k].to_numpy(dtype=float) for k in ("close", "high", "low"))
    A = atr(d.high, d.low, d.close).to_numpy() if A is None else A
    out = np.zeros(len(c), dtype="int8")
    t0 = impulse_bars + pause_bars
    half = pause_bars // 2
    last = {1: -10 ** 9, -1: -10 ** 9}
    for t in range(t0, len(c)):
        if np.isnan(A[t - pause_bars - 1]):
            continue
        p0, pm, p1 = t - pause_bars, t - half, t - 1
        imp = c[p0 - 1] - c[p0 - 1 - impulse_bars]
        hi1, lo1 = h[p0:pm].max(), lo[p0:pm].min()
        hi2, lo2 = h[pm:p1 + 1].max(), lo[pm:p1 + 1].min()
        hi_p, lo_p = max(hi1, hi2), min(lo1, lo2)
        if abs(imp) < 3 * A[p0 - 1] or (hi_p - lo_p) > 0.5 * abs(imp):
            continue
        if not (hi2 <= hi1 and lo2 >= lo1 and (hi2 - lo2) < 0.8 * max(hi1 - lo1, 1e-9)):
            continue
        if imp > 0 and c[t] > hi2 and c[t - 1] <= hi2 and t - last[1] > t0:
            out[t] = 1
        elif imp < 0 and c[t] < lo2 and c[t - 1] >= lo2 and t - last[-1] > t0:
            out[t] = -1
        else:
            continue
        last[int(out[t])] = t
        if geometry is not None:
            side = int(out[t])
            level, stop = (hi2, lo2) if side > 0 else (lo2, hi2)
            ih1 = int(p0 + np.argmax(h[p0:pm]))
            il1 = int(p0 + np.argmin(lo[p0:pm]))
            ih2 = int(pm + np.argmax(h[pm:p1 + 1]))
            il2 = int(pm + np.argmin(lo[pm:p1 + 1]))
            pts = sorted([[ih1, float(h[ih1]), "H"], [il1, float(lo[il1]), "L"],
                          [ih2, float(h[ih2]), "H"], [il2, float(lo[il2]), "L"]], key=lambda x: x[0])
            geometry.append({"name": "pennant", "bar": t, "side": side, "level": float(level),
                             "stop": float(stop), "target": float(level + side * abs(imp)),
                             "points": pts, "draw": "rails"})
    return out
