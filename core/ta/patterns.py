"""Chart patterns on confirmed swings. A shape is judged once its last swing is
confirmed, and fires on the first close beyond its support or resistance within
EXPIRY bars; a recognisable shape that never breaks fires nothing."""
import numpy as np
import pandas as pd

from core.ta.indicators import atr
from core.ta.swings import zigzag

EXPIRY = 40
ZZ_SCALES = (2.0, 3.5, 1.35)
HARMONICS = {   # (AB/XA range, BC/AB range, AD/XA range)
    "harmonic_gartley": ((0.568, 0.668), (0.382, 0.886), (0.736, 0.836)),
    "harmonic_bat": ((0.382, 0.5), (0.382, 0.886), (0.836, 0.936)),
    "harmonic_butterfly": ((0.736, 0.836), (0.382, 0.886), (1.27, 1.618)),
    "harmonic_crab": ((0.382, 0.618), (0.382, 0.886), (1.568, 1.668)),
    "harmonic_shark": ((0.382, 0.618), (1.13, 1.618), (0.886, 1.13)),
    "harmonic_cypher": ((0.382, 0.618), (1.13, 1.414), (0.736, 0.836)),
    "harmonic_deepcrab": ((0.836, 0.936), (0.382, 0.886), (1.568, 1.668)),
    "harmonic_altbat": ((0.33, 0.42), (0.382, 0.886), (1.08, 1.18)),
    "harmonic_nenstar": ((0.382, 0.618), (1.13, 1.414), (1.22, 1.32)),
}
SHAPES = ("head_shoulders", "double_top_bottom", "triple_top_bottom", "triangle_ascending",
          "triangle_descending", "triangle_symmetric", "wedge", "rectangle", "broadening",
          "cup_handle", "channel", "diamond", "v_turn", "rounding", "island", "flag",
          "pennant", "three_drives", "wolfe", "quasimodo", "abcd",
          "head_shoulders_complex", "vcp_coil", "dragon", "adam_eve", "measured_move",
          "ross_hook", "expanding_wedge", "bump_run", "scallop", "wyckoff_spring",
          "darvas_box", "tower", "pipe_reversal", "gap_runaway",
          *HARMONICS, "harmonic_fivezero")
# drawing in the web UI: the pivots that form each shape and how to join them ("rails": a
# line through the highs and one through the lows; "zigzag": pivot to pivot)
PIVOTS = {"head_shoulders": 5, "head_shoulders_complex": 7, "triple_top_bottom": 5, "diamond": 6,
          "v_turn": 2, "double_top_bottom": 3, "triangle_ascending": 4, "triangle_descending": 4,
          "triangle_symmetric": 4, "wedge": 4, "rectangle": 4, "broadening": 4, "cup_handle": 4,
          "three_drives": 6, "wolfe": 5, "quasimodo": 5, "abcd": 4, "vcp_coil": 6, "dragon": 4,
          "adam_eve": 3, "measured_move": 3, "ross_hook": 3, "expanding_wedge": 4, "bump_run": 4,
          "harmonic_fivezero": 6}
RAILS = {"triangle_ascending", "triangle_descending", "triangle_symmetric", "wedge", "rectangle",
         "broadening", "channel", "pennant", "vcp_coil", "expanding_wedge", "bump_run"}
V_BARS, V_DEPTH = 10, 4.0      # a V: a swing of >= 4 ATR within 10 bars, then a break back
ROUND_W, ROUND_R2 = 60, 0.8    # a rounding bottom/top: a 60-bar parabola that fits (R2 >= 0.8)
ISLAND_MAX = 10                # an island: at most 10 bars between the two gaps
GAP_ATR = 0.5                  # a gap counts from half an ATR, between bars that have a range
GAP_JUMPS = 3.0                # and from 3x the asset's usual opening jump (median of 60 bars):
                               # a foreign listing gaps every morning on its home market's move


def _break(out, close, start, res, sup, long_ok=True, short_ok=True, suppress_past=0):
    """First close beyond res (long) or sup (short) in [start, start + EXPIRY]; returns
    that bar or None. A level the confirming bar had already closed beyond is a stale
    break, not a breakout: that side does not fire. When `suppress_past > 0`, a secondary
    scale skips any breakout if `out` already fired in [t - suppress_past .. t]."""
    prev = close[start - 1]
    long_ok = long_ok and not (res is not None and prev > res)
    short_ok = short_ok and not (sup is not None and prev < sup)
    for t in range(start, min(start + EXPIRY + 1, len(close))):
        if long_ok and res is not None and close[t] > res:
            if suppress_past and out[max(0, t - suppress_past):t + 1].any():
                return None
            out[t] = 1
            return t
        if short_ok and sup is not None and close[t] < sup:
            if suppress_past and out[max(0, t - suppress_past):t + 1].any():
                return None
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
    seen = set()            # overlapping swing windows can find the same breakout twice
    for scale_idx, zz_k in enumerate(ZZ_SCALES):
        pts = zigzag(d.high, d.low, d.close, k=zz_k)
        sup_past = 25 if scale_idx > 0 else 0
        for k in range(len(pts)):
            last = pts[k]
            conf = last["confirmed"]
            if np.isnan(A[conf]) or A[conf] <= 0:
                continue
            tol = 0.5 * A[conf]
            start = conf + 1
            if start >= len(close):
                continue
            s = pts[max(0, k - 6):k + 1]
            p = [x["price"] for x in s]
            kinds = "".join(x["kind"] for x in s)

            def _ok_direct(name, bar_t, s_idx=scale_idx):
                if (name, bar_t) in seen:
                    return False
                return not (s_idx > 0 and out[name][max(0, bar_t - 25):bar_t + 1].any())

            def fire(name, res, sup, s=s, p=p, height=None, _sp=sup_past, **kw):
                t = _break(out[name], close, start, res, sup, suppress_past=_sp, **kw)
                if t is None or geometry is None or (name, t) in seen:
                    return
                seen.add((name, t))
                side = int(out[name][t])
                level = res if side > 0 else sup
                n_piv = PIVOTS.get(name, len(s))
                s_own = s[-n_piv:]
                p_own = [x["price"] for x in s_own]
                opp = [x["price"] for x in s_own if x["kind"] == ("L" if side > 0 else "H")]
                h_move = height if height is not None else (max(p_own) - min(p_own))
                geometry.append({"name": name, "bar": t, "side": side, "level": float(level),
                                 "stop": float(opp[-1]) if opp else None,
                                 "target": float(level + side * h_move),
                                 **_drawing(name, s_own)})

            if len(s) >= 7 and kinds.endswith("HLHLHLH"):
                ls_, l1, h1_, l2, h2_, l3, rs_ = p[-7:]
                if (min(h1_, h2_) > max(ls_, rs_) + tol and _near(ls_, rs_, 1.5 * tol)
                        and min(h1_, h2_) - min(l1, l2, l3) >= 2.5 * A[conf]):
                    fire("head_shoulders_complex", None, min(l1, l2, l3), long_ok=False)
            if len(s) >= 7 and kinds.endswith("LHLHLHL"):
                ls_, h1_, l1, h2_, l2, h3_, rs_ = p[-7:]
                if (max(l1, l2) < min(ls_, rs_) - tol and _near(ls_, rs_, 1.5 * tol)
                        and max(h1_, h2_, h3_) - max(l1, l2) >= 2.5 * A[conf]):
                    fire("head_shoulders_complex", max(h1_, h2_, h3_), None, short_ok=False)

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
                        and _ok_direct("wolfe", conf)):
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
                        and _ok_direct("wolfe", conf)):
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
                                and r3[0] <= ad / xa <= r3[1] and _ok_direct(name, conf)):
                            side = 1 if last["kind"] == "L" else -1
                            out[name][conf] = side
                            seen.add((name, conf))
                            if geometry is not None:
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
                        fire("diamond", hs6[2], ls6[2], s=six, height=max(hs6) - min(ls6))
                    # Three Drives (3 symmetric drives with fib extensions 1.13..1.786)
                    p6 = [x["price"] for x in six]
                    if kinds[-6:] == "LHLHLH" and _ok_direct("three_drives", conf):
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
                    elif kinds[-6:] == "HLHLHL" and _ok_direct("three_drives", conf):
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
                    # VCP Coil: 3 progressively tighter contractions ending near rim
                    r1_v, r2_v, r3_v = abs(p6[1] - p6[0]), abs(p6[3] - p6[2]), abs(p6[5] - p6[4])
                    if r1_v >= 3 * A[conf] and r2_v < 0.75 * r1_v and r3_v < 0.75 * r2_v:
                        if kinds[-6:] == "HLHLHL" and _near(max(hs6), min(hs6), 1.5 * tol) and ls6[0] < ls6[1] < ls6[2]:
                            fire("vcp_coil", max(hs6), None, s=six, height=r1_v, short_ok=False)
                        elif kinds[-6:] == "LHLHLH" and _near(max(ls6), min(ls6), 1.5 * tol) and hs6[0] > hs6[1] > hs6[2]:
                            fire("vcp_coil", None, min(ls6), s=six, height=r1_v, long_ok=False)
                    # 5-0 Harmonic (0-X-A-B-C-D)
                    xa5, ab5, bc5, cd5 = abs(p6[2] - p6[1]), abs(p6[3] - p6[2]), abs(p6[4] - p6[3]), abs(p6[5] - p6[4])
                    if (xa5 > 0 and ab5 > 0 and bc5 > 0
                            and 1.13 <= ab5 / xa5 <= 1.618 and 1.618 <= bc5 / ab5 <= 2.24
                            and 0.45 <= cd5 / bc5 <= 0.55 and _ok_direct("harmonic_fivezero", conf)):
                        side = 1 if last["kind"] == "L" else -1
                        out["harmonic_fivezero"][conf] = side
                        seen.add(("harmonic_fivezero", conf))
                        if geometry is not None:
                            d5 = p6[5]
                            entry_50 = float(close[conf]) if close[conf] != float(d5) else float(d5 + side * 0.25 * A[conf])
                            tgt_50 = float(entry_50 + side * max(0.618 * cd5, 0.5 * A[conf]))
                            geometry.append({"name": "harmonic_fivezero", "bar": conf, "side": side, "level": entry_50,
                                             "stop": float(d5), "target": tgt_50,
                                             **_drawing("harmonic_fivezero", six)})

            if len(s) >= 4:
                pa, pb, pc, pd_ = p[-4:]
                ab_, bc_, cd_ = abs(pb - pa), abs(pc - pb), abs(pd_ - pc)
                if (ab_ > 0 and 0.382 <= bc_ / ab_ <= 0.886 and 0.9 <= cd_ / ab_ <= 1.1
                        and (pb - pa) * (pd_ - pc) > 0 and _ok_direct("abcd", conf)):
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
                # Adam & Eve double bottom/top (sharp first trough/peak <= 8 bars, wider 2nd base >= 10 bars)
                x0, x1, x2, x3 = s[-4:]
                if (kinds.endswith("HLHL") and x2["i"] - x0["i"] <= 8 and conf - x2["i"] >= 10
                        and _near(x1["price"], x3["price"], 0.8 * tol) and x2["price"] - x1["price"] >= 2.5 * A[conf]):
                    fire("adam_eve", x2["price"], None, s=s[-3:], height=x2["price"] - min(x1["price"], x3["price"]), short_ok=False)
                if (kinds.endswith("LHLH") and x2["i"] - x0["i"] <= 8 and conf - x2["i"] >= 10
                        and _near(x1["price"], x3["price"], 0.8 * tol) and x1["price"] - x2["price"] >= 2.5 * A[conf]):
                    fire("adam_eve", None, x2["price"], s=s[-3:], height=max(x1["price"], x3["price"]) - x2["price"], long_ok=False)
                # Ross Hook / 1-2-3 reversal (failed retest holding inside impulse origin)
                if (kinds.endswith("HLHL") and pa - pb >= 3.5 * A[conf] and pc - pb >= 1.8 * A[conf]
                        and pb + 0.4 * A[conf] <= pd_ <= pc - 0.35 * (pc - pb)):
                    fire("ross_hook", pc, None, s=s[-3:], height=pc - pd_, short_ok=False)
                if (kinds.endswith("LHLH") and pb - pa >= 3.5 * A[conf] and pb - pc >= 1.8 * A[conf]
                        and pc + 0.35 * (pb - pc) <= pd_ <= pb - 0.4 * A[conf]):
                    fire("ross_hook", None, pc, s=s[-3:], height=pd_ - pc, long_ok=False)
                # Dragon pattern (trend leg -> foot1 -> hump -> foot2 near foot1 -> hump break)
                if (kinds.endswith("HLHL") and _near(pb, pd_, 0.9 * tol)
                        and 3 <= x3["i"] - x1["i"] <= 25
                        and pa - min(pb, pd_) >= 2.5 * A[conf] and pc - min(pb, pd_) >= 0.8 * A[conf]
                        and pc < pa - tol):
                    fire("dragon", pc, None, s=s[-4:], height=pc - min(pb, pd_), short_ok=False)
                if (kinds.endswith("LHLH") and _near(pb, pd_, 0.9 * tol)
                        and 3 <= x3["i"] - x1["i"] <= 25
                        and max(pb, pd_) - pa >= 2.5 * A[conf] and max(pb, pd_) - pc >= 0.8 * A[conf]
                        and pc > pa + tol):
                    fire("dragon", None, pc, s=s[-4:], height=max(pb, pd_) - pc, long_ok=False)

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
                s0, s1, s2 = s[-3:]
                if kinds.endswith("HLH") and _near(a, c, tol):
                    fire("double_top_bottom", None, b, long_ok=False)
                if kinds.endswith("LHL") and _near(a, c, tol):
                    fire("double_top_bottom", b, None, short_ok=False)
                # Measured Move (strong impulse <= 20 bars, orderly 30..62% pullback in 3..15 bars, continuation break)
                if (kinds.endswith("LHL") and b - a >= 3.5 * A[conf] and s1["i"] - s0["i"] <= 20
                        and 3 <= s2["i"] - s1["i"] <= 15 and 0.30 <= (b - c) / max(b - a, 1e-9) <= 0.62):
                    fire("measured_move", b, None, s=s[-3:], height=b - a, short_ok=False)
                if (kinds.endswith("HLH") and a - b >= 3.5 * A[conf] and s1["i"] - s0["i"] <= 20
                        and 3 <= s2["i"] - s1["i"] <= 15 and 0.30 <= (c - b) / max(a - b, 1e-9) <= 0.62):
                    fire("measured_move", None, b, s=s[-3:], height=a - b, long_ok=False)

            if len(s) >= 4:
                hs_pts = [x for x in s[-4:] if x["kind"] == "H"]
                ls_pts = [x for x in s[-4:] if x["kind"] == "L"]
                if len(hs_pts) == 2 and len(ls_pts) == 2:
                    h1, h2 = hs_pts[0]["price"], hs_pts[1]["price"]
                    l1, l2 = ls_pts[0]["price"], ls_pts[1]["price"]
                    flat_h, flat_l = _near(h1, h2, tol), _near(l1, l2, tol)
                    rising_l, falling_h = l2 > l1 + tol, h2 < h1 - tol
                    rising_h, falling_l = h2 > h1 + tol, l2 < l1 - tol
                    res, sup = max(h1, h2), min(l1, l2)
                    if flat_h and rising_l:
                        fire("triangle_ascending", res, None, s=s[-4:], short_ok=False)
                    if flat_l and falling_h:
                        fire("triangle_descending", None, sup, s=s[-4:], long_ok=False)
                    if falling_h and rising_l:
                        fire("triangle_symmetric", h2, l2, s=s[-4:])
                    if rising_h and rising_l and (l2 - l1) > (h2 - h1):
                        fire("wedge", None, l2, s=s[-4:], long_ok=False)
                    if falling_h and falling_l and (h1 - h2) > (l1 - l2):
                        fire("wedge", h2, None, s=s[-4:], short_ok=False)
                    if flat_h and flat_l:
                        fire("rectangle", res, sup, s=s[-4:])
                    if rising_h and falling_l:
                        fire("broadening", h2, l2, s=s[-4:])
                    # Expanding / broadening ascending & descending wedges
                    if rising_h and rising_l and (h2 - h1) > 1.6 * (l2 - l1) and (h2 - h1) > 1.5 * tol:
                        fire("expanding_wedge", None, l2, s=s[-4:], long_ok=False)
                    if falling_h and falling_l and (l1 - l2) > 1.6 * (h1 - h2) and (l1 - l2) > 1.5 * tol:
                        fire("expanding_wedge", h2, None, s=s[-4:], short_ok=False)
                    if (rising_h and rising_l or falling_h and falling_l) and _near(h2 - h1, l2 - l1, tol):
                        _channel_break(out["channel"], close, start, hs_pts, ls_pts, geometry, seen, sup_past)
                    # Bump and Run Reversal: gentle lead-in rail broken after speculative 3.5+ ATR surge
                    ih1, ih2 = hs_pts[0]["i"], hs_pts[1]["i"]
                    il1, il2 = ls_pts[0]["i"], ls_pts[1]["i"]
                    if (kinds[-4:] == "LHLH" and 0 < (l2 - l1) / max(il2 - il1, 1) <= 0.35 * A[conf]
                            and h2 - h1 >= 3.5 * A[conf] and il2 > il1 and ih2 > ih1):
                        _channel_break(out["bump_run"], close, start, hs_pts, ls_pts, geometry, seen,
                                       sup_past, name="bump_run", long_ok=False)
                    if (kinds[-4:] == "HLHL" and 0 < (h1 - h2) / max(ih2 - ih1, 1) <= 0.35 * A[conf]
                            and l1 - l2 >= 3.5 * A[conf] and il2 > il1 and ih2 > ih1):
                        _channel_break(out["bump_run"], close, start, hs_pts, ls_pts, geometry, seen,
                                       sup_past, name="bump_run", short_ok=False)
                    if (kinds.endswith("HLHL") and _near(h1, h2, tol) and h1 - l1 >= 3 * A[conf]
                            and l2 > l1 + 0.5 * (h1 - l1)):
                        fire("cup_handle", max(h1, h2), None, s=s[-4:], short_ok=False)
                    elif len(s) >= 6 and kinds.endswith("HLHLHL"):
                        h0, l0 = s[-6]["price"], min(s[-5]["price"], s[-3]["price"])
                        if (_near(h0, h2, 1.5 * tol) and h2 - l0 >= 3 * A[conf]
                                and l2 > l0 + 0.5 * (h2 - l0)):
                            fire("cup_handle", max(h0, h2), None,
                                 s=[s[-6], s[-5] if s[-5]["price"] <= s[-3]["price"] else s[-3], s[-2], s[-1]],
                                 height=h2 - l0, short_ok=False)
    for nm in ("channel", "bump_run", "head_shoulders", "head_shoulders_complex", "double_top_bottom",
               "triple_top_bottom", "triangle_ascending", "triangle_descending", "triangle_symmetric",
               "wedge", "rectangle", "broadening", "cup_handle", "diamond", "v_turn", "vcp_coil",
               "dragon", "adam_eve", "measured_move", "ross_hook", "expanding_wedge",
               "three_drives", "wolfe", "quasimodo", "abcd", *HARMONICS, "harmonic_fivezero"):
        _one_per_move(out[nm], nm, geometry)
    _rounding(d, out["rounding"], A, geometry)
    _scallop(d, out["scallop"], A, geometry)
    _wyckoff_spring(d, out["wyckoff_spring"], A, geometry)
    _darvas_box(d, out["darvas_box"], A, geometry)
    _tower(d, out["tower"], A, geometry)
    _pipe_reversal(d, out["pipe_reversal"], A, geometry)
    _gap_runaway(d, out["gap_runaway"], A, geometry)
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


def _channel_break(out, close, start, hsw, lsw, geometry, seen, suppress_past=0, name="channel",
                   long_ok=True, short_ok=True):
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
    long_ok = long_ok and close[start - 1] <= up0
    short_ok = short_ok and close[start - 1] >= lo0
    for t in range(start, min(start + EXPIRY + 1, len(close))):
        up, lo = rails(t)
        side = 1 if long_ok and close[t] > up else -1 if short_ok and close[t] < lo else 0
        if not side:
            continue
        if suppress_past and out[max(0, t - suppress_past):t + 1].any():
            return
        out[t] = side
        if geometry is not None and (name, t) not in seen:
            seen.add((name, t))
            level, other = (up, lo) if side > 0 else (lo, up)
            geometry.append({"name": name, "bar": t, "side": side, "level": float(level),
                             "stop": float(other), "target": float(level + side * abs(up - lo)),
                             **_drawing(name, sorted(hsw + lsw, key=lambda x: x["i"]))})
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


def _scallop(d, out, A, geometry):
    """Ascending / descending 30-bar J-scallop: 15-bar impulse >= 2.5 ATR, 30-bar parabolic
    retracement bowl (R2 >= 0.78, depth 2..5 ATR), breaking out past the rim to a 45-bar extreme."""
    c = d.close.to_numpy(dtype=float)
    n, w = len(c), 30
    if n <= w + 16:
        return
    x = np.linspace(-1, 1, w)
    X = np.c_[np.ones(w), x, x * x]
    win = np.lib.stride_tricks.sliding_window_view(c, w)[:-1]
    coef = win @ np.linalg.pinv(X).T
    fit = coef @ X.T
    ss = ((win - win.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    r2 = 1 - ((win - fit) ** 2).sum(axis=1) / np.where(ss > 0, ss, np.nan)
    last = -35
    for j in range(15, len(win)):
        t = j + w
        if t - last < 35 or not A[t - 1] > 0 or not r2[j] >= 0.78:
            continue
        a2, a1 = coef[j, 2], coef[j, 1]
        if a2 == 0 or abs(-a1 / (2 * a2)) > 0.45:
            continue
        side = 1 if a2 > 0 else -1
        imp = side * (c[j] - c[j - 15])
        if imp < 2.5 * A[t - 1]:
            continue
        rim = float(win[j, :6].max() if side > 0 else win[j, :6].min())
        ext = float(win[j].min() if side > 0 else win[j].max())
        depth = side * (rim - ext)
        if not 2.0 * A[t - 1] <= depth <= 5.0 * A[t - 1]:
            continue
        win45 = c[max(0, t - 45):t]
        ext45 = float(win45.max() if side > 0 else win45.min())
        if side * (c[t] - rim) > 0 and side * (c[t - 1] - rim) <= 0 and side * (c[t] - ext45) > 0:
            out[t], last = side, t
            if geometry is not None:
                ks = np.linspace(0, w - 1, 7).astype(int)
                geometry.append({"name": "scallop", "bar": t, "side": side, "level": rim,
                                 "stop": ext, "target": float(rim + side * depth),
                                 "points": [[int(j + k), float(fit[j, k]), ""] for k in ks], "draw": "curve"})


def _wyckoff_spring(d, out, A, geometry):
    """Wyckoff spring / upthrust trap: >= 20-bar range box pierced by 0.2..1.2 ATR at t-1..t-2
    and reclaimed sharply back inside the box at bar t."""
    h, lo, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    last = -25
    for t in range(25, len(c)):
        if t - last < 25 or not A[t] > 0 or not A[t - 1] > 0:
            continue
        a = A[t - 1]
        for lag in (1, 2):
            b0, b1 = t - lag - 20, t - lag
            if b0 < 0:
                continue
            box_hi, box_lo = float(h[b0:b1].max()), float(lo[b0:b1].min())
            width = box_hi - box_lo
            if not 2.0 * a <= width <= 6.0 * a:
                continue
            # Require at least 2 touches near both boundaries inside box
            if (h[b0:b1] >= box_hi - 0.35 * a).sum() < 2 or (lo[b0:b1] <= box_lo + 0.35 * a).sum() < 2:
                continue
            pierce_dn = box_lo - float(lo[t - lag:t].min())
            if 0.20 * a <= pierce_dn <= 1.20 * a and float(c[t - lag:t].min()) >= box_lo - 1.2 * a and c[t] >= box_lo + 0.35 * a:
                out[t], last = 1, t
                if geometry is not None:
                    stop = float(lo[t - lag:t + 1].min())
                    geometry.append({"name": "wyckoff_spring", "bar": t, "side": 1, "level": float(c[t]),
                                     "stop": stop, "target": box_hi,
                                     "points": [], "draw": "box",
                                     "box": [int(b0), int(t - 1), box_lo, box_hi]})
                break
            pierce_up = float(h[t - lag:t].max()) - box_hi
            if 0.20 * a <= pierce_up <= 1.20 * a and float(c[t - lag:t].max()) <= box_hi + 1.2 * a and c[t] <= box_hi - 0.35 * a:
                out[t], last = -1, t
                if geometry is not None:
                    stop = float(h[t - lag:t + 1].max())
                    geometry.append({"name": "wyckoff_spring", "bar": t, "side": -1, "level": float(c[t]),
                                     "stop": stop, "target": box_lo,
                                     "points": [], "draw": "box",
                                     "box": [int(b0), int(t - 1), box_lo, box_hi]})
                break


def _darvas_box(d, out, A, geometry):
    """Darvas momentum box: 6..12 bar tight consolidation under a 50-bar ceiling (or above 50-bar floor),
    firing on clean close breakout."""
    h, lo, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    last = -25
    for t in range(65, len(c)):
        if t - last < 25 or not A[t - 1] > 0:
            continue
        a = A[t - 1]
        for w in (6, 8, 10, 12):
            b0 = t - w
            hi_b, lo_b = float(h[b0:t].max()), float(lo[b0:t].min())
            bw = hi_b - lo_b
            if not 0.8 * a <= bw <= 2.5 * a:
                continue
            hi50 = float(h[b0 - 50:b0 + 1].max())
            lo50 = float(lo[b0 - 50:b0 + 1].min())
            if hi_b >= hi50 * (1 - 1e-9) and abs(float(h[b0]) - hi_b) <= 0.25 * a and c[t] > hi_b and c[t - 1] <= hi_b:
                out[t], last = 1, t
                if geometry is not None:
                    geometry.append({"name": "darvas_box", "bar": t, "side": 1, "level": hi_b,
                                     "stop": lo_b, "target": float(hi_b + 2.0 * bw),
                                     "points": [], "draw": "box", "box": [int(b0), int(t - 1), lo_b, hi_b]})
                break
            if lo_b <= lo50 * (1 + 1e-9) and abs(float(lo[b0]) - lo_b) <= 0.25 * a and c[t] < lo_b and c[t - 1] >= lo_b:
                out[t], last = -1, t
                if geometry is not None:
                    geometry.append({"name": "darvas_box", "bar": t, "side": -1, "level": lo_b,
                                     "stop": hi_b, "target": float(lo_b - 2.0 * bw),
                                     "points": [], "draw": "box", "box": [int(b0), int(t - 1), lo_b, hi_b]})
                break


def _tower(d, out, A, geometry):
    """Tower top / bottom: vertical 5-bar surge >= 3.5 ATR, 4..7 bar narrow shelf <= 1.5 ATR,
    then >= 1.2 ATR reversal bar breaking out of the shelf."""
    h, lo, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    last = -30
    for t in range(20, len(c)):
        if t - last < 30 or not A[t - 1] > 0:
            continue
        a = A[t - 1]
        for m in (4, 5, 6, 7):
            b0 = t - m
            if b0 < 6 or not A[b0 - 1] > 0:
                continue
            box_hi, box_lo = float(h[b0:t].max()), float(lo[b0:t].min())
            if box_hi - box_lo > 1.5 * a:
                continue
            surge = float(c[b0 - 1] - c[b0 - 6])
            if surge >= 3.5 * A[b0 - 1] and c[t] < box_lo and (c[t - 1] - c[t]) >= 1.2 * a:
                out[t], last = -1, t
                if geometry is not None:
                    geometry.append({"name": "tower", "bar": t, "side": -1, "level": box_lo,
                                     "stop": box_hi, "target": float(min(c[b0 - 6], box_lo - 0.5 * abs(surge))),
                                     "points": [], "draw": "box", "box": [int(b0), int(t - 1), box_lo, box_hi]})
                break
            if surge <= -3.5 * A[b0 - 1] and c[t] > box_hi and (c[t] - c[t - 1]) >= 1.2 * a:
                out[t], last = 1, t
                if geometry is not None:
                    geometry.append({"name": "tower", "bar": t, "side": 1, "level": box_hi,
                                     "stop": box_lo, "target": float(max(c[b0 - 6], box_hi + 0.5 * abs(surge))),
                                     "points": [], "draw": "box", "box": [int(b0), int(t - 1), box_lo, box_hi]})
                break


def _pipe_reversal(d, out, A, geometry):
    """Pipe top / bottom: two adjacent wide opposite-body spikes (>= 1.6 ATR each) at a 25-bar
    extreme closing back past the twin midpoint."""
    o, h, lo, c = (d[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    rng = h - lo
    last = -25
    for t in range(30, len(c)):
        if t - last < 25 or not A[t] > 0 or not A[t - 1] > 0:
            continue
        if rng[t] < 1.6 * A[t] or rng[t - 1] < 1.6 * A[t - 1]:
            continue
        ratio = rng[t] / max(rng[t - 1], 1e-12)
        if not 0.70 <= ratio <= 1.43:
            continue
        if (c[t - 1] - o[t - 1]) * (c[t] - o[t]) >= 0:
            continue
        hi2, lo2 = float(max(h[t - 1], h[t])), float(min(lo[t - 1], lo[t]))
        mid = 0.5 * (hi2 + lo2)
        if c[t] > o[t] and lo2 <= float(lo[t - 25:t + 1].min()) and c[t] > mid:
            out[t], last = 1, t
            if geometry is not None:
                geometry.append({"name": "pipe_reversal", "bar": t, "side": 1, "level": float(c[t]),
                                 "stop": lo2, "target": float(c[t] + 2.0 * (hi2 - lo2)),
                                 "points": [], "draw": "box", "box": [int(t - 1), int(t), lo2, hi2]})
        elif c[t] < o[t] and hi2 >= float(h[t - 25:t + 1].max()) and c[t] < mid:
            out[t], last = -1, t
            if geometry is not None:
                geometry.append({"name": "pipe_reversal", "bar": t, "side": -1, "level": float(c[t]),
                                 "stop": hi2, "target": float(c[t] - 2.0 * (hi2 - lo2)),
                                 "points": [], "draw": "box", "box": [int(t - 1), int(t), lo2, hi2]})


def _gap_runaway(d, out, A, geometry):
    """Measuring / runaway gap continuation: real trend gap (ATR + usual-jump guard) staying
    unfilled for 2..3 bars, followed by breakout in the impulse direction."""
    h, lo, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    o = d["open"].to_numpy(dtype=float) if "open" in d else c
    ranged = h > lo
    jump = (pd.Series(np.abs(o - np.r_[np.nan, c[:-1]])).rolling(60, min_periods=20).median()
            .shift().to_numpy())
    last = -25
    for t in range(65, len(c)):
        if t - last < 25 or not A[t] > 0:
            continue
        for g in (t - 2, t - 3):
            if g < 12 or not (ranged[g] and ranged[g - 1] and A[g] > 0 and jump[g] >= 0):
                continue
            gap_u = lo[g] - h[g - 1]
            if gap_u >= GAP_ATR * A[g] and gap_u >= GAP_JUMPS * jump[g]:
                imp = c[g - 1] - c[g - 11]
                if imp >= 2.5 * A[g - 1] and lo[g:t].min() > h[g - 1]:
                    hi_p = float(h[g:t].max())
                    if c[t] > hi_p and c[t - 1] <= hi_p:
                        out[t], last = 1, t
                        if geometry is not None:
                            geometry.append({"name": "gap_runaway", "bar": t, "side": 1, "level": hi_p,
                                             "stop": float(h[g - 1]), "target": float(hi_p + abs(imp)),
                                             "points": [], "draw": "box",
                                             "box": [int(g), int(t - 1), float(lo[g:t].min()), hi_p]})
                        break
            gap_d = lo[g - 1] - h[g]
            if gap_d >= GAP_ATR * A[g] and gap_d >= GAP_JUMPS * jump[g]:
                imp = c[g - 11] - c[g - 1]
                if imp >= 2.5 * A[g - 1] and h[g:t].max() < lo[g - 1]:
                    lo_p = float(lo[g:t].min())
                    if c[t] < lo_p and c[t - 1] >= lo_p:
                        out[t], last = -1, t
                        if geometry is not None:
                            geometry.append({"name": "gap_runaway", "bar": t, "side": -1, "level": lo_p,
                                             "stop": float(lo[g - 1]), "target": float(lo_p - abs(imp)),
                                             "points": [], "draw": "box",
                                             "box": [int(g), int(t - 1), lo_p, float(h[g:t].max())]})
                        break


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
