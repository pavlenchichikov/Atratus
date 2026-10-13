"""Chart patterns on confirmed swings. A shape is judged once its last swing is
confirmed, and fires on the first close beyond its support or resistance within
EXPIRY bars; a recognisable shape that never breaks fires nothing."""
import numpy as np

from core.ta.indicators import atr
from core.ta.swings import zigzag

EXPIRY = 40
HARMONICS = {   # (AB/XA range, BC/AB range, AD/XA range)
    "harmonic_gartley": ((0.568, 0.668), (0.382, 0.886), (0.736, 0.836)),
    "harmonic_bat": ((0.382, 0.5), (0.382, 0.886), (0.836, 0.936)),
    "harmonic_butterfly": ((0.736, 0.836), (0.382, 0.886), (1.27, 1.618)),
    "harmonic_crab": ((0.382, 0.618), (0.382, 0.886), (1.568, 1.668)),
}
SHAPES = ("head_shoulders", "double_top_bottom", "triple_top_bottom", "triangle_ascending",
          "triangle_descending", "triangle_symmetric", "wedge", "rectangle", "broadening",
          "cup_handle", *HARMONICS)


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
    {name, bar, side, level, stop, target}: stop = the shape's last swing on the other
    side, target = the level plus the shape's height (the measured move)."""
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

        def fire(name, res, sup, s=s, p=p, **kw):
            t = _break(out[name], close, start, res, sup, **kw)
            if t is None or geometry is None or (name, t) in seen:
                return
            seen.add((name, t))
            side = int(out[name][t])
            level = res if side > 0 else sup
            opp = [x["price"] for x in s if x["kind"] == ("L" if side > 0 else "H")]
            geometry.append({"name": name, "bar": t, "side": side, "level": float(level),
                             "stop": float(opp[-1]) if opp else None,
                             "target": float(level + side * (max(p) - min(p)))})
        if len(s) >= 5:
            a, b, c, e, f = p[-5:]                    # H L H L H  or  L H L H L
            if kinds.endswith("HLHLH") and c > a + tol and c > f + tol and _near(a, f, 2 * tol):
                fire("head_shoulders", None, min(b, e), long_ok=False)
            if kinds.endswith("LHLHL") and c < a - tol and c < f - tol and _near(a, f, 2 * tol):
                fire("head_shoulders", max(b, e), None, short_ok=False)
            if kinds.endswith("HLHLH") and _near(a, c, tol) and _near(c, f, tol):
                fire("triple_top_bottom", None, min(b, e), long_ok=False)
            if kinds.endswith("LHLHL") and _near(a, c, tol) and _near(c, f, tol):
                fire("triple_top_bottom", max(b, e), None, short_ok=False)
            x_, a_, b_, c_, d_ = p[-5:]
            xa, ab, bc, ad = abs(a_ - x_), abs(b_ - a_), abs(c_ - b_), abs(d_ - a_)
            if xa > 0 and ab > 0:
                for name, (r1, r2, r3) in HARMONICS.items():
                    if (r1[0] <= ab / xa <= r1[1] and r2[0] <= bc / ab <= r2[1]
                            and r3[0] <= ad / xa <= r3[1]):
                        out[name][conf] = 1 if last["kind"] == "L" else -1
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
                if (kinds.endswith("HLHL") and _near(h1, h2, tol) and h1 - l1 >= 3 * A[conf]
                        and l2 > l1 + 0.5 * (h1 - l1)):
                    fire("cup_handle", max(h1, h2), None, short_ok=False)
    return out


def flag(d, impulse_bars=10, pause_bars=5):
    """Impulse of at least 3 ATR within `impulse_bars`, then `pause_bars` of range under half
    of it; fires on the first close beyond the pause in the impulse's direction."""
    c, h, lo = (d[k].to_numpy(dtype=float) for k in ("close", "high", "low"))
    A = atr(d.high, d.low, d.close).to_numpy()
    out = np.zeros(len(c), dtype="int8")
    t0 = impulse_bars + pause_bars
    for t in range(t0, len(c)):
        if np.isnan(A[t - pause_bars - 1]):
            continue
        p0, p1 = t - pause_bars, t - 1
        imp = c[p0 - 1] - c[p0 - 1 - impulse_bars]
        hi_p, lo_p = h[p0:p1 + 1].max(), lo[p0:p1 + 1].min()
        if abs(imp) < 3 * A[p0 - 1] or (hi_p - lo_p) > 0.5 * abs(imp):
            continue
        if imp > 0 and c[t] > hi_p and out[t - 1] != 1:
            out[t] = 1
        elif imp < 0 and c[t] < lo_p and out[t - 1] != -1:
            out[t] = -1
    return out
