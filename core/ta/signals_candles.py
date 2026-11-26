"""Candle patterns, defined by body and shadow proportions in units of ATR(14)."""
from core.ta import indicators as ind
from core.ta.events import first, sides
from core.ta.signals import register


def _geo(d):
    o, h, lo, c = d.open, d.high, d.low, d.close
    body = (c - o).abs()
    return {"o": o, "h": h, "l": lo, "c": c, "body": body, "rng": h - lo,
            "upper": h - o.where(o > c, c), "lower": o.where(o < c, c) - lo,
            "a": ind.atr(h, lo, c), "bull": c > o, "bear": c < o,
            "down": c.shift(1) < c.shift(6), "up": c.shift(1) > c.shift(6)}


def _p(s, k=1):
    return s.shift(k, fill_value=False) if s.dtype == bool else s.shift(k)


@register("engulfing", "candle", "Engulfing")
def _engulfing(d):
    g = _geo(d)
    big = g["body"] > _p(g["body"])
    bull = g["bull"] & _p(g["bear"]) & (g["o"] <= _p(g["c"])) & (g["c"] >= _p(g["o"])) & big
    bear = g["bear"] & _p(g["bull"]) & (g["o"] >= _p(g["c"])) & (g["c"] <= _p(g["o"])) & big
    return sides(first(bull & g["down"]), first(bear & g["up"]))


@register("harami", "candle", "Harami")
def _harami(d):
    g = _geo(d)
    inside = (g["o"].where(g["o"] > g["c"], g["c"]) < _p(g["o"].where(g["o"] > g["c"], g["c"]))) & \
             (g["o"].where(g["o"] < g["c"], g["c"]) > _p(g["o"].where(g["o"] < g["c"], g["c"])))
    big_prev = _p(g["body"]) > 0.6 * _p(g["a"])
    return sides(first(inside & big_prev & _p(g["bear"]) & g["bull"] & g["down"]),
                 first(inside & big_prev & _p(g["bull"]) & g["bear"] & g["up"]))


@register("hammer", "candle", "Hammer (long) / hanging man (short)")
def _hammer(d):
    g = _geo(d)
    shape = (g["body"] > 0) & (g["lower"] >= 2 * g["body"]) & (g["upper"] <= 0.5 * g["body"]) & \
            (g["rng"] > 0.5 * g["a"])
    return sides(first(shape & g["down"]), first(shape & g["up"]))


@register("shooting_star", "candle", "Inverted hammer (long) / shooting star (short)")
def _shooting_star(d):
    g = _geo(d)
    shape = (g["body"] > 0) & (g["upper"] >= 2 * g["body"]) & (g["lower"] <= 0.5 * g["body"]) & \
            (g["rng"] > 0.5 * g["a"])
    return sides(first(shape & g["down"]), first(shape & g["up"]))


@register("doji_extreme", "candle", "Doji at a 20-bar extreme")
def _doji_extreme(d):
    g = _geo(d)
    doji = (g["rng"] > 0) & (g["body"] <= 0.1 * g["rng"])
    at_low = g["l"] <= g["l"].rolling(20, min_periods=20).min()
    at_high = g["h"] >= g["h"].rolling(20, min_periods=20).max()
    return sides(first(doji & at_low), first(doji & at_high))


@register("star", "candle", "Morning (long) / evening (short) star")
def _star(d):
    g = _geo(d)
    big2 = _p(g["body"], 2) > 0.6 * _p(g["a"], 2)
    small1 = _p(g["body"]) < 0.3 * _p(g["a"])
    mid2 = (_p(g["o"], 2) + _p(g["c"], 2)) / 2
    return sides(first(big2 & _p(g["bear"], 2) & small1 & g["bull"] & (g["c"] > mid2)),
                 first(big2 & _p(g["bull"], 2) & small1 & g["bear"] & (g["c"] < mid2)))


@register("soldiers_crows", "candle", "Three white soldiers / three black crows")
def _soldiers_crows(d):
    g = _geo(d)
    strong = g["body"] > 0.5 * g["a"]
    up3 = g["bull"] & strong & (g["c"] > _p(g["c"]))
    dn3 = g["bear"] & strong & (g["c"] < _p(g["c"]))
    return sides(first(up3 & _p(up3) & _p(up3, 2)), first(dn3 & _p(dn3) & _p(dn3, 2)))


@register("piercing", "candle", "Piercing line (long) / dark cloud cover (short)")
def _piercing(d):
    g = _geo(d)
    mid1 = (_p(g["o"]) + _p(g["c"])) / 2
    big1 = _p(g["body"]) > 0.6 * _p(g["a"])
    bull = big1 & _p(g["bear"]) & (g["o"] < _p(g["c"])) & (g["c"] > mid1) & (g["c"] < _p(g["o"]))
    bear = big1 & _p(g["bull"]) & (g["o"] > _p(g["c"])) & (g["c"] < mid1) & (g["c"] > _p(g["o"]))
    return sides(first(bull & g["down"]), first(bear & g["up"]))


@register("tweezer", "candle", "Tweezer bottom (long) / top (short)")
def _tweezer(d):
    g = _geo(d)
    same_low = (g["l"] - _p(g["l"])).abs() <= 0.05 * g["a"]
    same_high = (g["h"] - _p(g["h"])).abs() <= 0.05 * g["a"]
    return sides(first(same_low & g["down"] & _p(g["bear"]) & g["bull"]),
                 first(same_high & g["up"] & _p(g["bull"]) & g["bear"]))


@register("marubozu", "candle", "Marubozu")
def _marubozu(d):
    g = _geo(d)
    shape = (g["rng"] > 0) & (g["body"] >= 0.95 * g["rng"]) & (g["body"] > g["a"])
    return sides(first(shape & g["bull"]), first(shape & g["bear"]))


@register("three_inside", "candle", "Three inside up / down")
def _three_inside(d):
    g = _geo(d)
    big2 = _p(g["body"], 2) > 0.6 * _p(g["a"], 2)
    inside1 = (_p(g["h"]) < _p(g["h"], 2)) & (_p(g["l"]) > _p(g["l"], 2))
    bull = big2 & _p(g["bear"], 2) & inside1 & _p(g["bull"]) & (g["c"] > _p(g["o"], 2))
    bear = big2 & _p(g["bull"], 2) & inside1 & _p(g["bear"]) & (g["c"] < _p(g["o"], 2))
    return sides(first(bull), first(bear))


@register("kicker", "candle", "Kicker")
def _kicker(d):
    g = _geo(d)
    strong = g["body"] > g["a"]
    return sides(first(_p(g["bear"]) & g["bull"] & strong & (g["o"] > _p(g["o"]))),
                 first(_p(g["bull"]) & g["bear"] & strong & (g["o"] < _p(g["o"]))))


@register("abandoned_baby", "candle", "Abandoned baby")
def _abandoned_baby(d):
    g = _geo(d)
    doji1 = (_p(g["rng"]) > 0) & (_p(g["body"]) <= 0.1 * _p(g["rng"]))
    bull = doji1 & (_p(g["h"]) < _p(g["l"], 2)) & (_p(g["h"]) < g["l"]) & g["bull"]
    bear = doji1 & (_p(g["l"]) > _p(g["h"], 2)) & (_p(g["l"]) > g["h"]) & g["bear"]
    return sides(first(bull), first(bear))


@register("three_methods", "candle", "Rising / falling three methods")
def _three_methods(d):
    g = _geo(d)
    big4 = _p(g["body"], 4) > g["a"]
    hi4, lo4 = _p(g["h"], 4), _p(g["l"], 4)
    held = (_p(g["h"], 1) < hi4) & (_p(g["h"], 2) < hi4) & (_p(g["h"], 3) < hi4) & \
           (_p(g["l"], 1) > lo4) & (_p(g["l"], 2) > lo4) & (_p(g["l"], 3) > lo4)
    bull = big4 & _p(g["bull"], 4) & held & g["bull"] & (g["c"] > _p(g["c"], 4))
    bear = big4 & _p(g["bear"], 4) & held & g["bear"] & (g["c"] < _p(g["c"], 4))
    return sides(first(bull), first(bear))


@register("outside_bar", "candle", "Outside bar with a strong body")
def _outside_bar(d):
    g = _geo(d)
    outside = (g["h"] > _p(g["h"])) & (g["l"] < _p(g["l"])) & (g["body"] > 0.5 * g["rng"])
    return sides(first(outside & g["bull"]), first(outside & g["bear"]))


@register("pin_bar", "candle", "Pin bar (tail rejection at extreme)")
def _pin_bar(d):
    g = _geo(d)
    valid = (g["rng"] > 0.8 * g["a"]) & (g["a"] > 0) & (g["body"] > 0)
    bull = (valid & (g["lower"] >= 2.5 * g["body"]) & (g["lower"] >= 0.65 * g["rng"])
            & (g["l"] <= g["l"].rolling(15, min_periods=15).min()) & g["down"])
    bear = (valid & (g["upper"] >= 2.5 * g["body"]) & (g["upper"] >= 0.65 * g["rng"])
            & (g["h"] >= g["h"].rolling(15, min_periods=15).max()) & g["up"])
    return sides(first(bull), first(bear))


@register("three_outside", "candle", "Three outside up / down")
def _three_outside(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (g["a"] > 0)
    eng_bull = (_p(g["bear"], 2) & _p(g["bull"], 1) & (_p(g["o"], 1) <= _p(g["c"], 2))
                & (_p(g["c"], 1) >= _p(g["o"], 2)) & (_p(g["body"], 1) > _p(g["body"], 2)) & _p(g["down"], 1))
    eng_bear = (_p(g["bull"], 2) & _p(g["bear"], 1) & (_p(g["o"], 1) >= _p(g["c"], 2))
                & (_p(g["c"], 1) <= _p(g["o"], 2)) & (_p(g["body"], 1) > _p(g["body"], 2)) & _p(g["up"], 1))
    return sides(first(valid & eng_bull & g["bull"] & (g["c"] > _p(g["h"], 1))),
                 first(valid & eng_bear & g["bear"] & (g["c"] < _p(g["l"], 1))))


@register("fakey", "candle", "Fakey (Hikkake inside-bar trap)")
def _fakey(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (g["a"] > 0)
    ib = (_p(g["h"], 2) < _p(g["h"], 3)) & (_p(g["l"], 2) > _p(g["l"], 3)) & (_p(g["rng"], 3) > 0.5 * _p(g["a"], 3))
    bull = valid & ib & (_p(g["l"], 1) < _p(g["l"], 2)) & (_p(g["h"], 1) <= _p(g["h"], 3)) & g["bull"] & (g["c"] > _p(g["h"], 2))
    bear = valid & ib & (_p(g["h"], 1) > _p(g["h"], 2)) & (_p(g["l"], 1) >= _p(g["l"], 3)) & g["bear"] & (g["c"] < _p(g["l"], 2))
    return sides(first(bull), first(bear))


@register("belt_hold", "candle", "Belt hold (opening marubozu reversal)")
def _belt_hold(d):
    g = _geo(d)
    strong = (g["rng"] > 0) & (g["a"] > 0) & (g["body"] > g["a"]) & (g["body"] >= 0.75 * g["rng"])
    bull = strong & ((g["o"] - g["l"]) <= 0.08 * g["rng"]) & g["bull"] & g["down"] & (g["l"] <= g["l"].rolling(10, min_periods=10).min())
    bear = strong & ((g["h"] - g["o"]) <= 0.08 * g["rng"]) & g["bear"] & g["up"] & (g["h"] >= g["h"].rolling(10, min_periods=10).max())
    return sides(first(bull), first(bear))


@register("tasuki_gap", "candle", "Tasuki gap continuation")
def _tasuki_gap(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (g["a"] > 0) & (_p(g["a"], 1) > 0)
    bull = (valid & _p(g["bull"], 2) & _p(g["bull"], 1)
            & ((_p(g["l"], 1) - _p(g["h"], 2)) >= 0.25 * _p(g["a"], 1))
            & g["bear"] & (g["o"] > _p(g["o"], 1)) & (g["o"] < _p(g["c"], 1))
            & (g["c"] < _p(g["o"], 1)) & (g["l"] > _p(g["h"], 2)))
    bear = (valid & _p(g["bear"], 2) & _p(g["bear"], 1)
            & ((_p(g["l"], 2) - _p(g["h"], 1)) >= 0.25 * _p(g["a"], 1))
            & g["bull"] & (g["o"] < _p(g["o"], 1)) & (g["o"] > _p(g["c"], 1))
            & (g["c"] > _p(g["o"], 1)) & (g["h"] < _p(g["l"], 2)))
    return sides(first(bull), first(bear))


@register("mat_hold", "candle", "Mat hold continuation")
def _mat_hold(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (g["a"] > 0) & (_p(g["a"], 4) > 0)
    big4 = _p(g["body"], 4) > 1.1 * _p(g["a"], 4)
    hi4, lo4 = _p(g["h"], 4), _p(g["l"], 4)
    rng4 = (hi4 - lo4).clip(lower=0.0)
    small_mid = ((_p(g["body"], 1) < 0.6 * g["a"])
                 & (_p(g["body"], 2) < 0.6 * g["a"])
                 & (_p(g["body"], 3) < 0.6 * g["a"]))
    held_bull = (small_mid
                 & (_p(g["l"], 1) > lo4 + 0.35 * rng4) & (_p(g["l"], 2) > lo4 + 0.35 * rng4) & (_p(g["l"], 3) > lo4 + 0.35 * rng4)
                 & (_p(g["h"], 1) <= hi4 + 0.5 * g["a"]) & (_p(g["h"], 2) <= hi4 + 0.5 * g["a"]) & (_p(g["h"], 3) <= hi4 + 0.5 * g["a"]))
    held_bear = (small_mid
                 & (_p(g["h"], 1) < hi4 - 0.35 * rng4) & (_p(g["h"], 2) < hi4 - 0.35 * rng4) & (_p(g["h"], 3) < hi4 - 0.35 * rng4)
                 & (_p(g["l"], 1) >= lo4 - 0.5 * g["a"]) & (_p(g["l"], 2) >= lo4 - 0.5 * g["a"]) & (_p(g["l"], 3) >= lo4 - 0.5 * g["a"]))
    hi_prev = g["h"].shift(1).rolling(4, min_periods=4).max()
    lo_prev = g["l"].shift(1).rolling(4, min_periods=4).min()
    return sides(first(valid & big4 & _p(g["bull"], 4) & held_bull & g["bull"] & (g["c"] > hi_prev)),
                 first(valid & big4 & _p(g["bear"], 4) & held_bear & g["bear"] & (g["c"] < lo_prev)))


@register("separating_lines", "candle", "Separating lines continuation")
def _separating_lines(d):
    g = _geo(d)
    base = (g["rng"] > 0) & (g["a"] > 0) & ((g["o"] - _p(g["o"])).abs() <= 0.08 * g["a"]) & (g["body"] > 0.9 * g["a"]) & (g["body"] >= 0.7 * g["rng"])
    return sides(first(base & g["up"] & _p(g["bear"]) & g["bull"]),
                 first(base & g["down"] & _p(g["bull"]) & g["bear"]))


@register("tri_star", "candle", "Tri-star doji reversal")
def _tri_star(d):
    g = _geo(d)
    doji = (g["a"] > 0) & (g["rng"] > 0.15 * g["a"]) & (g["body"] <= 0.12 * g["rng"])
    tri = doji & _p(doji, 1) & _p(doji, 2)
    bull = tri & (_p(g["l"], 1) <= g["l"].rolling(20, min_periods=20).min()) & (g["c"] > _p(g["c"], 1))
    bear = tri & (_p(g["h"], 1) >= g["h"].rolling(20, min_periods=20).max()) & (g["c"] < _p(g["c"], 1))
    return sides(first(bull), first(bear))


@register("railroad_tracks", "candle", "Railroad tracks reversal")
def _railroad_tracks(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (_p(g["rng"]) > 0) & (g["a"] > 0) & (_p(g["a"]) > 0)
    twin = (valid & (g["body"] > 0.9 * g["a"]) & (_p(g["body"]) > 0.9 * _p(g["a"]))
            & (g["body"] >= 0.68 * g["rng"]) & (_p(g["body"]) >= 0.68 * _p(g["rng"]))
            & ((g["body"] - _p(g["body"])).abs() <= 0.25 * g["body"]))
    low2 = g["l"].where(g["l"] < _p(g["l"]), _p(g["l"]))
    hi2 = g["h"].where(g["h"] > _p(g["h"]), _p(g["h"]))
    bull = twin & _p(g["bear"]) & g["bull"] & g["down"] & (low2 <= g["l"].rolling(15, min_periods=15).min())
    bear = twin & _p(g["bull"]) & g["bear"] & g["up"] & (hi2 >= g["h"].rolling(15, min_periods=15).max())
    return sides(first(bull), first(bear))


@register("id_nr4", "candle", "ID/NR4 contraction breakout")
def _id_nr4(d):
    g = _geo(d)
    valid = (g["rng"] > 0) & (g["a"] > 0)
    prev_ib = (_p(g["h"], 1) < _p(g["h"], 2)) & (_p(g["l"], 1) > _p(g["l"], 2)) & (_p(g["rng"], 1) > 0)
    prev_nr4 = _p(g["rng"], 1) <= g["rng"].rolling(4, min_periods=4).min().shift(1)
    bull = valid & prev_ib & prev_nr4 & (g["c"] > _p(g["h"], 2)) & (_p(g["c"], 1) <= _p(g["h"], 2))
    bear = valid & prev_ib & prev_nr4 & (g["c"] < _p(g["l"], 2)) & (_p(g["c"], 1) >= _p(g["l"], 2))
    return sides(first(bull), first(bear))


@register("fvg_impulse", "candle", "Fair Value Gap (FVG) displacement")
def _fvg_impulse(d):
    g = _geo(d)
    base = (g["rng"] > 0) & (_p(g["rng"], 2) > 0) & (g["a"] > 0) & (_p(g["body"], 1) > 0.9 * _p(g["a"], 1))
    bull = base & _p(g["bull"], 1) & ((g["l"] - _p(g["h"], 2)) >= 0.35 * g["a"]) & g["bull"]
    bear = base & _p(g["bear"], 1) & ((_p(g["l"], 2) - g["h"]) >= 0.35 * g["a"]) & g["bear"]
    return sides(first(bull), first(bear))


@register("turtle_sweep", "candle", "Turtle-soup 20-bar liquidity sweep")
def _turtle_sweep(d):
    g = _geo(d)
    valid = (g["rng"] > 0.6 * g["a"]) & (g["a"] > 0)
    hh20 = g["h"].rolling(20, min_periods=20).max().shift(1)
    ll20 = g["l"].rolling(20, min_periods=20).min().shift(1)
    bull = valid & (g["l"] < ll20 - 0.15 * g["a"]) & (g["l"] > ll20 - 1.5 * g["a"]) & (g["c"] > ll20) & ((g["c"] - g["l"]) >= 0.65 * g["rng"])
    bear = valid & (g["h"] > hh20 + 0.15 * g["a"]) & (g["h"] < hh20 + 1.5 * g["a"]) & (g["c"] < hh20) & ((g["h"] - g["c"]) >= 0.65 * g["rng"])
    return sides(first(bull), first(bear))
