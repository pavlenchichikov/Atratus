"""Trend systems judged by money, not by hit rate.

A trend system is right on fewer than half of its trades and earns because the winners are
larger; a hit-rate test cannot see that. Found 10-13 on 818 clean assets: long/short
Donchian 55/20 beats buy and hold in Russian stocks and exotic FX, long-only trend filters
keep the buy-and-hold Sharpe with half the drawdown. All systems use the close only.

Sizing: 10% a year of volatility per asset (EWM 60 of daily returns, known at the bar),
fixed when the position opens; the position decided on close t earns the return of t+1;
cost is half a round trip on every unit of size opened or closed."""
import math

import numpy as np
import pandas as pd

from core.ta import indicators as ind

TARGET_VOL = 0.10
MAX_SIZE = 4.0
WARM_UP = 252          # bars before every system's window is full (12-month momentum)


def _stateful(c, enter_long, exit_long, enter_short=None, exit_short=None):
    """Positions from entry/exit conditions; an exit is applied before a new entry."""
    false = pd.Series(False, index=c.index)
    el, xl = enter_long.fillna(False).to_numpy(), exit_long.fillna(False).to_numpy()
    es = (false if enter_short is None else enter_short).fillna(False).to_numpy()
    xs = (false if exit_short is None else exit_short).fillna(False).to_numpy()
    pos, out = 0, np.zeros(len(c))
    for t in range(len(c)):
        if pos > 0 and xl[t] or pos < 0 and xs[t]:
            pos = 0
        if el[t] and pos <= 0:
            pos = 1
        elif es[t] and pos >= 0:
            pos = -1
        out[t] = pos
    return pd.Series(out, index=c.index)


def _channels(c, n_in, n_out):
    return (c.rolling(n_in).max().shift(), c.rolling(n_in).min().shift(),
            c.rolling(n_out).max().shift(), c.rolling(n_out).min().shift())


def _donchian(c, n_in, n_out):
    hi_in, lo_in, hi_out, lo_out = _channels(c, n_in, n_out)
    return _stateful(c, c > hi_in, c < lo_out, c < lo_in, c > hi_out)


def _bb(c):
    mid, up, lo, _w = ind.bollinger(c, 20, 2.0)
    return _stateful(c, c > up, c < mid, c < lo, c > mid)


def _connors(c):
    s200, s5 = ind.sma(c, 200), ind.sma(c, 5)
    return _stateful(c, (c > s200) & (ind.rsi(c, 2) < 10), c > s5)


def _with_sma200(pos, c):
    up = c > ind.sma(c, 200)
    return pos.where(((pos > 0) & up) | ((pos < 0) & ~up), 0.0)


SYSTEMS = {
    "donchian_55_20": ("Donchian 55/20 breakout", lambda c: _donchian(c, 55, 20)),
    "donchian_20_10": ("Donchian 20/10 breakout", lambda c: _donchian(c, 20, 10)),
    "donchian_55_20_sma200": ("Donchian 55/20 with the 200-day trend",
                              lambda c: _with_sma200(_donchian(c, 55, 20), c)),
    "sma_50_200": ("SMA 50/200 trend", lambda c: np.sign(ind.sma(c, 50) - ind.sma(c, 200)).fillna(0)),
    "ema_20_100": ("EMA 20/100 trend", lambda c: np.sign(ind.ema(c, 20) - ind.ema(c, 100)).fillna(0)),
    "tsmom_12m": ("12-month momentum", lambda c: np.sign(c / c.shift(252) - 1).fillna(0)),
    "tsmom_3m": ("3-month momentum", lambda c: np.sign(c / c.shift(63) - 1).fillna(0)),
    "bb_20_2": ("Bollinger 20/2 breakout", _bb),
    "connors_rsi2": ("RSI(2) dip in an uptrend (long)", _connors),
}
FILTERS = {
    "filter_sma200": ("Long above SMA 200, else cash", lambda c: (c > ind.sma(c, 200)).astype(float)),
    "filter_tsmom_12m": ("Long while the year is up, else cash",
                         lambda c: (c > c.shift(252)).astype(float)),
    "filter_donchian_55_20": ("Long on Donchian 55/20, else cash",
                              lambda c: _donchian(c, 55, 20).clip(lower=0)),
}
ALL = SYSTEMS | FILTERS


def positions(close, name):
    c = close.astype(float)
    return ALL[name][1](c).astype(float)


def entries(pos):
    """+1/-1 on the bar a long/short opens or flips, else 0."""
    opened = pos.ne(pos.shift()) & pos.ne(0)
    return pos.where(opened, 0).astype(int)


def _size(c):
    vol = c.pct_change().ewm(span=60).std() * math.sqrt(252)
    return (TARGET_VOL / vol).clip(upper=MAX_SIZE)


def pnl(close, pos, cost):
    """Daily return of the system, net of `cost` (a round trip, as a fraction)."""
    c = close.astype(float)
    w = _size(c)
    opened = pos.ne(pos.shift()) | (w.notna() & w.shift().isna())
    held = (pos * w.where(opened).ffill()).fillna(0)
    turn = held.diff().abs().fillna(held.abs())
    return held.shift() * c.pct_change() - cost / 2 * turn.shift()


def bench(close):
    """Vol-targeted buy and hold, re-sized daily at no cost: the yardstick."""
    c = close.astype(float)
    return _size(c).fillna(0).shift() * c.pct_change()


def _sharpe(x):
    x = x.dropna()
    sd = x.std()
    return float(x.mean() / sd * math.sqrt(252)) if len(x) > 20 and sd > 0 else float("nan")


def _maxdd(x):
    eq = x.fillna(0).cumsum()
    return float((eq - eq.cummax()).min())


def pooled(pnls, benches, split=0.7):
    """Equal-weight portfolio of the assets given; Sharpe whole and per half (by date),
    the same for buy and hold, both max drawdowns, t of the daily difference at equal risk."""
    p = pd.DataFrame(pnls).sort_index().mean(axis=1)
    b = pd.DataFrame(benches).sort_index().mean(axis=1).reindex(p.index)
    keep = p.notna() & b.notna()
    p, b = p[keep], b[keep]
    cut = p.index[int(len(p) * split)] if len(p) else None
    # at the same risk: a system out of the market part of the time earns less in raw
    # return while earning more per unit of risk, and the risk is what is compared
    scale = b.std() / p.std() if len(p) > 20 and p.std() > 0 else 1.0
    d = p * scale - b
    t = float(d.mean() / d.std() * math.sqrt(len(d))) if len(d) > 20 and d.std() > 0 else 0.0
    halves = [(p.index < cut), (p.index >= cut)] if cut is not None else [keep, keep]
    return {"n_assets": len(pnls), "days": len(p),
            "sharpe": _sharpe(p), "bench": _sharpe(b),
            "sharpe0": _sharpe(p[halves[0]]), "sharpe1": _sharpe(p[halves[1]]),
            "bench0": _sharpe(b[halves[0]]), "bench1": _sharpe(b[halves[1]]),
            "maxdd": _maxdd(p), "bench_maxdd": _maxdd(b), "t": t}


def verdict(st, kind):
    """"edge": beats buy and hold, positive, in both halves, t > 0 (BH is applied by the
    caller on the p of t). "filter": keeps the Sharpe (within 0.1) in both halves with at
    most 70% of buy and hold's drawdown."""
    s0, s1, b0, b1 = st["sharpe0"], st["sharpe1"], st["bench0"], st["bench1"]
    if any(math.isnan(v) for v in (s0, s1, b0, b1)):
        return False
    if kind == "edge":
        return st["t"] > 0 and s0 > 0 and s1 > 0 and s0 > b0 and s1 > b1
    return s0 >= b0 - 0.1 and s1 >= b1 - 0.1 and st["maxdd"] >= 0.7 * st["bench_maxdd"]


def state(close, name):
    """{"side", "since", "exit"} on the last bar: the open position, the date it opened
    and the close that ends it (None when flat or not defined)."""
    c = close.astype(float)
    pos = positions(c, name)
    side = int(pos.iloc[-1]) if len(pos) else 0
    if not side:
        return {"side": 0, "since": None, "exit": None}
    start = pos.ne(pos.shift())
    since = str(pos.index[np.flatnonzero(start.to_numpy())[-1]].date())
    base = name.replace("filter_", "")
    if base.startswith("donchian_"):
        # tomorrow's channel includes today's close
        n_out = int(base.split("_")[2])
        ch = c.iloc[-n_out:]
        ex = float(ch.min() if side > 0 else ch.max())
        if base.endswith("_sma200"):
            s200 = float(ind.sma(c, 200).iloc[-1])
            ex = max(ex, s200) if side > 0 else min(ex, s200)
    elif base == "sma200":
        ex = float(ind.sma(c, 200).iloc[-1])
    elif base in ("sma_50_200", "ema_20_100"):
        ex = None           # ends on a cross of two averages, not at a price level
    elif base.startswith("tsmom_"):
        ex = float(c.iloc[-252 if base.endswith("12m") else -63])
    elif base == "bb_20_2":
        ex = float(ind.bollinger(c, 20, 2.0)[0].iloc[-1])
    elif base == "connors_rsi2":
        ex = float(ind.sma(c, 5).iloc[-1])
    else:
        ex = None
    return {"side": side, "since": since, "exit": ex}
