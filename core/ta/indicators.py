"""Classical indicators on pandas Series. Causal: the value at t uses bars <= t.

Zero ranges (flat prices) give NaN, never inf, so a flat stretch produces no
events instead of spurious ones."""
import numpy as np
import pandas as pd


def _nz(s):
    """A denominator with zeros turned into NaN."""
    return s.where(s != 0)


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def wma(s, n):
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: float(x @ w) / w.sum(), raw=True)


def true_range(h, lo, c):
    pc = c.shift(1)
    return pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)


def atr(h, lo, c, n=14):
    return wilder(true_range(h, lo, c), n)


def rsi(c, n=14):
    d = c.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    out = 100 - 100 / (1 + up / _nz(dn))
    return out.where(dn != 0, 100.0).where(up.notna() & ((up + dn) != 0))


def dmi(h, lo, c, n=14):
    up, dn = h.diff(), -lo.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = _nz(wilder(true_range(h, lo, c), n))
    pdi = 100 * wilder(pdm, n) / tr
    mdi = 100 * wilder(mdm, n) / tr
    dx = 100 * (pdi - mdi).abs() / _nz(pdi + mdi)
    return pdi, mdi, wilder(dx, n)


def supertrend(h, lo, c, n=10, m=3.0):
    a = atr(h, lo, c, n).to_numpy()
    mid = ((h + lo) / 2).to_numpy()
    cl = c.to_numpy()
    out = np.full(len(cl), np.nan)
    fu = fd = np.nan
    d = 1
    for i in range(1, len(cl)):
        if np.isnan(a[i]):
            continue
        bu, bd = mid[i] - m * a[i], mid[i] + m * a[i]
        fu = bu if np.isnan(fu) or cl[i - 1] < fu else max(bu, fu)
        fd = bd if np.isnan(fd) or cl[i - 1] > fd else min(bd, fd)
        if d == 1 and cl[i] < fu:
            d = -1
        elif d == -1 and cl[i] > fd:
            d = 1
        out[i] = d
    return pd.Series(out, index=c.index)


def psar(h, lo, step=0.02, mx=0.2):
    hi_, lo_ = h.to_numpy(), lo.to_numpy()
    n = len(hi_)
    out = np.full(n, np.nan)
    if n < 3:
        return pd.Series(out, index=h.index)
    up, af, ep, sar = True, step, hi_[0], lo_[0]
    for i in range(2, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, lo_[i - 1], lo_[i - 2])
            if lo_[i] < sar:
                up, sar, ep, af = False, ep, lo_[i], step
            elif hi_[i] > ep:
                ep, af = hi_[i], min(af + step, mx)
        else:
            sar = max(sar, hi_[i - 1], hi_[i - 2])
            if hi_[i] > sar:
                up, sar, ep, af = True, ep, hi_[i], step
            elif lo_[i] < ep:
                ep, af = lo_[i], min(af + step, mx)
        out[i] = 1 if up else -1
    return pd.Series(out, index=h.index)


def aroon(h, lo, n=25):
    up = h.rolling(n + 1, min_periods=n + 1).apply(lambda x: float(np.argmax(x)), raw=True)
    dn = lo.rolling(n + 1, min_periods=n + 1).apply(lambda x: float(np.argmin(x)), raw=True)
    return up * 100.0 / n, dn * 100.0 / n


def vortex(h, lo, c, n=14):
    tr = _nz(true_range(h, lo, c).rolling(n, min_periods=n).sum())
    vip = (h - lo.shift(1)).abs().rolling(n, min_periods=n).sum() / tr
    vim = (lo - h.shift(1)).abs().rolling(n, min_periods=n).sum() / tr
    return vip, vim


def trix(c, n=15):
    e = ema(ema(ema(c, n), n), n)
    return 100 * (e / _nz(e.shift(1)) - 1)


def roc(c, n):
    return 100 * (c / _nz(c.shift(n)) - 1)


def kst(c):
    parts = ((10, 10, 1), (15, 10, 2), (20, 10, 3), (30, 15, 4))
    return sum(w * sma(roc(c, r), s) for r, s, w in parts)


def hma(c, n=20):
    return wma(2 * wma(c, n // 2) - wma(c, n), int(np.sqrt(n)))


def linreg_slope(c, n=20):
    idx = pd.Series(np.arange(len(c), dtype=float), index=c.index)
    sy = c.rolling(n, min_periods=n).sum()
    sxy = (c * idx).rolling(n, min_periods=n).sum()
    xm = idx - (n - 1) / 2.0
    return (sxy - xm * sy) / (n * (n * n - 1) / 12.0)


def heikin_ashi(o, h, lo, c):
    hc = ((o + h + lo + c) / 4).to_numpy()
    oo, cc = o.to_numpy(), c.to_numpy()
    ho = np.full(len(hc), np.nan)
    for i in range(len(hc)):
        if i == 0 or np.isnan(ho[i - 1]):
            ho[i] = (oo[i] + cc[i]) / 2
        else:
            ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return pd.Series(ho, index=c.index), pd.Series(hc, index=c.index)


def alligator(h, lo):
    mid = (h + lo) / 2
    return (wilder(mid, 13).shift(8), wilder(mid, 8).shift(5), wilder(mid, 5).shift(3))


def _mid(h, lo, n):
    return (h.rolling(n, min_periods=n).max() + lo.rolling(n, min_periods=n).min()) / 2


def ichimoku(h, lo, c):
    tenkan, kijun = _mid(h, lo, 9), _mid(h, lo, 26)
    return tenkan, kijun, ((tenkan + kijun) / 2).shift(26), _mid(h, lo, 52).shift(26)


def stoch(h, lo, c, n=14, d=3):
    ll, hh = lo.rolling(n, min_periods=n).min(), h.rolling(n, min_periods=n).max()
    k = sma(100 * (c - ll) / _nz(hh - ll), d)
    return k, sma(k, d)


def stoch_rsi(c, n=14, k=3, d=3):
    r = rsi(c, n)
    lo_, hi_ = r.rolling(n, min_periods=n).min(), r.rolling(n, min_periods=n).max()
    ks = sma(100 * (r - lo_) / _nz(hi_ - lo_), k)
    return ks, sma(ks, d)


def macd(c, f=12, s=26, g=9):
    line = ema(c, f) - ema(c, s)
    return line, ema(line, g)


def ppo(c, f=12, s=26, g=9):
    line = 100 * (ema(c, f) - ema(c, s)) / _nz(ema(c, s))
    return line, ema(line, g)


def cci(h, lo, c, n=20):
    tp = (h + lo + c) / 3
    md = tp.rolling(n, min_periods=n).apply(lambda x: float(np.abs(x - x.mean()).mean()), raw=True)
    return (tp - sma(tp, n)) / _nz(0.015 * md)


def williams_r(h, lo, c, n=14):
    hh, ll = h.rolling(n, min_periods=n).max(), lo.rolling(n, min_periods=n).min()
    return -100 * (hh - c) / _nz(hh - ll)


def momentum(c, n=10):
    return c - c.shift(n)


def awesome(h, lo):
    mid = (h + lo) / 2
    return sma(mid, 5) - sma(mid, 34)


def ultimate(h, lo, c):
    pc = c.shift(1)
    low_ = pd.concat([lo, pc], axis=1).min(axis=1)
    bp = c - low_
    tr = pd.concat([h, pc], axis=1).max(axis=1) - low_

    def avg(n):
        return bp.rolling(n, min_periods=n).sum() / _nz(tr.rolling(n, min_periods=n).sum())
    return 100 * (4 * avg(7) + 2 * avg(14) + avg(28)) / 7


def dpo(c, n=20):
    return c.shift(n // 2 + 1) - sma(c, n)


def fisher(h, lo, n=10):
    m = (h + lo) / 2
    hh, ll = m.rolling(n, min_periods=n).max(), m.rolling(n, min_periods=n).min()
    raw = ((m - ll) / _nz(hh - ll) - 0.5).to_numpy()
    v = f = 0.0
    out = np.full(len(raw), np.nan)
    for i, x in enumerate(raw):
        if np.isnan(x):
            continue
        v = float(np.clip(0.66 * x + 0.67 * v, -0.999, 0.999))
        f = 0.5 * np.log((1 + v) / (1 - v)) + 0.5 * f
        out[i] = f
    return pd.Series(out, index=h.index)


def elder(h, lo, c, n=13):
    e = ema(c, n)
    return e, h - e, lo - e


def bollinger(c, n=20, k=2.0):
    mid = sma(c, n)
    sd = c.rolling(n, min_periods=n).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return mid, up, lo, (up - lo) / _nz(mid)


def keltner(h, lo, c, n=20, m=2.0):
    mid = ema(c, n)
    a = atr(h, lo, c, 10)
    return mid, mid + m * a, mid - m * a


def chandelier(h, lo, c, n=22, m=3.0):
    a = atr(h, lo, c, n)
    long_stop = (h.rolling(n, min_periods=n).max() - m * a).to_numpy()
    short_stop = (lo.rolling(n, min_periods=n).min() + m * a).to_numpy()
    cl = c.to_numpy(dtype=float)
    out = np.full(len(cl), np.nan)
    d = np.nan
    for i in range(1, len(cl)):
        if np.isnan(long_stop[i - 1]) or np.isnan(short_stop[i - 1]):
            continue
        # a state machine: a long leaves only through the long stop, a short only
        # through the short stop; both can be crossed at once in a wide range
        if d == 1:
            if cl[i] < long_stop[i - 1]:
                d = -1
        elif d == -1:
            if cl[i] > short_stop[i - 1]:
                d = 1
        elif cl[i] > short_stop[i - 1]:
            d = 1
        elif cl[i] < long_stop[i - 1]:
            d = -1
        else:
            continue
        out[i] = d
    return pd.Series(out, index=c.index)


def obv(c, v):
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


def mfi(h, lo, c, v, n=14):
    tp = (h + lo + c) / 3
    flow = tp * v
    up = flow.where(tp > tp.shift(1), 0.0).rolling(n, min_periods=n).sum()
    dn = flow.where(tp < tp.shift(1), 0.0).rolling(n, min_periods=n).sum()
    out = 100 - 100 / (1 + up / _nz(dn))
    return out.where(dn != 0, 100.0).where(up.notna() & ((up + dn) != 0))


def _clv(h, lo, c):
    return (((c - lo) - (h - c)) / _nz(h - lo)).fillna(0.0)


def adl(h, lo, c, v):
    return (_clv(h, lo, c) * v).cumsum()


def cmf(h, lo, c, v, n=20):
    return (_clv(h, lo, c) * v).rolling(n, min_periods=n).sum() / _nz(v.rolling(n, min_periods=n).sum())


def chaikin_osc(h, lo, c, v):
    a = adl(h, lo, c, v)
    return ema(a, 3) - ema(a, 10)


def force_index(c, v, n=13):
    return ema(c.diff() * v, n)


def eom(h, lo, v, n=14):
    dm = ((h + lo) / 2).diff()
    box = (v / 1e6) / _nz(h - lo)
    return sma(dm / _nz(box), n)


def klinger(h, lo, c, v):
    vf = v * np.sign((h + lo + c).diff()).fillna(0)
    kvo = ema(vf, 34) - ema(vf, 55)
    return kvo, ema(kvo, 13)


def vwap(h, lo, c, v, n=20):
    tp = (h + lo + c) / 3
    return (tp * v).rolling(n, min_periods=n).sum() / _nz(v.rolling(n, min_periods=n).sum())
