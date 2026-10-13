"""Data defects that would make any TA proof a look-ahead.

Found 2026-10-13: in market.db the daily rows of ETH, XRP, TON, DOGE, BNB and SOL
carried, on about 90% of Mondays from 2017 to 2025, the close of the NEXT Sunday
(a weekly bar written into the daily table). A "gap" on Tuesday then knew the
price five bars ahead, and gap_fill looked 95% right.

Found again the same day on stocks: PLTR and COIN carried on ~89% of Mondays the close of
that week's FRIDAY (no Sunday bar to compare with), with 5x volume and the week's range.
Their "proven" rsi_2 and gap_fill were this leak. Such bars revert the next day, so the
lag-1 autocorrelation of returns (-0.32 against -0.02 for AAPL) flags them too."""
import numpy as np
import pandas as pd

LEAK_LIMIT = 0.2      # share of Mondays above which an asset's history is not trusted
REVERT_LIMIT = -0.25  # lag-1 autocorrelation of returns below which bars are broken (VIX: -0.13)
JUMP = 3.0            # a one-day close move of x3 or /3 is broken data or a redenomination
FLAT_LIMIT = 0.25     # share of close-only bars (high == low) a usable stretch may have: ALUMINIUM
                      # has 85%, PALLADIUM 74%; SILVER (6-20%) and COFFEE (~15%) stay usable
FLAT_WINDOW = 250
MIN_BARS = 260


def monday_close_leak(df):
    """Share of Mondays whose close equals the close of that week's Friday (four days
    later) or the next Sunday (six days later), the larger of the two, or 0.0."""
    close = df.rename(columns=str.lower)["close"]
    close.index = pd.to_datetime(close.index)
    mon = close[close.index.dayofweek == 0]
    if len(mon) < 20:
        return 0.0
    out = 0.0
    for lag in (4, 6):
        later = close.reindex(mon.index + pd.Timedelta(days=lag)).to_numpy(dtype=float)
        have = ~np.isnan(later)
        if have.sum() >= 20:
            out = max(out, float(np.mean(mon.to_numpy(dtype=float)[have] == later[have])))
    return out


def reverting_bars(df):
    """Lag-1 autocorrelation of daily log returns (0.0 when it cannot be measured)."""
    c = df.rename(columns=str.lower)["close"].astype(float)
    r = np.log(c[c > 0]).diff().dropna()
    if len(r) > 30:
        # one bad print and its return give -0.5 on their own: winsorize, then measure
        r = r.clip(r.quantile(0.005), r.quantile(0.995))
    v = r.autocorr() if len(r) > 30 else 0.0
    return 0.0 if np.isnan(v) else float(v)


def clean_parts(df):
    """(bars after the last x3 jump or None, first bar of the stretch with a high/low range
    in them, status). status: "ok", "rangeless" (no usable range: close-only use),
    "short" or "corrupt" (leak, reverting bars). The jump cut comes first, so one bad
    print is cut away instead of condemning the asset."""
    d = df.rename(columns=str.lower)
    c = d["close"].astype(float)
    ratio = c / c.shift()
    jumps = np.flatnonzero(((ratio > JUMP) | (ratio < 1 / JUMP)).to_numpy())
    if len(jumps):
        df = df.iloc[jumps[-1]:]
        d = d.iloc[jumps[-1]:]
    if monday_close_leak(df) > LEAK_LIMIT or reverting_bars(df) < REVERT_LIMIT:
        return None, 0, "corrupt"
    if len(df) < MIN_BARS:
        return None, 0, "short"
    flat = (d["high"] == d["low"]).astype(float).rolling(FLAT_WINDOW, min_periods=1).mean()
    bad = np.flatnonzero((flat > FLAT_LIMIT).to_numpy())
    if not len(bad):
        return df, 0, "ok"
    # start after the last close-only bar of the last window that had too many of them
    flat_bars = np.flatnonzero((d["high"] == d["low"]).to_numpy())
    start = int(flat_bars[flat_bars <= bad[-1]].max()) + 1
    if len(df) - start < MIN_BARS:
        return df, len(df), "rangeless"
    return df, start, "ok"


def clean_history(df):
    """(usable bars or None, status): the ranged stretch, or every bar when rangeless."""
    full, start, status = clean_parts(df)
    if full is None:
        return None, status
    return (full if status == "rangeless" else full.iloc[start:]), status
