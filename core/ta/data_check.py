"""Data defects that would make any TA proof a look-ahead.

Found 2026-10-13: in market.db the daily rows of ETH, XRP, TON, DOGE, BNB and SOL
carried, on about 90% of Mondays from 2017 to 2025, the close of the NEXT Sunday
(a weekly bar written into the daily table). A "gap" on Tuesday then knew the
price five bars ahead, and gap_fill looked 95% right."""
import numpy as np
import pandas as pd

LEAK_LIMIT = 0.2      # share of Mondays above which an asset's history is not trusted


def monday_close_leak(df):
    """Share of Mondays whose close equals the close six days later, or 0.0."""
    close = df.rename(columns=str.lower)["close"]
    close.index = pd.to_datetime(close.index)
    mon = close[close.index.dayofweek == 0]
    if len(mon) < 20:
        return 0.0
    later = close.reindex(mon.index + pd.Timedelta(days=6)).to_numpy(dtype=float)
    have = ~np.isnan(later)
    if not have.any():
        return 0.0
    return float(np.mean(mon.to_numpy(dtype=float)[have] == later[have]))
