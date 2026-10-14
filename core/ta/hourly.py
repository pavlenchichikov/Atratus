"""TA on 1-hour bars (intraday.db): load an asset's bars, its pattern trades for the pooled
test, and its verdicts from the last hourly scan."""
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

MIN_BARS = 500
# placebo bars a breakout needs at its hour on a like bar. The daily 50 dropped up to 45%
# of a 2-year history's breakouts (GOLD, 10-14), all in thin hours; the 20 placebo draws
# are well served by 20 bars
MIN_POOL = 20
STATS, META = "ta_pattern_stats_1h", "ta_scan_1h_meta"


def _db(db_path):
    import intraday_fetch
    return db_path or intraday_fetch.DB_PATH


def _is_moex(asset):
    import intraday_fetch
    return intraday_fetch.source_for(asset) == "moex"


def _rows(asset, path, tail):
    if not os.path.exists(path):
        return []
    with closing(sqlite3.connect(path)) as con:
        try:
            if tail:        # the newest bars only: the web UI searches a few hundred
                got = con.execute("SELECT ts, open, high, low, close, volume FROM bars_1h WHERE asset=? "
                                  "ORDER BY ts DESC LIMIT ?", (asset, tail)).fetchall()[::-1]
            else:
                got = con.execute("SELECT ts, open, high, low, close, volume FROM bars_1h WHERE asset=? "
                                  "ORDER BY ts", (asset,)).fetchall()
        except sqlite3.OperationalError as e:
            if "no such table" not in str(e):
                raise       # a locked store is an error, not an asset without bars
            return []
    return got


def load(asset, db_path=None, tail=None):
    """(OHLCV frame on a UTC index, local hour per bar), or (None, None). History before
    the last 3x price jump (a split the vendor did not adjust) is dropped, and so are the
    weekend sessions of MOEX assets: thin, and the owner does not trade them."""
    import intraday_fetch
    rows = _rows(asset, _db(db_path), tail)
    if not rows:
        return None, None
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), utc=True)
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    df = df[df["close"] > 0].astype(float)
    ratio = (df["close"] / df["close"].shift()).to_numpy()
    jumps = np.flatnonzero((ratio > 3) | (ratio < 1 / 3))
    if len(jumps):
        df = df.iloc[jumps[-1]:]
    tz = intraday_fetch.load_tz(asset, _db(db_path))
    local = df.index.tz_convert(tz) if tz else df.index
    if _is_moex(asset):
        keep = np.asarray(local.dayofweek < 5)
        df, local = df[keep], local[keep]
    if df.empty:
        return None, None
    return df[["open", "high", "low", "close", "volume"]], np.asarray(local.hour)


def geometry(d):
    """Chart shapes, candle and bar patterns, and every candle taken the other way
    ("cdl_fade_<base>": on hourly bars several of them hold up as signals of their own)."""
    from core.ta import evaluate as ev
    from core.ta import patterns
    from core.ta import signals as signals_mod
    from core.ta.signals_bars import BAR_BASES
    geo = []
    patterns.swing_shapes(d, geometry=geo)
    for base in BAR_BASES:
        e = signals_mod.SIGNALS[base].fn(d).fillna(0).to_numpy().astype(int)
        geo += ev.bar_geometry(d, e, f"cdl_{base}")
        geo += ev.bar_geometry(d, -e, f"cdl_fade_{base}")
    return geo


def asset_trades(args):
    """(asset, pattern trades with the asset appended) for the pooled test; the placebo
    comes from the same local hour on a like bar. Never raises: one broken asset must not
    stop the scan."""
    db_path, asset = args
    try:
        from core.ta import evaluate as ev
        d, hour = load(asset, db_path)
        if d is None or len(d) < MIN_BARS or float((d["high"] > d["low"]).mean()) <= 0.75:
            return asset, None
        return asset, [(*t, asset) for t in ev.pattern_trades(d, geometry(d), match=hour, min_pool=MIN_POOL)]
    except Exception as e:
        import sys
        print(f"[ta_scan] {asset} skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return asset, None


def proofs(cls, db_path=None):
    """{signal: (scope, pooled edge)} proven for an asset of class `cls` in the last hourly
    scan: the ALL verdict where ALL proves the signal, else its class's."""
    path = _db(db_path)
    if not os.path.exists(path):
        return {}
    with closing(sqlite3.connect(path)) as con:
        try:
            rows = con.execute(f"SELECT scope, signal, edge FROM {STATS} WHERE proven=1 AND kind != 'sides' "
                               "AND scope IN ('ALL', ?)", (cls,)).fetchall()
        except sqlite3.Error:
            return {}
    out = {}
    for scope, sig, edge in sorted(rows, key=lambda r: r[0] == "ALL"):      # ALL last: it wins
        out[sig] = (scope, edge)
    return out


def meta(db_path=None):
    """{scanned_at, assets, bars_through} of the last hourly scan, or {}."""
    path = _db(db_path)
    if not os.path.exists(path):
        return {}
    with closing(sqlite3.connect(path)) as con:
        try:
            row = con.execute(f"SELECT scanned_at, assets, bars_through FROM {META}").fetchone()
        except sqlite3.Error:
            return {}
    return dict(zip(("scanned_at", "assets", "bars_through"), row)) if row else {}
