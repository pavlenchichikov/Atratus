"""Splits the stored history never saw.

data_engine appends new bars only. When a stock splits, Yahoo rewrites its whole past in
the new units, but the bars already in market.db stay in the old ones: the day of the split
then reads as a crash or a jump that never happened. Found 2026-10-14: APH (2:1 on
2026-01-02) showed -48% in a day; MOEX T (TCSG, 1:10 in January 2026) showed -90%.

For a Yahoo asset the vendor's current history is the reference: where our close divided by
its close sits on one split ratio (2, 1/10, 3/2 ...) for every bar up to a date, those bars
are rescaled (prices / ratio, volume x ratio) in the daily, weekly and hourly tables. MOEX
publishes no adjusted history, so there a one-day move the size of a split is only reported.

    python repair_splits.py                 # report, all Yahoo assets (a few minutes)
    python repair_splits.py --apply         # rescale what the report lists
    python repair_splits.py --assets APH --apply
"""
import argparse
import os
import sqlite3
import time
from itertools import pairwise

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MARKET_DB = os.path.join(BASE, "market.db")
INTRADAY_DB = os.path.join(BASE, "intraday.db")
TOL = 0.015                  # a bar sits on a ratio when within 1.5% of it
MIN_SHARE = 0.9              # of the bars before the split date, this many must sit on it
MIN_BARS = 5
# uneven ratios worth naming (3:2, 5:4 ...); whole ones (2:1 .. 100:1, 1:2 .. 1:1000) are
# found by rounding
_UNEVEN = sorted({a / b for a in range(2, 6) for b in range(2, 6) if a != b})


def nice_ratio(r):
    """The split ratio r stands for, or None when it is not one (within TOL)."""
    if not r > 0 or abs(r - 1) <= TOL:
        return None
    cands = list(_UNEVEN)
    if 1.5 <= r <= 100.5:
        cands.append(float(round(r)))
    if 1 / 1000.5 <= r <= 1 / 1.5:
        cands.append(1 / round(1 / r))
    best = min(cands, key=lambda f: abs(r / f - 1))
    return best if abs(r / best - 1) <= TOL else None


def split_plan(dates, stored, vendor):
    """[(last date before the split, ratio)] that turn `stored` into `vendor`, newest
    split first; dates ascending, the three of equal length. Each step divides every stored
    close up to its date by its ratio, so two splits read as two steps."""
    dates = list(dates)
    s = np.asarray(stored, dtype=float).copy()
    v = np.asarray(vendor, dtype=float)
    plan = []
    for _ in range(10):
        r = s / v
        ok = np.isfinite(r) & (v > 0)
        cand = [i for i in range(len(r)) if ok[i] and nice_ratio(r[i]) is not None]
        if not cand:
            break
        cut = cand[-1]
        f = nice_ratio(r[cut])
        upto = [i for i in range(cut + 1) if ok[i]]
        # a bar before an older split sits on f times that split's ratio: it counts too
        # (but a bar already equal to the vendor's never does: that is a scattered bad bar
        # at `cut`, not a split)
        on = sum(1 for i in upto if abs(r[i] / f - 1) <= TOL
                 or (abs(r[i] - 1) > TOL and nice_ratio(r[i] / f) is not None))
        if len(upto) < MIN_BARS or on / len(upto) < MIN_SHARE:
            break               # scattered bad bars, not a split: leave them to the other repairs
        plan.append((dates[cut], f))
        s[:cut + 1] = s[:cut + 1] / f
    return plan


def _table(asset):
    from core.track_record import _table_name
    return _table_name(asset)


def apply_split(asset, cutoff, ratio, market_db=MARKET_DB, intraday_db=INTRADAY_DB):
    """Rescale every bar of `asset` up to `cutoff` (a date, inclusive) by `ratio`: prices /
    ratio, volume x ratio, in the daily and weekly tables and the hourly store. Returns the
    rows changed per table."""
    t = _table(asset)
    out = {}
    with sqlite3.connect(market_db) as con:
        for table, upto in ((t, cutoff), (t + "_weekly", cutoff)):
            cols = {r[1].lower(): r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
            if not cols:
                continue
            sets = [f'"{cols[c]}" = "{cols[c]}" / ?' for c in ("open", "high", "low", "close") if c in cols]
            args = [ratio] * len(sets)
            if "volume" in cols:
                sets.append(f'"{cols["volume"]}" = "{cols["volume"]}" * ?')
                args.append(ratio)
            # weekly bars are stamped with the week's Monday: a week that holds the split
            # day is mixed either way; it is rescaled with the weeks before it
            cur = con.execute(f'UPDATE "{table}" SET {", ".join(sets)} WHERE substr(Date, 1, 10) <= ?',
                              (*args, upto))
            out[table] = cur.rowcount
    if os.path.exists(intraday_db):
        with sqlite3.connect(intraday_db) as con:
            try:
                cur = con.execute("UPDATE bars_1h SET open = open / ?, high = high / ?, low = low / ?, "
                                  "close = close / ?, volume = volume * ? WHERE asset = ? AND substr(ts, 1, 10) <= ?",
                                  (ratio, ratio, ratio, ratio, ratio, asset, cutoff))
                out["bars_1h"] = cur.rowcount
            except sqlite3.OperationalError:
                pass
    return out


def vendor_closes(asset, days=15 * 365):
    """{date: close} of Yahoo's current (split-adjusted) daily history, or {}."""
    import data_engine as de
    from config import FULL_ASSET_MAP
    sym = FULL_ASSET_MAP.get(asset, asset)
    now = int(time.time())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1d"
           f"&period1={now - days * 86400}&period2={now}")
    try:
        res = de.net.http_get(url, route="auto").json()["chart"]["result"][0]
    except Exception:
        return {}
    import datetime as dt
    ts, close = res.get("timestamp") or [], res["indicators"]["quote"][0].get("close") or []
    return {dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d"): c for t, c in zip(ts, close) if c}


def yahoo_assets():
    import data_engine as de
    from config import FULL_ASSET_MAP
    skip = set(getattr(de, "MOEX_TARGETS", {}) or ()) | set(getattr(de, "BINANCE_ASSETS", ()) or ())
    return [a for a in FULL_ASSET_MAP if a not in skip]


def scan(assets=None, market_db=MARKET_DB, fetch=vendor_closes):
    """{asset: plan} for every asset whose stored closes differ from the vendor's by a
    split ratio."""
    plans = {}
    with sqlite3.connect(f"file:{market_db}?mode=ro", uri=True) as con:
        for a in assets or yahoo_assets():
            try:
                rows = con.execute(f'SELECT substr(Date, 1, 10), close FROM "{_table(a)}" ORDER BY Date').fetchall()
            except sqlite3.OperationalError:
                continue
            ven = fetch(a)
            common = [(d, c, ven[d]) for d, c in rows if c and d in ven]
            if len(common) < MIN_BARS:
                continue
            plan = split_plan([x[0] for x in common], [x[1] for x in common], [x[2] for x in common])
            if plan:
                plans[a] = plan
    return plans


def moex_jumps(market_db=MARKET_DB, since_days=30):
    """[(asset, date, ratio)]: a MOEX bar of the last `since_days` that moved by a split-sized
    ratio (x/5 or more) from the one before. MOEX gives no adjusted history: reported only."""
    import datetime as dt

    import data_engine as de
    since = (dt.date.today() - dt.timedelta(days=since_days)).isoformat()
    out = []
    with sqlite3.connect(f"file:{market_db}?mode=ro", uri=True) as con:
        for a in getattr(de, "MOEX_TARGETS", {}) or ():
            try:
                rows = con.execute(f'SELECT substr(Date, 1, 10), close FROM "{_table(a)}" '
                                   'WHERE Date >= date(?, "-10 days") ORDER BY Date', (since,)).fetchall()
            except sqlite3.OperationalError:
                continue
            for (d0, c0), (d1, c1) in pairwise(rows):
                if d1 >= since and c0 and c1 and (c0 / c1 >= 5 or c1 / c0 >= 5):
                    out.append((a, d1, round(c0 / c1, 3)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] or None
    plans = scan(assets)
    for a, plan in plans.items():
        for cutoff, ratio in plan:
            print(f"{a:12s} bars up to {cutoff} are {ratio:g}x the vendor's" + ("" if args.apply else "  (report only)"))
            if args.apply:
                print("             rescaled:", apply_split(a, cutoff, ratio))
    for a, d, r in moex_jumps():
        print(f"{a:12s} MOEX {d}: close moved {r:g}x in a day - a split? MOEX has no adjusted history, check by hand")
    if not plans:
        print("no stored history differs from the vendor's by a split")


if __name__ == "__main__":
    main()
