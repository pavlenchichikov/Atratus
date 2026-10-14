"""Hourly TA scan: which chart, candle and bar patterns are proven on 1-hour bars.

Reads intraday.db (bars_1h), tests every pattern pooled over all assets and per asset class
against random entries at the same local hour on a like bar (ta_scan's pattern test), and
writes ta_pattern_stats_1h and ta_scan_1h_meta into intraday.db. About 25 minutes on 5
processes. Update the bars first: python intraday_fetch.py --top-up

  python ta_scan_hourly.py --jobs 5
  python ta_scan_hourly.py --assets AAPL,SBER,BTC
"""
import argparse
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime

import ta_scan
from core.ta import hourly


def scan(db_path=None, assets=None, jobs=1, write=True):
    """write=False (a run over named assets) prints its verdicts and leaves the stored ones,
    which the web UI reads for every asset, alone."""
    from config import FULL_ASSET_MAP
    db_path = hourly._db(db_path)
    assets = list(assets or FULL_ASSET_MAP)
    work = [(db_path, a) for a in assets]
    trades = {}
    with ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext() as pool:
        for k, (asset, got) in enumerate(pool.map(hourly.asset_trades, work) if pool
                                         else map(hourly.asset_trades, work), 1):
            if got is not None:
                trades[asset] = got
            if k % ta_scan.PROGRESS_EVERY == 0 or k == len(work):
                print(f"[ta_scan] progress {k}/{len(work)}", flush=True)
    print(ta_scan.STAGE_VERDICTS, flush=True)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    rows = ta_scan.pattern_verdicts(trades, float(os.environ.get("GTRADE_TA_ALPHA", "0.05")), now,
                                    vol_first_half=True)
    out = {"assets": len(trades), "rows": len(rows),
           "proven": sum(r["proven"] for r in rows if r["kind"] != "sides")}
    if not write:
        for r in rows:
            if r["proven"] and r["kind"] != "sides":
                print(f"  {r['label'][:78]:78s} n {r['n']:6d} edge {r['edge']:+.3f} ({r['proven_by']})")
        return out
    cols = ta_scan.PATTERN_COLS
    with sqlite3.connect(db_path, timeout=120) as con:       # the bar update may hold the store
        through = con.execute("SELECT max(ts) FROM bars_1h").fetchone()[0]
        con.execute("BEGIN")
        con.execute(f"DROP TABLE IF EXISTS {hourly.STATS}")
        con.execute(f"CREATE TABLE {hourly.STATS} ({', '.join(cols)})")
        con.executemany(f"INSERT INTO {hourly.STATS} VALUES ({','.join('?' * len(cols))})",
                        [tuple(r.get(c) for c in cols) for r in rows])
        con.execute(f"DROP TABLE IF EXISTS {hourly.META}")
        con.execute(f"CREATE TABLE {hourly.META} (scanned_at, assets, bars_through)")
        con.execute(f"INSERT INTO {hourly.META} VALUES (?,?,?)", (now, len(trades), through))
        con.commit()
    return out


def summary(db_path=None):
    db_path = hourly._db(db_path)
    m = hourly.meta(db_path)
    if not m:
        print("No hourly scan yet: run python ta_scan_hourly.py")
        return
    print(f"Last hourly scan: {m['scanned_at']} UTC, {m['assets']} assets, bars through {m['bars_through']}")
    print("Proven patterns on hourly bars (R in hourly ATR over a random entry at the same hour on a like bar):")
    with sqlite3.connect(db_path) as con:
        for label, n, edge, how in con.execute(
                f"SELECT label, n, edge, proven_by FROM {hourly.STATS} WHERE proven=1 AND kind != 'sides' "
                "ORDER BY scope != 'ALL', scope, edge DESC"):
            print(f"  {label[:78]:78s} n {n:6d} edge {edge:+.3f} ({how})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("GTRADE_TA_JOBS", "1")))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if not args.summary:
        assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] or None
        print(scan(assets=assets, jobs=args.jobs, write=assets is None))
        print("[ta_scan] done", flush=True)       # the web UI's "finished": after the write
        if assets:
            print("A run over named assets is not stored: the stored proofs cover the whole universe.")
            return
    summary()


if __name__ == "__main__":
    main()
