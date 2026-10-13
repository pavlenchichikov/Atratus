"""Score every TA signal and level kind on every asset and store the verdicts.

Heavy (minutes over the universe), so it runs by hand or from the scheduler,
never inside a web request. Each run replaces both tables in one transaction.

  python ta_scan.py                  # whole universe
  python ta_scan.py --assets SBER,BTC
  python ta_scan.py --jobs 6         # processes
  python ta_scan.py --summary        # read the last scan, change nothing
"""
import argparse
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import pandas as pd

from core.ta import evaluate as ev
from core.ta import levels as levels_mod
from core.ta import signals as signals_mod

SIG_COLS = ["asset", "signal", "family", "horizon", "n", "hits", "bar", "p", "q", "n0", "hits0",
            "drift0", "need0", "lower0", "pass0", "n1", "hits1", "drift1", "need1", "lower1",
            "pass1", "proven", "scanned_at"]
LVL_COLS = ["asset", "kind", "horizon", "n", "held", "placebo", "p", "q", "n0", "held0",
            "placebo0", "lower0", "pass0", "n1", "held1", "placebo1", "lower1", "pass1", "proven",
            "scanned_at"]


def _env(name, default):
    return os.getenv(name) or default


def _load(con, asset):
    from core.track_record import _table_name
    try:
        df = pd.read_sql(f'SELECT * FROM "{_table_name(asset)}" ORDER BY Date', con)
    except Exception:
        return None
    if df.empty:
        return None
    df.index = pd.to_datetime(df["Date"]).dt.normalize()
    return df[~df.index.duplicated(keep="last")]


def _load_with_bench(con, asset):
    """The asset's bars with its index's close in `bench`, when it has an index."""
    from core.ta.bench import benchmark_of, with_bench
    df = _load(con, asset)
    b = benchmark_of(asset)
    if df is None or not b:
        return df
    bdf = _load(con, b)
    from core.ta.data_check import LEAK_LIMIT, monday_close_leak
    if bdf is None or monday_close_leak(bdf) > LEAK_LIMIT:
        return df
    return with_bench(df, bdf)


def _asset_rows(args):
    """One asset's rows; a broken asset is reported and skipped, never the whole scan."""
    try:
        return _asset_rows_unsafe(args)
    except Exception as e:
        import sys
        print(f"[ta_scan] {args[1]} skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return [], [], "error"


def _asset_rows_unsafe(args):
    db_path, asset, horizons, forex = args
    from core.recommendation import round_trip_cost
    with sqlite3.connect(db_path) as con:
        df = _load_with_bench(con, asset)
    if df is None or len(df) < 260:
        return [], [], "short"
    from core.ta.data_check import LEAK_LIMIT, monday_close_leak
    leak = monday_close_leak(df)
    if leak > LEAK_LIMIT:
        import sys
        print(f"[ta_scan] {asset} refused: {leak:.0%} of Monday closes equal the next Sunday's "
              f"close (look-ahead in the stored bars)", file=sys.stderr, flush=True)
        return [], [], "corrupt"
    d = signals_mod.prepare(df)
    has_volume = float((d["volume"] > 0).mean()) >= 0.9
    cost = round_trip_cost(asset, forex)
    split = float(_env("GTRADE_TA_SPLIT", "0.7"))
    min_n = int(_env("GTRADE_TA_MIN_N", "30"))
    table = signals_mod.signal_table(d, has_volume)
    close = d["close"].to_numpy(dtype=float)
    sig_rows, lvl_rows = [], []
    from core.ta.signals_stats import CALENDAR
    for name in table:
        fam = signals_mod.SIGNALS[name].family
        for h in ([1] if name in CALENDAR else horizons):
            s = ev.signal_stats(close, table[name].to_numpy(), h, cost, split, min_n)
            sig_rows.append({"asset": asset, "signal": name, "family": fam, "horizon": h, **s})
    lv = levels_mod.level_table(d, has_volume)
    arrays = ev.level_arrays(d)
    rates = {h: ev.placebo_rates(*arrays, h, 0, len(d)) for h in horizons}
    for kind, per_bar in lv.items():
        for h in horizons:
            s = ev.level_stats(d, per_bar, h, split, min_n, arrays=arrays, rates=rates[h])
            lvl_rows.append({"asset": asset, "kind": kind, "horizon": h, **s})
    return sig_rows, lvl_rows, "ok"


def scan(db_path=None, assets=None, horizons=None, jobs=1, holds=None):
    from config import FULL_ASSET_MAP
    from core.track_record import DB_PATH
    from policy_status import forex_assets
    db_path = db_path or DB_PATH
    assets = list(assets or FULL_ASSET_MAP)
    base = horizons or [int(x) for x in _env("GTRADE_TA_HORIZONS", "1,5,20").split(",")]
    if holds is None:
        from core.recommendation import build_tickets
        holds = {a: t["hold"] for a, t in build_tickets(db_path, levels_fn=lambda *a: {}).items()}
    forex = forex_assets()
    work = [(db_path, a, sorted(set(base) | ({holds[a]} if a in holds else set())), forex)
            for a in assets]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_asset_rows, work))
    else:
        results = [_asset_rows(w) for w in work]
    sig = [r for s, _lv, _st in results for r in s]
    lvl = [r for _s, lv, _st in results for r in lv]
    skipped = sum(1 for *_x, st in results if st != "ok")
    corrupt = [w[1] for w, (*_x, st) in zip(work, results) if st == "corrupt"]
    alpha = float(_env("GTRADE_TA_ALPHA", "0.05"))
    q = ev.bh([r["p"] for r in sig] + [r["p"] for r in lvl], alpha)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    for r, qq in zip(sig + lvl, q):
        r["q"] = qq
        r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))
        r["scanned_at"] = now
    with sqlite3.connect(db_path) as con:
        con.execute("BEGIN")
        for name, cols, rows in (("ta_signal_stats", SIG_COLS, sig), ("ta_level_stats", LVL_COLS, lvl)):
            con.execute(f"DROP TABLE IF EXISTS {name}")
            con.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
            con.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(cols))})",
                            [tuple(r.get(c) for c in cols) for r in rows])
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_sig_asset ON ta_signal_stats (asset)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_lvl_asset ON ta_level_stats (asset)")
        con.commit()
    proven = sum(r["proven"] for r in sig + lvl)
    return {"signals": len(sig), "levels": len(lvl), "proven": proven, "skipped": skipped,
            "corrupt": corrupt}


def summary(db_path=None):
    from core.track_record import DB_PATH
    with sqlite3.connect(db_path or DB_PATH) as con:
        try:
            rows = con.execute("SELECT signal, count(*), sum(proven) FROM ta_signal_stats "
                               "GROUP BY signal ORDER BY sum(proven) DESC, signal").fetchall()
            lv = con.execute("SELECT kind, count(*), sum(proven) FROM ta_level_stats "
                             "GROUP BY kind ORDER BY sum(proven) DESC, kind").fetchall()
            when = con.execute("SELECT max(scanned_at) FROM ta_signal_stats").fetchone()[0]
        except sqlite3.Error:
            print("No scan yet: run python ta_scan.py")
            return
    print(f"Last scan: {when}")
    print("signal                 tests  proven")
    for name, n, p in rows:
        print(f"{name:22s} {n:6d} {p or 0:7d}")
    print("level kind             tests  proven")
    for name, n, p in lv:
        print(f"{name:22s} {n:6d} {p or 0:7d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--jobs", type=int, default=int(_env("GTRADE_TA_JOBS", "1")))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
        return
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] or None
    print(scan(assets=assets, jobs=args.jobs))
    summary()


if __name__ == "__main__":
    main()
