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

import numpy as np
import pandas as pd

from core.ta import evaluate as ev
from core.ta import levels as levels_mod
from core.ta import signals as signals_mod

SIG_COLS = ["asset", "signal", "family", "horizon", "n", "hits", "bar", "p", "q", "n0", "hits0",
            "drift0", "need0", "lower0", "pass0", "n1", "hits1", "drift1", "need1", "lower1",
            "pass1", "proven", "scope", "evidence", "scanned_at"]
TREND_COLS = ["scope", "system", "kind", "label", "n_assets", "days", "sharpe", "sharpe0", "sharpe1",
              "bench", "bench0", "bench1", "maxdd", "bench_maxdd", "sharpe_low_cost", "t", "p", "q",
              "proven", "scanned_at"]
PATTERN_COLS = ["signal", "label", "n", "edge", "edge0", "edge1", "hit", "placebo_hit", "t", "p",
                "q", "proven", "scanned_at"]
LOW_COST = 0.001       # the trend table also states a 0.1% round trip; the verdict uses ours
MIN_CLASS = 5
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


def _pooled_names():
    from core.ta.signals_patterns import WITH_TREND
    return {f"{n}_trend_{t}" for n in WITH_TREND for t in ("long", "short")}


POOLED = _pooled_names()      # pattern-with-trend signals, judged over all assets


def _asset_rows(args):
    """One asset's rows; a broken asset is reported and skipped, never the whole scan."""
    try:
        return _asset_rows_unsafe(args)
    except Exception as e:
        import sys
        print(f"[ta_scan] {args[1]} skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return [], [], "error", None


def _pooled_inputs(d, geometry, ranged=None):
    """What the pooled judgements need from one asset: each trend system's gross daily
    return and turnover (float32) beside buy and hold, and its pattern-with-trend trades."""
    from core.ta import trend
    c = d["close"].astype(float)
    cols = {"bench": trend.bench(c)}
    for name in trend.ALL:
        pos = trend.positions(c, name)
        g = trend.pnl(c, pos, 0.0)
        cols[name + "|g"] = g
        cols[name + "|t"] = g - trend.pnl(c, pos, 2.0)     # cost 2 charges exactly the turnover
    frame = pd.DataFrame(cols).astype("float32")
    frame.iloc[:trend.WARM_UP] = np.nan     # the systems are flat while their windows fill
    trades = ev.pattern_trades(ranged if ranged is not None else d, geometry) if geometry is not None else []
    return {"trend": frame, "patterns": trades}


def _asset_rows_unsafe(args):
    db_path, asset, horizons, forex = args
    from core.recommendation import round_trip_cost
    with sqlite3.connect(db_path) as con:
        df = _load_with_bench(con, asset)
    if df is None or len(df) < 260:
        return [], [], "short", None
    from core.ta.data_check import clean_parts
    full, start, status = clean_parts(df)
    if status in ("corrupt", "short"):
        if status == "corrupt":
            import sys
            print(f"[ta_scan] {asset} refused: Monday bars carry a later close, or bars revert "
                  f"the next day (broken history)", file=sys.stderr, flush=True)
        return [], [], status, None
    d_full = signals_mod.prepare(full)       # close-only use: everything after a bad jump
    d = d_full.iloc[start:]                  # high/low use: the stretch with real ranges
    cost = round_trip_cost(asset, forex)
    split = float(_env("GTRADE_TA_SPLIT", "0.7"))
    min_n = int(_env("GTRADE_TA_MIN_N", "30"))
    close = d["close"].to_numpy(dtype=float)
    if status == "rangeless":
        # no high/low range: nothing range-based is honest; the close-only trend systems are
        names = [n for n, s_ in signals_mod.SIGNALS.items() if s_.family == "system"]
        d = d_full
        close = d["close"].to_numpy(dtype=float)
        table = pd.DataFrame({n: signals_mod.SIGNALS[n].fn(d) for n in names}, index=d.index)
        geometry = None
    else:
        has_volume = float((d["volume"] > 0).mean()) >= 0.9
        table = signals_mod.signal_table(d, has_volume)
        from core.ta import patterns as patterns_mod
        geometry = []
        patterns_mod.swing_shapes(d, geometry=geometry)
    sig_rows, lvl_rows = [], []
    from core.ta.signals_stats import CALENDAR
    for name in table:
        fam = signals_mod.SIGNALS[name].family
        pooled = fam == "system" or name in POOLED
        hs = [1] if name in CALENDAR else [ev.POOLED_H] if pooled else horizons
        for h in hs:
            s = ev.signal_stats(close, table[name].fillna(0).to_numpy(), h, cost, split, min_n)
            sig_rows.append({"asset": asset, "signal": name, "family": fam, "horizon": h,
                             "scope": "asset", **s})
    extra = _pooled_inputs(d_full, geometry, d)
    if status == "rangeless":
        return sig_rows, [], "rangeless", extra
    lv = levels_mod.level_table(d, has_volume)
    arrays = ev.level_arrays(d)
    rates = {h: ev.placebo_rates(*arrays, h, 0, len(d)) for h in horizons}
    for kind, per_bar in lv.items():
        for h in horizons:
            s = ev.level_stats(d, per_bar, h, split, min_n, arrays=arrays, rates=rates[h])
            lvl_rows.append({"asset": asset, "kind": kind, "horizon": h, **s})
    return sig_rows, lvl_rows, "ok", extra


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
    from core.recommendation import round_trip_cost
    forex = forex_assets()
    work = [(db_path, a, sorted(set(base) | ({holds[a]} if a in holds else set())), forex)
            for a in assets]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_asset_rows, work))
    else:
        results = [_asset_rows(w) for w in work]
    sig = [r for s, _lv, _st, _x in results for r in s]
    lvl = [r for _s, lv, _st, _x in results for r in lv]
    status = [st for _s, _lv, st, _x in results]
    skipped = sum(1 for st in status if st not in ("ok", "rangeless"))
    corrupt = [w[1] for w, st in zip(work, status) if st == "corrupt"]
    rangeless = [w[1] for w, st in zip(work, status) if st == "rangeless"]
    alpha = float(_env("GTRADE_TA_ALPHA", "0.05"))
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    costs = {w[1]: round_trip_cost(w[1], forex) for w in work}
    extras = {w[1]: r[3] for w, r in zip(work, results) if r[3] is not None}
    trend_rows, pattern_rows = _pooled(extras, costs, alpha, now)
    # per-asset proof only for what is judged per asset; pooled signals get theirs below
    own = [r for r in sig if r["family"] != "system" and r["signal"] not in POOLED]
    q = ev.bh([r["p"] for r in own] + [r["p"] for r in lvl], alpha)
    for r, qq in zip(own + lvl, q):
        r["q"] = qq
        r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))
    _mark_pooled(sig, trend_rows, pattern_rows)
    for r in sig + lvl:
        r["scanned_at"] = now
    with sqlite3.connect(db_path) as con:
        con.execute("BEGIN")
        for name, cols, rows in (("ta_signal_stats", SIG_COLS, sig), ("ta_level_stats", LVL_COLS, lvl),
                                 ("ta_trend_stats", TREND_COLS, trend_rows),
                                 ("ta_pattern_stats", PATTERN_COLS, pattern_rows)):
            con.execute(f"DROP TABLE IF EXISTS {name}")
            con.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
            con.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(cols))})",
                            [tuple(r.get(c) for c in cols) for r in rows])
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_sig_asset ON ta_signal_stats (asset)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_lvl_asset ON ta_level_stats (asset)")
        con.commit()
    proven = sum(r["proven"] for r in sig + lvl)
    return {"signals": len(sig), "levels": len(lvl), "proven": proven, "skipped": skipped,
            "corrupt": corrupt, "rangeless": rangeless,
            "trend_proven": sum(r["proven"] for r in trend_rows),
            "pattern_proven": sum(r["proven"] for r in pattern_rows)}


def _class_of(asset):
    from config import ASSET_TYPES
    for group, names in ASSET_TYPES.items():
        if group != "TOP SIGNALS" and asset in names:
            return group
    return "OTHER"


def _class_scopes(assets):
    """{class: members}; unclassified assets are judged only within ALL."""
    out = {}
    for a in assets:
        cls = _class_of(a)
        if cls != "OTHER":
            out.setdefault(cls, []).append(a)
    return out


def _pooled(extras, costs, alpha, now):
    """Trend systems per asset class (>= MIN_CLASS assets) and over all assets, judged by
    money against buy and hold; patterns with the trend over all assets against an
    in-trend placebo. One BH over the system and pattern tests together; a long-only
    filter is a drawdown claim with no p, decided by its verdict alone."""
    from scipy.stats import norm

    from core.ta import trend
    from core.ta.signals_patterns import LABELS
    groups = {"ALL": list(extras), **_class_scopes(extras)}
    trend_rows = []
    for scope, members in groups.items():
        if not members or (scope != "ALL" and len(members) < MIN_CLASS):
            continue
        bench = {a: extras[a]["trend"]["bench"] for a in members}
        for name, (label, _fn) in trend.ALL.items():
            def net(cost_of, name=name, members=members):
                return {a: extras[a]["trend"][name + "|g"] - cost_of(a) / 2 * extras[a]["trend"][name + "|t"]
                        for a in members}
            st = trend.pooled(net(costs.get), bench)
            low = trend.pooled(net(lambda a: LOW_COST), bench)
            kind = "filter" if name in trend.FILTERS else "edge"
            trend_rows.append({"scope": scope, "system": name, "kind": kind, "label": label, **st,
                               "sharpe_low_cost": low["sharpe"], "p": float(norm.sf(st["t"])),
                               "q": None, "ok": trend.verdict(st, kind), "scanned_at": now})
    stats = ev.pooled_patterns([t for x in extras.values() for t in x["patterns"]],
                               split=float(_env("GTRADE_TA_SPLIT", "0.7")))
    pattern_rows = []
    for k, v in sorted(stats.items()):
        base = k.rsplit("_trend_", 1)[0]
        pattern_rows.append({"signal": k, "label": "%s, %s with the trend" % (LABELS.get(base, base),
                                                                            k.rsplit("_", 1)[1]),
                             **v, "scanned_at": now})
    tested = [r for r in trend_rows if r["kind"] == "edge"] + pattern_rows
    for r, qq in zip(tested, ev.bh([r["p"] for r in tested], alpha)):
        r["q"] = qq
    for r in trend_rows:
        r["proven"] = int(r.pop("ok") and (r["kind"] == "filter" or r["q"] <= alpha))
    for r in pattern_rows:
        r["proven"] = int(r["q"] <= alpha and r["edge0"] > 0 and r["edge1"] > 0)
    return trend_rows, pattern_rows


def _mark_pooled(sig, trend_rows, pattern_rows):
    """Pooled signals take the verdict of the pooled test that covers the asset: its class,
    or ALL when the class is too small to judge. bar is NULL: a trend system's live hit is
    low by nature and must not suspend it; the evidence is what the ticket quotes."""
    systems = {(r["scope"], r["system"]): r for r in trend_rows if r["kind"] == "edge"}
    pats = {r["signal"]: r for r in pattern_rows}
    for r in sig:
        if r["family"] == "system":
            name = r["signal"][len("trend_"):]
            t = systems.get((_class_of(r["asset"]), name)) or systems.get(("ALL", name))
            if t is None:
                r.update(scope="ALL", q=1.0, proven=0, bar=None)
                continue
            r.update(scope=t["scope"], q=t["q"], proven=t["proven"], bar=None,
                     evidence=("%s Sharpe %.2f against buy and hold %.2f (halves %.2f/%.2f "
                               "against %.2f/%.2f), %d assets, after costs"
                               % (t["scope"], t["sharpe"], t["bench"], t["sharpe0"], t["sharpe1"],
                                  t["bench0"], t["bench1"], t["n_assets"])))
        elif r["signal"] in POOLED:
            t = pats.get(r["signal"])
            if t is None:
                r.update(scope="universe", q=1.0, proven=0, bar=None)
                continue
            r.update(scope="universe", q=t["q"], proven=t["proven"], bar=None,
                     evidence=("over %d breakouts on all assets %+.2f ATR a trade against a "
                               "random entry in the same trend (halves %+.2f/%+.2f), target "
                               "before stop %.0f%% against %.0f%%"
                               % (t["n"], t["edge"], t["edge0"], t["edge1"],
                                  100 * t["hit"], 100 * t["placebo_hit"])))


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
