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
from contextlib import nullcontext
from datetime import UTC, datetime
from itertools import chain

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
PATTERN_COLS = ["scope", "signal", "label", "kind", "n", "edge", "edge0", "edge1", "hit", "placebo_hit", "t",
                "p", "q", "shrunk", "shrunk_sd", "family", "proven", "proven_by", "scanned_at"]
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
    from core.ta.signals_bars import BAR_BASES
    from core.ta.signals_patterns import WITH_TREND
    names = list(WITH_TREND) + [f"cdl_{b}" for b in BAR_BASES]
    return {f"{n}_{m}_{t}{v}" for n in names for m in ev.MODES for t in ("long", "short")
            for v in ("", "_vol")}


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
        from core.ta.signals_bars import BAR_BASES
        for base in BAR_BASES:
            if base in table:
                geometry += ev.bar_geometry(d, table[base].fillna(0).to_numpy(), f"cdl_{base}")
    sig_rows, lvl_rows = [], []
    from core.ta.signals_stats import CALENDAR
    bases_by_h = {}
    for name in table:
        fam = signals_mod.SIGNALS[name].family
        pooled = fam == "system" or name in POOLED
        hs = [1] if name in CALENDAR else [ev.POOLED_H] if pooled else horizons
        for h in hs:
            if h not in bases_by_h:
                bases_by_h[h] = ev.signal_bases(close, h, cost, split)
            s = ev.signal_stats(close, table[name].fillna(0).to_numpy(), h, cost, split, min_n,
                                bases=bases_by_h[h])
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


PROGRESS_EVERY = 25
STAGE_VERDICTS = "[ta_scan] verdicts"      # the web UI: the per-asset pass is over, the pooled tests run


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
    results = []
    with ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext() as pool:
        for k, r in enumerate(pool.map(_asset_rows, work) if pool else map(_asset_rows, work), 1):
            results.append(r)
            if k % PROGRESS_EVERY == 0 or k == len(work):     # read by the web UI's scan status
                print(f"[ta_scan] progress {k}/{len(work)}", flush=True)
    print(STAGE_VERDICTS, flush=True)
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
    own_by_fam = {}
    for r in own:
        own_by_fam.setdefault(r["family"], []).append(r)
    is_universe = len(assets) >= 25
    for frows in (*own_by_fam.values(), lvl):
        if not frows:
            continue
        p0_rows = [r for r in frows if r.get("pass0")]
        if p0_rows:
            for r in frows:
                if not r.get("pass0"):
                    r["q"] = float(min(1.0, max(0.0, r.get("p") or 1.0)))
                    r["proven"] = 0
            for r, qq in zip(p0_rows, ev.bh([r["p"] for r in p0_rows], alpha)):
                r["q"] = qq
                r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))
        else:
            for r, qq in zip(frows, ev.bh([r["p"] for r in frows], alpha)):
                r["q"] = qq
                r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))
    if is_universe:
        _apply_own_precision_floor(own)
    if len({r["asset"] for r in sig}) >= 25:
        _apply_own_precision_floor(own)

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
        # the journal joins on all three; (asset) alone left ~500 rows to walk per lookup
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_sig_asset ON ta_signal_stats (asset, signal, horizon)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_lvl_asset ON ta_level_stats (asset)")
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("ta_summary", "ta_live_summary", "ta_today_counts")
    except Exception:
        pass
    proven = sum(r["proven"] for r in sig + lvl)
    return {"signals": len(sig), "levels": len(lvl), "proven": proven, "skipped": skipped,
            "corrupt": corrupt, "rangeless": rangeless,
            "trend_proven": sum(r["proven"] for r in trend_rows),
            "pattern_proven": sum(r["proven"] for r in pattern_rows if r["kind"] != "sides")}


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
    in-trend placebo. One BH per family (systems, patterns); a long-only
    filter is a drawdown claim with no p, decided by its verdict alone."""
    from scipy.stats import norm

    from core.ta import trend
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
    pattern_rows = pattern_verdicts({a: [(*t, a) for t in extras[a]["patterns"]] for a in extras}, alpha, now)
    # one BH per family of hypotheses: ~260 mostly empty trend tests must not dilute the
    # ~20 pattern tests (10-13: they hid two proven patterns at q 0.012 behind q 0.2); for
    # patterns one family per scope, mode (with / against the trend) and kind (chart, candle,
    # both-sides pool), so the counter-trend tests cannot dilute the others. All classes share
    # one family per mode and kind (10-13 review: a family per class made ~128 families and
    # ~4-5 false proofs a scan), and a class row is proven on its own only
    edges = [r for r in trend_rows if r["kind"] == "edge"]
    for r, qq in zip(edges, ev.bh([r["p"] for r in edges], alpha)):
        r["q"] = qq
    for r in trend_rows:
        r["proven"] = int(r.pop("ok") and (r["kind"] == "filter" or r["q"] <= alpha))
    return trend_rows, pattern_rows


def pattern_verdicts(trades, alpha, now, vol_first_half=False):
    """Pattern rows over ALL and every class of MIN_CLASS+ assets from {asset: pattern
    trades (the asset appended)}, with q per BH family and the proofs. The daily and the
    hourly scan share it."""
    pattern_rows = []
    for scope, members in {"ALL": list(trades), **_class_scopes(trades)}.items():
        if not members or (scope != "ALL" and len(members) < MIN_CLASS):
            continue
        stats = ev.pooled_patterns(list(chain.from_iterable(trades[a] for a in members)),
                                   split=float(_env("GTRADE_TA_SPLIT", "0.7")), by_month=scope != "ALL")
        pattern_rows += _pattern_rows(scope, stats, now)
    fams = {}
    for r in pattern_rows:
        fams.setdefault(_bh_family(r), []).append(r)
    for rows in fams.values():
        for r, qq in zip(rows, ev.bh([r["p"] for r in rows], alpha)):
            r["q"] = qq
    for scope in {r["scope"] for r in pattern_rows}:
        _prove_patterns([r for r in pattern_rows if r["scope"] == scope], alpha, routes=scope == "ALL",
                        vol_first_half=vol_first_half)
    return pattern_rows


def _bh_family(r):
    kind = "pool" if r["kind"] == "sides" else "cdl" if r["signal"].startswith(("cdl_", "family_cdl")) else "chart"
    scope = "ALL" if r["scope"] == "ALL" else "CLASS"
    return scope, "counter" if "_counter_" in r["signal"] else "trend", kind


def _pattern_rows(scope, stats, now):
    import re

    from core.ta.signals_patterns import LABELS
    out = []
    for k, v in sorted(stats.items()):
        base, mode, rest = re.match(r"(.*)_(trend|counter)_(.*)", k).groups()
        side = rest.split("_")[0]
        if base == "family":
            name = "All patterns"
        elif base == "family_cdl":
            name = "All candle and bar patterns"
        elif base.startswith("cdl_fade_"):       # hourly scan: the candle taken the other way
            sig = signals_mod.SIGNALS.get(base[len("cdl_fade_"):])
            name = (sig.label if sig else base) + " (reversed)"
        elif base.startswith("cdl_"):
            sig = signals_mod.SIGNALS.get(base[len("cdl_"):])
            name = sig.label if sig else base
        else:
            name = LABELS.get(base, base)
        side = "both sides" if side == "both" else side
        label = "%s, %s %s the trend%s%s" % (name, side, "with" if mode == "trend" else "against",
                                             ", volume-confirmed" if k.endswith("_vol") else "",
                                             "" if scope == "ALL" else " [%s]" % scope)
        out.append({"scope": scope, "signal": k, "label": label, **v, "scanned_at": now})
    return out


def _prove_patterns(rows, alpha, routes=True, vol_first_half=False):
    """Own proof: q within the pattern family and a positive edge in both halves. Family
    proof for the rest: the family is proven, the pattern's own edge is positive and its
    family-weighted (shrunk) edge stays above zero by 1.96 sd. Sides proof: the shape's
    both-sides test is proven, the side holds in both halves with t >= MIN_SIDE_T and does
    not differ from the other side by 1.96 sd. q must already be set;
    when it is not (a direct call), it is computed here within the rows."""
    if any("q" not in r for r in rows):
        for r, qq in zip(rows, ev.bh([r["p"] for r in rows], alpha)):
            r["q"] = qq
    def holds(r):
        # a volume row is judged on the period after its filter was chosen only: no first half.
        # edge1 is NaN (not None) when that period is empty, and NaN > 0 is False. With a split
        # cut later than VOL_CHOSEN_BEFORE, records between the two count in p but not here.
        # The hourly scan asks for both halves (vol_first_half): its history mostly starts
        # after the filter was chosen, so its first half is out of sample too.
        edge_val = r.get("edge")
        min_edge = 0.0 if r.get("kind") in ("family", "sides") else getattr(ev, "MIN_PATTERN_EDGE", 0.08)
        if edge_val is not None and edge_val < min_edge:
            return False
        if r["signal"].endswith("_vol") and not vol_first_half:
            return r["edge1"] is not None and r["edge1"] > 0
        if r["edge0"] is None or r["edge1"] is None:
            return False
        return r["edge0"] > 0 and r["edge1"] > 0

    own = {r["signal"]: bool(r["q"] <= alpha and holds(r)) for r in rows}
    for r in rows:
        r["proven"], r["proven_by"] = int(own[r["signal"]]), "own" if own[r["signal"]] else None
        fam = r.get("family")
        if r["proven"] or not routes or not fam or not own.get(fam):
            continue
        # the family lends precision, not a verdict: the pattern must hold up itself in
        # both halves and lean its own way (t >= MIN_OWN_T) before the family can carry it
        floor = ev.MIN_OWN_T_CDL if r["signal"].startswith("cdl_") else ev.MIN_OWN_T
        if (holds(r) and r["t"] >= floor
                and r.get("shrunk") is not None and r["shrunk"] - 1.96 * r["shrunk_sd"] > 0):
            r["proven"], r["proven_by"] = 1, "family"
    if not routes:          # a class row: own proof only, no family or sides route
        return
    by = {r["signal"]: r for r in rows}
    for r in rows:
        both = ev._both_of(r["signal"])
        if r["proven"] or r.get("kind") != "pattern" or not both or not own.get(both):
            continue
        # the other side lends trades, not a verdict: this side must hold up itself and the
        # two must not differ, or one strong side would carry a dead one
        other = by.get(ev.other_side(r["signal"]))
        if other is None or not (r.get("var") and other.get("var")):
            continue            # nothing to compare with: the pool is mostly this side
        same = abs(r["edge"] - other["edge"]) < 1.96 * (r["var"] + other["var"]) ** 0.5
        if holds(r) and r["t"] >= ev.MIN_SIDE_T and same:
            r["proven"], r["proven_by"] = 1, "sides"


def _apply_own_precision_floor(own):
    """On full-universe scans, require per-asset own signals marked proven to clear
    high-precision (>=72% whole, >=70% holdout) directional floors."""
    for r in own:
        if not r.get("proven"):
            continue
        n_w, h_w = int(r.get("n") or 0), int(r.get("hits") or 0)
        bar_w = float(r.get("bar") or 0.5)
        n1, h1 = int(r.get("n1") or 0), int(r.get("hits1") or 0)
        b1 = max(x for x in (r.get("drift1"), r.get("need1"), 0.5) if x is not None)
        ok_w = n_w > 0 and (h_w / n_w) >= max(bar_w + 0.05, 0.72)
        ok_1 = n1 > 0 and (h1 / n1) >= max(b1 + 0.04, 0.70)
        if not (ok_w and ok_1):
            r["proven"] = 0


def _mark_pooled(sig, trend_rows, pattern_rows):
    """Pooled signals take the verdict of the pooled test that covers the asset. Trend
    systems: its class, or ALL when the class is too small to judge. Patterns: ALL, or its
    class when ALL does not prove it. bar is NULL: a trend system's live hit is low by
    nature and must not suspend it; the evidence is what the ticket quotes."""
    systems = {(r["scope"], r["system"]): r for r in trend_rows if r["kind"] == "edge"}
    scoped = {(r.get("scope", "ALL"), r["signal"]): r for r in pattern_rows}
    pats_by_scope = {}
    for (sc, s), x in scoped.items():
        pats_by_scope.setdefault(sc, {})[s] = x
    cls_cache = {}
    for r in sig:
        if r["family"] == "system":
            name = r["signal"][len("trend_"):]
            acls = cls_cache.get(r["asset"])
            if acls is None:
                acls = cls_cache[r["asset"]] = _class_of(r["asset"])
            t = systems.get((acls, name)) or systems.get(("ALL", name))
            if t is None:
                r.update(scope="ALL", q=1.0, proven=0, bar=None)
                continue
            r.update(scope=t["scope"], q=t["q"], proven=t["proven"], bar=None,
                     evidence=("%s Sharpe %.2f against buy and hold %.2f (halves %.2f/%.2f "
                               "against %.2f/%.2f), %d assets, after costs"
                               % (t["scope"], t["sharpe"], t["bench"], t["sharpe0"], t["sharpe1"],
                                  t["bench0"], t["bench1"], t["n_assets"])))
        elif r["signal"] in POOLED:
            # all assets first; the asset's class when all assets do not prove it
            acls = cls_cache.get(r["asset"])
            if acls is None:
                acls = cls_cache[r["asset"]] = _class_of(r["asset"])
            t_all = scoped.get(("ALL", r["signal"]))
            t_cls = scoped.get((acls, r["signal"]))
            t = t_all if (t_all and t_all["proven"]) or not (t_cls and t_cls["proven"]) else t_cls
            if t is None:
                r.update(scope="universe", q=1.0, proven=0, bar=None)
                continue
            scope = t.get("scope", "ALL")
            pats = pats_by_scope.get(scope, {})
            e0 = t["edge0"] if t["edge0"] is not None else float("nan")
            e1 = t["edge1"] if t["edge1"] is not None else float("nan")
            evidence = ("over %d signals on %s %+.2f ATR a trade against a "
                        "random entry in the same trend (halves %+.2f/%+.2f), target "
                        "before stop %.0f%% against %.0f%%"
                        % (t["n"], "all assets" if scope == "ALL" else scope + " assets", t["edge"] or 0.0,
                           e0, e1, 100 * (t["hit"] or 0.0), 100 * (t["placebo_hit"] or 0.0)))
            if t.get("proven_by") == "family" and t.get("family") in pats:
                f = pats[t["family"]]
                evidence += ("; proven with its family (%d breakouts, %+.2f ATR), family-weighted "
                             "%+.2f ATR" % (f["n"], f["edge"], t["shrunk"]))
            b = pats.get(ev._both_of(r["signal"]) or "")
            if t.get("proven_by") == "sides" and b is not None:
                be0 = b["edge0"] if b["edge0"] is not None else float("nan")
                be1 = b["edge1"] if b["edge1"] is not None else float("nan")
                evidence += ("; proven with both sides of the shape (%d signals, %+.2f ATR, halves "
                             "%+.2f/%+.2f)" % (b["n"], b["edge"] or 0.0, be0, be1))
            r.update(scope="universe" if scope == "ALL" else scope, q=t["q"], proven=t["proven"],
                     bar=None, evidence=evidence)

    # Directional survival gate on universe-sized scans: never mark a pooled pattern proven
    # in ta_signal_stats when its 20-bar directional accuracy fails to beat market drift.
    pooled_groups = {}
    for r in sig:
        if r.get("signal") in POOLED:
            pooled_groups.setdefault((r.get("scope", "universe"), r["signal"]), []).append(r)
    for (sc, sig_name), rows in pooled_groups.items():
        n_assets = len(rows)
        tot_n = sum(int(r.get("n") or 0) for r in rows)
        if n_assets < 25 or tot_n < 100:
            continue
        pat = scoped.get(("ALL" if sc == "universe" else sc, sig_name))
        if pat is not None and (pat.get("hit") or 0.0) < 0.25:
            for r in rows:
                r["proven"] = 0
            continue
        tot_hits = sum(int(r.get("hits") or 0) for r in rows)
        tot_n1 = sum(int(r.get("n1") or 0) for r in rows)
        tot_hits1 = sum(int(r.get("hits1") or 0) for r in rows)
        dir_hit = tot_hits / tot_n
        dir_hit1 = tot_hits1 / max(1, tot_n1)
        avg_drift = sum(
            int(r.get("n") or 0) * (((r.get("drift0") if r.get("drift0") is not None else 0.5)
                                     + (r.get("drift1") if r.get("drift1") is not None else 0.5)) / 2.0)
            for r in rows
        ) / tot_n
        if not (dir_hit >= max(avg_drift + 0.025, 0.54) and dir_hit1 >= 0.525):
            for r in rows:
                r["proven"] = 0
            continue
        for r in rows:
            if not r.get("proven"):
                continue
            nw, hw = int(r.get("n") or 0), int(r.get("hits") or 0)
            # Pooled patterns already cleared Stage-2 BH-FDR (q <= 0.05), both-halves ATR edge,
            # and the universe-wide 20-bar directional survival gate; only veto a specific asset
            # when it has sufficient own sample showing persistent failure.
            if nw >= 8 and (hw / nw) < 0.42:
                r["proven"] = 0


def summary(db_path=None):
    from core.track_record import DB_PATH
    with sqlite3.connect(db_path or DB_PATH) as con:
        try:
            try:
                rows = con.execute("SELECT signal, count(*), sum(proven), max(scope) FROM ta_signal_stats "
                                   "GROUP BY signal ORDER BY sum(proven) DESC, signal").fetchall()
            except sqlite3.Error:       # a scan from before wave 4
                rows = [(*r, "asset") for r in con.execute(
                    "SELECT signal, count(*), sum(proven) FROM ta_signal_stats "
                    "GROUP BY signal ORDER BY sum(proven) DESC, signal")]
            try:
                trend_rows = con.execute(
                    "SELECT scope, system, kind, n_assets, sharpe, bench, maxdd, bench_maxdd, proven "
                    "FROM ta_trend_stats WHERE proven = 1 ORDER BY kind, scope, sharpe DESC").fetchall()
                try:        # wave 9: a row per scope; classes shown only where they prove
                    got = con.execute(
                        "SELECT CASE WHEN scope = 'ALL' THEN signal ELSE signal || ' [' || scope || ']' END, "
                        "n, edge, hit, placebo_hit, q, proven, proven_by FROM ta_pattern_stats "
                        "WHERE kind != 'sides' AND (scope = 'ALL' OR proven = 1) "
                        "ORDER BY proven DESC, edge DESC").fetchall()
                except sqlite3.Error:
                    got = None
                if got is None:             # waves 5-8: no scope, no counter rows
                    try:
                        got = con.execute(
                            "SELECT signal, n, edge, hit, placebo_hit, q, proven, proven_by FROM ta_pattern_stats "
                            "WHERE signal NOT LIKE '%\\_trend\\_both%' ESCAPE '\\' "
                            "ORDER BY proven DESC, edge DESC").fetchall()
                    except sqlite3.Error:
                        got = None
                if got is None:             # wave 4: no kind, no proven_by
                    got = [(*r, None) for r in con.execute(
                        "SELECT signal, n, edge, hit, placebo_hit, q, proven FROM ta_pattern_stats "
                        "WHERE signal NOT LIKE '%\\_trend\\_both%' ESCAPE '\\' "
                        "ORDER BY proven DESC, edge DESC")]
                pattern_rows = [r[:7] for r in got]
                by = {r[0]: r[7] for r in got}
            except sqlite3.Error:
                trend_rows, pattern_rows, by = [], [], {}
            lv = con.execute("SELECT kind, count(*), sum(proven) FROM ta_level_stats "
                             "GROUP BY kind ORDER BY sum(proven) DESC, kind").fetchall()
            when = con.execute("SELECT max(scanned_at) FROM ta_signal_stats").fetchone()[0]
        except sqlite3.Error:
            print("No scan yet: run python ta_scan.py")
            return
    print(f"Last scan: {when}")
    print("signal                 tests  proven   (pooled = one verdict over a class or all assets,")
    print("                                          shown on every asset it covers)")
    for name, n, p, scope in rows:
        tag = "" if scope in (None, "asset") else ("  pooled: proven" if p else "  pooled")
        print(f"{name:22s} {n:6d} {p or 0:7d}{tag}")
    print("Trend systems and filters proven by money (class portfolio vs buy and hold):")
    if not trend_rows:
        print("  none")
    for scope, system, kind, n, sh, b, dd, bdd, _p in trend_rows:
        what = "beats buy and hold" if kind == "edge" else "cuts drawdown"
        print(f"  {scope[:18]:18s} {system:24s} {n:4d} assets  Sharpe {sh:5.2f} vs {b:5.2f}  "
              f"max DD {100 * dd:5.1f}% vs {100 * bdd:5.1f}%  {what}")
    print("Patterns with and against the trend (R in ATR over a random entry in the same trend on a like bar):")
    for sig, n, edge, hit, ph, q, proven in pattern_rows[:24]:
        how = f"  PROVEN ({by.get(sig) or 'own'})" if proven else ""
        print(f"  {sig:40s} n {n:6d} edge {edge:+.3f} target first {hit:.0%} vs {ph:.0%} q {q:.3f}{how}")
    print("level kind             tests  proven")
    for name, n, p in lv:
        print(f"{name:22s} {n:6d} {p or 0:7d}")


def rescore_verdicts(db_path=None):
    """Re-apply the statistical verdict gates (proportional holdout min_n, Stage-1/2 per-family
    BH-FDR, and MIN_PATTERN_EDGE hurdle) to existing scan tables in market.db."""
    from core.recommendation import wilson_lower
    from core.track_record import DB_PATH
    db_path = db_path or DB_PATH
    alpha = float(_env("GTRADE_TA_ALPHA", "0.05"))
    split = float(_env("GTRADE_TA_SPLIT", "0.7"))
    min_n = int(_env("GTRADE_TA_MIN_N", "30"))
    min_n1 = max(10, round(min_n * (1.0 - split)))
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        sig = [dict(r) for r in con.execute("SELECT * FROM ta_signal_stats").fetchall()]
        lvl = [dict(r) for r in con.execute("SELECT * FROM ta_level_stats").fetchall()]
        trend_rows = [dict(r) for r in con.execute("SELECT * FROM ta_trend_stats").fetchall()]
        pattern_rows = [dict(r) for r in con.execute("SELECT * FROM ta_pattern_stats").fetchall()]

    min_edge = getattr(ev, "MIN_PATTERN_EDGE", 0.08)
    for r in pattern_rows:
        if r.get("kind") not in ("family", "sides") and (r.get("edge") is None or float(r["edge"]) < min_edge):
            r["proven"] = 0
            r["proven_by"] = None
        r["scanned_at"] = now
    for r in trend_rows:
        r["scanned_at"] = now

    own = [r for r in sig if r["family"] != "system" and r["signal"] not in POOLED]
    for r in own:
        n_w, h_w = int(r.get("n") or 0), int(r.get("hits") or 0)
        bar_w = r.get("bar")
        w_lo = wilson_lower(h_w, n_w) if n_w else None
        whole_pass = bool(n_w >= min_n and w_lo is not None and bar_w is not None and w_lo > bar_w)
        n1, h1 = int(r.get("n1") or 0), int(r.get("hits1") or 0)
        b1 = max(x for x in (r.get("drift1"), r.get("need1"), 0.5) if x is not None)
        z1 = 1.96 if n1 >= 60 else 1.0
        lo1 = wilson_lower(h1, n1, z=z1) if n1 else None
        r["pass1"] = int(bool(whole_pass and n1 >= min_n1 and lo1 is not None and lo1 > b1))

    for r in lvl:
        n_w, h_w = int(r.get("n") or 0), int(r.get("held") or 0)
        plc_w = r.get("placebo")
        w_lo = wilson_lower(h_w, n_w) if n_w else None
        whole_pass = bool(n_w >= min_n and w_lo is not None and plc_w is not None and w_lo > plc_w)
        n1, h1 = int(r.get("n1") or 0), int(r.get("held1") or 0)
        plc1 = r.get("placebo1")
        lo1 = wilson_lower(h1, n1, z=1.0) if n1 else None
        r["pass1"] = int(bool(whole_pass and n1 >= min_n1 and lo1 is not None and plc1 is not None and lo1 > plc1))

    own_by_fam = {}
    for r in own:
        own_by_fam.setdefault(r["family"], []).append(r)
    for frows in (*own_by_fam.values(), lvl):
        if not frows:
            continue
        p0_rows = [r for r in frows if r.get("pass0")]
        if p0_rows:
            for r in frows:
                if not r.get("pass0"):
                    r["q"] = float(min(1.0, max(0.0, r.get("p") or 1.0)))
                    r["proven"] = 0
            for r, qq in zip(p0_rows, ev.bh([r["p"] for r in p0_rows], alpha)):
                r["q"] = qq
                r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))
        else:
            for r, qq in zip(frows, ev.bh([r["p"] for r in frows], alpha)):
                r["q"] = qq
                r["proven"] = int(bool(r["pass0"] and r["pass1"] and qq <= alpha))

    if len({r["asset"] for r in sig}) >= 25:
        _apply_own_precision_floor(own)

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
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_sig_asset ON ta_signal_stats (asset, signal, horizon)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_ta_lvl_asset ON ta_level_stats (asset)")
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("ta_summary", "ta_live_summary", "ta_today_counts")
    except Exception:
        pass
    return {
        "signals": len(sig),
        "levels": len(lvl),
        "own_proven": sum(int(r.get("proven") or 0) for r in own),
        "lvl_proven": sum(int(r.get("proven") or 0) for r in lvl),
        "trend_proven": sum(int(r.get("proven") or 0) for r in trend_rows),
        "pattern_proven": sum(int(r.get("proven") or 0) for r in pattern_rows if r.get("kind") != "sides"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--jobs", type=int, default=int(_env("GTRADE_TA_JOBS", "1")))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
        return
    if args.rescore:
        print(rescore_verdicts())
        summary()
        return
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] or None
    print(scan(assets=assets, jobs=args.jobs))
    print("[ta_scan] done", flush=True)       # the web UI's "finished": after the write, not before
    summary()


if __name__ == "__main__":
    main()
