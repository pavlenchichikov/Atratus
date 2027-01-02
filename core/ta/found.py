"""Patterns found on the latest bars, for the web UI: every chart, candle and bar pattern
whose breakout came within the last `days` bars, with what it takes to draw it, its entry,
stop and target, what price did since, and whether history proves its signal here."""
import sqlite3
import threading
from contextlib import closing

import numpy as np

from core.ta import evaluate as ev
from core.ta import patterns
from core.ta import signals as signals_mod
from core.ta.indicators import atr, sma

TAIL = 450          # SMA 200 warm-up plus room for the widest shapes
WINDOWS = {"d": (1, 5, 20), "1h": (1, 8, 24)}     # bars: days, or hours (hour, session, days)
CHART_BARS = {"d": 130, "1h": 160}


def state(d, g):
    """'target' or 'stop' when price touched one of them after the breakout bar, else
    'open'. A bar touching both counts as the stop (daily bars do not say which came first)."""
    hi, lo = d["high"].to_numpy(dtype=float), d["low"].to_numpy(dtype=float)
    side, stop, target = g["side"], g.get("stop"), g["target"]
    for t in range(g["bar"] + 1, len(d)):
        if stop is not None and (lo[t] <= stop if side > 0 else hi[t] >= stop):
            return "stop"
        if hi[t] >= target if side > 0 else lo[t] <= target:
            return "target"
    return "open"


def _label(name):
    from core.ta.signals_patterns import LABELS
    if name.startswith("cdl_fade_"):       # hourly: the candle taken the other way
        base = name[len("cdl_fade_"):]
        return (signals_mod.SIGNALS[base].label if base in signals_mod.SIGNALS else base) + " (reversed)"
    if name.startswith("cdl_"):
        base = name[4:]
        return signals_mod.SIGNALS[base].label if base in signals_mod.SIGNALS else base
    return LABELS.get(name, name)


def _geometry(d):
    from core.ta.signals_bars import BAR_BASES
    geo = []
    patterns.swing_shapes(d, geometry=geo)
    for base in BAR_BASES:
        e = signals_mod.SIGNALS[base].fn(d).fillna(0).to_numpy().astype(int)
        geo += ev.bar_geometry(d, e, f"cdl_{base}")
    return geo


def found_for(df, has_volume, days, proven=frozenset(), edges=None, stamps=None, geometry=None):
    """[found pattern] of the last `days` bars, newest first, proven ones first. `proven`
    holds the asset's proven signal names; `edges` {signal: pooled edge in ATR}. `stamps`
    names each bar of df (default its date; hourly bars pass local date and hour), and
    `geometry` is the detector (default the daily one; hourly adds reversed candles)."""
    d = signals_mod.prepare(df).tail(TAIL)
    if len(d) < 60:
        return []
    n = len(d)
    close = d["close"].to_numpy(dtype=float)
    a = atr(d.high, d.low, d.close).to_numpy()
    trend = np.sign(close - sma(d.close, 200).to_numpy())
    vol = d["volume"].to_numpy(dtype=float)
    day = list(stamps[-n:]) if stamps is not None else [str(x.date()) for x in d.index]
    edges = edges or {}
    out = []
    for g in (geometry or _geometry)(d):
        i, side = g["bar"], g["side"]
        if i < n - days or g.get("stop") == g["level"] or g["target"] == g["level"]:
            continue        # too old, or no distance to its stop or target: nothing to draw
        tag = "long" if side > 0 else "short"
        mode = "trend" if trend[i] == side else "counter" if trend[i] == -side else None
        # named (and so provable) only when the scan's pattern test counts this breakout:
        # a trend state, a stop, and a target and stop within its distance bounds
        sig = f"{g['name']}_{mode}_{tag}" if mode and ev.tradable(g, close[i], a[i]) else None
        # the scan proves a breakout's volume-confirmed variant on its own: take it when
        # this breakout qualifies and that variant is the proven one
        if sig and has_volume and ev.confirmed(g, vol, a[i]) and (sig + "_vol" in proven or sig not in proven):
            sig += "_vol"
        out.append({
            "name": g["name"], "label": _label(g["name"]), "signal": sig, "side": side,
            "mode": mode, "date": day[i], "bars_ago": n - 1 - i,
            "entry": g["level"], "stop": g.get("stop"), "target": g["target"],
            "state": state(d, g),
            # from the breakout bar's close: where a trade taken on the signal stands
            "moved_atr": float(side * (close[-1] - close[i]) / a[-1]) if a[-1] > 0 else None,
            "last": day[-1],
            "proven": sig in proven, "edge": edges.get(sig),
            "draw": g.get("draw", "box"),
            "points": [[day[p[0]], p[1], p[2]] for p in g.get("points", [])],
            "box": ([day[g["box"][0]], day[g["box"][1]], g["box"][2], g["box"][3]]
                    if g.get("box") else None)})
    out.sort(key=lambda f: (not f["proven"], f["bars_ago"]))
    return out


def _pooled_pattern_proofs(con):
    """{scope: {signal: (scope_label, edge)}} for pooled Stage-2 proven patterns in ta_pattern_stats."""
    out = {}
    try:
        rows = con.execute(
            "SELECT scope, signal, edge FROM ta_pattern_stats WHERE proven=1 AND kind='pattern'"
        ).fetchall()
    except sqlite3.Error:
        try:
            rows = con.execute(
                "SELECT 'ALL', signal, edge FROM ta_pattern_stats WHERE proven=1"
            ).fetchall()
        except sqlite3.Error:
            return out
    for sc, sig, edge in rows:
        sc_k = sc or "ALL"
        lbl = "universe" if sc_k == "ALL" else sc_k
        out.setdefault(sc_k, {})[sig] = (lbl, edge)
    return out


def _proofs(con, asset, cls=None, pooled_pats=None, sig_rows=None):
    """{proven signal of the asset: the scope that proved it ("universe" = ALL, or its
    class)} combining per-asset ta_signal_stats proofs with pooled Stage-2 ta_pattern_stats
    proofs covering ALL assets or the asset's class."""
    if sig_rows is not None:
        out = dict(sig_rows)
    else:
        try:
            out = dict(con.execute(
                "SELECT signal, scope FROM ta_signal_stats WHERE asset=? AND proven=1", (asset,)))
        except sqlite3.Error:
            try:        # a scan from before wave 4 has no scope
                out = {s: "universe" for (s,) in con.execute(
                    "SELECT signal FROM ta_signal_stats WHERE asset=? AND proven=1", (asset,))}
            except sqlite3.Error:
                out = {}
    pp = pooled_pats if pooled_pats is not None else _pooled_pattern_proofs(con)
    if pp:
        for sig, (sc_lbl, _edge) in pp.get("ALL", {}).items():
            out.setdefault(sig, sc_lbl)
        if cls and cls in pp:
            for sig, (sc_lbl, _edge) in pp[cls].items():
                out[sig] = sc_lbl
    return out


def _edges(con):
    """{(scope, signal): pooled edge in ATR}; a scan from before wave 9 has no scope (ALL)."""
    try:
        return {(sc, s): e for sc, s, e in con.execute(
            "SELECT scope, signal, edge FROM ta_pattern_stats WHERE kind != 'sides'")}
    except sqlite3.Error:
        try:
            return {("ALL", s): e for s, e in con.execute("SELECT signal, edge FROM ta_pattern_stats")}
        except sqlite3.Error:
            return {}


def _edges_for(edges, proofs):
    """{signal: pooled edge} of an asset's proven signals, from the row that proved each."""
    out = {}
    for sig, scope in proofs.items():
        e = edges.get(("ALL" if scope in (None, "universe") else scope, sig), edges.get(("ALL", sig)))
        if e is not None:
            out[sig] = e
    return out


def _db(db_path):
    from core.track_record import DB_PATH
    return db_path or DB_PATH


def _hourly(asset, db_path=None):
    """(bars, local stamps, has volume, proven signals, edges) of an asset on 1-hour bars."""
    import intraday_fetch
    import ta_scan
    from core.ta import hourly
    d, _hour = hourly.load(asset, db_path, tail=TAIL + 200)      # room for dropped weekend bars
    if d is None:
        return None
    tz = intraday_fetch.load_tz(asset, hourly._db(db_path))
    local = d.index.tz_convert(tz) if tz else d.index
    got = hourly.proofs(ta_scan._class_of(asset), db_path)
    return (d, [t.strftime("%Y-%m-%d %H:%M") for t in local], float((d["volume"] > 0).mean()) >= 0.9,
            set(got), {sig: e for sig, (_scope, e) in got.items()})


def _bars(d, stamps, got, timeframe):
    """Chart bars wide enough to show every found pattern from its first pivot, 10 bars of
    context."""
    first = min([p[0] for f in got for p in f["points"]] + [f["box"][0] for f in got if f["box"]],
                default=None)
    n = CHART_BARS[timeframe]
    if first is not None:
        n = max(n, sum(1 for x in stamps if x >= first) + 10)
    n = min(n, TAIL, len(d))
    tail = d.tail(n)
    return [[x, r.open, r.close, r.low, r.high] for x, r in zip(stamps[-n:], tail.itertuples())]


def chart(asset, days=None, db_path=None, timeframe="d"):
    """{bars: [[stamp, o, c, l, h]], found: [...]} of one asset for the TA chart; `days`
    is the window in bars of the timeframe ("d" daily from market.db, "1h" from
    intraday.db)."""
    days = days or max(WINDOWS[timeframe])
    if timeframe == "1h":
        from core.ta import hourly
        got = _hourly(asset, db_path)
        if got is None:
            return {"bars": [], "found": []}
        d, stamps, has_vol, proven, edges = got
        fnd = found_for(d, has_vol, days, proven, edges, stamps=stamps, geometry=hourly.geometry)
        return {"bars": _bars(d, stamps, fnd, "1h"), "found": fnd}
    import ta_scan
    with closing(sqlite3.connect(_db(db_path))) as con:
        df = ta_scan._load_with_bench(con, asset)
        if df is None:
            return {"bars": [], "found": []}
        cls = ta_scan._class_of(asset)
        proven = _proofs(con, asset, cls=cls)
        edges = _edges_for(_edges(con), proven)
    d = signals_mod.prepare(df)
    has_vol = float((d["volume"] > 0).mean()) >= 0.9
    fnd = found_for(df, has_vol, days, proven, edges)
    return {"bars": _bars(d, [str(t.date()) for t in d.index], fnd, "d"), "found": fnd}


_CACHE = {tf: {"key": None, "rows": None, "busy": False, "error": None} for tf in WINDOWS}
_LOCK = threading.Lock()


def _disk_cache_path(db_path, timeframe):
    import os
    base_dir = os.path.dirname(os.path.abspath(_db(db_path)))
    return os.path.join(base_dir, f"_ta_found_{timeframe}_cache.json")


def _load_disk_rows(db_path, key, timeframe):
    import json
    import os
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    p = _disk_cache_path(db_path, timeframe)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            blob = json.load(fh)
        if blob.get("key") == list(key) and isinstance(blob.get("rows"), list):
            return blob["rows"]
    except Exception:
        return None
    return None


def _save_disk_rows(db_path, key, timeframe, rows):
    import json
    import os
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    p = _disk_cache_path(db_path, timeframe)
    tmp = f"{p}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"key": list(key), "rows": rows}, fh, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _universe_key(db_path, timeframe):
    import os
    if timeframe == "1h":
        from core.ta import hourly, scan_runner
        lock, log = scan_runner._paths("topup")
        topped = os.path.getmtime(log) if os.path.exists(log) and not os.path.exists(lock) else None
        return (hourly._db(db_path), hourly.meta(db_path).get("scanned_at"), topped)
    db_file = _db(db_path)
    scanned = latest_day = None
    with closing(sqlite3.connect(db_file)) as con:
        try:
            scanned = con.execute("SELECT max(scanned_at) FROM ta_signal_stats").fetchone()[0]
        except sqlite3.Error:
            scanned = None
        try:
            latest_day = con.execute("SELECT max(date) FROM prediction_log").fetchone()[0]
        except sqlite3.Error:
            latest_day = None
    db_mt = int(os.path.getmtime(db_file)) if os.path.exists(db_file) else 0
    return (db_file, scanned, latest_day, db_mt)


def _rows_daily(db_path):
    import ta_scan
    from config import FULL_ASSET_MAP
    from core.ta.data_check import clean_parts
    rows = []
    with closing(sqlite3.connect(_db(db_path))) as con:
        edges = _edges(con)
        pooled_pats = _pooled_pattern_proofs(con)
        by_asset_sig = {}
        try:
            for a, s, sc in con.execute(
                "SELECT asset, signal, scope FROM ta_signal_stats WHERE proven=1"
            ).fetchall():
                by_asset_sig.setdefault(a, {})[s] = sc
        except sqlite3.Error:
            pass
        for asset in FULL_ASSET_MAP:
            df = ta_scan._load_with_bench(con, asset)
            if df is None or len(df) < 260 or clean_parts(df)[0] is None:
                continue       # too short, or refused by the scan as broken history
            d = signals_mod.prepare(df)
            has_vol = float((d["volume"] > 0).mean()) >= 0.9
            cls = ta_scan._class_of(asset)
            proven = _proofs(con, asset, cls=cls, pooled_pats=pooled_pats,
                             sig_rows=by_asset_sig.get(asset, {}))
            for f in found_for(df, has_vol, max(WINDOWS["d"]), proven, _edges_for(edges, proven)):
                rows.append({"asset": asset, "class": cls, **f})
    return rows


def _rows_hourly(db_path):
    import ta_scan
    from config import FULL_ASSET_MAP
    from core.ta import hourly
    rows = []
    for asset in FULL_ASSET_MAP:
        got = _hourly(asset, db_path)
        if got is None or len(got[0]) < 260:
            continue
        d, stamps, has_vol, proven, edges = got
        n = min(len(d), TAIL)       # only the tail is searched: do not carry years of bars along
        for f in found_for(d.tail(n), has_vol, max(WINDOWS["1h"]), proven, edges,
                           stamps=stamps[-n:], geometry=hourly.geometry):
            rows.append({"asset": asset, "class": ta_scan._class_of(asset), **f})
    return rows


ISOLATE = False     # the web UI sets it: run the pass in a child process, off its own GIL


def _rows(db_path, timeframe):
    return (_rows_hourly if timeframe == "1h" else _rows_daily)(db_path)


def _compute(db_path, key, timeframe):
    rows, ok, err = [], False, None
    try:
        if ISOLATE:
            # the pass is a minute of pure Python: in a thread of the server it would hold
            # the GIL and every page would crawl until it ended
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(1) as pool:
                rows = pool.submit(_rows, db_path, timeframe).result()
        else:
            rows = _rows(db_path, timeframe)
        ok = True
        _save_disk_rows(db_path, key, timeframe, rows)
    except Exception as e:      # shown on the page; the next request tries again
        err = f"{type(e).__name__}: {e}"
    finally:
        with _LOCK:         # a pass that failed (a locked database) is not kept as the answer
            _CACHE[timeframe].update(busy=False, error=err, **({"key": key, "rows": rows} if ok else {}))


STALE_DAYS = 7


def _fresh(rows):
    """Rows of assets whose newest bar is within STALE_DAYS of the universe's newest: an
    asset whose data stopped would otherwise sit in "found now" for ever."""
    import datetime as dt
    if not rows:
        return []
    newest = dt.date.fromisoformat(max(r["last"] for r in rows)[:10])
    return [r for r in rows if (newest - dt.date.fromisoformat(r["last"][:10])).days <= STALE_DAYS]


def last_error(timeframe="d"):
    return _CACHE[timeframe]["error"]


def found_universe(days=None, db_path=None, wait=False, timeframe="d"):
    """(rows of the last `days` bars over all assets, ready). Cached in memory and on disk
    by actual DB scan/bar version (never wiped on an arbitrary clock hour)."""
    days = days or WINDOWS[timeframe][1]
    key = _universe_key(db_path, timeframe)
    cache = _CACHE[timeframe]
    with _LOCK:
        fresh = cache["key"] == key and cache["rows"] is not None
        if not fresh:
            disk_rows = _load_disk_rows(db_path, key, timeframe)
            if disk_rows is not None:
                cache["key"] = key
                cache["rows"] = disk_rows
                cache["error"] = None
                fresh = True
        start = not fresh and not cache["busy"]
        if start:
            cache["busy"] = True
    if start:
        th = threading.Thread(target=_compute, args=(db_path, key, timeframe), daemon=True,
                              name="ta-found-" + timeframe)
        th.start()
        if wait:
            th.join()
    with _LOCK:
        rows, ready = cache["rows"], cache["key"] == key
    if rows is None:
        return [], False
    return [r for r in _fresh(rows) if r["bars_ago"] < days], ready
