"""Patterns found on the latest bars, for the web UI: every chart, candle and bar pattern
whose breakout came within the last `days` bars, with what it takes to draw it, its entry,
stop and target, what price did since, and whether history proves its signal here."""
import sqlite3
import threading
import time
from contextlib import closing

import numpy as np

from core.ta import evaluate as ev
from core.ta import patterns
from core.ta import signals as signals_mod
from core.ta.indicators import atr, sma

TAIL = 450          # SMA 200 warm-up plus room for the widest shapes
WINDOWS = (1, 5, 20)
CHART_BARS = 130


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


def found_for(df, has_volume, days, proven=frozenset(), edges=None):
    """[found pattern] of the last `days` bars, newest first, proven ones first. `proven`
    holds the asset's proven signal names; `edges` {signal: pooled edge in ATR}."""
    d = signals_mod.prepare(df).tail(TAIL)
    if len(d) < 60:
        return []
    n = len(d)
    close = d["close"].to_numpy(dtype=float)
    a = atr(d.high, d.low, d.close).to_numpy()
    trend = np.sign(close - sma(d.close, 200).to_numpy())
    vol = d["volume"].to_numpy(dtype=float)
    day = [str(x.date()) for x in d.index]
    edges = edges or {}
    out = []
    for g in _geometry(d):
        i, side = g["bar"], g["side"]
        if i < n - days:
            continue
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
            "moved_atr": float(side * (close[-1] - g["level"]) / a[-1]) if a[-1] > 0 else None,
            "proven": sig in proven, "edge": edges.get(sig),
            "draw": g.get("draw", "box"),
            "points": [[day[p[0]], p[1], p[2]] for p in g.get("points", [])],
            "box": ([day[g["box"][0]], day[g["box"][1]], g["box"][2], g["box"][3]]
                    if g.get("box") else None)})
    out.sort(key=lambda f: (not f["proven"], f["bars_ago"]))
    return out


def _proofs(con, asset):
    """{proven signal of the asset: the scope that proved it ("universe" = ALL, or its
    class)} from the last scan."""
    try:
        return dict(con.execute(
            "SELECT signal, scope FROM ta_signal_stats WHERE asset=? AND proven=1", (asset,)))
    except sqlite3.Error:
        try:        # a scan from before wave 4 has no scope
            return {s: "universe" for (s,) in con.execute(
                "SELECT signal FROM ta_signal_stats WHERE asset=? AND proven=1", (asset,))}
        except sqlite3.Error:
            return {}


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


def chart(asset, days=20, db_path=None):
    """{bars: [[date, o, c, l, h]], found: [...]} of one asset for the TA chart."""
    import ta_scan
    with closing(sqlite3.connect(_db(db_path))) as con:
        df = ta_scan._load_with_bench(con, asset)
        if df is None:
            return {"bars": [], "found": []}
        proven = _proofs(con, asset)
        edges = _edges_for(_edges(con), proven)
    d = signals_mod.prepare(df)
    has_vol = float((d["volume"] > 0).mean()) >= 0.9
    got = found_for(df, has_vol, days, proven, edges)
    # wide enough to show every found pattern from its first pivot, 10 bars of context
    first = min([p[0] for f in got for p in f["points"]] + [f["box"][0] for f in got if f["box"]],
                default=None)
    n = CHART_BARS
    if first is not None:
        n = max(n, int((d.index >= first).sum()) + 10)
    tail = d.tail(min(n, TAIL))
    return {"bars": [[str(t.date()), r.open, r.close, r.low, r.high] for t, r in tail.iterrows()],
            "found": got}


_CACHE = {"key": None, "rows": None, "busy": False, "error": None}
_LOCK = threading.Lock()


def _universe_key(con):
    try:
        scanned = con.execute("SELECT max(scanned_at) FROM ta_signal_stats").fetchone()[0]
    except sqlite3.Error:
        scanned = None
    return scanned, time.strftime("%Y-%m-%d %H")      # new bars arrive at most hourly


def _compute(db_path, key):
    import ta_scan
    from core.ta.data_check import clean_parts
    rows, ok, err = [], False, None
    try:
        with closing(sqlite3.connect(_db(db_path))) as con:
            edges = _edges(con)
            from config import FULL_ASSET_MAP
            for asset in FULL_ASSET_MAP:
                df = ta_scan._load_with_bench(con, asset)
                if df is None or len(df) < 260 or clean_parts(df)[0] is None:
                    continue       # too short, or refused by the scan as broken history
                d = signals_mod.prepare(df)
                has_vol = float((d["volume"] > 0).mean()) >= 0.9
                cls, proven = ta_scan._class_of(asset), _proofs(con, asset)
                for f in found_for(df, has_vol, max(WINDOWS), proven, _edges_for(edges, proven)):
                    rows.append({"asset": asset, "class": cls, **f})
        ok = True
    except Exception as e:      # shown on the page; the next request tries again
        err = f"{type(e).__name__}: {e}"
    finally:
        with _LOCK:         # a pass that failed (a locked database) is not kept as the answer
            _CACHE.update(busy=False, error=err, **({"key": key, "rows": rows} if ok else {}))


def last_error():
    return _CACHE["error"]


def found_universe(days=5, db_path=None, wait=False):
    """(rows of the last `days` bars over all assets, ready). Computed in a background
    thread once per scan and hour (about half a minute); until then ready is False."""
    with closing(sqlite3.connect(_db(db_path))) as con:
        key = (_db(db_path), *_universe_key(con))
    with _LOCK:
        fresh = _CACHE["key"] == key and _CACHE["rows"] is not None
        start = not fresh and not _CACHE["busy"]
        if start:
            _CACHE["busy"] = True
    if start:
        th = threading.Thread(target=_compute, args=(db_path, key), daemon=True, name="ta-found")
        th.start()
        if wait:
            th.join()
    with _LOCK:
        rows, ready = _CACHE["rows"], _CACHE["key"] == key
    if rows is None:
        return [], False
    return [r for r in rows if r["bars_ago"] < days], ready
