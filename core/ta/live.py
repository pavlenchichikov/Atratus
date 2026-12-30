"""TA on the latest bar: what fired today, what is proven, and what the card shows."""
import os
import sqlite3
from contextlib import closing

from core.ta import signals as signals_mod

TAIL = 450     # enough warm-up for SMA 200 and Ichimoku 52+26


def today_events(df, has_volume, table=None):
    """Signals that fired on the latest bar. `table` is the signal table of the last TAIL
    bars when the caller already has it (the card builds it once for this and the overlay)."""
    if table is None:
        d = signals_mod.prepare(df).tail(TAIL)
        if d.empty:
            return []
        table = signals_mod.signal_table(d, has_volume)
    if table.empty:
        return []
    last = table.iloc[-1]
    return [{"signal": k, "family": signals_mod.SIGNALS[k].family,
             "label": signals_mod.SIGNALS[k].label, "side": int(v)}
            for k, v in last.items() if v]


def suspended(record, drift):
    return len(record) >= 30 and drift is not None and sum(record) / len(record) < drift


def pooled_suspended(record, sig, floor=0.48):
    """Non-system pooled signals (candles and chart patterns) are judged over the universe
    and have bar=None per asset; if their pooled live record across all assets reaches 30+
    matured outcomes with hit rate below `floor`, suspend them."""
    if not sig or sig.startswith("trend_"):
        return False
    s_obj = signals_mod.SIGNALS.get(sig)
    if s_obj is not None and s_obj.family == "system":
        return False
    return len(record) >= 30 and (sum(record) / len(record)) < floor


def live_below_bar(rec_asset, rec_pooled, sig, bar, min_n=3, floor=0.80):
    """High-precision live quality gate for proven non-trend signals: suspend early once an
    asset's (or pooled family's) live hit drops below max(bar, floor) after `min_n` matured outcomes."""
    if not sig or str(sig).startswith("trend_"):
        return False
    s_obj = signals_mod.SIGNALS.get(sig)
    if s_obj is not None and s_obj.family == "system":
        return False
    req = max(float(bar) if bar is not None else 0.0, float(floor))
    if len(rec_asset) >= min_n and (sum(rec_asset) / len(rec_asset)) < req:
        return True
    return bool(bar is None and len(rec_pooled) >= min_n and (sum(rec_pooled) / len(rec_pooled)) < float(floor))


_POOLED_LIVE_CACHE = {"key": None, "data": {}}


def _pooled_live_records(con, keys):
    """{(signal, horizon): [bool, ...]} of matured live outcomes across all assets for pooled keys."""
    if not keys:
        return {}
    # Cache the full matured pooled map per (db_file, mtime) so repeated /asset/* opens are O(1)
    try:
        db_row = con.execute("PRAGMA database_list").fetchone()
        db_file = db_row[2] if db_row and len(db_row) > 2 else ""
        cache_key = (db_file, os.path.getmtime(db_file)) if db_file and os.path.exists(db_file) else None
    except Exception:
        cache_key = None

    if cache_key is not None and _POOLED_LIVE_CACHE["key"] == cache_key:
        full = _POOLED_LIVE_CACHE["data"]
        return {k: full[k] for k in keys if k in full}

    if cache_key is not None:
        full = {}
        try:
            for sig, h, c in con.execute(
                "SELECT signal, horizon, correct FROM ta_signal_log "
                "WHERE correct IS NOT NULL ORDER BY date"
            ):
                full.setdefault((sig, h), []).append(bool(c))
        except sqlite3.Error:
            return {}
        _POOLED_LIVE_CACHE["key"] = cache_key
        _POOLED_LIVE_CACHE["data"] = full
        return {k: full[k] for k in keys if k in full}

    sigs = sorted({k[0] for k in keys})
    out = {}
    try:
        for sig, h, c in con.execute(
            "SELECT signal, horizon, correct FROM ta_signal_log WHERE correct IS NOT NULL "
            "AND signal IN (%s) ORDER BY date" % ",".join("?" * len(sigs)),
            sigs,
        ):
            if (sig, h) in keys:
                out.setdefault((sig, h), []).append(bool(c))
    except sqlite3.Error:
        return {}
    return out


def proven_events(db_path=None):
    """{asset: [proven, not suspended events of its latest journaled date]}."""
    import performance_tracker
    from core.track_record import DB_PATH
    out = {}
    sql = ("SELECT l.asset, l.date, l.signal, l.side, s.horizon, s.hits, s.n, s.bar, "
           "(s.drift0 + s.drift1) / 2.0, s.q, %s FROM ta_signal_log l "
           "JOIN (SELECT asset, max(date) AS d FROM ta_signal_log GROUP BY asset) m "
           "ON l.asset = m.asset AND l.date = m.d "
           "JOIN ta_signal_stats s ON s.asset = l.asset AND s.signal = l.signal "
           "AND s.horizon = l.horizon WHERE s.proven = 1")
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            rows = con.execute(sql % "s.evidence").fetchall()
        except sqlite3.Error:
            try:        # a scan from before wave 4 has no evidence column
                rows = con.execute(sql % "NULL").fetchall()
            except sqlite3.Error:
                return {}
        pooled_keys = {(sig, h) for _a, _d, sig, _sd, h, _ht, _n, bar, *_ in rows
                       if bar is None and not sig.startswith("trend_")}
        pooled_live = _pooled_live_records(con, pooled_keys)
    for asset, day, sig, side, h, hits, n, bar, drift, q, evidence in rows:
        rec = performance_tracker.ta_live_record(asset, sig, h)
        # live hit below the proof bar (drift AND break-even), not only below drift:
        # above drift but under break-even still loses after costs. A pooled row has no
        # bar (NULL): a trend system's hit is low by nature, so it is never suspended here
        if suspended(rec, bar):
            continue
        if bar is None and pooled_suspended(pooled_live.get((sig, h), []), sig):
            continue
        if live_below_bar(rec, pooled_live.get((sig, h), []), sig, bar):
            continue
        out.setdefault(asset, []).append({
            "signal": sig, "label": signals_mod.SIGNALS[sig].label if sig in signals_mod.SIGNALS else sig,
            "side": side, "horizon": h, "hit": hits / n if n else None, "n": n, "bar": bar,
            "drift": drift, "q": q, "date": day, "evidence": evidence})
    return out


def trend_panel(asset, db_path=None, df=None):
    """Every trend system and filter on this asset: today's state (side, since, the close
    that ends it) and the pooled verdict of its class (ALL when the class is too small)."""
    import ta_scan
    from core.ta import trend
    from core.ta.data_check import clean_parts
    with closing(sqlite3.connect(_db(db_path))) as con:
        if df is None:
            df = ta_scan._load(con, asset)
        try:
            stats = {(sc, sy): (k, sh, b, md, bmd, low, pr) for sc, sy, k, sh, b, md, bmd, low, pr in con.execute(
                "SELECT scope, system, kind, sharpe, bench, maxdd, bench_maxdd, sharpe_low_cost, "
                "proven FROM ta_trend_stats")}
        except sqlite3.Error:
            stats = {}
    if df is None or len(df) < 260:
        return []
    full, _start, _status = clean_parts(df)
    if full is None:
        stats = {}          # refused by the scan: states only, no verdict it never earned
    close = signals_mod.prepare(full if full is not None else df)["close"]
    cls = ta_scan._class_of(asset)
    out = []
    for name, (label, _fn) in trend.ALL.items():
        scope = cls if (cls, name) in stats else "ALL"
        kind, sh, b, md, bmd, low, pr = stats.get((scope, name), (None,) * 7)
        out.append({"system": name, "label": label, "kind": kind or (
                    "filter" if name in trend.FILTERS else "edge"), **trend.state(close, name),
                    "scope": scope if (scope, name) in stats else None, "sharpe": sh, "bench": b,
                    "maxdd": md, "bench_maxdd": bmd, "sharpe_low_cost": low, "proven": bool(pr)})
    out.sort(key=lambda r: (not r["proven"], r["kind"] != "edge", -(r["sharpe"] or -9)))
    return out


def _db(db_path):
    from core.track_record import DB_PATH
    return db_path or DB_PATH


def today_counts(db_path=None, dates=None):
    """{asset: {up, down, proven}} for the events journaled on the asset's ticket
    date (`dates`), or on its latest journaled date when no dates are given. A day
    with no events must count nothing, not repeat the last day that had some.
    A signal counts as proven only on a horizon where it is proven and not suspended."""
    # two plain reads joined here: the SQL join looked every journal row up among its asset's
    # ~500 stats rows (1.6 s on four journaled days), and the journal grows by a day a run
    days = sorted(set(dates.values())) if dates else []
    with closing(sqlite3.connect(_db(db_path))) as con:
        try:
            log = con.execute(
                "SELECT asset, date, signal, side, horizon FROM ta_signal_log"
                + (" WHERE date IN (%s)" % ",".join("?" * len(days)) if days else ""), days).fetchall()
        except sqlite3.Error:
            return {}
        try:
            bars = {(a, s, h): b for a, s, h, b in con.execute(
                "SELECT asset, signal, horizon, bar FROM ta_signal_stats WHERE proven=1")}
        except sqlite3.Error:
            bars = {}
        rows = [(a, day, sig, side, h, (a, sig, h) in bars, bars.get((a, sig, h)))
                for a, day, sig, side, h in log]
        if dates is None:
            dates = {}
            for asset, day, *_ in rows:
                dates[asset] = max(day, dates.get(asset, day))
        rows = [r for r in rows if dates.get(r[0]) == r[1]]
        # every proven key's matured outcomes in ONE read: a ta_live_record per key opened a
        # connection and scanned the journal each time (88 keys, ~7 s per Today visit)
        need = {(a, sig, h) for a, _d, sig, _s, h, proven, _b in rows if proven}
        pooled_keys = {(sig, h) for _a, _d, sig, _s, h, proven, bar in rows
                       if proven and bar is None and not sig.startswith("trend_")}
        pooled_live = _pooled_live_records(con, pooled_keys)
        live = {}
        if need:
            for a, sig, h, c in con.execute(
                    "SELECT asset, signal, horizon, correct FROM ta_signal_log WHERE correct IS NOT NULL "
                    "AND asset IN (%s) ORDER BY date" % ",".join("?" * len({k[0] for k in need})),
                    sorted({k[0] for k in need})):
                if (a, sig, h) in need:
                    live.setdefault((a, sig, h), []).append(bool(c))
    seen = {}
    for asset, day, sig, side, h, proven, bar in rows:
        key = (asset, sig, side)
        rec_a = live.get((asset, sig, h), [])
        rec_p = pooled_live.get((sig, h), [])
        is_susp = (suspended(rec_a, bar)
                   or (bar is None and pooled_suspended(rec_p, sig))
                   or live_below_bar(rec_a, rec_p, sig, bar))
        ok = bool(proven) and not is_susp
        seen[key] = seen.get(key, False) or ok
    out = {}
    for (asset, _sig, side), ok in seen.items():
        c = out.setdefault(asset, {"up": 0, "down": 0, "proven": 0})
        c["up" if side > 0 else "down"] += 1
        c["proven"] += int(ok)
    return out


def proven_map(con, asset):
    """{(signal, horizon): proof bar} of every proven row of the asset, unlimited. The bar
    (drift AND break-even) is what live suspension compares with, as in proven_events;
    a pooled row's bar is NULL and never suspends."""
    try:
        return {(s, h): b for s, h, b in con.execute(
            "SELECT signal, horizon, bar FROM ta_signal_stats "
            "WHERE asset=? AND proven=1", (asset,))}
    except sqlite3.Error:
        return {}


_PANEL_MEMO: dict = {}
_PANEL_MEMO_MAX = 48


def asset_panel(asset, db_path=None):
    """asset_panel memoised per (asset, scan database state): the panel is ~1 s of pure
    pandas work and only changes when the scan or the bars do."""
    import copy
    import os
    path = _db(db_path)
    try:
        st = os.stat(path)
        key = (asset, path, st.st_mtime_ns, st.st_size)
    except OSError:
        return _asset_panel(asset, db_path)
    hit = _PANEL_MEMO.get(key)
    if hit is None:
        hit = _asset_panel(asset, db_path)
        for k in [k for k in _PANEL_MEMO if k[:2] == key[:2]]:
            _PANEL_MEMO.pop(k, None)
        if len(_PANEL_MEMO) >= _PANEL_MEMO_MAX:
            _PANEL_MEMO.pop(next(iter(_PANEL_MEMO)), None)
        _PANEL_MEMO[key] = hit
    return copy.deepcopy(hit)


def _asset_panel(asset, db_path=None):
    import ta_scan
    from core.ta import levels as levels_mod
    from core.ta.indicators import atr
    out = {"events": [], "stats": [], "levels": [], "nearest": {"support": None, "resistance": None}}
    with closing(sqlite3.connect(_db(db_path))) as con:
        df = ta_scan._load_with_bench(con, asset)
        if df is None:
            return out
        d = signals_mod.prepare(df)
        vol = float((d["volume"] > 0).mean()) >= 0.9
        # one signal table of the last TAIL bars for today's events and for the chart overlay
        sig_table = signals_mod.signal_table(d.tail(TAIL), vol)
        ev_list = today_events(d, vol, sig_table)
        fired_sigs = {e["signal"] for e in ev_list}
        try:
            stats = con.execute("SELECT signal, horizon, n, hits, bar, lower1, proven, "
                                "(drift0 + drift1) / 2.0 FROM ta_signal_stats WHERE asset=? "
                                "ORDER BY lower1 DESC LIMIT 15", (asset,)).fetchall()
            lstats = {k: (h, n, held, plc) for k, h, n, held, plc in con.execute(
                "SELECT kind, horizon, n, held, placebo FROM ta_level_stats "
                "WHERE asset=? AND proven=1", (asset,))}
            proven = proven_map(con, asset)
            # Only fetch live records for signals that actually fired today
            fired_proven = {(sig, h): bar for (sig, h), bar in proven.items() if sig in fired_sigs}
            pooled_keys = {(sig, h) for (sig, h), bar in fired_proven.items()
                           if bar is None and not sig.startswith("trend_")}
            pooled_live = _pooled_live_records(con, pooled_keys) if pooled_keys else {}
            asset_live = {}
            if fired_proven:
                for sig, h, c in con.execute(
                    "SELECT signal, horizon, correct FROM ta_signal_log "
                    "WHERE asset=? AND correct IS NOT NULL ORDER BY date",
                    (asset,),
                ):
                    if (sig, h) in fired_proven:
                        asset_live.setdefault((sig, h), []).append(bool(c))
        except sqlite3.Error:
            stats, lstats, proven, pooled_live, asset_live = [], {}, {}, {}, {}
    out["stats"] = [{"signal": s, "label": signals_mod.SIGNALS[s].label if s in signals_mod.SIGNALS else s,
                     "horizon": h, "n": n, "hit": hits / n if n else None, "bar": bar,
                     "lower": lo, "proven": bool(p), "drift": dr}
                    for s, h, n, hits, bar, lo, p, dr in stats]
    for e in ev_list:
        mine = {h: bar for (sig, h), bar in proven.items() if sig == e["signal"]}
        e["proven"] = bool(mine)
        e["suspended"] = any(
            suspended(asset_live.get((e["signal"], h), []), bar)
            or (bar is None and pooled_suspended(pooled_live.get((e["signal"], h), []), e["signal"]))
            for h, bar in mine.items()
        )
        out["events"].append(e)
    tail = d.tail(TAIL)
    table = levels_mod.level_table(tail, vol)
    a = float(atr(tail.high, tail.low, tail.close).iloc[-1])
    close = float(tail.close.iloc[-1])
    for kind, per_bar in table.items():
        for price in per_bar[-1]:
            if abs(price - close) <= 3 * a:
                side = "support" if price < close else "resistance"
                out["levels"].append({"kind": kind, "label": levels_mod.LEVEL_KINDS[kind],
                                      "price": price, "side": side, "proven": kind in lstats})
                if kind in lstats:
                    cur = out["nearest"][side]
                    _h, n, held, plc = lstats[kind]
                    if cur is None or abs(price - close) < abs(cur[0] - close):
                        out["nearest"][side] = (price, kind, held / n if n else None, plc)
    out["levels"].sort(key=lambda x: abs(x["price"] - close))
    # the card's own levels (with their proof flag by kind), not a second computation
    ov = overlay_for(df, vol, {sig for (sig, _h) in proven}, with_levels=False, table=sig_table, prepared=d)
    ov["levels"] = [{"price": lv_["price"], "label": lv_["label"], "proven": lv_["proven"]}
                    for lv_ in out["levels"]]
    out["overlay"] = ov
    if "df" in getattr(getattr(trend_panel, "__code__", None), "co_varnames", ()):
        out["trend"] = trend_panel(asset, db_path, df=df)
    else:
        out["trend"] = trend_panel(asset, db_path)
    return out


OVERLAY_BARS = 120


def overlay_for(df, has_volume, proven, with_levels=True, table=None, prepared=None):
    """Levels within 3 ATR of the last close and recent events of proven signals."""
    from core.ta import levels as levels_mod
    from core.ta.indicators import atr
    d = (signals_mod.prepare(df) if prepared is None else prepared).tail(TAIL)
    out = {"levels": [], "events": []}
    if d.empty:
        return out
    if table is None:
        table = signals_mod.signal_table(d, has_volume)
    recent = table.tail(OVERLAY_BARS)
    for name in sorted(proven):
        if name not in recent:
            continue
        for day, side in recent[name][recent[name] != 0].items():
            out["events"].append({"date": str(day.date()), "side": int(side),
                                  "label": signals_mod.SIGNALS[name].label})
    if not with_levels:
        return out
    a = float(atr(d.high, d.low, d.close).iloc[-1])
    close = float(d.close.iloc[-1])
    for kind, per_bar in levels_mod.level_table(d, has_volume).items():
        for price in per_bar[-1]:
            if abs(price - close) <= 3 * a:
                out["levels"].append({"price": float(price), "label": levels_mod.LEVEL_KINDS[kind],
                                      "proven": False})
    return out


def universe_summary(db_path=None):
    out = {"signals": [], "levels": [], "trend": [], "patterns": [], "scanned_at": None}
    with closing(sqlite3.connect(_db(db_path))) as con:
        try:
            # proven counts ASSETS; "best" lists proven asset:horizon, strongest recent half first.
            # "best" comes from one ranked read: a subquery per signal walked all 420k rows
            # once per signal (15 s for the tab, 0.7 s now)
            def best_of(table, key):
                got = {}
                for k, x in con.execute(
                        f"SELECT {key}, x FROM (SELECT {key}, asset || ':' || horizon AS x, ROW_NUMBER() "
                        f"OVER (PARTITION BY {key} ORDER BY lower1 DESC) AS rn FROM {table} "
                        "WHERE proven = 1) WHERE rn <= 3 ORDER BY rn"):
                    got.setdefault(k, []).append(x)
                return got
            top = best_of("ta_signal_stats", "signal")
            sig = [(*r, ",".join(top.get(r[0], [])) or None) for r in con.execute(
                "SELECT signal, family, count(DISTINCT asset), count(*), "
                "count(DISTINCT CASE WHEN proven = 1 THEN asset END), "
                "avg(CASE WHEN n >= 30 THEN 1.0 * hits / n - bar END) "
                "FROM ta_signal_stats GROUP BY signal, family ORDER BY 5 DESC, 6 DESC")]
            top = best_of("ta_level_stats", "kind")
            lvl = [(*r, ",".join(top.get(r[0], [])) or None) for r in con.execute(
                "SELECT kind, count(DISTINCT asset), "
                "count(DISTINCT CASE WHEN proven = 1 THEN asset END), "
                "avg(CASE WHEN n >= 30 THEN 1.0 * held / n - placebo END) "
                "FROM ta_level_stats GROUP BY kind ORDER BY 3 DESC, 4 DESC")]
            out["scanned_at"] = con.execute("SELECT max(scanned_at) FROM ta_signal_stats").fetchone()[0]
        except sqlite3.Error:
            return out
    with closing(sqlite3.connect(_db(db_path))) as con:
        try:
            cols = ("scope", "system", "kind", "label", "n_assets", "sharpe", "sharpe0", "sharpe1",
                    "bench", "bench0", "bench1", "maxdd", "bench_maxdd", "sharpe_low_cost", "q", "proven")
            out["trend"] = [dict(zip(cols, r)) for r in con.execute(
                "SELECT %s FROM ta_trend_stats ORDER BY proven DESC, scope = 'ALL' DESC, sharpe - bench DESC"
                % ", ".join(cols))]
            pcols = ("signal", "label", "n", "edge", "edge0", "edge1", "hit", "placebo_hit", "q", "proven",
                     "proven_by", "shrunk", "kind", "scope")
            have = {c[1] for c in con.execute("PRAGMA table_info(ta_pattern_stats)")}
            pcols = tuple(c for c in pcols if c in have)      # a wave-4 table lacks the newer ones
            rows = [dict(zip(pcols, r)) for r in con.execute(
                "SELECT %s FROM ta_pattern_stats ORDER BY proven DESC, edge DESC" % ", ".join(pcols))]
            # a class row is shown only where it proves something all assets do not
            out["patterns"] = [r for r in rows if r.get("scope", "ALL") == "ALL" or r["proven"]]
        except sqlite3.Error:
            pass            # a scan from before wave 4
    from core.ta import levels as levels_mod
    for name, fam, assets, tested, proven, edge, best in sig:
        out["signals"].append({"name": name, "family": fam, "assets": assets, "tested": tested,
                               "proven": proven or 0, "edge": edge,
                               "label": signals_mod.SIGNALS[name].label if name in signals_mod.SIGNALS else name,
                               "best": (best or "").split(",")[:3] if best else []})
    for kind, assets, proven, edge, best in lvl:
        out["levels"].append({"kind": kind, "label": levels_mod.LEVEL_KINDS.get(kind, kind),
                              "assets": assets, "proven": proven or 0, "edge": edge,
                              "best": (best or "").split(",")[:3] if best else []})
    return out
