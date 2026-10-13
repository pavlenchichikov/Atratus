"""TA on the latest bar: what fired today, what is proven, and what the card shows."""
import sqlite3
from contextlib import closing

from core.ta import signals as signals_mod

TAIL = 450     # enough warm-up for SMA 200 and Ichimoku 52+26


def today_events(df, has_volume):
    d = signals_mod.prepare(df).tail(TAIL)
    if d.empty:
        return []
    last = signals_mod.signal_table(d, has_volume).iloc[-1]
    return [{"signal": k, "family": signals_mod.SIGNALS[k].family,
             "label": signals_mod.SIGNALS[k].label, "side": int(v)}
            for k, v in last.items() if v]


def suspended(record, drift):
    return len(record) >= 30 and drift is not None and sum(record) / len(record) < drift


def proven_events(db_path=None):
    """{asset: [proven, not suspended events of its latest journaled date]}."""
    import performance_tracker
    from core.track_record import DB_PATH
    out = {}
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            rows = con.execute(
                "SELECT l.asset, l.date, l.signal, l.side, s.horizon, s.hits, s.n, s.bar, "
                "(s.drift0 + s.drift1) / 2.0, s.q FROM ta_signal_log l "
                "JOIN (SELECT asset, max(date) AS d FROM ta_signal_log GROUP BY asset) m "
                "ON l.asset = m.asset AND l.date = m.d "
                "JOIN ta_signal_stats s ON s.asset = l.asset AND s.signal = l.signal "
                "AND s.horizon = l.horizon WHERE s.proven = 1").fetchall()
        except sqlite3.Error:
            return {}
    for asset, day, sig, side, h, hits, n, bar, drift, q in rows:
        rec = performance_tracker.ta_live_record(asset, sig, h)
        # live hit below the proof bar (drift AND break-even), not only below drift:
        # above drift but under break-even still loses after costs
        if suspended(rec, bar):
            continue
        out.setdefault(asset, []).append({
            "signal": sig, "label": signals_mod.SIGNALS[sig].label if sig in signals_mod.SIGNALS else sig,
            "side": side, "horizon": h, "hit": hits / n if n else None, "n": n, "bar": bar,
            "drift": drift, "q": q, "date": day})
    return out


def _db(db_path):
    from core.track_record import DB_PATH
    return db_path or DB_PATH


def today_counts(db_path=None, dates=None):
    """{asset: {up, down, proven}} for the events journaled on the asset's ticket
    date (`dates`), or on its latest journaled date when no dates are given. A day
    with no events must count nothing, not repeat the last day that had some.
    A signal counts as proven only on a horizon where it is proven and not suspended."""
    import performance_tracker
    with closing(sqlite3.connect(_db(db_path))) as con:
        try:
            rows = con.execute(
                "SELECT l.asset, l.date, l.signal, l.side, l.horizon, s.proven, s.bar "
                "FROM ta_signal_log l LEFT JOIN ta_signal_stats s ON s.asset = l.asset "
                "AND s.signal = l.signal AND s.horizon = l.horizon").fetchall()
        except sqlite3.Error:
            return {}
    if dates is None:
        dates = {}
        for asset, day, *_ in rows:
            dates[asset] = max(day, dates.get(asset, day))
    seen = {}
    for asset, day, sig, side, h, proven, bar in rows:
        if dates.get(asset) != day:
            continue
        key = (asset, sig, side)
        ok = bool(proven) and not suspended(performance_tracker.ta_live_record(asset, sig, h), bar)
        seen[key] = seen.get(key, False) or ok
    out = {}
    for (asset, _sig, side), ok in seen.items():
        c = out.setdefault(asset, {"up": 0, "down": 0, "proven": 0})
        c["up" if side > 0 else "down"] += 1
        c["proven"] += int(ok)
    return out


def proven_map(con, asset):
    """{(signal, horizon): mean drift} of every proven row of the asset, unlimited."""
    try:
        return {(s, h): dr for s, h, dr in con.execute(
            "SELECT signal, horizon, (drift0 + drift1) / 2.0 FROM ta_signal_stats "
            "WHERE asset=? AND proven=1", (asset,))}
    except sqlite3.Error:
        return {}


def asset_panel(asset, db_path=None):
    import performance_tracker
    import ta_scan
    from core.ta import levels as levels_mod
    from core.ta.indicators import atr
    out = {"events": [], "stats": [], "levels": [], "nearest": {"support": None, "resistance": None}}
    with closing(sqlite3.connect(_db(db_path))) as con:
        df = ta_scan._load(con, asset)
        if df is None:
            return out
        d = signals_mod.prepare(df)
        vol = float((d["volume"] > 0).mean()) >= 0.9
        try:
            stats = con.execute("SELECT signal, horizon, n, hits, bar, lower1, proven, "
                                "(drift0 + drift1) / 2.0 FROM ta_signal_stats WHERE asset=? "
                                "ORDER BY lower1 DESC LIMIT 15", (asset,)).fetchall()
            lstats = {k: (h, n, held, plc) for k, h, n, held, plc in con.execute(
                "SELECT kind, horizon, n, held, placebo FROM ta_level_stats "
                "WHERE asset=? AND proven=1", (asset,))}
            proven = proven_map(con, asset)
        except sqlite3.Error:
            stats, lstats, proven = [], {}, {}
    out["stats"] = [{"signal": s, "label": signals_mod.SIGNALS[s].label if s in signals_mod.SIGNALS else s,
                     "horizon": h, "n": n, "hit": hits / n if n else None, "bar": bar,
                     "lower": lo, "proven": bool(p), "drift": dr}
                    for s, h, n, hits, bar, lo, p, dr in stats]
    for e in today_events(d, vol):
        mine = {h: dr for (sig, h), dr in proven.items() if sig == e["signal"]}
        e["proven"] = bool(mine)
        e["suspended"] = any(suspended(performance_tracker.ta_live_record(asset, e["signal"], h), dr)
                             for h, dr in mine.items())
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
    return out
