"""Relative strength: where an asset's past year stands inside its own group.

Measured 2026-10-21 on market.db month-ends: each group ranked by the return over the
last 12 months skipping the latest one, the top third beat the bottom third over the
next month in every equity-like group (t: ETFS 4.06, RUS 3.35, INDICES 2.96, EU STOCKS
1.84, US STOCKS 1.63; the five as one book +0.50% a month, t 3.91, positive before 2016,
2016-21 and since 2022). FOREX, COMMODITIES and CRYPTO showed nothing and are not
ranked. An asset's own trend (long when its year was up) lost to plain holding in every
class, so this is a rank against the neighbours, not a direction call.

RUS is ranked on momentum and cheapness together (core.ru_value), the blend that earned
+2.49% a month against +1.17% for the group since 2022. Held as a book, the top third of
the five groups with equal weights earned +1.15% a month against +0.84% for holding all
(Sharpe 1.07 vs 0.74, worst drawdown -36% vs -44%, 2000-2026).

Book size: shrinking an equal-weight group book when its members' HAR range is high and
growing it when low lifted INDICES (Sharpe 1.05 -> 1.33, drawdown -33% -> -21%) and US
STOCKS (0.99 -> 1.09, -37% -> -26%) and cut EU STOCKS' drawdown (-36% -> -29%); it hurt
RUS, ETFS, commodities and crypto, so only SIZED groups get a size.

The ranking is a snapshot per closed month, written once by data_engine into the table
rel_strength, so the paper record below runs forward and is never recomputed.

    python -m core.rel_strength            # the latest ranking and the paper record
    python -m core.rel_strength --record   # write the last closed month if missing
"""
import argparse
import datetime as dt
import math
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "market.db")
TABLE = "rel_strength"
LOOKBACK, SKIP = 12, 1
MIN_GROUP = 6          # fewer ranked members than this and the group is skipped that month
SIZED = ("INDICES", "US STOCKS", "EU STOCKS")
SIZE_CAP = 2.0


def _group(asset_class):
    if asset_class.startswith("RUS"):
        return "RUS"
    if asset_class.startswith("US "):
        return "US STOCKS"
    if asset_class in ("EU STOCKS", "EU EXTRA"):
        return "EU STOCKS"
    if asset_class.endswith("ETFS"):
        return "ETFS"
    if asset_class in ("INDICES & MACRO", "EU INDICES", "WORLD INDICES"):
        return "INDICES"
    return None


def groups():
    """{asset: group} for every ranked asset; an asset listed twice keeps its first class."""
    import config
    seen, out = set(), {}
    for cls, assets in config.ASSET_TYPES.items():
        if cls == "TOP SIGNALS":
            continue
        for a in assets:
            if a in seen:
                continue
            seen.add(a)
            g = _group(cls)
            if g:
                out[a] = g
    return out


def _month_closes(con, asset, since):
    """Last weekday close of each month from `since` on, indexed by Period('M')."""
    from core.track_record import _table_name
    try:
        rows = con.execute('SELECT substr(Date, 1, 10), close FROM "%s" WHERE Date >= ? '
                           "ORDER BY Date" % _table_name(asset), (since,)).fetchall()
    except sqlite3.Error:
        return pd.Series(dtype=float)
    s = pd.Series([c for _, c in rows], index=pd.to_datetime([d for d, _ in rows]), dtype=float)
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[(s > 0) & (s.index.weekday < 5)]     # MOEX weekend rows are not month-ends of record
    return s.groupby(s.index.to_period("M")).last()


def last_closed_month(today=None):
    return pd.Period(today or dt.date.today(), "M") - 1


def _load_rm_month_map(con):
    """Causal month -> rel_model h=20/60 predictions map for (month, asset) -> {20: p, 60: p}."""
    rm_rows = {}
    for h_val in (20, 60):
        for tbl in ("rel_model_hist", "rel_model_log"):
            try:
                for dt_s, a_s, p_s in con.execute(
                    f"SELECT date, asset, prob FROM {tbl} WHERE h=? ORDER BY date", (h_val,)
                ).fetchall():
                    rm_rows.setdefault((str(dt_s)[:7], a_s), {})[h_val] = float(p_s)
            except Exception:
                pass
    return rm_rows


def _strength_rank_key(part, g, month_str, rm_rows):
    """Cross-sectional Strength key combining skip-2m momentum, 1m reversal, and causal rel_model h20/h60."""
    rk_12 = part.score.rank(pct=True).fillna(0.5)
    rk_12_2 = part.r12_2.rank(pct=True).fillna(rk_12) if "r12_2" in part.columns else rk_12
    rk_1m = 1.0 - part.r1m.rank(pct=True).fillna(0.5)
    if rm_rows:
        p20 = pd.Series([rm_rows.get((month_str, a), {}).get(20, np.nan) for a in part.asset], index=part.index)
        p60 = pd.Series([rm_rows.get((month_str, a), {}).get(60, np.nan) for a in part.asset], index=part.index)
        if p20.notna().sum() >= MIN_GROUP // 2 or p60.notna().sum() >= MIN_GROUP // 2:
            rk_20 = p20.rank(pct=True).fillna(0.5)
            rk_60 = p60.rank(pct=True).fillna(0.5)
            key = 0.35 * rk_12_2 + 0.15 * rk_1m + 0.25 * rk_20 + 0.25 * rk_60
        else:
            key = 0.55 * rk_12_2 + 0.25 * rk_12 + 0.20 * rk_1m
    else:
        key = 0.55 * rk_12_2 + 0.25 * rk_12 + 0.20 * rk_1m
    if g == "RUS" and part.value.notna().any():
        key = 0.65 * key + 0.35 * part.value.astype(float).fillna(0.5)
    return key


def snapshot(month=None, con=None, members=None):
    """[{asset, grp, score, rank, n, third, close}] ranked as of the close of `month`."""
    month = pd.Period(month, "M") if month else last_closed_month()
    members = members or groups()
    since = str((month - 2 * LOOKBACK).start_time.date())   # a fiscal year end can be 20 months back
    own = con is None
    con = con or sqlite3.connect(DB_PATH)
    try:
        rows, closes = [], {}
        for a, g in members.items():
            m = closes[a] = _month_closes(con, a, since)
            p0, p1, p2, p12 = (m.get(month - k) for k in (0, SKIP, 2, LOOKBACK))
            if p0 is None or p1 is None or p12 is None:
                continue
            r12_2 = (p2 / p12 - 1) if (p2 and p12 and p12 > 0) else (p1 / p12 - 1)
            rows.append({"asset": a, "grp": g, "score": p1 / p12 - 1, "r12_2": r12_2,
                         "r1m": p0 / p1 - 1 if p1 > 0 else np.nan, "close": float(p0)})
        from core import ru_value
        cheap = ru_value.scores(con, month, {r["asset"]: closes[r["asset"]] for r in rows if r["grp"] == "RUS"})
        rm_rows = _load_rm_month_map(con)
    finally:
        if own:
            con.close()
    out = []
    m_str = str(month)
    for g, part in pd.DataFrame(rows).groupby("grp") if rows else ():
        if len(part) < MIN_GROUP:
            continue
        part = part.assign(value=[cheap.get(a) if g == "RUS" else None for a in part.asset])
        key = _strength_rank_key(part, g, m_str, rm_rows)
        part = part.assign(key=key).sort_values(["key", "score"], ascending=False).reset_index(drop=True)
        n, k = len(part), max(2, len(part) // 3)
        for i, r in part.iterrows():
            out.append({"month": str(month), "asset": r.asset, "grp": g, "score": float(r.score),
                        "rank": i + 1, "n": n, "close": r.close,
                        "value": None if pd.isna(r.value) else float(r.value),
                        "third": "top" if i < k else "bottom" if i >= n - k else "mid"})
    return out


def book_size(con, members, until=None):
    """{grp: {"scale", "har_now", "har_median"}} for SIZED groups: the group's mean HAR
    range over its whole history divided by the latest, capped at SIZE_CAP. 0.8 means
    hold the group's book at 80% of its usual size."""
    from core.levels import HAR_INTERCEPT, HAR_WEIGHTS
    from core.track_record import _table_name
    out = {}
    for g in SIZED:
        hars = {}
        for a in (a for a, x in members.items() if x == g):
            try:
                d = pd.read_sql('SELECT substr(Date, 1, 10) AS d, high, low, close FROM "%s"' % _table_name(a),
                                con, index_col="d")
            except Exception:
                continue
            d.index = pd.to_datetime(d.index)
            d = d[~d.index.duplicated(keep="last")].sort_index()
            d = d[(d.index.weekday < 5) & (d.close > 0) & (d.high >= d.low)].dropna()
            if until is not None:
                d = d[d.index <= pd.Timestamp(until)]
            pc = d.close.shift(1)
            tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1) / d.close
            logs = [np.log(tr.rolling(w).mean().where(lambda x: x > 0)) for w in (1, 5, 22)]
            hars[a] = np.exp(HAR_INTERCEPT + sum(w * x for w, x in zip(HAR_WEIGHTS, logs)))
        if not hars:
            continue
        mean = pd.DataFrame(hars).sort_index()
        mean = mean[mean.notna().mean(axis=1) > 0.5].mean(axis=1).dropna()
        if len(mean) < 250:
            continue
        now, med = float(mean.iloc[-1]), float(mean.median())
        out[g] = {"scale": min(SIZE_CAP, med / now), "har_now": now, "har_median": med}
    return out


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (month TEXT, asset TEXT, grp TEXT, score REAL, "
                "rank INTEGER, n INTEGER, third TEXT, close REAL, written_at TEXT, "
                "PRIMARY KEY (month, asset))")
    if "value" not in {r[1] for r in con.execute(f"PRAGMA table_info({TABLE})")}:
        con.execute(f"ALTER TABLE {TABLE} ADD COLUMN value REAL")
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE}_size (month TEXT, grp TEXT, scale REAL, "
                "har_now REAL, har_median REAL, PRIMARY KEY (month, grp))")


def record(db_path=None, today=None, fetch=None):
    """Write the last closed month's ranking once, after refreshing the Smart-Lab
    pages it needs (about 20 minutes once a month). Returns (month, rows written).
    `fetch(con, assets)` is injectable so tests never reach the network."""
    month = last_closed_month(today)
    members = groups()
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        _ensure(con)
        if con.execute(f"SELECT 1 FROM {TABLE} WHERE month = ? LIMIT 1", (str(month),)).fetchone():
            return str(month), 0
        from core import ru_value
        (fetch or ru_value.fetch)(con, [a for a, g in members.items() if g == "RUS"])
        rows = snapshot(month, con, members)
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        con.executemany(f"INSERT INTO {TABLE} (month, asset, grp, score, rank, n, third, close, written_at, value) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [(r["month"], r["asset"], r["grp"], r["score"], r["rank"], r["n"],
                          r["third"], r["close"], stamp, r["value"]) for r in rows])
        found = book_size(con, members, until=month.end_time)
        con.executemany(f"INSERT OR REPLACE INTO {TABLE}_size VALUES (?,?,?,?,?)",
                        [(str(month), g, s["scale"], s["har_now"], s["har_median"]) for g, s in found.items()])
        con.commit()
    return str(month), len(rows)


def rebuild_log(db_path=None, log=print):
    """Recompute stored rel_strength ranks/thirds using skip-2m momentum, 1m reversal, and causal rel_model."""
    db = db_path or DB_PATH
    with closing(sqlite3.connect(db)) as con:
        _ensure(con)
        snap = pd.read_sql_query(f"SELECT month, asset, grp, score, close, value FROM {TABLE}", con)
        if snap.empty:
            return 0
        since = str((pd.Period(snap.month.min(), "M") - LOOKBACK - 1).start_time.date())
        closes = {a: _month_closes(con, a, since) for a in snap.asset.unique()}
        rm_rows = _load_rm_month_map(con)
    r1m, r12_2 = [], []
    for row in snap.itertuples():
        m = pd.Period(row.month, "M")
        c = closes.get(row.asset)
        p0 = c.get(m) if c is not None else None
        p1 = c.get(m - 1) if c is not None else None
        p2 = c.get(m - 2) if c is not None else None
        p12 = c.get(m - LOOKBACK) if c is not None else None
        r1m.append((p0 / p1 - 1) if (p0 and p1 and p1 > 0) else np.nan)
        r12_2.append((p2 / p12 - 1) if (p2 and p12 and p12 > 0) else float(row.score))
    snap["r1m"] = r1m
    snap["r12_2"] = r12_2
    updates = []
    for (m, g), part in snap.groupby(["month", "grp"]):
        if len(part) < MIN_GROUP:
            continue
        key = _strength_rank_key(part, g, m, rm_rows)
        part = part.assign(key=key).sort_values(["key", "score"], ascending=False).reset_index(drop=True)
        n, k = len(part), max(2, len(part) // 3)
        for i, r in part.iterrows():
            third = "top" if i < k else "bottom" if i >= n - k else "mid"
            updates.append((i + 1, n, third, m, r.asset))
    with closing(sqlite3.connect(db)) as con:
        con.executemany(f"UPDATE {TABLE} SET rank=?, n=?, third=? WHERE month=? AND asset=?", updates)
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("rel_strength")
    except Exception:
        pass
    if log:
        log("  rel_strength log rebuilt: %d rows across %d months" % (len(updates), int(snap.month.nunique())))
    return len(updates)


def sizes(db_path=None):
    """{grp: {"scale", "har_now", "har_median"}} of the newest stored month."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            q = (f"SELECT grp, scale, har_now, har_median FROM {TABLE}_size "
                 f"WHERE month = (SELECT max(month) FROM {TABLE}_size)")
            return {g: {"scale": s, "har_now": h, "har_median": m} for g, s, h, m in con.execute(q)}
        except sqlite3.Error:
            return {}


def latest(db_path=None):
    """{asset: row} of the newest stored month, {} before the first record."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            m = con.execute(f"SELECT max(month) FROM {TABLE}").fetchone()[0]
        except sqlite3.Error:
            return {}
        if not m:
            return {}
        cols = ("month", "asset", "grp", "score", "rank", "n", "third", "close", "value")
        q = f"SELECT {', '.join(cols)} FROM {TABLE} WHERE month = ?"
        return {r[1]: dict(zip(cols, r)) for r in con.execute(q, (m,))}


def paper(db_path=None, today=None):
    """The forward record: for each stored month, the next month's return of each
    group's top third against the group's average. A month still running is scored to
    the latest close and flagged. {"months": [...], "total": {...}}"""
    today_m = pd.Period(today or dt.date.today(), "M")
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            snap = pd.read_sql(f"SELECT month, asset, grp, third, close FROM {TABLE}", con)
        except Exception:
            return {"months": [], "total": None}
        if snap.empty:
            return {"months": [], "total": None}
        first = pd.Period(snap.month.min(), "M")
        closes = {a: _month_closes(con, a, str(first.start_time.date())) for a in snap.asset.unique()}
    months = []
    for m, part in snap.groupby("month"):
        nxt = pd.Period(m, "M") + 1
        if nxt > today_m:
            continue
        part = part.assign(r=[(closes[a].get(nxt) / c - 1) if closes[a].get(nxt) else None
                              for a, c in zip(part.asset, part.close)]).dropna(subset=["r"])
        part = part[part.r.abs() < 3]
        groups_ = []
        for g, x in part.groupby("grp"):
            top = x[x.third == "top"]
            if len(top) and len(x):
                groups_.append({"grp": g, "top": float(top.r.mean()), "avg": float(x.r.mean()),
                                "excess": float(top.r.mean() - x.r.mean()), "n_top": len(top)})
        if groups_:
            months.append({"month": str(nxt), "running": nxt == today_m, "groups": groups_,
                           "excess": sum(x["excess"] for x in groups_) / len(groups_)})
    done = [m["excess"] for m in months if not m["running"]]
    total = None
    if done:
        mean = sum(done) / len(done)
        sd = (sum((x - mean) ** 2 for x in done) / (len(done) - 1)) ** 0.5 if len(done) > 1 else None
        total = {"months": len(done), "mean": mean, "wins": sum(x > 0 for x in done),
                 "t": mean / sd * math.sqrt(len(done)) if sd else None}
    return {"months": months, "total": total}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args(argv)
    if args.record:
        print("  recorded %s: %d rows" % record())
    rows = latest()
    if not rows:
        print("  no ranking stored yet; run with --record")
        return
    month = next(iter(rows.values()))["month"]
    print("\n  RELATIVE STRENGTH as of the close of %s (12 months, skipping the last)" % month)
    by = pd.DataFrame(rows.values())
    for g, x in by.groupby("grp"):
        x = x.sort_values("rank")
        fmt = lambda part: ", ".join("%s %+.0f%%" % (a, 100 * s) for a, s in zip(part.asset, part.score))
        print("\n  %s (%d)" % (g, len(x)))
        print("    top third   : " + fmt(x[x.third == "top"]))
        print("    bottom third: " + fmt(x[x.third == "bottom"]))
    sz = sizes()
    if sz:
        print("\n  BOOK SIZE (hold each group's book at this share of its usual size this month)")
        for g, s in sorted(sz.items()):
            print("    %-10s %3.0f%%   (HAR range now %.2f%%, usual %.2f%%)" % (
                g, 100 * s["scale"], 100 * s["har_now"], 100 * s["har_median"]))
    rec = paper()
    print("\n  PAPER RECORD: top third of each group against the group's average, next month")
    if not rec["months"]:
        print("    nothing scored yet: the first month is scored once it has begun")
    for m in rec["months"]:
        print("    %s%s  %+.2f%%   %s" % (m["month"], " (running)" if m["running"] else "",
                                         100 * m["excess"], "  ".join("%s %+.1f" % (g["grp"], 100 * g["excess"])
                                                                      for g in m["groups"])))
    t = rec["total"]
    if t:
        print("    closed months %d, mean %+.2f%%, ahead in %d%s" % (
            t["months"], 100 * t["mean"], t["wins"], ", t %.2f" % t["t"] if t["t"] is not None else ""))


if __name__ == "__main__":
    main()
