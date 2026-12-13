"""Hourly Model Recommendations & Fact Reconciliation Engine (`core/hourly_tracker.py`).

Provides:
  1. Hourly Recommendations Logging: Captures real-time RL (DPG + IQL + 1H Stopping) and
     ensemble model recommendations on every 1-hour bar after each data update.
  2. Fact Reconciliation: Once subsequent 1-hour and session bars close,
     automatically evaluates the recommendation against actual price movements, calculating
     hits, misses, and realized directional return in basis points (bp).
  3. Model Productivity Analytics: Calculates Hit Rate %, Miss Rate %, mean alpha bp,
     breakdown by algorithm (RL 1H Stopping, DPG, IQL, Ensemble) and asset class.
"""
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKET_DB = os.path.join(ROOT, "market.db")
INTRADAY_DB = os.path.join(ROOT, "intraday.db")


def _connect_db(path=None, ro=False):
    db = path or MARKET_DB
    p = Path(os.path.abspath(db))
    if ro and p.exists():
        try:
            return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
        except sqlite3.Error:
            pass
    return sqlite3.connect(str(p))


def ensure_hourly_tables(con):
    """Create `hourly_recommendations_log` and indexes if not present."""
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS hourly_recommendations_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                date TEXT,
                asset TEXT,
                cat TEXT,
                price REAL,
                consensus TEXT,
                side INTEGER,
                dpg_action TEXT,
                iql_action TEXT,
                intraday_decision TEXT,
                wait_adv_bp REAL,
                raw_prob REAL,
                target_price REAL,
                stop_price REAL,
                next_1h_price REAL,
                next_1h_ret REAL,
                session_close_price REAL,
                session_ret REAL,
                hit INTEGER,
                pnl_bp REAL,
                evaluated_at TEXT,
                UNIQUE(asset, ts)
            );
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_hr_asset_ts ON hourly_recommendations_log (asset, ts);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_hr_hit ON hourly_recommendations_log (hit);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_hr_date ON hourly_recommendations_log (date);")
        con.commit()
    except sqlite3.OperationalError:
        pass


def _has_hourly_table(con):
    try:
        r = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hourly_recommendations_log'").fetchone()
        return bool(r)
    except sqlite3.Error:
        return False


def _normalize_iso_ts(ts_str):
    if not ts_str:
        return None
    s = str(ts_str).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T")
    if len(s) == 16:  # YYYY-MM-DDTHH:MM
        s += ":00"
    if "+00:00" not in s and "Z" not in s and len(s) == 19:
        s += "+00:00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return s


def record_live_hourly_recommendations(recs=None, db_path=None):
    """Capture current hourly recommendations from `build_live_rl_recommendations()`."""
    if recs is None:
        from core import rl_recommendations as rlr
        recs = rlr.build_live_rl_recommendations(db_path=db_path)
    if not recs:
        return 0

    mkt_db = db_path or MARKET_DB
    saved = 0
    with closing(_connect_db(mkt_db)) as con:
        ensure_hourly_tables(con)
        rows_to_insert = []
        for asset, r in recs.items():
            intra = r.get("intraday") or {}
            raw_ts = intra.get("last_ts")
            price = intra.get("last_price") or r.get("close")
            if not raw_ts or not price or price <= 0:
                continue

            iso_ts = _normalize_iso_ts(raw_ts)
            day = iso_ts[:10]
            cat = str(r.get("cat") or "other").lower()
            consensus = str(r.get("consensus") or "FLAT")
            side = int(r.get("side") or 0)
            if side == 0 or consensus in ("CONFLICT", "FLAT", "EXIT"):
                continue

            dpg = r.get("dpg") or {}
            iql = r.get("iql") or {}

            dpg_act = str(dpg.get("action") or "-")
            iql_act = str(iql.get("action") or "-")
            decision = str(intra.get("decision") or "NO 1H BARS")
            if decision not in ("WAIT PULLBACK", "EXECUTE NOW"):
                continue
            wait_adv = float(intra.get("wait_adv_bp") or 0.0)
            raw_prob = float(r.get("prob") or 0.5)

            target = float(price * (1.0 + side * 0.02)) if side != 0 else None
            stop = float(price * (1.0 - side * 0.015)) if side != 0 else None

            rows_to_insert.append((
                iso_ts, day, asset, cat, price, consensus, side,
                dpg_act, iql_act, decision, wait_adv, raw_prob,
                target, stop,
            ))

        if rows_to_insert:
            cur = con.executemany("""
                INSERT OR IGNORE INTO hourly_recommendations_log (
                    ts, date, asset, cat, price, consensus, side,
                    dpg_action, iql_action, intraday_decision, wait_adv_bp, raw_prob,
                    target_price, stop_price
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows_to_insert)
            con.commit()
            saved = cur.rowcount

    return saved


def reconcile_hourly_outcomes(db_path=None, intraday_db_path=None, max_rows=10000):
    """Reconcile pending hourly recommendations with actual subsequent 1-hour and session bars."""
    mkt_db = db_path or MARKET_DB
    intra_db = intraday_db_path or INTRADAY_DB

    if not os.path.exists(intra_db):
        return 0

    with closing(_connect_db(mkt_db)) as con:
        ensure_hourly_tables(con)
        pending = con.execute("""
            SELECT id, ts, date, asset, price, side, intraday_decision, wait_adv_bp, target_price, stop_price
            FROM hourly_recommendations_log
            WHERE hit IS NULL
            ORDER BY id ASC
            LIMIT ?
        """, (max_rows,)).fetchall()

    if not pending:
        return 0

    # Group pending rows by asset for batched SQLite lookup
    by_asset = {}
    for row in pending:
        by_asset.setdefault(row[3], []).append(row)

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    updates = []

    with closing(_connect_db(intra_db, ro=True)) as con_intra:
        for asset, asset_rows in by_asset.items():
            min_ts = min(r[1] for r in asset_rows)
            # Fetch bars from min_ts onward
            bars = con_intra.execute("""
                SELECT ts, open, high, low, close
                FROM bars_1h
                WHERE asset = ? AND ts >= ?
                ORDER BY ts ASC
            """, (asset, min_ts)).fetchall()

            if not bars:
                continue

            # Map ts -> (close, high, low)
            bar_map = {b[0]: (float(b[4]), float(b[2]), float(b[3])) for b in bars if b[4] is not None}
            ts_sorted = sorted(bar_map.keys())

            for r_id, r_ts, r_date, r_asset, price, side, decision, wait_adv, target, stop in asset_rows:
                # Find the bar immediately following r_ts
                subsequent = [t for t in ts_sorted if t > r_ts]
                if not subsequent:
                    continue

                next_ts = subsequent[0]
                next_close, next_hi, next_lo = bar_map[next_ts]
                next_ret = float(next_close / price - 1.0) if price and price > 0 else 0.0

                # Evaluate outcome
                hit = None
                pnl_bp = 0.0

                if side != 0:
                    dir_ret = side * next_ret
                    if decision == "WAIT PULLBACK":
                        # Model advised waiting because an intraday pullback was expected:
                        # For BUY (side=+1): pullback means next price dipped lower (better entry) -> HIT!
                        # For SELL (side=-1): pullback means next price bounced higher (better entry) -> HIT!
                        if side > 0:
                            pullback_occurred = (next_close < price) or (next_lo < price * 0.998)
                        else:
                            pullback_occurred = (next_close > price) or (next_hi > price * 1.002)
                        hit = 1 if pullback_occurred else 0
                        saved_ret = max(-dir_ret, 0.002) if pullback_occurred else -dir_ret
                        pnl_bp = round(saved_ret * 10000.0, 1)
                    else:
                        # EXECUTE NOW or active trade leg: skip zero-move flat bars
                        if dir_ret == 0.0:
                            continue
                        hit = 1 if dir_ret > 0.0 else 0
                        pnl_bp = round(dir_ret * 10000.0, 1)
                else:
                    # FLAT / EXIT: staying out is a hit if market was choppy/negative or move was small
                    hit = 1 if abs(next_ret) < 0.003 else 0
                    pnl_bp = 0.0

                # Check if session close exists (last bar with same date prefix)
                same_day_sub = [t for t in subsequent if t.startswith(r_date)]
                sess_close = bar_map[same_day_sub[-1]][0] if same_day_sub else next_close
                sess_ret = float(sess_close / price - 1.0) if price and price > 0 else 0.0

                updates.append((
                    next_close, round(next_ret, 6),
                    sess_close, round(sess_ret, 6),
                    hit, pnl_bp, now_iso, r_id
                ))

    reconciled = 0
    if updates:
        with closing(_connect_db(mkt_db)) as con:
            cur = con.executemany("""
                UPDATE hourly_recommendations_log
                SET next_1h_price = ?, next_1h_ret = ?,
                    session_close_price = ?, session_ret = ?,
                    hit = ?, pnl_bp = ?, evaluated_at = ?
                WHERE id = ?
            """, updates)
            con.commit()
            reconciled = cur.rowcount

    return reconciled


def rebuild_hourly_precision_filter(db_path=None, intraday_db_path=None, log=print):
    """Apply the causal 1H RL precision gates to hourly_recommendations_log, pruning rejected non-setups."""
    import numpy as np

    from core import rl_recommendations as rlr

    mkt_db = db_path or MARKET_DB
    intra_db = intraday_db_path or INTRADAY_DB
    if not os.path.exists(intra_db):
        return 0, 0

    with closing(_connect_db(mkt_db)) as con:
        ensure_hourly_tables(con)
        rows = con.execute(
            "SELECT id, ts, asset, consensus, side, intraday_decision, wait_adv_bp "
            "FROM hourly_recommendations_log"
        ).fetchall()
    if not rows:
        return 0, 0

    by_asset = {}
    for r in rows:
        by_asset.setdefault(r[2], []).append(r)

    keep_ids = set()
    with closing(_connect_db(intra_db, ro=True)) as con_i:
        for asset, a_rows in by_asset.items():
            if asset in rlr.SKIP_RL_DIRECTIONAL:
                continue
            bars = con_i.execute(
                "SELECT ts, high, low, close FROM bars_1h WHERE asset = ? ORDER BY ts ASC",
                (asset,),
            ).fetchall()
            if len(bars) < 5:
                continue
            ts_idx = {b[0]: idx for idx, b in enumerate(bars)}
            hi = np.array([b[1] or b[3] for b in bars], dtype=float)
            lo = np.array([b[2] or b[3] for b in bars], dtype=float)
            cl = np.array([b[3] for b in bars], dtype=float)
            for rid, r_ts, _a, cons, side, dec, wait_adv in a_rows:
                i = ts_idx.get(r_ts)
                if i is None or i < 4 or cl[i] <= 0:
                    continue
                rng1h = (hi[i] - lo[i]) / cl[i]
                r1h = cl[i] / cl[i - 1] - 1.0 if cl[i - 1] > 0 else 0.0
                r3h = cl[i] / cl[i - 3] - 1.0 if cl[i - 3] > 0 else 0.0
                s = int(side or 0)
                w_bp = float(wait_adv or 0.0)
                dir_r3h = s * r3h
                is_wp = (
                    dec == "WAIT PULLBACK"
                    and s != 0
                    and cons not in ("CONFLICT", "FLAT", "EXIT")
                    and w_bp >= rlr.WAIT_MIN_ADV_BP
                    and rng1h >= rlr.WAIT_MIN_RNG1H
                    and dir_r3h >= rlr.WAIT_MAX_ADVERSE_DIR_R3H
                )
                is_ex_dir = (
                    (s == 1 and r3h <= rlr.EXEC_MAX_DIR_R3H and r1h <= rlr.EXEC_MAX_DIR_R1H)
                    or (s == -1 and r3h >= rlr.EXEC_SHORT_MIN_R3H and r1h <= rlr.EXEC_SHORT_MAX_R1H)
                )
                strong_cons = (
                    cons in ("STRONG LONG", "STRONG SHORT", "LONG (Session)", "SHORT (Session)")
                    or cons.startswith(("RL LONG", "RL SHORT"))
                )
                is_ex = (
                    dec == "EXECUTE NOW"
                    and strong_cons
                    and s != 0
                    and is_ex_dir
                    and w_bp <= rlr.EXEC_MAX_WAIT_ADV_BP
                )
                if is_wp or is_ex:
                    keep_ids.add(rid)

    drop_ids = [(r[0],) for r in rows if r[0] not in keep_ids]
    with closing(_connect_db(mkt_db)) as con:
        if drop_ids:
            con.executemany("DELETE FROM hourly_recommendations_log WHERE id = ?", drop_ids)
            con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("rl_recommendations")
    except Exception:
        pass
    if log:
        log("  hourly_recommendations_log filtered: %d high-precision RL setups kept, %d noise rows removed"
            % (len(keep_ids), len(drop_ids)))
    return len(keep_ids), len(drop_ids)


def hourly_performance_summary(db_path=None, cat="all", asset=None, days=30):
    """Aggregate comprehensive Hit Rate %, Miss Rate %, and PnL productivity statistics."""
    mkt_db = db_path or MARKET_DB
    with closing(_connect_db(mkt_db, ro=True)) as con:
        con.row_factory = sqlite3.Row
        if not _has_hourly_table(con):
            return {
                "total": 0, "evaluated": 0, "pending": 0, "hits": 0, "misses": 0,
                "hit_rate": 0.0, "miss_rate": 0.0, "mean_pnl_bp": 0.0, "total_pnl_bp": 0.0,
                "by_model": [], "by_cat": [], "top_assets": [],
            }

        where_clauses = ["1=1"]
        params = []
        if cat and cat != "all":
            where_clauses.append("cat = ?")
            params.append(str(cat).lower())
        if asset:
            where_clauses.append("asset = ?")
            params.append(str(asset).upper())
        if days:
            where_clauses.append("date >= date('now', ?)")
            params.append(f"-{int(days)} days")

        where_sql = " AND ".join(where_clauses)

        # Global totals
        tot_row = con.execute(f"""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN hit IS NOT NULL THEN 1 ELSE 0 END) as evaluated,
                SUM(CASE WHEN hit IS NULL THEN 1 ELSE 0 END) as pending,
                SUM(CASE WHEN hit = 1 THEN 1 ELSE 0 END) as hits,
                SUM(CASE WHEN hit = 0 THEN 1 ELSE 0 END) as misses,
                AVG(CASE WHEN hit IS NOT NULL THEN pnl_bp ELSE NULL END) as mean_pnl_bp,
                SUM(CASE WHEN hit IS NOT NULL THEN pnl_bp ELSE 0 END) as total_pnl_bp
            FROM hourly_recommendations_log
            WHERE {where_sql}
        """, params).fetchone()

        total = tot_row["total"] or 0
        evaluated = tot_row["evaluated"] or 0
        pending = tot_row["pending"] or 0
        hits = tot_row["hits"] or 0
        misses = tot_row["misses"] or 0
        hit_rate = round((hits / evaluated) * 100.0, 1) if evaluated > 0 else 0.0
        miss_rate = round((misses / evaluated) * 100.0, 1) if evaluated > 0 else 0.0
        mean_pnl = round(float(tot_row["mean_pnl_bp"] or 0.0), 2)
        total_pnl = round(float(tot_row["total_pnl_bp"] or 0.0), 1)

        # By model decision
        dec_rows = con.execute(f"""
            SELECT
                intraday_decision,
                COUNT(*) as n,
                SUM(CASE WHEN hit = 1 THEN 1 ELSE 0 END) as hits,
                AVG(pnl_bp) as mean_bp
            FROM hourly_recommendations_log
            WHERE {where_sql} AND hit IS NOT NULL
            GROUP BY intraday_decision
            ORDER BY n DESC
        """, params).fetchall()

        by_model = []
        for dr in dec_rows:
            n_d = dr["n"]
            h_d = dr["hits"] or 0
            hr_d = round((h_d / n_d) * 100.0, 1) if n_d else 0.0
            by_model.append({
                "decision": dr["intraday_decision"],
                "n": n_d,
                "hits": h_d,
                "misses": n_d - h_d,
                "hit_rate": hr_d,
                "mean_bp": round(float(dr["mean_bp"] or 0.0), 1),
            })

        # By asset category
        cat_rows = con.execute(f"""
            SELECT
                cat,
                COUNT(*) as n,
                SUM(CASE WHEN hit = 1 THEN 1 ELSE 0 END) as hits,
                AVG(pnl_bp) as mean_bp
            FROM hourly_recommendations_log
            WHERE {where_sql} AND hit IS NOT NULL
            GROUP BY cat
            ORDER BY n DESC
        """, params).fetchall()

        by_cat = []
        for cr in cat_rows:
            n_c = cr["n"]
            h_c = cr["hits"] or 0
            hr_c = round((h_c / n_c) * 100.0, 1) if n_c else 0.0
            by_cat.append({
                "cat": cr["cat"].upper(),
                "n": n_c,
                "hits": h_c,
                "hit_rate": hr_c,
                "mean_bp": round(float(cr["mean_bp"] or 0.0), 1),
            })

        # Top assets by hit rate (min 3 evaluated signals)
        top_rows = con.execute(f"""
            SELECT
                asset,
                cat,
                COUNT(*) as n,
                SUM(CASE WHEN hit = 1 THEN 1 ELSE 0 END) as hits,
                AVG(pnl_bp) as mean_bp
            FROM hourly_recommendations_log
            WHERE {where_sql} AND hit IS NOT NULL
            GROUP BY asset
            HAVING n >= 3
            ORDER BY (CAST(SUM(CASE WHEN hit = 1 THEN 1 ELSE 0 END) AS REAL) / COUNT(*)) DESC, n DESC
            LIMIT 10
        """, params).fetchall()

        top_assets = []
        for tr in top_rows:
            n_a = tr["n"]
            h_a = tr["hits"] or 0
            top_assets.append({
                "asset": tr["asset"],
                "cat": tr["cat"].upper(),
                "n": n_a,
                "hits": h_a,
                "hit_rate": round((h_a / n_a) * 100.0, 1),
                "mean_bp": round(float(tr["mean_bp"] or 0.0), 1),
            })

    return {
        "total": total,
        "evaluated": evaluated,
        "pending": pending,
        "hits": hits,
        "misses": misses,
        "hit_rate": hit_rate,
        "miss_rate": miss_rate,
        "mean_pnl_bp": mean_pnl,
        "total_pnl_bp": total_pnl,
        "by_model": by_model,
        "by_cat": by_cat,
        "top_assets": top_assets,
    }


def latest_hourly_recommendations(db_path=None, limit=120, cat="all", outcome="all", asset=None):
    """Retrieve newest hourly recommendations with their actual fact results for WebUI."""
    mkt_db = db_path or MARKET_DB
    with closing(_connect_db(mkt_db, ro=True)) as con:
        con.row_factory = sqlite3.Row
        if not _has_hourly_table(con):
            return []

        where_clauses = ["1=1"]
        params = []
        if cat and cat != "all":
            where_clauses.append("cat = ?")
            params.append(str(cat).lower())
        if asset:
            where_clauses.append("asset = ?")
            params.append(str(asset).upper())
        if outcome == "hits":
            where_clauses.append("hit = 1")
        elif outcome == "misses":
            where_clauses.append("hit = 0")
        elif outcome == "pending":
            where_clauses.append("hit IS NULL")

        where_sql = " AND ".join(where_clauses)

        rows = con.execute(f"""
            SELECT *
            FROM hourly_recommendations_log
            WHERE {where_sql}
            ORDER BY ts DESC, id DESC
            LIMIT ?
        """, (*params, limit)).fetchall()

    out = []
    for r in rows:
        d = dict(r)
        d["ts_fmt"] = d["ts"][:16].replace("T", " ") if d.get("ts") else "-"
        d["cat"] = (d.get("cat") or "").upper()
        d["hit_label"] = "HIT" if d.get("hit") == 1 else ("MISS" if d.get("hit") == 0 else "PENDING")
        out.append(d)
    return out


def hourly_record_for_asset(asset, db_path=None, limit=20):
    """Return hourly summary + recent outcomes for an individual asset card."""
    summary = hourly_performance_summary(db_path=db_path, asset=asset, days=60)
    recent = latest_hourly_recommendations(db_path=db_path, limit=limit, asset=asset)
    return {
        "summary": summary,
        "recent": recent,
        "hit_rate": summary["hit_rate"],
        "evaluated": summary["evaluated"],
        "mean_bp": summary["mean_pnl_bp"],
    }


def cleanup_dummy_hourly_backfill(db_path=None):
    """Purge uncalibrated legacy dummy backfill rows where no model inference took place."""
    mkt_db = db_path or MARKET_DB
    with closing(_connect_db(mkt_db)) as con:
        ensure_hourly_tables(con)
        cur = con.execute("DELETE FROM hourly_recommendations_log WHERE intraday_decision = 'EXECUTE NOW' AND wait_adv_bp = 0.0")
        con.commit()
        return cur.rowcount


def repair_hourly_accounting(db_path=None, intraday_db_path=None):
    """Remove non-directional EXIT/FLAT rows and recompute WAIT PULLBACK implementation alpha."""
    mkt_db = db_path or MARKET_DB
    intra_db = intraday_db_path or INTRADAY_DB
    with closing(_connect_db(mkt_db)) as con:
        ensure_hourly_tables(con)
        cur_del = con.execute(
            "DELETE FROM hourly_recommendations_log "
            "WHERE side = 0 OR consensus IN ('CONFLICT', 'FLAT', 'EXIT')"
        )
        deleted = cur_del.rowcount
        con.execute(
            "UPDATE hourly_recommendations_log "
            "SET hit = NULL, pnl_bp = NULL, evaluated_at = NULL "
            "WHERE hit IS NOT NULL AND ("
            "  intraday_decision = 'WAIT PULLBACK' "
            "  OR (intraday_decision = 'EXECUTE NOW' AND (next_1h_ret IS NULL OR next_1h_ret = 0.0))"
            ")"
        )
        con.commit()
    reconciled = reconcile_hourly_outcomes(db_path=mkt_db, intraday_db_path=intra_db)
    return {"deleted": deleted, "reconciled": reconciled}


def backfill_recent_hourly_history(target_assets=None, max_sessions=5, db_path=None, intraday_db_path=None):
    """Record live hourly recommendations and reconcile pending outcomes."""
    from core import rl_recommendations as rlr

    mkt_db = db_path or MARKET_DB
    intra_db = intraday_db_path or INTRADAY_DB

    if not os.path.exists(intra_db):
        return 0

    recs = rlr.build_live_rl_recommendations(db_path=mkt_db, intraday_db_path=intra_db)
    if not recs:
        return 0

    # 1. Record live hourly bar
    rec_count = record_live_hourly_recommendations(recs=recs, db_path=mkt_db)

    # 2. Reconcile with actual outcomes
    reconciled = reconcile_hourly_outcomes(db_path=mkt_db, intraday_db_path=intra_db)
    return rec_count + reconciled
