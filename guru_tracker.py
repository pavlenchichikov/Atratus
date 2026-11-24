"""
guru_tracker.py - Track Guru Council recommendations vs actual outcomes.
Logs each guru's verdict + council vote, then compares with price movement
after 1, 5, 20, and 60 trading days. 60d is the headline horizon: the Guru
Council is long-term value analysis, which predicts fair value over months, not
days, so 1d/5d are kept for reference only.
"""

import os
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "market.db")

_ENGINE = None
_NON_EQUITY_CACHE = None


def _non_equity_assets():
    """Assets without company fundamentals (crypto, forex, commodities, indices, ETFs)."""
    global _NON_EQUITY_CACHE
    if _NON_EQUITY_CACHE is None:
        non_eq = set()
        try:
            import config
            for cls, assets in config.ASSET_TYPES.items():
                if any(k in cls for k in ("CRYPTO", "FOREX", "COMMOD", "INDICES", "ETFS", "RATES", "VOLATILITY")):
                    non_eq.update(assets)
        except Exception:
            pass
        _NON_EQUITY_CACHE = non_eq
    return _NON_EQUITY_CACHE


def _engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_engine(f"sqlite:///{DB_PATH}")
    return _ENGINE


def _conn():
    return sqlite3.connect(DB_PATH)


def _ensure_table(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS guru_log (
            date TEXT,
            asset TEXT,
            lynch_score INTEGER,
            buffett_score INTEGER,
            graham_score INTEGER,
            munger_score INTEGER,
            council_pct REAL,
            council_verdict TEXT,
            data_source TEXT,
            price_at_signal REAL,
            ret_1d REAL,
            ret_5d REAL,
            ret_20d REAL,
            ret_60d REAL,
            correct_1d INTEGER,
            correct_5d INTEGER,
            correct_20d INTEGER,
            correct_60d INTEGER
        )
    """)
    # Migrate tables created before the 60-day value horizon was added.
    existing = {r[1] for r in cur.execute("PRAGMA table_info(guru_log)")}
    for col, decl in (("ret_60d", "REAL"), ("correct_60d", "INTEGER")):
        if col not in existing:
            cur.execute(f"ALTER TABLE guru_log ADD COLUMN {col} {decl}")


def log_guru_verdict(asset, lynch_score, buffett_score, graham_score, munger_score,
                     council_pct, council_verdict, data_source, price):
    """Log a guru council verdict for an asset."""
    today = datetime.utcnow().strftime("%Y-%m-%d")
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        # Don't duplicate - one entry per asset per day
        existing = cur.execute(
            "SELECT rowid FROM guru_log WHERE date = ? AND asset = ?",
            (today, asset)
        ).fetchone()
        if existing:
            cur.execute(
                """UPDATE guru_log SET lynch_score=?, buffett_score=?, graham_score=?,
                   munger_score=?, council_pct=?, council_verdict=?, data_source=?,
                   price_at_signal=? WHERE rowid=?""",
                (lynch_score, buffett_score, graham_score, munger_score,
                 council_pct, council_verdict, data_source, price, existing[0])
            )
        else:
            cur.execute(
                """INSERT INTO guru_log
                   (date, asset, lynch_score, buffett_score, graham_score, munger_score,
                    council_pct, council_verdict, data_source, price_at_signal,
                    ret_1d, ret_5d, ret_20d, correct_1d, correct_5d, correct_20d)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL)""",
                (today, asset, lynch_score, buffett_score, graham_score, munger_score,
                 council_pct, council_verdict, data_source, price)
            )
        con.commit()


def update_actuals():
    """Fill in actual returns for past guru predictions."""
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        rows = cur.execute(
            """SELECT rowid, date, asset, council_verdict
               FROM guru_log
               WHERE ret_1d IS NULL OR ret_5d IS NULL OR ret_20d IS NULL
                  OR ret_60d IS NULL"""
        ).fetchall()

        from core.track_record import _table_name
        price_cache = {}
        for rowid, date_str, asset, verdict in rows:
            if asset not in price_cache:
                table = _table_name(asset)
                try:
                    df = pd.read_sql(
                        f'SELECT substr(Date, 1, 10) AS d, close FROM "{table}" ORDER BY Date',
                        _engine(),
                    )
                    df = df.drop_duplicates("d", keep="last").dropna()
                    price_cache[asset] = (df["d"].to_numpy(), df["close"].to_numpy(float))
                except Exception:
                    price_cache[asset] = None
            cached = price_cache[asset]
            if cached is None:
                continue
            dates_arr, closes_arr = cached
            idx = int(np.searchsorted(dates_arr, str(date_str)[:10]))
            if idx >= len(dates_arr):
                continue
            price_0 = closes_arr[idx]
            if price_0 <= 0:
                continue

            updates = {}
            for h_days, col_r, col_c in (
                (1, "ret_1d", "correct_1d"),
                (5, "ret_5d", "correct_5d"),
                (20, "ret_20d", "correct_20d"),
                (60, "ret_60d", "correct_60d"),
            ):
                if idx + h_days < len(closes_arr):
                    ret_h = float((closes_arr[idx + h_days] - price_0) / price_0)
                    updates[col_r] = ret_h
                    if verdict == "BUY":
                        updates[col_c] = 1 if ret_h > 0 else 0
                    elif verdict == "AVOID":
                        updates[col_c] = 1 if ret_h < 0 else 0
                    else:
                        updates[col_c] = None

            if updates:
                set_clause = ", ".join(f"{k}=?" for k in updates)
                cur.execute(
                    f"UPDATE guru_log SET {set_clause} WHERE rowid=?",
                    list(updates.values()) + [rowid]
                )

        con.commit()


def reclassify_log(log=print):
    """Clean legacy non-equity rows, apply calibrated council weights + verdicts, and refresh actuals."""
    from core.guru import council_weights_from_log, decide_council_verdict
    non_eq = _non_equity_assets()
    weights = council_weights_from_log(DB_PATH, horizon="60d")
    w_sum = sum(weights.get(k, 1.0) for k in ("lynch", "buffett", "graham", "munger"))
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        removed = 0
        if non_eq:
            placeholders = ",".join("?" for _ in non_eq)
            cur.execute(f"DELETE FROM guru_log WHERE asset IN ({placeholders})", tuple(non_eq))
            removed += cur.rowcount
        cur.execute("DELETE FROM guru_log WHERE data_source = 'backup'")
        removed += cur.rowcount
        rows = cur.execute(
            "SELECT rowid, lynch_score, buffett_score, graham_score, munger_score, data_source FROM guru_log"
        ).fetchall()
        updates = []
        for rowid, ls, bs, gs, ms, src in rows:
            ls_i, bs_i, gs_i, ms_i = int(ls or 0), int(bs or 0), int(gs or 0), int(ms or 0)
            if w_sum > 0:
                weighted = (
                    ls_i * weights.get("lynch", 1.0)
                    + bs_i * weights.get("buffett", 1.0)
                    + gs_i * weights.get("graham", 1.0)
                    + ms_i * weights.get("munger", 1.0)
                )
                pct = weighted / (2.0 * w_sum) * 100.0
            else:
                pct = (ls_i + bs_i + gs_i + ms_i) / 8.0 * 100.0
            if src == "technical":
                pct *= 0.85
            verdict, _, _, _ = decide_council_verdict(
                ls_i, bs_i, gs_i, ms_i, float(pct), has_data=True
            )
            updates.append((round(float(pct), 2), verdict, rowid))
        cur.executemany(
            "UPDATE guru_log SET council_pct=?, council_verdict=?, ret_1d=NULL, ret_5d=NULL, ret_20d=NULL, ret_60d=NULL, "
            "correct_1d=NULL, correct_5d=NULL, correct_20d=NULL, correct_60d=NULL WHERE rowid=?",
            updates,
        )
        con.commit()
    update_actuals()
    try:
        from core import dashboard
        dashboard.cache_clear("guru_accuracy", "guru_verdicts")
    except Exception:
        pass
    if log:
        log("  guru_log reclassified: %d equity rows updated, %d non-equity/backup rows removed"
            % (len(updates), removed))
    return len(updates), removed


def get_guru_accuracy(days=30, horizon="5d"):
    """
    Overall accuracy of the council verdict (BUY/AVOID) over given horizon.
    horizon: '1d', '5d', or '20d'
    """
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    col_correct = f"correct_{horizon}"
    col_ret = f"ret_{horizon}"

    df = pd.read_sql(
        f"""SELECT asset, council_verdict, council_pct, {col_correct}, {col_ret}
            FROM guru_log
            WHERE date >= ? AND council_verdict != 'HOLD' AND {col_correct} IS NOT NULL""",
        _engine(), params=(cutoff,),
    )
    non_eq = _non_equity_assets()
    if not df.empty and non_eq:
        df = df[~df["asset"].isin(non_eq)]

    if df.empty:
        return {"accuracy": None, "total": 0, "correct": 0, "avg_return": None,
                "by_verdict": {}, "horizon": horizon}

    total = len(df)
    correct = int(df[col_correct].sum())
    accuracy = correct / total if total else None
    avg_ret = float(df[col_ret].mean())

    by_verdict = {}
    for v in ["BUY", "AVOID"]:
        sub = df[df["council_verdict"] == v]
        cnt = len(sub)
        if cnt > 0:
            by_verdict[v] = {
                "accuracy": float(sub[col_correct].sum()) / cnt,
                "count": cnt,
                "avg_return": float(sub[col_ret].mean()),
            }

    return {
        "accuracy": accuracy, "total": total, "correct": correct,
        "avg_return": avg_ret, "by_verdict": by_verdict, "horizon": horizon,
    }


def get_guru_individual_accuracy(days=30, horizon="5d"):
    """
    Per-guru accuracy: how often each guru's positive score (>=1) predicted positive returns.
    """
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    col_ret = f"ret_{horizon}"

    df = pd.read_sql(
        f"""SELECT asset, lynch_score, buffett_score, graham_score, munger_score, {col_ret}
            FROM guru_log WHERE date >= ? AND {col_ret} IS NOT NULL""",
        _engine(), params=(cutoff,),
    )
    non_eq = _non_equity_assets()
    if not df.empty and non_eq:
        df = df[~df["asset"].isin(non_eq)]

    if df.empty:
        return {}

    results = {}
    for guru, col in [("Lynch", "lynch_score"), ("Buffett", "buffett_score"),
                      ("Graham", "graham_score"), ("Munger", "munger_score")]:
        positive = df[df[col] >= 1]
        negative = df[df[col] == 0]

        pos_correct = int((positive[col_ret] > 0).sum()) if len(positive) else 0
        neg_correct = int((negative[col_ret] < 0).sum()) if len(negative) else 0

        total_calls = len(positive) + len(negative)
        total_correct = pos_correct + neg_correct

        results[guru] = {
            "accuracy": total_correct / total_calls if total_calls else None,
            "bullish_calls": len(positive),
            "bullish_correct": pos_correct,
            "bearish_calls": len(negative),
            "bearish_correct": neg_correct,
            "avg_ret_when_bullish": float(positive[col_ret].mean()) if len(positive) else None,
        }

    return results


def get_guru_leaderboard(days=30, horizon="5d"):
    """Asset leaderboard by council accuracy."""
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    col_correct = f"correct_{horizon}"
    col_ret = f"ret_{horizon}"

    df = pd.read_sql(
        f"""SELECT asset, council_verdict, {col_correct}, {col_ret}
            FROM guru_log
            WHERE date >= ? AND council_verdict != 'HOLD' AND {col_correct} IS NOT NULL""",
        _engine(), params=(cutoff,),
    )

    if df.empty:
        return pd.DataFrame(columns=["Asset", "Predictions", "Correct", "Accuracy", "Avg_Return"])

    grp = df.groupby("asset").agg(
        Predictions=(col_correct, "count"),
        Correct=(col_correct, "sum"),
        Avg_Return=(col_ret, "mean"),
    ).reset_index()
    grp = grp[grp["Predictions"] >= 3].copy()
    grp["Accuracy"] = grp["Correct"] / grp["Predictions"]
    grp = grp.rename(columns={"asset": "Asset"})
    return grp.sort_values("Accuracy", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print("Updating guru actuals...")
    update_actuals()

    for horizon in ["1d", "5d", "20d", "60d"]:
        acc = get_guru_accuracy(days=180, horizon=horizon)
        if acc["accuracy"] is not None:
            print(f"\n=== COUNCIL ACCURACY ({horizon}, last 60 days) ===")
            print(f"  Accuracy: {acc['accuracy']:.1%} ({acc['correct']}/{acc['total']})")
            print(f"  Avg Return: {acc['avg_return']:.2%}")
            for v, s in acc["by_verdict"].items():
                print(f"    {v}: {s['accuracy']:.1%} ({s['count']} calls, avg ret {s['avg_return']:.2%})")
        else:
            print(f"\n=== {horizon}: No data yet ===")

    gurus = get_guru_individual_accuracy(days=60, horizon="5d")
    if gurus:
        print("\n=== INDIVIDUAL GURU ACCURACY (5d) ===")
        for name, s in gurus.items():
            acc_str = f"{s['accuracy']:.1%}" if s['accuracy'] is not None else "N/A"
            print(f"  {name:<10} Accuracy: {acc_str}  Bullish: {s['bullish_calls']}  Bearish: {s['bearish_calls']}")
