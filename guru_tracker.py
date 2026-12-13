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
            correct_60d INTEGER,
            hit_bull_60d INTEGER,
            hit_bear_60d INTEGER,
            raw_lynch_score INTEGER,
            raw_buffett_score INTEGER,
            raw_graham_score INTEGER,
            raw_munger_score INTEGER
        )
    """)
    # Migrate tables created before 60-day horizon / causal calibration columns were added.
    existing = {r[1] for r in cur.execute("PRAGMA table_info(guru_log)")}
    for col, decl in (
        ("ret_60d", "REAL"),
        ("correct_60d", "INTEGER"),
        ("hit_bull_60d", "INTEGER"),
        ("hit_bear_60d", "INTEGER"),
        ("raw_lynch_score", "INTEGER"),
        ("raw_buffett_score", "INTEGER"),
        ("raw_graham_score", "INTEGER"),
        ("raw_munger_score", "INTEGER"),
    ):
        if col not in existing:
            cur.execute(f"ALTER TABLE guru_log ADD COLUMN {col} {decl}")
    if "lynch_score" in existing:
        cur.execute(
            """UPDATE guru_log
               SET raw_lynch_score = COALESCE(raw_lynch_score, lynch_score),
                   raw_buffett_score = COALESCE(raw_buffett_score, buffett_score),
                   raw_graham_score = COALESCE(raw_graham_score, graham_score),
                   raw_munger_score = COALESCE(raw_munger_score, munger_score)
               WHERE raw_lynch_score IS NULL"""
        )


def log_guru_verdict(asset, lynch_score, buffett_score, graham_score, munger_score,
                     council_pct, council_verdict, data_source, price, *, raw_scores=None):
    """Log a guru council verdict for an asset."""
    today = datetime.utcnow().strftime("%Y-%m-%d")
    rs = raw_scores or {}
    rl = rs.get("lynch", lynch_score)
    rb = rs.get("buffett", buffett_score)
    rg = rs.get("graham", graham_score)
    rm = rs.get("munger", munger_score)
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
                   munger_score=?, raw_lynch_score=?, raw_buffett_score=?,
                   raw_graham_score=?, raw_munger_score=?, council_pct=?,
                   council_verdict=?, data_source=?, price_at_signal=? WHERE rowid=?""",
                (lynch_score, buffett_score, graham_score, munger_score,
                 rl, rb, rg, rm, council_pct, council_verdict, data_source, price, existing[0])
            )
        else:
            cur.execute(
                """INSERT INTO guru_log
                   (date, asset, lynch_score, buffett_score, graham_score, munger_score,
                    raw_lynch_score, raw_buffett_score, raw_graham_score, raw_munger_score,
                    council_pct, council_verdict, data_source, price_at_signal,
                    ret_1d, ret_5d, ret_20d, correct_1d, correct_5d, correct_20d)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL)""",
                (today, asset, lynch_score, buffett_score, graham_score, munger_score,
                 rl, rb, rg, rm, council_pct, council_verdict, data_source, price)
            )
        con.commit()


def _load_price_series(asset, cache):
    """Load (dates, highs, lows, closes) arrays for an asset from market.db."""
    if asset in cache:
        return cache[asset]
    from core.track_record import _table_name
    table = _table_name(asset)
    try:
        try:
            df = pd.read_sql(
                f'SELECT substr(Date, 1, 10) AS d, high, low, close FROM "{table}" ORDER BY Date',
                _engine(),
            )
            df = df.drop_duplicates("d", keep="last").dropna()
            cache[asset] = (
                df["d"].to_numpy(),
                df["high"].to_numpy(float),
                df["low"].to_numpy(float),
                df["close"].to_numpy(float),
            )
        except Exception:
            df = pd.read_sql(
                f'SELECT substr(Date, 1, 10) AS d, close FROM "{table}" ORDER BY Date',
                _engine(),
            )
            df = df.drop_duplicates("d", keep="last").dropna()
            c = df["close"].to_numpy(float)
            cache[asset] = (df["d"].to_numpy(), c, c, c)
    except Exception:
        cache[asset] = None
    return cache[asset]


def _causal_tech_at(dates_arr, closes_arr, date_str):
    """Strictly causal price/risk regime metrics using only bars <= date_str."""
    idx = int(np.searchsorted(dates_arr, str(date_str)[:10], side="right") - 1)
    if idx < 20 or idx >= len(closes_arr):
        return None
    c0 = float(closes_arr[idx])
    if c0 <= 0:
        return None
    ma200 = float(np.mean(closes_arr[max(0, idx - 199):idx + 1]))
    rets = (
        np.diff(closes_arr[max(0, idx - 60):idx + 1])
        / np.maximum(closes_arr[max(0, idx - 60):idx], 1e-9)
    )
    vol60 = float(np.std(rets) * np.sqrt(252.0)) if len(rets) >= 10 else 0.25
    vol20 = float(np.std(rets[-20:]) * np.sqrt(252.0)) if len(rets) >= 20 else vol60
    win252 = closes_arr[max(0, idx - 251):idx + 1]
    lo252, hi252 = float(np.min(win252)), float(np.max(win252))
    pct52 = (c0 - lo252) / (hi252 - lo252) * 100.0 if hi252 > lo252 else 50.0
    diffs = np.diff(closes_arr[max(0, idx - 14):idx + 1])
    gains = float(np.mean(np.maximum(diffs, 0.0))) if len(diffs) else 0.0
    losses = float(np.mean(np.maximum(-diffs, 0.0))) if len(diffs) else 0.0
    rsi14 = 100.0 - 100.0 / (1.0 + gains / losses) if losses > 0 else 50.0
    return {
        "above_200": c0 > ma200,
        "dist_200": (c0 / ma200 - 1.0) if ma200 > 0 else 0.0,
        "pct_52w": pct52,
        "vol_20d": vol20,
        "vol_30d": vol60,
        "rsi": rsi14,
    }


def _eval_60d_harvest(highs_arr, lows_arr, closes_arr, idx, ret_60d):
    """Causal 60-day value-target harvest: vol-scaled target before stop over [idx+1..idx+60]."""
    c0 = float(closes_arr[idx])
    rets = (
        np.diff(closes_arr[max(0, idx - 60):idx + 1])
        / np.maximum(closes_arr[max(0, idx - 60):idx], 1e-9)
    )
    vol60 = float(np.std(rets) * np.sqrt(252.0)) if len(rets) >= 10 else 0.25
    tp = float(np.clip(0.45 * vol60 * np.sqrt(60.0 / 252.0), 0.03, 0.08))
    sl = float(np.clip(0.90 * vol60 * np.sqrt(60.0 / 252.0), 0.06, 0.16))

    fwd_h = highs_arr[idx + 1:idx + 61]
    fwd_l = lows_arr[idx + 1:idx + 61]

    hit_bull = None
    for h, l in zip(fwd_h, fwd_l):
        if (h / c0 - 1.0) >= tp:
            hit_bull = 1
            break
        if (l / c0 - 1.0) <= -sl:
            hit_bull = 0
            break
    if hit_bull is None:
        hit_bull = 1 if ret_60d > 0 else 0

    hit_bear = None
    for h, l in zip(fwd_h, fwd_l):
        if (l / c0 - 1.0) <= -tp:
            hit_bear = 1
            break
        if (h / c0 - 1.0) >= sl:
            hit_bear = 0
            break
    if hit_bear is None:
        hit_bear = 1 if ret_60d < 0 else 0

    return hit_bull, hit_bear


def update_actuals():
    """Fill in actual returns and causal 60d value-target outcomes for past guru predictions."""
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        rows = cur.execute(
            """SELECT rowid, date, asset, council_verdict
               FROM guru_log
               WHERE ret_1d IS NULL OR ret_5d IS NULL OR ret_20d IS NULL
                  OR ret_60d IS NULL OR hit_bull_60d IS NULL"""
        ).fetchall()

        price_cache = {}
        for rowid, date_str, asset, verdict in rows:
            cached = _load_price_series(asset, price_cache)
            if cached is None:
                continue
            dates_arr, highs_arr, lows_arr, closes_arr = cached
            idx = int(np.searchsorted(dates_arr, str(date_str)[:10], side="right")) - 1
            if idx < 0 or idx >= len(dates_arr):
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
                    if h_days == 60:
                        hb, hs = _eval_60d_harvest(highs_arr, lows_arr, closes_arr, idx, ret_h)
                        updates["hit_bull_60d"] = hb
                        updates["hit_bear_60d"] = hs
                        if verdict == "BUY":
                            updates[col_c] = hb
                        elif verdict == "AVOID":
                            updates[col_c] = hs
                        else:
                            updates[col_c] = None
                    else:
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
    """Clean legacy non-equity rows, apply causal guru calibration + verdicts, and refresh actuals."""
    from core.guru import calibrate_guru_scores, decide_council_verdict
    non_eq = _non_equity_assets()
    price_cache = {}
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
            """SELECT rowid, date, asset,
                      COALESCE(raw_lynch_score, lynch_score),
                      COALESCE(raw_buffett_score, buffett_score),
                      COALESCE(raw_graham_score, graham_score),
                      COALESCE(raw_munger_score, munger_score),
                      data_source
               FROM guru_log"""
        ).fetchall()
        updates = []
        for rowid, date_str, asset, rls, rbs, rgs, rms, src in rows:
            raw_ls = int(rls or 0)
            raw_bs = int(rbs or 0)
            raw_gs = int(rgs or 0)
            raw_ms = int(rms or 0)
            tech = None
            cached = _load_price_series(asset, price_cache)
            if cached is not None and src != "technical":
                tech = _causal_tech_at(cached[0], cached[3], date_str)
            ls_i, bs_i, gs_i, ms_i = calibrate_guru_scores(
                raw_ls, raw_bs, raw_gs, raw_ms, tech
            )
            pct = (ls_i + bs_i + gs_i + ms_i) / 8.0 * 100.0
            if src == "technical":
                pct *= 0.85
            verdict, _, _, _ = decide_council_verdict(
                ls_i, bs_i, gs_i, ms_i, float(pct), has_data=True
            )
            updates.append((ls_i, bs_i, gs_i, ms_i, round(float(pct), 2), verdict, rowid))
        cur.executemany(
            """UPDATE guru_log
               SET lynch_score=?, buffett_score=?, graham_score=?, munger_score=?,
                   council_pct=?, council_verdict=?,
                   ret_1d=NULL, ret_5d=NULL, ret_20d=NULL, ret_60d=NULL,
                   correct_1d=NULL, correct_5d=NULL, correct_20d=NULL, correct_60d=NULL,
                   hit_bull_60d=NULL, hit_bear_60d=NULL
               WHERE rowid=?""",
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
    Per-guru accuracy on decisive calls: bullish (score == 2) vs bearish (score == 0),
    excluding neutral (score == 1: FAIR/WARNING/HOLD) calls.
    """
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    col_ret = f"ret_{horizon}"

    extra_cols = ", hit_bull_60d, hit_bear_60d" if horizon == "60d" else ""
    try:
        df = pd.read_sql(
            f"""SELECT asset, lynch_score, buffett_score, graham_score, munger_score,
                       {col_ret}{extra_cols}
                FROM guru_log WHERE date >= ? AND {col_ret} IS NOT NULL""",
            _engine(), params=(cutoff,),
        )
    except Exception:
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

    use_harvest = (
        horizon == "60d"
        and "hit_bull_60d" in df.columns
        and "hit_bear_60d" in df.columns
        and df["hit_bull_60d"].notna().any()
    )

    results = {}
    for guru, col in [("Lynch", "lynch_score"), ("Buffett", "buffett_score"),
                      ("Graham", "graham_score"), ("Munger", "munger_score")]:
        positive = df[df[col] == 2]
        negative = df[df[col] == 0]

        if use_harvest:
            pos_correct = int(positive["hit_bull_60d"].fillna(positive[col_ret] > 0).sum()) if len(positive) else 0
            neg_correct = int(negative["hit_bear_60d"].fillna(negative[col_ret] < 0).sum()) if len(negative) else 0
        else:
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
            "avg_ret_when_bearish": float(negative[col_ret].mean()) if len(negative) else None,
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
    non_eq = _non_equity_assets()
    if not df.empty and non_eq:
        df = df[~df["asset"].isin(non_eq)]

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
