"""Live reconciliation and drift audit for the 80%+ precision stack.

Computes fast, read-only SQLite + JSON diagnostics for `/research` and
`policy_status.py`:
  1. `pillars_80`        Holdout vs live performance of Sniper Levels, Proven TA
                         (Stage-2 BH-FDR), 1H Universal RL (DPG/IQL), and Session
                         Timing, with Wilson 95% lower bounds.
  2. `confluence_matrix` Realized win-rate progression from raw daily signals to
                         multi-layer confluence (Session, Proven TA, 1H RL, Sniper).
  3. `calibration`       Confidence monotonicity check across |prob - 0.5| buckets.
  4. `drift_quarantine`  Rolling asset-class calibration & live accuracy quarantine
                         detector (identifies classes with confidence inversion or
                         sub-threshold live directional accuracy).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time

import config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_AUDIT_CACHE: dict[tuple[str, str], tuple[float, float, dict]] = {}
_AUDIT_TTL_S = 30.0


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _table_cols(conn: sqlite3.Connection, name: str) -> set[str]:
    if not _has_table(conn, name):
        return set()
    return {r[1] for r in conn.execute(f'PRAGMA table_info("{name}")').fetchall()}


def wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float | None:
    """Conservative Wilson score lower bound (in percent, 0..100)."""
    if total <= 0:
        return None
    n = float(total)
    p = max(0.0, min(1.0, float(wins) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom) * 100.0


def _asset_to_group() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for grp, tickers in (config.ASSET_TYPES or {}).items():
        for t in tickers:
            mapping[str(t).upper()] = grp
    return mapping


def _sniper_levels_pillar(conn: sqlite3.Connection, base: str) -> dict:
    lp = _read_json(os.path.join(base, "levels_policy.json")) or {}
    gate = lp.get("gate") if isinstance(lp.get("gate"), dict) else {}
    metrics = gate.get("metrics") if isinstance(gate.get("metrics"), dict) else {}
    adopted_ts = lp.get("adopted")
    adopted_date = str(adopted_ts)[:10] if adopted_ts else None
    qual = [str(a).upper() for a in (lp.get("qualified_assets") or gate.get("qualified_assets") or [])]

    holdout_wr = float(metrics["win_rate_cand"]) if metrics.get("win_rate_cand") is not None else None
    base_oof_wr = float(metrics["win_rate_base"]) if metrics.get("win_rate_base") is not None else None
    holdout_n = int(gate.get("test_trades") or 0) or None

    pre_n = pre_wins = 0
    post_n = post_wins = 0
    post_bp = None

    if _has_table(conn, "recommendation_log"):
        rcols = _table_cols(conn, "recommendation_log")
        if {"hit_first", "date", "asset"} <= rcols:
            row_all = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN hit_first='target' THEN 1 ELSE 0 END) "
                "FROM recommendation_log WHERE hit_first IN ('target','stop')"
            ).fetchone()
            pre_n = int(row_all[0] or 0)
            pre_wins = int(row_all[1] or 0)

            if adopted_date:
                if qual:
                    ph = ",".join("?" for _ in qual)
                    row_post = conn.execute(
                        f"SELECT COUNT(*), SUM(CASE WHEN hit_first='target' THEN 1 ELSE 0 END), "
                        f"AVG(actual_ret) FROM recommendation_log "
                        f"WHERE date >= ? AND hit_first IN ('target','stop') AND asset IN ({ph})",
                        (adopted_date, *qual),
                    ).fetchone()
                else:
                    row_post = conn.execute(
                        "SELECT COUNT(*), SUM(CASE WHEN hit_first='target' THEN 1 ELSE 0 END), "
                        "AVG(actual_ret) FROM recommendation_log "
                        "WHERE date >= ? AND hit_first IN ('target','stop')",
                        (adopted_date,),
                    ).fetchone()
                post_n = int(row_post[0] or 0)
                post_wins = int(row_post[1] or 0)
                if row_post[2] is not None:
                    post_bp = float(row_post[2]) * 10000.0

    if post_n == 0 and adopted_date and _has_table(conn, "level_log"):
        lcols = _table_cols(conn, "level_log")
        if {"entered", "ret_net", "date", "asset"} <= lcols:
            if qual:
                ph = ",".join("?" for _ in qual)
                row_l = conn.execute(
                    f"SELECT COUNT(*), SUM(CASE WHEN ret_net > 0 THEN 1 ELSE 0 END), AVG(ret_net) "
                    f"FROM level_log WHERE date >= ? AND entered=1 AND ret_net IS NOT NULL AND asset IN ({ph})",
                    (adopted_date, *qual),
                ).fetchone()
            else:
                row_l = conn.execute(
                    "SELECT COUNT(*), SUM(CASE WHEN ret_net > 0 THEN 1 ELSE 0 END), AVG(ret_net) "
                    "FROM level_log WHERE date >= ? AND entered=1 AND ret_net IS NOT NULL",
                    (adopted_date,),
                ).fetchone()
            post_n = int(row_l[0] or 0)
            post_wins = int(row_l[1] or 0)
            if row_l[2] is not None:
                post_bp = float(row_l[2]) * 10000.0

    pre_wr = (pre_wins / pre_n * 100.0) if pre_n > 0 else base_oof_wr
    live_wr = (post_wins / post_n * 100.0) if post_n > 0 else None
    live_lb = wilson_lower_bound(post_wins, post_n) if post_n > 0 else None
    oof_lb = (
        wilson_lower_bound(round((holdout_wr / 100.0) * holdout_n), holdout_n)
        if (holdout_wr is not None and holdout_n)
        else None
    )

    if live_wr is not None and post_n >= 10:
        verdict = "PASS 80%+" if live_wr >= 80.0 else ("WATCH" if live_wr >= 70.0 else "DRIFT")
        lift = (live_wr - pre_wr) if pre_wr is not None else None
    elif holdout_wr is not None and holdout_wr >= 80.0:
        verdict = "ADOPTED (OOF 80%+)"
        lift = (holdout_wr - base_oof_wr) if base_oof_wr is not None else None
    else:
        verdict = "UNFITTED"
        lift = None

    note_parts = []
    if qual:
        note_parts.append(f"{len(qual)} sniper-qualified assets")
    if adopted_date:
        note_parts.append(f"adopted {adopted_date}")
    if post_n == 0 and adopted_date:
        note_parts.append("awaiting post-adoption closes")

    return {
        "id": "sniper_levels",
        "name": "Sniper Trade Levels",
        "holdout_wr": round(holdout_wr, 1) if holdout_wr is not None else None,
        "holdout_n": holdout_n,
        "baseline_wr": round(pre_wr, 1) if pre_wr is not None else None,
        "baseline_n": pre_n or None,
        "live_wr": round(live_wr, 1) if live_wr is not None else None,
        "live_n": post_n,
        "wilson_lb": round(live_lb if live_lb is not None else (oof_lb or 0.0), 1)
        if (live_lb is not None or oof_lb is not None)
        else None,
        "lift_pp": round(lift, 1) if lift is not None else None,
        "mean_bp": round(post_bp, 1)
        if post_bp is not None
        else (round(float(metrics["mean_ret_cand"]) * 10000.0, 1) if metrics.get("mean_ret_cand") is not None else None),
        "qualified_assets": len(qual),
        "adopted": adopted_date,
        "verdict": verdict,
        "note": " · ".join(note_parts) if note_parts else "No adopted Sniper policy",
    }


def _proven_ta_and_alignment(conn: sqlite3.Connection) -> tuple[dict, tuple[int, int, float] | None]:
    """Single-pass scan of `ta_signal_stats` (`proven=1`) for both TA pillar and confluence."""
    has_stats = _has_table(conn, "ta_signal_stats")
    has_log = _has_table(conn, "ta_signal_log")

    proven_rules = 0
    holdout_wr = None
    holdout_n = None
    proven_keys: list[tuple] = []
    if has_stats and {"asset", "signal", "horizon", "proven", "hits1", "n1"} <= _table_cols(conn, "ta_signal_stats"):
        rows_p = conn.execute(
            "SELECT asset, signal, horizon, hits1, n1 FROM ta_signal_stats WHERE proven=1"
        ).fetchall()
        proven_rules = len(rows_p)
        h1 = sum(int(r[3] or 0) for r in rows_p)
        n1 = sum(int(r[4] or 0) for r in rows_p)
        if n1 > 0:
            holdout_wr = (h1 / n1) * 100.0
            holdout_n = n1
        proven_keys = [(r[0], r[1], r[2]) for r in rows_p]

    raw_n = raw_wins = 0
    live_n = live_wins = 0
    live_bp = None
    live_assets = 0
    ta_align: tuple[int, int, float] | None = None

    if has_log and {"date", "correct", "actual_ret", "side", "asset", "signal", "horizon"} <= _table_cols(
        conn, "ta_signal_log"
    ):
        r0 = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END) "
            "FROM ta_signal_log WHERE correct IS NOT NULL"
        ).fetchone()
        raw_n = int(r0[0] or 0)
        raw_wins = int(r0[1] or 0)

        if proven_keys:
            # Single JOIN over ta_signal_log x ta_signal_stats (proven=1) instead of N+1 queries
            seen_date_asset: dict[tuple[str, str], int] = {}
            ret_sum = 0.0
            ret_cnt = 0
            assets_seen: set[str] = set()
            for a_k, d_l, side_l, ret_l, corr_l in conn.execute(
                "SELECT l.asset, l.date, l.side, l.actual_ret, l.correct "
                "FROM ta_signal_stats s "
                "CROSS JOIN ta_signal_log l "
                "  ON l.asset = s.asset AND l.signal = s.signal AND l.horizon = s.horizon "
                "WHERE s.proven = 1"
            ).fetchall():
                if side_l:
                    seen_date_asset[(str(d_l), str(a_k))] = int(side_l)
                if corr_l is not None:
                    live_n += 1
                    if int(corr_l) == 1:
                        live_wins += 1
                    assets_seen.add(str(a_k))
                    if ret_l is not None and side_l is not None:
                        ret_sum += float(side_l) * float(ret_l)
                        ret_cnt += 1
            live_assets = len(assets_seen)
            if ret_cnt > 0:
                live_bp = (ret_sum / ret_cnt) * 10000.0

            if seen_date_asset and _has_table(conn, "prediction_log") and {
                "date",
                "asset",
                "signal",
                "actual_next_ret",
                "correct",
            } <= _table_cols(conn, "prediction_log"):
                min_ta_d = min(k[0] for k in seen_date_asset)
                pred_map = {
                    (str(d_p), str(a_p)): (s_p, float(nr_p), int(c_p))
                    for d_p, a_p, s_p, nr_p, c_p in conn.execute(
                        "SELECT date, asset, signal, actual_next_ret, correct FROM prediction_log "
                        "WHERE date >= ? AND signal IN ('BUY','SELL') "
                        "AND actual_next_ret IS NOT NULL AND correct IS NOT NULL",
                        (min_ta_d,),
                    ).fetchall()
                }
                tn = tw = 0
                t_ret_sum = 0.0
                for key_da, ta_side in seen_date_asset.items():
                    pr_row = pred_map.get(key_da)
                    if pr_row is None:
                        continue
                    sig_s, nr_v, corr_v = pr_row
                    if (sig_s == "BUY" and ta_side > 0) or (sig_s == "SELL" and ta_side < 0):
                        tn += 1
                        if corr_v == 1:
                            tw += 1
                        t_ret_sum += nr_v if sig_s == "BUY" else -nr_v
                if tn > 0:
                    ta_align = (tn, tw, (t_ret_sum / tn) * 10000.0)

    base_wr = (raw_wins / raw_n * 100.0) if raw_n > 0 else None
    live_wr = (live_wins / live_n * 100.0) if live_n > 0 else None
    lb = wilson_lower_bound(live_wins, live_n) if live_n > 0 else None
    lift = (live_wr - base_wr) if (live_wr is not None and base_wr is not None) else None

    if live_wr is not None:
        verdict = "PASS 80%+" if live_wr >= 80.0 else ("NEAR 80%" if live_wr >= 75.0 else "DRIFT")
    elif holdout_wr is not None and holdout_wr >= 80.0:
        verdict = "STAGE-2 PASS"
    else:
        verdict = "NO DATA"

    pillar = {
        "id": "proven_ta",
        "name": "Proven TA (Stage-2 BH-FDR)",
        "holdout_wr": round(holdout_wr, 1) if holdout_wr is not None else None,
        "holdout_n": holdout_n,
        "baseline_wr": round(base_wr, 1) if base_wr is not None else None,
        "baseline_n": raw_n or None,
        "live_wr": round(live_wr, 1) if live_wr is not None else None,
        "live_n": live_n,
        "wilson_lb": round(lb, 1) if lb is not None else None,
        "lift_pp": round(lift, 1) if lift is not None else None,
        "mean_bp": round(live_bp, 1) if live_bp is not None else None,
        "proven_rules": proven_rules,
        "live_assets": live_assets,
        "verdict": verdict,
        "note": f"{proven_rules} proven rules · {live_assets} live assets scored" if proven_rules else "TA scan not populated",
    }
    return pillar, ta_align


def _universal_rl_pillar(conn: sqlite3.Connection, base_daily_wr: float | None) -> dict:
    live_n = live_wins = 0
    live_bp = None
    strong_n = strong_wins = 0
    strong_bp = None

    if _has_table(conn, "hourly_recommendations_log"):
        hcols = _table_cols(conn, "hourly_recommendations_log")
        if {"hit", "pnl_bp", "consensus"} <= hcols:
            r_all = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN hit=1 THEN 1 ELSE 0 END), AVG(pnl_bp) "
                "FROM hourly_recommendations_log WHERE hit IS NOT NULL"
            ).fetchone()
            live_n = int(r_all[0] or 0)
            live_wins = int(r_all[1] or 0)
            if r_all[2] is not None:
                live_bp = float(r_all[2])

            r_str = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN hit=1 THEN 1 ELSE 0 END), AVG(pnl_bp) "
                "FROM hourly_recommendations_log "
                "WHERE hit IS NOT NULL AND consensus IN ('STRONG LONG', 'STRONG SHORT')"
            ).fetchone()
            strong_n = int(r_str[0] or 0)
            strong_wins = int(r_str[1] or 0)
            if r_str[2] is not None:
                strong_bp = float(r_str[2])

    live_wr = (live_wins / live_n * 100.0) if live_n > 0 else None
    strong_wr = (strong_wins / strong_n * 100.0) if strong_n > 0 else None
    lb = wilson_lower_bound(live_wins, live_n) if live_n > 0 else None
    lift = (live_wr - base_daily_wr) if (live_wr is not None and base_daily_wr is not None) else None

    if live_wr is not None:
        verdict = "PASS 80%+" if live_wr >= 80.0 else ("NEAR 80%" if live_wr >= 75.0 else "WATCH")
    else:
        verdict = "NO LIVE LOG"

    note = (
        f"Strong confluence: {strong_wr:.1f}% WR ({strong_n} trades, {strong_bp:+.0f} bp)"
        if (strong_wr is not None and strong_bp is not None)
        else "1H continuous DPG + IQL advantage filter"
    )

    return {
        "id": "universal_rl_1h",
        "name": "Universal RL 1H (DPG · IQL)",
        "holdout_wr": round(strong_wr, 1) if strong_wr is not None else None,
        "holdout_n": strong_n or None,
        "baseline_wr": round(base_daily_wr, 1) if base_daily_wr is not None else None,
        "baseline_n": None,
        "live_wr": round(live_wr, 1) if live_wr is not None else None,
        "live_n": live_n,
        "wilson_lb": round(lb, 1) if lb is not None else None,
        "lift_pp": round(lift, 1) if lift is not None else None,
        "mean_bp": round(live_bp, 1) if live_bp is not None else None,
        "strong_wr": round(strong_wr, 1) if strong_wr is not None else None,
        "strong_n": strong_n,
        "strong_bp": round(strong_bp, 1) if strong_bp is not None else None,
        "verdict": verdict,
        "note": note,
    }


def _session_timing_pillar(
    db_path: str | None,
    base: str,
    base_daily_wr: float | None,
    session_summary: dict | None = None,
) -> dict:
    rep = _read_json(os.path.join(base, "timing_report_session.json")) or {}
    mkts = rep.get("markets") if isinstance(rep.get("markets"), dict) else {}
    adopted = [g for g in mkts.values() if isinstance(g, dict) and g.get("verdict") == "ADOPT"]
    oof_trades = sum(int(g.get("closed_trades") or 0) for g in adopted)
    oof_wr = None
    if oof_trades > 0:
        oof_wr = (
            sum(float(g.get("trade_hit") or 0.0) * int(g.get("closed_trades") or 0) for g in adopted)
            / oof_trades
            * 100.0
        )

    live_n = 0
    live_wr = None
    live_bp = None
    st_sum = session_summary
    if st_sum is None and db_path and os.path.exists(db_path):
        try:
            from core import session_timing as st_mod

            st_sum = st_mod.summary(db_path=db_path) or {}
        except Exception:
            st_sum = None
    if isinstance(st_sum, dict):
        tot = st_sum.get("total") if isinstance(st_sum.get("total"), dict) else st_sum
        tr_n = int((tot or {}).get("trades") or 0)
        if tr_n > 0 and (tot or {}).get("trade_hit") is not None:
            live_n = tr_n
            live_wr = float(tot["trade_hit"]) * 100.0
            if tot.get("trade_bp") is not None:
                live_bp = float(tot["trade_bp"]) / max(1, tr_n)

    wins_est = round((live_wr / 100.0) * live_n) if (live_wr is not None and live_n > 0) else 0
    lb = wilson_lower_bound(wins_est, live_n) if live_n > 0 else None
    lift = (live_wr - base_daily_wr) if (live_wr is not None and base_daily_wr is not None) else None

    if live_wr is not None and live_n > 0:
        verdict = "PASS 80%+" if live_wr >= 80.0 else ("ACTIVE" if live_wr >= 60.0 else "WATCH")
    elif oof_wr is not None:
        verdict = "ADOPTED"
    else:
        verdict = "NO DATA"

    return {
        "id": "session_timing",
        "name": "Session Timing Policy",
        "holdout_wr": round(oof_wr, 1) if oof_wr is not None else None,
        "holdout_n": oof_trades or None,
        "baseline_wr": round(base_daily_wr, 1) if base_daily_wr is not None else None,
        "baseline_n": None,
        "live_wr": round(live_wr, 1) if live_wr is not None else None,
        "live_n": live_n,
        "wilson_lb": round(lb, 1) if lb is not None else None,
        "lift_pp": round(lift, 1) if lift is not None else None,
        "mean_bp": round(live_bp, 1) if live_bp is not None else None,
        "verdict": verdict,
        "note": f"{len(adopted)}/{len(mkts)} markets adopted" if mkts else "Session swing & pullback filter",
    }


def _confluence_matrix(
    conn: sqlite3.Connection,
    sniper_pillar: dict,
    ta_align: tuple[int, int, float] | None = None,
) -> tuple[list[dict], float | None]:
    rows_out: list[dict] = []
    base_wr: float | None = None

    if not _has_table(conn, "prediction_log"):
        return rows_out, base_wr

    pcols = _table_cols(conn, "prediction_log")
    if not ({"date", "asset", "signal", "actual_next_ret", "correct"} <= pcols):
        return rows_out, base_wr

    r_raw = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END), "
        "AVG(CASE WHEN signal='BUY' THEN actual_next_ret ELSE -actual_next_ret END) "
        "FROM prediction_log "
        "WHERE actual_next_ret IS NOT NULL AND signal IN ('BUY','SELL') AND correct IS NOT NULL"
    ).fetchone()
    raw_n = int(r_raw[0] or 0)
    raw_w = int(r_raw[1] or 0)
    if raw_n > 0:
        base_wr = (raw_w / raw_n) * 100.0
        rows_out.append({
            "layer": "1. Raw Daily Ensemble (BUY / SELL)",
            "trades": raw_n,
            "win_rate": round(base_wr, 1),
            "wilson_lb": round(wilson_lower_bound(raw_w, raw_n) or 0.0, 1),
            "lift_pp": 0.0,
            "mean_bp": round(float(r_raw[2] or 0.0) * 10000.0, 1),
            "status": "BASELINE",
        })

    if "sig_shown" in pcols:
        r_gate = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END), "
            "AVG(CASE WHEN signal='BUY' THEN actual_next_ret ELSE -actual_next_ret END) "
            "FROM prediction_log "
            "WHERE actual_next_ret IS NOT NULL AND signal IN ('BUY','SELL') "
            "AND sig_shown IN ('BUY','SELL') AND correct IS NOT NULL"
        ).fetchone()
        gn, gw = int(r_gate[0] or 0), int(r_gate[1] or 0)
        if gn > 0:
            gwr = (gw / gn) * 100.0
            rows_out.append({
                "layer": "2. Daily + Live Quality Gate (sig_shown)",
                "trades": gn,
                "win_rate": round(gwr, 1),
                "wilson_lb": round(wilson_lower_bound(gw, gn) or 0.0, 1),
                "lift_pp": round(gwr - (base_wr or gwr), 1),
                "mean_bp": round(float(r_gate[2] or 0.0) * 10000.0, 1),
                "status": "PASS 80%+" if gwr >= 80.0 else "FILTER",
            })

    if _has_table(conn, "session_timing_log") and {"date", "asset", "pos"} <= _table_cols(conn, "session_timing_log"):
        r_sess = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN p.correct=1 THEN 1 ELSE 0 END), "
            "AVG(CASE WHEN p.signal='BUY' THEN p.actual_next_ret ELSE -p.actual_next_ret END) "
            "FROM prediction_log p "
            "JOIN (SELECT DISTINCT date, asset, pos FROM session_timing_log WHERE pos != 0) s "
            "  ON p.date = s.date AND p.asset = s.asset "
            "WHERE p.actual_next_ret IS NOT NULL AND p.correct IS NOT NULL "
            "  AND ((p.signal='BUY' AND s.pos > 0) OR (p.signal='SELL' AND s.pos < 0))"
        ).fetchone()
        sn, sw = int(r_sess[0] or 0), int(r_sess[1] or 0)
        if sn > 0:
            swr = (sw / sn) * 100.0
            rows_out.append({
                "layer": "3. Daily + Session Timing Alignment",
                "trades": sn,
                "win_rate": round(swr, 1),
                "wilson_lb": round(wilson_lower_bound(sw, sn) or 0.0, 1),
                "lift_pp": round(swr - (base_wr or swr), 1),
                "mean_bp": round(float(r_sess[2] or 0.0) * 10000.0, 1),
                "status": "PASS 80%+" if swr >= 80.0 else ("NEAR 80%" if swr >= 75.0 else "ACTIVE"),
            })

    if ta_align is not None:
        tn, tw, t_mean_bp = ta_align
        if tn > 0:
            twr = (tw / tn) * 100.0
            rows_out.append({
                "layer": "4. Daily + Proven TA (BH-FDR) Alignment",
                "trades": tn,
                "win_rate": round(twr, 1),
                "wilson_lb": round(wilson_lower_bound(tw, tn) or 0.0, 1),
                "lift_pp": round(twr - (base_wr or twr), 1),
                "mean_bp": round(t_mean_bp, 1),
                "status": "PASS 80%+" if twr >= 80.0 else "NEAR 80%",
            })

    if _has_table(conn, "hourly_recommendations_log") and {"hit", "pnl_bp", "consensus"} <= _table_cols(
        conn, "hourly_recommendations_log"
    ):
        r_rl_dpg = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN hit=1 THEN 1 ELSE 0 END), AVG(pnl_bp) "
            "FROM hourly_recommendations_log "
            "WHERE hit IS NOT NULL AND consensus IN ('RL LONG (DPG)', 'RL SHORT (DPG)')"
        ).fetchone()
        dn, dw = int(r_rl_dpg[0] or 0), int(r_rl_dpg[1] or 0)
        if dn > 0:
            dwr = (dw / dn) * 100.0
            rows_out.append({
                "layer": "5. 1H Universal RL Standalone (DPG)",
                "trades": dn,
                "win_rate": round(dwr, 1),
                "wilson_lb": round(wilson_lower_bound(dw, dn) or 0.0, 1),
                "lift_pp": round(dwr - (base_wr or dwr), 1),
                "mean_bp": round(float(r_rl_dpg[2] or 0.0), 1),
                "status": "PASS 80%+" if dwr >= 80.0 else "NEAR 80%",
            })

        r_rl_str = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN hit=1 THEN 1 ELSE 0 END), AVG(pnl_bp) "
            "FROM hourly_recommendations_log "
            "WHERE hit IS NOT NULL AND consensus IN ('STRONG LONG', 'STRONG SHORT')"
        ).fetchone()
        cn, cw = int(r_rl_str[0] or 0), int(r_rl_str[1] or 0)
        if cn > 0:
            cwr = (cw / cn) * 100.0
            rows_out.append({
                "layer": "6. 1H Universal RL + Daily Strong Confluence",
                "trades": cn,
                "win_rate": round(cwr, 1),
                "wilson_lb": round(wilson_lower_bound(cw, cn) or 0.0, 1),
                "lift_pp": round(cwr - (base_wr or cwr), 1),
                "mean_bp": round(float(r_rl_str[2] or 0.0), 1),
                "status": "PASS 80%+" if cwr >= 80.0 else "NEAR 80%",
            })

    if sniper_pillar.get("holdout_wr") is not None and sniper_pillar.get("holdout_n"):
        swr = float(sniper_pillar["holdout_wr"])
        sn = int(sniper_pillar["holdout_n"])
        sw_est = round((swr / 100.0) * sn)
        rows_out.append({
            "layer": f"7. Sniper 80%+ Levels Gate ({sniper_pillar.get('qualified_assets', 0)} assets, OOF)",
            "trades": sn,
            "win_rate": round(swr, 1),
            "wilson_lb": round(wilson_lower_bound(sw_est, sn) or 0.0, 1),
            "lift_pp": round(swr - (base_wr or swr), 1),
            "mean_bp": sniper_pillar.get("mean_bp"),
            "status": "PASS 80%+" if swr >= 80.0 else "ACTIVE",
        })

    return rows_out, base_wr


def _calibration_and_drift(conn: sqlite3.Connection, rolling_days: int = 60) -> tuple[dict, dict]:
    empty_cal = {"status": "NO DATA", "spread_pp": None, "buckets": []}
    empty_drift = {
        "window_days": rolling_days,
        "healthy_groups": 0,
        "inverted_groups": 0,
        "quarantine_groups": 0,
        "groups": [],
        "quarantine_assets": [],
    }
    if not _has_table(conn, "prediction_log"):
        return empty_cal, empty_drift

    pcols = _table_cols(conn, "prediction_log")
    if not ({"date", "asset", "signal", "probability", "actual_next_ret", "correct"} <= pcols):
        return empty_cal, empty_drift

    dates = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT date FROM prediction_log "
            "WHERE actual_next_ret IS NOT NULL AND correct IS NOT NULL "
            "ORDER BY date DESC LIMIT ?",
            (int(rolling_days),),
        ).fetchall()
    ]
    if not dates:
        return empty_cal, empty_drift

    cutoff = dates[-1]
    buckets = []
    for lo, hi in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.50)):
        row = conn.execute(
            "SELECT COUNT(*), AVG(CASE WHEN correct=1 THEN 1.0 ELSE 0.0 END), "
            "AVG(CASE WHEN signal='BUY' THEN actual_next_ret ELSE -actual_next_ret END) "
            "FROM prediction_log "
            "WHERE date >= ? AND actual_next_ret IS NOT NULL "
            "AND signal IN ('BUY','SELL') AND correct IS NOT NULL "
            "AND ABS(probability-0.5) >= ? AND ABS(probability-0.5) < ?",
            (cutoff, lo, hi),
        ).fetchone()
        n = int(row[0] or 0)
        if n > 0:
            buckets.append({
                "bucket": f"{lo:.2f}-{hi:.2f}",
                "rows": n,
                "accuracy": round(float(row[1] or 0.0) * 100.0, 1),
                "mean_bp": round(float(row[2] or 0.0) * 10000.0, 1),
            })

    cal_status = "NO DATA"
    spread_pp = None
    if len(buckets) >= 2:
        spread_pp = round(buckets[-1]["accuracy"] - buckets[0]["accuracy"], 1)
        accs = [b["accuracy"] for b in buckets]
        non_decreasing = all(accs[i + 1] >= accs[i] - 1.5 for i in range(len(accs) - 1))
        if spread_pp < -2.0:
            cal_status = "INVERTED"
        elif non_decreasing and spread_pp >= 2.0:
            cal_status = "MONOTONIC"
        else:
            cal_status = "FLAT / MIXED"

    cal_summary = {
        "status": cal_status,
        "window_days": len(dates),
        "spread_pp": spread_pp,
        "buckets": buckets,
    }

    a2g = _asset_to_group()
    raw_rows = conn.execute(
        "SELECT asset, COUNT(*), "
        "SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN ABS(probability-0.5) >= 0.15 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN ABS(probability-0.5) >= 0.15 AND correct=1 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN ABS(probability-0.5) < 0.10 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN ABS(probability-0.5) < 0.10 AND correct=1 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN signal='BUY' THEN actual_next_ret ELSE -actual_next_ret END) "
        "FROM prediction_log "
        "WHERE date >= ? AND actual_next_ret IS NOT NULL "
        "AND signal IN ('BUY','SELL') AND correct IS NOT NULL "
        "GROUP BY asset",
        (cutoff,),
    ).fetchall()

    grp_agg: dict[str, list[float]] = {}
    q_assets: list[dict] = []

    for asset, n, wins, hi_n, hi_w, lo_n, lo_w, sum_ret in raw_rows:
        n = int(n or 0)
        wins = int(wins or 0)
        hi_n = int(hi_n or 0)
        hi_w = int(hi_w or 0)
        lo_n = int(lo_n or 0)
        lo_w = int(lo_w or 0)
        sum_ret = float(sum_ret or 0.0)
        grp = a2g.get(str(asset).upper(), "OTHER")
        acc = grp_agg.setdefault(grp, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        acc[0] += 1
        acc[1] += n
        acc[2] += wins
        acc[3] += hi_n
        acc[4] += hi_w
        acc[5] += lo_n
        acc[6] += lo_w
        acc[7] += sum_ret

        if n >= 20:
            awr = (wins / n) * 100.0
            if awr < 38.0:
                q_assets.append({
                    "asset": asset,
                    "group": grp,
                    "trades": n,
                    "win_rate": round(awr, 1),
                    "mean_bp": round((sum_ret / n) * 10000.0, 1),
                })

    q_assets.sort(key=lambda x: (x["win_rate"], x["mean_bp"]))

    group_rows: list[dict] = []
    n_healthy = n_inv = n_quar = 0

    for grp, vals in grp_agg.items():
        assets_cnt, n, wins, hi_n, hi_w, lo_n, lo_w, sum_ret = vals
        if n < 15:
            continue
        wr = (wins / n) * 100.0
        hi_wr = (hi_w / hi_n * 100.0) if hi_n >= 10 else None
        lo_wr = (lo_w / lo_n * 100.0) if lo_n >= 10 else None
        slope = (hi_wr - lo_wr) if (hi_wr is not None and lo_wr is not None) else None
        mean_bp = (sum_ret / n) * 10000.0

        if wr < 46.0 and n >= 50:
            status = "SNIPER-ONLY"
            action = "Suppress raw daily signals; require Sniper 80%+ or 1H RL confluence"
            n_quar += 1
        elif slope is not None and slope < -4.0:
            status = "INVERTED CONF"
            action = "Cap probability sizing; gate entries via 1H RL / Session Timing"
            n_inv += 1
        else:
            status = "HEALTHY"
            action = "Calibrated directional flow; standard confluence rules apply"
            n_healthy += 1

        group_rows.append({
            "group": grp,
            "assets": int(assets_cnt),
            "rows": int(n),
            "win_rate": round(wr, 1),
            "high_conf_wr": round(hi_wr, 1) if hi_wr is not None else None,
            "conf_slope_pp": round(slope, 1) if slope is not None else None,
            "mean_bp": round(mean_bp, 1),
            "status": status,
            "action": action,
        })

    order_rank = {"SNIPER-ONLY": 0, "INVERTED CONF": 1, "HEALTHY": 2}
    group_rows.sort(key=lambda r: (order_rank.get(r["status"], 9), r["win_rate"]))

    drift_summary = {
        "window_days": len(dates),
        "healthy_groups": n_healthy,
        "inverted_groups": n_inv,
        "quarantine_groups": n_quar,
        "groups": group_rows,
        "quarantine_assets": q_assets[:15],
    }
    return cal_summary, drift_summary


def compute_stack_audit(
    conn: sqlite3.Connection,
    base: str | None = None,
    db_path: str | None = None,
    rolling_days: int = 60,
    session_summary: dict | None = None,
) -> dict:
    """Compute full 80%+ stack live reconciliation and drift audit."""
    base_dir = base or BASE
    sniper = _sniper_levels_pillar(conn, base_dir)
    ta_pil, ta_align = _proven_ta_and_alignment(conn)
    confluence, base_daily_wr = _confluence_matrix(conn, sniper, ta_align=ta_align)
    rl_pil = _universal_rl_pillar(conn, base_daily_wr)
    sess_pil = _session_timing_pillar(db_path, base_dir, base_daily_wr, session_summary=session_summary)
    cal, drift = _calibration_and_drift(conn, rolling_days=rolling_days)

    return {
        "pillars_80": [sniper, ta_pil, rl_pil, sess_pil],
        "confluence_matrix": confluence,
        "calibration": cal,
        "drift_quarantine": drift,
    }


def compute_stack_audit_cached(
    db_path: str,
    base: str | None = None,
    rolling_days: int = 60,
    session_summary: dict | None = None,
) -> dict | None:
    """TTL + mtime cached wrapper for instant WebUI `/research` rendering."""
    base_dir = base or BASE
    if not db_path or not os.path.exists(db_path):
        return None
    key = (os.path.normcase(os.path.abspath(db_path)), os.path.normcase(os.path.abspath(base_dir)))
    now = time.monotonic()
    try:
        mtime = os.path.getmtime(db_path)
    except OSError:
        mtime = 0.0
    lp_path = os.path.join(base_dir, "levels_policy.json")
    try:
        mtime += os.path.getmtime(lp_path)
    except OSError:
        pass

    hit = _AUDIT_CACHE.get(key)
    if hit is not None and (now - hit[0]) < _AUDIT_TTL_S and hit[1] == mtime:
        return hit[2]

    conn = sqlite3.connect(db_path)
    try:
        res = compute_stack_audit(
            conn,
            base=base_dir,
            db_path=db_path,
            rolling_days=rolling_days,
            session_summary=session_summary,
        )
    finally:
        conn.close()
    _AUDIT_CACHE[key] = (now, mtime, res)
    return res
