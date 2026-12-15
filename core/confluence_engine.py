"""High-Conviction Confluence Filter & Multi-Engine Synergy (v2).

Unifies all independent signal and risk layers without modifying or disabling base models:
1. Directional rank & conviction from `core.session_split` (q, z, strong)
2. Session Timing Policy state (`core.session_timing`)
3. Group relative strength from `core.hybrid_rank` (top/bottom deciles)
4. Volatility regime veto from `core.vol_regime` + leading VIX9D/VIX3M & MOEX RVI/RGBI stress
5. Intraday execution timing from `core.rl_recommendations` (WAIT PULLBACK vs EXECUTE NOW)
6. Stage-2 BH-FDR Proven TA alignment (`ta_signal_log`)
7. Multi-horizon Model Rank (`rel_model_log`) and Guru Council (`guru_log`) fundamental check
8. Orthogonal flow overlays: FINRA short-volume crowding (`finra_shvol`) & Crypto Perp funding/OI (`crypto_perp`)
9. Event & Dividend Calendar Shield (`event_calendar`: Earnings, Ex-Div, FOMC/CPI/CBR, PEAD)
10. Rolling 60-day Drift Quarantine feedback (`core.research_audit`)
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing

from core import dashboard


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _load_proven_ta_map(db_path: str) -> dict[str, dict]:
    """Latest 3 trading days of Stage-2 BH-FDR proven TA signals per asset (read-only)."""
    out: dict[str, dict] = {}
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as con:
            if not _table_exists(con, "ta_signal_log"):
                return out
            dates = [
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT date FROM ta_signal_log ORDER BY date DESC LIMIT 3"
                ).fetchall()
            ]
            if not dates:
                return out
            min_d = min(dates)
            rows = con.execute(
                "SELECT asset, signal, side, date FROM ta_signal_log "
                "WHERE date >= ? ORDER BY date DESC",
                (min_d,),
            ).fetchall()
            for asset, sig, side, d_str in rows:
                key = str(asset).upper()
                if key not in out:
                    out[key] = {"side": int(side or 0), "signal": str(sig or ""), "date": str(d_str)}
    except Exception:
        return {}
    return out


def _load_model_rank_map(db_path: str) -> dict[str, dict]:
    """Latest 20d (fallback 5d) cross-sectional Model Rank percentile per asset (read-only)."""
    out: dict[str, dict] = {}
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as con:
            if not _table_exists(con, "rel_model_log"):
                return out
            max_d = con.execute("SELECT MAX(date) FROM rel_model_log").fetchone()[0]
            if not max_d:
                return out
            rows = con.execute(
                "SELECT asset, h, rank, n, third FROM rel_model_log "
                "WHERE date = ? AND h IN (20, 5) ORDER BY h DESC",
                (max_d,),
            ).fetchall()
            for asset, h, rank, n, third in rows:
                key = str(asset).upper()
                if key in out:
                    continue
                n_val = max(1, int(n or 1))
                r_val = int(rank or (n_val // 2))
                pct = (n_val - r_val) / max(1, n_val - 1) if n_val > 1 else 0.5
                out[key] = {"pct": pct, "h": int(h), "third": str(third or "")}
    except Exception:
        return {}
    return out


def _load_guru_map(db_path: str) -> dict[str, dict]:
    """Latest Guru Council verdict per equity asset (read-only)."""
    out: dict[str, dict] = {}
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as con:
            if not _table_exists(con, "guru_log"):
                return out
            rows = con.execute(
                "SELECT g.asset, g.council_verdict, g.council_pct, g.munger_score "
                "FROM guru_log g "
                "INNER JOIN (SELECT asset, MAX(date) AS md FROM guru_log GROUP BY asset) m "
                "  ON g.asset = m.asset AND g.date = m.md"
            ).fetchall()
            for asset, verdict, pct, munger in rows:
                out[str(asset).upper()] = {
                    "verdict": str(verdict or "HOLD").upper(),
                    "pct": float(pct) if pct is not None else 50.0,
                    "munger": int(munger) if munger is not None else 1,
                }
    except Exception:
        return {}
    return out


def _load_drift_quarantine_groups(db_path: str) -> set[str]:
    """Read-only set of asset groups currently flagged in rolling 60-day drift quarantine."""
    try:
        from core import research_audit
        snap = research_audit.snapshot(db_path) or {}
        dq = snap.get("drift_quarantine") or {}
        quarantined = set()
        for g in dq.get("groups") or []:
            st = str(g.get("status") or "").upper()
            if st in ("QUARANTINE", "INVERTED"):
                quarantined.add(str(g.get("group") or "").upper())
        return quarantined
    except Exception:
        return set()


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(0.02, min(0.98, float(p)))
    return math.log(p / (1.0 - p))


def get_high_conviction_confluence(db_path=None, sessions_data: dict | None = None) -> dict:
    """Build high-conviction trade ideas unified across all calibrated model & risk layers."""
    from core import hybrid_rank as hr_mod
    from core import session_split as ss_mod
    from core import vol_regime as vr_mod

    target_db = db_path or hr_mod.DB_PATH

    # 1. Fetch current Sessions data if not already provided
    if sessions_data is None:
        sessions_data = dashboard.session_split(target_db)
    timing_data = sessions_data.get("timing", {})
    assets_dict = sessions_data.get("assets", {})

    # 2. Fetch Hybrid Rank latest groups directly
    hr_groups = hr_mod.latest(target_db) or {}
    hr_ranks = {}
    for grp, rows in hr_groups.items():
        if not rows:
            continue
        n = len(rows)
        for r in rows:
            asset = r.get("asset")
            rank = r.get("rank", n // 2)
            pct = (n - rank) / max(1, n - 1) if n > 1 else 1.0
            hr_ranks[asset] = {"grp": grp, "pct": pct, "score": r.get("score", 0.0)}

    # 3. Fetch Vol Regime latest counts + leading VIX9D/VIX3M & MOEX RVI/RGBI stress
    vol_latest = vr_mod.latest(target_db) or {}
    vol_counts = vol_latest.get("counts", {})
    total_vol = sum(vol_counts.values()) or 1
    rough_frac = vol_counts.get("rough", 0) / total_vol
    macro_stress = vol_latest.get("macro_stress") or {}
    global_stress = macro_stress.get("global") or {}
    moex_stress = macro_stress.get("moex") or {}
    market_storm = bool(rough_frac >= 0.35 or global_stress.get("backwardation"))
    storm_map = dashboard.vol_storm_map(target_db) or {}

    # 4. Fetch 1H Intraday Execution RL recommendations
    rl_recs = dashboard.rl_recommendations(target_db) or {}
    if isinstance(rl_recs, dict) and "recommendations" not in rl_recs:
        rl_items = rl_recs
    else:
        rl_items = {r["asset"]: r for r in rl_recs.get("recommendations", [])}

    # 5. Fetch additive synergy layers (all read-only & fail-safe)
    ta_map = _load_proven_ta_map(target_db)
    mr_map = _load_model_rank_map(target_db)
    guru_map = _load_guru_map(target_db)
    drift_groups = _load_drift_quarantine_groups(target_db)

    try:
        finra_map = ss_mod.latest_finra_crowding(target_db)
    except Exception:
        finra_map = {}

    try:
        import crypto_perp_fetch
        perp_map = crypto_perp_fetch.latest_crypto_perp(target_db)
    except Exception:
        perp_map = {}

    try:
        import event_calendar_fetch
        event_map = event_calendar_fetch.load_event_map(db_path=target_db)
    except Exception:
        event_calendar_fetch = None
        event_map = {}

    confluent_signals = []

    for asset, info in assets_dict.items():
        if storm_map.get(asset, 0.0) >= 0.78:
            continue
        today_calls = info.get("today", [])
        if not today_calls:
            continue

        mkt = info.get("market")
        asset_up = str(asset).upper()
        mkt_up = str(mkt or "").upper()

        timing_info = (timing_data.get("assets") or {}).get(asset, {})
        timing_action = timing_info.get("action", "")
        timing_pos = timing_info.get("pos", 0)

        ta_info = ta_map.get(asset_up) or {}
        mr_info = mr_map.get(asset_up) or {}
        guru_info = guru_map.get(asset_up) or {}
        finra_info = finra_map.get(asset_up) or {}
        perp_info = perp_map.get(asset_up) or {}
        ev_info = (
            event_calendar_fetch.event_for_asset(asset_up, mkt_up, event_map)
            if event_calendar_fetch is not None
            else {"event_risk": "NONE", "pead_window": False, "note": ""}
        )

        is_drift_q = mkt_up in drift_groups or str(hr_ranks.get(asset, {}).get("grp") or "").upper() in drift_groups
        rus_local_storm = bool(mkt_up == "RUS" and moex_stress.get("rus_storm"))

        for c in today_calls:
            side = c.get("side")  # BUY, SELL, or WAIT
            if side not in ("BUY", "SELL"):
                continue
            if (side == "BUY" and timing_pos < 0) or (side == "SELL" and timing_pos > 0):
                continue

            exp_side = 1 if side == "BUY" else -1
            conf = float(c.get("conf", 0.5))
            target = c.get("target")
            is_strong = bool(c.get("strong", False))

            # Hybrid Rank alignment
            hr_info = hr_ranks.get(asset, {})
            hr_pct = float(hr_info.get("pct", 0.5))
            if hr_info and ((side == "BUY" and hr_pct < 0.25) or (side == "SELL" and hr_pct > 0.75)):
                continue
            aligned = bool((side == "BUY" and hr_pct >= 0.50) or (side == "SELL" and hr_pct <= 0.50))

            # Proven TA (BH-FDR) alignment
            ta_aligned = bool(ta_info and ta_info.get("side") == exp_side)
            ta_signal = ta_info.get("signal", "") if ta_aligned else ""

            # Model Rank (20d/5d) alignment
            mr_pct = mr_info.get("pct")
            mr_aligned = bool(
                mr_pct is not None
                and ((side == "BUY" and mr_pct >= 0.65) or (side == "SELL" and mr_pct <= 0.35))
            )

            # Intraday 1H Execution RL advice
            rl_asset = rl_items.get(asset, {})
            rl_exec = rl_asset.get("intraday") or {}
            rl_aligned = bool(rl_asset.get("side") == exp_side)
            if rl_aligned and rl_exec.get("available"):
                raw_dec = rl_exec.get("decision") or rl_exec.get("action")
                exec_action = raw_dec if raw_dec in ("EXECUTE NOW", "WAIT PULLBACK") else "FLAT"
                wait_bp = rl_exec.get("wait_adv_bp")
                if wait_bp is None:
                    wait_bp = rl_exec.get("wait_advantage_bp", 0.0)
            else:
                exec_action = "FLAT"
                wait_bp = 0.0

            # Multi-engine agreement rescue: allow non-strong calls when >= 2 orthogonal layers confirm
            extra_confirmations = int(ta_aligned) + int(mr_aligned) + int(rl_aligned) + int(timing_pos == exp_side)
            rescued_by_synergy = bool((not aligned) and (not is_strong) and extra_confirmations >= 2)
            if not aligned and not is_strong and not rescued_by_synergy:
                continue

            # Flow & Fundamental overlays
            flow_tag = ""
            flow_aligned = False
            flow_conflict = False
            if finra_info:
                cr = finra_info.get("crowding", "NEUTRAL")
                flow_tag = f"FINRA:{cr} (z={finra_info.get('z60', 0):+.1f})"
                if (side == "BUY" and cr == "LOW_SHORT") or (side == "SELL" and cr == "HEAVY_SHORT"):
                    flow_aligned = True
                elif side == "BUY" and cr == "HEAVY_SHORT":
                    flow_conflict = True
            elif perp_info:
                cr = perp_info.get("crowding", "NEUTRAL")
                flow_tag = f"PERP:{cr} (z={perp_info.get('funding_z30', 0):+.1f})"
                if (side == "BUY" and cr == "CROWDED_SHORT") or (side == "SELL" and cr == "CROWDED_LONG"):
                    flow_aligned = True
                elif (side == "BUY" and cr == "CROWDED_LONG") or (side == "SELL" and cr == "CROWDED_SHORT"):
                    flow_conflict = True

            guru_verdict = guru_info.get("verdict", "")
            guru_headwind = bool(side == "BUY" and guru_verdict == "AVOID")
            guru_tailwind = bool(side == "BUY" and guru_verdict == "BUY")

            # Calibrated log-odds probability combining orthogonal evidence layers
            base_p = max(0.54, min(0.84, 0.50 + (conf - 0.50) * 0.90))
            lo = _logit(base_p)
            reasons = []
            risk_flags = []

            if is_strong:
                lo += 0.65
                reasons.append("Session Strong")
            if aligned:
                lo += 0.35
                reasons.append(f"Hybrid Rank {round(hr_pct * 100)}%")
            if timing_pos == exp_side:
                lo += 0.45
                reasons.append("Timing Policy")
            if ta_aligned:
                lo += 0.40
                reasons.append(f"Proven TA ({ta_signal})")
            if mr_aligned:
                lo += 0.25
                reasons.append(f"Model Rank {round(mr_pct * 100)}%")
            if rl_aligned and exec_action in ("EXECUTE NOW", "WAIT PULLBACK"):
                lo += 0.30
                reasons.append(f"1H RL {exec_action}")
            if flow_aligned:
                lo += 0.25
                reasons.append(flow_tag)
            if ev_info.get("pead_window") and side == "BUY":
                lo += 0.20
                reasons.append("PEAD Drift")
            if guru_tailwind:
                lo += 0.15
                reasons.append("Guru BUY")

            # Risk penalties (never delete/disable existing signals; adjust calibrated probability & flags)
            if market_storm:
                lo -= 0.55
                risk_flags.append("Market Storm")
            if rus_local_storm:
                lo -= 0.45
                risk_flags.append("MOEX RVI/RGBI Stress")
            if ev_info.get("event_risk") == "HIGH":
                lo -= 0.55
                risk_flags.append(ev_info.get("note") or "Binary Event Risk")
            elif ev_info.get("event_risk") == "MED":
                lo -= 0.20
                risk_flags.append(ev_info.get("note") or "Macro Event")
            if flow_conflict:
                lo -= 0.30
                risk_flags.append(f"Crowded Flow ({flow_tag})")
            if guru_headwind:
                lo -= 0.25
                risk_flags.append("Guru AVOID")
            if is_drift_q:
                lo -= 0.35
                risk_flags.append("Drift Quarantine")

            calibrated_prob = round(_sigmoid(lo), 3)

            # Backward-compatible conviction_score (0..98) aligned with calibrated_prob
            conviction_score = round(conf * 100)
            if is_strong:
                conviction_score = max(conviction_score, 75)
            if aligned:
                conviction_score += 10
            if ta_aligned:
                conviction_score += 6
            if mr_aligned:
                conviction_score += 4
            if flow_aligned:
                conviction_score += 4
            if market_storm or rus_local_storm:
                conviction_score -= 20
            if ev_info.get("event_risk") == "HIGH":
                conviction_score -= 12
            if is_drift_q:
                conviction_score -= 8
            conviction_score = min(98, max(50, conviction_score))

            if calibrated_prob >= 0.86 and len(reasons) >= 3 and not risk_flags:
                tier = "TIER_1"
            elif calibrated_prob >= 0.78:
                tier = "TIER_2"
            else:
                tier = "TIER_3"

            confluent_signals.append({
                "asset": asset,
                "market": mkt,
                "target": target,
                "side": side,
                "confidence": conf,
                "strong": is_strong,
                "hr_group": hr_info.get("grp", "-"),
                "hr_percentile": round(hr_pct * 100, 1),
                "timing_action": timing_action or ("LONG" if timing_pos > 0 else "SHORT" if timing_pos < 0 else "FLAT"),
                "timing_held": timing_info.get("held", 0),
                "timing_net_bp": timing_info.get("net_bp"),
                "exec_action": exec_action,
                "wait_advantage_bp": wait_bp,
                "conviction_score": conviction_score,
                "market_storm": market_storm,
                # Additive v2 synergy fields
                "calibrated_prob": calibrated_prob,
                "tier": tier,
                "ta_aligned": ta_aligned,
                "ta_signal": ta_signal,
                "model_rank_pct": round(mr_pct * 100, 1) if mr_pct is not None else None,
                "guru_verdict": guru_verdict or None,
                "flow_tag": flow_tag or None,
                "event_risk": ev_info.get("event_risk", "NONE"),
                "event_note": ev_info.get("note", ""),
                "pead_window": bool(ev_info.get("pead_window", False)),
                "drift_quarantined": is_drift_q,
                "rescued_by_synergy": rescued_by_synergy,
                "confluence_reasons": reasons,
                "risk_flags": risk_flags,
            })

    confluent_signals.sort(
        key=lambda x: (x["calibrated_prob"], x["conviction_score"], x["confidence"]),
        reverse=True,
    )

    return {
        "signals": confluent_signals,
        "high_conviction": [s for s in confluent_signals if s["conviction_score"] >= 75],
        "tier1": [s for s in confluent_signals if s["tier"] == "TIER_1"],
        "market_storm": market_storm,
        "macro_stress": macro_stress,
        "drift_quarantine_groups": sorted(drift_groups),
        "total": len(confluent_signals),
    }
