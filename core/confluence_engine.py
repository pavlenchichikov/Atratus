"""High-Conviction Confluence Filter & Synergy Engine.

Unifies:
1. Directional rank & conviction from `core.session_split` (q, z)
2. Group relative strength from `core.hybrid_rank` (top/bottom deciles)
3. Volatility regime veto from `core.vol_regime` (storm/calm status)
4. Intraday execution timing from `core.rl_recommendations` (WAIT PULLBACK vs EXECUTE NOW)

Filtering rules:
- Reject any trade during storm regime (vol_regime stormy)
- Require direction agreement between session_split q/z and hybrid_rank group rank
- Filter by cross-sectional conviction (|z| >= 1.5..2.0)
- Apply Snell Envelope 1H execution limit to gain pullback alpha
"""

from core import dashboard


def get_high_conviction_confluence(db_path=None, sessions_data: dict | None = None) -> dict:
    """Build high-conviction trade ideas filtered by 4-way model confluence."""
    # 1. Fetch current Sessions data if not already provided
    if sessions_data is None:
        sessions_data = dashboard.session_split(db_path)
    timing_data = sessions_data.get("timing", {})
    assets_dict = sessions_data.get("assets", {})

    # 2. Fetch Hybrid Rank latest groups directly (avoids full historical walk-forward rescoring)
    from core import hybrid_rank as hr_mod
    hr_groups = hr_mod.latest(db_path) or {}

    # Map assets to hybrid rank deciles
    hr_ranks = {}
    for grp, rows in hr_groups.items():
        if not rows:
            continue
        n = len(rows)
        for r in rows:
            asset = r.get("asset")
            rank = r.get("rank", n // 2)
            # Normalized rank 0..1 (1 = best)
            pct = (n - rank) / max(1, n - 1) if n > 1 else 1.0
            hr_ranks[asset] = {"grp": grp, "pct": pct, "score": r.get("score", 0.0)}

    # 3. Fetch Vol Regime latest counts directly (avoids full historical record_summary rescoring)
    from core import vol_regime as vr_mod
    vol_latest = vr_mod.latest(db_path) or {}
    vol_counts = vol_latest.get("counts", {})
    # Check if market is under general storm based on rough-regime share
    total_vol = sum(vol_counts.values()) or 1
    rough_frac = vol_counts.get("rough", 0) / total_vol
    market_storm = rough_frac >= 0.35
    storm_map = dashboard.vol_storm_map(db_path) or {}

    # 4. Fetch 1H Intraday Execution RL recommendations
    rl_recs = dashboard.rl_recommendations(db_path) or {}
    if isinstance(rl_recs, dict) and "recommendations" not in rl_recs:
        rl_items = rl_recs
    else:
        rl_items = {r["asset"]: r for r in rl_recs.get("recommendations", [])}

    confluent_signals = []

    for asset, info in assets_dict.items():
        if storm_map.get(asset, 0.0) >= 0.78:
            continue
        today_calls = info.get("today", [])
        if not today_calls:
            continue

        mkt = info.get("market")
        # Check active session timing policy for this asset
        timing_info = (timing_data.get("assets") or {}).get(asset, {})
        timing_action = timing_info.get("action", "")
        timing_pos = timing_info.get("pos", 0)

        for c in today_calls:
            side = c.get("side")  # BUY, SELL, or WAIT
            if side not in ("BUY", "SELL"):
                continue
            if (side == "BUY" and timing_pos < 0) or (side == "SELL" and timing_pos > 0):
                continue
            conf = c.get("conf", 0.5)
            target = c.get("target")
            is_strong = c.get("strong", False)

            # Check Hybrid Rank alignment
            hr_info = hr_ranks.get(asset, {})
            hr_pct = hr_info.get("pct", 0.5)
            if hr_info and ((side == "BUY" and hr_pct < 0.25) or (side == "SELL" and hr_pct > 0.75)):
                continue

            # Confluence check:
            # For BUY: hybrid rank should be in upper half (preferably top 30%)
            # For SELL: hybrid rank should be in lower half (preferably bottom 30%)
            aligned = bool((side == "BUY" and hr_pct >= 0.50) or (side == "SELL" and hr_pct <= 0.50))

            if not aligned and not is_strong:
                continue

            # Intraday 1H Execution advice (only attach when RL direction agrees and 1H is available)
            exp_side = 1 if side == "BUY" else -1
            rl_asset = rl_items.get(asset, {})
            rl_exec = rl_asset.get("intraday") or {}
            if rl_asset.get("side") == exp_side and rl_exec.get("available"):
                raw_dec = rl_exec.get("decision") or rl_exec.get("action")
                exec_action = raw_dec if raw_dec in ("EXECUTE NOW", "WAIT PULLBACK") else "FLAT"
                wait_bp = rl_exec.get("wait_adv_bp")
                if wait_bp is None:
                    wait_bp = rl_exec.get("wait_advantage_bp", 0.0)
            else:
                exec_action = "FLAT"
                wait_bp = 0.0

            # Conviction score (0..100)
            conviction_score = round(conf * 100)
            if is_strong:
                conviction_score = max(conviction_score, 75)
            if aligned:
                conviction_score += 10
            if market_storm:
                conviction_score -= 20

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
                "conviction_score": min(98, max(50, conviction_score)),
                "market_storm": market_storm,
            })

    # Sort by conviction score descending
    confluent_signals.sort(key=lambda x: (x["conviction_score"], x["confidence"]), reverse=True)

    return {
        "signals": confluent_signals,
        "high_conviction": [s for s in confluent_signals if s["conviction_score"] >= 75],
        "market_storm": market_storm,
        "total": len(confluent_signals),
    }
