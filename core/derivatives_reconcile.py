"""Fact reconciliation journal for Derivatives & Options desk.

Persists recommended multi-leg option strategies and actionable StatArb/Basis
spreads in SQLite (market.db) and reconciles them against realized prices and
expiries to track live win rate, ROI, and net PnL.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from typing import Any

import live_intraday as li

_UNDERLYING_DB_ALIAS: dict[str, str] = {
    "SI": "USDRUB",
    "RI": "IMOEX",
    "BR": "BRENT",
    "SPX": "SP500",
    "NDX": "NASDAQ",
}

_ROUND_TRIP_COST_BP = 10.0


def _now_utc_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _ensure_tables(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS deriv_options_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            logged_date TEXT NOT NULL,
            underlying TEXT NOT NULL,
            venue TEXT NOT NULL,
            expiry TEXT NOT NULL,
            dte_at_entry REAL,
            bias TEXT NOT NULL,
            strategy_name TEXT NOT NULL,
            price_type TEXT NOT NULL,
            net_premium REAL NOT NULL,
            max_profit REAL,
            max_loss REAL,
            pop_pct REAL,
            spot_entry REAL NOT NULL,
            legs_json TEXT NOT NULL,
            legs_sig TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            resolved_at TEXT,
            spot_exit REAL,
            payoff_at_exit REAL,
            pnl_per_unit REAL,
            roi_pct REAL,
            hit INTEGER
        )
        """
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_deriv_opt_lookup "
        "ON deriv_options_log (underlying, expiry, status)"
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS deriv_statarb_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            logged_date TEXT NOT NULL,
            kind TEXT NOT NULL,
            pair TEXT NOT NULL,
            asset_a TEXT NOT NULL,
            asset_b TEXT NOT NULL,
            label TEXT,
            signal TEXT NOT NULL,
            side INTEGER NOT NULL,
            beta REAL NOT NULL,
            z_entry REAL NOT NULL,
            spread_bp_entry REAL,
            half_life_d REAL,
            spot_a_entry REAL NOT NULL,
            spot_b_entry REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            exit_reason TEXT,
            resolved_at TEXT,
            z_exit REAL,
            spot_a_exit REAL,
            spot_b_exit REAL,
            pnl_bp REAL,
            hit INTEGER
        )
        """
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_deriv_sa_lookup "
        "ON deriv_statarb_log (pair, status)"
    )


def _legs_signature(legs: list[dict[str, Any]]) -> str:
    parts = []
    for leg in legs:
        parts.append(
            f"{str(leg.get('action', '')).upper()}:{int(leg.get('qty', 1))}:"
            f"{str(leg.get('kind', '')).upper()}:{float(leg.get('strike', 0.0)):.4f}"
        )
    return "|".join(sorted(parts))


def _latest_close_from_db(con: sqlite3.Connection, symbol: str) -> tuple[float | None, str | None]:
    sym = _UNDERLYING_DB_ALIAS.get(symbol.upper(), symbol.upper())
    tbl = sym.lower()
    row = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND lower(name)=?",
        (tbl,),
    ).fetchone()
    if not row:
        return None, None
    real_tbl = row[0]
    try:
        r = con.execute(
            f'SELECT Date, Close FROM "{real_tbl}" '
            "WHERE Close IS NOT NULL AND Close > 0 ORDER BY Date DESC LIMIT 1"
        ).fetchone()
        if r and r[1] is not None:
            return float(r[1]), str(r[0])[:10]
    except sqlite3.Error:
        return None, None
    return None, None


def _close_on_or_after(con: sqlite3.Connection, symbol: str, target_date: str) -> float | None:
    sym = _UNDERLYING_DB_ALIAS.get(symbol.upper(), symbol.upper())
    tbl = sym.lower()
    row = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND lower(name)=?",
        (tbl,),
    ).fetchone()
    if not row:
        return None
    real_tbl = row[0]
    try:
        r = con.execute(
            f'SELECT Close FROM "{real_tbl}" '
            "WHERE Date >= ? AND Close IS NOT NULL AND Close > 0 ORDER BY Date ASC LIMIT 1",
            (target_date,),
        ).fetchone()
        if r and r[0] is not None:
            return float(r[0])
        r2 = con.execute(
            f'SELECT Close FROM "{real_tbl}" '
            "WHERE Close IS NOT NULL AND Close > 0 ORDER BY Date DESC LIMIT 1"
        ).fetchone()
        if r2 and r2[0] is not None:
            return float(r2[0])
    except sqlite3.Error:
        return None
    return None


def compute_option_payoff(
    legs: list[dict[str, Any]],
    spot: float,
    price_type: str,
    net_premium: float,
    max_loss: float | None = None,
    spot_entry: float | None = None,
) -> tuple[float, float, float]:
    """Return (intrinsic_payoff, pnl_per_unit, roi_pct) at the given underlying spot."""
    payoff = 0.0
    for leg in legs:
        kind = str(leg.get("kind") or "").upper()
        action = str(leg.get("action") or "BUY").upper()
        strike = float(leg.get("strike") or 0.0)
        qty = int(leg.get("qty") or 1)
        sign = 1.0 if action == "BUY" else -1.0
        intrinsic = max(0.0, spot - strike) if kind.startswith("C") else max(0.0, strike - spot)
        payoff += sign * qty * intrinsic

    pt = str(price_type or "DEBIT").upper()
    net_debit = abs(float(net_premium)) if pt == "DEBIT" else -abs(float(net_premium))
    pnl = payoff - net_debit

    denom = None
    if max_loss is not None and float(max_loss) > 1e-9:
        denom = float(max_loss)
    elif abs(float(net_premium)) > 1e-9:
        denom = abs(float(net_premium))
    elif spot_entry and float(spot_entry) > 1e-9:
        denom = float(spot_entry) * 0.10
    roi = (pnl / denom) * 100.0 if denom and denom > 1e-9 else 0.0
    return round(payoff, 4), round(pnl, 4), round(roi, 2)


def log_option_strategies(
    analytics: dict[str, Any],
    db_path: str | None = None,
) -> int:
    """Persist recommended option strategies (deduplicated per open underlying/expiry/legs)."""
    if not analytics or analytics.get("error"):
        return 0
    strategies = analytics.get("strategies") or []
    underlying = str(analytics.get("underlying") or "").upper()
    expiry = str(analytics.get("expiry") or "")[:10]
    spot = float(analytics.get("spot") or 0.0)
    if not strategies or not underlying or not expiry or spot <= 0.0:
        return 0

    venue = str(analytics.get("venue") or "")
    bias = str(analytics.get("active_bias") or "NEUTRAL").upper()
    dte = analytics.get("dte")
    now_iso = _now_utc_iso()
    today_str = _today_iso()
    target_db = db_path or li.MARKET_DB
    inserted = 0

    with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
        _ensure_tables(con)
        for strat in strategies:
            legs = strat.get("legs") or []
            if not legs:
                continue
            name = str(strat.get("name") or "Strategy")
            sig = _legs_signature(legs)
            exists = con.execute(
                "SELECT 1 FROM deriv_options_log "
                "WHERE underlying=? AND expiry=? AND strategy_name=? AND bias=? AND legs_sig=? "
                "AND (status='OPEN' OR logged_date=?) LIMIT 1",
                (underlying, expiry, name, bias, sig, today_str),
            ).fetchone()
            if exists:
                continue
            con.execute(
                """
                INSERT INTO deriv_options_log (
                    logged_at, logged_date, underlying, venue, expiry, dte_at_entry,
                    bias, strategy_name, price_type, net_premium, max_profit, max_loss,
                    pop_pct, spot_entry, legs_json, legs_sig, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (
                    now_iso,
                    today_str,
                    underlying,
                    venue,
                    expiry,
                    float(dte) if dte is not None else None,
                    bias,
                    name,
                    str(strat.get("price_type") or "DEBIT").upper(),
                    float(strat.get("net_premium") or 0.0),
                    float(strat["max_profit"]) if strat.get("max_profit") is not None else None,
                    float(strat["max_loss"]) if strat.get("max_loss") is not None else None,
                    float(strat["pop_pct"]) if strat.get("pop_pct") is not None else None,
                    spot,
                    json.dumps(legs, ensure_ascii=False),
                    sig,
                ),
            )
            inserted += 1
        con.commit()
    return inserted


def _parse_statarb_pair(row: dict[str, Any]) -> tuple[str, str, int] | None:
    sig = str(row.get("signal") or "").upper()
    if not sig or sig in ("NEUTRAL", "MEAN REVERTED"):
        return None
    pair = str(row.get("pair") or "")
    kind = str(row.get("kind") or "PAIR").upper()
    if kind == "PAIR" and "/" in pair:
        parts = [p.strip().upper() for p in pair.split("/", 1)]
        asset_a, asset_b = parts[0], parts[1]
        side = 1 if sig.startswith(f"LONG {asset_a}") else (-1 if sig.startswith(f"SHORT {asset_a}") else 0)
        if side == 0:
            side = 1 if float(row.get("z_score") or 0.0) < 0 else -1
        return asset_a, asset_b, side
    if kind == "BASIS" and " - " in pair:
        parts = [p.strip().upper() for p in pair.split(" - ", 1)]
        asset_a, asset_b = parts[0], parts[1]
        side = -1 if ("SHORT " in sig or "CASH & CARRY" in sig) else 1
        return asset_a, asset_b, side
    return None


def log_statarb_signals(
    spreads: list[dict[str, Any]],
    db_path: str | None = None,
) -> int:
    """Persist actionable StatArb / Basis signals (max 1 OPEN trade per pair)."""
    if not spreads:
        return 0
    now_iso = _now_utc_iso()
    today_str = _today_iso()
    target_db = db_path or li.MARKET_DB
    inserted = 0

    with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
        _ensure_tables(con)
        for row in spreads:
            parsed = _parse_statarb_pair(row)
            if not parsed:
                continue
            asset_a, asset_b, side = parsed
            spot_a = row.get("spot_a")
            spot_b = row.get("spot_b")
            if spot_a is None or spot_b is None or float(spot_a) <= 0.0 or float(spot_b) <= 0.0:
                continue
            pair = str(row.get("pair") or f"{asset_a} / {asset_b}")
            exists = con.execute(
                "SELECT 1 FROM deriv_statarb_log WHERE pair=? AND status='OPEN' LIMIT 1",
                (pair,),
            ).fetchone()
            if exists:
                continue
            con.execute(
                """
                INSERT INTO deriv_statarb_log (
                    logged_at, logged_date, kind, pair, asset_a, asset_b, label,
                    signal, side, beta, z_entry, spread_bp_entry, half_life_d,
                    spot_a_entry, spot_b_entry, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (
                    now_iso,
                    today_str,
                    str(row.get("kind") or "PAIR").upper(),
                    pair,
                    asset_a,
                    asset_b,
                    str(row.get("label") or ""),
                    str(row.get("signal") or ""),
                    int(side),
                    float(row.get("beta") or 1.0),
                    float(row.get("z_score") or 0.0),
                    float(row.get("spread_bp") or 0.0),
                    float(row["half_life_d"]) if row.get("half_life_d") is not None else None,
                    float(spot_a),
                    float(spot_b),
                ),
            )
            inserted += 1
        con.commit()
    return inserted


def reconcile_option_strategies(
    db_path: str | None = None,
    spot_overrides: dict[str, float] | None = None,
    today_override: str | None = None,
) -> dict[str, int]:
    """Update live MTM and settle expired option strategies against realized underlying prices."""
    target_db = db_path or li.MARKET_DB
    today_str = today_override or _today_iso()
    now_iso = _now_utc_iso()
    overrides = {k.upper(): float(v) for k, v in (spot_overrides or {}).items() if v and float(v) > 0}
    updated = 0
    settled = 0

    with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
        _ensure_tables(con)
        rows = con.execute(
            """
            SELECT id, underlying, expiry, price_type, net_premium, max_loss, spot_entry, legs_json
            FROM deriv_options_log
            WHERE status='OPEN'
            """
        ).fetchall()
        for rid, und, expiry, ptype, net_prem, max_loss, spot_entry, legs_json in rows:
            und_u = str(und).upper()
            is_expired = bool(expiry and today_str >= str(expiry)[:10])
            if is_expired:
                spot = _close_on_or_after(con, und_u, str(expiry)[:10])
                if spot is None:
                    spot = overrides.get(und_u)
            else:
                spot = overrides.get(und_u)
                if spot is None:
                    spot, _ = _latest_close_from_db(con, und_u)
            if spot is None or spot <= 0.0:
                continue
            try:
                legs = json.loads(legs_json)
            except (ValueError, TypeError):
                continue
            payoff, pnl, roi = compute_option_payoff(
                legs=legs,
                spot=spot,
                price_type=ptype,
                net_premium=float(net_prem),
                max_loss=float(max_loss) if max_loss is not None else None,
                spot_entry=float(spot_entry),
            )
            if is_expired:
                hit = 1 if pnl > 0.0 else 0
                con.execute(
                    """
                    UPDATE deriv_options_log
                    SET status='EXPIRED', resolved_at=?, spot_exit=?,
                        payoff_at_exit=?, pnl_per_unit=?, roi_pct=?, hit=?
                    WHERE id=?
                    """,
                    (now_iso, round(spot, 4), payoff, pnl, roi, hit, rid),
                )
                settled += 1
            else:
                con.execute(
                    """
                    UPDATE deriv_options_log
                    SET spot_exit=?, payoff_at_exit=?, pnl_per_unit=?, roi_pct=?
                    WHERE id=?
                    """,
                    (round(spot, 4), payoff, pnl, roi, rid),
                )
                updated += 1
        con.commit()
    return {"updated": updated, "settled": settled}


def reconcile_statarb_signals(
    db_path: str | None = None,
    current_spreads: list[dict[str, Any]] | None = None,
    spot_overrides: dict[str, float] | None = None,
    today_override: str | None = None,
) -> dict[str, int]:
    """Update MTM and close StatArb / Basis trades on mean reversion, stop, or max hold."""
    target_db = db_path or li.MARKET_DB
    today_str = today_override or _today_iso()
    today_dt = date.fromisoformat(today_str)
    now_iso = _now_utc_iso()
    live_by_pair = {str(s.get("pair") or ""): s for s in (current_spreads or [])}
    overrides = {k.upper(): float(v) for k, v in (spot_overrides or {}).items() if v and float(v) > 0}
    updated = 0
    closed = 0

    with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
        _ensure_tables(con)
        rows = con.execute(
            """
            SELECT id, logged_date, pair, asset_a, asset_b, side, beta, z_entry,
                   half_life_d, spot_a_entry, spot_b_entry
            FROM deriv_statarb_log
            WHERE status='OPEN'
            """
        ).fetchall()
        for rid, log_date, pair, a, b, side, beta, z_entry, hl, sa0, sb0 in rows:
            cur = live_by_pair.get(pair)
            sa_now = float(cur["spot_a"]) if cur and cur.get("spot_a") else overrides.get(a.upper())
            sb_now = float(cur["spot_b"]) if cur and cur.get("spot_b") else overrides.get(b.upper())
            if sa_now is None:
                sa_now, _ = _latest_close_from_db(con, a)
            if sb_now is None:
                sb_now, _ = _latest_close_from_db(con, b)
            if sa_now is None or sb_now is None or sa_now <= 0.0 or sb_now <= 0.0:
                continue

            ret_a = (sa_now - float(sa0)) / float(sa0)
            ret_b = (sb_now - float(sb0)) / float(sb0)
            denom = 1.0 + abs(float(beta))
            raw_ret = int(side) * (ret_a - float(beta) * ret_b) / max(denom, 1e-6)
            pnl_bp = round(raw_ret * 10000.0 - _ROUND_TRIP_COST_BP, 1)

            z_now = float(cur["z_score"]) if cur and cur.get("z_score") is not None else None
            try:
                days_held = max(0, (today_dt - date.fromisoformat(str(log_date)[:10])).days)
            except ValueError:
                days_held = 0
            max_hold_d = max(15, round(2.0 * min(float(hl) if hl else 20.0, 35.0)))

            exit_reason = None
            if z_now is not None:
                z0 = float(z_entry)
                if abs(z_now) <= 0.50 or (z0 * z_now <= 0.0):
                    exit_reason = "MEAN_REVERTED"
                elif (z0 > 0 and z_now >= max(3.5, z0 + 1.5)) or (z0 < 0 and z_now <= -max(3.5, abs(z0) + 1.5)):
                    exit_reason = "STOP_HIT"
            if exit_reason is None and days_held >= max_hold_d:
                exit_reason = "TIME_EXIT"

            if exit_reason:
                hit = 1 if pnl_bp > 0.0 else 0
                con.execute(
                    """
                    UPDATE deriv_statarb_log
                    SET status='CLOSED', exit_reason=?, resolved_at=?,
                        z_exit=?, spot_a_exit=?, spot_b_exit=?, pnl_bp=?, hit=?
                    WHERE id=?
                    """,
                    (exit_reason, now_iso, z_now, round(sa_now, 4), round(sb_now, 4), pnl_bp, hit, rid),
                )
                closed += 1
            else:
                con.execute(
                    """
                    UPDATE deriv_statarb_log
                    SET z_exit=?, spot_a_exit=?, spot_b_exit=?, pnl_bp=?
                    WHERE id=?
                    """,
                    (z_now, round(sa_now, 4), round(sb_now, 4), pnl_bp, rid),
                )
                updated += 1
        con.commit()
    return {"updated": updated, "closed": closed}


def get_derivatives_reconcile_summary(
    db_path: str | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    """Return aggregated accuracy/PnL KPIs and recent journal rows for options & StatArb."""
    target_db = db_path or li.MARKET_DB
    with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
        _ensure_tables(con)
        con.row_factory = sqlite3.Row

        opt_rows = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM deriv_options_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        ]
        sa_rows = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM deriv_statarb_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        ]

        opt_stats = con.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status='OPEN' THEN 1 ELSE 0 END) AS open_cnt,
                SUM(CASE WHEN status!='OPEN' THEN 1 ELSE 0 END) AS closed_cnt,
                SUM(CASE WHEN status!='OPEN' AND hit=1 THEN 1 ELSE 0 END) AS hits,
                AVG(CASE WHEN status!='OPEN' THEN roi_pct END) AS mean_roi
            FROM deriv_options_log
            """
        ).fetchone()

        sa_stats = con.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status='OPEN' THEN 1 ELSE 0 END) AS open_cnt,
                SUM(CASE WHEN status!='OPEN' THEN 1 ELSE 0 END) AS closed_cnt,
                SUM(CASE WHEN status!='OPEN' AND hit=1 THEN 1 ELSE 0 END) AS hits,
                AVG(CASE WHEN status!='OPEN' THEN pnl_bp END) AS mean_bp
            FROM deriv_statarb_log
            """
        ).fetchone()

    opt_closed = int(opt_stats["closed_cnt"] or 0)
    opt_hits = int(opt_stats["hits"] or 0)
    sa_closed = int(sa_stats["closed_cnt"] or 0)
    sa_hits = int(sa_stats["hits"] or 0)
    comb_closed = opt_closed + sa_closed
    comb_hits = opt_hits + sa_hits

    return {
        "updated_at": _now_utc_iso(),
        "options": {
            "total": int(opt_stats["total"] or 0),
            "open": int(opt_stats["open_cnt"] or 0),
            "closed": opt_closed,
            "hits": opt_hits,
            "win_rate_pct": round(100.0 * opt_hits / opt_closed, 1) if opt_closed > 0 else None,
            "mean_roi_pct": round(float(opt_stats["mean_roi"]), 2) if opt_stats["mean_roi"] is not None else None,
        },
        "statarb": {
            "total": int(sa_stats["total"] or 0),
            "open": int(sa_stats["open_cnt"] or 0),
            "closed": sa_closed,
            "hits": sa_hits,
            "win_rate_pct": round(100.0 * sa_hits / sa_closed, 1) if sa_closed > 0 else None,
            "mean_pnl_bp": round(float(sa_stats["mean_bp"]), 1) if sa_stats["mean_bp"] is not None else None,
        },
        "combined": {
            "total": int(opt_stats["total"] or 0) + int(sa_stats["total"] or 0),
            "open": int(opt_stats["open_cnt"] or 0) + int(sa_stats["open_cnt"] or 0),
            "closed": comb_closed,
            "hits": comb_hits,
            "win_rate_pct": round(100.0 * comb_hits / comb_closed, 1) if comb_closed > 0 else None,
        },
        "option_rows": opt_rows,
        "statarb_rows": sa_rows,
    }
