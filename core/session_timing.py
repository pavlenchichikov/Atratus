"""Timing policy on the session-split day probability: its own decisions, log and record, kept apart from the
radar's policy on the main model's signal (timing_policy.json, prediction_log.timing_action).

The policy is fitted by train_timing --signal session (menu [TP], signal 2) into timing_policy_session.json, one
parameter set per market that passed its gate. Every data update, after the session scores are logged, each name
with a day probability gets one policy_step at the close (thresholds 0.5 / 0.5, atr = 14-day mean absolute move,
the inputs it was fitted on); the full state is stored with the row, so the next day continues exactly where it
left off. A held position is scored on the next close-to-close move, net of the legs of every change at the costs
the fit used (core.backtesting). Shown on the Sessions page only.
"""
import datetime as dt
import json
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from core import timing_policy as tp

TABLE = "session_timing_log"
BLOCK = 5


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, market TEXT, asset TEXT, prob REAL, action TEXT, "
                "reason TEXT, pos INTEGER, state TEXT, written_at TEXT, PRIMARY KEY (date, asset))")
    con.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_asset_date ON {TABLE} (asset, date)")


def _cost(market):
    from core import backtesting as bt
    return (bt.FOREX_COMMISSION + bt.FOREX_SLIPPAGE) if market == "FOREX" else (bt.COMMISSION + bt.SLIPPAGE)


def _active_markets(markets):
    """Subset of `markets` with an active session policy (all of them if no session policy file is present)."""
    if tp.load_policy(tp.SESSION_POLICY_PATH) is None:
        return set(markets)
    return {m for m in markets if tp.load_policy(tp.SESSION_POLICY_PATH, market=m) is not None}


def _overnight_map(today):
    """Build causal `(market, asset, YYYY-MM-DD) -> (q_ov, p_ov, z_ov)` lookup from `target == 'overnight'` rows."""
    from core import session_split as ss
    if "target" not in today.columns:
        return {}
    ov_rows = today[today.target == "overnight"]
    if ov_rows.empty:
        return {}
    ov_map = {}
    for (m_ov, d_ov), grp in ov_rows.groupby(["market", "date"]):
        day_ov = str(pd.Timestamp(d_ov).date())
        probs = pd.to_numeric(grp.prob, errors="coerce")
        q_vals = probs.rank(pct=True) if len(grp) > 1 else probs
        if "prob_rank_pct" in grp.columns:
            rp = pd.to_numeric(grp.prob_rank_pct, errors="coerce")
            q_vals = rp.where(rp.notna(), q_vals)
        if "q" in grp.columns:
            qv = pd.to_numeric(grp.q, errors="coerce")
            q_vals = qv.where(qv.notna(), q_vals)
        if "z" in grp.columns:
            zv = pd.to_numeric(grp.z, errors="coerce")
            z_fallback = pd.Series(ss._cs_z(probs.fillna(0.5).to_numpy(dtype=float)), index=grp.index)
            z_vals = zv.where(zv.notna(), z_fallback)
        else:
            z_vals = pd.Series(ss._cs_z(probs.fillna(0.5).to_numpy(dtype=float)), index=grp.index)
        for asset_ov, q_v, p_v, z_v in zip(grp.asset, q_vals, probs, z_vals):
            if np.isfinite(q_v) and np.isfinite(p_v):
                zf = float(z_v) if np.isfinite(z_v) else 0.0
                ov_map[(str(m_ov), str(asset_ov), day_ov)] = (float(q_v), float(p_v), zf)
    return ov_map


def _intraday_map(today):
    """Build causal `(market, asset, YYYY-MM-DD) -> (q_in, p_in, z_in)` lookup from `target == 'intraday'` rows."""
    from core import session_split as ss
    if "target" not in today.columns:
        return {}
    in_rows = today[today.target == "intraday"]
    if in_rows.empty:
        return {}
    in_map = {}
    for (m_in, d_in), grp in in_rows.groupby(["market", "date"]):
        day_in = str(pd.Timestamp(d_in).date())
        probs = pd.to_numeric(grp.prob, errors="coerce")
        q_vals = probs.rank(pct=True) if len(grp) > 1 else probs
        if "q" in grp.columns:
            qv = pd.to_numeric(grp.q, errors="coerce")
            q_vals = qv.where(qv.notna(), q_vals)
        if "z" in grp.columns:
            zv = pd.to_numeric(grp.z, errors="coerce")
            z_fallback = pd.Series(ss._cs_z(probs.fillna(0.5).to_numpy(dtype=float)), index=grp.index)
            z_vals = zv.where(zv.notna(), z_fallback)
        else:
            z_vals = pd.Series(ss._cs_z(probs.fillna(0.5).to_numpy(dtype=float)), index=grp.index)
        for asset_in, q_v, p_v, z_v in zip(grp.asset, q_vals, probs, z_vals):
            if np.isfinite(q_v) and np.isfinite(p_v):
                zf = float(z_v) if np.isfinite(z_v) else 0.0
                in_map[(str(m_in), str(asset_in), day_in)] = (float(q_v), float(p_v), zf)
    return in_map


def _confirmed_sides_for_day(con, today_part, day, ov_map=None, in_map=None):
    """Return `(confirmed, strong_assets, rule_assets)` universally across all session targets and markets.

    Combines Strong Session rules, calibrated Session Split calls (skipping conflicting BUY/SELL across
    targets on the same day and weak CRYPTO BUY), multi-part session consensus, and dual cross-engine
    rank agreement (`hybrid_rank_log` + `rel_model_log`).
    """
    confirmed = {}
    strong_assets = set()
    rule_assets = set()

    # Priority 1: Strong Session Rule across any session target (day, overnight, intraday)
    if "strong" in today_part.columns and "side" in today_part.columns:
        for r in today_part.itertuples():
            if int(getattr(r, "strong", 0) or 0) == 1:
                sd = str(getattr(r, "side", "")).upper()
                if sd in ("BUY", "SELL"):
                    a_s = str(r.asset)
                    confirmed[a_s] = 1 if sd == "BUY" else -1
                    strong_assets.add(a_s)
    try:
        from core import session_split as ss
        if {"size_q", "calm"} <= set(today_part.columns):
            for c in ss.apply_rules(today_part):
                a_s = str(c[3])
                confirmed[a_s] = 1 if c[4] == "BUY" else -1
                strong_assets.add(a_s)
    except Exception:
        pass

    # Priority 2: Active calibrated Session Split calls across all targets (no conflicting parts)
    if "side" in today_part.columns:
        part_sides = {}
        for r in today_part.itertuples():
            a_s = str(r.asset)
            sd = str(getattr(r, "side", "")).upper()
            m_s = str(getattr(r, "market", ""))
            if sd == "BUY" and m_s == "CRYPTO":
                continue
            if sd in ("BUY", "SELL"):
                part_sides.setdefault(a_s, set()).add(1 if sd == "BUY" else -1)
        for a_s, s_set in part_sides.items():
            if len(s_set) == 1:
                rule_assets.add(a_s)
                if a_s not in confirmed:
                    confirmed[a_s] = next(iter(s_set))

    # Preload cross-engine rank tables once for universal Priority 3
    day_rows = today_part[today_part.target == "day"] if "target" in today_part.columns else today_part
    min_d = (pd.Timestamp(day) - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    hyb_q, rm_q, ta_net = {}, {}, {}
    try:
        for a, rk, n in con.execute(
            "SELECT h.asset, h.rank, h.n FROM hybrid_rank_log h "
            "JOIN (SELECT asset, MAX(date) AS md FROM hybrid_rank_log WHERE date <= ? AND date >= ? GROUP BY asset) m "
            "ON h.asset = m.asset AND h.date = m.md",
            (day, min_d),
        ):
            hyb_q[str(a)] = 1.0 - float(int(rk or 1) - 1) / max(1.0, float(int(n or 1) - 1))
    except sqlite3.Error:
        pass
    try:
        for a, rk, n in con.execute(
            "SELECT r.asset, r.rank, r.n FROM rel_model_log r "
            "JOIN (SELECT asset, MAX(date) AS md FROM rel_model_log WHERE h = 5 AND date <= ? AND date >= ? GROUP BY asset) m "
            "ON r.asset = m.asset AND r.date = m.md WHERE r.h = 5",
            (day, min_d),
        ):
            rm_q[str(a)] = 1.0 - float(int(rk or 1) - 1) / max(1.0, float(int(n or 1) - 1))
    except sqlite3.Error:
        pass
    try:
        for a, net_s in con.execute(
            "SELECT asset, SUM(side) FROM ta_signal_log "
            "WHERE date = ? AND horizon IN (1, 5) GROUP BY asset",
            (day,),
        ):
            if a and net_s:
                ta_net[str(a)] = int(net_s)
    except sqlite3.Error:
        pass

    # Priority 3: Universal multi-part session consensus, TA & cross-engine conviction (all 8 markets)
    for r in day_rows.itertuples():
        a_s = str(r.asset)
        if a_s in confirmed:
            continue
        m_s = str(getattr(r, "market", ""))
        q_d = float(getattr(r, "q", 0.5) if getattr(r, "q", None) is not None else 0.5)
        ov_t = ov_map.get((m_s, a_s, day)) if ov_map else None
        in_t = in_map.get((m_s, a_s, day)) if in_map else None
        q_ov = ov_t[0] if ov_t is not None else None
        q_in = in_t[0] if in_t is not None else None
        hq = hyb_q.get(a_s)
        rq = rm_q.get(a_s)
        ts = ta_net.get(a_s, 0)

        buy_multi = (
            (q_d >= 0.72 and ((q_ov is not None and q_ov >= 0.74) or (q_in is not None and q_in >= 0.74)))
            or (q_ov is not None and q_ov >= 0.86 and q_d >= 0.60)
            or (q_in is not None and q_in >= 0.80 and q_d >= 0.56)
        )
        buy_conv = (
            (q_d >= 0.72 and hq is not None and hq >= 0.74 and (rq is None or rq >= 0.68))
            or (ts > 0 and q_d >= 0.64)
        )
        buy_crypto = (m_s == "CRYPTO" and q_d >= 0.84 and hq is not None and hq >= 0.76)
        sell_multi = (
            (q_d <= 0.28 and ((q_ov is not None and q_ov <= 0.26) or (q_in is not None and q_in <= 0.26)))
            or (q_in is not None and q_in <= 0.18 and q_d <= 0.40)
            or (q_ov is not None and q_ov <= 0.16 and q_d <= 0.38)
        )
        sell_conv = (
            (q_d <= 0.28 and hq is not None and hq <= 0.26 and (rq is None or rq <= 0.32))
            or (ts < 0 and q_d <= 0.36)
        )
        if (m_s != "CRYPTO" and (buy_multi or buy_conv)) or buy_crypto:
            confirmed[a_s] = 1
        elif sell_multi or sell_conv:
            confirmed[a_s] = -1

    mkt_of = {str(r.asset): str(getattr(r, "market", "")) for r in day_rows.itertuples()}
    for a, hq in hyb_q.items():
        rq = rm_q.get(a)
        if rq is None or a in confirmed:
            continue
        if hq >= 0.86 and rq >= 0.86 and mkt_of.get(a) != "CRYPTO":
            confirmed[a] = 1
        elif hq <= 0.14 and rq <= 0.14:
            confirmed[a] = -1
    return confirmed, strong_assets, rule_assets


def _core_liquid_set():
    """Core first-tier liquid universe (blue-chips & primary macro/FX/crypto tickers) prioritized under max_open."""
    try:
        from config import RADAR_GROUPS
        core = set()
        for members in (RADAR_GROUPS or {}).values():
            for name in list(members)[:40]:
                core.add(str(name))
        return core
    except Exception:
        return set()


def step(today, db_path=None, log=print, frames_by_market=None):
    """One decision per name with today's day probability (a session_split score_today frame). Returns the
    number of rows written; nothing when no session policy is fitted."""
    from core import session_split as ss
    from core.features import tail_rank
    from core.levels import TALEB_HI
    if tp.load_policy(tp.SESSION_POLICY_PATH) is None or today is None or today.empty:
        return 0
    day_rows = today[today.target == "day"]
    ov_map = _overnight_map(today)
    in_map = _intraday_map(today)
    core_set = _core_liquid_set()
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    out = []
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        _ensure(con)
        for market, part in day_rows.groupby("market"):
            day = str(pd.Timestamp(part.date.iloc[0]).date())
            if con.execute(f"SELECT 1 FROM {TABLE} WHERE date = ? AND market = ? LIMIT 1", (day, market)).fetchone():
                continue
            pol = tp.load_policy(tp.SESSION_POLICY_PATH, market=market)
            if pol is None:
                for r in part.itertuples():
                    prev = con.execute(
                        f"SELECT pos FROM {TABLE} WHERE asset = ? AND date < ? ORDER BY date DESC LIMIT 1",
                        (r.asset, day),
                    ).fetchone()
                    if prev is not None and int(prev[0]) != 0:
                        out.append((day, market, r.asset, float(r.prob), "EXIT", "retired", 0,
                                    json.dumps(dict(tp.FRESH_STATE)), stamp))
                continue
            mkt_all = today[today.market == market]
            conf_sides, strong_assets, rule_assets = _confirmed_sides_for_day(
                con, mkt_all, day, ov_map=ov_map, in_map=in_map
            )
            if frames_by_market is not None and market in frames_by_market:
                fr = frames_by_market[market]
                C = fr["C"]
                H = fr.get("H")
                L = fr.get("L")
            else:
                fr = ss.frames(db_path or ss.DB_PATH, market, pd.Timestamp(day) - pd.Timedelta(days=ss.HISTORY_DAYS))
                C = fr["C"].copy()
                H = fr["H"].copy() if fr.get("H") is not None else None
                L = fr["L"].copy() if fr.get("L") is not None else None
                C.index = C.index.strftime("%Y-%m-%d")
                if H is not None:
                    H.index = H.index.strftime("%Y-%m-%d")
                if L is not None:
                    L.index = L.index.strftime("%Y-%m-%d")
            mkt_r21_s = tp.session_mkt_r21(C)
            mkt_now = (float(mkt_r21_s.loc[day])
                       if day in mkt_r21_s.index and pd.notna(mkt_r21_s.loc[day]) else 0.0)
            mkt_med_r1 = C.pct_change(fill_method=None).median(axis=1)
            mkt_r5_s = (1.0 + mkt_med_r1).rolling(5, min_periods=2).apply(np.prod, raw=True) - 1.0
            mkt_r5_now = (float(mkt_r5_s.loc[day])
                          if day in mkt_r5_s.index and pd.notna(mkt_r5_s.loc[day]) else 0.0)
            mkt_br_s = tp.session_mkt_breadth20(C)
            breadth_now = (float(mkt_br_s.loc[day])
                           if day in mkt_br_s.index and pd.notna(mkt_br_s.loc[day]) else None)
            mkt_br50_s = tp.session_mkt_breadth50(C)
            br50_now = (float(mkt_br50_s.loc[day])
                        if day in mkt_br50_s.index and pd.notna(mkt_br50_s.loc[day]) else None)
            mkt_a50_s = tp.session_mkt_above_ma(C, 50)
            mkt_a50_now = (bool(mkt_a50_s.loc[day])
                           if day in mkt_a50_s.index and pd.notna(mkt_a50_s.loc[day]) else True)
            mkt_a200_s = tp.session_mkt_above_ma(C, 200)
            mkt_a200_now = (bool(mkt_a200_s.loc[day])
                            if day in mkt_a200_s.index and pd.notna(mkt_a200_s.loc[day]) else True)
            use_q = getattr(pol, "input", "prob") == "q"
            ov_w_cfg = float(pol.params.get("ov_weight") or 0.0)
            ov_mz_cfg = pol.params.get("ov_min_z")
            has_v3_ov = (ov_w_cfg > 1e-6) or (ov_mz_cfg is not None and float(ov_mz_cfg) > -0.5)
            q_map = (dict(zip(part.asset, part.q))
                     if (use_q and "q" in part.columns)
                     else dict(zip(part.asset, part.prob.rank(pct=True))))
            if "z" in part.columns:
                z_map = dict(zip(part.asset, part.z))
            else:
                z_map = dict(zip(part.asset, ss._cs_z(part.prob.to_numpy(dtype=float))))
            prev_map = {
                str(pa): (str(pd_s), str(pst))
                for pa, pd_s, pst in con.execute(
                    f"SELECT t.asset, t.date, t.state FROM {TABLE} t "
                    f"JOIN (SELECT asset, MAX(date) AS md FROM {TABLE} "
                    f"WHERE market = ? AND date < ? GROUP BY asset) m "
                    f"ON t.asset = m.asset AND t.date = m.md",
                    (market, day),
                ).fetchall()
            }
            hyb_q_map = {}
            rm_q_map = {}
            min_d_cf = (pd.Timestamp(day) - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
            try:
                for a_h, rk_h, n_h in con.execute(
                    "SELECT h.asset, h.rank, h.n FROM hybrid_rank_log h "
                    "JOIN (SELECT asset, MAX(date) AS md FROM hybrid_rank_log WHERE date <= ? AND date >= ? GROUP BY asset) m "
                    "ON h.asset = m.asset AND h.date = m.md",
                    (day, min_d_cf),
                ):
                    hyb_q_map[str(a_h)] = 1.0 - float(int(rk_h or 1) - 1) / max(1.0, float(int(n_h or 1) - 1))
            except sqlite3.Error:
                pass
            try:
                for a_r, rk_r, n_r in con.execute(
                    "SELECT r.asset, r.rank, r.n FROM rel_model_log r "
                    "JOIN (SELECT asset, MAX(date) AS md FROM rel_model_log WHERE h = 5 AND date <= ? AND date >= ? GROUP BY asset) m "
                    "ON r.asset = m.asset AND r.date = m.md WHERE r.h = 5",
                    (day, min_d_cf),
                ):
                    rm_q_map[str(a_r)] = 1.0 - float(int(rk_r or 1) - 1) / max(1.0, float(int(n_r or 1) - 1))
            except sqlite3.Error:
                pass
            mkt_cands = []
            for r in part.itertuples():
                if r.asset not in C or day not in C.index:
                    continue
                c = C[r.asset].loc[:day].dropna()
                prev = prev_map.get(str(r.asset))
                st = dict(tp.FRESH_STATE) if prev is None else json.loads(prev[1])
                prev_pos = int(st["pos"])
                if prev is not None and st["pos"] and prev[0] in c.index:
                    ret = float(c.iloc[-1] / c.loc[prev[0]] - 1)
                    st["seg_ret"] += st["pos"] * ret
                    st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
                atr = float(tp.session_atr(c).iloc[-1]) if len(c) > 1 else 0.0
                above_ma50_now = bool(tp.session_above_ma50(c).iloc[-1]) if len(c) else True
                above_ma200_now = bool(tp.session_above_ma200(c).iloc[-1]) if len(c) else True
                rsi2_now = float(tp.session_rsi2(c).iloc[-1]) if len(c) > 1 else 50.0
                ibs_now = None
                brk_hi20 = False
                brk_lo20 = False
                if H is not None and L is not None and r.asset in H and r.asset in L:
                    h_ser = H[r.asset].loc[:day].reindex(c.index)
                    l_ser = L[r.asset].loc[:day].reindex(c.index)
                    ibs_s = tp.session_ibs(c, h_ser, l_ser)
                    if ibs_s is not None and len(ibs_s) and pd.notna(ibs_s.iloc[-1]):
                        ibs_now = float(ibs_s.iloc[-1])
                    if len(c) >= 22:
                        hi20_prev = float(h_ser.iloc[-21:-1].max())
                        lo20_prev = float(l_ser.iloc[-21:-1].min())
                        if np.isfinite(hi20_prev) and float(c.iloc[-1]) > hi20_prev:
                            brk_hi20 = True
                        if np.isfinite(lo20_prev) and float(c.iloc[-1]) < lo20_prev:
                            brk_lo20 = True
                tr_val = tail_rank(c)
                taleb_hi = bool(tr_val is not None and tr_val > TALEB_HI)
                q_now = float(q_map[r.asset])
                sig_in = q_now if use_q else float(r.prob)
                z_edge = float(z_map[r.asset])
                ov = ov_map.get((str(market), str(r.asset), day))
                z_ov_now = None
                if ov is not None:
                    q_ov, _, z_ov_val = ov
                    if has_v3_ov:
                        z_ov_now = float(z_ov_val)
                    else:
                        day_dir = sig_in - 0.5
                        ov_dir = q_ov - 0.5
                        if day_dir * ov_dir > 0.0 and abs(ov_dir) >= 0.25:
                            sig_in = float(np.clip(sig_in + 0.15 * ov_dir, 0.0, 1.0))
                            z_edge = float(z_edge * (1.0 + 0.35 * abs(ov_dir)))
                        elif day_dir * ov_dir < 0.0 and abs(ov_dir) >= 0.30:
                            sig_in = float(0.5 + 0.5 * day_dir)
                            z_edge = float(z_edge * 0.5)

                in_t = in_map.get((str(market), str(r.asset), day))
                if in_t is not None and not has_v3_ov:
                    q_in, _, z_in_val = in_t
                    if sig_in > 0.52 and q_in >= 0.68:
                        sig_in = float(min(0.99, sig_in + 0.04))
                        z_edge = float(max(z_edge, 0.5 * z_edge + 0.5 * float(z_in_val)))
                    elif sig_in < 0.48 and q_in <= 0.32:
                        sig_in = float(max(0.01, sig_in - 0.04))
                        z_edge = float(min(z_edge, 0.5 * z_edge + 0.5 * float(z_in_val)))

                a_str = str(r.asset)
                c_side = conf_sides.get(a_str, 0)
                is_strong_any = a_str in strong_assets
                is_rule_any = a_str in rule_assets
                is_confirmed = bool(
                    (
                        c_side == 1
                        and (
                            is_strong_any
                            or (is_rule_any and q_now >= 0.45)
                            or q_now >= 0.76
                            or (ov is not None and ov[0] >= 0.88 and q_now >= 0.64)
                        )
                    )
                    or (
                        c_side == -1
                        and (
                            is_strong_any
                            or (is_rule_any and q_now <= 0.55)
                            or q_now <= 0.24
                            or (in_t is not None and in_t[0] <= 0.15 and q_now <= 0.28)
                        )
                    )
                )
                if is_confirmed:
                    if c_side == 1:
                        sig_in = float(max(min(0.99, sig_in + 0.13), 0.58) if sig_in >= 0.48 else min(0.99, sig_in + 0.13))
                        z_edge = float(max(z_edge + 0.40, 0.65) if z_edge >= 0.0 else z_edge + 0.40)
                    else:
                        sig_in = float(min(max(0.01, sig_in - 0.13), 0.42) if sig_in <= 0.52 else max(0.01, sig_in - 0.13))
                        z_edge = float(min(z_edge - 0.40, -0.65) if z_edge <= 0.0 else z_edge - 0.40)

                min_q_brk = 0.84 if market in ("US", "EU", "ETFS", "INDICES") else 0.68
                breakout_ok = bool(
                    (brk_hi20 and q_now >= min_q_brk and mkt_r5_now >= -0.005)
                    or (brk_lo20 and q_now <= (1.0 - min_q_brk) and mkt_r5_now <= 0.005)
                )
                if breakout_ok and not is_confirmed:
                    b_dir = 1 if brk_hi20 else -1
                    sig_in = float(np.clip(sig_in + 0.11 * b_dir, 0.01, 0.99))
                    z_edge = float(z_edge + 0.30 * b_dir)

                act, reason, st2 = tp.policy_step(pol, sig_in, 0.5, 0.5, atr, taleb_hi,
                                                  market in ("FOREX", "CRYPTO"), st, mkt_r21=mkt_now,
                                                  z_edge=z_edge, mkt_breadth=breadth_now,
                                                  above_ma50=above_ma50_now, z_ov=z_ov_now,
                                                  ibs=ibs_now, rsi2=rsi2_now, above_ma200=above_ma200_now,
                                                  mkt_above_ma50=mkt_a50_now, mkt_above_ma200=mkt_a200_now,
                                                  mkt_breadth50=br50_now, breakout_ok=breakout_ok,
                                                  confirmed_signal=is_confirmed)
                # Consensus-flip exit: when flip_margin >= 0.50 (swing TP/trail policy), only close on
                # consensus flip once the position clears round-trip costs so it never panic-closes at a loss.
                if prev_pos != 0 and act == "HOLD":
                    hq_cur = hyb_q_map.get(a_str)
                    rq_cur = rm_q_map.get(a_str)
                    opp_votes = 0
                    if c_side == -prev_pos:
                        opp_votes += 1
                    if (prev_pos == 1 and q_now <= 0.36) or (prev_pos == -1 and q_now >= 0.64):
                        opp_votes += 1
                    if hq_cur is not None and ((prev_pos == 1 and hq_cur <= 0.20) or (prev_pos == -1 and hq_cur >= 0.80)):
                        opp_votes += 1
                    if rq_cur is not None and ((prev_pos == 1 and rq_cur <= 0.20) or (prev_pos == -1 and rq_cur >= 0.80)):
                        opp_votes += 1
                    flip_m_cfg = float(pol.params.get("flip_margin") or 0.0)
                    min_lock = max(2.2 * _cost(market), float(pol.params.get("min_tp_ret") or 0.0))
                    allow_cf = (flip_m_cfg < 0.50) or (float(st2.get("seg_ret", 0.0)) >= min_lock)
                    if opp_votes >= 2 and allow_cf:
                        act = "EXIT"
                        reason = "consensus_flip"
                        st2 = dict(tp.FRESH_STATE)
                label = ("ENTER:%+d" % st2["pos"]) if act == "ENTER" else act
                mkt_cands.append({
                    "asset": r.asset, "prob": float(r.prob), "act": act,
                    "label": label, "reason": reason, "st2": st2,
                    "prev_pos": prev_pos, "z_edge": z_edge,
                    "confirmed": int(is_confirmed or breakout_ok),
                    "core_liquid": int(str(r.asset) in core_set),
                })
            max_open = int(pol.params.get("max_open_per_side") or 0)
            if max_open > 0 and mkt_cands:
                held_longs = sum(1 for c in mkt_cands if c["prev_pos"] == 1 and c["st2"]["pos"] == 1)
                held_shorts = sum(1 for c in mkt_cands if c["prev_pos"] == -1 and c["st2"]["pos"] == -1)
                new_longs = sorted(
                    [c for c in mkt_cands if c["prev_pos"] <= 0 and c["st2"]["pos"] == 1 and c["act"] == "ENTER"],
                    key=lambda c: (c["confirmed"], c["core_liquid"], c["z_edge"]), reverse=True,
                )
                for idx_c, c in enumerate(new_longs):
                    if idx_c >= max(0, max_open - held_longs):
                        c["label"] = "STAY_OUT"
                        c["reason"] = "max_open"
                        c["st2"] = dict(tp.FRESH_STATE)
                new_shorts = sorted(
                    [c for c in mkt_cands if c["prev_pos"] >= 0 and c["st2"]["pos"] == -1 and c["act"] == "ENTER"],
                    key=lambda c: (c["confirmed"], c["core_liquid"], -c["z_edge"]), reverse=True,
                )
                for idx_c, c in enumerate(new_shorts):
                    if idx_c >= max(0, max_open - held_shorts):
                        c["label"] = "STAY_OUT"
                        c["reason"] = "max_open"
                        c["st2"] = dict(tp.FRESH_STATE)
            for c in mkt_cands:
                out.append((day, market, c["asset"], c["prob"], c["label"], c["reason"],
                            int(c["st2"]["pos"]), json.dumps(c["st2"]), stamp))
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?)", out)
        con.commit()
    if log and out:
        log("  session timing: %d decisions logged" % len(out))
    return len(out)


def rebuild_log(db_path=None, log=print):
    """Causally replay `session_split_all` dates chronologically through `step()` to sync `session_timing_log`."""
    from core import hybrid_rank as hr
    from core import session_split as ss
    path = db_path or ss.DB_PATH
    with closing(sqlite3.connect(path)) as con:
        try:
            all_rows = pd.read_sql(f"SELECT * FROM {ss.TABLE_ALL} ORDER BY date, market, asset", con)
        except Exception:
            return pd.DataFrame()
        if all_rows.empty:
            return pd.DataFrame()
        _ensure(con)
        con.execute(f"DELETE FROM {TABLE}")
        con.commit()
    total = 0
    earliest = pd.Timestamp(all_rows["date"].min()) - pd.Timedelta(days=ss.HISTORY_DAYS + 5)
    frames_by_market = {}
    with hr.bars_memo():
        for mkt in sorted(all_rows["market"].dropna().unique()):
            fr = ss.frames(path, mkt, earliest)
            if fr is not None:
                c_df = fr["C"].copy()
                h_df = fr["H"].copy() if fr.get("H") is not None else None
                l_df = fr["L"].copy() if fr.get("L") is not None else None
                c_df.index = c_df.index.strftime("%Y-%m-%d")
                if h_df is not None:
                    h_df.index = h_df.index.strftime("%Y-%m-%d")
                if l_df is not None:
                    l_df.index = l_df.index.strftime("%Y-%m-%d")
                frames_by_market[mkt] = {"C": c_df, "H": h_df, "L": l_df}
        for _day, df_day in all_rows.groupby("date", sort=True):
            total += step(df_day, db_path=path, log=None, frames_by_market=frames_by_market)
    with closing(sqlite3.connect(path)) as con:
        res = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY date, market, asset", con)
        try:
            pl_cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)").fetchall()}
            if {"model_version", "timing_action", "timing_reason"} <= pl_cols and not res.empty:
                sync_rows = []
                sig_upgrade_rows = []
                for r in res.itertuples():
                    lbl, _ = tp.display_label(r.action, r.reason)
                    sync_rows.append((r.action or None, lbl, r.date, r.asset))
                    pos_i = int(getattr(r, "pos", 0) or 0)
                    if pos_i != 0 and (str(r.action or "").startswith("ENTER") or r.action == "HOLD"):
                        dir_sig = "BUY" if pos_i > 0 else "SELL"
                        sig_upgrade_rows.append((dir_sig, dir_sig, r.date, r.asset))
                con.executemany(
                    "UPDATE prediction_log SET timing_action = ?, timing_reason = ? "
                    "WHERE date = ? AND asset = ? AND model_version = 'session_v4'",
                    sync_rows,
                )
                if sig_upgrade_rows and {"signal", "sig_shown"} <= pl_cols:
                    con.executemany(
                        "UPDATE prediction_log SET signal = ?, sig_shown = ? "
                        "WHERE date = ? AND asset = ? AND model_version = 'session_v4' AND signal = 'WAIT'",
                        sig_upgrade_rows,
                    )
                con.commit()
        except sqlite3.Error:
            pass
    if log:
        log("  session timing: rebuilt %d decisions across %d days" % (total, int(all_rows["date"].nunique())))
    try:
        from core import dashboard
        dashboard.cache_clear("session_split", "confluence_signals")
    except Exception:
        pass
    return res


def scored(log, closes):
    """Rows of the log with the next close-to-close move (ret), legs of the change into this row's position and
    net = pos x ret - legs x cost. `closes` = {market: wide close frame indexed by 'YYYY-MM-DD'}."""
    log = log.sort_values(["asset", "date"]).copy()
    log["legs"] = (log.pos - log.groupby("asset").pos.shift(1).fillna(0)).abs()
    rets = []
    for r in log.itertuples():
        C = closes.get(r.market)
        if C is None or r.asset not in C or r.date not in C.index:
            rets.append(np.nan)
            continue
        c = C[r.asset].dropna()
        i = c.index.get_indexer([r.date])[0]
        rets.append(float(c.iloc[i + 1] / c.iloc[i] - 1) if 0 <= i < len(c) - 1 else np.nan)
    log["ret"] = rets
    log["net"] = log.pos * log.ret - log.legs * log.market.map(_cost)
    return log


def latest_actions(db_path=None):
    """Fast SQLite-only lookup of the latest timing action/pos/label per asset (~20ms)."""
    from core import session_split as ss
    path = db_path or ss.DB_PATH
    out = {}
    try:
        with closing(sqlite3.connect(path, timeout=15.0)) as con:
            rows = con.execute(
                f"SELECT t.asset, t.market, t.date, t.action, t.reason, t.pos "
                f"FROM {TABLE} t "
                f"JOIN (SELECT asset, MAX(date) AS md FROM {TABLE} GROUP BY asset) m "
                f"ON t.asset = m.asset AND t.date = m.md"
            ).fetchall()
    except sqlite3.Error:
        return out
    active = _active_markets({r[1] for r in rows if r[1]})
    for asset, market, row_dt, action, reason, pos in rows:
        if market and market not in active:
            continue
        lbl, _ = tp.display_label(action, reason)
        out[str(asset)] = {
            "date": row_dt,
            "market": market,
            "action": action,
            "reason": reason,
            "label": lbl,
            "pos": int(pos or 0),
        }
    return out


def split(db_path=None):
    """The Sessions page's LONG / SHORT / FLAT strip (the radar's breadth card, from this page's own source):
    the session policy's positions on each market's newest logged day, all markets first; before a policy is
    fitted, the newest day calls (BUY = upper half of the day rank, SELL = lower) with FLAT 0, marked as calls.
    {} when neither exists."""
    from core import session_split as ss
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        try:
            d = pd.read_sql(f"SELECT date, market, pos FROM {TABLE}", con)
            if not d.empty:
                d = d[d.market.isin(_active_markets(d.market.unique()))]
            source = "policy"
        except Exception:
            d = pd.DataFrame()
        if d.empty:
            try:
                d = pd.read_sql(f"SELECT date, market, q FROM {ss.TABLE_ALL} WHERE target = 'day'", con)
            except Exception:
                return {}
            d["pos"] = np.where(d.q > 0.5, 1, -1)
            source = "calls"
    if d.empty:
        return {}
    d = d[d.date == d.groupby("market").date.transform("max")]

    def card(name, x):
        return {"name": name, "date": x.date.max(), "LONG": int((x.pos > 0).sum()), "SHORT": int((x.pos < 0).sum()),
                "FLAT": int((x.pos == 0).sum()), "total": len(x)}
    return {"source": source, "cards": [card("All markets", d)] + [card(m, x) for m, x in d.groupby("market")]}


def _t(daily):
    x = daily.to_numpy()
    b = np.add.reduceat(x, np.arange(0, len(x), BLOCK)) if len(x) else x
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std() > 0 else None


def _closed_trade_stats(s_df):
    """Compute closed round-trip trade count, wins, win rate, mean net bp, and profit factor."""
    empty = {"trades": 0, "trade_wins": 0, "trade_hit": None, "trade_bp": None, "profit_factor": None}
    if s_df is None or s_df.empty:
        return empty
    nets = []
    for _asset, g in s_df.sort_values("date").groupby("asset", sort=False):
        mkt = str(g["market"].iloc[0])
        cost = _cost(mkt)
        cur_side = 0
        gross = 1.0
        broken = False
        for r in g.itertuples():
            npos = int(r.pos)
            if cur_side != 0 and npos != cur_side:
                if not broken:
                    net = (gross - 1.0) - 2.0 * cost
                    if np.isfinite(net) and abs(net) <= 1.0:
                        nets.append(float(net))
                cur_side = 0
                gross = 1.0
                broken = False
            if npos != 0:
                if cur_side == 0:
                    cur_side = npos
                    gross = 1.0
                    broken = False
                if np.isfinite(r.ret) and abs(float(r.ret)) <= 0.45:
                    gross *= (1.0 + cur_side * float(r.ret))
                else:
                    broken = True
    if not nets:
        return empty
    arr = np.asarray(nets, dtype=float)
    wins = int((arr > 0).sum())
    pos_sum = float(arr[arr > 0].sum())
    neg_sum = float(-arr[arr < 0].sum())
    pf = (pos_sum / neg_sum) if neg_sum > 0 else (99.0 if pos_sum > 0 else None)
    return {
        "trades": len(arr),
        "trade_wins": wins,
        "trade_hit": float(wins / len(arr)),
        "trade_bp": float(arr.mean() * 1e4),
        "profit_factor": pf,
    }


def _load_oof_report():
    """Load held-out walk-forward OOF stats from `timing_report_session.json`, if present."""
    rpath = os.path.join(os.path.dirname(tp.SESSION_POLICY_PATH), "timing_report_session.json")
    try:
        with open(rpath, encoding="utf-8") as fh:
            blob = json.load(fh)
    except (OSError, ValueError, TypeError):
        return {}
    out = {}
    for m, g in (blob.get("markets") or {}).items():
        if not isinstance(g, dict):
            continue
        out[m] = {
            "verdict": g.get("verdict"),
            "closed_trades": g.get("closed_trades"),
            "trade_hit": g.get("trade_hit"),
            "trade_bp": g.get("trade_bp"),
            "profit_factor": g.get("profit_factor"),
            "held_hit": g.get("held_hit"),
            "net_bp_held": g.get("net_bp_held"),
        }
    return out


def summary(db_path=None):
    """{"markets": [per market: day, longs, shorts, held bars scored, hit, net bp a held bar, t, cumulative bp,
    closed-trade win rate/net bp/profit factor, and held-out OOF stats], "assets": {...}, "total": {...}}."""
    from core import session_split as ss
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, market, asset, prob, action, reason, pos FROM {TABLE}", con)
        except Exception:
            return {}
    if not log.empty:
        log = log[log.market.isin(_active_markets(log.market.unique()))]
    if log.empty:
        return {}
    start = pd.Timestamp(log.date.min()) - pd.Timedelta(days=10)
    closes = {}
    for m in log.market.unique():
        p = ss.frames(db_path or ss.DB_PATH, m, start)
        if p is not None:
            C = p["C"]
            C.index = C.index.strftime("%Y-%m-%d")
            closes[m] = C
    s = scored(log, closes)
    held = s[(s.pos != 0) & s.ret.notna()]
    oof_map = _load_oof_report()
    markets, assets = [], {}
    for m, x in s.groupby("market"):
        day = x.date.max()
        today = x[x.date == day]
        h = held[held.market == m]
        tr_stats = _closed_trade_stats(x)
        row = {"market": m, "date": day, "longs": sorted(today[today.pos > 0].asset),
               "shorts": sorted(today[today.pos < 0].asset), "entered": int(today.action.str.startswith("ENTER").sum()),
               "held": len(h), "hit": None, "net_bp": None, "t": None, "cum_bp": None,
               **tr_stats, "oof": oof_map.get(m)}
        if len(h):
            daily = h.groupby("date").net.mean()
            row.update(hit=float((h.pos * h.ret > 0).mean()), net_bp=float(h.net.mean() * 1e4), t=_t(daily),
                       cum_bp=float(daily.sum() * 1e4))
        markets.append(row)
    for a, x in s.groupby("asset"):
        last = x.iloc[-1]
        h = held[held.asset == a]
        label, _ = tp.display_label(last.action, last.reason)
        assets[a] = {"action": last.action, "label": label or ("policy: holding" if last.pos else "policy: flat"),
                     "pos": int(last.pos), "held": len(h), "hits": int((h.pos * h.ret > 0).sum()),
                     "net_bp": float(h.net.sum() * 1e4) if len(h) else None}
    tot_held = len(held)
    tot_hits = int((held.pos * held.ret > 0).sum()) if tot_held else 0
    tot_hit = (tot_hits / tot_held) if tot_held else None
    tot_net_bp = float(held.net.mean() * 1e4) if tot_held else None
    tot_tr = _closed_trade_stats(s)
    active_oofs = [
        row["oof"] for row in markets
        if row.get("oof") and row["oof"].get("trade_hit") is not None and (row["oof"].get("closed_trades") or 0) > 0
    ]
    if active_oofs:
        tot_oof_n = sum(int(o["closed_trades"]) for o in active_oofs)
        tot_oof_hit = sum(float(o["trade_hit"]) * int(o["closed_trades"]) for o in active_oofs) / max(tot_oof_n, 1)
        tot_oof_bp = sum(float(o.get("trade_bp") or 0.0) * int(o["closed_trades"]) for o in active_oofs) / max(tot_oof_n, 1)
        tot_oof = {
            "closed_trades": tot_oof_n,
            "trade_hit": float(tot_oof_hit),
            "trade_bp": float(tot_oof_bp),
            "min_trade_hit": min(float(o["trade_hit"]) for o in active_oofs),
        }
    else:
        tot_oof = None
    return {
        "markets": markets,
        "assets": assets,
        "total": {
            "held": tot_held, "hits": tot_hits, "hit": tot_hit, "net_bp": tot_net_bp,
            **tot_tr, "oof": tot_oof,
        },
    }
