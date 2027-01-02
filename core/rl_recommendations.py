"""Universal Serve-Time RL Recommendations Engine (DPG + IQL + Intraday 1H Stopping).

Runs all three RL algorithms uniformly across EVERY asset in the project (no per-asset
or per-market special-casing):
  1. Stateful DPG (`NumpyNoTradeBandPolicy` — Shreve-Soner No-Trade Band `[l_t, u_t]`)
  2. Offline CatBoost DoubleIQL (`IqlPolicy` — Expectile Value + Conservative Stage-A Anchor)
  3. Intraday 1H Optimal Stopping (`IntradayStoppingPolicy` — Longstaff-Schwartz Snell Envelope)

Works identically in `jackpot_gpu` (without PyTorch) and `torch_gpu` (with PyTorch).
All SQLite reads use read-only connections when opening existing database files.
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from core import intraday_exec_rl as ier
from core import timing_dpg as dpg
from core import timing_fqi as fq
from core import timing_iql as iql
from core.features import tail_rank_series
from core.intraday import session_zone, sessionize
from core.intraday_features import build_frame
from core.levels import TALEB_HI

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_MODEL_DIR = os.path.join(BASE_DIR, "models", "rl")
THRESHOLDS_PATH = os.path.join(BASE_DIR, "models", "tuned_thresholds.json")
STAGE_A_PATH = os.path.join(BASE_DIR, "timing_policy_session.json")
STAGE_A_FALLBACK_PATH = os.path.join(BASE_DIR, "timing_policy.json")

# Calibrated causal 1H execution gates balancing precision and active coverage
WAIT_MIN_ADV_BP = 20.0
WAIT_MIN_RNG1H = 0.005
WAIT_MAX_ADVERSE_DIR_R3H = -0.055
EXEC_MAX_DIR_R3H = -0.007
EXEC_MAX_DIR_R1H = 0.0025
EXEC_MAX_WAIT_ADV_BP = 10.0
EXEC_SHORT_MIN_R3H = 0.009
EXEC_SHORT_MAX_R1H = 0.0025

SKIP_RL_DIRECTIONAL = frozenset({
    "VIX", "TNX", "DXY", "TYX", "FVX", "IRX", "VVIX", "VXN", "OVX", "GVZ",
})

_MODEL_CACHE = {"mtime": None, "bundle": None}
_LIVE_RECS_CACHE = {"key": None, "data": None}


def _resolve_stage_a_market(asset, cat=None):
    """Map an asset / radar category onto its calibrated Stage-A market key."""
    try:
        from core import hybrid_rank as hr
        grp = hr.members().get(asset)
        if grp:
            return {"RUS": "RUS", "EU": "EU", "US": "US", "ETFS": "US",
                    "INDICES": "INDICES", "FOREX": "FOREX", "COMMOD": "COMMOD",
                    "CRYPTO": "CRYPTO"}.get(grp, grp)
    except Exception:
        pass
    c = str(cat or "").upper()
    if c in ("MOEX", "RU", "RUS"):
        return "RUS"
    if c.startswith("US"):
        return "US"
    if c.startswith("EU"):
        return "EU"
    if c.startswith("FOREX") or c == "FX":
        return "FOREX"
    if c.startswith("COMMOD") or c == "CMD":
        return "COMMOD"
    if c == "CRYPTO":
        return "CRYPTO"
    if "INDICES" in c:
        return "INDICES"
    return "_default"


def _attach_market_regime_series(series_by_asset):
    """Attach causal cross-asset market return, breadth, and trend arrays per Stage-A market."""
    from core import timing_policy as tp

    by_mkt = {}
    for asset, s in series_by_asset.items():
        if asset in SKIP_RL_DIRECTIONAL:
            continue
        c_ser = s.get("_close_series")
        if c_ser is not None and len(c_ser):
            by_mkt.setdefault(s.get("market") or "_default", {})[asset] = c_ser

    mkt_stats = {}
    for mkt, close_map in by_mkt.items():
        if not close_map:
            continue
        C = pd.DataFrame(close_map).sort_index()
        mkt_stats[mkt] = {
            "r21": tp.session_mkt_r21(C).to_dict(),
            "br20": tp.session_mkt_breadth20(C).to_dict(),
            "a50": tp.session_mkt_above_ma(C, 50).to_dict(),
            "a200": tp.session_mkt_above_ma(C, 200).to_dict(),
            "br50": tp.session_mkt_breadth50(C).to_dict(),
        }

    for asset, s in series_by_asset.items():
        st = mkt_stats.get(s.get("market") or "_default")
        dates = [str(d)[:10] for d in s["dates"]]
        n = len(dates)
        if st:
            s["mkt_r21"] = np.array([float(st["r21"].get(d, 0.0) if pd.notna(st["r21"].get(d, 0.0)) else 0.0) for d in dates], dtype=float)
            s["mkt_breadth"] = np.array([float(st["br20"].get(d, 0.5) if pd.notna(st["br20"].get(d, 0.5)) else 0.5) for d in dates], dtype=float)
            s["mkt_above_ma50"] = np.array([bool(st["a50"].get(d, True)) for d in dates], dtype=bool)
            s["mkt_above_ma200"] = np.array([bool(st["a200"].get(d, True)) for d in dates], dtype=bool)
            s["mkt_breadth50"] = np.array([float(st["br50"].get(d, 0.5) if pd.notna(st["br50"].get(d, 0.5)) else 0.5) for d in dates], dtype=float)
        else:
            s["mkt_r21"] = np.zeros(n, dtype=float)
            s["mkt_breadth"] = np.full(n, 0.5, dtype=float)
            s["mkt_above_ma50"] = np.ones(n, dtype=bool)
            s["mkt_above_ma200"] = np.ones(n, dtype=bool)
            s["mkt_breadth50"] = np.full(n, 0.5, dtype=float)
        s.pop("_close_series", None)
    try:
        from core import macro_context as mc
        store = mc.get_store()
        for asset, s in series_by_asset.items():
            ctx = store.features_for_dates(asset, s.get("market") or "US", s["dates"])
            s.update(ctx)
    except Exception:
        for s in series_by_asset.values():
            n = len(s.get("dates") or ())
            for k in ("macro_stress_c", "liq_credit_c", "flow_crowd_c", "event_risk_f"):
                s.setdefault(k, np.zeros(n, dtype=np.float32))
    return series_by_asset


def _connect_ro_or_rw(db_path):
    """Open existing SQLite DB in read-only URI mode (handles Cyrillic paths safely)."""
    p = Path(os.path.abspath(db_path))
    if p.exists():
        try:
            return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
        except sqlite3.Error:
            pass
    return sqlite3.connect(str(p))


def _asset_market_flags(asset):
    try:
        import config as _cfg
        forex_groups = ("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC")
        is_forex = any(asset in _cfg.ASSET_TYPES.get(g, ()) for g in forex_groups)
        is_crypto = asset in _cfg.ASSET_TYPES.get("CRYPTO", ())
        cat = _cfg.radar_category(asset)
        return is_forex, (is_forex or is_crypto), cat
    except Exception:
        return False, False, "OTHER"


def rl_status(model_dir=None):
    """Return status, freshness, and OOS metrics of the universal RL model suite."""
    mdir = model_dir or RL_MODEL_DIR
    status_path = os.path.join(mdir, "rl_status.json")
    dpg_ok = os.path.exists(os.path.join(mdir, "dpg_universal.npz"))
    iql_ok = (
        os.path.exists(os.path.join(mdir, "iql_universal.cbm"))
        and os.path.exists(os.path.join(mdir, "iql_universal_b.cbm"))
    )
    intra_ok = (
        os.path.exists(os.path.join(mdir, "intraday_universal.cbm"))
        and os.path.exists(os.path.join(mdir, "intraday_universal_b.cbm"))
    )
    meta = {}
    if os.path.exists(status_path):
        try:
            with open(status_path, encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            meta = {}
    ready = bool(dpg_ok and iql_ok and intra_ok)
    trained_at = meta.get("trained_at")
    age_days = None
    if trained_at:
        try:
            dt = datetime.fromisoformat(trained_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            age_days = round((datetime.now(UTC) - dt).total_seconds() / 86400.0, 1)
        except Exception:
            age_days = None
    return {
        "ready": ready,
        "models": {"dpg": dpg_ok, "iql": iql_ok, "intraday": intra_ok},
        "trained_at": trained_at,
        "age_days": age_days,
        "stale": (age_days is not None and age_days > 14.0),
        "model_dir": mdir,
        "meta": meta,
    }


def _load_models(model_dir=None):
    mdir = model_dir or RL_MODEL_DIR
    st = rl_status(mdir)
    if not st["ready"]:
        return None

    paths = [
        os.path.join(mdir, "dpg_universal.npz"),
        os.path.join(mdir, "iql_universal.cbm"),
        os.path.join(mdir, "iql_universal_b.cbm"),
        os.path.join(mdir, "intraday_universal.cbm"),
        os.path.join(mdir, "intraday_universal_b.cbm"),
    ]
    sig = tuple(os.path.getmtime(p) for p in paths)
    if _MODEL_CACHE["mtime"] == sig and _MODEL_CACHE["bundle"] is not None:
        return _MODEL_CACHE["bundle"]

    from catboost import CatBoostRegressor

    # 1. DPG pure-NumPy universal model + swing harvest config
    dpg_pol = dpg.NumpyNoTradeBandPolicy.load(paths[0])
    dpg_meta_path = os.path.join(mdir, "dpg_universal_meta.json")
    dpg_meta = {}
    if os.path.exists(dpg_meta_path):
        try:
            with open(dpg_meta_path, encoding="utf-8") as fh:
                dpg_meta = json.load(fh)
        except Exception:
            dpg_meta = {}

    # 2. IQL universal DoubleQ + Stage-A anchor
    iql_meta_path = os.path.join(mdir, "iql_universal_meta.json")
    iql_meta = {}
    if os.path.exists(iql_meta_path):
        with open(iql_meta_path, encoding="utf-8") as fh:
            iql_meta = json.load(fh)
    q_a, q_b = CatBoostRegressor(), CatBoostRegressor()
    q_a.load_model(paths[1])
    q_b.load_model(paths[2])
    anchor_pol = iql.load_anchor_policy((STAGE_A_PATH, STAGE_A_FALLBACK_PATH))
    iql_pol = iql.IqlPolicy(
        fq.DoubleQ(q_a, q_b),
        anchor=anchor_pol,
        margin_delta=float(iql_meta.get("margin_delta", 0.0005)),
    )

    # 3. Intraday Stopping FQI DoubleQ
    intra_meta_path = os.path.join(mdir, "intraday_universal_meta.json")
    intra_meta = {}
    if os.path.exists(intra_meta_path):
        with open(intra_meta_path, encoding="utf-8") as fh:
            intra_meta = json.load(fh)
    f_a, f_b = CatBoostRegressor(), CatBoostRegressor()
    f_a.load_model(paths[3])
    f_b.load_model(paths[4])
    intra_pol = ier.IntradayStoppingPolicy(
        fq.DoubleQ(f_a, f_b),
        wait_threshold=float(intra_meta.get("wait_threshold", 0.02)),
    )

    bundle = {
        "dpg": dpg_pol,
        "dpg_meta": dpg_meta,
        "iql": iql_pol,
        "anchor": anchor_pol,
        "intraday": intra_pol,
        "status": st,
    }
    _MODEL_CACHE["mtime"] = sig
    _MODEL_CACHE["bundle"] = bundle
    return bundle


def _format_daily_action(prev_side, side):
    prev_side = int(prev_side)
    side = int(side)
    if side == 0:
        return "EXIT" if prev_side != 0 else "FLAT"
    if prev_side == side:
        return "HOLD LONG" if side > 0 else "HOLD SHORT"
    return "ENTER LONG" if side > 0 else "ENTER SHORT"


def _compute_cs_z_lookup(rows_m_t_d_p):
    """Build `(asset, date_str) -> (q, z, prob, market)` from raw session_split_all tuples."""
    buckets = {}
    for dt, mkt, asset, prob, q in rows_m_t_d_p:
        d_s = str(dt)[:10]
        p_v = 0.5 if prob is None else float(prob)
        q_v = 0.5 if q is None else float(q)
        buckets.setdefault((str(mkt), d_s), []).append((str(asset), p_v, q_v))
    out = {}
    for (mkt, d_s), items in buckets.items():
        vals = np.array([it[1] for it in items], dtype=float)
        mu = float(np.mean(vals)) if len(vals) else 0.5
        sd = float(np.std(vals)) if len(vals) > 1 else 0.0
        for asset, p_v, q_v in items:
            z_v = (p_v - mu) / sd if sd > 1e-9 else 0.0
            out[(asset, d_s)] = (q_v, float(z_v), p_v, mkt)
    return out


def _load_live_daily_series(db_path, assets=None, max_log_bars=160):
    """Construct causal timing series dicts across `session_split_all` (primary) and `prediction_log`."""
    from core import timing_policy as tp
    from core.track_record import _table_name

    thresholds = {}
    if os.path.exists(THRESHOLDS_PATH):
        try:
            with open(THRESHOLDS_PATH, encoding="utf-8") as fh:
                thresholds = json.load(fh)
        except Exception:
            thresholds = {}

    with closing(_connect_ro_or_rw(db_path)) as con:
        existing_tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        has_pred_log = "prediction_log" in existing_tables
        if not has_pred_log and "session_split_all" not in existing_tables:
            return {}, {}

        by_log = {}
        if has_pred_log:
            cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}
            want = ["date", "asset", "signal", "sig_shown", "probability", "model_prob", "actual_next_ret", "timing_action"]
            sel = ", ".join(c if c in cols else f"NULL AS {c}" for c in want)
            if assets:
                ph = ",".join("?" for _ in assets)
                rows = con.execute(
                    f"SELECT {sel} FROM prediction_log WHERE asset IN ({ph}) ORDER BY asset, date",
                    tuple(assets),
                ).fetchall()
            else:
                rows = con.execute(f"SELECT {sel} FROM prediction_log ORDER BY asset, date").fetchall()
            for r in rows:
                d = dict(zip(want, r))
                by_log.setdefault(d["asset"], []).append(d)

        sess_day_by_asset = {}
        day_cs = {}
        ov_cs = {}
        in_cs = {}
        if "session_split_all" in existing_tables:
            try:
                # Always load full cross-sectional market buckets so z_edge never collapses when assets is a subset
                ss_rows = con.execute(
                    "SELECT date, market, target, asset, prob, q FROM session_split_all "
                    "WHERE target IN ('day', 'overnight', 'intraday') ORDER BY asset, date"
                ).fetchall()
                day_tuples = [(d, m, a, p, q) for d, m, t, a, p, q in ss_rows if t == "day"]
                ov_tuples = [(d, m, a, p, q) for d, m, t, a, p, q in ss_rows if t == "overnight"]
                in_tuples = [(d, m, a, p, q) for d, m, t, a, p, q in ss_rows if t == "intraday"]
                day_cs = _compute_cs_z_lookup(day_tuples)
                ov_cs = _compute_cs_z_lookup(ov_tuples)
                in_cs = _compute_cs_z_lookup(in_tuples)
                asset_filter = set(assets) if assets else None
                for d, m, a, p, q in day_tuples:
                    a_str = str(a)
                    if asset_filter is None or a_str in asset_filter:
                        sess_day_by_asset.setdefault(a_str, []).append((str(d)[:10], str(m), p, q))
            except sqlite3.Error:
                sess_day_by_asset = {}

        all_target_assets = sorted(set(by_log.keys()) | set(sess_day_by_asset.keys()))
        if not all_target_assets:
            return {}, {}

        # Compute fallback cross-sectional rank per date across prediction_log
        date_buckets = {}
        for a, a_rows in by_log.items():
            for r in a_rows[-max_log_bars:]:
                pv = r["model_prob"] if r["model_prob"] is not None else r["probability"]
                if pv is not None:
                    date_buckets.setdefault(str(r["date"])[:10], []).append((a, float(pv)))

        cs_ranks = {}
        for dt, pairs in date_buckets.items():
            if len(pairs) <= 1:
                for a, _ in pairs:
                    cs_ranks[(a, dt)] = 0.5
                continue
            vals = np.array([p for _, p in pairs], dtype=float)
            order = np.argsort(np.argsort(vals))
            ranks = order / max(1, len(vals) - 1)
            for (a, _), rk in zip(pairs, ranks):
                cs_ranks[(a, dt)] = float(rk)

        sessions_data = {}
        try:
            from core import dashboard
            sessions_data = dashboard.session_split(db_path) or {}
        except Exception:
            sessions_data = {}
        session_assets = sessions_data.get("assets") or {}
        session_timing_map = (sessions_data.get("timing") or {}).get("assets") or {}

        series_by_asset = {}
        latest_meta = {}
        for asset in all_target_assets:
            a_rows = by_log.get(asset, [])
            tail_rows = a_rows[-max_log_bars:]
            ss_list = sess_day_by_asset.get(asset, [])[-max_log_bars:]
            use_ss = len(ss_list) >= 5

            if use_ss:
                dates = [x[0] for x in ss_list]
                q_arr = np.array([float(x[3]) if x[3] is not None else 0.5 for x in ss_list], dtype=float)
                z_edge_arr = np.array([day_cs.get((asset, d), (0.5, 0.0, 0.5, ""))[1] for d in dates], dtype=float)
                z_ov_arr = np.array(
                    [ov_cs[(asset, d)][1] if (asset, d) in ov_cs else np.nan for d in dates],
                    dtype=float,
                )
                # Blend aligned overnight / intraday session synergy causally
                q_blend = q_arr.copy()
                for idx_d, d_str in enumerate(dates):
                    ov_t = ov_cs.get((asset, d_str))
                    in_t = in_cs.get((asset, d_str))
                    d_dir = q_blend[idx_d] - 0.5
                    if ov_t is not None:
                        ov_dir = ov_t[0] - 0.5
                        if d_dir * ov_dir > 0.0 and abs(ov_dir) >= 0.20:
                            q_blend[idx_d] = float(np.clip(q_blend[idx_d] + 0.14 * ov_dir, 0.01, 0.99))
                            z_edge_arr[idx_d] = float(z_edge_arr[idx_d] * (1.0 + 0.25 * abs(ov_dir)))
                        elif d_dir * ov_dir < 0.0 and abs(ov_dir) >= 0.30:
                            q_blend[idx_d] = float(0.5 + 0.65 * d_dir)
                            z_edge_arr[idx_d] = float(z_edge_arr[idx_d] * 0.70)
                    if in_t is not None:
                        in_dir = in_t[0] - 0.5
                        if d_dir * in_dir > 0.0 and abs(in_dir) >= 0.20:
                            q_blend[idx_d] = float(np.clip(q_blend[idx_d] + 0.08 * in_dir, 0.01, 0.99))
                            z_edge_arr[idx_d] = float(z_edge_arr[idx_d] + 0.15 * np.sign(in_dir))
                probs = q_blend
                ranks = q_blend.copy()
            else:
                if not tail_rows:
                    continue
                dates = [str(r["date"])[:10] for r in tail_rows]
                probs = np.array(
                    [
                        float(r["model_prob"] if r["model_prob"] is not None else (r["probability"] if r["probability"] is not None else 0.5))
                        for r in tail_rows
                    ],
                    dtype=float,
                )
                ranks = np.array([cs_ranks.get((asset, d), 0.5) for d in dates], dtype=float)
                z_edge_arr = None
                z_ov_arr = None

            rets = (
                np.array([float(r["actual_next_ret"]) if r["actual_next_ret"] is not None else 0.0 for r in tail_rows], dtype=float)
                if not use_ss
                else np.zeros(len(dates), dtype=float)
            )

            tbl = _table_name(asset)
            closes_arr = np.ones(len(dates), dtype=float)
            atr_arr = np.full(len(dates), 0.015, dtype=float)
            taleb_arr = np.zeros(len(dates), dtype=bool)
            ibs_arr = None
            rsi2_arr = None
            ma50_arr = None
            ma200_arr = None
            s_close_full = None
            last_close = None

            if tbl in existing_tables:
                try:
                    ohlc = con.execute(
                        f'SELECT Date, high, low, close FROM "{tbl}" ORDER BY Date DESC LIMIT 420'
                    ).fetchall()[::-1]
                    if ohlc:
                        odates = [str(x[0])[:10] for x in ohlc]
                        ohigh = np.array([float(x[1] or x[3] or 1.0) for x in ohlc], dtype=float)
                        olow = np.array([float(x[2] or x[3] or 1.0) for x in ohlc], dtype=float)
                        oclose = np.array([float(x[3] or 1.0) for x in ohlc], dtype=float)
                        last_close = float(oclose[-1])
                        s_close = pd.Series(oclose, index=odates)
                        s_close_full = s_close
                        s_high = pd.Series(ohigh, index=odates)
                        s_low = pd.Series(olow, index=odates)
                        s_atr = tp.session_atr(s_close).fillna(0.015)
                        s_ibs = tp.session_ibs(s_close, s_high, s_low)
                        s_rsi2 = tp.session_rsi2(s_close)
                        s_ma50 = tp.session_above_ma50(s_close)
                        s_ma200 = tp.session_above_ma200(s_close)
                        try:
                            s_taleb = tail_rank_series(
                                pd.Series(oclose, index=pd.to_datetime(odates)),
                                scale_window=min(250, max(60, len(oclose) // 2)),
                                min_history=min(120, max(30, len(oclose) // 4)),
                                high=pd.Series(ohigh, index=pd.to_datetime(odates)),
                                low=pd.Series(olow, index=pd.to_datetime(odates)),
                            ) > TALEB_HI
                            s_taleb.index = odates
                        except Exception:
                            s_taleb = pd.Series(False, index=odates)

                        c_map = s_close.to_dict()
                        a_map = s_atr.to_dict()
                        t_map = s_taleb.to_dict()
                        i_map = s_ibs.to_dict() if s_ibs is not None else {}
                        r2_map = s_rsi2.to_dict()
                        m50_map = s_ma50.to_dict()
                        m200_map = s_ma200.to_dict()
                        c_def = float(oclose[-1])
                        a_def = float(s_atr.iloc[-1]) if len(s_atr) else 0.015
                        closes_arr = np.array([c_map.get(d, c_def) for d in dates], dtype=float)
                        atr_arr = np.array([a_map.get(d, a_def) for d in dates], dtype=float)
                        taleb_arr = np.array([bool(t_map.get(d, False)) for d in dates], dtype=bool)
                        if use_ss:
                            s_ret = (s_close.shift(-1) / s_close - 1.0).to_dict()
                            rets = np.array([float(s_ret.get(d, 0.0) or 0.0) if np.isfinite(s_ret.get(d, np.nan)) else 0.0 for d in dates], dtype=float)
                            rets[-1] = 0.0
                            ibs_arr = np.array([float(i_map.get(d, 0.5) if pd.notna(i_map.get(d, 0.5)) else 0.5) for d in dates], dtype=float)
                            rsi2_arr = np.array([float(r2_map.get(d, 50.0) if pd.notna(r2_map.get(d, 50.0)) else 50.0) for d in dates], dtype=float)
                            ma50_arr = np.array([bool(m50_map.get(d, True)) for d in dates], dtype=bool)
                            ma200_arr = np.array([bool(m200_map.get(d, True)) for d in dates], dtype=bool)
                except Exception:
                    pass

            is_fx, risky, cat = _asset_market_flags(asset)
            thr = thresholds.get(asset) or {}
            if use_ss:
                buy_thr, sell_thr = 0.5, 0.5
                market_key = ss_list[-1][1]
            else:
                buy_thr = float(thr.get("buy") or 0.55)
                sell_thr = float(thr.get("sell") or 0.45)
                if buy_thr <= sell_thr:
                    buy_thr, sell_thr = 0.55, 0.45
                market_key = _resolve_stage_a_market(asset, cat)

            sa = session_assets.get(asset) or {}
            today_calls = sa.get("today", [])
            day_call = next((c for c in today_calls if c.get("target") == "day"), None) or (today_calls[0] if today_calls else None)
            st = session_timing_map.get(asset) or {}

            last_r = tail_rows[-1] if tail_rows else {}
            latest_prob = float(probs[-1])
            latest_sig = last_r.get("sig_shown") or last_r.get("signal") or "WAIT"
            if day_call and (day_call.get("q") is not None or day_call.get("conf") is not None):
                q_val = day_call.get("q")
                latest_prob = float(q_val) if q_val is not None else float(day_call["conf"])
                latest_sig = day_call.get("side", "WAIT")
                if len(probs):
                    probs[-1] = latest_prob
                    ranks[-1] = latest_prob

            s_dict = {
                "asset": asset,
                "market": market_key,
                "dates": dates,
                "probs": probs,
                "buy_thr": buy_thr,
                "sell_thr": sell_thr,
                "atr": atr_arr,
                "close": closes_arr,
                "taleb_hi": taleb_arr,
                "risky": risky,
                "is_forex": is_fx,
                "next_ret": rets,
                "cs_rank": ranks,
                "is_session_q": use_ss,
                "_close_series": s_close_full,
            }
            if use_ss:
                if z_edge_arr is not None:
                    s_dict["z_edge"] = z_edge_arr
                if z_ov_arr is not None:
                    s_dict["z_ov"] = z_ov_arr
                if ibs_arr is not None:
                    s_dict["ibs"] = ibs_arr
                if rsi2_arr is not None:
                    s_dict["rsi2"] = rsi2_arr
                if ma50_arr is not None:
                    s_dict["above_ma50"] = ma50_arr
                if ma200_arr is not None:
                    s_dict["above_ma200"] = ma200_arr

            series_by_asset[asset] = s_dict
            latest_meta[asset] = {
                "date": dates[-1],
                "prob": latest_prob,
                "raw_signal": latest_sig,
                "timing_action": st.get("action") or last_r.get("timing_action"),
                "session_action": st.get("action"),
                "session_pos": st.get("pos", 0),
                "session_label": st.get("label", ""),
                "cat": cat,
                "close": last_close,
            }
        _attach_market_regime_series(series_by_asset)
    return series_by_asset, latest_meta


def _score_live_intraday(intraday_pol, intraday_db_path, asset_orders, now=None, stale_hours=36):
    """Run `IntradayStoppingPolicy` on the latest hourly session for every asset in `intraday.db`."""
    from concurrent.futures import ThreadPoolExecutor

    out = {}
    if not intraday_db_path or not os.path.exists(intraday_db_path):
        for asset in asset_orders:
            out[asset] = {"available": False, "decision": "NO 1H BARS"}
        return out

    now_ts = now if now is not None else pd.Timestamp.now(tz="UTC")
    pending_X = []
    pending_meta = []

    raw_jobs = []
    with closing(_connect_ro_or_rw(intraday_db_path)) as con:
        try:
            tz_map = dict(con.execute("SELECT asset, tz FROM asset_tz").fetchall())
        except sqlite3.Error:
            tz_map = {}

        for asset, ord_info in asset_orders.items():
            q = int(ord_info["q"])
            sig_strength = float(ord_info["sig_strength"])
            ord_src = ord_info["source"]
            if q == 0:
                out[asset] = {
                    "available": True,
                    "decision": "FLAT",
                    "note": "no active trade leg (flat / awaiting setup)",
                    "q": 0,
                    "side_label": "FLAT",
                    "source": ord_src,
                    "wait_adv_bp": 0.0,
                    "w_sigma": 0.0,
                    "bar_num": 0,
                    "session_len": 0,
                    "r_open_bp": 0.0,
                    "last_ts": None,
                    "last_price": None,
                    "stale": False,
                }
                continue
            try:
                rows = con.execute(
                    "SELECT ts, open, high, low, close, volume FROM bars_1h "
                    "WHERE asset = ? ORDER BY ts DESC LIMIT 220",
                    (asset,),
                ).fetchall()[::-1]
            except sqlite3.Error:
                rows = []
            if len(rows) < 65:
                out[asset] = {"available": False, "decision": "INSUFFICIENT 1H", "source": ord_src}
                continue
            raw_jobs.append((asset, q, sig_strength, ord_src, tz_map.get(asset) or "UTC", rows))

    try:
        from core import macro_context as mc
        mc_store = mc.get_store()
    except Exception:
        mc_store = None

    def _build_one(job):
        asset, q, sig_strength, ord_src, tz_name, rows = job
        bars = [
            {"ts": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]}
            for r in rows
            if r[4] is not None
        ]
        try:
            zone = session_zone(asset, tz_name)
            df_s = sessionize(bars, zone)
            if len(df_s) < 60:
                return asset, None, {"available": False, "decision": "INSUFFICIENT 1H", "source": ord_src}
            fr = build_frame(df_s)
            last_sess = fr["session"].iloc[-1]
            grp = fr[fr["session"] == last_sess]
            last_row = grp.iloc[-1]
            sigma_h = float(last_row["f_sigma_h"]) if pd.notna(last_row["f_sigma_h"]) and last_row["f_sigma_h"] > 1e-6 else 0.005
            _ctx = None
            if mc_store is not None:
                try:
                    _c = mc_store.features_for_dates(asset, "", [str(last_sess)[:10]])
                    _ctx = {k: float(v[-1]) for k, v in _c.items() if len(v)}
                except Exception:
                    _ctx = None
            X_sess = ier.build_session_State_matrix(grp, q=q, sig_strength=sig_strength, ctx=_ctx)
            bar_idx = int(last_row["bar_idx"])
            len_med = max(round(float(last_row["len_med"]) if pd.notna(last_row["len_med"]) else 8.0), bar_idx + 1)
            r_open_bp = float(last_row["f_r_open"] * sigma_h * 10000.0) if pd.notna(last_row["f_r_open"]) else 0.0
            last_bar_ts = str(bars[-1]["ts"])
            try:
                ts_parsed = pd.Timestamp(last_bar_ts)
                if ts_parsed.tzinfo is None:
                    ts_parsed = ts_parsed.tz_localize("UTC")
                stale = (now_ts - ts_parsed).total_seconds() > stale_hours * 3600
            except Exception:
                stale = True

            c_arr = np.array([float(b["close"]) for b in bars], dtype=float)
            hi_last = float(bars[-1]["high"] or c_arr[-1])
            lo_last = float(bars[-1]["low"] or c_arr[-1])
            rng1h = (hi_last - lo_last) / c_arr[-1] if c_arr[-1] > 0 else 0.0
            r1h = (c_arr[-1] / c_arr[-2] - 1.0) if len(c_arr) >= 2 and c_arr[-2] > 0 else 0.0
            r3h = (c_arr[-1] / c_arr[-4] - 1.0) if len(c_arr) >= 4 and c_arr[-4] > 0 else 0.0

            meta = {
                "asset": asset,
                "q": q,
                "source": ord_src,
                "sigma_h": sigma_h,
                "bar_idx": bar_idx,
                "len_med": len_med,
                "r_open_bp": round(r_open_bp, 1),
                "last_ts": last_bar_ts[:16].replace("T", " "),
                "last_price": float(bars[-1]["close"]),
                "stale": stale,
                "rng1h": rng1h,
                "r1h": r1h,
                "r3h": r3h,
            }
            return asset, X_sess[-1], meta
        except Exception:
            return asset, None, {"available": False, "decision": "INSUFFICIENT 1H", "source": ord_src}

    if raw_jobs:
        workers = min(8, len(raw_jobs))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                built = list(pool.map(_build_one, raw_jobs))
        else:
            built = [_build_one(j) for j in raw_jobs]
        for asset, x_vec, meta_or_err in built:
            if x_vec is None:
                out[asset] = meta_or_err
            else:
                pending_X.append(x_vec)
                pending_meta.append(meta_or_err)

    if pending_X:
        X_in = ier._slice_exec_X(intraday_pol.model, np.asarray(pending_X, dtype=np.float32))
        preds = np.atleast_1d(intraday_pol.model.predict(X_in))
        thr = intraday_pol.wait_threshold
        for w_val, m in zip(preds, pending_meta):
            w_sigma = float(w_val)
            wait_adv_bp = round(w_sigma * m["sigma_h"] * 10000.0, 1)
            is_last_bar = m["bar_idx"] >= m["len_med"] - 1
            dir_r1h = m["q"] * m["r1h"]
            dir_r3h = m["q"] * m["r3h"]
            strong_src = m["source"] in ("confluence", "strong_rl", "session_timing", "session_strong", "session_split")
            valid_dir = m["q"] != 0 and m["source"] not in ("flat", "session_exit", "rl_exit") and m["asset"] not in SKIP_RL_DIRECTIONAL
            exec_dir_ok = (
                (m["q"] == 1 and m["r3h"] <= EXEC_MAX_DIR_R3H and m["r1h"] <= EXEC_MAX_DIR_R1H)
                or (m["q"] == -1 and m["r3h"] >= EXEC_SHORT_MIN_R3H and m["r1h"] <= EXEC_SHORT_MAX_R1H)
            )
            non_chase_exec = (dir_r1h <= EXEC_MAX_DIR_R1H and dir_r3h <= 0.005) or exec_dir_ok
            wait_spike = (dir_r1h >= 0.005 and wait_adv_bp >= 8.0 and m["rng1h"] >= WAIT_MIN_RNG1H)
            if valid_dir and (not is_last_bar) and (
                (w_sigma > thr and wait_adv_bp >= WAIT_MIN_ADV_BP and m["rng1h"] >= WAIT_MIN_RNG1H
                 and dir_r3h >= WAIT_MAX_ADVERSE_DIR_R3H)
                or wait_spike
            ):
                decision = "WAIT PULLBACK"
                note = f"pullback {wait_adv_bp:+.1f} bp ahead (1H rng {m['rng1h']*100:.1f}%)"
                out_q = m["q"]
                side_lbl = "BUY" if m["q"] > 0 else "SELL"
            elif valid_dir and strong_src and wait_adv_bp <= EXEC_MAX_WAIT_ADV_BP and m["rng1h"] >= 0.0025 and non_chase_exec:
                decision = "EXECUTE NOW"
                note = f"favorable 1H entry ({dir_r3h*100:+.1f}%) on {m['source'].replace('_', ' ')}"
                out_q = m["q"]
                side_lbl = "BUY" if m["q"] > 0 else "SELL"
            else:
                decision = "FLAT"
                note = f"awaiting 1H setup (wait E[gain] {wait_adv_bp:+.1f} bp)"
                out_q = 0
                side_lbl = "FLAT"
            out[m["asset"]] = {
                "available": True,
                "decision": decision,
                "note": note,
                "q": out_q,
                "side_label": side_lbl,
                "source": m["source"],
                "wait_adv_bp": wait_adv_bp,
                "w_sigma": round(w_sigma, 3),
                "bar_num": m["bar_idx"] + 1,
                "session_len": m["len_med"],
                "r_open_bp": m["r_open_bp"],
                "last_ts": m["last_ts"],
                "last_price": m["last_price"],
                "stale": m["stale"],
            }
    return out


def _eval_sides_over_series(sides_by_asset, series_by_asset):
    """Evaluate realized bar & closed-trade accuracy across `{asset: sides}` (final unrealized bar excluded)."""
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE, simulate_positions, vol_cap

    bar_hits = bar_tot = 0
    tr_wins = tr_tot = 0
    long_wins = long_tot = short_wins = short_tot = 0
    tr_bp_sum = 0.0
    net_bp_sum = 0.0
    by_day_active = {}
    per_asset = {}

    for asset, s in series_by_asset.items():
        sd_raw = sides_by_asset.get(asset)
        if sd_raw is None or len(sd_raw) < 2:
            continue
        n_eval = len(sd_raw) - 1
        sd = np.asarray(sd_raw[:n_eval], dtype=int)
        rt = np.nan_to_num(np.asarray(s["next_ret"][:n_eval], dtype=float), nan=0.0)
        cap = vol_cap(rt) if len(rt) else 0.25
        rt_c = np.clip(rt, -cap, cap)
        dts = [str(d)[:10] for d in s["dates"][:n_eval]]
        c, sl = (FOREX_COMMISSION, FOREX_SLIPPAGE) if s.get("is_forex") else (COMMISSION, SLIPPAGE)
        sim = simulate_positions(sd, rt_c, commission=c, slippage=sl)
        net_bars = np.asarray(sim[3], dtype=float)

        a_hits = a_tot = a_twins = a_ttot = 0
        for i in range(n_eval):
            if sd[i] != 0:
                by_day_active[dts[i]] = by_day_active.get(dts[i], 0) + 1
                net_bp_sum += float(net_bars[i]) * 10000.0
                if rt[i] != 0.0:
                    bar_tot += 1
                    a_tot += 1
                    if sd[i] * rt[i] > 0:
                        bar_hits += 1
                        a_hits += 1

        cur_s = 0
        seg_r = 0.0
        for i in range(n_eval):
            if sd[i] != cur_s:
                if cur_s != 0:
                    tr_tot += 1
                    a_ttot += 1
                    net_tr = seg_r - 2.0 * (c + sl)
                    tr_bp_sum += net_tr * 10000.0
                    win = net_tr > 0
                    if win:
                        tr_wins += 1
                        a_twins += 1
                    if cur_s > 0:
                        long_tot += 1
                        long_wins += int(win)
                    else:
                        short_tot += 1
                        short_wins += int(win)
                cur_s = int(sd[i])
                seg_r = (cur_s * float(rt_c[i])) if cur_s != 0 else 0.0
            elif cur_s != 0:
                seg_r += cur_s * float(rt_c[i])

        if a_ttot or a_tot:
            per_asset[asset] = {
                "acc": round(a_twins / a_ttot, 4) if a_ttot else round(a_hits / a_tot, 4),
                "wins": a_twins if a_ttot else a_hits,
                "trades": a_ttot if a_ttot else a_tot,
                "held": a_tot,
                "hits": a_hits,
            }

    return {
        "acc": round(tr_wins / tr_tot, 4) if tr_tot else None,
        "wins": tr_wins,
        "trades": tr_tot,
        "bp": round(tr_bp_sum / tr_tot, 1) if tr_tot else None,
        "long_acc": round(long_wins / long_tot, 4) if long_tot else None,
        "short_acc": round(short_wins / short_tot, 4) if short_tot else None,
        "bar_acc": round(bar_hits / bar_tot, 4) if bar_tot else None,
        "bar_hits": bar_hits,
        "bars": bar_tot,
        "net_bp_bar": round(net_bp_sum / max(1, bar_tot), 1) if bar_tot else None,
        "avg_day": round(float(np.mean(list(by_day_active.values()))), 1) if by_day_active else 0.0,
        "by_asset": per_asset,
    }


def _compute_daily_sides_bundle(bundle, series_by_asset):
    """Run batched DPG swing + IQL + Consensus over `series_by_asset`, returning side maps."""
    keys = sorted(series_by_asset.keys())
    if not keys:
        return {}, {}, {}, {}, {}, []

    xs = [dpg.extract_dpg_features(series_by_asset[k]) for k in keys]
    lengths = [len(x) for x in xs]
    max_t = max(lengths)
    X_pad = np.zeros((len(keys), max_t, xs[0].shape[1]), dtype=np.float32)
    for i, x in enumerate(xs):
        X_pad[i, :lengths[i]] = x
    pos_pad, dpg_details, centers_pad = bundle["dpg"].forward_panel(X_pad, lengths=lengths, return_matrices=True)

    dpg_meta = bundle.get("dpg_meta") or {}
    swing_keys = [k for k in keys if k not in SKIP_RL_DIRECTIONAL]
    dpg_swing_map = {}
    if swing_keys:
        idx_map = {k: i for i, k in enumerate(keys)}
        s_pos = np.stack([pos_pad[idx_map[k]] for k in swing_keys])
        s_cnt = np.stack([centers_pad[idx_map[k]] for k in swing_keys])
        s_len = [lengths[idx_map[k]] for k in swing_keys]
        dpg_swing_map = dpg.apply_dpg_swing_panel(
            series_by_asset,
            s_pos,
            s_cnt,
            swing_keys,
            s_len,
            anchor_pol=bundle.get("anchor"),
            entry_center=float(dpg_meta.get("entry_center", 0.35)),
            tp_atr_mult=float(dpg_meta.get("tp_atr_mult", 0.0)),
            max_hold=int(dpg_meta.get("max_hold", 28)),
        )

    iql_map = bundle["iql"].apply_many(series_by_asset, return_last_info=True)
    dpg_sides, iql_sides, strong_sides, all_sides = {}, {}, {}, {}
    for idx, asset in enumerate(keys):
        L = lengths[idx]
        if asset in SKIP_RL_DIRECTIONAL:
            d_arr = np.zeros(L, dtype=int)
            q_arr = np.zeros(L, dtype=int)
        else:
            if asset in dpg_swing_map:
                d_arr = dpg_swing_map[asset]
            else:
                d_arr = np.round(pos_pad[idx, :L]).astype(int)
            q_arr = np.asarray(iql_map[asset][0], dtype=int)
        dpg_sides[asset] = d_arr
        iql_sides[asset] = q_arr
        strong_sides[asset] = np.where((d_arr != 0) & (d_arr == q_arr), d_arr, 0)
        all_sides[asset] = np.where(d_arr == q_arr, d_arr, np.where(d_arr * q_arr == -1, 0, d_arr + q_arr))

    return dpg_sides, iql_sides, strong_sides, all_sides, iql_map, dpg_details


def rl_accuracy_report(db_path=None, model_dir=None, _precomputed=None, _series=None):
    """Compute live forward & OOF accuracy summary across DPG, DoubleIQL, Strong Consensus, and 1H Stopping."""
    from core import hourly_tracker as ht
    from core import track_record

    mkt_db = db_path or track_record.DB_PATH
    bundle = _load_models(model_dir)
    st_meta = (bundle["status"].get("meta") if bundle else rl_status(model_dir).get("meta")) or {}

    if _precomputed is not None and _series is not None:
        dpg_sides, iql_sides, strong_sides, all_sides = _precomputed
        series_by_asset = _series
    elif bundle is not None:
        series_by_asset, _ = _load_live_daily_series(mkt_db, max_log_bars=120)
        dpg_sides, iql_sides, strong_sides, all_sides, _, _ = _compute_daily_sides_bundle(bundle, series_by_asset)
    else:
        series_by_asset, dpg_sides, iql_sides, strong_sides, all_sides = {}, {}, {}, {}, {}

    eval_series = {a: s for a, s in series_by_asset.items() if a not in SKIP_RL_DIRECTIONAL}
    ev_strong = _eval_sides_over_series(strong_sides, eval_series) if eval_series else {"by_asset": {}}
    ev_all = _eval_sides_over_series(all_sides, eval_series) if eval_series else {"by_asset": {}}
    ev_dpg = _eval_sides_over_series(dpg_sides, eval_series) if eval_series else {"by_asset": {}}
    ev_iql = _eval_sides_over_series(iql_sides, eval_series) if eval_series else {"by_asset": {}}

    try:
        h_sum = ht.hourly_performance_summary(db_path=mkt_db, days=90)
    except Exception:
        h_sum = {}
    by_mod = {m["decision"]: m for m in (h_sum.get("by_model") or []) if isinstance(m, dict)}
    wp_m = by_mod.get("WAIT PULLBACK") or {}
    ex_m = by_mod.get("EXECUTE NOW") or {}

    def _with_oof(ev, meta_key):
        m = st_meta.get(meta_key) or {}
        oof_wr = m.get("trade_win_rate")
        return {
            "acc": ev.get("acc"),
            "wins": int(ev.get("wins") or 0),
            "trades": int(ev.get("trades") or 0),
            "bp": ev.get("bp"),
            "long_acc": ev.get("long_acc"),
            "short_acc": ev.get("short_acc"),
            "bar_acc": ev.get("bar_acc"),
            "avg_day": ev.get("avg_day"),
            "oof_acc": float(oof_wr) if oof_wr is not None else None,
            "oof_trades": m.get("closed_trades"),
            "oof_bp": m.get("trade_bp"),
            "oof_net_bar": m.get("net_bp_per_bar"),
        }

    h_ev = int(h_sum.get("evaluated") or 0)
    h_hits = int(h_sum.get("hits") or 0)
    h_meta = st_meta.get("intraday") or {}

    return {
        "strong": _with_oof(ev_strong, "consensus"),
        "all": _with_oof(ev_all, "actionable"),
        "dpg": _with_oof(ev_dpg, "dpg"),
        "iql": _with_oof(ev_iql, "iql"),
        "intraday": {
            "acc": round(h_hits / h_ev, 4) if h_ev > 0 else None,
            "hits": h_hits,
            "evaluated": h_ev,
            "bp": h_sum.get("mean_pnl_bp"),
            "wait_acc": round(float(wp_m["hit_rate"]) / 100.0, 4) if wp_m.get("n") else None,
            "wait_n": int(wp_m.get("n") or 0),
            "exec_acc": round(float(ex_m["hit_rate"]) / 100.0, 4) if ex_m.get("n") else None,
            "exec_n": int(ex_m.get("n") or 0),
            "oof_bp": h_meta.get("exec_alpha_bp_per_trade"),
            "oof_ic": h_meta.get("bar0_rank_ic"),
        },
        "by_asset": ev_all.get("by_asset") or ev_strong.get("by_asset") or {},
    }


def build_live_rl_recommendations(db_path=None, intraday_db_path=None, model_dir=None, assets=None):
    """Compute unified RL recommendations (`dpg`, `iql`, `intraday`, `consensus`) for every asset."""
    from core import track_record

    mkt_db = db_path or track_record.DB_PATH
    if intraday_db_path is None:
        # Derive sibling intraday.db from mkt_db so isolated unit tests using tmp_path/market.db
        # never touch the 1.1 GB production intraday.db unintentionally.
        intraday_db_path = str(Path(os.path.abspath(mkt_db)).with_name("intraday.db"))

    bundle = _load_models(model_dir)
    if bundle is None:
        return {}

    mkt_mt = round(os.path.getmtime(mkt_db), 2) if os.path.exists(mkt_db) else 0.0
    intra_mt = round(os.path.getmtime(intraday_db_path), 2) if os.path.exists(intraday_db_path) else 0.0
    cache_key = (
        os.path.abspath(str(mkt_db)),
        mkt_mt,
        intra_mt,
        _MODEL_CACHE["mtime"],
        tuple(sorted(assets)) if assets else None,
    )
    if _LIVE_RECS_CACHE["key"] == cache_key and _LIVE_RECS_CACHE["data"] is not None:
        return {k: v for k, v in _LIVE_RECS_CACHE["data"].items()}

    series_by_asset, latest_meta = _load_live_daily_series(mkt_db, assets=assets)
    if not series_by_asset:
        return {}

    keys = sorted(series_by_asset.keys())
    dpg_sides, iql_sides, _, all_sides, iql_map, dpg_details = _compute_daily_sides_bundle(bundle, series_by_asset)

    eval_series = {a: s for a, s in series_by_asset.items() if a not in SKIP_RL_DIRECTIONAL}
    per_asset_acc = (_eval_sides_over_series(all_sides, eval_series).get("by_asset") or {}) if eval_series else {}

    # Load session timing policy actions, Session Split calls, & Hybrid 5d ranks for independent consensus
    session_timing_map = {}
    session_assets_map = {}
    hyb_side_map = {}
    try:
        from core import dashboard
        sessions_data = dashboard.session_split(mkt_db) or {}
        session_timing_map = (sessions_data.get("timing") or {}).get("assets") or {}
        session_assets_map = sessions_data.get("assets") or {}
    except Exception:
        session_timing_map = {}
        session_assets_map = {}
    try:
        from core import hybrid_rank as hr_mod
        raw_hr = hr_mod.latest(mkt_db) or {}
        if isinstance(raw_hr, dict):
            for rows_hr in raw_hr.values():
                if not isinstance(rows_hr, list) or not rows_hr:
                    continue
                n_grp = int(rows_hr[0].get("n") or len(rows_hr))
                k_cut = max(3, round(n_grp * 0.15))
                for rh in rows_hr:
                    rk_h = int(rh.get("rank") or 0)
                    a_h = str(rh.get("asset") or "")
                    if not a_h:
                        continue
                    if rh.get("pick") == 1 or (rh.get("third") == "top" and 1 <= rk_h <= k_cut):
                        hyb_side_map[a_h] = 1
                    elif rh.get("third") == "bottom" and rk_h > (n_grp - k_cut):
                        hyb_side_map[a_h] = -1
    except Exception:
        hyb_side_map = {}

    # Determine execution order direction `q` for Algorithm 3 across ALL assets uniformly
    asset_orders = {}
    daily_tmp = {}
    for idx, asset in enumerate(keys):
        dd = dpg_details[idx]
        d_arr = dpg_sides[asset]
        s_dpg = int(d_arr[-1]) if len(d_arr) else 0
        prev_dpg = int(d_arr[-2]) if len(d_arr) >= 2 else 0
        dpg_act = _format_daily_action(prev_dpg, s_dpg)

        _iq_sides, _iq_acts, iq_reasons, iq_q = iql_map[asset]
        s_iql = int(iql_sides[asset][-1]) if len(iql_sides[asset]) else 0
        iq_prev = int(iql_sides[asset][-2]) if len(iql_sides[asset]) >= 2 else 0
        iql_act = _format_daily_action(iq_prev, s_iql)
        iq_reason = iq_reasons[-1] if iq_reasons else "anchor"
        adv_bp = None
        if iq_q["q0"] is not None and iq_q["q1"] is not None:
            adv_bp = round((iq_q["q1"] - iq_q["q0"]) * 10000.0, 1)

        # Check Sessions & Session Timing Policy as primary trading authority
        st = session_timing_map.get(asset) or {}
        st_act = st.get("action") or ""
        st_pos = int(st.get("pos", 0))

        session_q = 0
        ss_call_q = 0
        ss_call_strong = False
        if asset not in SKIP_RL_DIRECTIONAL:
            if st_act.startswith("ENTER:+1"):
                session_q = 1
            elif st_act.startswith("ENTER:-1"):
                session_q = -1
            elif st_act == "HOLD" and st_pos != 0:
                session_q = 1 if st_pos > 0 else -1
            sa_info = session_assets_map.get(asset) or {}
            t_calls = sa_info.get("today") or []
            for tc in t_calls:
                sd_c = str(tc.get("side") or "").upper()
                if sd_c in ("BUY", "SELL"):
                    c_dir = 1 if sd_c == "BUY" else -1
                    if int(tc.get("strong") or 0) == 1:
                        ss_call_q = c_dir
                        ss_call_strong = True
                        break
                    elif ss_call_q == 0:
                        ss_call_q = c_dir

        prob_now = latest_meta[asset]["prob"]

        # Independent Multi-Model Quorum & Unanimity Consensus across Timing, Session Split, DPG, IQL, Hybrid 5d
        v_timing = session_q
        v_split = ss_call_q
        v_dpg = s_dpg
        v_iql = s_iql
        v_hyb = int(hyb_side_map.get(asset, 0)) if asset not in SKIP_RL_DIRECTIONAL else 0

        core_votes = [
            ("Timing", v_timing),
            ("Session", v_split if ss_call_strong else 0),
            ("DPG", v_dpg),
            ("IQL", v_iql),
        ]
        all_votes = [
            ("Timing", v_timing),
            ("Session", v_split),
            ("DPG", v_dpg),
            ("IQL", v_iql),
            ("Hybrid", v_hyb),
        ]
        core_pos = [name for name, v in core_votes if v > 0]
        core_neg = [name for name, v in core_votes if v < 0]
        all_pos = [name for name, v in all_votes if v > 0]
        all_neg = [name for name, v in all_votes if v < 0]
        has_core_conflict = bool(core_pos and core_neg)
        has_any_conflict = bool(all_pos and all_neg and (len(all_pos) >= 2 and len(all_neg) >= 2))

        if has_core_conflict or has_any_conflict:
            cons, cons_side, rank = "CONFLICT", 0, 3
            exec_src, exec_q = "flat", 0
            agreed_models: list[str] = []
        elif len(all_pos) >= 2 and not core_neg:
            agreed_models = list(all_pos)
            n_ok = len(all_pos)
            both_rl = (v_dpg == 1 and v_iql == 1)
            if n_ok >= 3 or both_rl:
                cons, cons_side, rank = "STRONG LONG", 1, 0
                exec_src = "confluence" if (v_timing == 1 or v_split == 1) else "strong_rl"
            else:
                cons, cons_side, rank = f"CONFIRMED LONG ({'+'.join(all_pos[:2])})", 1, 1
                exec_src = "confluence" if (v_timing == 1 or (v_split == 1 and ss_call_strong)) else "strong_rl"
            exec_q = 1
        elif len(all_neg) >= 2 and not core_pos:
            agreed_models = list(all_neg)
            n_ok = len(all_neg)
            both_rl = (v_dpg == -1 and v_iql == -1)
            if n_ok >= 3 or both_rl:
                cons, cons_side, rank = "STRONG SHORT", -1, 0
                exec_src = "confluence" if (v_timing == -1 or v_split == -1) else "strong_rl"
            else:
                cons, cons_side, rank = f"CONFIRMED SHORT ({'+'.join(all_neg[:2])})", -1, 1
                exec_src = "confluence" if (v_timing == -1 or (v_split == -1 and ss_call_strong)) else "strong_rl"
            exec_q = -1
        elif st_act == "EXIT" or dpg_act == "EXIT" or iql_act == "EXIT":
            cons, cons_side, rank = "EXIT", 0, 2
            exec_src, exec_q = ("session_exit" if st_act == "EXIT" else "rl_exit"), 0
            agreed_models = []
        elif len(core_pos) == 1 or len(core_neg) == 1:
            # Solo single-model signal without independent confirmation: demote to WATCH (non-actionable)
            solo_dir = 1 if core_pos else -1
            solo_src = core_pos[0] if core_pos else core_neg[0]
            cons = f"WATCH {'LONG' if solo_dir > 0 else 'SHORT'} ({solo_src})"
            cons_side, rank = 0, 3
            exec_src, exec_q = "flat", 0
            agreed_models = [solo_src]
        else:
            cons, cons_side, rank = "FLAT", 0, 4
            exec_src, exec_q = "flat", 0
            agreed_models = []

        if exec_src not in ("confluence", "strong_rl", "session_timing", "session_strong"):
            exec_q = 0
            exec_src = "flat"

        agreement_info = {
            "long_votes": len(all_pos),
            "short_votes": len(all_neg),
            "models": agreed_models,
            "unanimous": bool(cons_side != 0 and len(agreed_models) >= 2 and not (core_pos and core_neg)),
        }

        asset_orders[asset] = {
            "q": exec_q,
            "sig_strength": abs(prob_now - 0.5) * 2.0,
            "source": exec_src,
        }
        daily_tmp[asset] = {
            "dpg": {
                "action": dpg_act,
                "side": s_dpg,
                "pos": round(float(s_dpg if asset in SKIP_RL_DIRECTIONAL or series_by_asset[asset].get("is_session_q") else dd["pos"]), 2),
                "center": round(dd["center"], 2),
                "lower": round(dd["lower"], 2),
                "upper": round(dd["upper"], 2),
            },
            "iql": {
                "action": iql_act,
                "side": s_iql,
                "reason": iq_reason,
                "override": (iq_reason == "iql_override"),
                "adv_bp": adv_bp,
                "q_stay_bp": round(iq_q["q0"] * 10000.0, 1) if iq_q["q0"] is not None else None,
                "q_act_bp": round(iq_q["q1"] * 10000.0, 1) if iq_q["q1"] is not None else None,
            },
            "consensus": cons,
            "side": cons_side,
            "rank": rank,
            "agreement": agreement_info,
        }

    # 4. Batched Algorithm 3: Intraday 1H Optimal Stopping across ALL assets
    intra_map = _score_live_intraday(bundle["intraday"], intraday_db_path, asset_orders)

    results = {}
    for asset in keys:
        dt = daily_tmp[asset]
        im = intra_map.get(asset, {"available": False, "decision": "NO 1H BARS"})
        meta = latest_meta[asset]
        results[asset] = {
            "asset": asset,
            "cat": meta["cat"],
            "date": meta["date"],
            "prob": meta["prob"],
            "raw_signal": meta["raw_signal"],
            "close": meta["close"],
            "consensus": dt["consensus"],
            "side": dt["side"],
            "rank": dt["rank"],
            "agreement": dt["agreement"],
            "dpg": dt["dpg"],
            "iql": dt["iql"],
            "intraday": im,
            "acc": per_asset_acc.get(asset),
        }
    _LIVE_RECS_CACHE["key"] = cache_key
    _LIVE_RECS_CACHE["data"] = results
    return results
