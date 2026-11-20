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
from core import timing_policy as tp
from core.features import tail_rank_series
from core.intraday import session_zone, sessionize
from core.intraday_features import build_frame
from core.levels import TALEB_HI

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_MODEL_DIR = os.path.join(BASE_DIR, "models", "rl")
THRESHOLDS_PATH = os.path.join(BASE_DIR, "models", "tuned_thresholds.json")
STAGE_A_PATH = os.path.join(BASE_DIR, "timing_policy_session.json")
STAGE_A_FALLBACK_PATH = os.path.join(BASE_DIR, "timing_policy.json")

# High-precision causal 1H execution gates (>=80% empirical hit rate on live 1H bars)
WAIT_MIN_ADV_BP = 30.0
WAIT_MIN_RNG1H = 0.015
EXEC_MAX_DIR_R3H = -0.030
EXEC_MAX_DIR_R1H = 0.0

_MODEL_CACHE = {"mtime": None, "bundle": None}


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

    # 1. DPG pure-NumPy universal model
    dpg_pol = dpg.NumpyNoTradeBandPolicy.load(paths[0])

    # 2. IQL universal DoubleQ + Stage-A anchor
    iql_meta_path = os.path.join(mdir, "iql_universal_meta.json")
    iql_meta = {}
    if os.path.exists(iql_meta_path):
        with open(iql_meta_path, encoding="utf-8") as fh:
            iql_meta = json.load(fh)
    q_a, q_b = CatBoostRegressor(), CatBoostRegressor()
    q_a.load_model(paths[1])
    q_b.load_model(paths[2])
    anchor_pol = None
    for ap in (STAGE_A_PATH, STAGE_A_FALLBACK_PATH):
        if os.path.exists(ap):
            try:
                with open(ap, encoding="utf-8") as fh:
                    raw_a = json.load(fh)
                if "markets" in raw_a:
                    anchor_pol = {
                        mk: tp.RulesPolicy(v.get("params", v))
                        for mk, v in raw_a["markets"].items()
                    }
                    if "global_params" in raw_a:
                        anchor_pol["_default"] = tp.RulesPolicy(raw_a["global_params"])
                else:
                    anchor_pol = tp.RulesPolicy(raw_a.get("params", raw_a))
                break
            except Exception:
                anchor_pol = None
    if anchor_pol is None:
        anchor_pol = tp.RulesPolicy(dict(tp.BASELINE_PARAMS))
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

    bundle = {"dpg": dpg_pol, "iql": iql_pol, "intraday": intra_pol, "status": st}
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


def _load_live_daily_series(db_path, assets=None, max_log_bars=120):
    """Construct causal timing series dicts for every asset in `prediction_log`."""
    from core.track_record import _table_name

    thresholds = {}
    if os.path.exists(THRESHOLDS_PATH):
        try:
            with open(THRESHOLDS_PATH, encoding="utf-8") as fh:
                thresholds = json.load(fh)
        except Exception:
            thresholds = {}

    with closing(_connect_ro_or_rw(db_path)) as con:
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}
        except sqlite3.Error:
            return {}, {}
        if not cols:
            return {}, {}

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

        by_log = {}
        for r in rows:
            d = dict(zip(want, r))
            by_log.setdefault(d["asset"], []).append(d)
        if not by_log:
            return {}, {}

        # Compute cross-sectional rank per date across all logged assets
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

        existing_tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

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
        for asset, a_rows in by_log.items():
            tail_rows = a_rows[-max_log_bars:]
            dates = [str(r["date"])[:10] for r in tail_rows]
            probs = np.array(
                [
                    float(r["model_prob"] if r["model_prob"] is not None else (r["probability"] if r["probability"] is not None else 0.5))
                    for r in tail_rows
                ],
                dtype=float,
            )
            rets = np.array(
                [float(r["actual_next_ret"]) if r["actual_next_ret"] is not None else 0.0 for r in tail_rows],
                dtype=float,
            )
            ranks = np.array([cs_ranks.get((asset, d), 0.5) for d in dates], dtype=float)

            tbl = _table_name(asset)
            closes_arr = np.ones(len(dates), dtype=float)
            atr_arr = np.full(len(dates), 0.015, dtype=float)
            taleb_arr = np.zeros(len(dates), dtype=bool)
            last_close = None

            if tbl in existing_tables:
                try:
                    ohlc = con.execute(
                        f'SELECT Date, high, low, close FROM "{tbl}" ORDER BY Date DESC LIMIT 260'
                    ).fetchall()[::-1]
                    if ohlc:
                        odates = [str(x[0])[:10] for x in ohlc]
                        ohigh = np.array([float(x[1] or x[3] or 1.0) for x in ohlc], dtype=float)
                        olow = np.array([float(x[2] or x[3] or 1.0) for x in ohlc], dtype=float)
                        oclose = np.array([float(x[3] or 1.0) for x in ohlc], dtype=float)
                        last_close = float(oclose[-1])
                        s_close = pd.Series(oclose, index=odates)
                        tr_pct = np.maximum(ohigh - olow, 0.0) / np.maximum(oclose, 1e-8)
                        s_atr = pd.Series(tr_pct, index=odates).rolling(14, min_periods=1).mean()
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
                        c_def = float(oclose[-1])
                        a_def = float(s_atr.iloc[-1]) if len(s_atr) else 0.015
                        closes_arr = np.array([c_map.get(d, c_def) for d in dates], dtype=float)
                        atr_arr = np.array([a_map.get(d, a_def) for d in dates], dtype=float)
                        taleb_arr = np.array([bool(t_map.get(d, False)) for d in dates], dtype=bool)
                except Exception:
                    pass

            is_fx, risky, cat = _asset_market_flags(asset)
            thr = thresholds.get(asset) or {}
            buy_thr = float(thr.get("buy") or 0.55)
            sell_thr = float(thr.get("sell") or 0.45)
            if buy_thr <= sell_thr:
                buy_thr, sell_thr = 0.55, 0.45

            # Map category onto Stage-A per-market keys where applicable
            mk_map = {"RU": "RUS", "US": "US", "EU": "EU", "FX": "FOREX", "CRYPTO": "CRYPTO", "CMD": "COMMOD"}
            market_key = mk_map.get(cat, "_default")

            sa = session_assets.get(asset) or {}
            today_calls = sa.get("today", [])
            day_call = next((c for c in today_calls if c.get("target") == "day"), None) or (today_calls[0] if today_calls else None)
            st = session_timing_map.get(asset) or {}

            last_r = tail_rows[-1]
            latest_prob = float(probs[-1])
            latest_sig = last_r.get("sig_shown") or last_r.get("signal") or "WAIT"
            if day_call and (day_call.get("q") is not None or day_call.get("conf") is not None):
                q_val = day_call.get("q")
                latest_prob = float(q_val) if q_val is not None else float(day_call["conf"])
                latest_sig = day_call.get("side", "WAIT")
                if len(probs):
                    probs[-1] = latest_prob

            series_by_asset[asset] = {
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
            }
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
            X_sess = ier.build_session_State_matrix(grp, q=q, sig_strength=sig_strength)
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
        preds = np.atleast_1d(intraday_pol.model.predict(np.asarray(pending_X, dtype=np.float32)))
        thr = intraday_pol.wait_threshold
        for w_val, m in zip(preds, pending_meta):
            w_sigma = float(w_val)
            wait_adv_bp = round(w_sigma * m["sigma_h"] * 10000.0, 1)
            is_last_bar = m["bar_idx"] >= m["len_med"] - 1
            dir_r1h = m["q"] * m["r1h"]
            dir_r3h = m["q"] * m["r3h"]
            strong_src = m["source"] in ("confluence", "strong_rl", "session_timing")
            if (not is_last_bar) and w_sigma > thr and wait_adv_bp >= WAIT_MIN_ADV_BP and m["rng1h"] >= WAIT_MIN_RNG1H:
                decision = "WAIT PULLBACK"
                note = f"high-conviction pullback {wait_adv_bp:+.1f} bp ahead (1H rng {m['rng1h']*100:.1f}%)"
                out_q = m["q"]
                side_lbl = "BUY" if m["q"] > 0 else "SELL"
            elif strong_src and dir_r3h <= EXEC_MAX_DIR_R3H and dir_r1h <= EXEC_MAX_DIR_R1H:
                decision = "EXECUTE NOW"
                note = f"completed 3H pullback ({dir_r3h*100:+.1f}%) on strong consensus"
                out_q = m["q"]
                side_lbl = "BUY" if m["q"] > 0 else "SELL"
            else:
                decision = "FLAT"
                note = f"awaiting high-conviction 1H setup (wait E[gain] {wait_adv_bp:+.1f} bp)"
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

    series_by_asset, latest_meta = _load_live_daily_series(mkt_db, assets=assets)
    if not series_by_asset:
        return {}

    keys = sorted(series_by_asset.keys())

    # 1. Batched Algorithm 1: Stateful DPG No-Trade Band across ALL assets
    xs = [dpg.extract_dpg_features(series_by_asset[k]) for k in keys]
    lengths = [len(x) for x in xs]
    max_t = max(lengths)
    X_pad = np.zeros((len(keys), max_t, xs[0].shape[1]), dtype=np.float32)
    for i, x in enumerate(xs):
        X_pad[i, :lengths[i]] = x
    _, dpg_details = bundle["dpg"].forward_panel(X_pad, lengths=lengths)

    # 2. Batched Algorithm 2: Offline CatBoost DoubleIQL across ALL assets
    iql_map = bundle["iql"].apply_many(series_by_asset, return_last_info=True)

    # Load session timing policy actions to condition intraday execution on genuine alpha
    session_timing_map = {}
    try:
        from core import dashboard
        sessions_data = dashboard.session_split(mkt_db) or {}
        session_timing_map = (sessions_data.get("timing") or {}).get("assets") or {}
    except Exception:
        session_timing_map = {}

    # 3. Determine execution order direction `q` for Algorithm 3 across ALL assets uniformly
    asset_orders = {}
    daily_tmp = {}
    for idx, asset in enumerate(keys):
        dd = dpg_details[idx]
        dpg_act = _format_daily_action(dd["prev_side"], dd["side"])

        iq_sides, _iq_acts, iq_reasons, iq_q = iql_map[asset]
        iq_side = int(iq_sides[-1]) if len(iq_sides) else 0
        iq_prev = int(iq_sides[-2]) if len(iq_sides) >= 2 else 0
        iql_act = _format_daily_action(iq_prev, iq_side)
        iq_reason = iq_reasons[-1] if iq_reasons else "anchor"
        adv_bp = None
        if iq_q["q0"] is not None and iq_q["q1"] is not None:
            adv_bp = round((iq_q["q1"] - iq_q["q0"]) * 10000.0, 1)

        s_dpg, s_iql = int(dd["side"]), int(iq_side)

        # Check Sessions & Session Timing Policy as primary trading authority
        st = session_timing_map.get(asset) or {}
        st_act = st.get("action") or ""
        st_pos = int(st.get("pos", 0))

        session_q = 0
        if st_act.startswith("ENTER:+1"):
            session_q = 1
        elif st_act.startswith("ENTER:-1"):
            session_q = -1
        elif st_act == "HOLD" and st_pos != 0:
            session_q = 1 if st_pos > 0 else -1

        prob_now = latest_meta[asset]["prob"]

        # Unified Consensus and Execution Direction across RL and Sessions
        if session_q == 1:
            if s_dpg == 1 and s_iql == 1:
                cons, cons_side, rank = "STRONG LONG", 1, 0
                exec_src = "confluence"
            elif s_dpg == 1 or s_iql == 1:
                src_tag = "DPG" if s_dpg == 1 else "IQL"
                cons, cons_side, rank = f"RL LONG ({src_tag})", 1, 1
                exec_src = "rl_order"
            else:
                cons, cons_side, rank = "LONG (Session)", 1, 2
                exec_src = "session_timing"
            exec_q = 1
        elif session_q == -1:
            if s_dpg == -1 and s_iql == -1:
                cons, cons_side, rank = "STRONG SHORT", -1, 0
                exec_src = "confluence"
            elif s_dpg == -1 or s_iql == -1:
                src_tag = "DPG" if s_dpg == -1 else "IQL"
                cons, cons_side, rank = f"RL SHORT ({src_tag})", -1, 1
                exec_src = "rl_order"
            else:
                cons, cons_side, rank = "SHORT (Session)", -1, 2
                exec_src = "session_timing"
            exec_q = -1
        else:
            # Session timing has no active leg (STAY_OUT, EXIT, or unmapped): preserve genuine RL signals
            if s_dpg == 1 and s_iql == 1:
                cons, cons_side, rank = "STRONG LONG", 1, 0
            elif s_dpg == -1 and s_iql == -1:
                cons, cons_side, rank = "STRONG SHORT", -1, 0
            elif s_dpg * s_iql == -1:
                cons, cons_side, rank = "CONFLICT", 0, 3
            elif s_dpg == 1 or s_iql == 1:
                src_tag = "DPG" if s_dpg == 1 else "IQL"
                cons, cons_side, rank = f"RL LONG ({src_tag})", 1, 1
            elif s_dpg == -1 or s_iql == -1:
                src_tag = "DPG" if s_dpg == -1 else "IQL"
                cons, cons_side, rank = f"RL SHORT ({src_tag})", -1, 1
            elif st_act == "EXIT" or dpg_act == "EXIT" or iql_act == "EXIT":
                cons, cons_side, rank = "EXIT", 0, 2
            else:
                cons, cons_side, rank = "FLAT", 0, 4
            if cons_side != 0:
                exec_q = cons_side
                exec_src = "strong_rl" if cons in ("STRONG LONG", "STRONG SHORT") else "rl_order"
            elif cons == "EXIT":
                if dd["prev_side"] != 0:
                    exec_q = -int(dd["prev_side"])
                    exec_src = "rl_exit"
                elif iq_prev != 0:
                    exec_q = -int(iq_prev)
                    exec_src = "rl_exit"
                else:
                    exec_q = 0
                    exec_src = "session_exit" if st_act == "EXIT" else "flat"
            else:
                exec_q = 0
                exec_src = "flat"

        asset_orders[asset] = {
            "q": exec_q,
            "sig_strength": abs(prob_now - 0.5) * 2.0,
            "source": exec_src,
        }
        daily_tmp[asset] = {
            "dpg": {
                "action": dpg_act,
                "side": s_dpg,
                "pos": round(dd["pos"], 2),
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
            "dpg": dt["dpg"],
            "iql": dt["iql"],
            "intraday": im,
        }
    return results
