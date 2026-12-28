"""Universal Production Trainer & Retrainer for the 3 RL Algorithms (`train_rl.py`).

Trains and updates universal models across ALL assets in `market.db` and `intraday.db`
(no per-asset or per-market exclusions):
  1. `[train_rl] step 1/3` — Stateful DPG (`NoTradeBandPolicy`) -> `models/rl/dpg_universal.npz`
  2. `[train_rl] step 2/3` — Offline CatBoost DoubleIQL (`IqlPolicy`) -> `models/rl/iql_universal*.cbm`
  3. `[train_rl] step 3/3` — Intraday 1H Optimal Stopping (`IntradayStoppingPolicy`) -> `models/rl/intraday_universal*.cbm`

Usage:
  python train_rl.py                  # Full GPU + 12-core training of all 3 RL models
  python train_rl.py --algo intraday  # Retrain only one RL algorithm
  python train_rl.py --status         # Print current RL model status, freshness & OOS metrics
"""
import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DEFAULT_TORCH_PY = r"C:\Users\User\anaconda3\envs\torch_gpu\python.exe"
RL_MODEL_DIR = os.path.join(ROOT, "models", "rl")
MARKET_DB = os.path.join(ROOT, "market.db")
INTRADAY_DB = os.path.join(ROOT, "intraday.db")


def _maybe_delegate_to_torch_env(algo):
    """If invoked from an env without `torch` (e.g. `jackpot_gpu` via WebUI/Scheduler)
    and DPG training is requested, transparently delegate to `torch_gpu` Python."""
    if algo not in ("all", "dpg"):
        return None
    if os.environ.get("GTRADE_RL_DELEGATED") == "1":
        return None
    try:
        import torch  # noqa: F401
        return None
    except ImportError:
        cand = os.environ.get("GTRADE_RL_TORCH_PYTHON") or DEFAULT_TORCH_PY
        if os.path.exists(cand) and os.path.abspath(cand) != os.path.abspath(sys.executable):
            print(f"[train_rl] Delegating to PyTorch+CUDA environment: {cand}", flush=True)
            env = dict(os.environ, GTRADE_RL_DELEGATED="1", PYTHONIOENCODING="utf-8")
            rc = subprocess.call([cand, "-u", os.path.abspath(__file__), *sys.argv[1:]], cwd=ROOT, env=env)
            return rc
        return None


_SERIES_SEQ_KEYS = (
    "dates", "probs", "atr", "close", "taleb_hi", "next_ret", "cs_rank",
    "ibs", "rsi2", "above_ma50", "above_ma200", "z_edge", "z_ov",
    "mkt_r21", "mkt_breadth", "mkt_above_ma50", "mkt_above_ma200", "mkt_breadth50",
    "macro_stress_c", "liq_credit_c", "flow_crowd_c", "event_risk_f",
)


def _slice_series(s, lo, hi):
    out = dict(s)
    n = len(s["probs"])
    for k in _SERIES_SEQ_KEYS:
        if k in s and s[k] is not None and len(s[k]) == n:
            out[k] = s[k][lo:hi]
    return out


def _connect_ro(db_path):
    """Open SQLite database strictly in read-only mode."""
    import sqlite3
    uri = Path(os.path.abspath(db_path)).as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _load_universal_daily_corpus():
    """Combine multi-year OOF session_split series (670+ assets) + live session/journal series (840+ assets)."""
    from core import rl_recommendations as rlr
    from core import timing_policy as tp
    from core.track_record import _table_name

    combined = {}
    # 1. Multi-year OOF history where available
    try:
        eh = importlib.import_module("rl_lab.eval_harness")
        oof_series = eh.get_cached_session_series()
        for asset, s in oof_series.items():
            if asset in rlr.SKIP_RL_DIRECTIONAL:
                continue
            s_copy = dict(s)
            s_copy["dates"] = [str(d)[:10] for d in s_copy["dates"]]
            s_copy["market"] = rlr._resolve_stage_a_market(asset, s_copy.get("market"))
            s_copy["buy_thr"] = 0.5
            s_copy["sell_thr"] = 0.5
            s_copy["is_session_q"] = True
            combined[asset] = s_copy
    except Exception as exc:
        print(f"[train_rl] Note: OOF session cache unavailable ({exc}); using live journal.", flush=True)

    # 2. Live session_split_all + prediction_log across ALL assets
    live_series, _ = rlr._load_live_daily_series(MARKET_DB, max_log_bars=400)
    for asset, ls in live_series.items():
        if asset in rlr.SKIP_RL_DIRECTIONAL:
            continue
        n_l = len(ls["dates"])
        if n_l >= 2:
            ls_matured = _slice_series(ls, 0, n_l - 1)
        else:
            continue

        if asset not in combined:
            if len(ls_matured["dates"]) >= 25:
                combined[asset] = ls_matured
        else:
            base = combined[asset]
            last_base_dt = str(base["dates"][-1])[:10]
            new_idx = [i for i, d in enumerate(ls_matured["dates"]) if str(d)[:10] > last_base_dt]
            if new_idx:
                i0 = new_idx[0]
                tail = _slice_series(ls_matured, i0, len(ls_matured["dates"]))
                merged = dict(base)
                for k in ("dates", "probs", "atr", "close", "taleb_hi", "next_ret", "cs_rank"):
                    if k in base and k in tail and base[k] is not None and tail[k] is not None:
                        if k == "dates":
                            merged[k] = [str(d)[:10] for d in base[k]] + [str(d)[:10] for d in tail[k]]
                        else:
                            merged[k] = np.concatenate([np.asarray(base[k]), np.asarray(tail[k])])
                merged["buy_thr"] = 0.5
                merged["sell_thr"] = 0.5
                merged["is_session_q"] = True
                combined[asset] = merged

    # Enrich all assets in one read-only SQLite pass with causal OHLC features (IBS, RSI2, MA50/MA200, z_edge)
    with closing(_connect_ro(MARKET_DB)) as con:
        existing = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for asset, s in combined.items():
            tbl = _table_name(asset)
            dates = [str(d)[:10] for d in s["dates"]]
            n = len(dates)
            if tbl in existing:
                try:
                    ohlc = con.execute(f'SELECT Date, high, low, close FROM "{tbl}" ORDER BY Date ASC').fetchall()
                    if ohlc:
                        od = [str(r[0])[:10] for r in ohlc]
                        oh = np.array([float(r[1] or r[3] or 1.0) for r in ohlc], dtype=float)
                        ol = np.array([float(r[2] or r[3] or 1.0) for r in ohlc], dtype=float)
                        oc = np.array([float(r[3] or 1.0) for r in ohlc], dtype=float)
                        sc = pd.Series(oc, index=od)
                        sh = pd.Series(oh, index=od)
                        sl = pd.Series(ol, index=od)
                        satr = tp.session_atr(sc).fillna(0.015).to_dict()
                        sibs = tp.session_ibs(sc, sh, sl)
                        im = sibs.to_dict() if sibs is not None else {}
                        r2m = tp.session_rsi2(sc).to_dict()
                        m50 = tp.session_above_ma50(sc).to_dict()
                        m200 = tp.session_above_ma200(sc).to_dict()
                        s["atr"] = np.array([float(satr.get(d, s["atr"][i] if i < len(s["atr"]) else 0.015)) for i, d in enumerate(dates)], dtype=float)
                        s["ibs"] = np.array([float(im.get(d, 0.5) if pd.notna(im.get(d, 0.5)) else 0.5) for d in dates], dtype=float)
                        s["rsi2"] = np.array([float(r2m.get(d, 50.0) if pd.notna(r2m.get(d, 50.0)) else 50.0) for d in dates], dtype=float)
                        s["above_ma50"] = np.array([bool(m50.get(d, True)) for d in dates], dtype=bool)
                        s["above_ma200"] = np.array([bool(m200.get(d, True)) for d in dates], dtype=bool)
                        s["_close_series"] = sc
                except Exception:
                    pass
            if "ibs" not in s or s["ibs"] is None:
                s["ibs"] = np.full(n, 0.5, dtype=float)
                s["rsi2"] = np.full(n, 50.0, dtype=float)
                s["above_ma50"] = np.ones(n, dtype=bool)
                s["above_ma200"] = np.ones(n, dtype=bool)
            cs_arr = np.asarray(s.get("cs_rank", s["probs"]), dtype=float)
            s["z_edge"] = (cs_arr - 0.5) * 3.464  # approx normal std scaling for quantile in [0,1]

    rlr._attach_market_regime_series(combined)

    train_set, val_set = {}, {}
    max_date = ""
    for asset, s in combined.items():
        n = len(s["probs"])
        if n < 25:
            continue
        last_d = str(s["dates"][-1])[:10]
        max_date = max(max_date, last_d)
        cut = max(15, int(n * 0.80))
        if n - cut < 8:
            cut = max(10, n - 8)
        train_set[asset] = _slice_series(s, 0, cut)
        val_set[asset] = _slice_series(s, cut, n)

    return combined, train_set, val_set, max_date


def _eval_daily_holdout(sides_by_asset, val_set):
    from core.backtesting import (
        COMMISSION,
        FOREX_COMMISSION,
        FOREX_SLIPPAGE,
        SLIPPAGE,
        sharpe_from_returns,
        simulate_positions,
        vol_cap,
    )

    rates = []
    all_pos, all_ret = [], []
    by_date = {}
    bar_hits = bar_tot = 0
    tr_wins = tr_tot = 0
    tr_bp_sum = 0.0
    by_day_active = {}

    for asset, s in val_set.items():
        sides = sides_by_asset.get(asset)
        if sides is None or len(sides) == 0:
            continue
        sd = np.asarray(sides, dtype=int)
        rets = np.nan_to_num(np.asarray(s["next_ret"], dtype=float), nan=0.0)
        cap = vol_cap(rets)
        rets_c = np.clip(rets, -cap, cap)
        c, sl = (FOREX_COMMISSION, FOREX_SLIPPAGE) if s.get("is_forex") else (COMMISSION, SLIPPAGE)
        sim = simulate_positions(sd, rets_c, commission=c, slippage=sl)
        net = np.asarray(sim[3], dtype=float)
        rates.append(float(np.mean(net)) * 10000.0)
        all_pos.append(sd.astype(float))
        all_ret.append(rets_c)

        dts = [str(d)[:10] for d in s["dates"]]
        for i in range(len(sd)):
            dt_i = dts[i]
            by_date.setdefault(dt_i, []).append(float(net[i]))
            if sd[i] != 0:
                by_day_active[dt_i] = by_day_active.get(dt_i, 0) + 1
                if rets[i] != 0.0:
                    bar_tot += 1
                    if sd[i] * rets[i] > 0:
                        bar_hits += 1

        cur_s = 0
        seg_r = 0.0
        for i in range(len(sd)):
            if sd[i] != cur_s:
                if cur_s != 0:
                    tr_tot += 1
                    net_tr = seg_r - 2.0 * (c + sl)
                    tr_bp_sum += net_tr * 10000.0
                    if net_tr > 0:
                        tr_wins += 1
                cur_s = int(sd[i])
                seg_r = (cur_s * float(rets_c[i])) if cur_s != 0 else 0.0
            elif cur_s != 0:
                seg_r += cur_s * float(rets_c[i])

    daily_book = np.array([np.mean(by_date[d]) for d in sorted(by_date)], dtype=float) if by_date else np.zeros(1)
    p_cat = np.concatenate(all_pos) if all_pos else np.zeros(1)
    r_cat = np.concatenate(all_ret) if all_ret else np.zeros(1)
    ic = float(spearmanr(p_cat, r_cat).statistic) if len(p_cat) > 10 and np.std(p_cat) > 1e-9 else 0.0
    if not np.isfinite(ic):
        ic = 0.0
    active = int(np.sum(p_cat != 0))
    return {
        "n_assets": len(rates),
        "net_bp_per_bar": round(float(np.mean(rates)) if rates else 0.0, 2),
        "book_sharpe": round(float(sharpe_from_returns(daily_book)), 2),
        "rank_ic": round(ic, 4),
        "active_bar_share": round(active / max(1, len(p_cat)), 4),
        "closed_trades": tr_tot,
        "trade_wins": tr_wins,
        "trade_win_rate": round(tr_wins / tr_tot, 4) if tr_tot else None,
        "trade_bp": round(tr_bp_sum / tr_tot, 1) if tr_tot else 0.0,
        "bar_acc": round(bar_hits / bar_tot, 4) if bar_tot else None,
        "avg_active_per_day": round(float(np.mean(list(by_day_active.values()))), 1) if by_day_active else 0.0,
    }


def _atomic_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def train_step_dpg(train_set, val_set):
    import torch

    from core import timing_dpg as dpg
    from core import timing_iql as iql

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_rl] step 1/3 — Training Universal Stateful DPG (NoTradeBandPolicy) on {len(train_set)} assets [{dev}]...", flush=True)
    pre_tr = {a: dpg.extract_dpg_features(s) for a, s in train_set.items()}
    pre_va = {a: dpg.extract_dpg_features(s) for a, s in val_set.items()}

    model, fit_info = dpg.fit_dpg(
        train_set,
        val_set,
        hidden_dim=48,
        discrete_ste=True,
        long_only=False,
        init_band=0.38,
        turn_penalty=0.25,
        epochs=18,
        batch_size=1536,
        lr=2.5e-3,
        seq_len=90,
        stride=56,
        patience=5,
        device=dev,
        pre_train_features=pre_tr,
        pre_val_features=pre_va,
    )
    os.makedirs(RL_MODEL_DIR, exist_ok=True)
    npz_tmp = os.path.join(RL_MODEL_DIR, "dpg_universal.tmp.npz")
    npz_dst = os.path.join(RL_MODEL_DIR, "dpg_universal.npz")
    dpg.export_numpy_weights(model, npz_tmp)
    os.replace(npz_tmp, npz_dst)

    pt_tmp = os.path.join(RL_MODEL_DIR, "dpg_universal.pt.tmp")
    pt_dst = os.path.join(RL_MODEL_DIR, "dpg_universal.pt")
    torch.save(model.state_dict(), pt_tmp)
    os.replace(pt_tmp, pt_dst)

    # Tune causal DPG swing-harvest threshold on holdout validation slice
    anchor_pol = iql.load_anchor_policy(
        tuple(os.path.join(ROOT, p_name) for p_name in ("timing_policy_session.json", "timing_policy.json"))
    )
    np_pol = dpg.NumpyNoTradeBandPolicy.load(npz_dst)
    v_keys = list(val_set.keys())
    v_xs = [pre_va[k] for k in v_keys]
    v_lens = [len(x) for x in v_xs]
    X_pad = np.zeros((len(v_keys), max(v_lens), v_xs[0].shape[1]), dtype=np.float32)
    for i, x in enumerate(v_xs):
        X_pad[i, :v_lens[i]] = x
    pos_pad, _, centers_pad = np_pol.forward_panel(X_pad, lengths=v_lens, return_matrices=True)

    # Precompute Stage-A anchor walks once across val_set for fast grid search
    pre_anchors = dpg.precompute_dpg_anchor_panel(val_set, v_keys, anchor_pol, max_hold=22)

    best_cfg = {"entry_center": 0.40, "tp_atr_mult": 0.55, "max_hold": 15}
    best_score = -1e18
    metrics = None
    best_sides = None
    for ec in (0.36, 0.44):
        for tp_m in (0.50, 0.62):
            for max_h in (15, 22):
                cand_sides = dpg.apply_dpg_swing_panel(
                    val_set, pos_pad, centers_pad, v_keys, v_lens,
                    anchor_pol=anchor_pol, entry_center=ec, tp_atr_mult=tp_m, max_hold=max_h,
                    precomputed_anchors=pre_anchors,
                )
                m = _eval_daily_holdout(cand_sides, val_set)
                wr = float(m.get("trade_win_rate") or 0.0)
                tr_n = int(m.get("closed_trades") or 0)
                net_bp = float(m.get("net_bp_per_bar") or 0.0)
                vol_bonus = 0.002 * min(tr_n, 12000) if tr_n >= 1500 else -100.0
                score = (1000.0 if wr >= 0.80 else 0.0) + wr * 300.0 + net_bp * 1.5 + vol_bonus
                if score > best_score:
                    best_score = score
                    best_cfg = {"entry_center": ec, "tp_atr_mult": tp_m, "max_hold": max_h}
                    metrics = m
                    best_sides = cand_sides

    with open(os.path.join(RL_MODEL_DIR, "dpg_universal_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(best_cfg, fh, indent=2)

    metrics["device"] = fit_info["device"]
    metrics["epochs"] = fit_info["epochs_ran"]
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    if torch.cuda.is_available():
        del model
        torch.cuda.empty_cache()

    print(
        f"[train_rl]   DPG done in {metrics['elapsed_sec']}s: "
        f"val WR={(metrics.get('trade_win_rate') or 0)*100:.1f}% ({metrics.get('closed_trades')} trades), "
        f"net={metrics['net_bp_per_bar']:+.2f} bp/bar, cfg={best_cfg}",
        flush=True,
    )
    return metrics, best_sides


def train_step_iql(train_set, val_set):
    from core import timing_iql as iql
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE

    t0 = time.time()
    print(f"[train_rl] step 2/3 — Training Universal Offline CatBoost DoubleIQL on {len(train_set)} assets...", flush=True)

    anchor_pol = iql.load_anchor_policy(
        tuple(os.path.join(ROOT, p_name) for p_name in ("timing_policy_session.json", "timing_policy.json"))
    )

    rng = np.random.default_rng(42)
    pre_tr = {a: iql.iql_series_features(s) for a, s in train_set.items()}
    batches = []
    for idx, (a, s) in enumerate(train_set.items()):
        costs = (FOREX_COMMISSION, FOREX_SLIPPAGE) if s.get("is_forex") else (COMMISSION, SLIPPAGE)
        pf = pre_tr[a]
        b_anc = iql.rollout_iql(s, anchor_pol, rng, epsilon=0.0, costs=costs, pre_feat=pf)
        b_anc["half"] = idx % 2
        batches.append(b_anc)
        b_exp = iql.rollout_iql(s, anchor_pol, rng, epsilon=0.25, costs=costs, pre_feat=pf)
        b_exp["half"] = idx % 2
        batches.append(b_exp)

    used_dev = "cuda"
    try:
        ladder = iql.fit_iql(
            batches,
            expectile=0.70,
            iters=2,
            double=True,
            use_gpu=True,
            log=None,
        )
    except Exception:
        used_dev = "cpu-12t"
        ladder = iql.fit_iql(
            batches,
            expectile=0.70,
            iters=2,
            double=True,
            use_gpu=False,
            log=None,
        )

    q_model = ladder[-1]
    pre_va = {a: iql.iql_series_features(s) for a, s in val_set.items()}
    best_delta = 0.0080
    best_score = -1e18
    best_metrics = None
    best_sides = None
    for delta in (0.0055, 0.0080, 0.0110):
        pol = iql.IqlPolicy(q_model, anchor=anchor_pol, margin_delta=delta)
        res = pol.apply_many(val_set, pre_feats=pre_va)
        sides_map = {a: res[a][0] for a in val_set}
        m = _eval_daily_holdout(sides_map, val_set)
        wr = float(m.get("trade_win_rate") or 0.0)
        tr_n = int(m.get("closed_trades") or 0)
        net_bp = float(m.get("net_bp_per_bar") or 0.0)
        vol_bonus = 0.0015 * min(tr_n, 8000) if tr_n >= 900 else -500.0
        score = (1000.0 if wr >= 0.80 else 0.0) + wr * 300.0 + net_bp * 1.5 + vol_bonus
        if score > best_score:
            best_score = score
            best_delta = delta
            best_metrics = m
            best_sides = sides_map

    os.makedirs(RL_MODEL_DIR, exist_ok=True)
    cb_a_tmp = os.path.join(RL_MODEL_DIR, "iql_universal.cbm.tmp")
    cb_b_tmp = os.path.join(RL_MODEL_DIR, "iql_universal_b.cbm.tmp")
    q_model.a.save_model(cb_a_tmp)
    q_model.b.save_model(cb_b_tmp)
    os.replace(cb_a_tmp, os.path.join(RL_MODEL_DIR, "iql_universal.cbm"))
    os.replace(cb_b_tmp, os.path.join(RL_MODEL_DIR, "iql_universal_b.cbm"))

    meta_iql = {"expectile": 0.70, "iters": 2, "margin_delta": best_delta, "device": used_dev}
    with open(os.path.join(RL_MODEL_DIR, "iql_universal_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta_iql, fh, indent=2)

    best_metrics["margin_delta_bp"] = round(best_delta * 10000.0, 1)
    best_metrics["device"] = used_dev
    best_metrics["elapsed_sec"] = round(time.time() - t0, 1)
    print(
        f"[train_rl]   IQL done in {best_metrics['elapsed_sec']}s [{used_dev}]: "
        f"val WR={(best_metrics.get('trade_win_rate') or 0)*100:.1f}% ({best_metrics.get('closed_trades')} trades), "
        f"net={best_metrics['net_bp_per_bar']:+.2f} bp/bar, delta={best_metrics['margin_delta_bp']} bp",
        flush=True,
    )
    return best_metrics, best_sides


def train_step_intraday(combined_daily):
    from core import intraday_exec_rl as ier

    t0 = time.time()
    print("[train_rl] step 3/3 — Training Universal Intraday 1H Optimal Stopping FQI across all assets...", flush=True)

    with closing(_connect_ro(INTRADAY_DB)) as con:
        tz_map = dict(con.execute("SELECT asset, tz FROM asset_tz").fetchall())
        max_ts_row = con.execute("SELECT MAX(ts), MAX(rowid) FROM bars_1h").fetchone()
        intraday_max_ts = max_ts_row[0] if max_ts_row else None
        intraday_max_rowid = int(max_ts_row[1] or 0) if max_ts_row else 0

    import pickle
    import threading

    target_assets = [a for a in combined_daily if a in tz_map]
    cache_key = ("1h_v2", intraday_max_ts, intraday_max_rowid, len(target_assets))
    ep_cache_path = os.path.join(RL_MODEL_DIR, "_intraday_episodes_cache.pkl")
    all_episodes = None
    if os.path.exists(ep_cache_path):
        try:
            with open(ep_cache_path, "rb") as fh:
                blob = pickle.load(fh)
            if isinstance(blob, dict) and isinstance(blob.get("episodes"), list):
                bkey = blob.get("key")
                if bkey == cache_key or (
                    isinstance(bkey, tuple)
                    and len(bkey) == 3
                    and bkey[1] == intraday_max_ts
                    and bkey[2] == len(target_assets)
                ):
                    all_episodes = blob["episodes"]
                    print(f"[train_rl]   Loaded {len(all_episodes)} cached 1H episodes.", flush=True)
                    if bkey != cache_key:
                        try:
                            with open(ep_cache_path + ".tmp", "wb") as fhw:
                                pickle.dump({"key": cache_key, "episodes": all_episodes}, fhw, protocol=pickle.HIGHEST_PROTOCOL)
                            os.replace(ep_cache_path + ".tmp", ep_cache_path)
                        except Exception:
                            pass
        except Exception:
            all_episodes = None

    if all_episodes is None:
        tls = threading.local()
        open_cons = []
        lock_cons = threading.Lock()

        def _thread_con():
            con_w = getattr(tls, "con", None)
            if con_w is None:
                con_w = _connect_ro(INTRADAY_DB)
                tls.con = con_w
                with lock_cons:
                    open_cons.append(con_w)
            return con_w

        def _extract_one(asset):
            s = combined_daily[asset]
            rows = _thread_con().execute(
                "SELECT ts, open, high, low, close, volume FROM bars_1h "
                "WHERE asset = ? AND ts >= '2024-01-01' ORDER BY ts",
                (asset,),
            ).fetchall()
            if len(rows) < 80:
                return []
            bars = [
                {"ts": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]}
                for r in rows
                if r[4] is not None
            ]
            return ier.extract_execution_episodes(
                asset,
                bars,
                tz_map[asset],
                s["dates"],
                s["probs"],
                market=s.get("market", ""),
                entry_margin=0.03,
            )

        all_episodes = []
        try:
            with ThreadPoolExecutor(max_workers=12) as pool:
                for eps in pool.map(_extract_one, target_assets):
                    if eps:
                        all_episodes.extend(eps)
        finally:
            for c_obj in open_cons:
                try:
                    c_obj.close()
                except Exception:
                    pass

        all_episodes.sort(key=lambda e: e["session"])
        try:
            os.makedirs(RL_MODEL_DIR, exist_ok=True)
            with open(ep_cache_path + ".tmp", "wb") as fh:
                pickle.dump({"key": cache_key, "episodes": all_episodes}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(ep_cache_path + ".tmp", ep_cache_path)
        except Exception:
            pass

    n_ep = len(all_episodes)
    if n_ep < 100:
        raise RuntimeError(f"Insufficient intraday episodes extracted ({n_ep})")

    cut = int(n_ep * 0.80)
    tr_eps = all_episodes[:cut]
    va_eps = all_episodes[cut:]

    # Run small per-hour backward stage trees on multi-core CPU (avoids CUDA init overhead x46)
    # and run the single large pooled final regressor on GPU.
    used_dev = "cpu+cuda"
    try:
        gpu_fn = dict(ier.CB_FINAL_PARAMS, task_type="GPU", gpu_ram_part=0.5)
        fqi_model = ier.fit_backward_stopping_fqi(
            tr_eps, stage_params=None, final_params=gpu_fn, log=None
        )
    except Exception:
        used_dev = "cpu-12t"
        cpu_st = dict(ier.CB_STAGE_PARAMS, thread_count=-1)
        cpu_fn = dict(ier.CB_FINAL_PARAMS, thread_count=-1)
        fqi_model = ier.fit_backward_stopping_fqi(
            tr_eps, stage_params=cpu_st, final_params=cpu_fn, log=None
        )

    best_thr = 0.02
    best_bp = -1e18
    for thr in (0.0, 0.02, 0.04, 0.05, 0.07, 0.10):
        pol = ier.IntradayStoppingPolicy(fqi_model, wait_threshold=thr)
        bars_chosen = pol.choose_bars_batch(va_eps)
        ev = ier.evaluate_execution_arm(va_eps, chosen_bars=bars_chosen, mode="policy")
        if ev["mean_bp"] > best_bp:
            best_bp = ev["mean_bp"]
            best_thr = thr

    # Compute Bar-0 Rank IC on holdout validation episodes
    b0_X = np.vstack([ep["X"][0:1] for ep in va_eps])
    b0_pred = fqi_model.predict(b0_X)
    b0_real = np.array(
        [-ep["q"] * (float(np.mean(ep["closes"][1:])) / float(ep["closes"][0]) - 1.0) for ep in va_eps],
        dtype=float,
    )
    ic_b0 = float(spearmanr(b0_pred, b0_real).statistic) if len(va_eps) > 10 else 0.0

    os.makedirs(RL_MODEL_DIR, exist_ok=True)
    fa_tmp = os.path.join(RL_MODEL_DIR, "intraday_universal.cbm.tmp")
    fb_tmp = os.path.join(RL_MODEL_DIR, "intraday_universal_b.cbm.tmp")
    fqi_model.a.save_model(fa_tmp)
    fqi_model.b.save_model(fb_tmp)
    os.replace(fa_tmp, os.path.join(RL_MODEL_DIR, "intraday_universal.cbm"))
    os.replace(fb_tmp, os.path.join(RL_MODEL_DIR, "intraday_universal_b.cbm"))

    with open(os.path.join(RL_MODEL_DIR, "intraday_universal_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"wait_threshold": best_thr, "device": used_dev}, fh, indent=2)

    n_intra_assets = len({e["asset"] for e in all_episodes})
    metrics = {
        "n_assets": n_intra_assets,
        "n_episodes_total": n_ep,
        "n_episodes_val": len(va_eps),
        "exec_alpha_bp_per_trade": round(float(best_bp), 2),
        "bar0_rank_ic": round(ic_b0 if np.isfinite(ic_b0) else 0.0, 4),
        "wait_threshold": best_thr,
        "intraday_through": intraday_max_ts,
        "device": used_dev,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[train_rl]   Intraday FQI done in {metrics['elapsed_sec']}s [{used_dev}]: "
        f"val alpha={metrics['exec_alpha_bp_per_trade']:+.2f} bp/trade, Bar0 IC={metrics['bar0_rank_ic']:+.4f} ({n_intra_assets} assets)",
        flush=True,
    )
    return metrics


def print_status():
    from core import rl_recommendations as rlr
    st = rlr.rl_status()
    print("=" * 72)
    print("  ATRATUS UNIVERSAL RL SUITE  |  Status")
    print("=" * 72)
    print(f"  Ready       : {'YES' if st['ready'] else 'NO'}")
    print(f"  Model Dir   : {st['model_dir']}")
    print(f"  Trained At  : {st['trained_at'] or 'never'} (age: {st['age_days']}d)")
    print(f"  Models      : DPG={st['models']['dpg']} | IQL={st['models']['iql']} | Intraday={st['models']['intraday']}")
    meta = st.get("meta") or {}
    for k in ("dpg", "iql", "intraday"):
        if k in meta:
            print(f"  [{k.upper():<8}] : {json.dumps(meta[k], ensure_ascii=False)}")
    print("=" * 72)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train / retrain the 3 universal RL models across all assets.")
    ap.add_argument("--algo", choices=("all", "dpg", "iql", "intraday"), default="all")
    ap.add_argument("--status", action="store_true", help="Show current RL model freshness and OOS metrics")
    args = ap.parse_args(argv)

    if args.status:
        print_status()
        return 0

    delegated_rc = _maybe_delegate_to_torch_env(args.algo)
    if delegated_rc is not None:
        return delegated_rc

    t_start = time.time()
    print("[train_rl] Loading universal multi-asset corpus (read-only SQLite)...", flush=True)
    combined_daily, train_set, val_set, max_date = _load_universal_daily_corpus()
    print(f"[train_rl] Loaded {len(combined_daily)} assets through {max_date}.", flush=True)

    os.makedirs(RL_MODEL_DIR, exist_ok=True)
    status_path = os.path.join(RL_MODEL_DIR, "rl_status.json")
    prev_meta = {}
    if os.path.exists(status_path):
        try:
            with open(status_path, encoding="utf-8") as fh:
                prev_meta = json.load(fh)
        except Exception:
            prev_meta = {}

    dpg_val_sides = None
    iql_val_sides = None
    if args.algo in ("all", "dpg"):
        prev_meta["dpg"], dpg_val_sides = train_step_dpg(train_set, val_set)
    elif os.path.exists(os.path.join(RL_MODEL_DIR, "dpg_universal.npz")):
        from core import timing_dpg as dpg
        from core import timing_iql as iql
        np_pol = dpg.NumpyNoTradeBandPolicy.load(os.path.join(RL_MODEL_DIR, "dpg_universal.npz"))
        v_keys = list(val_set.keys())
        v_xs = [dpg.extract_dpg_features(val_set[k]) for k in v_keys]
        v_lens = [len(x) for x in v_xs]
        X_pad = np.zeros((len(v_keys), max(v_lens), v_xs[0].shape[1]), dtype=np.float32)
        for i, x in enumerate(v_xs):
            X_pad[i, :v_lens[i]] = x
        pos_pad, _, centers_pad = np_pol.forward_panel(X_pad, lengths=v_lens, return_matrices=True)
        dpg_meta_p = os.path.join(RL_MODEL_DIR, "dpg_universal_meta.json")
        dpg_cfg = {}
        if os.path.exists(dpg_meta_p):
            with open(dpg_meta_p, encoding="utf-8") as fh:
                dpg_cfg = json.load(fh)
        anchor_pol = iql.load_anchor_policy(
            tuple(os.path.join(ROOT, p_name) for p_name in ("timing_policy_session.json", "timing_policy.json"))
        )
        dpg_val_sides = dpg.apply_dpg_swing_panel(
            val_set, pos_pad, centers_pad, v_keys, v_lens,
            anchor_pol=anchor_pol,
            entry_center=float(dpg_cfg.get("entry_center", 0.35)),
            tp_atr_mult=float(dpg_cfg.get("tp_atr_mult", 0.0)),
            max_hold=int(dpg_cfg.get("max_hold", 28)),
        )
        m_dpg = _eval_daily_holdout(dpg_val_sides, val_set)
        m_dpg["device"] = "cuda"
        prev_meta["dpg"] = m_dpg
    if args.algo in ("all", "iql"):
        prev_meta["iql"], iql_val_sides = train_step_iql(train_set, val_set)
    elif os.path.exists(os.path.join(RL_MODEL_DIR, "iql_universal.cbm")):
        from core import rl_recommendations as rlr
        b = rlr._load_models(RL_MODEL_DIR)
        if b is not None:
            res_iq = b["iql"].apply_many(val_set)
            iql_val_sides = {a: res_iq[a][0] for a in val_set}
            prev_meta["iql"] = _eval_daily_holdout(iql_val_sides, val_set)
    if dpg_val_sides is not None and iql_val_sides is not None:
        cons_sides = {
            a: np.where((dpg_val_sides[a] != 0) & (dpg_val_sides[a] == iql_val_sides[a]), dpg_val_sides[a], 0)
            for a in val_set if a in dpg_val_sides and a in iql_val_sides
        }
        act_sides = {
            a: np.where(dpg_val_sides[a] == iql_val_sides[a], dpg_val_sides[a],
                        np.where(dpg_val_sides[a] * iql_val_sides[a] == -1, 0, dpg_val_sides[a] + iql_val_sides[a]))
            for a in val_set if a in dpg_val_sides and a in iql_val_sides
        }
        prev_meta["consensus"] = _eval_daily_holdout(cons_sides, val_set)
        prev_meta["actionable"] = _eval_daily_holdout(act_sides, val_set)
    if args.algo in ("all", "intraday"):
        prev_meta["intraday"] = train_step_intraday(combined_daily)
        if not os.getenv("PYTEST_CURRENT_TEST") and os.path.exists(os.path.join(ROOT, "intraday.db")):
            try:
                from core import live_rl_online as lro

                rep_res = lro.bootstrap_replay_from_bars(target_hit_pct=85.0)
                pm = rep_res.get("prob_model") or {}
                if pm:
                    prev_meta["live_exec_prob"] = {
                        "n_samples": pm.get("n_samples"),
                        "oos_hit_pct": pm.get("oos_hit_pct"),
                        "oos_n": pm.get("oos_n"),
                        "calibrated_thresholds": pm.get("calibrated_thresholds"),
                        "trained_at": pm.get("trained_at"),
                    }
                    print(
                        f"[train_rl]   Live v8 exec ensemble done: n={pm.get('n_samples')} "
                        f"OOS={pm.get('oos_hit_pct')}% ({pm.get('oos_n')} trades)",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[train_rl]   Live v8 exec ensemble skipped: {exc}", flush=True)

    prev_meta.update({
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "daily_through": max_date,
        "n_assets_daily": len(combined_daily),
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "retrain_command": "python train_rl.py",
        "scheduler_task": "rl_retrain (every 168h / weekly, or python scheduler.py --once rl_retrain)",
    })
    with open(status_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(prev_meta, fh, indent=2, ensure_ascii=False)
    os.replace(status_path + ".tmp", status_path)

    # Clear dashboard TTL cache if imported in same process
    try:
        from core import dashboard
        dashboard.cache_clear()
    except Exception:
        pass

    print(f"[train_rl] done ({prev_meta['total_elapsed_sec']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
