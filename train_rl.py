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


def _slice_series(s, lo, hi):
    out = dict(s)
    n = len(s["probs"])
    for k in ("dates", "probs", "atr", "close", "taleb_hi", "next_ret", "cs_rank"):
        if k in s and s[k] is not None and len(s[k]) == n:
            out[k] = s[k][lo:hi]
    return out


def _connect_ro(db_path):
    """Open SQLite database strictly in read-only mode."""
    import sqlite3
    uri = Path(os.path.abspath(db_path)).as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _load_universal_daily_corpus():
    """Combine multi-year OOF session_split series (638 assets) + live prediction_log series (all 840+ assets)."""
    from core import rl_recommendations as rlr

    combined = {}
    # 1. Multi-year OOF history where available
    try:
        from rl_lab import eval_harness as eh

        oof_series = eh.get_cached_session_series()
        for asset, s in oof_series.items():
            s_copy = dict(s)
            s_copy["dates"] = [str(d)[:10] for d in s_copy["dates"]]
            combined[asset] = s_copy
    except Exception as exc:
        print(f"[train_rl] Note: OOF session cache unavailable ({exc}); using live journal.", flush=True)

    # 2. Live prediction_log across ALL 840+ assets (appends newer dates or adds non-OOF assets!)
    live_series, _ = rlr._load_live_daily_series(MARKET_DB, max_log_bars=400)
    for asset, ls in live_series.items():
        # Filter out the final bar if `actual_next_ret` is not yet realized (0.0 placeholder on last bar)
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
                combined[asset] = merged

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
    for asset, s in val_set.items():
        sides = sides_by_asset.get(asset)
        if sides is None or len(sides) == 0:
            continue
        rets = np.nan_to_num(np.asarray(s["next_ret"], dtype=float), nan=0.0)
        cap = vol_cap(rets)
        rets_c = np.clip(rets, -cap, cap)
        c, sl = (FOREX_COMMISSION, FOREX_SLIPPAGE) if s.get("is_forex") else (COMMISSION, SLIPPAGE)
        sim = simulate_positions(sides, rets_c, commission=c, slippage=sl)
        net = np.asarray(sim[3], dtype=float)
        rates.append(float(np.mean(net)) * 10000.0)
        all_pos.append(np.asarray(sides, dtype=float))
        all_ret.append(rets_c)
        for d, v in zip(s["dates"], net):
            by_date.setdefault(str(d)[:10], []).append(float(v))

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
    }


def _atomic_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def train_step_dpg(train_set, val_set):
    import torch

    from core import timing_dpg as dpg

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
        init_band=0.22,
        turn_penalty=0.15,
        epochs=24,
        batch_size=1536,
        lr=2.5e-3,
        seq_len=90,
        stride=40,
        patience=6,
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

    # Verify via pure-NumPy serve path (identical to WebUI serve path)
    np_pol = dpg.NumpyNoTradeBandPolicy.load(npz_dst)
    v_keys = list(val_set.keys())
    v_xs = [pre_va[k] for k in v_keys]
    v_lens = [len(x) for x in v_xs]
    X_pad = np.zeros((len(v_keys), max(v_lens), v_xs[0].shape[1]), dtype=np.float32)
    for i, x in enumerate(v_xs):
        X_pad[i, :v_lens[i]] = x
    pos_pad, _ = np_pol.forward_panel(X_pad, lengths=v_lens)
    sides_map = {v_keys[i]: np.round(pos_pad[i, :v_lens[i]]).astype(int) for i in range(len(v_keys))}
    metrics = _eval_daily_holdout(sides_map, val_set)
    metrics["device"] = fit_info["device"]
    metrics["epochs"] = fit_info["epochs_ran"]
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    if torch.cuda.is_available():
        del model
        torch.cuda.empty_cache()

    print(
        f"[train_rl]   DPG done in {metrics['elapsed_sec']}s: "
        f"val net={metrics['net_bp_per_bar']:+.2f} bp/bar, Sharpe={metrics['book_sharpe']:.2f}, IC={metrics['rank_ic']:+.4f}",
        flush=True,
    )
    return metrics


def train_step_iql(train_set, val_set):
    from core import timing_iql as iql
    from core import timing_policy as tp
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE

    t0 = time.time()
    print(f"[train_rl] step 2/3 — Training Universal Offline CatBoost DoubleIQL on {len(train_set)} assets...", flush=True)

    anchor_pol = None
    for p_name in ("timing_policy_session.json", "timing_policy.json"):
        p_full = os.path.join(ROOT, p_name)
        if os.path.exists(p_full):
            with open(p_full, encoding="utf-8") as fh:
                raw = json.load(fh)
            if "markets" in raw:
                anchor_pol = {mk: tp.RulesPolicy(v.get("params", v)) for mk, v in raw["markets"].items()}
                if "global_params" in raw:
                    anchor_pol["_default"] = tp.RulesPolicy(raw["global_params"])
            else:
                anchor_pol = tp.RulesPolicy(raw.get("params", raw))
            break
    if anchor_pol is None:
        anchor_pol = tp.RulesPolicy(dict(tp.BASELINE_PARAMS))

    rng = np.random.default_rng(42)
    batches = []
    for idx, s in enumerate(train_set.values()):
        costs = (FOREX_COMMISSION, FOREX_SLIPPAGE) if s.get("is_forex") else (COMMISSION, SLIPPAGE)
        b_anc = iql.rollout_iql(s, anchor_pol, rng, epsilon=0.0, costs=costs)
        b_anc["half"] = idx % 2
        batches.append(b_anc)
        b_exp = iql.rollout_iql(s, anchor_pol, rng, epsilon=0.25, costs=costs)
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
    best_delta = 0.0005
    best_score = -1e18
    best_metrics = None
    for delta in (0.0, 0.0003, 0.0005, 0.0010):
        pol = iql.IqlPolicy(q_model, anchor=anchor_pol, margin_delta=delta)
        res = pol.apply_many(val_set, pre_feats=pre_va)
        sides_map = {a: res[a][0] for a in val_set}
        m = _eval_daily_holdout(sides_map, val_set)
        if m["net_bp_per_bar"] > best_score:
            best_score = m["net_bp_per_bar"]
            best_delta = delta
            best_metrics = m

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
        f"val net={best_metrics['net_bp_per_bar']:+.2f} bp/bar, Sharpe={best_metrics['book_sharpe']:.2f}, delta={best_metrics['margin_delta_bp']} bp",
        flush=True,
    )
    return best_metrics


def train_step_intraday(combined_daily):
    from core import intraday_exec_rl as ier

    t0 = time.time()
    print("[train_rl] step 3/3 — Training Universal Intraday 1H Optimal Stopping FQI across all assets...", flush=True)

    with closing(_connect_ro(INTRADAY_DB)) as con:
        tz_map = dict(con.execute("SELECT asset, tz FROM asset_tz").fetchall())
        max_ts_row = con.execute("SELECT MAX(ts) FROM bars_1h").fetchone()
        intraday_max_ts = max_ts_row[0] if max_ts_row else None

    target_assets = [a for a in combined_daily if a in tz_map]

    def _extract_one(asset):
        s = combined_daily[asset]
        with closing(_connect_ro(INTRADAY_DB)) as con_w:
            # Recent ~2.5 years of hourly bars (~4,500 bars max) gives fast & fresh regime coverage across all assets
            rows = con_w.execute(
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
    with ThreadPoolExecutor(max_workers=12) as pool:
        for eps in pool.map(_extract_one, target_assets):
            if eps:
                all_episodes.extend(eps)

    all_episodes.sort(key=lambda e: e["session"])
    n_ep = len(all_episodes)
    if n_ep < 100:
        raise RuntimeError(f"Insufficient intraday episodes extracted ({n_ep})")

    cut = int(n_ep * 0.80)
    tr_eps = all_episodes[:cut]
    va_eps = all_episodes[cut:]

    used_dev = "cuda"
    try:
        gpu_st = dict(ier.CB_STAGE_PARAMS, task_type="GPU", gpu_ram_part=0.5)
        gpu_fn = dict(ier.CB_FINAL_PARAMS, task_type="GPU", gpu_ram_part=0.5)
        fqi_model = ier.fit_backward_stopping_fqi(
            tr_eps, stage_params=gpu_st, final_params=gpu_fn, log=None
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
    for thr in (0.0, 0.02, 0.05, 0.08):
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

    if args.algo in ("all", "dpg"):
        prev_meta["dpg"] = train_step_dpg(train_set, val_set)
    elif "dpg" not in prev_meta and os.path.exists(os.path.join(RL_MODEL_DIR, "dpg_universal.npz")):
        from core import timing_dpg as dpg
        np_pol = dpg.NumpyNoTradeBandPolicy.load(os.path.join(RL_MODEL_DIR, "dpg_universal.npz"))
        v_keys = list(val_set.keys())
        v_xs = [dpg.extract_dpg_features(val_set[k]) for k in v_keys]
        v_lens = [len(x) for x in v_xs]
        X_pad = np.zeros((len(v_keys), max(v_lens), v_xs[0].shape[1]), dtype=np.float32)
        for i, x in enumerate(v_xs):
            X_pad[i, :v_lens[i]] = x
        pos_pad, _ = np_pol.forward_panel(X_pad, lengths=v_lens)
        sides_map = {v_keys[i]: np.round(pos_pad[i, :v_lens[i]]).astype(int) for i in range(len(v_keys))}
        m_dpg = _eval_daily_holdout(sides_map, val_set)
        m_dpg["device"] = "cuda"
        prev_meta["dpg"] = m_dpg
    if args.algo in ("all", "iql"):
        prev_meta["iql"] = train_step_iql(train_set, val_set)
    if args.algo in ("all", "intraday"):
        prev_meta["intraday"] = train_step_intraday(combined_daily)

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
