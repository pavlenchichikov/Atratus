"""Advanced GPU-accelerated walk-forward & LLM research lab for session_split.

Evaluates candidate feature-group combinations, LightGBM/CatBoost hyperparameters,
and tree-vs-net blend weights (W_TREE) across expanding time-series OOS folds.
Computes daily cross-sectional Rank IC, ICIR, top-vs-bottom decile spread (bps),
annualized Long-Short Sharpe, hit rate, paired t-test, and Benjamini-Hochberg
FDR-adjusted q-values across all trials.

Supports:
  - GPU acceleration (--gpu / auto-detected CUDA) for CatBoost & PyTorch nets
  - LLM hypothesis proposer (--proposer llm or GTRADE_AR_PROPOSER=llm) using
    the repository's core.llm_proposer providers (anthropic, openai, ollama)
  - Strict adopt / revert lifecycle via models/session_split/research_config.json

Usage:
  python session_research.py                  # show active config & last A/B report
  python session_research.py search           # auto search (evolutionary + grid)
  python session_research.py search --proposer llm --gpu
  python session_research.py ab               # A/B holdout check on saved candidate
  python session_research.py adopt            # promote winning candidate to production
  python session_research.py revert           # roll back to previous config
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core import session_split as ss

CONFIG_PATH = os.path.join(ss.MODEL_DIR, "research_config.json")
PREV_CONFIG_PATH = os.path.join(ss.MODEL_DIR, "research_config.prev.json")
CANDIDATE_PATH = os.path.join(ss.MODEL_DIR, "research_candidate.json")
HISTORY_PATH = os.path.join(ss.MODEL_DIR, "research_history.jsonl")

FEATURE_GROUPS = {
    "RANGE": ss.RANGE,
    "PERSIST": ss.PERSIST,
    "VOLUME": ss.VOLUME,
    "MOMENTS": ss.MOMENTS,
    "LAGS": ss.LAGS,
    "MICRO": ss.MICRO,
    "IDIO": ss.IDIO,
    "HOURLY": ss.HOURLY,
    "COT": ss.COT,
}

DEFAULT_LGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 2000,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
}


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def _append_history(record):
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _baseline_groups(market, target):
    active = load_json(CONFIG_PATH) or {}
    key = f"{market}:{target}"
    overrides = (active.get("extra_groups") or {}).get(key)
    if overrides is not None:
        return list(overrides)
    cols = list(ss.EXTRA.get((market, target), []))
    return [g for g, gcols in FEATURE_GROUPS.items() if any(c in cols for c in gcols)]


def _available_groups(market):
    return [
        g for g in FEATURE_GROUPS
        if (g != "COT" or market == "COMMOD") and (g != "HOURLY" or market == "RUS")
    ]


def _groups_to_cols(groups):
    cols, seen = [], set()
    for g in groups:
        for c in FEATURE_GROUPS.get(g, ()):
            if c not in seen:
                seen.add(c)
                cols.append(c)
    return cols


def _build_col_indices(market, groups):
    all_cols = ss.columns(market)
    keep = set(ss.FEATS) | set(_groups_to_cols(groups))
    return [i for i, name in enumerate(all_cols) if name in keep]


def _daily_metrics(dates, y_ret, preds):
    """Compute daily cross-sectional Rank IC, ICIR, decile spread (bps), Sharpe, and hit rate."""
    df = pd.DataFrame({"date": dates, "y": y_ret, "p": preds})
    ics, spreads, hits = [], [], []
    for _, grp in df.groupby("date", sort=True):
        if len(grp) < 10:
            continue
        p = grp["p"].to_numpy()
        y = grp["y"].to_numpy()
        if np.std(p) < 1e-12 or np.std(y) < 1e-12:
            continue
        ic = float(pd.Series(p).corr(pd.Series(y), method="spearman"))
        if not np.isnan(ic):
            ics.append(ic)
        q = pd.Series(p).rank(pct=True).to_numpy()
        top_m = q > 0.90
        bot_m = q <= 0.10
        if top_m.any() and bot_m.any():
            spreads.append(float((y[top_m].mean() - y[bot_m].mean()) * 10000.0))
        hits.append(float(((p > 0.5) == (y > 0)).mean()))
    if not ics:
        return {
            "ic": 0.0, "icir": 0.0, "spread_bp": 0.0, "sharpe": 0.0,
            "hit": 0.5, "days": 0, "daily_ic": np.array([]), "daily_spread": np.array([]),
        }
    arr_ic = np.asarray(ics, dtype=np.float64)
    arr_sp = np.asarray(spreads, dtype=np.float64) if spreads else np.array([0.0])
    ic_std = float(np.std(arr_ic, ddof=1)) if len(arr_ic) > 1 else 0.0
    sp_std = float(np.std(arr_sp, ddof=1)) if len(arr_sp) > 1 else 0.0
    icir = float(arr_ic.mean() / ic_std) if ic_std > 1e-12 else 0.0
    sharpe = float(math.sqrt(252.0) * arr_sp.mean() / sp_std) if sp_std > 1e-12 else 0.0
    return {
        "ic": float(arr_ic.mean()),
        "icir": icir,
        "spread_bp": float(arr_sp.mean()),
        "sharpe": sharpe,
        "hit": float(np.mean(hits)) if hits else 0.5,
        "days": len(ics),
        "daily_ic": arr_ic,
        "daily_spread": arr_sp,
    }


def _paired_ttest(base_arr, cand_arr):
    n = min(len(base_arr), len(cand_arr))
    if n < 20:
        return 0.0, 1.0
    diff = cand_arr[:n] - base_arr[:n]
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0, 1.0
    t_stat = float(np.mean(diff) / (sd / math.sqrt(n)))
    p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return t_stat, p_val


def _bh_fdr(p_values):
    """Benjamini-Hochberg adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q_vals = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(running, p_values[idx] * m / rank)
        running = val
        q_vals[idx] = min(1.0, val)
    return q_vals


def _fit_predict_fold(X_lgb_tr, y_tr, X_lgb_va, X_net_tr, S_tr, X_net_va, S_va, y_va,
                      lgb_params, use_gpu, with_nets):
    import lightgbm as lgb

    params = dict(DEFAULT_LGB_PARAMS)
    params.update(lgb_params or {})
    lgb_model = lgb.LGBMClassifier(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=min(int(params["min_child_samples"]), max(20, len(y_tr) // 40)),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        verbose=-1,
        random_state=42,
        n_jobs=max(1, ss.hr.CORES - 1),
    )
    lgb_model.fit(X_lgb_tr, y_tr)
    p_tree = lgb_model.predict_proba(X_lgb_va)[:, 1]

    if use_gpu:
        try:
            from catboost import CatBoostClassifier
            cb = CatBoostClassifier(
                iterations=500, learning_rate=0.04, depth=6,
                task_type="GPU", verbose=0, random_seed=4,
            )
            cb.fit(X_lgb_tr, y_tr)
            p_cb = cb.predict_proba(X_lgb_va)[:, 1]
            p_tree = 0.5 * (p_tree + p_cb)
        except Exception:
            pass

    if not with_nets or X_net_tr is None:
        return p_tree, None

    try:
        net = ss.hr._fit_net("gru", X_net_tr, S_tr, y_tr.astype(np.float32),
                             X_net_va, S_va, y_va.astype(np.float32), 0)
        p_net = ss.hr._pred_net(net.eval(), X_net_va, S_va)
        return p_tree, p_net
    except Exception:
        return p_tree, None


def _eval_variant(F, X, S, Y, dates, market, target, groups, lgb_params,
                  holdout_days=365, folds=2, use_gpu=False, with_nets=False, w_tree=None):
    """Expanding walk-forward evaluation across `folds` contiguous OOS windows."""
    k = ss.TARGETS.index(target)
    ok = ~np.isnan(Y[:, k]) & (Y[:, k] != 0)
    y_ret = Y[:, k]
    y_bin = (y_ret > 0).astype(int)

    col_idx = _build_col_indices(market, groups)
    X_lgb, _ = ss._tree_inputs(F[:, col_idx], market)
    max_dt = dates.max()

    oos_dates, oos_y, oos_ptree, oos_pnet = [], [], [], []
    for f_idx in range(folds, 0, -1):
        va_end = max_dt - pd.Timedelta(days=(f_idx - 1) * holdout_days)
        va_start = max_dt - pd.Timedelta(days=f_idx * holdout_days)
        tr_mask = ok & (dates < va_start)
        va_mask = ok & (dates >= va_start) & (dates <= va_end if f_idx == 1 else dates < va_end)
        if tr_mask.sum() < 500 or va_mask.sum() < 200:
            continue
        pt, pn = _fit_predict_fold(
            X_lgb[tr_mask], y_bin[tr_mask], X_lgb[va_mask],
            X[tr_mask] if with_nets else None, S[tr_mask] if with_nets else None,
            X[va_mask] if with_nets else None, S[va_mask] if with_nets else None,
            y_bin[va_mask],
            lgb_params, use_gpu, with_nets,
        )
        oos_dates.append(dates[va_mask])
        oos_y.append(y_ret[va_mask])
        oos_ptree.append(pt)
        if pn is not None:
            oos_pnet.append(pn)

    if not oos_dates:
        return None
    all_dates = pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in oos_dates]))
    all_y = np.concatenate(oos_y)
    all_ptree = np.concatenate(oos_ptree)

    best_w = float(w_tree if w_tree is not None else ss.W_TREE)
    if with_nets and len(oos_pnet) == len(oos_ptree):
        all_pnet = np.concatenate(oos_pnet)
        if w_tree is None:
            best_m = None
            for w in (0.55, 0.65, 0.75, 0.85, 0.90):
                m = _daily_metrics(all_dates, all_y, w * all_ptree + (1.0 - w) * all_pnet)
                if best_m is None or m["icir"] > best_m["icir"]:
                    best_m, best_w = m, w
            best_m["w_tree"] = best_w
            return best_m
        preds = best_w * all_ptree + (1.0 - best_w) * all_pnet
    else:
        preds = all_ptree

    res = _daily_metrics(all_dates, all_y, preds)
    res["w_tree"] = best_w
    return res


def _call_llm_proposer(prompt):
    from core import llm_proposer as lp

    provider = (os.getenv("GTRADE_AR_LLM") or "anthropic").strip().lower()
    if provider == "anthropic":
        return lp._call_anthropic(prompt, temperature=0.3, max_tokens=900)
    if provider == "openai":
        return lp._call_openai(prompt, temperature=0.3, max_tokens=900)
    if provider == "ollama":
        return lp._call_ollama(prompt, temperature=0.3, max_tokens=900)
    raise ValueError(f"Unsupported GTRADE_AR_LLM provider: {provider}")


def _llm_variants(market, target, base_groups, base_params, base_m, avail, trials):
    prompt = (
        f"You are a quantitative researcher optimizing cross-sectional ranking for market={market}, target={target}.\n"
        f"Current feature groups: {base_groups}\n"
        f"Available feature groups: {avail}\n"
        f"Current LightGBM params: {json.dumps(base_params)}\n"
        f"Baseline OOS metrics ({base_m['days']}d): IC={base_m['ic']:.4f}, ICIR={base_m['icir']:.3f}, "
        f"Spread={base_m['spread_bp']:+.1f}bp, Sharpe={base_m['sharpe']:.2f}, Hit={base_m['hit']:.1%}\n"
        f"Propose up to {trials} distinct candidate configs as a STRICT JSON list of objects:\n"
        f'[{{"label": "short_name", "groups": [...], "lgb_params": {{"num_leaves": 31, "min_child_samples": 2000, '
        f'"learning_rate": 0.03, "n_estimators": 400, "colsample_bytree": 0.7, "subsample": 0.7}}}}]\n'
        "Use ONLY valid group names from Available feature groups. Return JSON only, no prose."
    )
    raw = _call_llm_proposer(prompt)
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    parsed = json.loads(m.group(0))
    out = []
    avail_set = set(avail)
    for idx, item in enumerate(parsed[:trials], 1):
        if not isinstance(item, dict):
            continue
        g = [x for x in (item.get("groups") or base_groups) if x in avail_set]
        if not g:
            g = list(base_groups)
        p = dict(base_params)
        lp_in = item.get("lgb_params") or {}
        if "num_leaves" in lp_in:
            p["num_leaves"] = max(7, min(127, int(lp_in["num_leaves"])))
        if "min_child_samples" in lp_in:
            p["min_child_samples"] = max(100, min(10000, int(lp_in["min_child_samples"])))
        if "learning_rate" in lp_in:
            p["learning_rate"] = max(0.005, min(0.15, float(lp_in["learning_rate"])))
        if "n_estimators" in lp_in:
            p["n_estimators"] = max(100, min(1200, int(lp_in["n_estimators"])))
        if "colsample_bytree" in lp_in:
            p["colsample_bytree"] = max(0.3, min(1.0, float(lp_in["colsample_bytree"])))
        if "subsample" in lp_in:
            p["subsample"] = max(0.4, min(1.0, float(lp_in["subsample"])))
        lbl = str(item.get("label") or f"llm_{idx}")[:18]
        out.append((g, p, lbl))
    return out


def _auto_variants(market, base_groups, base_params, avail, trials, seed):
    rng = random.Random(seed)
    variants = []
    for g in avail:
        if g in base_groups and len(base_groups) > 1:
            variants.append(([x for x in base_groups if x != g], dict(base_params), f"drop:{g}"))
        elif g not in base_groups:
            variants.append((base_groups + [g], dict(base_params), f"add:{g}"))
    param_grid = [
        {"num_leaves": 15, "min_child_samples": 3000, "learning_rate": 0.02, "n_estimators": 500},
        {"num_leaves": 63, "min_child_samples": 1500, "learning_rate": 0.03, "n_estimators": 350},
        {"colsample_bytree": 0.5, "subsample": 0.8},
        {"colsample_bytree": 0.85, "learning_rate": 0.025, "n_estimators": 450},
    ]
    for idx, pg in enumerate(param_grid, 1):
        p = dict(base_params)
        p.update(pg)
        variants.append((list(base_groups), p, f"lgb_tune_{idx}"))
    rng.shuffle(variants)
    return variants[:max(1, trials)]


def cmd_status():
    active = load_json(CONFIG_PATH)
    cand = load_json(CANDIDATE_PATH)
    print("=" * 72)
    print("  SESSION RESEARCH LAB (CROSS-SECTIONAL WALK-FORWARD A/B)")
    print("=" * 72)
    print(f"  CUDA GPU      : {'AVAILABLE' if _cuda_available() else 'CPU mode'}")
    print(f"  LLM Proposer  : {os.getenv('GTRADE_AR_LLM', 'anthropic')} "
          f"(mode={os.getenv('GTRADE_AR_PROPOSER', 'auto')})")
    if active:
        print(f"  Active config : {CONFIG_PATH} (adopted {active.get('adopted_at', '-')})")
        print(f"  W_TREE        : {active.get('w_tree', ss.W_TREE)}")
        print(f"  Overrides     : {len(active.get('extra_groups') or {})} target(s), "
              f"{len(active.get('lgb_params') or {})} param set(s)")
    else:
        print(f"  Active config : built-in defaults (W_TREE={ss.W_TREE})")
    print()
    if cand:
        print(f"  Pending cand. : {CANDIDATE_PATH} ({cand.get('created_at', '-')})")
        for r in cand.get("results", []):
            print(f"    - {r['market']}:{r['target']} [{r['label']}] "
                  f"IC {r['base_ic']:.4f}->{r['cand_ic']:.4f} | "
                  f"ICIR {r.get('base_icir', 0):.2f}->{r.get('cand_icir', 0):.2f} | "
                  f"Sharpe {r.get('base_sharpe', 0):.2f}->{r.get('cand_sharpe', 0):.2f} | "
                  f"q={r.get('q_value', r['p_value']):.4f} ({r['verdict']})")
    else:
        print("  Pending cand. : none (run `python session_research.py search`)")
    print("=" * 72)


def cmd_search(markets, target, trials, holdout_days, folds, seed, proposer, use_gpu, with_nets):
    active = load_json(CONFIG_PATH) or {}
    gpu_active = bool(use_gpu and _cuda_available())
    if use_gpu and not gpu_active:
        print("[research] CUDA not available; falling back to CPU.")

    results = []
    cand_groups = dict(active.get("extra_groups") or {})
    cand_params = dict(active.get("lgb_params") or {})
    cand_w_tree = float(active.get("w_tree", ss.W_TREE))

    for market in markets:
        t_use = target if target in ss.parts(market) else ss.parts(market)[0]
        print(f"\n[search] {market} ({t_use}) | folds={folds}x{holdout_days}d | "
              f"trials={trials} | proposer={proposer} | gpu={gpu_active}")
        F, X, Y, _, _, dates, _ = ss.training_set(ss.DB_PATH, market, log=print)
        S, _ = ss.hr.scalars(X) if with_nets else (None, None)

        key = f"{market}:{t_use}"
        base_groups = _baseline_groups(market, t_use)
        base_params = dict(DEFAULT_LGB_PARAMS)
        base_params.update((active.get("lgb_params") or {}).get(key) or {})
        avail = _available_groups(market)

        base_m = _eval_variant(F, X, S, Y, dates, market, t_use, base_groups, base_params,
                               holdout_days, folds, gpu_active, with_nets, cand_w_tree)
        if not base_m:
            print(f"  [skip] insufficient data for {market}:{t_use}")
            continue
        print(f"  Baseline : IC={base_m['ic']:.4f} | ICIR={base_m['icir']:.2f} | "
              f"Spread={base_m['spread_bp']:+.1f}bp | Sharpe={base_m['sharpe']:.2f} | "
              f"Hit={base_m['hit']:.1%} ({base_m['days']}d)")

        variants = []
        if proposer in ("llm", "hybrid"):
            try:
                variants = _llm_variants(market, t_use, base_groups, base_params, base_m, avail, trials)
                print(f"  [llm] proposed {len(variants)} candidate(s)")
            except Exception as exc:
                print(f"  [llm] fallback to auto proposer: {exc}")
        if not variants:
            variants = _auto_variants(market, base_groups, base_params, avail, trials, seed)

        evaluated = []
        for g_var, p_var, label in variants:
            m = _eval_variant(F, X, S, Y, dates, market, t_use, g_var, p_var,
                              holdout_days, folds, gpu_active, with_nets, None if with_nets else cand_w_tree)
            if not m:
                continue
            t_stat, p_val = _paired_ttest(base_m["daily_ic"], m["daily_ic"])
            evaluated.append((g_var, p_var, label, m, t_stat, p_val))

        q_vals = _bh_fdr([e[5] for e in evaluated])
        best = None
        for (g_var, p_var, label, m, t_stat, p_val), q_val in zip(evaluated, q_vals):
            d_ic = m["ic"] - base_m["ic"]
            print(f"    {label:<18} IC={m['ic']:.4f} ({d_ic:+.4f}) | ICIR={m['icir']:.2f} | "
                  f"Sharpe={m['sharpe']:.2f} | Spread={m['spread_bp']:+.1f}bp | "
                  f"p={p_val:.4f} q={q_val:.4f}")
            _append_history({
                "ts": datetime.now().isoformat(timespec="seconds"),
                "market": market, "target": t_use, "label": label,
                "ic": round(m["ic"], 5), "icir": round(m["icir"], 3),
                "sharpe": round(m["sharpe"], 3), "spread_bp": round(m["spread_bp"], 2),
                "p_value": round(p_val, 5), "q_value": round(q_val, 5),
            })
            if d_ic > 0 and (best is None or m["icir"] > best["metrics"]["icir"]):
                best = {
                    "market": market, "target": t_use, "label": label,
                    "groups": g_var, "params": p_var, "metrics": m,
                    "t_stat": t_stat, "p_value": p_val, "q_value": q_val,
                }

        if (best and best["q_value"] < 0.05
                and best["metrics"]["icir"] > base_m["icir"]
                and best["metrics"]["sharpe"] >= base_m["sharpe"]):
            verdict = "ADOPT_READY"
            cand_groups[key] = best["groups"]
            cand_params[key] = best["params"]
            if with_nets:
                cand_w_tree = best["metrics"]["w_tree"]
        else:
            verdict = "KEEP_BASE"

        if best:
            results.append({
                "market": market, "target": t_use, "label": best["label"],
                "base_ic": round(base_m["ic"], 5), "cand_ic": round(best["metrics"]["ic"], 5),
                "base_icir": round(base_m["icir"], 3), "cand_icir": round(best["metrics"]["icir"], 3),
                "base_sharpe": round(base_m["sharpe"], 3), "cand_sharpe": round(best["metrics"]["sharpe"], 3),
                "base_spread_bp": round(base_m["spread_bp"], 2), "cand_spread_bp": round(best["metrics"]["spread_bp"], 2),
                "base_hit": round(base_m["hit"], 4), "cand_hit": round(best["metrics"]["hit"], 4),
                "t_stat": round(best["t_stat"], 3), "p_value": round(best["p_value"], 5),
                "q_value": round(best["q_value"], 5), "verdict": verdict,
            })

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "holdout_days": holdout_days,
        "folds": folds,
        "w_tree": cand_w_tree,
        "extra_groups": cand_groups,
        "lgb_params": cand_params,
        "results": results,
    }
    save_json(CANDIDATE_PATH, payload)
    print(f"\n[search] saved candidate report to {CANDIDATE_PATH}")


def cmd_ab(holdout_days, folds, use_gpu, with_nets):
    cand = load_json(CANDIDATE_PATH)
    if not cand:
        print("No candidate found. Run `python session_research.py search` first.")
        return
    active = load_json(CONFIG_PATH) or {}
    gpu_active = bool(use_gpu and _cuda_available())
    print("=" * 72)
    print("  SESSION RESEARCH A/B VERIFICATION")
    print("=" * 72)
    for r in cand.get("results", []):
        market, target = r["market"], r["target"]
        key = f"{market}:{target}"
        F, X, Y, _, _, dates, _ = ss.training_set(ss.DB_PATH, market, log=print)
        S, _ = ss.hr.scalars(X) if with_nets else (None, None)
        base_g = _baseline_groups(market, target)
        base_p = dict(DEFAULT_LGB_PARAMS)
        base_p.update((active.get("lgb_params") or {}).get(key) or {})
        cand_g = (cand.get("extra_groups") or {}).get(key, base_g)
        cand_p = (cand.get("lgb_params") or {}).get(key, base_p)

        bm = _eval_variant(F, X, S, Y, dates, market, target, base_g, base_p,
                           holdout_days, folds, gpu_active, with_nets, active.get("w_tree", ss.W_TREE))
        cm = _eval_variant(F, X, S, Y, dates, market, target, cand_g, cand_p,
                           holdout_days, folds, gpu_active, with_nets, cand.get("w_tree", ss.W_TREE))
        if not bm or not cm:
            continue
        t_stat, p_val = _paired_ttest(bm["daily_ic"], cm["daily_ic"])
        print(f"  {key} | Base IC={bm['ic']:.4f} (ICIR={bm['icir']:.2f}, Sharpe={bm['sharpe']:.2f}) "
              f"vs Cand IC={cm['ic']:.4f} (ICIR={cm['icir']:.2f}, Sharpe={cm['sharpe']:.2f}) "
              f"| t={t_stat:.2f}, p={p_val:.4f}")


def cmd_adopt():
    cand = load_json(CANDIDATE_PATH)
    if not cand:
        print("No candidate found. Run `python session_research.py search` first.")
        return
    if os.path.exists(CONFIG_PATH):
        shutil.copy2(CONFIG_PATH, PREV_CONFIG_PATH)
    adopted = {
        "adopted_at": datetime.now().isoformat(timespec="seconds"),
        "w_tree": cand.get("w_tree", ss.W_TREE),
        "extra_groups": cand.get("extra_groups") or {},
        "lgb_params": cand.get("lgb_params") or {},
        "results": cand.get("results") or [],
    }
    save_json(CONFIG_PATH, adopted)
    print(f"[adopt] promoted candidate config to {CONFIG_PATH}")
    print("  Run `python -m core.session_split --train` when ready to retrain models.")


def cmd_revert():
    if os.path.exists(PREV_CONFIG_PATH):
        shutil.copy2(PREV_CONFIG_PATH, CONFIG_PATH)
        print(f"[revert] restored previous config from {PREV_CONFIG_PATH}")
    elif os.path.exists(CONFIG_PATH):
        os.remove(CONFIG_PATH)
        print("[revert] removed research_config.json; reverted to built-in defaults.")
    else:
        print("[revert] already on built-in defaults.")


def main():
    ap = argparse.ArgumentParser(description="Advanced cross-sectional research & A/B lab for session_split")
    ap.add_argument("action", nargs="?", default="status",
                    choices=["status", "search", "ab", "adopt", "revert"])
    ap.add_argument("--market", default="RUS",
                    help="market name (RUS, US, EU, CRYPTO, COMMOD, FOREX) or ALL")
    ap.add_argument("--target", default="day", choices=["day", "overnight", "intraday"])
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--holdout", type=int, default=365)
    ap.add_argument("--folds", type=int, default=2, help="expanding walk-forward OOS folds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--proposer", default=os.getenv("GTRADE_AR_PROPOSER", "auto"),
                    choices=["auto", "llm", "hybrid"])
    ap.add_argument("--gpu", action="store_true", help="enable GPU acceleration for CatBoost / nets")
    ap.add_argument("--with-nets", action="store_true", help="also train GRU head & tune W_TREE")
    args = ap.parse_args()

    if args.action == "status":
        cmd_status()
    elif args.action == "search":
        mkts = list(ss.MARKETS) if args.market.upper() == "ALL" else [args.market.upper()]
        cmd_search(mkts, args.target, args.trials, args.holdout, args.folds,
                   args.seed, args.proposer, args.gpu, args.with_nets)
    elif args.action == "ab":
        cmd_ab(args.holdout, args.folds, args.gpu, args.with_nets)
    elif args.action == "adopt":
        cmd_adopt()
    elif args.action == "revert":
        cmd_revert()


if __name__ == "__main__":
    main()
