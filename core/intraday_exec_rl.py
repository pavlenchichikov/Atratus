"""Algorithm 3: Finite-Horizon Backward-Induction FQI for Intraday Execution.

Solves the optimal stopping execution problem inside a trading session
(`h = 0, 1, ..., H_d - 1` hourly bars from `intraday.db`) once a daily signal
(`session_split` OOF probability from the PREVIOUS session's close `d - 1`)
has already decided order direction `q in {+1 (BUY), -1 (SELL)}`.

Key structural advantages over intraday direction RL:
1. Fixed 1-leg commission: Because the order must fill by session close
   (`h = H_d - 1`), transaction cost is paid once regardless of stopping time,
   so any execution price improvement vs bar 0 (`-q * (p_h / p_0 - 1)`) is pure
   implementation alpha.
2. Finite-Horizon Snell Envelope (Longstaff-Schwartz + Asset Cross-Fitting):
   Instead of infinite-horizon bootstrapping (`max Q`), continuation values are
   computed by exact backward induction from `h = H_d - 1` down to `h = 0`.
   Disjoint asset halves cross-predict stopping decisions at `h + 1 .. H_d - 1`
   so continuation targets `y_{d, h}` suffer zero in-sample max-bias.
3. Strictly Causal Features: Uses `core.intraday_features.build_frame` (verified
   causal; `lab_sess_close` is never read) signed by order side `q`, normalized
   by causal hourly volatility `f_sigma_h`.

Opt-in only (`GTRADE_INTRADAY_EXEC_RL=1`); changes zero existing behavior by default.
"""
import os
import time

import numpy as np
import pandas as pd

from core import timing_fqi as fq
from core.intraday import session_zone, sessionize
from core.intraday_features import build_frame

EXEC_FEATURE_NAMES = (
    "bar_is_zero",
    "f_pos",
    "rem_frac",
    "bars_left_est",
    "q_r1",
    "q_r3",
    "q_r6",
    "q_r_open",
    "q_gap",
    "q_loc",
    "q_prev_ret",
    "q_trend5",
    "q_d_prev_ext",
    "f_rv6",
    "f_bar_range",
    "f_path_eff",
    "f_vol_rel",
    "f_dow",
    "sig_strength",
    "q_sign",
    "macro_stress_c",
    "liq_credit_c",
    "flow_crowd_c",
    "event_risk_f",
)

CB_STAGE_PARAMS = {
    "iterations": 160,
    "depth": 5,
    "learning_rate": 0.05,
    "l2_leaf_reg": 10.0,
    "loss_function": "RMSE",
    "verbose": 0,
    "allow_writing_files": False,
}

CB_FINAL_PARAMS = {
    "iterations": 320,
    "depth": 6,
    "learning_rate": 0.04,
    "l2_leaf_reg": 10.0,
    "loss_function": "RMSE",
    "verbose": 0,
    "allow_writing_files": False,
}


def intraday_exec_rl_enabled():
    return (os.getenv("GTRADE_INTRADAY_EXEC_RL") or "").strip().lower() in ("1", "true", "yes", "on")


def _safe(arr, default=0.0):
    a = np.asarray(arr, dtype=float)
    return np.where(np.isfinite(a), a, default)


def build_session_State_matrix(df_sess, q, sig_strength, ctx=None):
    """Build `(H, 24)` causal feature matrix for one session's hourly bars and order `q in {-1, +1}`."""
    q = float(q)
    bar_idx = _safe(df_sess["bar_idx"], 0.0)
    f_pos = np.clip(_safe(df_sess["f_pos"], 0.5), 0.0, 2.0)
    len_med = np.maximum(_safe(df_sess["len_med"], 7.0), 3.0)
    rem_frac = np.clip(1.0 - f_pos, 0.0, 1.0)
    bars_left_est = np.clip(len_med - 1.0 - bar_idx, 0.0, 24.0)

    f_loc = _safe(df_sess["f_loc"], 0.5)
    q_loc = f_loc if q > 0 else (1.0 - f_loc)
    # Distance to previous session high (for buy) or low (for sell)
    d_hi = _safe(df_sess["f_d_prev_hi"], 0.0)
    d_lo = _safe(df_sess["f_d_prev_lo"], 0.0)
    q_d_prev_ext = d_lo if q > 0 else (-d_hi)

    n_h = len(df_sess)
    c_dict = ctx or {}
    ms_v = float(np.clip(c_dict.get("macro_stress_c", 0.0), -1.0, 1.0))
    lq_v = float(np.clip(c_dict.get("liq_credit_c", 0.0), -1.0, 1.0))
    fl_v = float(np.clip(c_dict.get("flow_crowd_c", 0.0), -1.0, 1.0))
    ev_v = float(np.clip(c_dict.get("event_risk_f", 0.0), 0.0, 1.0))

    X = np.column_stack([
        (bar_idx == 0).astype(float),
        f_pos,
        rem_frac,
        bars_left_est / 10.0,
        np.clip(q * _safe(df_sess["f_r1"], 0.0), -6.0, 6.0),
        np.clip(q * _safe(df_sess["f_r3"], 0.0), -8.0, 8.0),
        np.clip(q * _safe(df_sess["f_r6"], 0.0), -10.0, 10.0),
        np.clip(q * _safe(df_sess["f_r_open"], 0.0), -10.0, 10.0),
        np.clip(q * _safe(df_sess["f_gap"], 0.0), -10.0, 10.0),
        q_loc,
        np.clip(q * _safe(df_sess["f_prev_ret"], 0.0), -6.0, 6.0),
        np.clip(q * _safe(df_sess["f_trend5"], 0.0), -6.0, 6.0),
        np.clip(q_d_prev_ext, -10.0, 10.0),
        np.clip(_safe(df_sess["f_rv6"], 1.0), 0.0, 5.0),
        np.clip(_safe(df_sess["f_bar_range"], 1.0), 0.0, 8.0),
        np.clip(_safe(df_sess["f_path_eff"], 0.5), 0.0, 1.0),
        np.clip(_safe(df_sess["f_vol_rel"], 1.0), 0.0, 8.0),
        _safe(df_sess["f_dow"], 2.0) / 4.0,
        np.full(n_h, float(sig_strength)),
        np.full(n_h, q),
        np.full(n_h, ms_v),
        np.full(n_h, lq_v),
        np.full(n_h, fl_v),
        np.full(n_h, ev_v),
    ])
    return X.astype(np.float32)


def extract_execution_episodes(
    asset,
    bars,
    tz_name,
    daily_dates,
    daily_probs,
    market="",
    entry_margin=0.03,
    min_session_bars=4,
    daily_orders=None,
):
    """Build strictly causal intraday execution episodes for one asset.

    Causality contract:
      - Daily signal `(date_prev, prob_prev)` (or `daily_orders` leg from Stage-A)
        is known at the close of `date_prev`.
      - It triggers an execution order `q = +1` (BUY) or `q = -1` (SELL) on the
        IMMEDIATELY FOLLOWING trading session `session_date > date_prev` (up to
        5 calendar days gap for weekends/holidays). Never uses same-day close!
    """
    if not bars or not tz_name:
        return []
    zone = session_zone(asset, tz_name)
    df = sessionize(bars, zone)
    if len(df) < 60:
        return []
    fr = build_frame(df)
    # Require sigma_h warm-up so normalization is finite and causal
    fr = fr[fr["f_sigma_h"].notna() & (fr["f_sigma_h"] > 1e-6)].copy()
    if fr.empty:
        return []

    payload = {
        "sig_date": pd.to_datetime(pd.Series(daily_dates)).dt.strftime("%Y-%m-%d"),
        "prob": np.asarray(daily_probs, dtype=float),
    }
    if daily_orders is not None:
        payload["order"] = np.asarray(daily_orders, dtype=float)
    sig_df = pd.DataFrame(payload).dropna(subset=["sig_date", "prob"]).sort_values("sig_date").drop_duplicates("sig_date")
    if sig_df.empty:
        return []

    sig_dates = sig_df["sig_date"].to_numpy()
    sig_probs = sig_df["prob"].to_numpy()
    sig_orders = sig_df["order"].to_numpy() if "order" in sig_df else None
    try:
        from core import macro_context as mc
        ctx_arrays = mc.get_store().features_for_dates(asset, market or "US", sig_dates)
    except Exception:
        ctx_arrays = None

    episodes = []
    for sess_date, grp in fr.groupby("session", sort=True):
        if len(grp) < min_session_bars:
            continue
        # Ensure bar_idx starts at 0 (no dropped early bars inside session)
        if int(grp["bar_idx"].iloc[0]) != 0 or len(grp) != int(grp["bar_idx"].iloc[-1]) + 1:
            continue

        # Strictly previous trading day's signal (`sig_date < sess_date`)
        pos_idx = int(np.searchsorted(sig_dates, sess_date, side="left")) - 1
        if pos_idx < 0:
            continue
        prev_date = sig_dates[pos_idx]
        gap_days = (pd.Timestamp(sess_date) - pd.Timestamp(prev_date)).days
        if gap_days < 1 or gap_days > 5:
            continue

        prob_prev = float(sig_probs[pos_idx])
        if sig_orders is not None:
            ord_val = float(sig_orders[pos_idx])
            if ord_val > 0.0:
                q = 1
            elif ord_val < 0.0:
                q = -1
            else:
                continue
        else:
            if prob_prev > 0.5 + entry_margin:
                q = 1
            elif prob_prev < 0.5 - entry_margin:
                q = -1
            else:
                continue

        closes = grp["close"].to_numpy(dtype=float)
        lows = grp["low"].to_numpy(dtype=float)
        highs = grp["high"].to_numpy(dtype=float)
        vols = grp["volume"].to_numpy(dtype=float)
        sigmas = grp["f_sigma_h"].to_numpy(dtype=float)
        if closes[0] <= 0 or np.any(~np.isfinite(closes)):
            continue
        # Skip corrupt split bars (>25% intraday jump)
        if np.max(np.abs(closes / closes[0] - 1.0)) > 0.25:
            continue

        sig_strength = abs(prob_prev - 0.5) * 2.0
        ctx = (
            {k: float(ctx_arrays[k][pos_idx]) for k in ctx_arrays}
            if ctx_arrays is not None
            else None
        )
        X = build_session_State_matrix(grp, q=q, sig_strength=sig_strength, ctx=ctx)
        episodes.append({
            "asset": asset,
            "market": market,
            "session": sess_date,
            "signal_date": prev_date,
            "q": int(q),
            "prob_prev": prob_prev,
            "X": X,
            "closes": closes,
            "highs": highs,
            "lows": lows,
            "volumes": vols,
            "sigma_h": sigmas,
            "n_bars": len(closes),
        })
    return episodes


def fit_backward_stopping_fqi(
    train_episodes,
    max_backward_steps=23,
    inner_threshold=0.0,
    seed=42,
    stage_params=None,
    final_params=None,
    use_gpu="auto",
    log=print,
):
    """Exact Finite-Horizon Backward Induction (Double Longstaff-Schwartz FQI)."""
    from catboost import CatBoostRegressor

    if not train_episodes:
        raise ValueError("fit_backward_stopping_fqi: empty train_episodes")

    t0 = time.time()
    gpu_flag = False
    if use_gpu == "auto":
        try:
            import torch
            gpu_flag = bool(torch.cuda.is_available()) and len(train_episodes) >= 3000
        except ImportError:
            gpu_flag = False
    elif use_gpu is True:
        gpu_flag = True

    sp = dict(CB_STAGE_PARAMS)
    sp["thread_count"] = -1  # Stage fits per bar step (~3k..20k rows) are fastest on 12 CPU threads (zero GPU init latency)
    if stage_params:
        sp.update(stage_params)

    fp = dict(CB_FINAL_PARAMS)
    if gpu_flag:
        fp["task_type"] = "GPU"  # Final pooled fit (200k..1.5M rows) flies on RTX 2050 GPU!
        fp["gpu_ram_part"] = 0.5
    else:
        fp["thread_count"] = -1
    if final_params:
        fp.update(final_params)

    uniq_assets = sorted({ep["asset"] for ep in train_episodes})
    asset_half = {a: (idx % 2) for idx, a in enumerate(uniq_assets)}
    double = len(uniq_assets) >= 2

    n_ep = len(train_episodes)
    # Current optimal downstream stopping index for each episode
    tau_next = np.array([ep["n_bars"] - 1 for ep in train_episodes], dtype=int)

    pooled_X = []
    pooled_y = []
    pooled_h = []

    max_len = max(ep["n_bars"] for ep in train_episodes)
    max_b = min(max_backward_steps, max_len - 1)

    for b in range(1, max_b + 1):
        ep_indices = []
        bar_indices = []
        Xb_list = []
        yb_list = []
        hb_list = []

        for idx, ep in enumerate(train_episodes):
            h = ep["n_bars"] - 1 - b
            if h < 0:
                continue
            stop_bar = int(tau_next[idx])
            c_now = float(ep["closes"][h])
            c_stop = float(ep["closes"][stop_bar])
            sig = max(float(ep["sigma_h"][h]), 1e-4)
            # Normalized continuation gain of waiting from `h` until `stop_bar`
            gain_sigma = float(np.clip(-ep["q"] * (c_stop / c_now - 1.0) / sig, -8.0, 8.0))

            ep_indices.append(idx)
            bar_indices.append(h)
            Xb_list.append(ep["X"][h])
            yb_list.append(gain_sigma)
            hb_list.append(asset_half[ep["asset"]])

        if len(ep_indices) < 40:
            # Too few very-long sessions at this step: keep tau_next unchanged or zero target
            for X_row, y_val, h_id in zip(Xb_list, yb_list, hb_list):
                pooled_X.append(X_row)
                pooled_y.append(y_val)
                pooled_h.append(h_id)
            continue

        Xb = np.asarray(Xb_list, dtype=np.float32)
        yb = np.asarray(yb_list, dtype=float)
        hb = np.asarray(hb_list, dtype=int)

        if double and np.sum(hb == 0) >= 20 and np.sum(hb == 1) >= 20:
            m0 = CatBoostRegressor(random_seed=seed + 10 * b, **sp)
            m1 = CatBoostRegressor(random_seed=seed + 10 * b + 1, **sp)
            m0.fit(Xb[hb == 0], yb[hb == 0])
            m1.fit(Xb[hb == 1], yb[hb == 1])
            w_oof = np.empty(len(yb), dtype=float)
            w_oof[hb == 0] = m1.predict(Xb[hb == 0])
            w_oof[hb == 1] = m0.predict(Xb[hb == 1])
        else:
            m_single = CatBoostRegressor(random_seed=seed + 10 * b, **sp)
            m_single.fit(Xb, yb)
            w_oof = m_single.predict(Xb)

        # Backward dynamic programming update: stop at `h` unless expected continuation > inner_threshold
        for j, idx in enumerate(ep_indices):
            if w_oof[j] <= inner_threshold:
                tau_next[idx] = bar_indices[j]

        pooled_X.append(Xb)
        pooled_y.append(yb)
        pooled_h.append(hb)

    X_all = np.vstack([x if x.ndim == 2 else x[None, :] for x in pooled_X])
    y_all = np.concatenate([np.atleast_1d(y) for y in pooled_y])
    h_all = np.concatenate([np.atleast_1d(h) for h in pooled_h])

    if double and np.sum(h_all == 0) >= 50 and np.sum(h_all == 1) >= 50:
        f0 = CatBoostRegressor(random_seed=seed + 900, **fp)
        f1 = CatBoostRegressor(random_seed=seed + 901, **fp)
        f0.fit(X_all[h_all == 0], y_all[h_all == 0])
        f1.fit(X_all[h_all == 1], y_all[h_all == 1])
        final_model = fq.DoubleQ(f0, f1)
    else:
        final_model = CatBoostRegressor(random_seed=seed + 900, **fp)
        final_model.fit(X_all, y_all)

    if log:
        log(f"[intraday_exec_rl] Fitted backward-induction FQI on {n_ep} episodes "
            f"({len(X_all)} decision bars, {len(uniq_assets)} assets) in {time.time() - t0:.1f}s")
    return final_model


def _slice_exec_X(model, X):
    """Slice trailing context columns if a legacy saved model expects fewer input features."""
    try:
        m = getattr(model, "a", None) or getattr(model, "q_a", None) or model
        fnames = getattr(m, "feature_names_", None)
        if fnames and X.shape[1] > len(fnames):
            return X[:, :len(fnames)]
    except Exception:
        pass
    return X


class IntradayStoppingPolicy:
    """Causal Optimal Stopping Execution Policy over session hourly bars.

    At each non-final bar `h = 0, ..., H_d - 2`:
      - Predict expected normalized continuation value `w = model.predict(X[h])`.
      - If `w <= wait_threshold`, execute immediately at `close[h]`.
      - Otherwise wait to bar `h + 1` (mandatory execution at final bar `H_d - 1`).
    """

    def __init__(self, model, wait_threshold=0.02):
        self.model = model
        self.wait_threshold = float(wait_threshold)

    def choose_bar(self, episode):
        n = episode["n_bars"]
        if n <= 1:
            return 0
        X_in = _slice_exec_X(self.model, episode["X"][:-1])
        preds = self.model.predict(X_in)
        for h, w in enumerate(preds):
            if float(w) <= self.wait_threshold:
                return h
        return n - 1

    def choose_bars_batch(self, episodes):
        """Fast batched inference across thousands of episodes in one C++ call."""
        if not episodes:
            return []
        slices = []
        non_trivial = []
        offset = 0
        chunks = []
        for idx, ep in enumerate(episodes):
            m = ep["n_bars"] - 1
            if m <= 0:
                slices.append((0, 0))
            else:
                chunks.append(ep["X"][:m])
                slices.append((offset, offset + m))
                offset += m
                non_trivial.append(idx)

        if not chunks:
            return [0 for _ in episodes]

        all_preds = self.model.predict(_slice_exec_X(self.model, np.vstack(chunks)))
        chosen = []
        for idx, ep in enumerate(episodes):
            lo, hi = slices[idx]
            if lo == hi:
                chosen.append(0)
                continue
            seg = all_preds[lo:hi]
            stops = np.where(seg <= self.wait_threshold)[0]
            chosen.append(int(stops[0]) if len(stops) else (ep["n_bars"] - 1))
        return chosen


def evaluate_execution_arm(episodes, chosen_bars=None, mode="policy", dip_k_sigma=0.5):
    """Evaluate execution shortfall improvement (in fractional return) vs immediate bar-0 fill.

    Modes:
      - `policy`: fill at `closes[chosen_bars[i]]`
      - `bar0`: immediate fill at `closes[0]` (0.0 improvement baseline)
      - `close`: fill at final bar `closes[-1]`
      - `twap`: equal-slice fill across all hourly closes `mean(closes)`
      - `static_limit`: causal bar-close trigger when price improves by `dip_k_sigma * sigma_h[0]`,
        else fill at final bar `closes[-1]` (strictly causal bar-close comparison, no intra-bar lookahead).
    """
    n = len(episodes)
    improvements = np.zeros(n, dtype=float)
    bar_fracs = np.zeros(n, dtype=float)
    by_date = {}
    by_asset = {}

    for i, ep in enumerate(episodes):
        c0 = float(ep["closes"][0])
        q = float(ep["q"])
        n_b = ep["n_bars"]

        if mode == "bar0":
            fill_px = c0
            h_star = 0
        elif mode == "close":
            fill_px = float(ep["closes"][-1])
            h_star = n_b - 1
        elif mode == "twap":
            fill_px = float(np.mean(ep["closes"]))
            h_star = (n_b - 1) * 0.5
        elif mode == "static_limit":
            sig0 = max(float(ep["sigma_h"][0]), 1e-4)
            target_imp = dip_k_sigma * sig0
            h_star = n_b - 1
            for h in range(1, n_b - 1):
                imp_h = -q * (float(ep["closes"][h]) / c0 - 1.0)
                if imp_h >= target_imp:
                    h_star = h
                    break
            fill_px = float(ep["closes"][h_star])
        else:
            h_star = int(chosen_bars[i])
            fill_px = float(ep["closes"][h_star])

        imp = -q * (fill_px / c0 - 1.0)
        improvements[i] = imp
        bar_fracs[i] = float(h_star) / max(n_b - 1, 1)
        by_date.setdefault(ep["session"], []).append(imp)
        by_asset.setdefault(ep["asset"], []).append(imp)

    return {
        "n_episodes": n,
        "mean_bp": float(np.mean(improvements) * 1e4) if n else 0.0,
        "median_bp": float(np.median(improvements) * 1e4) if n else 0.0,
        "mean_wait_frac": float(np.mean(bar_fracs)) if n else 0.0,
        "improvements": improvements,
        "by_date": by_date,
        "by_asset": {a: float(np.mean(v)) for a, v in by_asset.items()},
    }
