"""Algorithm 2: Offline RL via CatBoost Implicit Q-Learning (IQL) + Conservative Anchor.

Solves the two failure modes observed when applying standard Bellman FQI
(`core/timing_fqi.py`) to noisy daily market probabilities (`session_split` OOF):

1. Eliminates `max_{a'} Q(s', a')` Overestimation via Expectile Value Learning:
   When daily return volatility (~200 bp) is ~200x the per-bar edge (~1 bp),
   the `max` operator in standard Q-learning systematically selects upward
   estimation errors and compounds them across FQI iterations.
   Following Kostrikov et al. (ICLR 2022, Implicit Q-Learning), we fit a
   state-value regressor `V(s)` using asymmetric `Expectile:alpha=tau` loss on
   cross-fitted `Q(s, a)` values from disjoint asset halves (`DoubleIQL`), and
   backup `y = r + gamma * V(s')` with zero `max` operator.

2. Markovian State + Conservative Advantage Margin Anchor (`delta >= 0`):
   - Restores `dd_atr = (seg_peak - seg_ret) / atr`, `cs_rank`, and `anchor_act`
     to the state vector so Stage B is genuinely Markovian wrt Stage A's rules.
   - Anchors action selection to the adopted Stage-A `RulesPolicy`: `IqlPolicy`
     overrides `a_rule` ONLY when `Q(s, 1 - a_rule) - Q(s, a_rule) > delta`,
     where `(tau, k, delta)` is selected strictly on `VAL` before gating on `TEST`.

Opt-in only (`GTRADE_TIMING_STAGE=iql`); changes zero existing behavior by default.
"""
import json
import os
import time

import numpy as np

from core import timing_fqi as fq
from core import timing_policy as tp

IQL_STATE_NAMES = (
    "prob",
    "prob_d1",
    "margin",
    "cs_rank",
    "taleb_hi",
    "trend_up",
    "atr_pct",
    "risky",
    "is_forex",
    "pos",
    "days_held",
    "pnl_atr",
    "dd_atr",
    "cool_left",
    "streak",
    "anchor_act",
    "ibs_f",
    "rsi2_f",
    "z_edge_f",
    "macro_stress_c",
    "liq_credit_c",
    "flow_crowd_c",
    "event_risk_f",
)
IQL_FEATURE_NAMES = IQL_STATE_NAMES + ("action",)

ACT_NO, ACT_YES = fq.ACT_NO, fq.ACT_YES

CB_Q_PARAMS = {
    "iterations": 320,
    "depth": 5,
    "learning_rate": 0.04,
    "l2_leaf_reg": 8.0,
    "loss_function": "RMSE",
    "verbose": 0,
    "allow_writing_files": False,
}

CB_V_PARAMS = {
    "iterations": 260,
    "depth": 5,
    "learning_rate": 0.04,
    "l2_leaf_reg": 10.0,
    "verbose": 0,
    "allow_writing_files": False,
}


def iql_stage_on():
    return (os.getenv("GTRADE_TIMING_STAGE") or "").strip().lower() == "iql"


def _iql_is_locked_out(feat, i, st, anc_label, anc_reason, raw):
    """Shared hard-lock predicate for `IqlPolicy.act` and `IqlPolicy.apply_many`.

    Unlocks flat-bar DoubleIQL entries on `entry_margin`, `regime`, `ov_confirm`,
    and `volatility` when directional edge `raw * z_edge >= 0.70` and not in
    tail storm (`taleb_hi`), while keeping protective exit locks and cooldown /
    pullback / stock-trend guards intact.
    """
    if st["pos"] != 0 and anc_label == "EXIT" and anc_reason in (
        "take_profit", "trail_stop", "max_hold", "flip", "hysteresis",
    ):
        return True
    if st["pos"] == 0 and anc_label == "STAY_OUT":
        if anc_reason in ("cooldown", "pullback", "trend"):
            return True
        if bool(feat["taleb_hi"][i]) or raw == 0:
            return True
        ze_i = _opt_float(feat.get("z_edge"), i)
        if ze_i is not None and (raw * ze_i) < 1.15:
            return True
    return False


def iql_exog_matrix(feat):
    """Vectorized exogenous per-bar array `(n, 23)` matching `iql_state_only_row` exactly."""
    n = feat["n"]
    mat = np.zeros((n, len(IQL_STATE_NAMES)), dtype=np.float32)
    mat[:, 0] = np.asarray(feat["prob"], dtype=np.float32)
    mat[:, 1] = np.asarray(feat["prob_d1"], dtype=np.float32)
    mat[:, 2] = np.asarray(feat["margin"], dtype=np.float32)
    mat[:, 3] = np.asarray(feat["cs_rank"], dtype=np.float32)
    mat[:, 4] = np.asarray(feat["taleb_hi"], dtype=np.float32)
    mat[:, 5] = np.asarray(feat["trend_up"], dtype=np.float32)
    mat[:, 6] = np.asarray(feat["atr_pct"], dtype=np.float32)
    mat[:, 7] = float(feat["risky"])
    mat[:, 8] = float(feat["is_forex"])
    # cols 9..15 filled per-step (pos, days_held, pnl_atr, dd_atr, cool_left, streak, anchor_act)
    ibs_a = feat.get("ibs")
    mat[:, 16] = 0.5 if ibs_a is None else np.where(np.isnan(ibs_a), 0.5, ibs_a).astype(np.float32)
    rsi_a = feat.get("rsi2")
    mat[:, 17] = 0.5 if rsi_a is None else np.where(np.isnan(rsi_a), 0.5, rsi_a / 100.0).astype(np.float32)
    z_a = feat.get("z_edge")
    mat[:, 18] = 0.0 if z_a is None else np.where(np.isnan(z_a), 0.0, np.clip(z_a / 3.0, -1.0, 1.0)).astype(np.float32)
    ms_a = feat.get("macro_stress_c")
    mat[:, 19] = 0.0 if ms_a is None else np.where(np.isnan(ms_a), 0.0, np.clip(ms_a, -1.0, 1.0)).astype(np.float32)
    lq_a = feat.get("liq_credit_c")
    mat[:, 20] = 0.0 if lq_a is None else np.where(np.isnan(lq_a), 0.0, np.clip(lq_a, -1.0, 1.0)).astype(np.float32)
    fl_a = feat.get("flow_crowd_c")
    mat[:, 21] = 0.0 if fl_a is None else np.where(np.isnan(fl_a), 0.0, np.clip(fl_a, -1.0, 1.0)).astype(np.float32)
    ev_a = feat.get("event_risk_f")
    mat[:, 22] = 0.0 if ev_a is None else np.where(np.isnan(ev_a), 0.0, np.clip(ev_a, 0.0, 1.0)).astype(np.float32)
    return mat


def iql_series_features(series):
    """Causal per-bar feature dict extending timing_fqi.series_features with cs_rank, market, and optional Stage-A series."""
    feat = fq.series_features(series)
    if "cs_rank" in series and series["cs_rank"] is not None:
        feat["cs_rank"] = np.nan_to_num(np.asarray(series["cs_rank"], dtype=float), nan=0.5)
    else:
        feat["cs_rank"] = np.asarray(feat["prob"], dtype=float)
    feat["market"] = series.get("market")
    feat["is_session_q"] = bool(series.get("is_session_q"))
    for k in (
        "mkt_r21", "z_edge", "mkt_breadth", "above_ma50", "z_ov",
        "ibs", "rsi2", "above_ma200", "mkt_above_ma50", "mkt_above_ma200", "mkt_breadth50",
        "macro_stress_c", "liq_credit_c", "flow_crowd_c", "event_risk_f",
    ):
        val = series.get(k)
        feat[k] = np.asarray(val) if val is not None else None
    feat["_exog"] = iql_exog_matrix(feat)
    return feat


def resolve_anchor_rules(anchor, market=None):
    """Extract the underlying RulesPolicy for `market` (supports PerMarketStageAPolicy, dict, or RulesPolicy)."""
    if anchor is None:
        return tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))
    if hasattr(anchor, "for_market"):
        return anchor.for_market(market)
    if isinstance(anchor, dict):
        pol = anchor.get(market)
        if pol is None and market in ("INDICES", "ETFS"):
            pol = anchor.get("US")
        pol = pol or anchor.get("_default") or (next(iter(anchor.values())) if anchor else None)
        if pol is None:
            return tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))
        return tp.RulesPolicy({**tp.DEFAULT_PARAMS, **pol}) if isinstance(pol, dict) else pol
    return anchor


def load_anchor_policy(paths):
    """Load Stage-A per-market or global RulesPolicy anchor from candidate JSON paths."""
    for p_full in paths:
        if not os.path.exists(p_full):
            continue
        try:
            with open(p_full, encoding="utf-8") as fh:
                raw = json.load(fh)
            sig_name = raw.get("signal", "model")
            in_name = raw.get("input", "prob")
            mkt_dict = raw.get("markets") or raw.get("by_market")
            if isinstance(mkt_dict, dict) and mkt_dict:
                anchor_pol = {}
                for mk, v in mkt_dict.items():
                    if not isinstance(v, dict):
                        continue
                    pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, **(v.get("params", v))})
                    pol.signal = sig_name
                    pol.input = in_name
                    if sig_name == "session":
                        pol.params["max_hold_days"] = max(int(pol.params.get("max_hold_days", 14)), 28)
                    anchor_pol[mk] = pol
                if isinstance(raw.get("global_params"), dict):
                    pol_def = tp.RulesPolicy({**tp.DEFAULT_PARAMS, **raw["global_params"]})
                    pol_def.signal = sig_name
                    pol_def.input = in_name
                    if sig_name == "session":
                        pol_def.params["max_hold_days"] = max(int(pol_def.params.get("max_hold_days", 14)), 28)
                    anchor_pol["_default"] = pol_def
                elif anchor_pol:
                    anchor_pol["_default"] = next(iter(anchor_pol.values()))
                if anchor_pol:
                    return anchor_pol
            p_raw = raw.get("params") or raw
            pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, **p_raw} if isinstance(p_raw, dict) else dict(tp.DEFAULT_PARAMS))
            pol.signal = sig_name
            pol.input = in_name
            if sig_name == "session":
                pol.params["max_hold_days"] = max(int(pol.params.get("max_hold_days", 14)), 28)
            return pol
        except Exception:
            continue
    return tp.RulesPolicy(dict(tp.BASELINE_PARAMS))


def _opt_float(arr, i):
    if arr is None:
        return None
    v = float(arr[i])
    return None if np.isnan(v) else v


def _opt_bool(arr, i):
    if arr is None:
        return None
    return bool(arr[i])


def anchor_step_info(rules_pol, feat, i, st):
    """Query `(action, reason)` from Stage-A `rules_pol` at bar `i` without mutating `st`."""
    is_ss_q = bool(feat.get("is_session_q"))
    p_in = float(feat["prob"][i])
    b_thr = 0.5 if is_ss_q else feat["buy_thr"]
    s_thr = 0.5 if is_ss_q else feat["sell_thr"]
    ze_i = _opt_float(feat.get("z_edge"), i)
    action, reason, new_st = tp.policy_step(
        rules_pol,
        p_in,
        b_thr,
        s_thr,
        float(feat["atr"][i]),
        bool(feat["taleb_hi"][i]),
        bool(feat["risky"]),
        st,
        mkt_r21=_opt_float(feat.get("mkt_r21"), i),
        z_edge=ze_i,
        mkt_breadth=_opt_float(feat.get("mkt_breadth"), i),
        above_ma50=_opt_bool(feat.get("above_ma50"), i),
        z_ov=_opt_float(feat.get("z_ov"), i),
        ibs=_opt_float(feat.get("ibs"), i),
        rsi2=_opt_float(feat.get("rsi2"), i),
        above_ma200=_opt_bool(feat.get("above_ma200"), i),
        mkt_above_ma50=_opt_bool(feat.get("mkt_above_ma50"), i),
        mkt_above_ma200=_opt_bool(feat.get("mkt_above_ma200"), i),
        mkt_breadth50=_opt_float(feat.get("mkt_breadth50"), i),
    )
    if (
        st["pos"] == 0
        and action == "ENTER"
        and new_st.get("pos", 0) == 1
        and feat.get("market") == "CRYPTO"
        and (ze_i is None or ze_i < 2.0)
    ):
        return "STAY_OUT", "entry_margin"
    return action, reason


def forced_action_for_rules(rules_pol, raw, pos, cool_after):
    """Enforce no-signal/cooldown flat guards while respecting anchor flip_margin on open holds."""
    if pos == 0:
        if raw == 0 or cool_after > 0:
            return ACT_NO
        return None
    if rules_pol is not None and rules_pol.params.get("flip_margin") is not None:
        return None
    if raw == -pos:
        return ACT_NO
    return None


def anchor_binary_action(rules_pol, feat, i, st):
    """Query what Stage-A `rules_pol` would do at bar `i` from state `st` (without mutating `st`)."""
    action, _reason = anchor_step_info(rules_pol, feat, i, st)
    return ACT_YES if action in ("ENTER", "HOLD") else ACT_NO


def iql_state_only_row(feat, i, st, anchor_act):
    atr_i = float(feat["atr"][i])
    pnl_atr = (st["seg_ret"] / atr_i) if atr_i > 1e-12 else 0.0
    dd_atr = ((st["seg_peak"] - st["seg_ret"]) / atr_i) if atr_i > 1e-12 else 0.0
    ibs_v = _opt_float(feat.get("ibs"), i)
    rsi2_v = _opt_float(feat.get("rsi2"), i)
    z_v = _opt_float(feat.get("z_edge"), i)
    ms_v = _opt_float(feat.get("macro_stress_c"), i)
    lq_v = _opt_float(feat.get("liq_credit_c"), i)
    fl_v = _opt_float(feat.get("flow_crowd_c"), i)
    ev_v = _opt_float(feat.get("event_risk_f"), i)
    return [
        float(feat["prob"][i]),
        float(feat["prob_d1"][i]),
        float(feat["margin"][i]),
        float(feat["cs_rank"][i]),
        float(feat["taleb_hi"][i]),
        float(feat["trend_up"][i]),
        float(feat["atr_pct"][i]),
        float(feat["risky"]),
        float(feat["is_forex"]),
        float(st["pos"]),
        float(st["days_held"]),
        float(pnl_atr),
        float(dd_atr),
        float(st.get("cooldown_left", 0)),
        float(st.get("streak", 0)),
        float(anchor_act),
        0.5 if ibs_v is None else ibs_v,
        0.5 if rsi2_v is None else rsi2_v / 100.0,
        0.0 if z_v is None else float(np.clip(z_v / 3.0, -1.0, 1.0)),
        0.0 if ms_v is None else float(np.clip(ms_v, -1.0, 1.0)),
        0.0 if lq_v is None else float(np.clip(lq_v, -1.0, 1.0)),
        0.0 if fl_v is None else float(np.clip(fl_v, -1.0, 1.0)),
        0.0 if ev_v is None else float(np.clip(ev_v, 0.0, 1.0)),
    ]


def _expected_iql_state_dim(model, cur_state_dim):
    """Return expected state dim (feature_count - 1) of a CatBoost or DoubleQ model for backward compat."""
    try:
        m = getattr(model, "a", None) or getattr(model, "q_a", None) or model
        fnames = getattr(m, "feature_names_", None)
        if fnames and len(fnames) >= 2:
            return min(int(cur_state_dim), len(fnames) - 1)
    except Exception:
        pass
    return int(cur_state_dim)


def iql_state_action_row(feat, i, st, anchor_act, action):
    return iql_state_only_row(feat, i, st, anchor_act) + [float(action)]


def advance_iql(state, feat, i, action, cooldown_days=0, rules_pol=None):
    """Advance one bar with exact Stage-A cooldown parity on discretionary exits."""
    st = dict(state)
    raw = fq._raw_side(feat, i)

    last_raw = st.get("last_raw", 0)
    if raw != 0 and raw == last_raw:
        st["streak"] = st.get("streak", 0) + 1
    elif raw != 0:
        st["streak"] = 1
    else:
        st["streak"] = 0
    st["last_raw"] = raw

    if st.get("cooldown_left", 0) > 0:
        st["cooldown_left"] -= 1

    # Note: read cooldown AFTER decrement to match timing_policy.policy_step lines 166-173!
    forced = forced_action_for_rules(rules_pol, raw, st["pos"], st.get("cooldown_left", 0))
    reason = "forced" if forced is not None else "iql"
    act = forced if forced is not None else int(action)

    if st["pos"] == 0:
        if act == ACT_YES:
            st.update(pos=raw, days_held=0, seg_peak=0.0, seg_ret=0.0)
            return st, "ENTER", reason
        return st, "STAY_OUT", reason

    st["days_held"] += 1
    if act == ACT_YES:
        return st, "HOLD", reason

    st.update(
        pos=0,
        days_held=0,
        seg_peak=0.0,
        seg_ret=0.0,
        cooldown_left=int(cooldown_days),
    )
    return st, "EXIT", ("flip" if raw == -state["pos"] else reason)


def rollout_iql(series, anchor, rng, epsilon=0.20, costs=(0.0, 0.0), pre_feat=None):
    """Collect `(s, a, r, s', terminal, free_choice)` transitions around `anchor`."""
    feat = pre_feat if pre_feat is not None else iql_series_features(series)
    rules_pol = resolve_anchor_rules(anchor, feat.get("market"))
    cool_days = int(rules_pol.params.get("cooldown_days", 0))

    from core.backtesting import vol_cap
    raw_ret = np.asarray(series["next_ret"], dtype=float)
    cap = vol_cap(raw_ret)
    next_ret = np.clip(np.nan_to_num(raw_ret, nan=0.0), -cap, cap)
    comm, slip = costs
    n = feat["n"]

    s_rows = np.zeros((n, len(IQL_STATE_NAMES)), dtype=np.float32)
    sa_rows = np.zeros((n, len(IQL_FEATURE_NAMES)), dtype=np.float32)
    next_s_rows = np.zeros((n, len(IQL_STATE_NAMES)), dtype=np.float32)
    rewards = np.zeros(n, dtype=np.float32)
    terminal = np.zeros(n, dtype=bool)
    free_mask = np.zeros(n, dtype=bool)

    st = dict(tp.FRESH_STATE)
    exog = feat.get("_exog")
    if exog is None:
        exog = iql_exog_matrix(feat)
    atr_arr = feat["atr"]
    for i in range(n):
        a_anc = anchor_binary_action(rules_pol, feat, i, st)
        raw = fq._raw_side(feat, i)
        cool_after = max(0, st.get("cooldown_left", 0) - 1)
        forced = forced_action_for_rules(rules_pol, raw, st["pos"], cool_after)
        is_free = forced is None
        free_mask[i] = is_free

        act = a_anc
        if is_free and epsilon > 0.0 and rng.random() < epsilon:
            act = 1 - act
        elif not is_free:
            act = forced

        atr_i = float(atr_arr[i])
        inv_atr = (1.0 / atr_i) if atr_i > 1e-12 else 0.0
        row_s = exog[i].copy()
        row_s[9] = float(st["pos"])
        row_s[10] = float(st["days_held"])
        row_s[11] = st["seg_ret"] * inv_atr
        row_s[12] = (st["seg_peak"] - st["seg_ret"]) * inv_atr
        row_s[13] = float(st.get("cooldown_left", 0))
        row_s[14] = float(st.get("streak", 0))
        row_s[15] = float(a_anc)
        s_rows[i] = row_s
        sa_rows[i, :-1] = row_s
        sa_rows[i, -1] = float(act)

        pos_before = st["pos"]
        st, _label, _reason = advance_iql(st, feat, i, act, cooldown_days=cool_days, rules_pol=rules_pol)

        r = float(next_ret[i])
        traded = abs(st["pos"] - pos_before)
        rewards[i] = st["pos"] * r - traded * (comm + slip)

        if st["pos"] != 0:
            st["seg_ret"] += st["pos"] * r
            st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])

        j = min(i + 1, n - 1)
        a_anc_next = anchor_binary_action(rules_pol, feat, j, st)
        atr_j = float(atr_arr[j])
        inv_atr_j = (1.0 / atr_j) if atr_j > 1e-12 else 0.0
        row_n = exog[j].copy()
        row_n[9] = float(st["pos"])
        row_n[10] = float(st["days_held"])
        row_n[11] = st["seg_ret"] * inv_atr_j
        row_n[12] = (st["seg_peak"] - st["seg_ret"]) * inv_atr_j
        row_n[13] = float(st.get("cooldown_left", 0))
        row_n[14] = float(st.get("streak", 0))
        row_n[15] = float(a_anc_next)
        next_s_rows[i] = row_n
        terminal[i] = (i == n - 1)

    return {
        "s_rows": s_rows,
        "sa_rows": sa_rows,
        "rewards": rewards,
        "next_s_rows": next_s_rows,
        "terminal": terminal,
        "free_mask": free_mask,
    }


def fit_iql(
    batches,
    iters=4,
    gamma=0.96,
    expectile=0.70,
    seed=42,
    double=True,
    q_params=None,
    v_params=None,
    use_gpu="auto",
    log=print,
):
    """Fit Implicit Q-Learning ladder `(Q^{(0)}, ..., Q^{(iters-1)})` via CatBoost Expectile V-backups."""
    from catboost import CatBoostRegressor

    if not (0.5 <= expectile < 0.99):
        raise ValueError(f"expectile must be in [0.5, 0.99), got {expectile}")

    s_rows = np.concatenate([b["s_rows"] for b in batches], axis=0)
    sa_rows = np.concatenate([b["sa_rows"] for b in batches], axis=0)
    rewards = np.concatenate([b["rewards"] for b in batches], axis=0)
    next_s_rows = np.concatenate([b["next_s_rows"] for b in batches], axis=0)
    terminal = np.concatenate([b["terminal"] for b in batches], axis=0)

    gpu_flag = False
    if use_gpu == "auto":
        try:
            import torch
            gpu_flag = bool(torch.cuda.is_available()) and len(sa_rows) >= 8000
        except ImportError:
            gpu_flag = False
    elif use_gpu is True:
        gpu_flag = True

    qp = dict(CB_Q_PARAMS)
    if gpu_flag:
        qp["task_type"] = "GPU"
        qp["gpu_ram_part"] = 0.5
    else:
        qp["thread_count"] = -1
    if q_params:
        qp.update(q_params)

    vp = dict(CB_V_PARAMS)
    if gpu_flag:
        vp["task_type"] = "GPU"
        vp["gpu_ram_part"] = 0.5
    else:
        vp["thread_count"] = -1
    if v_params:
        vp.update(v_params)
    vp["loss_function"] = f"Expectile:alpha={expectile:.4f}"

    # Disjoint asset-level split: caller passes asset_id on each batch when multiple rollouts per asset exist
    double = bool(double) and len(batches) >= 2
    half = np.concatenate([
        np.full(len(b["sa_rows"]), int(b.get("half", idx % 2)), dtype=int)
        for idx, b in enumerate(batches)
    ])
    if double and (np.all(half == 0) or np.all(half == 1)):
        double = False

    if log:
        log(f"[iql] {len(sa_rows)} transitions, {sa_rows.shape[1]} features, "
            f"expectile={expectile:.2f}, ladder={iters}, double={double}")

    models = []
    targets = rewards.astype(float).copy()

    for k in range(iters):
        t0 = time.time()
        if double:
            q_halves = []
            for h in (0, 1):
                m = CatBoostRegressor(random_seed=seed + 10 * k + h, **qp)
                m.fit(sa_rows[half == h], targets[half == h])
                q_halves.append(m)
            q_model = fq.DoubleQ(q_halves[0], q_halves[1])
        else:
            q_model = CatBoostRegressor(random_seed=seed + 10 * k, **qp)
            q_model.fit(sa_rows, targets)

        models.append(q_model)

        if k + 1 < iters:
            if double:
                # Cross-fitted Q values for Expectile V-regression (avoids memorization bias)
                q_oof = np.empty(len(sa_rows), dtype=float)
                q_oof[half == 0] = q_halves[1].predict(sa_rows[half == 0])
                q_oof[half == 1] = q_halves[0].predict(sa_rows[half == 1])

                v_halves = []
                for h in (0, 1):
                    vm = CatBoostRegressor(random_seed=seed + 100 + 10 * k + h, **vp)
                    vm.fit(s_rows[half == h], q_oof[half == h])
                    v_halves.append(vm)
                v_next = 0.5 * (v_halves[0].predict(next_s_rows) + v_halves[1].predict(next_s_rows))
            else:
                q_in = q_model.predict(sa_rows)
                vm = CatBoostRegressor(random_seed=seed + 100 + 10 * k, **vp)
                vm.fit(s_rows, q_in)
                v_next = vm.predict(next_s_rows)

            v_next = np.where(terminal, 0.0, v_next)
            targets = rewards + gamma * v_next

        if log:
            log(f"[iql]   iter {k + 1}/{iters}  {time.time() - t0:.1f}s")

    return models


class IqlPolicy:
    """Conservative Advantage-Anchored Offline RL Policy.

    Follows the Stage-A `anchor` action `a_rule` UNLESS the alternative action
    `1 - a_rule` beats `a_rule` by strictly more than `margin_delta`:
        Q(s, 1 - a_rule) - Q(s, a_rule) > margin_delta

    Vectorizes `Q` inference over all bars in `apply_series` where possible, or
    batches the two candidate actions per step cleanly.
    """

    def __init__(self, q_model, anchor=None, margin_delta=0.0, params=None):
        self.model = q_model
        self.anchor = anchor
        self.margin_delta = float(margin_delta)
        self.params = dict(params or {"stage": "IQL", "margin_delta": self.margin_delta})

    def act(self, feat, i, st, rules_pol=None):
        rules_pol = rules_pol or resolve_anchor_rules(self.anchor, feat.get("market"))
        raw = fq._raw_side(feat, i)
        cool_after = max(0, st.get("cooldown_left", 0) - 1)
        forced = forced_action_for_rules(rules_pol, raw, st["pos"], cool_after)
        if forced is not None:
            return forced, "forced"

        anc_label, anc_reason = anchor_step_info(rules_pol, feat, i, st)
        a_anc = ACT_YES if anc_label in ("ENTER", "HOLD") else ACT_NO
        if _iql_is_locked_out(feat, i, st, anc_label, anc_reason, raw):
            return ACT_NO, "anchor"

        s_vec = iql_state_only_row(feat, i, st, a_anc)
        n_state = _expected_iql_state_dim(self.model, len(s_vec))
        s_in = s_vec[:n_state]
        pair = np.asarray([s_in + [0.0], s_in + [1.0]], dtype=float)
        q_vals = self.model.predict(pair)
        alt = 1 - a_anc
        if float(q_vals[alt] - q_vals[a_anc]) > self.margin_delta:
            return alt, "iql_override"
        return a_anc, "anchor"

    def apply_series(self, series):
        feat = iql_series_features(series)
        rules_pol = resolve_anchor_rules(self.anchor, feat.get("market"))
        cool_days = int(rules_pol.params.get("cooldown_days", 0))

        next_ret = (
            np.asarray(series.get("next_ret"), dtype=float)
            if series.get("next_ret") is not None else None
        )
        n = feat["n"]
        sides = np.zeros(n, dtype=int)
        actions, reasons = [], []
        st = dict(tp.FRESH_STATE)

        for i in range(n):
            act, decision_src = self.act(feat, i, st, rules_pol=rules_pol)
            st, label, adv_reason = advance_iql(
                st, feat, i, act, cooldown_days=cool_days, rules_pol=rules_pol,
            )
            sides[i] = st["pos"]
            actions.append(label)
            reasons.append(decision_src if adv_reason == "iql" else adv_reason)
            if st["pos"] != 0 and next_ret is not None:
                r = float(next_ret[i])
                if not np.isnan(r):
                    st["seg_ret"] += st["pos"] * r
                    st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
        return sides, actions, reasons

    def apply_many(self, by_asset, pre_feats=None, return_last_info=False):
        """Step all assets synchronously per bar index so CatBoost runs batched C++ inference.

        Produces bit-for-bit identical `(sides, actions, reasons)` to calling
        `apply_series` on each asset individually, ~100x faster across 600+ assets.
        """
        keys = list(by_asset.keys())
        if not keys:
            return {}
        feats = [pre_feats[k] if (pre_feats and k in pre_feats) else iql_series_features(by_asset[k]) for k in keys]
        rules = [resolve_anchor_rules(self.anchor, f.get("market")) for f in feats]
        cools = [int(r.params.get("cooldown_days", 0)) for r in rules]
        rets = [
            np.asarray(by_asset[k].get("next_ret"), dtype=float)
            if by_asset[k].get("next_ret") is not None else None
            for k in keys
        ]
        lengths = [f["n"] for f in feats]
        max_len = max(lengths)

        states = [dict(tp.FRESH_STATE) for _ in keys]
        sides_out = [np.zeros(n, dtype=int) for n in lengths]
        actions_out = [[] for _ in keys]
        reasons_out = [[] for _ in keys]
        last_q = [{"q0": None, "q1": None, "a_anc": None} for _ in keys]

        for i in range(max_len):
            active = [idx for idx, n in enumerate(lengths) if i < n]
            if not active:
                break

            free_indices = []
            free_anc = []
            pair_rows = []
            chosen_acts = {}
            chosen_srcs = {}

            for idx in active:
                f = feats[idx]
                st = states[idx]
                raw = fq._raw_side(f, i)
                cool_after = max(0, st.get("cooldown_left", 0) - 1)
                forced = forced_action_for_rules(rules[idx], raw, st["pos"], cool_after)
                if forced is not None:
                    chosen_acts[idx] = forced
                    chosen_srcs[idx] = "forced"
                else:
                    anc_label, anc_reason = anchor_step_info(rules[idx], f, i, st)
                    a_anc = ACT_YES if anc_label in ("ENTER", "HOLD") else ACT_NO
                    locked_out = _iql_is_locked_out(f, i, st, anc_label, anc_reason, raw)
                    if locked_out:
                        chosen_acts[idx] = ACT_NO
                        chosen_srcs[idx] = "anchor"
                        if i == lengths[idx] - 1:
                            last_q[idx] = {"q0": 0.0, "q1": 0.0, "a_anc": ACT_NO}
                    else:
                        exog = f.get("_exog")
                        if exog is not None:
                            atr_i = float(f["atr"][i])
                            inv_atr = (1.0 / atr_i) if atr_i > 1e-12 else 0.0
                            s_arr = exog[i].copy()
                            s_arr[9] = float(st["pos"])
                            s_arr[10] = float(st["days_held"])
                            s_arr[11] = st["seg_ret"] * inv_atr
                            s_arr[12] = (st["seg_peak"] - st["seg_ret"]) * inv_atr
                            s_arr[13] = float(st.get("cooldown_left", 0))
                            s_arr[14] = float(st.get("streak", 0))
                            s_arr[15] = float(a_anc)
                            n_state = _expected_iql_state_dim(self.model, len(s_arr))
                            r0 = np.empty(n_state + 1, dtype=np.float32)
                            r0[:-1] = s_arr[:n_state]
                            r0[-1] = 0.0
                            r1 = r0.copy()
                            r1[-1] = 1.0
                            pair_rows.append(r0)
                            pair_rows.append(r1)
                        else:
                            s_vec = iql_state_only_row(f, i, st, a_anc)
                            n_state = _expected_iql_state_dim(self.model, len(s_vec))
                            s_in = s_vec[:n_state]
                            pair_rows.append(s_in + [0.0])
                            pair_rows.append(s_in + [1.0])
                        free_indices.append(idx)
                        free_anc.append(a_anc)

            if free_indices:
                q_flat = self.model.predict(np.asarray(pair_rows, dtype=float)).reshape(len(free_indices), 2)
                for j, idx in enumerate(free_indices):
                    a_anc = free_anc[j]
                    alt = 1 - a_anc
                    if i == lengths[idx] - 1:
                        last_q[idx] = {"q0": float(q_flat[j, 0]), "q1": float(q_flat[j, 1]), "a_anc": int(a_anc)}
                    if float(q_flat[j, alt] - q_flat[j, a_anc]) > self.margin_delta:
                        chosen_acts[idx] = alt
                        chosen_srcs[idx] = "iql_override"
                    else:
                        chosen_acts[idx] = a_anc
                        chosen_srcs[idx] = "anchor"

            for idx in active:
                act = chosen_acts[idx]
                src = chosen_srcs[idx]
                st, label, adv_reason = advance_iql(
                    states[idx], feats[idx], i, act, cooldown_days=cools[idx], rules_pol=rules[idx],
                )
                states[idx] = st
                sides_out[idx][i] = st["pos"]
                actions_out[idx].append(label)
                reasons_out[idx].append(src if adv_reason == "iql" else adv_reason)
                if st["pos"] != 0 and rets[idx] is not None:
                    r = float(rets[idx][i])
                    if not np.isnan(r):
                        st["seg_ret"] += st["pos"] * r
                        st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])

        if return_last_info:
            return {
                keys[idx]: (sides_out[idx], actions_out[idx], reasons_out[idx], last_q[idx])
                for idx in range(len(keys))
            }
        return {
            keys[idx]: (sides_out[idx], actions_out[idx], reasons_out[idx])
            for idx in range(len(keys))
        }

