"""Trust-Region Online RL Adaptation & Live Fact-Reconciliation Learner (`core/live_rl_online.py`).

Provides safe, bounded online learning for the `1m / 1s` Live Execution layer without
mutating frozen base checkpoints (`models/rl/*`) uncontrollably:

1. Closed-Form L2-Regularized Ridge Q-Residual (`theta` over 6 causal execution features)
   with exponential recency weighting (`half_life = 48` evaluated trades).
2. Strict Trust-Region Projection:
   - Predicted residual `delta_q_bp` is hard-clamped to `[-12.0, +12.0]` bp;
   - Effective Snell stopping threshold `snell_thr_bp` is bounded to `[7.0, 24.0]` bp
     around the base `14.0` bp anchor;
   - Feature multipliers (`w_vwap`, `w_ofi`) are bounded to `[0.70, 1.40]`;
   - Per-market acute drawdown circuit-breaker (`caution_bonus_score` in `[0.0, +8.0]`).
3. Chronological Out-of-Sample Walk-Forward Gate:
   New online parameters for a market are promoted (`status = "ADOPTED"`) only if they
   match or beat the zero-residual base anchor on the held-out newest 30% of verified
   live transitions; otherwise the market safely holds the base anchor (`"ANCHOR"`).
4. Zero Cold-Start Risk:
   When `n_evaluated < min_samples`, the adapter outputs exact identity parameters
   (`delta_q_bp = 0.0`, `snell_thr_bp = 14.0`, `w_vwap = 1.0`, `w_ofi = 1.0`).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from datetime import UTC, datetime, timedelta

import numpy as np

import live_intraday as li

_REFIT_PROC_LOCK = threading.Lock()
_REFIT_SUBPROC: subprocess.Popen | None = None

BASE_SNELL_THR_BP = 14.0
TRUST_MAX_DELTA_Q_BP = 12.0
RIDGE_LAMBDA = 10.0
HARD_NEG_WEIGHT = 2.5
MIN_FIT_SAMPLES = 6
MIN_VER_SWITCH_SAMPLES = 25
DEFAULT_TARGET_PRECISION_PCT = 80.0

# Per-market one-way friction estimate (bp) used when scoring net online RL reward
MARKET_FRICTION_BP = {
    "CRYPTO": 4.0,
    "RUS": 4.5,
    "US": 2.0,
    "ETFS": 1.5,
    "FOREX": 1.5,
    "COMMOD": 3.0,
    "EU": 3.0,
    "INDICES": 2.0,
}

DDL_ONLINE_RL = """
CREATE TABLE IF NOT EXISTS live_rl_policy_state (
    market              TEXT PRIMARY KEY,
    updated_at          TEXT NOT NULL,
    status              TEXT NOT NULL,
    n_eval              INTEGER NOT NULL,
    hit_rate_pct        REAL NOT NULL,
    mean_net_bp         REAL NOT NULL,
    oos_lift_bp         REAL NOT NULL,
    snell_thr_bp        REAL NOT NULL,
    w_vwap              REAL NOT NULL,
    w_ofi               REAL NOT NULL,
    caution_score       REAL NOT NULL,
    theta_json          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS live_bandit_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_ts           TEXT NOT NULL,
    recorded_at         TEXT NOT NULL,
    asset               TEXT NOT NULL,
    market              TEXT NOT NULL,
    arm                 TEXT NOT NULL,
    action              TEXT NOT NULL,
    side                INTEGER NOT NULL,
    verdict             TEXT NOT NULL,
    exec_score          REAL NOT NULL,
    q_bonus_bp          REAL,
    ucb_score           REAL,
    price               REAL NOT NULL,
    vwap                REAL,
    ofi                 REAL,
    snell_thr_bp        REAL,
    reason              TEXT,
    UNIQUE(bucket_ts, asset, arm, action)
);
CREATE INDEX IF NOT EXISTS idx_live_bandit_asset_ts ON live_bandit_log(asset, recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_bandit_ts ON live_bandit_log(recorded_at DESC);

CREATE TABLE IF NOT EXISTS live_rl_asset_stats (
    scope_type          TEXT NOT NULL,
    scope_key           TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    n_eval              INTEGER NOT NULL,
    n_hits              INTEGER NOT NULL,
    n_misses            INTEGER NOT NULL,
    consec_losses       INTEGER NOT NULL,
    hit_rate_pct        REAL NOT NULL,
    mean_net_bp         REAL NOT NULL,
    blocked             INTEGER NOT NULL,
    penalty_score       REAL NOT NULL,
    reason              TEXT,
    PRIMARY KEY (scope_type, scope_key)
);

CREATE TABLE IF NOT EXISTS live_rl_learning_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at         TEXT NOT NULL,
    n_eval              INTEGER NOT NULL,
    n_mistakes          INTEGER NOT NULL,
    blocked_assets      INTEGER NOT NULL,
    blocked_sides       INTEGER NOT NULL,
    global_hit_pct      REAL NOT NULL,
    oos_hit_pct         REAL NOT NULL,
    target_hit_pct      REAL NOT NULL,
    min_score_thr       REAL NOT NULL,
    min_ofi_thr         REAL NOT NULL,
    summary             TEXT
);

CREATE TABLE IF NOT EXISTS live_rl_replay (
    ts                  TEXT NOT NULL,
    asset               TEXT NOT NULL,
    market              TEXT NOT NULL,
    side                INTEGER NOT NULL,
    exec_score          REAL NOT NULL,
    entry_price         REAL NOT NULL,
    vwap                REAL NOT NULL,
    ofi                 REAL NOT NULL,
    wait_adv_bp         REAL NOT NULL,
    ret_15m_bp          REAL,
    ret_60m_bp          REAL,
    hit_15m             INTEGER,
    hit_60m             INTEGER,
    PRIMARY KEY (ts, asset, side)
);
CREATE INDEX IF NOT EXISTS idx_live_rl_replay_mkt ON live_rl_replay(market, ts DESC);

CREATE TABLE IF NOT EXISTS live_rl_bandit_posterior (
    arm                 TEXT PRIMARY KEY,
    updated_at          TEXT NOT NULL,
    n_obs               INTEGER NOT NULL,
    hit_rate_pct        REAL NOT NULL,
    mean_net_bp         REAL NOT NULL,
    mu_json             TEXT NOT NULL,
    cov_json            TEXT NOT NULL
);
"""

BANDIT_ARMS = (
    "TREND_SURGE",
    "VWAP_PULLBACK",
    "LEAD_LAG_CATCHUP",
    "MICRO_SCALP",
    "WAIT_PATIENCE",
    "DEFENSIVE_EXIT",
)
BANDIT_CONTEXT_DIM = 6


def _default_policy_row(market: str = "_GLOBAL") -> dict:
    return {
        "market": market,
        "updated_at": "",
        "status": "ANCHOR",
        "n_eval": 0,
        "hit_rate_pct": 0.0,
        "mean_net_bp": 0.0,
        "oos_lift_bp": 0.0,
        "snell_thr_bp": BASE_SNELL_THR_BP,
        "w_vwap": 1.0,
        "w_ofi": 1.0,
        "caution_score": 0.0,
        "min_score_thr": 62.0,
        "min_ofi_thr": 0.04,
        "oos_hit_pct": 0.0,
        "n_mistakes": 0,
        "theta": [0.0, 0.0, 0.0, 0.0, 0.0],
    }


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    try:
        r = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return bool(r)
    except sqlite3.Error:
        return False


def ensure_online_rl_schema(intraday_db: str | None = None) -> None:
    li.ensure_live_schema(intraday_db)
    with li._WRITE_LOCK, closing(li.connect_intraday(intraday_db, ro=False)) as con:
        try:
            con.executescript(DDL_ONLINE_RL)
            cols = {r[1] for r in con.execute("PRAGMA table_info(live_rl_policy_state)").fetchall()}
            for col_name, col_def in (
                ("min_score_thr", "REAL NOT NULL DEFAULT 62.0"),
                ("min_ofi_thr", "REAL NOT NULL DEFAULT 0.04"),
                ("oos_hit_pct", "REAL NOT NULL DEFAULT 0.0"),
                ("n_mistakes", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in cols:
                    con.execute(f"ALTER TABLE live_rl_policy_state ADD COLUMN {col_name} {col_def}")
            b_cols = {r[1] for r in con.execute("PRAGMA table_info(live_bandit_log)").fetchall()}
            for col_name, col_def in (
                ("cf_ret_60m_bp", "REAL"),
                ("cf_hit_60m", "INTEGER"),
            ):
                if col_name not in b_cols:
                    con.execute(f"ALTER TABLE live_bandit_log ADD COLUMN {col_name} {col_def}")
            con.commit()
        except sqlite3.OperationalError:
            pass


def _feature_vec(
    side: int,
    entry_price: float,
    vwap: float | None,
    ofi: float | None,
    wait_adv_bp: float | None,
) -> np.ndarray:
    """Build 5-dim causal feature vector `phi(x)` from logged live signal attributes."""
    q = 1.0 if side >= 0 else -1.0
    vwap_disc = 0.0
    if vwap and vwap > 0 and entry_price > 0:
        # Signed percentage discount vs VWAP scaled to ~[-2, +2]
        vwap_disc = float(np.clip(-q * (entry_price / float(vwap) - 1.0) * 200.0, -3.0, 3.0))
    ofi_signed = float(np.clip(q * float(ofi or 0.0), -1.0, 1.0))
    wait_scaled = float(np.clip(float(wait_adv_bp or 0.0) / 25.0, -2.5, 2.5))
    interact = float(np.clip(vwap_disc * ofi_signed, -2.0, 2.0))
    return np.array([1.0, wait_scaled, vwap_disc, ofi_signed, interact], dtype=float)


def _fit_ridge_trust_region(
    X: np.ndarray,
    y_net_bp: np.ndarray,
    half_life: float = 36.0,
    ridge_lambda: float = RIDGE_LAMBDA,
    hard_neg_weight: float = HARD_NEG_WEIGHT,
    cluster_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form exponentially-weighted L2 Ridge regression with sample-scaled regularization."""
    n, d = X.shape
    if n == 0:
        return np.zeros(d, dtype=float)
    eff_hl = max(half_life, min(240.0, n * 0.25))
    ages = np.arange(n - 1, -1, -1, dtype=float)
    decay = math.log(2.0) / max(eff_hl, 4.0)
    w_base = np.exp(-decay * ages)
    if cluster_weights is not None and len(cluster_weights) == n:
        w_base = w_base * cluster_weights
    w_base_sum = max(float(np.sum(w_base)), 1e-8)
    mu_unbiased = float(np.sum(w_base * y_net_bp) / w_base_sum)

    neg_boost = np.where(y_net_bp < 0.0, float(hard_neg_weight), 1.0)
    w = w_base * neg_boost
    w = w / max(float(np.mean(w)), 1e-8)

    eff_lambda = float(ridge_lambda) * max(1.0, n / 48.0)
    Xw = X * w[:, None]
    A = Xw.T @ X + eff_lambda * np.eye(d, dtype=float)
    b = Xw.T @ y_net_bp
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.zeros(d, dtype=float)
    # Enforce domain-consistent slope signs so collinear noise never penalizes favorable
    # VWAP discount, positive order flow, or smaller Snell wait estimates.
    if d >= 4:
        theta[1] = min(0.0, float(theta[1]))
        theta[2] = max(0.0, float(theta[2]))
        theta[3] = max(0.0, float(theta[3]))
    # Re-center intercept so hard-negative loss weighting shapes feature slopes without biasing q_bp negative
    if d > 0:
        pred_mean = float(np.sum(w_base * (X @ theta)) / w_base_sum)
        theta[0] += mu_unbiased - pred_mean
    return np.clip(theta, -14.0, 14.0)


def _calibrate_target_thresholds(
    scores: np.ndarray,
    ofi_signed: np.ndarray,
    hits: np.ndarray,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
    market: str = "_GLOBAL",
) -> tuple[float, float, float]:
    """Bayesian-smoothed Target Precision Controller across score & OFI grid."""
    n = len(hits)
    if n < 4:
        return 64.0, 0.04, round(float(np.mean(hits) * 100.0), 1) if n else 0.0

    cur_hit = float(np.mean(hits) * 100.0)
    if cur_hit >= target_hit_pct:
        return 62.0, 0.03, round(cur_hit, 1)

    mkt_up = str(market or "_GLOBAL").upper()
    ofi_cap = 0.08 if mkt_up == "FOREX" else 0.12
    ofi_grid = tuple(o for o in (0.02, 0.04, 0.06, 0.08, 0.12) if o <= ofi_cap)
    score_grid = (60.0, 64.0, 68.0, 72.0, 76.0, 80.0, 82.0, 85.0)

    best_target = None  # (count, bayes_pct, raw_pct, s_thr, o_thr)
    best_fallback = None  # (bayes_pct, count, raw_pct, s_thr, o_thr)
    min_n = max(6, min(20, int(n * 0.06)))

    for s_thr in score_grid:
        for o_thr in ofi_grid:
            m = (scores >= s_thr) & (ofi_signed >= o_thr)
            cnt = int(np.sum(m))
            if cnt < min_n:
                continue
            h_sum = float(np.sum(hits[m]))
            raw_pct = 100.0 * h_sum / cnt
            bayes_pct = 100.0 * (h_sum + 1.5) / (cnt + 3.0)
            if bayes_pct >= target_hit_pct or (cnt >= max(10, min_n) and raw_pct >= target_hit_pct):
                cand = (cnt, bayes_pct, raw_pct, s_thr, o_thr)
                if best_target is None or cand > best_target:
                    best_target = cand
            cand_fb = (bayes_pct, cnt, raw_pct, s_thr, o_thr)
            if best_fallback is None or cand_fb > best_fallback:
                best_fallback = cand_fb

    if best_target is not None:
        s_thr, o_thr, out_hit = best_target[3], best_target[4], round(best_target[2], 1)
    elif best_fallback is not None:
        s_thr = min(85.0, max(62.0, best_fallback[3]))
        o_thr = min(ofi_cap, max(0.03, best_fallback[4]))
        out_hit = round(best_fallback[2], 1)
    else:
        s_thr, o_thr, out_hit = 76.0, min(ofi_cap, 0.12), round(cur_hit, 1)

    if n < MIN_VER_SWITCH_SAMPLES:
        s_thr = min(s_thr, 74.0)
        o_thr = min(o_thr, 0.12)
    return s_thr, o_thr, out_hit


def _derive_bounded_params(
    market: str,
    X: np.ndarray,
    y_net_bp: np.ndarray,
    hits: np.ndarray,
    scores: np.ndarray | None = None,
    ofi_signed: np.ndarray | None = None,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
    cluster_weights: np.ndarray | None = None,
    live_hits: np.ndarray | None = None,
    live_nets: np.ndarray | None = None,
) -> dict:
    """Fit mistake-driven online policy on older 70%, gate on newest 30% OOS, and calibrate target precision."""
    n = len(y_net_bp)
    row = _default_policy_row(market)
    row["n_eval"] = int(n)
    if n == 0:
        return row

    sc_arr = scores if scores is not None else np.full(n, 75.0, dtype=float)
    of_arr = ofi_signed if ofi_signed is not None else np.clip(X[:, 3], -1.0, 1.0)
    cand_all = sc_arr >= 60.0
    if int(np.sum(cand_all)) >= 4:
        row["hit_rate_pct"] = round(float(np.mean(hits[cand_all]) * 100.0), 1)
        row["mean_net_bp"] = round(float(np.mean(y_net_bp[cand_all])), 2)
        row["n_mistakes"] = int(np.sum(hits[cand_all] < 0.5))
    else:
        row["hit_rate_pct"] = round(float(np.mean(hits) * 100.0), 1)
        row["mean_net_bp"] = round(float(np.mean(y_net_bp)), 2)
        row["n_mistakes"] = int(np.sum(hits < 0.5))
    # Calibrate target precision thresholds on the actionable execution tier so synthetic
    # negative counter-examples (`score 42..57`) never double-throttle `min_score_thr / min_ofi_thr`.
    exec_mask = sc_arr >= 72.0
    if int(np.sum(exec_mask)) >= 8:
        cal_sc, cal_of, cal_h = sc_arr[exec_mask], of_arr[exec_mask], hits[exec_mask]
    elif int(np.sum(cand_all)) >= 4:
        cal_sc, cal_of, cal_h = sc_arr[cand_all], of_arr[cand_all], hits[cand_all]
    else:
        cal_sc, cal_of, cal_h = sc_arr, of_arr, hits
    min_s, min_o, cal_hit = _calibrate_target_thresholds(
        cal_sc, cal_of, cal_h, target_hit_pct=target_hit_pct, market=market
    )
    row["min_score_thr"] = round(min(float(min_s), 78.0), 1)
    row["min_ofi_thr"] = round(min(float(min_o), 0.06), 3)
    row["oos_hit_pct"] = round(float(cal_hit), 1)

    # Closed-loop precision-floor controller tracks ONLY actual live outcomes (never synthetic replay rows).
    # Combines acute losing-streak circuit breaker with proportional precision shortfall tightening.
    lh = live_hits if live_hits is not None else np.empty(0, dtype=float)
    ln = live_nets if live_nets is not None else np.empty(0, dtype=float)
    recent_n = min(len(lh), 12)
    acute_caution = 0.0
    if recent_n >= 3:
        rec_hit = float(np.mean(lh[-recent_n:]))
        rec_net = float(np.mean(ln[-recent_n:]))
        if (recent_n >= 3 and rec_hit < 0.35 and rec_net < -5.0) or (recent_n >= 6 and rec_hit < 0.50 and rec_net < -2.0):
            max_caut = 6.0 if len(lh) < MIN_VER_SWITCH_SAMPLES else 12.0
            acute_caution = float(np.clip((-rec_net) * 0.35 + (0.55 - rec_hit) * 14.0, 3.0, max_caut))
    prec_caution = 0.0
    target_frac = float(target_hit_pct) / 100.0
    gap_roll = 0.0
    gap_fast = 0.0
    if len(lh) >= 6:
        roll_n = min(len(lh), 45)
        gap_roll = max(0.0, target_frac - float(np.mean(lh[-roll_n:])))
    if len(lh) >= 4:
        fast_n = min(len(lh), 12)
        gap_fast = max(0.0, (target_frac - 0.03) - float(np.mean(lh[-fast_n:])))
    eff_gap = max(gap_roll, 0.75 * gap_fast)
    if eff_gap > 0.01:
        net_drag = max(0.0, -float(np.mean(ln[-min(len(ln), 12):]))) if len(ln) > 0 else 0.0
        prec_caution = float(np.clip(eff_gap * 48.0 + net_drag * 0.20, 0.0, 14.0))
    row["caution_score"] = round(max(acute_caution, prec_caution), 1)

    if n < MIN_FIT_SAMPLES:
        return row

    # Chronological split: 70% train -> 30% out-of-sample gate (min 2 OOS samples)
    split = max(3, min(n - 2, round(n * 0.70)))
    X_tr, y_tr = X[:split], y_net_bp[:split]
    X_va, y_va = X[split:], y_net_bp[split:]
    h_va = hits[split:]
    sc_va = sc_arr[split:]
    of_va = of_arr[split:]
    cw_tr = cluster_weights[:split] if cluster_weights is not None else None

    theta_tr = _fit_ridge_trust_region(X_tr, y_tr, cluster_weights=cw_tr)
    pred_va = np.clip(X_va @ theta_tr, -TRUST_MAX_DELTA_Q_BP, TRUST_MAX_DELTA_Q_BP)

    cand_va = sc_va >= 60.0
    base_mean = float(np.mean(y_va[cand_va])) if int(np.sum(cand_va)) >= 2 else float(np.mean(y_va))
    keep_mask = (pred_va >= -1.5) & (sc_va >= min_s) & (of_va >= min_o)
    min_va_keep = max(4, min(12, int(len(h_va) * 0.05)))
    has_stat_va = int(np.sum(keep_mask)) >= min_va_keep
    if int(np.sum(keep_mask)) < 2:
        keep_mask = pred_va >= -1.5
    adap_mean = float(np.mean(y_va[keep_mask])) if np.any(keep_mask) else 0.0
    adap_hit = float(np.mean(h_va[keep_mask]) * 100.0) if np.any(keep_mask) else 0.0
    if has_stat_va:
        row["oos_hit_pct"] = round(float(adap_hit), 1)
    corr_term = float(np.mean(np.sign(pred_va) * y_va))
    oos_lift = round(adap_mean - base_mean, 2)
    row["oos_lift_bp"] = oos_lift

    # Strict OOS gate: never adopt a policy with negative OOS lift or losing OOS expectancy
    if (
        oos_lift >= 0.0
        and (adap_mean >= base_mean or corr_term > 0.0)
        and adap_mean > 0.0
        and acute_caution < 4.0
    ):
        theta_full = _fit_ridge_trust_region(X, y_net_bp, cluster_weights=cluster_weights)
        max_snell_up = 4.0 if row["oos_hit_pct"] >= target_hit_pct else 0.0
        snell_shift = float(np.clip(-theta_full[1] * 0.45, -6.0, max_snell_up))
        w_vwap = float(np.clip(1.0 + theta_full[2] * 0.045, 0.70, 1.40))
        w_ofi = float(np.clip(1.0 + theta_full[3] * 0.045, 0.70, 1.40))

        row["status"] = "ADOPTED"
        row["snell_thr_bp"] = round(float(np.clip(BASE_SNELL_THR_BP + snell_shift, 7.0, 24.0)), 1)
        row["w_vwap"] = round(w_vwap, 3)
        row["w_ofi"] = round(w_ofi, 3)
        row["theta"] = [round(float(v), 4) for v in theta_full]

        pred_all = np.clip(X @ theta_full, -TRUST_MAX_DELTA_Q_BP, TRUST_MAX_DELTA_Q_BP)
        pol_keep = (pred_all >= -1.5) & (sc_arr >= row["min_score_thr"]) & (of_arr >= row["min_ofi_thr"])
        if int(np.sum(pol_keep)) >= 4:
            row["hit_rate_pct"] = round(float(np.mean(hits[pol_keep]) * 100.0), 1)
            row["mean_net_bp"] = round(float(np.mean(y_net_bp[pol_keep])), 2)
        if row["mean_net_bp"] <= 0.0:
            row["status"] = "ANCHOR"
            row["snell_thr_bp"] = BASE_SNELL_THR_BP
            row["w_vwap"] = 1.0
            row["w_ofi"] = 1.0
            row["theta"] = [0.0, 0.0, 0.0, 0.0, 0.0]
    else:
        row["status"] = "ANCHOR"

    return row


def reconcile_bandit_counterfactuals(intraday_db: str | None = None) -> int:
    """Evaluate +60m counterfactual outcomes on RL-throttled WAIT decisions in `live_bandit_log`.

    Prevents selection bias: if throttled signals start winning >=70% over +60m,
    `_compute_mistake_guards` automatically relaxes the throttle early.
    """
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return 0
    ensure_online_rl_schema(target)
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_bandit_log") or not _has_table(con, "bars_1m"):
            return 0
        try:
            pending = con.execute(
                "SELECT id, recorded_at, asset, side, price FROM live_bandit_log "
                "WHERE cf_hit_60m IS NULL AND side != 0 "
                "AND (reason LIKE 'RL %' OR arm = 'WAIT_PATIENCE') "
                "ORDER BY id DESC LIMIT 200"
            ).fetchall()
        except sqlite3.Error:
            return 0

    if not pending:
        return 0

    updates = []
    with closing(li.connect_intraday(target, ro=True)) as con:
        for bid, rec_at, asset, side, px in pending:
            if not px or float(px) <= 0:
                continue
            try:
                t0 = datetime.fromisoformat(str(rec_at))
                if t0.tzinfo is None:
                    t0 = t0.replace(tzinfo=UTC)
            except ValueError:
                continue
            t60 = (t0 + timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t60_max = (t0 + timedelta(minutes=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
            row60 = con.execute(
                "SELECT close FROM bars_1m WHERE asset = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC LIMIT 1",
                (asset, t60, t60_max),
            ).fetchone()
            if row60 and row60[0]:
                r60 = round(float(side) * (float(row60[0]) / float(px) - 1.0) * 10000.0, 2)
                h60 = 1 if r60 > 0 else 0
                updates.append((r60, h60, bid))

    if not updates:
        return 0

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        con.executemany(
            "UPDATE live_bandit_log SET cf_ret_60m_bp = ?, cf_hit_60m = ? WHERE id = ?",
            updates,
        )
        con.commit()
    return len(updates)


def _load_cf_healed_keys(intraday_db: str, now_dt: datetime) -> set[tuple[str, str]]:
    """Return `(scope_type, scope_key)` pairs whose recent throttled counterfactuals won >=70% (n>=3)."""
    healed: set[tuple[str, str]] = set()
    cutoff = (now_dt - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(li.connect_intraday(intraday_db, ro=True)) as con:
        if not _has_table(con, "live_bandit_log"):
            return healed
        try:
            rows = con.execute(
                "SELECT asset, market, side, cf_ret_60m_bp, cf_hit_60m FROM live_bandit_log "
                "WHERE cf_hit_60m IS NOT NULL AND recorded_at >= ? AND reason LIKE 'RL %'",
                (cutoff,),
            ).fetchall()
        except sqlite3.Error:
            return healed

    by_scope: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for asset, mkt, side, r60, h60 in rows:
        a = str(asset or "").upper()
        m = str(mkt or "US").upper()
        s_lbl = "LONG" if int(side or 0) > 0 else "SHORT"
        by_scope.setdefault(("ASSET", a), []).append((float(r60 or 0.0), int(h60 or 0)))
        by_scope.setdefault(("MKT_SIDE", f"{m}:{s_lbl}"), []).append((float(r60 or 0.0), int(h60 or 0)))

    for k, vals in by_scope.items():
        if len(vals) >= 3:
            hr = sum(v[1] for v in vals) / len(vals)
            mean_bp = sum(v[0] for v in vals) / len(vals)
            if hr >= 0.70 and mean_bp > 0.0:
                healed.add(k)
    return healed


def _compute_mistake_guards(
    records: list[tuple],
    now_iso: str,
    cf_healed: set[tuple[str, str]] | None = None,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
) -> tuple[list[tuple], int, int]:
    """Build time-decaying per-asset and per-(market, side) soft throttle guards.

    Never permanently disables a market/side: guards automatically decay after a short
    cooldown (1.5h for market-side, 2.5h for single asset) and aggregate simultaneous
    entries sharing the same `bucket_ts` into one bucket-level observation for `MKT_SIDE`
    so a single correlated crypto/FX shakeout cannot paralyze an entire market side.
    Each record is `(asset, market, side, net_bp, hit_v, recorded_at[, bucket_ts])`.
    """
    try:
        now_dt = datetime.fromisoformat(now_iso)
    except ValueError:
        now_dt = datetime.now(UTC)

    by_asset: dict[str, list[tuple[float, float, str]]] = {}
    by_mside_buckets: dict[str, dict[str, list[tuple[float, float, str]]]] = {}
    for rec in records:
        asset, mkt, side, net_bp, hit_v, rec_at = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]
        raw_b = rec[6] if len(rec) > 6 and rec[6] else rec_at
        b_key = str(raw_b or rec_at or "")[:16]
        by_asset.setdefault(asset, []).append((net_bp, hit_v, rec_at))
        s_lbl = "LONG" if side > 0 else "SHORT"
        ms_key = f"{mkt}:{s_lbl}"
        by_mside_buckets.setdefault(ms_key, {}).setdefault(b_key, []).append((net_bp, hit_v, rec_at))

    # Collapse simultaneous correlated entries within the same bucket into one MKT_SIDE vote
    by_mside: dict[str, list[tuple[float, float, str]]] = {}
    for ms_key, bmap in by_mside_buckets.items():
        agg_list: list[tuple[float, float, str]] = []
        for b_key in sorted(bmap.keys()):
            bvals = bmap[b_key]
            b_net = float(np.mean([v[0] for v in bvals]))
            b_hit = 1.0 if float(np.mean([v[1] for v in bvals])) >= 0.5 else 0.0
            b_rec = max(str(v[2] or "") for v in bvals)
            agg_list.append((b_net, b_hit, b_rec))
        by_mside[ms_key] = agg_list

    guard_rows: list[tuple] = []
    n_blk_assets = 0
    n_blk_sides = 0

    for scope_type, bucket in (("ASSET", by_asset), ("MKT_SIDE", by_mside)):
        ttl_hours = 1.5 if scope_type == "MKT_SIDE" else 2.5
        for key, vals in sorted(bucket.items()):
            recent = vals[-10:] if scope_type == "MKT_SIDE" else vals[-12:]
            n_ev = len(recent)
            hits_arr = [v[1] for v in recent]
            nets_arr = [v[0] for v in recent]
            last_ts_str = recent[-1][2] if recent else ""
            age_hours = 0.0
            if last_ts_str:
                try:
                    last_dt = datetime.fromisoformat(str(last_ts_str))
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=UTC)
                    age_hours = max(0.0, (now_dt - last_dt).total_seconds() / 3600.0)
                except ValueError:
                    age_hours = 0.0

            n_hits = int(sum(1 for h in hits_arr if h >= 0.5))
            n_misses = n_ev - n_hits
            consec_losses = 0
            for h in reversed(hits_arr):
                if h < 0.5:
                    consec_losses += 1
                else:
                    break
            hr_pct = round(100.0 * n_hits / max(1, n_ev), 1)
            mean_bp = round(float(np.mean(nets_arr)), 2)

            blocked = 0
            penalty = 0.0
            reason = ""
            # Auto-decay: clear throttle if >= ttl_hours elapsed OR counterfactuals proved >=70% wins
            if age_hours < ttl_hours and (scope_type, key) not in (cf_healed or set()):
                if scope_type == "MKT_SIDE":
                    if n_ev >= 3 and hr_pct < 38.0 and mean_bp < -3.0:
                        blocked = 1
                        penalty = 12.0
                        reason = f"Strict throttle (high-OFI only, auto-resets in {max(0.5, ttl_hours - age_hours):.1f}h): {n_hits}/{n_ev} ({hr_pct:.0f}%, {mean_bp:+.1f} bp)"
                        n_blk_sides += 1
                    elif n_ev >= 6 and hr_pct < max(52.0, float(target_hit_pct) - 18.0) and mean_bp < -0.5:
                        blocked = 1
                        penalty = 10.0
                        reason = f"Precision throttle ({hr_pct:.0f}% vs {target_hit_pct:.0f}% target, auto-resets in {max(0.5, ttl_hours - age_hours):.1f}h): {n_hits}/{n_ev} ({mean_bp:+.1f} bp)"
                        n_blk_sides += 1
                    elif n_ev >= 5 and (hr_pct < max(58.0, float(target_hit_pct) - 10.0) or mean_bp < 0.0):
                        penalty = round(float(np.clip((float(target_hit_pct) - hr_pct) * 0.38, 3.0, 9.0)), 1)
                        reason = f"Side caution ({hr_pct:.0f}% vs {target_hit_pct:.0f}% target, {mean_bp:+.1f} bp)"
                    elif n_ev >= 4 and hr_pct < 50.0 and mean_bp < 0.0:
                        penalty = 6.0
                        reason = f"Side caution: {hr_pct:.0f}% ({mean_bp:+.1f} bp)"
                else:
                    if consec_losses >= 2 and mean_bp < 0.0:
                        blocked = 1
                        penalty = 10.0
                        reason = f"Cooldown ({consec_losses} losses, auto-resets in {max(0.5, ttl_hours - age_hours):.1f}h, {mean_bp:+.1f} bp)"
                        n_blk_assets += 1
                    elif n_ev >= 3 and hr_pct < 45.0 and mean_bp < 0.0:
                        blocked = 1
                        penalty = 9.0
                        reason = f"Low asset accuracy {n_hits}/{n_ev} ({hr_pct:.0f}%, auto-resets in {max(0.5, ttl_hours - age_hours):.1f}h)"
                        n_blk_assets += 1
                    elif consec_losses == 1 and mean_bp < -10.0:
                        penalty = 5.0
                        reason = f"Recent miss ({mean_bp:+.1f} bp)"

            guard_rows.append((
                scope_type,
                key,
                now_iso,
                n_ev,
                n_hits,
                n_misses,
                consec_losses,
                hr_pct,
                mean_bp,
                blocked,
                round(penalty, 1),
                reason,
            ))

    return guard_rows, n_blk_assets, n_blk_sides


def _load_conviction_map(intraday_db: str) -> dict[tuple[str, str], int]:
    """Load signed causal `(asset, YYYY-MM-DD) -> int` conviction from modern calibrated models.

    Uses `session_timing_log`, `session_split_all`, and `hourly_recommendations_log` when present;
    falls back to `prediction_log` only if neither modern session table exists.
    """
    votes: dict[tuple[str, str], int] = {}
    mkt_db = os.path.join(os.path.dirname(os.path.abspath(intraday_db)), "market.db")
    if not os.path.exists(mkt_db):
        return {}
    try:
        from pathlib import Path

        uri = Path(mkt_db).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as con:
            tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            has_modern = False
            if "session_timing_log" in tbls:
                has_modern = True
                for dt, a, pos, act in con.execute(
                    "SELECT date, asset, pos, action FROM session_timing_log "
                    "WHERE pos != 0 AND (action LIKE 'ENTER%' OR action = 'HOLD')"
                ):
                    w = 3 if str(act or "").startswith("ENTER") else 2
                    k = (str(a).upper(), str(dt)[:10])
                    votes[k] = votes.get(k, 0) + (w if int(pos) > 0 else -w)
            if "session_split_all" in tbls:
                cols = {r[1] for r in con.execute("PRAGMA table_info(session_split_all)").fetchall()}
                if "strong" in cols:
                    has_modern = True
                    for dt, a, sd, st in con.execute(
                        "SELECT date, asset, side, strong FROM session_split_all "
                        "WHERE target IN ('day', 'intraday', 'overnight') AND side IN ('BUY', 'SELL')"
                    ):
                        k = (str(a).upper(), str(dt)[:10])
                        w = 3 if int(st or 0) == 1 else 1
                        votes[k] = votes.get(k, 0) + (w if str(sd).upper() == "BUY" else -w)
            if "hourly_recommendations_log" in tbls:
                for dt, a, sd, cons in con.execute(
                    "SELECT date, asset, side, consensus FROM hourly_recommendations_log WHERE side != 0"
                ):
                    w = 2 if ("RL " in str(cons or "") or "STRONG" in str(cons or "")) else 1
                    k = (str(a).upper(), str(dt)[:10])
                    votes[k] = votes.get(k, 0) + (w if int(sd) > 0 else -w)
            if not has_modern and "prediction_log" in tbls:
                cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)").fetchall()}
                sc = "COALESCE(sig_shown, signal)" if "sig_shown" in cols else "signal"
                for dt, a, sd in con.execute(
                    f"SELECT date, asset, {sc} FROM prediction_log WHERE {sc} IN ('BUY', 'SELL')"
                ):
                    k = (str(a).upper(), str(dt)[:10])
                    votes[k] = votes.get(k, 0) + (1 if str(sd).upper() == "BUY" else -1)
    except Exception:
        return {}
    return {k: v for k, v in votes.items() if v != 0}


def _load_ml_bias_map(intraday_db: str) -> dict[tuple[str, str], int]:
    """Load causal `(asset, YYYY-MM-DD) -> +1|-1` multi-model consensus bias from sibling `market.db`."""
    conv = _load_conviction_map(intraday_db)
    return {k: (1 if v > 0 else -1) for k, v in conv.items() if v != 0}


def _build_causal_bias_index(ml_bias: dict[tuple[str, str], int]) -> dict[str, list[tuple[str, int]]]:
    by_a: dict[str, list[tuple[str, int]]] = {}
    for (a, d), s in ml_bias.items():
        by_a.setdefault(a, []).append((d, s))
    for arr in by_a.values():
        arr.sort()
    return by_a


def _lookup_causal_conviction(by_a: dict[str, list[tuple[str, int]]], asset_up: str, day_str: str) -> int:
    """Strictly causal as-of signed conviction lookup: prefer prior closed session `d < day_str` within 4 days."""
    import bisect

    arr = by_a.get(asset_up)
    if not arr:
        return 0
    dates = [x[0] for x in arr]
    idx = bisect.bisect_left(dates, day_str) - 1
    if idx < 0:
        idx_eq = bisect.bisect_right(dates, day_str) - 1
        if idx_eq >= 0 and dates[idx_eq] == day_str:
            return int(arr[idx_eq][1])
        return 0
    d_sig, val = arr[idx]
    try:
        if (datetime.fromisoformat(day_str) - datetime.fromisoformat(d_sig)).days > 4:
            return 0
    except ValueError:
        return 0
    return int(val)


def _lookup_causal_bias(by_a: dict[str, list[tuple[str, int]]], asset_up: str, day_str: str) -> int:
    """Strictly causal as-of directional sign lookup (`+1`, `-1`, or `0`)."""
    v = _lookup_causal_conviction(by_a, asset_up, day_str)
    return 1 if v > 0 else (-1 if v < 0 else 0)


# ---------------------------------------------------------------------------
# Calibrated Microstructure Execution Probability Ensemble (LIVE_ENGINE_VER=8)
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_EXEC_PROB_DIR = os.path.join(BASE_DIR, "models", "rl")
LIVE_EXEC_CB_PATH = os.path.join(LIVE_EXEC_PROB_DIR, "live_exec_prob.cbm")
LIVE_EXEC_LGB_PATH = os.path.join(LIVE_EXEC_PROB_DIR, "live_exec_lgb.txt")
LIVE_EXEC_LR_PATH = os.path.join(LIVE_EXEC_PROB_DIR, "live_exec_lr.json")

MKT_ID_MAP = {
    "CRYPTO": 0,
    "US": 1,
    "RUS": 2,
    "COMMOD": 3,
    "FOREX": 4,
    "ETFS": 5,
    "EU": 6,
    "INDICES": 7,
}

_EXEC_PROB_CACHE: dict[str, object] = {"sig": None, "cb": None, "lgb": None, "lr": None}


def adjust_prob_for_horizon(
    p_base: float,
    feat_vec: list[float] | np.ndarray | None,
    horizon_min: int,
    meta: dict | None,
) -> float:
    """Blend base 60m probability with a horizon-specific pure-NumPy logistic head when calibrated."""
    h_m = int(horizon_min or 60)
    if h_m >= 60 or not isinstance(meta, dict):
        return float(p_base)
    hlr_map = meta.get("horizon_lr")
    if not isinstance(hlr_map, dict):
        return float(p_base)
    h_cfg = hlr_map.get(str(h_m))
    if not isinstance(h_cfg, dict) or feat_vec is None:
        return float(p_base)
    try:
        X_sub = np.asarray(feat_vec, dtype=np.float64).ravel()[1:]
        coef = np.asarray(h_cfg["coef"], dtype=np.float64)
        mu = np.asarray(h_cfg["scaler_mean"], dtype=np.float64)
        sc = np.asarray(h_cfg["scaler_scale"], dtype=np.float64)
        if len(X_sub) != len(coef):
            return float(p_base)
        sc = np.where(sc > 1e-12, sc, 1.0)
        z = float(np.clip(np.dot((X_sub - mu) / sc, coef) + float(h_cfg["intercept"]), -30.0, 30.0))
        p_h = 1.0 / (1.0 + math.exp(-z))
        w_h = float(h_cfg.get("blend_w_h", 0.65))
        return float(np.clip(w_h * p_h + (1.0 - w_h) * float(p_base), 0.0, 1.0))
    except Exception:
        return float(p_base)


def exec_prob_threshold(
    market: str,
    target_precision: float = DEFAULT_TARGET_PRECISION_PCT,
    meta: dict | None = None,
    is_weekend: bool = False,
    now_utc: datetime | None = None,
    horizon_min: int = 60,
) -> float:
    """Resolve calibrated probability threshold for `market`, `horizon_min`, and `target_precision`."""
    tp = float(target_precision)
    mkt_up = str(market or "US").upper()
    h_m = int(horizon_min or 60)

    def _interp_curve(curve: dict) -> float:
        key_exact = str(round(tp))
        if key_exact in curve:
            return float(curve[key_exact])
        pts = sorted((float(k), float(v)) for k, v in curve.items())
        return float(np.interp(tp, [p[0] for p in pts], [p[1] for p in pts]))

    h_map = (meta or {}).get("horizon_thresholds") if isinstance(meta, dict) else None
    mkt_map = (meta or {}).get("market_thresholds") if isinstance(meta, dict) else None
    used_market_curve = bool(isinstance(mkt_map, dict) and isinstance(mkt_map.get(mkt_up), dict) and mkt_map[mkt_up])
    used_horizon_curve = bool(h_m < 60 and isinstance(h_map, dict) and isinstance(h_map.get(str(h_m)), dict) and h_map[str(h_m)])

    if used_market_curve:
        mkt_thr = _interp_curve(mkt_map[mkt_up])
    elif meta and isinstance(meta.get("calibrated_thresholds"), dict) and meta["calibrated_thresholds"]:
        mkt_thr = _interp_curve(meta["calibrated_thresholds"])
    else:
        anchors_tp = [75.0, 80.0, 85.0, 90.0]
        anchors_th = [0.710, 0.735, 0.760, 0.815]
        mkt_thr = float(np.interp(tp, anchors_tp, anchors_th))

    if used_horizon_curve:
        h_thr = _interp_curve(h_map[str(h_m)])
        # Never let a sub-horizon curve bypass the market's calibrated risk floor
        base_thr = max(h_thr, mkt_thr - 0.025) if used_market_curve else h_thr
    else:
        base_thr = mkt_thr

    if not used_market_curve and not used_horizon_curve and mkt_up in ("RUS", "EU") and not (
        isinstance(mkt_map, dict) and mkt_up in mkt_map
    ):
        base_thr += 0.012
    if mkt_up == "RUS" and is_weekend:
        base_thr += 0.035
    if mkt_up == "CRYPTO" and is_weekend:
        base_thr += 0.024 if h_m <= 15 else 0.016

    if now_utc is not None:
        mins_utc = int(now_utc.hour) * 60 + int(now_utc.minute)
        if mkt_up in ("FOREX", "COMMOD") and (mins_utc >= 22 * 60 + 50 or mins_utc <= 45):
            base_thr += 0.028  # rollover spread expansion guard
        elif mkt_up in ("EU", "FOREX") and (7 * 60 <= mins_utc <= 7 * 60 + 20):
            base_thr += 0.020  # European cash open auction guard
        elif mkt_up in ("US", "INDICES") and (14 * 60 + 30 <= mins_utc <= 14 * 60 + 42):
            base_thr += 0.018  # NY cash open auction guard

    lo_clip = 0.64
    return round(float(np.clip(base_thr, lo_clip, 0.94)), 4)


def simulate_dynamic_60m_exit(
    px: float,
    side: int,
    mkt: str,
    swing: float,
    hi_w: np.ndarray,
    lo_w: np.ndarray,
    cl_w: np.ndarray,
    ofi3_w: np.ndarray | None = None,
    ofi5_w: np.ndarray | None = None,
    peff_entry: float = 0.5,
    tp_mult: float = 1.0,
    horizon_min: int = 60,
) -> tuple[float, int, float, str]:
    """Simulate causal dynamic exit with Early Scratch, Breakeven Ratchet, and Momentum Runner.

    Supports sub-hourly scalp horizons (`5`, `15`, `30`, `60` minutes).
    Returns `(ret_bp, hit_01, exit_price, exit_tag)`.
    """
    n_w = len(cl_w)
    if px <= 0.0 or n_w == 0:
        return 0.0, 0, float(px), "FLAT"

    q = 1.0 if int(side) >= 0 else -1.0
    mkt_up = str(mkt or "US").upper()
    h_m = int(horizon_min or 60)
    fric_bp = MARKET_FRICTION_BP.get(mkt_up, 3.0)
    is_fx = mkt_up == "FOREX"
    if h_m <= 5:
        tp_scale_h, sl_scale_h = 0.48, 0.72
        fric_mult, min_tp_floor, min_sl_floor = 1.15, (2.8 if is_fx else 4.5), (0.0014 if is_fx else 0.0026)
        scratch_hi, be_start = 3, 4
    elif h_m <= 15:
        tp_scale_h, sl_scale_h = 0.68, 0.84
        fric_mult, min_tp_floor, min_sl_floor = 1.35, (3.3 if is_fx else 5.5), (0.0016 if is_fx else 0.0030)
        scratch_hi, be_start = 8, 10
    elif h_m <= 30:
        tp_scale_h, sl_scale_h = 0.84, 0.93
        fric_mult, min_tp_floor, min_sl_floor = 1.50, (3.8 if is_fx else 6.0), (0.0017 if is_fx else 0.0033)
        scratch_hi, be_start = 15, 18
    else:
        tp_scale_h, sl_scale_h = 1.0, 1.0
        fric_mult, min_tp_floor, min_sl_floor = 1.60, (4.0 if is_fx else 6.5), (0.0018 if is_fx else 0.0035)
        scratch_hi, be_start = 24, 32

    sw_frac = max(float(swing) / px, 0.0007 if is_fx else 0.0015)

    tp_d = float(np.clip(0.50 * tp_scale_h * sw_frac * float(np.clip(tp_mult, 0.75, 1.35)), max(fric_bp * fric_mult, min_tp_floor) / 10000.0, 0.016))
    sl_d = float(np.clip(2.05 * sl_scale_h * sw_frac, min_sl_floor, 0.035))
    runner_cap = float(np.clip(1.65 * sw_frac, tp_d * 1.35, 0.028))
    trail_gap = float(np.clip(0.30 * sw_frac, 0.0005, 0.008))

    stop_px = px * (1.0 - q * sl_d)
    targ_px = px * (1.0 + q * tp_d)

    runner_active = False
    peak_ret = 0.0
    max_fav_ret = 0.0
    be_active = False

    for t in range(n_w):
        hi_v = float(hi_w[t])
        lo_v = float(lo_w[t])
        cl_v = float(cl_w[t])
        if q > 0.0:
            fav_ret = (hi_v / px) - 1.0
            adv_ret = (lo_v / px) - 1.0
            cl_ret = (cl_v / px) - 1.0
        else:
            fav_ret = 1.0 - (lo_v / px)
            adv_ret = 1.0 - (hi_v / px)
            cl_ret = 1.0 - (cl_v / px)
        max_fav_ret = max(max_fav_ret, fav_ret)

        # 1. Hard stop-loss check first (conservative ordering)
        if adv_ret <= -sl_d:
            return round(-sl_d * 10000.0, 2), 0, stop_px, "SL"

        o3_s = q * float(ofi3_w[t]) if (ofi3_w is not None and t < len(ofi3_w)) else 0.0
        o5_s = q * float(ofi5_w[t]) if (ofi5_w is not None and t < len(ofi5_w)) else 0.0

        # 2. Trailing runner management after TP1 touch on strong momentum
        if runner_active:
            peak_ret = max(peak_ret, fav_ret)
            if fav_ret >= runner_cap:
                return round(runner_cap * 10000.0, 2), 1, px * (1.0 + q * runner_cap), "TRAIL_CAP"
            trail_floor = max(tp_d * 0.90, peak_ret - trail_gap)
            # Hard breakeven floor prevents a TP1+ runner from turning into a loss
            if adv_ret <= 0.0:
                exit_r = min(0.0, cl_ret)
                return round(exit_r * 10000.0, 2), 0, px * (1.0 + q * exit_r), "TRAIL_TP"
            if cl_ret <= trail_floor:
                return round(cl_ret * 10000.0, 2), (1 if cl_ret > 0.0 else 0), cl_v, "TRAIL_TP"
            continue

        # 3. TP1 touch: enter momentum runner if flow & close confirm, else bank TP1
        if fav_ret >= tp_d:
            if (
                peff_entry >= 0.45
                and ofi3_w is not None
                and o3_s >= 0.18
                and o5_s >= 0.12
                and cl_ret >= 0.80 * tp_d
            ):
                runner_active = True
                peak_ret = fav_ret
                if fav_ret >= runner_cap:
                    return round(runner_cap * 10000.0, 2), 1, px * (1.0 + q * runner_cap), "TRAIL_CAP"
                continue
            return round(tp_d * 10000.0, 2), 1, targ_px, "TP"

        # 4. Early scratch when order flow breaks hard against an underwater entry
        if 4 <= t <= scratch_hi and ofi3_w is not None and (-0.55 * sl_d <= cl_ret <= -0.18 * sl_d):
            prev_cl = float(cl_w[max(0, t - 5)])
            mom5_s = q * (cl_v / max(prev_cl, 1e-12) - 1.0)
            if o3_s <= -0.18 and o5_s <= -0.12 and mom5_s <= -0.0004:
                return round(cl_ret * 10000.0, 2), (1 if cl_ret > 0.0 else 0), cl_v, "SCRATCH"

        # 5. Late breakeven ratchet (if trade reached >= 60% of TP1)
        if t >= be_start and max_fav_ret >= 0.60 * tp_d:
            be_active = True
        if be_active and adv_ret <= 0.00005:
            return 0.5, 1, px * (1.0 + q * 0.00005), "BE_STOP"

    final_ret_bp = round(q * (float(cl_w[-1]) / px - 1.0) * 10000.0, 2)
    return final_ret_bp, (1 if final_ret_bp > 0.0 else 0), float(cl_w[-1]), "CLOSE"


def build_live_exec_feature_vec(
    market: str,
    side: int,
    vz: float,
    o3: float,
    o5: float,
    o15: float,
    o30: float,
    bar_clv: float,
    r2_bp: float,
    r5_bp: float,
    r15_bp: float,
    r60_bp: float,
    rsi_14m: float,
    path_eff: float,
    loc_in_day: float,
    mk5_bp: float,
    mk15_bp: float,
    mk60_bp: float,
    br15: float,
    br60: float,
    conv: int,
    raw_sw_bp: float,
    wait_bp: float,
    *,
    lead_imp_bp: float = 0.0,
    lag_gap_bp: float = 0.0,
    micro_edge_bp: float = 0.0,
    signed_vpin: float = 0.0,
    include_extended: bool = False,
) -> list[float]:
    """Build 23-dim base (or 27-dim extended with lead-lag, microprice, VPIN) feature vector."""
    q = 1.0 if int(side) >= 0 else -1.0
    mkt_up = str(market or "US").upper()
    fric = MARKET_FRICTION_BP.get(mkt_up, 3.0)
    rsi_s = float(rsi_14m) if q > 0 else (100.0 - float(rsi_14m))
    q_loc = float(loc_in_day) if q > 0 else (1.0 - float(loc_in_day))
    vec = [
        float(MKT_ID_MAP.get(mkt_up, 1)),
        float(np.clip(vz, -4.0, 4.0)),
        float(np.clip(q * o3, -1.0, 1.0)),
        float(np.clip(q * o5, -1.0, 1.0)),
        float(np.clip(q * o15, -1.0, 1.0)),
        float(np.clip(q * o30, -1.0, 1.0)),
        float(np.clip(q * bar_clv, -1.0, 1.0)),
        float(np.clip(q * r2_bp, -120.0, 120.0)),
        float(np.clip(q * r5_bp, -180.0, 180.0)),
        float(np.clip(q * r15_bp, -300.0, 300.0)),
        float(np.clip(q * r60_bp, -600.0, 600.0)),
        float(np.clip(rsi_s, 0.0, 100.0)),
        float(np.clip(path_eff, 0.0, 1.0)),
        float(np.clip(q_loc, 0.0, 1.0)),
        float(np.clip(q * mk5_bp, -150.0, 150.0)),
        float(np.clip(q * mk15_bp, -250.0, 250.0)),
        float(np.clip(q * mk60_bp, -450.0, 450.0)),
        float(np.clip(q * br15, -1.0, 1.0)),
        float(np.clip(q * br60, -1.0, 1.0)),
        float(np.clip(q * float(conv), -15.0, 15.0)),
        float(min(abs(int(conv)), 15)),
        float(np.clip(float(raw_sw_bp) / max(fric, 1.0), 0.0, 40.0)),
        float(np.clip(float(wait_bp), -80.0, 80.0)),
    ]
    if include_extended:
        vec.extend([
            float(np.clip(q * float(lead_imp_bp), -150.0, 150.0)),
            float(np.clip(q * float(lag_gap_bp), -150.0, 150.0)),
            float(np.clip(q * float(micro_edge_bp), -25.0, 25.0)),
            float(np.clip(q * float(signed_vpin), -1.0, 1.0)),
        ])
    return vec


def _align_exec_matrix(X_all: np.ndarray, n_features: int) -> np.ndarray:
    X = np.nan_to_num(np.asarray(X_all, dtype=np.float32), nan=0.0)
    if X.ndim == 1:
        X = X[None, :]
    cur_d = X.shape[1]
    if cur_d == n_features:
        return X
    if cur_d > n_features:
        return X[:, :n_features]
    pad = np.zeros((X.shape[0], n_features - cur_d), dtype=np.float32)
    return np.concatenate([X, pad], axis=1)


def _predict_lr_from_meta(X_all: np.ndarray, lr_meta: dict) -> np.ndarray:
    """Pure-NumPy inference for standardized L2 logistic regression on columns `1..D-1`."""
    coef = np.asarray(lr_meta["coef"], dtype=np.float64)
    n_feat = int(lr_meta.get("n_features") or (len(coef) + 1))
    X_al = _align_exec_matrix(X_all, n_feat)
    X_sub = np.asarray(X_al[:, 1:], dtype=np.float64)
    mu = np.asarray(lr_meta["scaler_mean"], dtype=np.float64)
    sc = np.asarray(lr_meta["scaler_scale"], dtype=np.float64)
    sc = np.where(sc > 1e-12, sc, 1.0)
    intercept = float(lr_meta["intercept"])
    z = np.clip((X_sub - mu) / sc @ coef + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _load_exec_prob_bundle():
    """Load cached `(CatBoostClassifier, lgb_booster_or_None, lr_meta_dict)` or `(None, None, None)`."""
    if not (os.path.exists(LIVE_EXEC_CB_PATH) and os.path.exists(LIVE_EXEC_LR_PATH)):
        return None, None, None
    lgb_mtime = os.path.getmtime(LIVE_EXEC_LGB_PATH) if os.path.exists(LIVE_EXEC_LGB_PATH) else 0.0
    sig = (os.path.getmtime(LIVE_EXEC_CB_PATH), os.path.getmtime(LIVE_EXEC_LR_PATH), lgb_mtime)
    if _EXEC_PROB_CACHE["sig"] == sig and _EXEC_PROB_CACHE["cb"] is not None:
        return _EXEC_PROB_CACHE["cb"], _EXEC_PROB_CACHE["lgb"], _EXEC_PROB_CACHE["lr"]
    try:
        from catboost import CatBoostClassifier

        with open(LIVE_EXEC_LR_PATH, encoding="utf-8") as fh:
            lr_meta = json.load(fh)
        cb = CatBoostClassifier()
        cb.load_model(LIVE_EXEC_CB_PATH)
        lgb_b = None
        if lgb_mtime > 0.0 and float(lr_meta.get("blend_w_lgb", 0.0)) > 0.0:
            try:
                import lightgbm as lgb

                with open(LIVE_EXEC_LGB_PATH, encoding="utf-8") as fh:
                    lgb_str = fh.read()
                lgb_b = lgb.Booster(model_str=lgb_str)
            except Exception:
                lgb_b = None
        _EXEC_PROB_CACHE["sig"] = sig
        _EXEC_PROB_CACHE["cb"] = cb
        _EXEC_PROB_CACHE["lgb"] = lgb_b
        _EXEC_PROB_CACHE["lr"] = lr_meta
        return cb, lgb_b, lr_meta
    except Exception:
        return None, None, None


def _blend_exec_probs(
    X: np.ndarray,
    cb,
    lgb_b,
    lr_meta: dict,
    tcn_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Blend LR + CatBoost + optional LightGBM + optional causal 1D-TCN probabilities."""
    n_feat = int(lr_meta.get("n_features") or (len(lr_meta["coef"]) + 1))
    X_al = _align_exec_matrix(X, n_feat)
    w_lr = float(lr_meta.get("blend_w_lr", 0.25))
    w_cb = float(lr_meta.get("blend_w_cb", 0.45))
    w_lgb = float(lr_meta.get("blend_w_lgb", 0.0)) if lgb_b is not None else 0.0
    w_tcn = float(lr_meta.get("blend_w_tcn", 0.0)) if tcn_probs is not None else 0.0
    w_sum = max(w_lr + w_cb + w_lgb + w_tcn, 1e-9)
    p = (w_lr / w_sum) * _predict_lr_from_meta(X_al, lr_meta) + (w_cb / w_sum) * cb.predict_proba(X_al)[:, 1]
    if lgb_b is not None and w_lgb > 0.0:
        p = p + (w_lgb / w_sum) * np.asarray(lgb_b.predict(X_al, num_threads=1), dtype=np.float64).ravel()
    if tcn_probs is not None and w_tcn > 0.0:
        p = p + (w_tcn / w_sum) * np.asarray(tcn_probs, dtype=np.float64).ravel()
    return np.clip(p, 0.0, 1.0)


def score_live_exec_prob(
    feat_vec: list[float],
    tcn_prob: float | None = None,
) -> tuple[float | None, dict | None]:
    """Score one feature vector with the cached 4-head execution probability ensemble."""
    cb, lgb_b, lr_meta = _load_exec_prob_bundle()
    if cb is None or lr_meta is None:
        return None, None
    try:
        X = np.asarray([feat_vec], dtype=np.float32)
        tp_arr = np.array([float(tcn_prob)], dtype=np.float64) if tcn_prob is not None else None
        p_val = float(_blend_exec_probs(X, cb, lgb_b, lr_meta, tcn_probs=tp_arr)[0])
        return p_val, lr_meta
    except Exception:
        return None, None


def _calibrate_prob_cutoff_on_oos(
    p_va: np.ndarray,
    y_va: np.ndarray,
    ts_va: list[str],
    assets_va: list[str],
    mkts_va: list[str],
    sides_va: list[int],
    target_pct: float,
    min_cnt: int = 20,
    apply_mkt_offset: bool = True,
    b_step: int = 1,
    min_thr_override: float | None = None,
) -> tuple[float, float, int]:
    """Select the lowest cutoff that reaches `target_pct` OOS hit rate on deduplicated trades."""
    default_guard = {75.0: 0.62, 80.0: 0.66, 85.0: 0.70, 90.0: 0.76}.get(round(target_pct), 0.68)
    min_thr_guard = float(min_thr_override) if min_thr_override is not None else default_guard
    target_req = float(target_pct)
    best_found = None
    best_fallback = (-1.0, 0.76, 0)
    grid_lo = min(0.55, min_thr_guard) if min_thr_override is not None else 0.62
    for thr in np.arange(grid_lo, 0.935, 0.0025):
        seen_a: dict[str, tuple[str, int]] = {}
        seen_ms: dict[tuple[str, int, tuple[str, int]], int] = {}
        hits = 0
        cnt = 0
        for idx in range(len(y_va)):
            m_k = mkts_va[idx]
            m_thr = thr + (0.008 if (apply_mkt_offset and m_k in ("RUS", "EU")) else 0.0)
            if p_va[idx] < m_thr:
                continue
            ts_i = ts_va[idx]
            b_idx = int(ts_i[11:13]) * 60 + int(ts_i[14:16])
            bk = (ts_i[:10], b_idx // max(1, int(b_step)))
            a_u = assets_va[idx]
            if seen_a.get(a_u) == bk:
                continue
            ms_k = (m_k, sides_va[idx], bk)
            if seen_ms.get(ms_k, 0) >= 12:
                continue
            seen_a[a_u] = bk
            seen_ms[ms_k] = seen_ms.get(ms_k, 0) + 1
            cnt += 1
            hits += int(y_va[idx])
        if cnt < min_cnt:
            continue
        hr = 100.0 * hits / cnt
        if hr > best_fallback[0]:
            best_fallback = (hr, float(round(thr, 4)), cnt)
        if hr >= target_req and thr >= min_thr_guard:
            best_found = (float(round(thr, 4)), round(hr, 2), cnt)
            break
    if best_found is not None:
        return best_found
    return best_fallback[1], round(best_fallback[0], 2), best_fallback[2]


def fit_live_exec_prob_model(
    X_feat: np.ndarray,
    y_hit: np.ndarray,
    ts_list: list[str],
    assets_list: list[str],
    mkts_list: list[str],
    sides_list: list[int],
    save: bool = True,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
    sample_weight: np.ndarray | None = None,
    last_live_eval_count: int = 0,
    p_tcn_walk: np.ndarray | None = None,
    tcn_meta: dict | None = None,
    champion_gate: bool = False,
    horizon_hits: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Chronologically validate and fit the 4-head LR + CatBoost + LightGBM (+ TCN) ensemble."""
    from catboost import CatBoostClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    try:
        from lightgbm import LGBMClassifier

        has_lgb = True
    except Exception:
        LGBMClassifier = None  # type: ignore[assignment,misc]
        has_lgb = False

    n = len(y_hit)
    split = max(80, min(n - 40, int(n * 0.70)))
    X_clean = np.nan_to_num(X_feat, nan=0.0).astype(np.float32)
    n_features = int(X_clean.shape[1])
    sw_all = (
        np.asarray(sample_weight, dtype=np.float64)
        if sample_weight is not None and len(sample_weight) == n
        else None
    )
    sw_tr = sw_all[:split] if sw_all is not None else None
    has_tcn = p_tcn_walk is not None and len(p_tcn_walk) == n

    if has_lgb and has_tcn:
        w_lr, w_cb, w_lgb, w_tcn = 0.18, 0.36, 0.26, 0.20
    elif has_lgb:
        w_lr, w_cb, w_lgb, w_tcn = 0.25, 0.45, 0.30, 0.0
    elif has_tcn:
        w_lr, w_cb, w_lgb, w_tcn = 0.30, 0.50, 0.0, 0.20
    else:
        w_lr, w_cb, w_lgb, w_tcn = 0.45, 0.55, 0.0, 0.0

    # 1. Walk-forward validation on chronological newest 30%
    sc_va = StandardScaler()
    X_tr_lr = sc_va.fit_transform(X_clean[:split, 1:])
    X_va_lr = sc_va.transform(X_clean[split:, 1:])
    lr_va = LogisticRegression(C=0.25, max_iter=500)
    lr_va.fit(X_tr_lr, y_hit[:split], sample_weight=sw_tr)
    p_lr_tr = lr_va.predict_proba(X_tr_lr)[:, 1]
    p_lr_va = lr_va.predict_proba(X_va_lr)[:, 1]

    cb_va = CatBoostClassifier(
        iterations=340,
        depth=5,
        learning_rate=0.038,
        l2_leaf_reg=10.0,
        random_seed=42,
        thread_count=2,
        verbose=0,
    )
    cb_va.fit(X_clean[:split], y_hit[:split], sample_weight=sw_tr)
    p_cb_tr = cb_va.predict_proba(X_clean[:split])[:, 1]
    p_cb_va = cb_va.predict_proba(X_clean[split:])[:, 1]

    p_tr = w_lr * p_lr_tr + w_cb * p_cb_tr
    p_va = w_lr * p_lr_va + w_cb * p_cb_va
    if has_lgb and LGBMClassifier is not None:
        lgb_va = LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            num_leaves=22,
            learning_rate=0.038,
            reg_lambda=10.0,
            min_child_samples=35,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        lgb_va.fit(X_clean[:split], y_hit[:split], sample_weight=sw_tr)
        p_tr = p_tr + w_lgb * lgb_va.predict_proba(X_clean[:split])[:, 1]
        p_va = p_va + w_lgb * lgb_va.predict_proba(X_clean[split:])[:, 1]
    if has_tcn and p_tcn_walk is not None:
        p_tcn_arr = np.asarray(p_tcn_walk, dtype=np.float64)
        p_tr = p_tr + w_tcn * p_tcn_arr[:split]
        p_va = p_va + w_tcn * p_tcn_arr[split:]

    cal_thrs: dict[str, float] = {}
    oos_stats: dict[str, dict] = {}
    for tp in (75.0, 80.0, 85.0, 90.0):
        thr_tp, hr_tp, cnt_tp = _calibrate_prob_cutoff_on_oos(
            p_va,
            y_hit[split:],
            ts_list[split:],
            assets_list[split:],
            mkts_list[split:],
            sides_list[split:],
            target_pct=tp,
        )
        cal_thrs[str(int(tp))] = thr_tp
        oos_stats[str(int(tp))] = {"oos_hit_pct": hr_tp, "oos_n": cnt_tp}

    oos_brier = round(float(np.mean((p_va - y_hit[split:]) ** 2)), 5)

    # Empirical Bayes per-market threshold curves shrunk toward global cutoffs
    market_thrs: dict[str, dict[str, float]] = {}
    va_mkts = mkts_list[split:]
    va_ts = ts_list[split:]
    va_assets = assets_list[split:]
    va_sides = sides_list[split:]
    va_y = y_hit[split:]
    for m_u in sorted({str(m).upper() for m in va_mkts}):
        m_idx = [k for k, mv in enumerate(va_mkts) if str(mv).upper() == m_u]
        if len(m_idx) < 40:
            continue
        w_m = len(m_idx) / (len(m_idx) + 240.0)
        p_m = p_va[m_idx]
        y_m = va_y[m_idx]
        ts_m = [va_ts[k] for k in m_idx]
        as_m = [va_assets[k] for k in m_idx]
        mk_m = [m_u] * len(m_idx)
        sd_m = [va_sides[k] for k in m_idx]
        m_dict: dict[str, float] = {}
        prev_t = 0.0
        for tp in (75.0, 80.0, 85.0, 90.0):
            k_tp = str(int(tp))
            g_thr = float(cal_thrs[k_tp])
            raw_m_thr, _hr_m, cnt_m = _calibrate_prob_cutoff_on_oos(
                p_m, y_m, ts_m, as_m, mk_m, sd_m,
                target_pct=tp, min_cnt=10, apply_mkt_offset=False,
            )
            if cnt_m >= 10:
                eb_thr = w_m * float(raw_m_thr) + (1.0 - w_m) * g_thr
            else:
                eb_thr = g_thr
            eb_thr = float(np.clip(eb_thr, g_thr - 0.025, g_thr + 0.035))
            if prev_t > 0.0:
                eb_thr = max(eb_thr, prev_t + 0.005)
            m_dict[k_tp] = round(float(np.clip(eb_thr, 0.62, 0.94)), 4)
            prev_t = m_dict[k_tp]
        market_thrs[m_u] = m_dict

    # Fit fast horizon-specific pure-NumPy logistic heads & OOS-calibrated cutoffs (5m, 15m, 30m)
    horizon_lr: dict[str, dict] = {}
    horizon_thrs: dict[str, dict[str, float]] = {}
    oos_by_horizon: dict[str, dict] = {}
    if isinstance(horizon_hits, dict):
        for h_m, y_h_raw in sorted(horizon_hits.items()):
            y_h = np.asarray(y_h_raw, dtype=np.int32)
            if len(y_h) != n or int(np.sum(y_h[:split])) < 20 or int(np.sum(y_h[:split] == 0)) < 20:
                continue
            lr_h_va = LogisticRegression(C=0.15, max_iter=400)
            lr_h_va.fit(X_tr_lr, y_h[:split], sample_weight=sw_tr)
            p_h_va = 0.65 * lr_h_va.predict_proba(X_va_lr)[:, 1] + 0.35 * p_va
            h_dict: dict[str, float] = {}
            h_oos: dict[str, dict] = {}
            prev_ht = 0.0
            for tp in (75.0, 80.0, 85.0, 90.0):
                k_tp = str(int(tp))
                ht, hhr, hcnt = _calibrate_prob_cutoff_on_oos(
                    p_h_va, y_h[split:], va_ts, va_assets, va_mkts, va_sides,
                    target_pct=tp, min_cnt=20, apply_mkt_offset=False, b_step=1,
                    min_thr_override=0.55,
                )
                if prev_ht > 0.0:
                    ht = max(ht, prev_ht + 0.005)
                h_dict[k_tp] = round(float(np.clip(ht, 0.55, 0.94)), 4)
                h_oos[k_tp] = {"oos_hit_pct": hhr, "oos_n": hcnt}
                prev_ht = h_dict[k_tp]
            horizon_thrs[str(int(h_m))] = h_dict
            oos_by_horizon[str(int(h_m))] = h_oos
            sc_h_f = StandardScaler()
            X_h_f = sc_h_f.fit_transform(X_clean[:, 1:])
            lr_h_f = LogisticRegression(C=0.15, max_iter=400)
            lr_h_f.fit(X_h_f, y_h, sample_weight=sw_all)
            horizon_lr[str(int(h_m))] = {
                "blend_w_h": 0.65,
                "coef": [round(float(v), 6) for v in lr_h_f.coef_[0]],
                "intercept": round(float(lr_h_f.intercept_[0]), 6),
                "scaler_mean": [round(float(v), 6) for v in sc_h_f.mean_],
                "scaler_scale": [round(float(v), 6) for v in sc_h_f.scale_],
            }

    p_walk = np.concatenate([p_tr, p_va])

    # 2. Fit final serving ensemble on full verified sample
    sc_full = StandardScaler()
    X_full_lr = sc_full.fit_transform(X_clean[:, 1:])
    lr_full = LogisticRegression(C=0.25, max_iter=500)
    lr_full.fit(X_full_lr, y_hit, sample_weight=sw_all)
    cb_full = CatBoostClassifier(
        iterations=340,
        depth=5,
        learning_rate=0.038,
        l2_leaf_reg=10.0,
        random_seed=42,
        thread_count=2,
        verbose=0,
    )
    cb_full.fit(X_clean, y_hit, sample_weight=sw_all)
    lgb_full = None
    if has_lgb and LGBMClassifier is not None:
        lgb_full = LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            num_leaves=22,
            learning_rate=0.038,
            reg_lambda=10.0,
            min_child_samples=35,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        lgb_full.fit(X_clean, y_hit, sample_weight=sw_all)

    tp_key = str(round(target_hit_pct))
    tp_stat = oos_stats.get(tp_key) or oos_stats["85"]
    meta = {
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_samples": int(n),
        "n_features": n_features,
        "n_train": int(split),
        "n_oos": int(n - split),
        "last_live_eval_count": int(last_live_eval_count),
        "blend_w_lr": w_lr,
        "blend_w_cb": w_cb,
        "blend_w_lgb": w_lgb,
        "blend_w_tcn": w_tcn,
        "tcn_meta": tcn_meta or {},
        "coef": [round(float(v), 6) for v in lr_full.coef_[0]],
        "intercept": round(float(lr_full.intercept_[0]), 6),
        "scaler_mean": [round(float(v), 6) for v in sc_full.mean_],
        "scaler_scale": [round(float(v), 6) for v in sc_full.scale_],
        "calibrated_thresholds": cal_thrs,
        "market_thresholds": market_thrs,
        "horizon_thresholds": horizon_thrs,
        "horizon_lr": horizon_lr,
        "oos_by_target": oos_stats,
        "oos_by_horizon": oos_by_horizon,
        "oos_brier": oos_brier,
        "oos_hit_pct": tp_stat["oos_hit_pct"],
        "oos_n": tp_stat["oos_n"],
    }

    if save and champion_gate and os.path.exists(LIVE_EXEC_LR_PATH):
        try:
            with open(LIVE_EXEC_LR_PATH, encoding="utf-8") as fh:
                prev_meta = json.load(fh)
            if int(prev_meta.get("n_features") or 0) == n_features:
                prev_brier = float(prev_meta.get("oos_brier") or 1.0)
                prev_hit = float(prev_meta.get("oos_hit_pct") or 0.0)
                prev_n = int(prev_meta.get("n_samples") or 0)
                prev_n85 = int(((prev_meta.get("oos_by_target") or {}).get("85") or {}).get("oos_n") or 0)
                cur_n85 = int((oos_stats.get("85") or {}).get("oos_n") or 0)
                degraded = (
                    (oos_brier > prev_brier + 0.008)
                    or (float(tp_stat["oos_hit_pct"]) < prev_hit - 1.5)
                    or (int(n) < int(prev_n * 0.65))
                    or (prev_n85 >= 40 and cur_n85 < int(prev_n85 * 0.70) and oos_brier > prev_brier - 0.003)
                )
                if degraded:
                    prev_meta["last_live_eval_count"] = int(last_live_eval_count)
                    prev_meta["challenger_rejected_at"] = meta["trained_at"]
                    lr_tmp = LIVE_EXEC_LR_PATH + ".tmp"
                    with open(lr_tmp, "w", encoding="utf-8") as fh:
                        json.dump(prev_meta, fh, indent=2)
                    os.replace(lr_tmp, LIVE_EXEC_LR_PATH)
                    _EXEC_PROB_CACHE["sig"] = None
                    meta["champion_kept"] = True
                    return p_walk, meta
        except Exception:
            pass

    if save:
        os.makedirs(LIVE_EXEC_PROB_DIR, exist_ok=True)
        cb_tmp = LIVE_EXEC_CB_PATH + ".tmp"
        lr_tmp = LIVE_EXEC_LR_PATH + ".tmp"
        cb_full.save_model(cb_tmp)
        os.replace(cb_tmp, LIVE_EXEC_CB_PATH)
        if lgb_full is not None:
            lgb_tmp = LIVE_EXEC_LGB_PATH + ".tmp"
            with open(lgb_tmp, "w", encoding="utf-8") as fh:
                fh.write(lgb_full.booster_.model_to_string())
            os.replace(lgb_tmp, LIVE_EXEC_LGB_PATH)
        with open(lr_tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        os.replace(lr_tmp, LIVE_EXEC_LR_PATH)
        _EXEC_PROB_CACHE["sig"] = None

    return p_walk, meta


def _rus_liquid_assets(by_asset_rows: dict[str, list[tuple]]) -> set[str]:
    """Identify liquid MOEX (`RUS`) tickers using weekday 1m turnover and flat-bar share."""
    from core.live_trading import LIQUID_CORE_SET

    out: set[str] = set()
    for asset, rows in by_asset_rows.items():
        _, _, mkt = li.classify_feed(asset)
        if mkt != "RUS":
            continue
        a_up = asset.upper()
        if a_up in LIQUID_CORE_SET:
            out.add(a_up)
            continue
        wd_rows = []
        for r in rows:
            try:
                if datetime.fromisoformat(str(r[1])).weekday() < 5:
                    wd_rows.append(r)
            except ValueError:
                continue
        if len(wd_rows) < 20:
            continue
        med_turn = float(np.median([float(r[5]) * float(r[6] or 0.0) for r in wd_rows]))
        flat_sh = float(np.mean([1.0 if float(r[3]) == float(r[4]) else 0.0 for r in wd_rows]))
        if med_turn >= 80000.0 and flat_sh <= 0.42:
            out.add(a_up)
    return out


def _is_regular_session_utc(mkt: str, dt_bar: datetime) -> bool:
    """Strict liquid regular-session UTC filter used for training/replay."""
    if mkt == "CRYPTO":
        return True
    if dt_bar.weekday() >= 5:
        return False
    hhmm = dt_bar.hour * 60 + dt_bar.minute
    if mkt == "RUS":
        return 7 * 60 + 5 <= hhmm <= 18 * 60 + 30
    if mkt == "EU":
        return 8 * 60 + 5 <= hhmm <= 16 * 60 + 25
    if mkt in ("FOREX", "COMMOD"):
        return 6 * 60 <= hhmm <= 21 * 60
    return 14 * 60 + 35 <= hhmm <= 20 * 60 + 50


def bootstrap_replay_from_bars(
    intraday_db: str | None = None,
    step_bars: int = 2,
    max_per_asset: int = 240,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
    rebuild_live_log: bool = False,
    fit_prob_model: bool | None = None,
    champion_gate: bool = False,
) -> dict:
    """Vectorized local Experience Replay aligned 1-to-1 with `LIVE_ENGINE_VER = 8`.

    Incorporates modern causal `< day` multi-model conviction, USD-oriented FX basket
    breadth, TWAP/bar-body flow for zero-volume feeds, trained 24-feature
    `IntradayStoppingPolicy` Snell wait advantage, calibrated LR+CatBoost execution
    probability ensemble, and 12m sub-bucket deduplication.
    """
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return {"generated": 0, "assets": 0}
    ensure_online_rl_schema(target)

    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "bars_1m"):
            return {"generated": 0, "assets": 0}
        all_rows = con.execute(
            "SELECT asset, ts, open, high, low, close, volume, buy_volume FROM bars_1m ORDER BY asset, ts ASC"
        ).fetchall()

    if not all_rows:
        return {"generated": 0, "assets": 0}

    from core import intraday_exec_rl as ier
    from core import live_tcn, live_ws_stream
    from core.live_trading import (
        CORE_LEADER_SET,
        LIVE_BUCKET_MINUTES,
        LIVE_ENGINE_VER,
        MAX_SIGNALS_PER_MARKET_SIDE_HOUR,
        SESSION_MINUTES,
        _load_intraday_policy_fast,
        _round_live_px,
        is_liquid_session_utc,
        resolve_asset_leaders,
    )

    conv_map = _load_conviction_map(target)
    conv_idx = _build_causal_bias_index(conv_map)
    snell_pol = _load_intraday_policy_fast()

    by_asset_rows: dict[str, list[tuple]] = {}
    for r in all_rows:
        by_asset_rows.setdefault(str(r[0]), []).append(r)

    rus_liquid = _rus_liquid_assets(by_asset_rows)

    # Precompute causal cross-sectional 5m/15m/60m market peer medians, breadth, and 3m leader impulses
    mkt_bkt_5: dict[tuple[str, str], list[float]] = {}
    mkt_bkt_15: dict[tuple[str, str], list[float]] = {}
    mkt_bkt_60: dict[tuple[str, str], list[float]] = {}
    leader_r3_map: dict[tuple[str, str], float] = {}
    for asset, rows in by_asset_rows.items():
        if len(rows) < 70:
            continue
        _, _, mkt = li.classify_feed(asset)
        a_up = asset.upper()
        if mkt == "RUS" and a_up not in rus_liquid:
            continue
        fx_sign = -1.0 if (mkt == "FOREX" and not a_up.startswith("USD")) else 1.0
        cl_m = np.array([float(x[5]) for x in rows], dtype=float)
        is_ldr = a_up in CORE_LEADER_SET
        for idx_m in range(60, len(rows)):
            ts_m = str(rows[idx_m][1])
            if is_ldr and cl_m[idx_m - 3] > 0:
                leader_r3_map[(a_up, ts_m[:16])] = float(
                    np.clip((cl_m[idx_m] / cl_m[idx_m - 3] - 1.0) * 10000.0, -150.0, 150.0)
                )
            if cl_m[idx_m - 5] > 0 and cl_m[idx_m - 15] > 0 and cl_m[idx_m - 60] > 0:
                bk = (mkt, ts_m[:15])
                mkt_bkt_5.setdefault(bk, []).append(fx_sign * (cl_m[idx_m] / cl_m[idx_m - 5] - 1.0) * 10000.0)
                mkt_bkt_15.setdefault(bk, []).append(fx_sign * (cl_m[idx_m] / cl_m[idx_m - 15] - 1.0) * 10000.0)
                mkt_bkt_60.setdefault(bk, []).append(fx_sign * (cl_m[idx_m] / cl_m[idx_m - 60] - 1.0) * 10000.0)

    mkt_med_5 = {k: float(np.median(v)) for k, v in mkt_bkt_5.items() if len(v) >= 3}
    mkt_med_15 = {k: float(np.median(v)) for k, v in mkt_bkt_15.items() if len(v) >= 3}
    mkt_med_60 = {k: float(np.median(v)) for k, v in mkt_bkt_60.items() if len(v) >= 3}
    mkt_br_15 = {
        k: float(np.mean([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in v]))
        for k, v in mkt_bkt_15.items() if len(v) >= 3
    }
    mkt_br_60 = {
        k: float(np.mean([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in v]))
        for k, v in mkt_bkt_60.items() if len(v) >= 3
    }

    step_n = max(1, int(step_bars))
    cand_X: list[list[float]] = []
    cand_meta: list[tuple] = []
    cand_seqs_chunks: list[np.ndarray] = []

    for asset, rows in by_asset_rows.items():
        n_b = len(rows)
        if n_b < 90:
            continue
        _, _, mkt = li.classify_feed(asset)
        a_up = asset.upper()
        if mkt == "RUS" and a_up not in rus_liquid:
            continue
        ts_arr = [str(r[1]) for r in rows]
        op = np.array([float(r[2] or r[5]) for r in rows], dtype=float)
        hi = np.array([float(r[3]) for r in rows], dtype=float)
        lo = np.array([float(r[4]) for r in rows], dtype=float)
        cl = np.array([float(r[5]) for r in rows], dtype=float)
        vol = np.array([max(0.0, float(r[6] or 0.0)) for r in rows], dtype=float)
        bvol = np.array([float(r[7]) if r[7] is not None else -1.0 for r in rows], dtype=float)

        tp_arr = (hi + lo + cl) / 3.0
        pv_arr = tp_arr * vol
        day_codes = np.array([ts[:10] for ts in ts_arr])
        day_starts = np.flatnonzero(np.r_[True, day_codes[1:] != day_codes[:-1]])
        vwap_arr = np.empty(n_b, dtype=float)
        vwap_std = np.empty(n_b, dtype=float)
        s_open = np.empty(n_b, dtype=float)
        s_hi = np.empty(n_b, dtype=float)
        s_lo = np.empty(n_b, dtype=float)
        s_cnt = np.empty(n_b, dtype=float)
        min_std_frac = 0.0006 if mkt == "FOREX" else 0.0015
        for d_idx in range(len(day_starts)):
            s0 = int(day_starts[d_idx])
            s1 = int(day_starts[d_idx + 1]) if d_idx + 1 < len(day_starts) else n_b
            cv = np.cumsum(vol[s0:s1])
            cpv = np.cumsum(pv_arr[s0:s1])
            cp2v = np.cumsum((tp_arr[s0:s1] ** 2) * vol[s0:s1])
            cnt_s = np.arange(1, s1 - s0 + 1, dtype=float)
            tw_s = np.cumsum(tp_arr[s0:s1]) / cnt_s
            tvar_s = np.maximum(0.0, np.cumsum(tp_arr[s0:s1] ** 2) / cnt_s - tw_s * tw_s)
            vw_s = np.where(cv > 0.0, cpv / np.maximum(cv, 1e-12), tw_s)
            var_s = np.maximum(0.0, np.where(cv > 0.0, cp2v / np.maximum(cv, 1e-12) - vw_s * vw_s, tvar_s))
            vwap_arr[s0:s1] = vw_s
            vwap_std[s0:s1] = np.maximum(np.sqrt(var_s), cl[s0:s1] * min_std_frac)
            s_open[s0:s1] = float(rows[s0][2] or rows[s0][5])
            s_hi[s0:s1] = np.maximum.accumulate(hi[s0:s1])
            s_lo[s0:s1] = np.minimum.accumulate(lo[s0:s1])
            s_cnt[s0:s1] = cnt_s

        rng = np.maximum(hi - lo, 1e-12)
        clv = (2.0 * cl - hi - lo) / rng
        pa_flow = np.clip((cl - op) / rng, -1.0, 1.0)
        # Use bar-body pressure when volume == 0 (FOREX / INDICES)
        signed_vol = np.where((vol > 0.0) & (bvol >= 0.0), 2.0 * bvol - vol, pa_flow * np.maximum(vol, 1.0))
        denom_vol = np.where(vol > 0.0, vol, 1.0)
        cs_sv = np.r_[0.0, np.cumsum(signed_vol)]
        cs_dv = np.r_[0.0, np.cumsum(denom_vol)]
        tr_arr = np.maximum(hi - lo, np.r_[0.0, np.abs(cl[1:] - cl[:-1])])
        cs_rng = np.r_[0.0, np.cumsum(tr_arr)]
        ofi3_arr = np.zeros(n_b, dtype=np.float32)
        ofi5_arr = np.zeros(n_b, dtype=np.float32)
        if n_b >= 5:
            ofi3_arr[2:] = np.clip((cs_sv[3:] - cs_sv[:-3]) / np.maximum(cs_dv[3:] - cs_dv[:-3], 1e-9), -1.0, 1.0)
            ofi5_arr[4:] = np.clip((cs_sv[5:] - cs_sv[:-5]) / np.maximum(cs_dv[5:] - cs_dv[:-5], 1e-9), -1.0, 1.0)
        leaders_a = resolve_asset_leaders(a_up, mkt)
        asset_seq_idx: list[int] = []
        asset_seq_sides: list[int] = []
        sess_tot = SESSION_MINUTES.get(mkt, 390.0)
        min_sw_bp = 3.5 if mkt == "FOREX" else (6.5 if mkt in ("ETFS", "INDICES") else (8.0 if mkt in ("US", "EU") else 10.5))
        min_sw_fl = 0.0007 if mkt == "FOREX" else 0.0015
        fx_sign = -1.0 if (mkt == "FOREX" and not a_up.startswith("USD")) else 1.0

        added_a = 0
        mistake_quota = 0
        start_i = 60 if max_per_asset >= 200 else max(60, n_b - step_n * max_per_asset - 65)
        for i in range(start_i, n_b - 61, step_n):
            try:
                dt_bar = datetime.fromisoformat(ts_arr[i])
                if not is_liquid_session_utc(mkt, now_utc=dt_bar, asset=a_up):
                    continue
                if (dt_bar - datetime.fromisoformat(ts_arr[i - 10])).total_seconds() / 60.0 > 18.0:
                    continue
            except ValueError:
                continue

            px = cl[i]
            vw = vwap_arr[i]
            if px <= 0.0 or vw <= 0.0:
                continue
            atr_1m = float((cs_rng[i + 1] - cs_rng[i - 14]) / 15.0)
            raw_sw_bp = atr_1m * 3.87 / px * 10000.0
            if raw_sw_bp < min_sw_bp:
                continue
            swing = max(atr_1m * 3.87, px * min_sw_fl)
            swing_bp = swing / px * 10000.0

            o3 = float(np.clip((cs_sv[i + 1] - cs_sv[i - 2]) / max(cs_dv[i + 1] - cs_dv[i - 2], 1e-9), -1.0, 1.0))
            o5 = float(np.clip((cs_sv[i + 1] - cs_sv[i - 4]) / max(cs_dv[i + 1] - cs_dv[i - 4], 1e-9), -1.0, 1.0))
            o15 = float(np.clip((cs_sv[i + 1] - cs_sv[i - 14]) / max(cs_dv[i + 1] - cs_dv[i - 14], 1e-9), -1.0, 1.0))
            o30 = float(np.clip((cs_sv[i + 1] - cs_sv[i - 29]) / max(cs_dv[i + 1] - cs_dv[i - 29], 1e-9), -1.0, 1.0))
            r2 = (px / max(cl[i - 2], 1e-9) - 1.0) * 10000.0
            r3 = (px / max(cl[i - 3], 1e-9) - 1.0) * 10000.0
            r5 = (px / max(cl[i - 5], 1e-9) - 1.0) * 10000.0
            r15 = (px / max(cl[i - 15], 1e-9) - 1.0) * 10000.0
            r60 = (px / max(cl[i - 60], 1e-9) - 1.0) * 10000.0
            lead_imp = 0.0
            ts_k16 = ts_arr[i][:16]
            for ld in leaders_a:
                lv = leader_r3_map.get((ld, ts_k16))
                if lv is not None:
                    lead_imp = lv
                    break
            lag_gap = float(np.clip(lead_imp - r3, -150.0, 150.0)) if abs(lead_imp) > 0.0 else 0.0
            _, s_vpin = live_ws_stream.compute_vpin(
                [
                    {"volume": float(vol[j]), "buy_volume": float(bvol[j]) if bvol[j] >= 0 else None, "high": float(hi[j]), "low": float(lo[j]), "close": float(cl[j])}
                    for j in range(max(0, i - 19), i + 1)
                ],
                n_buckets=8,
            )
            diffs = np.diff(cl[i - 14 : i + 1])
            g_r = float(np.mean(np.maximum(diffs, 0.0)))
            l_r = float(np.mean(np.maximum(-diffs, 0.0)))
            rsi = 100.0 * g_r / (g_r + l_r) if (g_r + l_r) > 1e-12 else 50.0
            bk = (mkt, ts_arr[i][:15])
            has_peers = bk in mkt_med_15
            mk5 = fx_sign * mkt_med_5.get(bk, 0.0)
            mk15 = fx_sign * mkt_med_15.get(bk, 0.0)
            mk60 = fx_sign * mkt_med_60.get(bk, 0.0)
            br15 = fx_sign * mkt_br_15.get(bk, 0.0)
            br60 = fx_sign * mkt_br_60.get(bk, 0.0)
            conv = _lookup_causal_conviction(conv_idx, a_up, ts_arr[i][:10])

            rets_1m = np.diff(np.log(np.maximum(cl[max(0, i - 90) : i + 1], 1e-12)))
            sig_h = float(np.clip(np.std(rets_1m) * math.sqrt(60.0), 0.0015, 0.12))
            el_m = s_cnt[i]
            f_pos = float(np.clip(el_m / sess_tot, 0.0, 1.0))
            loc = float(np.clip((px - s_lo[i]) / max(s_hi[i] - s_lo[i], 1e-12), 0.0, 1.0))
            peff = float(abs(cl[i] - cl[max(0, i - 29)]) / max(float(np.sum(np.abs(np.diff(cl[max(0, i - 29) : i + 1])))), 1e-12))
            r1h_n = (r60 / 10000.0) / sig_h
            r180 = (px / max(cl[max(0, i - 180)], 1e-9) - 1.0) * 10000.0
            r3h_n = (r180 / 10000.0) / sig_h
            rop_n = (px / max(s_open[i], 1e-9) - 1.0) / sig_h

            picked_any = False
            for cand_s in (1, -1):
                if mkt in ("RUS", "EU") and conv != 0 and (conv > 0) != (cand_s > 0):
                    continue
                qc = float(cand_s)
                if has_peers and (qc * mk15 < -4.0 and qc * mk60 < -8.0):
                    continue
                if qc * r15 < -10.0 and qc * r5 < -3.0 and qc * o15 < 0.12:
                    continue
                vz_c = float(np.clip(-qc * (px - vw) / vwap_std[i], -4.0, 4.0))
                rsi_s = rsi if cand_s > 0 else (100.0 - rsi)
                std_setup = (vz_c >= -0.06 and qc * o5 >= 0.02 and qc * o15 >= 0.0)
                pb_inflect = (vz_c >= 0.20 and qc * o3 >= 0.04 and qc * o5 >= 0.02 and qc * o15 >= -0.08)
                surge_setup = (-0.22 <= vz_c < -0.06 and qc * o3 >= 0.05 and qc * o5 >= 0.03)
                if vz_c <= 2.35 and (std_setup or pb_inflect or surge_setup) and rsi_s <= 71.0 and -18.0 <= qc * r5 <= 18.0:
                    tier = 2 if (has_peers or abs(conv) >= 2) else 1
                    cand_X.append([
                        1.0 if el_m <= 45.0 else 0.0,
                        f_pos,
                        1.0 - f_pos,
                        max(0.0, (sess_tot - el_m) / 600.0),
                        float(np.clip(qc * r1h_n, -6.0, 6.0)),
                        float(np.clip(qc * r3h_n, -8.0, 8.0)),
                        float(np.clip(qc * r3h_n * 1.2, -10.0, 10.0)),
                        float(np.clip(qc * rop_n, -10.0, 10.0)),
                        0.0,
                        loc if qc > 0 else (1.0 - loc),
                        float(np.clip(qc * r1h_n, -6.0, 6.0)),
                        float(np.clip(qc * r3h_n * 0.5, -6.0, 6.0)),
                        float(np.clip(-qc * rop_n, -10.0, 10.0)),
                        1.0,
                        1.0,
                        peff,
                        1.0,
                        float(min(4, dt_bar.weekday())) / 4.0,
                        0.75 if abs(conv) >= 2 else 0.45,
                        qc,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ])
                    cand_meta.append((
                        ts_arr[i], asset, mkt, cand_s, tier, px, vw, vz_c,
                        o3, o5, o15, o30, float(clv[i]),
                        r2, r5, r15, r60, rsi, peff, loc,
                        mk5, mk15, mk60, br15, br60, conv,
                        sig_h, swing, raw_sw_bp, swing_bp,
                        cl[i + 15], cl[i + 60], hi[i + 1 : i + 61], lo[i + 1 : i + 61],
                        cl[i + 1 : i + 61], ofi3_arr[i + 1 : i + 61], ofi5_arr[i + 1 : i + 61],
                        lead_imp, lag_gap, 0.0, s_vpin,
                    ))
                    asset_seq_idx.append(i)
                    asset_seq_sides.append(cand_s)
                    added_a += 1
                    picked_any = True

            if (not picked_any) and added_a > 0 and mistake_quota < max(1, added_a // 6):
                long_vz = float(np.clip(-(px - vw) / vwap_std[i], -4.0, 4.0))
                m_side = 0
                if long_vz <= -0.8 and o5 <= -0.05 and r5 > 8.0:
                    m_side = 1
                elif (-long_vz) <= -0.8 and o5 >= 0.05 and r5 < -8.0:
                    m_side = -1
                if m_side != 0:
                    qc = float(m_side)
                    vz_c = float(np.clip(-qc * (px - vw) / vwap_std[i], -4.0, 4.0))
                    cand_X.append([
                        1.0 if el_m <= 45.0 else 0.0,
                        f_pos,
                        1.0 - f_pos,
                        max(0.0, (sess_tot - el_m) / 600.0),
                        float(np.clip(qc * r1h_n, -6.0, 6.0)),
                        float(np.clip(qc * r3h_n, -8.0, 8.0)),
                        float(np.clip(qc * r3h_n * 1.2, -10.0, 10.0)),
                        float(np.clip(qc * rop_n, -10.0, 10.0)),
                        0.0,
                        loc if qc > 0 else (1.0 - loc),
                        float(np.clip(qc * r1h_n, -6.0, 6.0)),
                        float(np.clip(qc * r3h_n * 0.5, -6.0, 6.0)),
                        float(np.clip(-qc * rop_n, -10.0, 10.0)),
                        1.0,
                        1.0,
                        peff,
                        1.0,
                        float(min(4, dt_bar.weekday())) / 4.0,
                        0.30,
                        qc,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ])
                    cand_meta.append((
                        ts_arr[i], asset, mkt, m_side, 0, px, vw, vz_c,
                        o3, o5, o15, o30, float(clv[i]),
                        r2, r5, r15, r60, rsi, peff, loc,
                        mk5, mk15, mk60, br15, br60, conv,
                        sig_h, swing, raw_sw_bp, swing_bp,
                        cl[i + 15], cl[i + 60], hi[i + 1 : i + 61], lo[i + 1 : i + 61],
                        cl[i + 1 : i + 61], ofi3_arr[i + 1 : i + 61], ofi5_arr[i + 1 : i + 61],
                        lead_imp, lag_gap, 0.0, s_vpin,
                    ))
                    asset_seq_idx.append(i)
                    asset_seq_sides.append(m_side)
                    mistake_quota += 1

        if asset_seq_idx:
            cand_seqs_chunks.append(
                live_tcn.extract_tcn_sequences_from_arrays(
                    op, hi, lo, cl, vol, bvol, vwap_arr, vwap_std, asset_seq_idx, asset_seq_sides
                )
            )

    all_cand_seqs = np.concatenate(cand_seqs_chunks, axis=0) if cand_seqs_chunks else np.zeros((0, live_tcn.TCN_CHANNELS, live_tcn.TCN_SEQ_LEN), dtype=np.float32)

    if cand_X and snell_pol is not None and getattr(snell_pol, "model", None) is not None:
        X_in = ier._slice_exec_X(snell_pol.model, np.asarray(cand_X, dtype=np.float32))
        w_preds = np.asarray(snell_pol.model.predict(X_in)).ravel()
    else:
        w_preds = np.zeros(len(cand_meta), dtype=float)

    indexed_meta = sorted(range(len(cand_meta)), key=lambda k_i: cand_meta[k_i][0])

    # Pre-evaluate dynamic 60m exits, 27-dim extended features, and TCN windows
    pos_indices: list[int] = []
    pos_feats: list[list[float]] = []
    pos_hits: list[int] = []
    pos_h5: list[int] = []
    pos_h15: list[int] = []
    pos_h30: list[int] = []
    pos_ts: list[str] = []
    pos_assets: list[str] = []
    pos_mkts: list[str] = []
    pos_sides: list[int] = []
    wait_bp_map: dict[int, float] = {}
    outcome_map: dict[int, tuple[float, int, float, int, float, float, float, str]] = {}

    for idx_c in indexed_meta:
        (
            ts_i, asset, mkt, side, tier, px, vw, vz,
            o3, o5, o15, o30, bar_clv,
            r2, r5, r15, r60, rsi, peff, loc,
            mk5, mk15, mk60, br15, br60, conv,
            sig_h, swing, raw_sw_bp, _swing_bp,
            cl15, cl60, hi_w, lo_w,
            cl_w, o3_w, o5_w,
            lead_imp, lag_gap, micro_edge, s_vpin,
        ) = cand_meta[idx_c]
        q = float(side)
        if cand_X and snell_pol is not None and getattr(snell_pol, "model", None) is not None:
            wait_bp = float(w_preds[idx_c]) * sig_h * 10000.0
        else:
            vwap_disc_bp = q * (vw - px) / vw * 10000.0
            wait_bp = float(np.clip(-0.18 * vwap_disc_bp - 8.0 * q * o5, -25.0, 35.0))
        wait_bp_map[idx_c] = wait_bp

        raw_r60 = round(q * (cl60 / px - 1.0) * 10000.0, 2)
        if abs(raw_r60) < 0.5:
            continue
        r15_out = round(q * (cl15 / px - 1.0) * 10000.0, 2)
        h15_out = 1 if r15_out > 0 else 0

        fric_bp = MARKET_FRICTION_BP.get(mkt, 3.0)
        min_tp_floor = 4.0 if mkt == "FOREX" else 6.5
        min_sl_floor = 0.0018 if mkt == "FOREX" else 0.0035
        tp_d = float(np.clip(0.50 * swing / px, max(fric_bp * 1.6, min_tp_floor) / 10000.0, 0.014))
        sl_d = float(np.clip(2.05 * swing / px, min_sl_floor, 0.035))
        stop_px = px * (1.0 - q * sl_d)
        targ_px = px * (1.0 + q * tp_d)

        r60_out, h60_out, p60_raw, exit_tag = simulate_dynamic_60m_exit(
            px, side, mkt, swing, hi_w, lo_w, cl_w, o3_w, o5_w, peff_entry=peff, horizon_min=60
        )
        p60_out = _round_live_px(p60_raw)

        outcome_map[idx_c] = (r15_out, h15_out, r60_out, h60_out, p60_out, stop_px, targ_px, exit_tag)

        if tier >= 1:
            _, h5_d, _, _ = simulate_dynamic_60m_exit(
                px, side, mkt, swing, hi_w[:5], lo_w[:5], cl_w[:5], o3_w[:5], o5_w[:5], peff_entry=peff, horizon_min=5
            )
            _, h15_d, _, _ = simulate_dynamic_60m_exit(
                px, side, mkt, swing, hi_w[:15], lo_w[:15], cl_w[:15], o3_w[:15], o5_w[:15], peff_entry=peff, horizon_min=15
            )
            _, h30_d, _, _ = simulate_dynamic_60m_exit(
                px, side, mkt, swing, hi_w[:30], lo_w[:30], cl_w[:30], o3_w[:30], o5_w[:30], peff_entry=peff, horizon_min=30
            )
            pos_indices.append(idx_c)
            pos_feats.append(build_live_exec_feature_vec(
                mkt, side, vz, o3, o5, o15, o30, bar_clv,
                r2, r5, r15, r60, rsi, peff, loc,
                mk5, mk15, mk60, br15, br60, conv, raw_sw_bp, wait_bp,
                lead_imp_bp=lead_imp,
                lag_gap_bp=lag_gap,
                micro_edge_bp=micro_edge,
                signed_vpin=s_vpin,
                include_extended=True,
            ))
            pos_hits.append(h60_out)
            pos_h5.append(h5_d)
            pos_h15.append(h15_d)
            pos_h30.append(h30_d)
            pos_ts.append(ts_i)
            pos_assets.append(asset.upper())
            pos_mkts.append(mkt)
            pos_sides.append(side)

    # Fit calibrated 4-head LR+CatBoost+LightGBM+TCN execution probability ensemble
    is_main_db = os.path.abspath(target) == os.path.abspath(li.INTRADAY_DB)
    should_fit = (
        fit_prob_model
        if fit_prob_model is not None
        else (not os.getenv("PYTEST_CURRENT_TEST") and is_main_db)
    )
    prob_map: dict[int, float] = {}
    prob_meta: dict | None = None
    if len(pos_feats) >= 200 and should_fit:
        live_eval_lookup: dict[tuple[str, str, int], int] = {}
        live_eval_total = 0
        with closing(li.connect_intraday(target, ro=True)) as con_ev:
            if _has_table(con_ev, "live_signals_log"):
                try:
                    ev_rows = con_ev.execute(
                        "SELECT recorded_at, asset, side, hit_60m FROM live_signals_log "
                        "WHERE hit_60m IS NOT NULL ORDER BY id DESC LIMIT 4000"
                    ).fetchall()
                    live_eval_total = len(ev_rows)
                    for r_ts, r_a, r_s, r_h in ev_rows:
                        live_eval_lookup[(str(r_ts or "")[:16], str(r_a or "").upper(), int(r_s or 1))] = int(r_h)
                except sqlite3.Error:
                    pass
        for i_p in range(len(pos_feats)):
            key_ev = (pos_ts[i_p][:16], pos_assets[i_p], pos_sides[i_p])
            if key_ev in live_eval_lookup:
                pos_hits[i_p] = live_eval_lookup[key_ev]

        split_idx = max(80, min(len(pos_hits) - 40, int(len(pos_hits) * 0.70)))
        tcn_backup_bytes: bytes | None = None
        if champion_gate and is_main_db and os.path.exists(live_tcn.LIVE_TCN_PATH):
            try:
                with open(live_tcn.LIVE_TCN_PATH, "rb") as fh_bak:
                    tcn_backup_bytes = fh_bak.read()
            except OSError:
                tcn_backup_bytes = None
        p_tcn_walk = None
        tcn_meta = None
        if len(all_cand_seqs) == len(cand_meta) and len(pos_indices) >= 200:
            try:
                pos_seqs = all_cand_seqs[np.asarray(pos_indices, dtype=np.int64)]
                p_tcn_walk, tcn_meta = live_tcn.fit_live_tcn_model(
                    pos_seqs,
                    np.asarray(pos_hits, dtype=np.int32),
                    split_idx=split_idx,
                    save=(is_main_db and not os.getenv("PYTEST_CURRENT_TEST")),
                    epochs=12,
                )
            except Exception:
                p_tcn_walk = None
                tcn_meta = None

        p_walk, prob_meta = fit_live_exec_prob_model(
            np.asarray(pos_feats, dtype=np.float32),
            np.asarray(pos_hits, dtype=np.int32),
            pos_ts,
            pos_assets,
            pos_mkts,
            pos_sides,
            save=(is_main_db and not os.getenv("PYTEST_CURRENT_TEST")),
            target_hit_pct=target_hit_pct,
            sample_weight=None,
            last_live_eval_count=live_eval_total,
            p_tcn_walk=p_tcn_walk,
            tcn_meta=tcn_meta,
            champion_gate=champion_gate,
            horizon_hits={
                5: np.asarray(pos_h5, dtype=np.int32),
                15: np.asarray(pos_h15, dtype=np.int32),
                30: np.asarray(pos_h30, dtype=np.int32),
            },
        )
        if prob_meta.get("champion_kept") and tcn_backup_bytes is not None:
            try:
                tmp_tcn = live_tcn.LIVE_TCN_PATH + ".bak"
                with open(tmp_tcn, "wb") as fh_res:
                    fh_res.write(tcn_backup_bytes)
                os.replace(tmp_tcn, live_tcn.LIVE_TCN_PATH)
            except OSError:
                pass
        for i_p, idx_c in enumerate(pos_indices):
            prob_map[idx_c] = float(p_walk[i_p])
    elif len(pos_feats) > 0:
        cb, lgb_b, lr_m = _load_exec_prob_bundle()
        if cb is not None and lr_m is not None:
            X_p = np.asarray(pos_feats, dtype=np.float32)
            tcn_p = None
            if len(all_cand_seqs) == len(cand_meta) and float(lr_m.get("blend_w_tcn", 0.0)) > 0.0:
                tcn_p = live_tcn.score_tcn_batch(all_cand_seqs[np.asarray(pos_indices, dtype=np.int64)])
            p_all = _blend_exec_probs(X_p, cb, lgb_b, lr_m, tcn_probs=tcn_p)
            prob_meta = lr_m
            for i_p, idx_c in enumerate(pos_indices):
                prob_map[idx_c] = float(p_all[i_p])

    seen_bucket: dict[tuple, int] = {}
    replay_rows: list[tuple] = []
    v8_journal_rows: list[tuple] = []
    arm_obs_ctx: dict[str, list[tuple[np.ndarray, float, float]]] = {}
    exit_tag_counts: dict[str, int] = {}
    used_assets_set: set[str] = set()
    now_eval_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    b_min = max(1, int(LIVE_BUCKET_MINUTES))

    for idx_c in indexed_meta:
        if idx_c not in outcome_map:
            continue
        (
            ts_i, asset, mkt, side, tier, px, vw, vz,
            _o3, o5, o15, _o30, _bar_clv,
            _r2, _r5, _r15, _r60, _rsi, peff_c, _loc,
            _mk5, mk15, _mk60, _br15, _br60, _conv,
            _sig_h, _swing, raw_sw_c, _swing_bp,
            cl15, _cl60, _hi_w, _lo_w,
            _cl_w, _o3_w, _o5_w,
            lead_imp_c, lag_gap_c, _micro_edge_c, _s_vpin_c,
        ) = cand_meta[idx_c]
        r15_out, h15_out, r60_out, h60_out, p60_out, stop_px, targ_px, exit_tag = outcome_map[idx_c]
        wait_bp = wait_bp_map[idx_c]
        q = float(side)
        ofi_eff = 0.55 * o5 + 0.45 * o15

        p_exec = prob_map.get(idx_c)
        try:
            dt_sig = datetime.fromisoformat(ts_i)
            is_wknd_sig = dt_sig.weekday() >= 5
        except ValueError:
            dt_sig = None
            is_wknd_sig = False
        m_thr = exec_prob_threshold(mkt, target_hit_pct, meta=prob_meta, is_weekend=is_wknd_sig, now_utc=dt_sig)
        is_journal_hit = False
        if tier >= 1 and p_exec is not None:
            is_journal_hit = p_exec >= m_thr
            escore = float(np.clip(78.0 + (p_exec - m_thr) * 95.0, 80.0, 96.0)) if is_journal_hit else float(np.clip(62.0 + (p_exec - 0.50) * 40.0, 60.0, 77.0))
        elif tier == 2:
            is_journal_hit = (wait_bp <= 7.5 and vz >= 0.18 and q * o5 >= 0.14 and q * o15 >= 0.10 and q * mk15 >= 1.5)
            escore = float(np.clip(80.0 + 12.0 * (q * ofi_eff) + 3.5 * min(vz, 1.8), 82.0, 95.0)) if is_journal_hit else 70.0
        elif tier == 1:
            escore = float(np.clip(64.0 + 10.0 * (q * ofi_eff) + 2.5 * min(vz, 1.5), 62.0, 77.0))
        else:
            escore = float(np.clip(48.0 + 8.0 * (q * ofi_eff) + 2.0 * vz, 42.0, 57.0))

        b_idx = int(ts_i[11:13]) * 60 + int(ts_i[14:16])
        b_slot = (ts_i[:10], b_idx // b_min)
        if is_journal_hit:
            if (asset, b_slot) in seen_bucket:
                continue
            ms_k = (mkt, side, b_slot)
            if seen_bucket.get(ms_k, 0) >= MAX_SIGNALS_PER_MARKET_SIDE_HOUR:
                continue
            seen_bucket[(asset, b_slot)] = 1
            seen_bucket[ms_k] = seen_bucket.get(ms_k, 0) + 1
        elif tier >= 1:
            # Keep compact non-journal counter-examples for Online RL without crowding journal slots
            if (idx_c % 5) != 0:
                continue

        epx_r = _round_live_px(px)
        vw_r = _round_live_px(vw)
        replay_rows.append((
            ts_i,
            asset,
            mkt,
            side,
            round(escore, 1),
            epx_r,
            vw_r,
            round(ofi_eff, 4),
            round(wait_bp, 1),
            r15_out,
            r60_out,
            h15_out,
            h60_out,
        ))
        if is_journal_hit:
            hh = int(ts_i[11:13])
            mm = (int(ts_i[14:16]) // b_min) * b_min
            bucket_ts = f"{ts_i[:11]}{hh:02d}:{mm:02d}:00Z"
            verdict_v8 = "PULLBACK HIT" if vz >= 0.45 else "EXECUTE NOW"
            exit_tag_counts[exit_tag] = exit_tag_counts.get(exit_tag, 0) + 1
            net_bp_c = float(r60_out) - MARKET_FRICTION_BP.get(mkt, 3.0)
            ctx_c = build_bandit_context_vec(
                path_eff=peff_c,
                vwap_z=vz,
                ofi_5m_signed=q * o5,
                lag_gap_signed_bp=q * lag_gap_c,
                swing_bp=raw_sw_c,
            )
            if q * lead_imp_c >= 8.0 and q * lag_gap_c >= 5.0:
                arm_c = "LEAD_LAG_CATCHUP"
            elif verdict_v8 == "PULLBACK HIT":
                arm_c = "VWAP_PULLBACK"
            else:
                arm_c = "TREND_SURGE"
            arm_obs_ctx.setdefault(arm_c, []).append((ctx_c, net_bp_c, float(h60_out)))
            v8_journal_rows.append((
                bucket_ts,
                ts_i,
                asset,
                mkt,
                side,
                verdict_v8,
                round(escore, 1),
                epx_r,
                vw_r,
                round(ofi_eff, 4),
                round(wait_bp, 1),
                _round_live_px(stop_px),
                _round_live_px(targ_px),
                _round_live_px(cl15),
                r15_out,
                h15_out,
                p60_out,
                r60_out,
                h60_out,
                now_eval_iso,
            ))
        used_assets_set.add(asset)

    used_assets = len(used_assets_set)
    posteriors = fit_bandit_posteriors(arm_obs_ctx)

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        con.execute("DELETE FROM live_rl_replay")
        if replay_rows:
            con.executemany(
                "INSERT OR REPLACE INTO live_rl_replay "
                "(ts, asset, market, side, exec_score, entry_price, vwap, ofi, wait_adv_bp, "
                "ret_15m_bp, ret_60m_bp, hit_15m, hit_60m) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                replay_rows,
            )
        if posteriors and _has_table(con, "live_rl_bandit_posterior"):
            con.executemany(
                "INSERT OR REPLACE INTO live_rl_bandit_posterior "
                "(arm, updated_at, n_obs, hit_rate_pct, mean_net_bp, mu_json, cov_json) "
                "VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        ak,
                        now_eval_iso,
                        av["n_obs"],
                        av["hit_rate_pct"],
                        av["mean_net_bp"],
                        json.dumps(av["mu"]),
                        json.dumps(av["cov"]),
                    )
                    for ak, av in posteriors.items()
                ],
            )
        if rebuild_live_log and _has_table(con, "live_signals_log"):
            con.execute("DELETE FROM live_signals_log")
            if v8_journal_rows:
                con.executemany(
                    "INSERT OR IGNORE INTO live_signals_log "
                    "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                    "entry_price, vwap, ofi, wait_adv_bp, stop_price, target_price, "
                    "price_15m, ret_15m_bp, hit_15m, price_60m, ret_60m_bp, hit_60m, "
                    "evaluated_at, engine_ver) "
                    f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,{int(LIVE_ENGINE_VER)})",
                    v8_journal_rows,
                )
        con.commit()

    rl_res = update_online_rl_policies(intraday_db=target, target_hit_pct=target_hit_pct)
    return {
        "generated": len(replay_rows),
        "journal_rebuilt": len(v8_journal_rows) if rebuild_live_log else 0,
        "assets": used_assets,
        "exit_tags": exit_tag_counts,
        "bandit_posteriors": list(posteriors.keys()),
        "prob_model": prob_meta,
        "online_rl": rl_res,
    }


def maybe_online_refit_exec_prob_model(
    intraday_db: str | None = None,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
    min_new_live: int = 80,
    min_gap_min: float = 30.0,
    in_process: bool = False,
) -> bool:
    """Incrementally refit the 4-head execution probability ensemble in an isolated child process.

    Running PyTorch CUDA + CatBoost + LightGBM refits inside the long-running WebUI server
    leaks virtual memory arenas on Windows; spawning a single short-lived subprocess returns
    100% of training/CUDA commit charge to the OS on exit.
    """
    global _REFIT_SUBPROC
    target = intraday_db or li.INTRADAY_DB
    if os.getenv("PYTEST_CURRENT_TEST") or os.path.abspath(target) != os.path.abspath(li.INTRADAY_DB):
        return False
    if not os.path.exists(target):
        return False
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_signals_log"):
            return False
        try:
            row_cnt = con.execute(
                "SELECT count(*) FROM live_signals_log WHERE hit_60m IS NOT NULL"
            ).fetchone()
            cur_eval_cnt = int(row_cnt[0] or 0) if row_cnt else 0
        except sqlite3.Error:
            return False
    if cur_eval_cnt < min_new_live:
        return False
    last_eval_cnt = 0
    elapsed_min = 9999.0
    if os.path.exists(LIVE_EXEC_LR_PATH):
        try:
            with open(LIVE_EXEC_LR_PATH, encoding="utf-8") as fh:
                meta = json.load(fh)
            last_eval_cnt = int(meta.get("last_live_eval_count") or 0)
            tr_at = str(meta.get("trained_at") or "")
            if tr_at:
                dt_tr = datetime.fromisoformat(tr_at)
                if dt_tr.tzinfo is None:
                    dt_tr = dt_tr.replace(tzinfo=UTC)
                elapsed_min = max(0.0, (datetime.now(UTC) - dt_tr).total_seconds() / 60.0)
        except Exception:
            pass
    if (cur_eval_cnt - last_eval_cnt) < min_new_live or elapsed_min < min_gap_min:
        return False

    # Isolate heavy TCN/CatBoost/LightGBM training outside the long-running WebUI process
    if not in_process and ("webapp" in sys.modules or os.environ.get("ATRATUS_NO_TORCH") == "1"):
        if os.environ.get("ATRATUS_LOW_RAM") == "1":
            try:
                from core import dashboard as _dash

                if _dash.process_commit_mb() > 1400.0:
                    return False
            except Exception:
                pass
        with _REFIT_PROC_LOCK:
            if _REFIT_SUBPROC is not None and _REFIT_SUBPROC.poll() is None:
                return False
            child_env = os.environ.copy()
            child_env.pop("ATRATUS_NO_TORCH", None)
            child_env["PYTHONUNBUFFERED"] = "1"
            cmd = [
                sys.executable,
                os.path.join(li.BASE_DIR, "live_intraday.py"),
                "--refit-prob-model",
                "--target-precision",
                f"{float(target_hit_pct):.1f}",
            ]
            kwargs: dict = {
                "cwd": li.BASE_DIR,
                "env": child_env,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                # BELOW_NORMAL_PRIORITY_CLASS + CREATE_NO_WINDOW keeps UI responsive
                kwargs["creationflags"] = 0x00004000 | 0x08000000
            try:
                _REFIT_SUBPROC = subprocess.Popen(cmd, **kwargs)
                return True
            except Exception:
                return False

    bootstrap_replay_from_bars(
        intraday_db=target,
        step_bars=1,
        max_per_asset=750,
        target_hit_pct=target_hit_pct,
        rebuild_live_log=False,
        fit_prob_model=True,
        champion_gate=True,
    )
    return True


def rebuild_live_precision_log(
    intraday_db: str | None = None,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
) -> dict:
    """Apply causal `LIVE_ENGINE_VER` precision gates & 60m scalp barriers to `live_signals_log` + `live_rl_replay`."""
    return bootstrap_replay_from_bars(
        intraday_db=intraday_db,
        step_bars=1,
        max_per_asset=900,
        target_hit_pct=target_hit_pct,
        rebuild_live_log=True,
    )


def update_online_rl_policies(
    intraday_db: str | None = None,
    target_hit_pct: float = DEFAULT_TARGET_PRECISION_PCT,
) -> dict:
    """Refit Mistake-Driven Online RL adapters & per-asset/side guards from verified `live_signals_log` + `live_rl_replay`."""
    target = intraday_db or li.INTRADAY_DB
    ensure_online_rl_schema(target)

    replay_rows: list[tuple] = []
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_signals_log"):
            return {"updated": 0, "global": _default_policy_row("_GLOBAL"), "markets": {}}
        cols = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
        ver_filter = ""
        if "engine_ver" in cols:
            from core.live_trading import LIVE_ENGINE_VER

            cnt_v = con.execute(
                "SELECT count(*) FROM live_signals_log "
                "WHERE engine_ver >= ? AND (hit_15m IS NOT NULL OR hit_60m IS NOT NULL)",
                (LIVE_ENGINE_VER,),
            ).fetchone()
            if cnt_v and int(cnt_v[0] or 0) >= 1:
                ver_filter = f" AND engine_ver >= {int(LIVE_ENGINE_VER)}"
            else:
                cnt_v3 = con.execute(
                    "SELECT count(*) FROM live_signals_log "
                    "WHERE engine_ver >= 3 AND (hit_15m IS NOT NULL OR hit_60m IS NOT NULL)"
                ).fetchone()
                if cnt_v3 and int(cnt_v3[0] or 0) >= MIN_FIT_SAMPLES:
                    ver_filter = " AND engine_ver >= 3"
        live_verified_by_mkt: dict[str, int] = {}
        for m_v, c_v in con.execute(
            "SELECT UPPER(COALESCE(market, 'US')), COUNT(*) FROM live_signals_log "
            f"WHERE (hit_15m IS NOT NULL OR hit_60m IS NOT NULL){ver_filter} "
            "GROUP BY UPPER(COALESCE(market, 'US'))"
        ).fetchall():
            live_verified_by_mkt[str(m_v)] = live_verified_by_mkt.get(str(m_v), 0) + int(c_v or 0)
        rows = con.execute(
            "SELECT asset, market, side, exec_score, entry_price, vwap, ofi, wait_adv_bp, "
            "ret_15m_bp, ret_60m_bp, hit_15m, hit_60m, recorded_at, bucket_ts, verdict "
            "FROM live_signals_log "
            f"WHERE (hit_15m IS NOT NULL OR hit_60m IS NOT NULL){ver_filter} "
            "ORDER BY id DESC LIMIT 4000"
        ).fetchall()
        rows = list(reversed(rows))
        # Deduplicate legacy multi-horizon fan-out rows sharing the same base bucket,
        # asset, side, and entry price so correlated duplicates cannot skew RL updates.
        dedup_rows: list[tuple] = []
        seen_live_fanout: dict[tuple, int] = {}
        for rr in rows:
            a_d = str(rr[0] or "").upper()
            s_d = int(rr[2] or 1)
            px_d = round(float(rr[4] or 0.0), 8)
            b_raw = str(rr[13] or rr[12] or "")
            b_base = b_raw.split("#", 1)[0][:16]
            is_base_60 = "#" not in b_raw
            dk = (a_d, s_d, b_base, px_d)
            if dk not in seen_live_fanout:
                seen_live_fanout[dk] = len(dedup_rows)
                dedup_rows.append(rr)
            elif is_base_60:
                dedup_rows[seen_live_fanout[dk]] = rr
        rows = dedup_rows
        # Use synthetic replay strictly as a cold-start / low-sample prior so raw candidate bars
        # never dilute the newest 30% live OOS gate once enough real live outcomes exist.
        replay_budget = max(0, 3000 - len(rows))
        if replay_budget > 0 and _has_table(con, "live_rl_replay"):
            try:
                replay_rows = con.execute(
                    "SELECT asset, market, side, exec_score, entry_price, vwap, ofi, wait_adv_bp, "
                    "ret_15m_bp, ret_60m_bp, hit_15m, hit_60m, ts, ts, 'EXECUTE NOW' "
                    "FROM live_rl_replay ORDER BY ts DESC LIMIT ?",
                    (replay_budget,),
                ).fetchall()
                replay_rows = list(reversed(replay_rows))
            except sqlite3.Error:
                replay_rows = []
        has_live_verified = sum(live_verified_by_mkt.values()) > 0
        total_verified_by_mkt = live_verified_by_mkt if has_live_verified else {}
        total_verified_global = sum(total_verified_by_mkt.values())

    # Cold-start replay prior strictly precedes live outcomes so the newest 30% OOS gate stays pure live
    replay_tagged = sorted(
        [(r, 0.45, False) for r in replay_rows],
        key=lambda item: str(item[0][12] or item[0][13] or ""),
    )
    live_tagged = sorted(
        [(r, 2.0, True) for r in rows],
        key=lambda item: str(item[0][12] or item[0][13] or ""),
    )
    combined_tagged = replay_tagged + live_tagged

    # Cluster de-correlation: count simultaneous entries in the same `(market, bucket_ts)` -> weight 1/sqrt(k)
    cluster_counts: dict[tuple[str, str], int] = {}
    for row_r, _, _ in combined_tagged:
        ck = (str(row_r[1] or "US").upper(), str(row_r[13] or row_r[12] or "")[:13])
        cluster_counts[ck] = cluster_counts.get(ck, 0) + 1

    # Sample tuple: (phi, net_bp, hit_v, exec_score, ofi_signed, cluster_w, is_live)
    by_mkt: dict[str, list[tuple[np.ndarray, float, float, float, float, float, bool]]] = {}
    all_samples: list[tuple[np.ndarray, float, float, float, float, float, bool]] = []
    mistake_records: list[tuple[str, str, int, float, float, str, str]] = []
    arm_records: dict[str, list[tuple[float, float]]] = {}

    for row_r, src_w, is_live in combined_tagged:
        asset, mkt, side, escore, epx, vwap, ofi, wbp, r15, r60, h15, h60, rec_at, b_ts = row_r[:14]
        verdict_r = str(row_r[14] or "") if len(row_r) > 14 else ""
        a_key = str(asset or "").upper()
        m_key = str(mkt or "US").upper()
        s_int = int(side or 1)
        fric = MARKET_FRICTION_BP.get(m_key, 3.0)
        # Primary realized outcome: +60m barrier/close when closed, otherwise interim +15m
        if h60 is not None and r60 is not None:
            raw_ret = float(r60)
            hit_v = float(h60)
        elif r15 is not None:
            raw_ret = float(r15)
            hit_v = float(h15 if h15 is not None else (1.0 if raw_ret > 0 else 0.0))
        else:
            raw_ret = 0.0
            hit_v = 0.0

        net_bp = float(np.clip(raw_ret - fric, -250.0, 250.0))
        phi = _feature_vec(s_int, float(epx or 0.0), vwap, ofi, wbp)
        ofi_s = float(s_int) * float(ofi or 0.0)
        ck = (m_key, str(b_ts or rec_at or "")[:13])
        c_w = src_w / math.sqrt(max(1, cluster_counts.get(ck, 1)))
        sample = (phi, net_bp, hit_v, float(escore or 74.0), ofi_s, c_w, is_live)
        all_samples.append(sample)
        by_mkt.setdefault(m_key, []).append(sample)
        # Mistake guards track only actual live trades so replay never triggers false asset cooldowns
        if is_live and a_key:
            mistake_records.append((a_key, m_key, s_int, net_bp, hit_v, str(rec_at or b_ts or ""), str(b_ts or rec_at or "")))
            arm_name = "VWAP_PULLBACK" if verdict_r.upper() == "PULLBACK HIT" else "TREND_SURGE"
            arm_records.setdefault(f"{m_key}:{arm_name}", []).append((net_bp, hit_v))

    now_dt = datetime.now(UTC)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fitted: dict[str, dict] = {}

    window_n = len(all_samples)
    if all_samples:
        Xg = np.vstack([s[0] for s in all_samples])
        yg = np.array([s[1] for s in all_samples], dtype=float)
        hg = np.array([s[2] for s in all_samples], dtype=float)
        sg = np.array([s[3] for s in all_samples], dtype=float)
        og = np.array([s[4] for s in all_samples], dtype=float)
        cwg = np.array([s[5] for s in all_samples], dtype=float)
        lhg = np.array([s[2] for s in all_samples if s[6]], dtype=float)
        lng = np.array([s[1] for s in all_samples if s[6]], dtype=float)
        glob = _derive_bounded_params(
            "_GLOBAL", Xg, yg, hg, scores=sg, ofi_signed=og, target_hit_pct=target_hit_pct,
            cluster_weights=cwg, live_hits=lhg, live_nets=lng,
        )
        glob["n_eval"] = max(int(glob["n_eval"]), int(total_verified_global))
    else:
        glob = _default_policy_row("_GLOBAL")
    glob["updated_at"] = now_iso
    fitted["_GLOBAL"] = glob

    for m_key, m_samples in sorted(by_mkt.items()):
        Xm = np.vstack([s[0] for s in m_samples])
        ym = np.array([s[1] for s in m_samples], dtype=float)
        hm = np.array([s[2] for s in m_samples], dtype=float)
        sm = np.array([s[3] for s in m_samples], dtype=float)
        om = np.array([s[4] for s in m_samples], dtype=float)
        cwm = np.array([s[5] for s in m_samples], dtype=float)
        lhm = np.array([s[2] for s in m_samples if s[6]], dtype=float)
        lnm = np.array([s[1] for s in m_samples if s[6]], dtype=float)
        mp = _derive_bounded_params(
            m_key, Xm, ym, hm, scores=sm, ofi_signed=om, target_hit_pct=target_hit_pct,
            cluster_weights=cwm, live_hits=lhm, live_nets=lnm,
        )
        mp["n_eval"] = max(int(mp["n_eval"]), int(total_verified_by_mkt.get(m_key, 0)))
        mp["updated_at"] = now_iso
        fitted[m_key] = mp

    cf_healed = _load_cf_healed_keys(target, now_dt)
    guard_rows, n_blk_assets, n_blk_sides = _compute_mistake_guards(
        mistake_records, now_iso, cf_healed=cf_healed, target_hit_pct=target_hit_pct
    )
    for arm_key, vals in sorted(arm_records.items()):
        rec_vals = vals[-120:]
        n_ev_a = len(rec_vals)
        if n_ev_a == 0:
            continue
        n_hits_a = int(sum(1 for _, h in rec_vals if h >= 0.5))
        n_misses_a = n_ev_a - n_hits_a
        hr_a = round(100.0 * n_hits_a / n_ev_a, 1)
        mean_a = round(float(np.mean([v[0] for v in rec_vals])), 2)
        guard_rows.append((
            "MKT_ARM",
            arm_key,
            now_iso,
            n_ev_a,
            n_hits_a,
            n_misses_a,
            0,
            hr_a,
            mean_a,
            0,
            0.0,
            f"Arm {hr_a:.0f}% ({mean_a:+.1f} bp, n={n_ev_a})",
        ))

    to_write = [
        (
            k,
            v["updated_at"],
            v["status"],
            v["n_eval"],
            v["hit_rate_pct"],
            v["mean_net_bp"],
            v["oos_lift_bp"],
            v["snell_thr_bp"],
            v["w_vwap"],
            v["w_ofi"],
            v["caution_score"],
            v["min_score_thr"],
            v["min_ofi_thr"],
            v["oos_hit_pct"],
            v["n_mistakes"],
            json.dumps(v["theta"]),
        )
        for k, v in fitted.items()
    ]

    if glob["n_eval"] > window_n:
        summary_txt = (
            f"Learned from {glob['n_eval']} verified (rolling {window_n}, {glob['n_mistakes']} misses): "
            f"blocked {n_blk_sides} side(s) & {n_blk_assets} asset(s); "
            f"calibrated min_score={glob['min_score_thr']:.0f}, min_ofi={glob['min_ofi_thr']:.2f} "
            f"-> OOS {glob['oos_hit_pct']:.1f}% (target {target_hit_pct:.0f}%)"
        )
    else:
        summary_txt = (
            f"Learned from {glob['n_eval']} evals ({glob['n_mistakes']} misses): "
            f"blocked {n_blk_sides} side(s) & {n_blk_assets} asset(s); "
            f"calibrated min_score={glob['min_score_thr']:.0f}, min_ofi={glob['min_ofi_thr']:.2f} "
            f"-> OOS {glob['oos_hit_pct']:.1f}% (target {target_hit_pct:.0f}%)"
        )

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        con.executemany(
            "INSERT OR REPLACE INTO live_rl_policy_state "
            "(market, updated_at, status, n_eval, hit_rate_pct, mean_net_bp, oos_lift_bp, "
            "snell_thr_bp, w_vwap, w_ofi, caution_score, min_score_thr, min_ofi_thr, "
            "oos_hit_pct, n_mistakes, theta_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            to_write,
        )
        con.execute("DELETE FROM live_rl_asset_stats")
        if guard_rows:
            con.executemany(
                "INSERT OR REPLACE INTO live_rl_asset_stats "
                "(scope_type, scope_key, updated_at, n_eval, n_hits, n_misses, consec_losses, "
                "hit_rate_pct, mean_net_bp, blocked, penalty_score, reason) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                guard_rows,
            )
        if glob["n_eval"] > 0:
            # Avoid duplicate identical log lines within the same cycle if n_eval & thresholds didn't change
            last_log = con.execute(
                "SELECT n_eval, n_mistakes, blocked_assets, blocked_sides, min_score_thr, target_hit_pct "
                "FROM live_rl_learning_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            cur_sig = (
                glob["n_eval"],
                glob["n_mistakes"],
                n_blk_assets,
                n_blk_sides,
                glob["min_score_thr"],
                round(float(target_hit_pct), 1),
            )
            if last_log != cur_sig:
                con.execute(
                    "INSERT INTO live_rl_learning_log "
                    "(recorded_at, n_eval, n_mistakes, blocked_assets, blocked_sides, "
                    "global_hit_pct, oos_hit_pct, target_hit_pct, min_score_thr, min_ofi_thr, summary) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        now_iso,
                        glob["n_eval"],
                        glob["n_mistakes"],
                        n_blk_assets,
                        n_blk_sides,
                        glob["hit_rate_pct"],
                        glob["oos_hit_pct"],
                        round(float(target_hit_pct), 1),
                        glob["min_score_thr"],
                        glob["min_ofi_thr"],
                        summary_txt,
                    ),
                )
        con.commit()

    try:
        maybe_online_refit_exec_prob_model(intraday_db=target, target_hit_pct=target_hit_pct)
    except Exception:
        pass

    return {
        "updated": len(to_write),
        "blocked_assets": n_blk_assets,
        "blocked_sides": n_blk_sides,
        "summary": summary_txt,
        "global": glob,
        "markets": {k: v for k, v in fitted.items() if k != "_GLOBAL"},
    }


def load_mistake_guards(intraday_db: str | None = None) -> dict[str, dict[str, dict]]:
    """Read per-asset, per-(market, side), and per-(market, arm) stats (read-only safe)."""
    empty = {"assets": {}, "sides": {}, "arms": {}, "blocked_list": []}
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return empty
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_rl_asset_stats"):
            return empty
        try:
            rows = con.execute(
                "SELECT scope_type, scope_key, n_eval, n_hits, n_misses, consec_losses, "
                "hit_rate_pct, mean_net_bp, blocked, penalty_score, reason "
                "FROM live_rl_asset_stats ORDER BY blocked DESC, consec_losses DESC, hit_rate_pct ASC"
            ).fetchall()
        except sqlite3.Error:
            return empty

    assets_map: dict[str, dict] = {}
    sides_map: dict[str, dict] = {}
    arms_map: dict[str, dict] = {}
    blocked_list: list[dict] = []
    for r in rows:
        item = {
            "scope_type": r[0],
            "scope_key": r[1],
            "n_eval": int(r[2] or 0),
            "n_hits": int(r[3] or 0),
            "n_misses": int(r[4] or 0),
            "consec_losses": int(r[5] or 0),
            "hit_rate_pct": float(r[6] or 0.0),
            "mean_net_bp": float(r[7] or 0.0),
            "blocked": bool(r[8]),
            "penalty_score": float(r[9] or 0.0),
            "reason": r[10] or "",
        }
        if r[0] == "ASSET":
            assets_map[r[1]] = item
        elif r[0] == "MKT_ARM":
            arms_map[r[1]] = item
        else:
            sides_map[r[1]] = item
        if item["blocked"]:
            blocked_list.append(item)
    return {"assets": assets_map, "sides": sides_map, "arms": arms_map, "blocked_list": blocked_list}


def latest_learning_log(limit: int = 15, intraday_db: str | None = None) -> list[dict]:
    """Return recent Online RL self-learning cycle snapshots."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_rl_learning_log"):
            return []
        try:
            rows = con.execute(
                "SELECT id, recorded_at, n_eval, n_mistakes, blocked_assets, blocked_sides, "
                "global_hit_pct, oos_hit_pct, target_hit_pct, min_score_thr, min_ofi_thr, summary "
                "FROM live_rl_learning_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        except sqlite3.Error:
            return []
    return [
        {
            "id": r[0],
            "recorded_at": (r[1] or "")[:19].replace("T", " "),
            "n_eval": int(r[2] or 0),
            "n_mistakes": int(r[3] or 0),
            "blocked_assets": int(r[4] or 0),
            "blocked_sides": int(r[5] or 0),
            "global_hit_pct": round(float(r[6] or 0.0), 1),
            "oos_hit_pct": round(float(r[7] or 0.0), 1),
            "target_hit_pct": round(float(r[8] or DEFAULT_TARGET_PRECISION_PCT), 0),
            "min_score_thr": round(float(r[9] or 62.0), 1),
            "min_ofi_thr": round(float(r[10] or 0.04), 2),
            "summary": r[11] or "",
        }
        for r in rows
    ]


def load_online_rl_policies(intraday_db: str | None = None) -> dict[str, dict]:
    """Read persisted `live_rl_policy_state` rows (read-only safe, zero DDL)."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return {"_GLOBAL": _default_policy_row("_GLOBAL")}
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_rl_policy_state"):
            return {"_GLOBAL": _default_policy_row("_GLOBAL")}
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(live_rl_policy_state)").fetchall()}
            has_ext = {"min_score_thr", "min_ofi_thr", "oos_hit_pct", "n_mistakes"}.issubset(cols)
            if has_ext:
                rows = con.execute(
                    "SELECT market, updated_at, status, n_eval, hit_rate_pct, mean_net_bp, "
                    "oos_lift_bp, snell_thr_bp, w_vwap, w_ofi, caution_score, theta_json, "
                    "min_score_thr, min_ofi_thr, oos_hit_pct, n_mistakes "
                    "FROM live_rl_policy_state"
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT market, updated_at, status, n_eval, hit_rate_pct, mean_net_bp, "
                    "oos_lift_bp, snell_thr_bp, w_vwap, w_ofi, caution_score, theta_json "
                    "FROM live_rl_policy_state"
                ).fetchall()
        except sqlite3.Error:
            return {"_GLOBAL": _default_policy_row("_GLOBAL")}

    out: dict[str, dict] = {}
    for r in rows:
        try:
            theta = json.loads(r[11]) if r[11] else [0.0] * 5
        except Exception:
            theta = [0.0] * 5
        out[r[0]] = {
            "market": r[0],
            "updated_at": r[1] or "",
            "status": r[2] or "ANCHOR",
            "n_eval": int(r[3] or 0),
            "hit_rate_pct": float(r[4] or 0.0),
            "mean_net_bp": float(r[5] or 0.0),
            "oos_lift_bp": float(r[6] or 0.0),
            "snell_thr_bp": float(r[7] or BASE_SNELL_THR_BP),
            "w_vwap": float(r[8] or 1.0),
            "w_ofi": float(r[9] or 1.0),
            "caution_score": float(r[10] or 0.0),
            "min_score_thr": float(r[12]) if len(r) > 12 and r[12] is not None else 62.0,
            "min_ofi_thr": float(r[13]) if len(r) > 13 and r[13] is not None else 0.04,
            "oos_hit_pct": float(r[14]) if len(r) > 14 and r[14] is not None else 0.0,
            "n_mistakes": int(r[15]) if len(r) > 15 and r[15] is not None else 0,
            "theta": theta,
        }
    out.setdefault("_GLOBAL", _default_policy_row("_GLOBAL"))
    return out


def policy_for_market(policies: dict[str, dict], market: str) -> dict:
    """Resolve effective policy for `market`, falling back to `_GLOBAL` when market has <6 samples."""
    m = policies.get(str(market or "").upper())
    if m and m.get("n_eval", 0) >= MIN_FIT_SAMPLES:
        return m
    return policies.get("_GLOBAL") or _default_policy_row("_GLOBAL")


def score_online_q_residual(
    policy: dict,
    side: int,
    price: float,
    vwap: float | None,
    ofi: float | None,
    wait_adv_bp: float | None,
) -> float:
    """Predict bounded Trust-Region Q-residual `delta_q_bp` in `[-12.0, +12.0]` bp."""
    if not policy or policy.get("status") != "ADOPTED":
        return 0.0
    theta = policy.get("theta") or [0.0] * 5
    if len(theta) != 5:
        return 0.0
    phi = _feature_vec(side, price, vwap, ofi, wait_adv_bp)
    val = float(np.dot(np.asarray(theta, dtype=float), phi))
    return round(float(np.clip(val, -TRUST_MAX_DELTA_Q_BP, TRUST_MAX_DELTA_Q_BP)), 2)


def latest_live_signals_journal(limit: int = 80, intraday_db: str | None = None) -> list[dict]:
    """Fetch recent rows from `live_signals_log`, collapsing legacy multi-horizon duplicates."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_signals_log"):
            return []
        try:
            cols_j = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            h_sel = "COALESCE(horizon_min, 60)" if "horizon_min" in cols_j else "60"
            rows = con.execute(
                "SELECT id, bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, stop_price, target_price, "
                f"price_15m, ret_15m_bp, hit_15m, price_60m, ret_60m_bp, hit_60m, {h_sel} "
                "FROM live_signals_log ORDER BY id DESC LIMIT ?",
                (int(limit) * 3,),
            ).fetchall()
        except sqlite3.Error:
            return []

    out: list[dict] = []
    seen_pos: dict[tuple, int] = {}
    for r in rows:
        b_ts_r = str(r[1] or "")
        h_m = int(r[20] or 60)
        if h_m == 60 and "#" in b_ts_r:
            try:
                h_m = int(b_ts_r.split("#", 1)[1].rstrip("m"))
            except ValueError:
                h_m = 60
        dk = (
            str(r[3] or "").upper(),
            int(r[5] or 1),
            b_ts_r.split("#", 1)[0][:16] if b_ts_r else str(r[2] or "")[:16],
            round(float(r[8] or 0.0), 8),
        )
        h15, h60 = r[16], r[19]
        hit_primary = h60 if h60 is not None else h15
        item = {
            "id": r[0],
            "recorded_at": (r[2] or "")[:19].replace("T", " "),
            "asset": r[3],
            "market": r[4] or "US",
            "side": int(r[5] or 1),
            "side_label": "LONG" if int(r[5] or 1) > 0 else "SHORT",
            "horizon_min": h_m,
            "horizon_tag": f"{h_m}m",
            "verdict": r[6],
            "exec_score": round(float(r[7] or 0.0), 1),
            "entry_price": float(r[8] or 0.0),
            "vwap": float(r[9]) if r[9] is not None else None,
            "ofi": float(r[10]) if r[10] is not None else None,
            "wait_adv_bp": float(r[11]) if r[11] is not None else None,
            "stop_price": float(r[12]) if r[12] is not None else None,
            "target_price": float(r[13]) if r[13] is not None else None,
            "price_15m": float(r[14]) if r[14] is not None else None,
            "ret_15m_bp": round(float(r[15]), 1) if r[15] is not None else None,
            "hit_15m": h15,
            "price_60m": float(r[17]) if r[17] is not None else None,
            "ret_60m_bp": round(float(r[18]), 1) if r[18] is not None else None,
            "hit_60m": h60,
            "outcome": "hits" if hit_primary == 1 else ("misses" if hit_primary == 0 else "pending"),
        }
        prev_idx = seen_pos.get(dk)
        if prev_idx is None:
            seen_pos[dk] = len(out)
            out.append(item)
        elif h_m > int(out[prev_idx]["horizon_min"]):
            out[prev_idx] = item
        if len(out) >= int(limit) * 2:
            break
    return out[: int(limit)]


# ---------------------------------------------------------------------------
# Contextual Multi-Arm Execution Bandit & Persistent Bandit Decision Log
# ---------------------------------------------------------------------------


def build_bandit_context_vec(
    path_eff: float = 0.5,
    vwap_z: float = 0.0,
    ofi_5m_signed: float = 0.0,
    lag_gap_signed_bp: float = 0.0,
    swing_bp: float = 12.0,
) -> np.ndarray:
    """Build 6-dim regime vector `[1, peff_c, vz_c, ofi5_s, lag_c, vol_c]` for Linear Thompson Sampling."""
    return np.array(
        [
            1.0,
            float(np.clip(float(path_eff) - 0.5, -0.5, 0.5)) * 2.0,
            float(np.clip(float(vwap_z) / 2.0, -1.5, 1.5)),
            float(np.clip(float(ofi_5m_signed), -1.0, 1.0)),
            float(np.clip(float(lag_gap_signed_bp) / 20.0, -2.0, 2.0)),
            float(np.clip((float(swing_bp) - 14.0) / 14.0, -1.0, 2.0)),
        ],
        dtype=np.float64,
    )


def fit_bandit_posteriors(
    obs_by_arm: dict[str, list[tuple[np.ndarray, float, float]]],
    prior_lambda: float = 6.0,
    reward_sigma: float = 18.0,
) -> dict[str, dict]:
    """Fit conjugate Ridge/Gaussian posterior `(mu_a, cov_a)` per contextual bandit arm."""
    out: dict[str, dict] = {}
    d = BANDIT_CONTEXT_DIM
    eye = np.eye(d, dtype=np.float64)
    for arm, items in sorted(obs_by_arm.items()):
        if not items:
            continue
        rec = items[-600:]
        X = np.vstack([it[0] for it in rec])
        y = np.array([it[1] for it in rec], dtype=np.float64)
        hits = np.array([it[2] for it in rec], dtype=np.float64)
        A = prior_lambda * eye + (X.T @ X)
        b = X.T @ y
        try:
            A_inv = np.linalg.inv(A)
            mu = A_inv @ b
            cov = (reward_sigma ** 2) * A_inv
        except np.linalg.LinAlgError:
            mu = np.zeros(d, dtype=np.float64)
            cov = (reward_sigma ** 2 / prior_lambda) * eye
        out[arm] = {
            "arm": arm,
            "n_obs": len(rec),
            "hit_rate_pct": round(float(np.mean(hits) * 100.0), 1),
            "mean_net_bp": round(float(np.mean(y)), 2),
            "mu": [round(float(v), 5) for v in np.clip(mu, -25.0, 25.0)],
            "cov": [[round(float(c), 5) for c in row] for row in cov],
        }
    return out


def load_bandit_posteriors(intraday_db: str | None = None) -> dict[str, dict]:
    """Read persisted Linear Thompson Sampling posteriors (read-only safe)."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return {}
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_rl_bandit_posterior"):
            return {}
        try:
            rows = con.execute(
                "SELECT arm, updated_at, n_obs, hit_rate_pct, mean_net_bp, mu_json, cov_json "
                "FROM live_rl_bandit_posterior"
            ).fetchall()
        except sqlite3.Error:
            return {}
    out: dict[str, dict] = {}
    for r in rows:
        try:
            mu = json.loads(r[5]) if r[5] else [0.0] * BANDIT_CONTEXT_DIM
            cov = json.loads(r[6]) if r[6] else (np.eye(BANDIT_CONTEXT_DIM) * 10.0).tolist()
        except Exception:
            continue
        out[str(r[0])] = {
            "arm": str(r[0]),
            "updated_at": r[1] or "",
            "n_obs": int(r[2] or 0),
            "hit_rate_pct": float(r[3] or 0.0),
            "mean_net_bp": float(r[4] or 0.0),
            "mu": mu,
            "cov": cov,
        }
    return out


def select_bandit_arm(
    verdict: str,
    side: int,
    exec_score: float,
    online_q_bp: float = 0.0,
    online_policy: dict | None = None,
    is_pinned_live: bool = False,
    arm_stats: dict | None = None,
    market: str | None = None,
    context_vec: np.ndarray | None = None,
    bandit_posteriors: dict[str, dict] | None = None,
    lead_lag_ready: bool = False,
    sample_thompson: bool = False,
) -> dict:
    """Contextual Bayesian bandit (Linear Thompson / posterior-UCB) selecting arm & TP multiplier.

    Returns `{arm, action, ucb_score, snell_thr_bp, tp_mult, expected_arm_bp}`.
    """
    v = str(verdict or "WATCH").upper()
    s_lbl = "BUY" if int(side or 0) > 0 else ("SELL" if int(side or 0) < 0 else "FLAT")
    pol = online_policy or {}
    snell_thr = float(pol.get("snell_thr_bp") or BASE_SNELL_THR_BP)
    n_eval = max(0, int(pol.get("n_eval") or 0))
    mean_bp = float(pol.get("mean_net_bp") or 0.0)
    ucb_explore = 4.0 / math.sqrt(n_eval + 1.0)
    tp_mult = 1.0
    expected_arm_bp = 0.0

    def _arm_post_score(arm_name: str) -> float:
        if context_vec is None or not bandit_posteriors or arm_name not in bandit_posteriors:
            return 0.0
        post = bandit_posteriors[arm_name]
        mu = np.asarray(post.get("mu") or [0.0] * BANDIT_CONTEXT_DIM, dtype=np.float64)
        cov = np.asarray(post.get("cov") or np.eye(BANDIT_CONTEXT_DIM) * 10.0, dtype=np.float64)
        x = np.asarray(context_vec, dtype=np.float64)
        if len(mu) != len(x) or cov.shape != (len(x), len(x)):
            return 0.0
        if sample_thompson:
            try:
                theta_s = np.random.default_rng().multivariate_normal(mu, cov * 0.25)
                return float(np.clip(x @ theta_s, -15.0, 20.0))
            except Exception:
                pass
        mean_r = float(x @ mu)
        std_r = math.sqrt(max(0.0, float(x @ cov @ x)))
        return float(np.clip(mean_r + 0.35 * std_r, -15.0, 20.0))

    if v in ("STOP BREACHED", "TAKE PROFIT NEAR"):
        arm = "DEFENSIVE_EXIT"
        action = "TP_NEAR" if v == "TAKE PROFIT NEAR" else "STOP_HIT"
    elif v == "PULLBACK HIT":
        if lead_lag_ready:
            s_pb = _arm_post_score("VWAP_PULLBACK")
            s_ll = _arm_post_score("LEAD_LAG_CATCHUP")
            if s_ll > s_pb + 0.5:
                arm, action, tp_mult, expected_arm_bp = "LEAD_LAG_CATCHUP", f"{s_lbl}_CATCHUP", 1.20, s_ll
            else:
                arm, action, tp_mult, expected_arm_bp = "VWAP_PULLBACK", f"{s_lbl}_PULLBACK", 0.92, s_pb
        else:
            arm, action, tp_mult = "VWAP_PULLBACK", f"{s_lbl}_PULLBACK", 0.92
            expected_arm_bp = _arm_post_score("VWAP_PULLBACK")
    elif v == "EXECUTE NOW":
        if lead_lag_ready and not is_pinned_live:
            arm, action, tp_mult = "LEAD_LAG_CATCHUP", f"{s_lbl}_CATCHUP", 1.22
            expected_arm_bp = _arm_post_score("LEAD_LAG_CATCHUP")
        elif is_pinned_live:
            arm, action, tp_mult = "MICRO_SCALP", f"{s_lbl}_LIVE", 0.95
            expected_arm_bp = _arm_post_score("MICRO_SCALP")
        else:
            peff_val = float(context_vec[1]) * 0.5 + 0.5 if (context_vec is not None and len(context_vec) >= 2) else 0.5
            if peff_val >= 0.52:
                arm, action, tp_mult = "TREND_SURGE", f"{s_lbl}_SURGE", 1.22
                expected_arm_bp = _arm_post_score("TREND_SURGE")
            else:
                s_tr = _arm_post_score("TREND_SURGE")
                s_pb = _arm_post_score("VWAP_PULLBACK")
                if bandit_posteriors and s_pb > s_tr + 1.0:
                    arm, action, tp_mult, expected_arm_bp = "VWAP_PULLBACK", f"{s_lbl}_PULLBACK", 0.88, s_pb
                else:
                    arm, action, tp_mult, expected_arm_bp = "TREND_SURGE", f"{s_lbl}_SURGE", 1.05, s_tr
    elif v in ("WAIT PULLBACK", "WAIT SPREAD", "HOLD POSITION"):
        arm = "WAIT_PATIENCE"
        action = "HOLD" if v == "HOLD POSITION" else ("SPREAD_WAIT" if v == "WAIT SPREAD" else "WAIT")
    else:
        arm = "WAIT_PATIENCE"
        action = "WATCH"

    arm_edge = 0.0
    if arm_stats and market:
        lookup_arm = arm if arm in ("VWAP_PULLBACK", "LEAD_LAG_CATCHUP") else "TREND_SURGE"
        st = arm_stats.get(f"{str(market).upper()}:{lookup_arm}")
        if st and int(st.get("n_eval") or 0) >= 4:
            arm_edge = float(np.clip(float(st.get("mean_net_bp") or 0.0) * 0.25, -3.0, 3.0))

    post_bonus = float(np.clip(expected_arm_bp * 0.20, -2.5, 3.5))
    ucb_score = round(
        float(exec_score)
        + 0.4 * float(online_q_bp)
        + 0.15 * float(np.clip(mean_bp, -20.0, 20.0))
        + arm_edge
        + post_bonus
        + ucb_explore,
        1,
    )

    return {
        "arm": arm,
        "action": action,
        "ucb_score": ucb_score,
        "snell_thr_bp": snell_thr,
        "tp_mult": round(float(tp_mult), 2),
        "expected_arm_bp": round(float(expected_arm_bp), 2),
    }


def record_bandit_decisions(rows: list[dict], intraday_db: str | None = None) -> int:
    """Persist contextual bandit arm choices & transitions to `live_bandit_log`.

    Logs every active entry/exit arm once per 5-minute bucket, and logs `WAIT_PATIENCE`
    whenever an asset transitions arms/actions (so the chart tracks every bandit movement
    without spamming identical WAIT rows every 5 seconds).
    """
    if not rows:
        return 0
    target = intraday_db or li.INTRADAY_DB
    ensure_online_rl_schema(target)

    now = datetime.now(UTC)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    b_min_1m = now.replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    b_min_5m = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Fetch last recorded (arm, action) per asset so transitions are always captured
    last_state: dict[str, tuple[str, str]] = {}
    with closing(li.connect_intraday(target, ro=True)) as con:
        if _has_table(con, "live_bandit_log"):
            try:
                assets = list({str(r["asset"]).upper() for r in rows if r.get("asset")})
                if assets:
                    ph = ",".join("?" for _ in assets)
                    cur_rows = con.execute(
                        f"SELECT asset, arm, action FROM live_bandit_log "
                        f"WHERE id IN (SELECT MAX(id) FROM live_bandit_log WHERE asset IN ({ph}) GROUP BY asset)",
                        assets,
                    ).fetchall()
                    for a, arm, act in cur_rows:
                        last_state[str(a).upper()] = (str(arm), str(act))
            except sqlite3.Error:
                pass

    to_insert = []
    for r in rows:
        asset = str(r.get("asset") or "").upper()
        px = float(r.get("price") or 0.0)
        if not asset or px <= 0:
            continue
        arm = str(r.get("bandit_arm") or "WAIT_PATIENCE")
        action = str(r.get("bandit_action") or "WAIT")
        prev = last_state.get(asset)
        is_transition = (prev is None) or (prev != (arm, action))
        is_active_arm = arm in ("TREND_SURGE", "VWAP_PULLBACK", "MICRO_SCALP", "DEFENSIVE_EXIT")
        if not is_transition and not is_active_arm:
            continue
        bucket_ts = b_min_1m if is_transition else b_min_5m
        to_insert.append((
            bucket_ts,
            now_iso,
            asset,
            str(r.get("market") or "US").upper(),
            arm,
            action,
            int(r.get("side") or 0),
            str(r.get("live_verdict") or "WATCH"),
            float(r.get("exec_score") or 50.0),
            float(r.get("online_q_bp") or 0.0),
            float(r.get("bandit_ucb") or r.get("exec_score") or 50.0),
            px,
            float(r["vwap"]) if r.get("vwap") else None,
            float(r["ofi"]) if r.get("ofi") is not None else None,
            float(r.get("bandit_snell_thr") or BASE_SNELL_THR_BP),
            str(r.get("reason") or "")[:180],
        ))

    if not to_insert:
        return 0

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        cur = con.executemany(
            "INSERT OR IGNORE INTO live_bandit_log "
            "(bucket_ts, recorded_at, asset, market, arm, action, side, verdict, exec_score, "
            "q_bonus_bp, ucb_score, price, vwap, ofi, snell_thr_bp, reason) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            to_insert,
        )
        con.commit()
        return cur.rowcount


def asset_bandit_history(asset: str, limit: int = 120, intraday_db: str | None = None) -> list[dict]:
    """Return recent persisted bandit decisions for a single asset (chronological)."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    asset_up = str(asset or "").upper()
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_bandit_log"):
            return []
        try:
            rows = con.execute(
                "SELECT id, bucket_ts, recorded_at, arm, action, side, verdict, exec_score, "
                "q_bonus_bp, ucb_score, price, vwap, ofi, reason "
                "FROM live_bandit_log WHERE asset = ? ORDER BY id DESC LIMIT ?",
                (asset_up, int(limit)),
            ).fetchall()
        except sqlite3.Error:
            return []
    out = [
        {
            "id": r[0],
            "ts": r[1],
            "recorded_at": (r[2] or "")[:19].replace("T", " "),
            "arm": r[3],
            "action": r[4],
            "side": int(r[5] or 0),
            "verdict": r[6],
            "exec_score": round(float(r[7] or 0.0), 1),
            "q_bonus_bp": round(float(r[8] or 0.0), 2),
            "ucb_score": round(float(r[9] or 0.0), 1),
            "price": float(r[10] or 0.0),
            "vwap": float(r[11]) if r[11] is not None else None,
            "ofi": round(float(r[12]), 3) if r[12] is not None else None,
            "reason": r[13] or "",
        }
        for r in reversed(rows)
    ]
    return out


def latest_bandit_journal(limit: int = 80, intraday_db: str | None = None) -> list[dict]:
    """Return latest global bandit arm decisions across all monitored assets."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_bandit_log"):
            return []
        try:
            rows = con.execute(
                "SELECT id, recorded_at, asset, market, arm, action, side, verdict, "
                "exec_score, q_bonus_bp, ucb_score, price, ofi, reason "
                "FROM live_bandit_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        except sqlite3.Error:
            return []
    return [
        {
            "id": r[0],
            "recorded_at": (r[1] or "")[:19].replace("T", " "),
            "asset": r[2],
            "market": r[3],
            "arm": r[4],
            "action": r[5],
            "side": int(r[6] or 0),
            "side_label": "LONG" if int(r[6] or 0) > 0 else ("SHORT" if int(r[6] or 0) < 0 else "FLAT"),
            "verdict": r[7],
            "exec_score": round(float(r[8] or 0.0), 1),
            "q_bonus_bp": round(float(r[9] or 0.0), 2),
            "ucb_score": round(float(r[10] or 0.0), 1),
            "price": float(r[11] or 0.0),
            "ofi": round(float(r[12]), 2) if r[12] is not None else None,
            "reason": r[13] or "",
        }
        for r in rows
    ]
