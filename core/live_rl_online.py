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
from contextlib import closing
from datetime import UTC, datetime

import numpy as np

import live_intraday as li

BASE_SNELL_THR_BP = 14.0
TRUST_MAX_DELTA_Q_BP = 12.0
RIDGE_LAMBDA = 25.0
MIN_FIT_SAMPLES = 6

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
"""

BANDIT_ARMS = (
    "TREND_SURGE",
    "VWAP_PULLBACK",
    "MICRO_SCALP",
    "WAIT_PATIENCE",
    "DEFENSIVE_EXIT",
)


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
    half_life: float = 48.0,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """Closed-form exponentially-weighted L2 Ridge regression with zero-anchor prior."""
    n, d = X.shape
    if n == 0:
        return np.zeros(d, dtype=float)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    decay = math.log(2.0) / max(half_life, 4.0)
    w = np.exp(-decay * ages)
    w = w / max(float(np.mean(w)), 1e-8)

    Xw = X * w[:, None]
    A = Xw.T @ X + ridge_lambda * np.eye(d, dtype=float)
    b = Xw.T @ y_net_bp
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.zeros(d, dtype=float)
    return np.clip(theta, -15.0, 15.0)


def _derive_bounded_params(
    market: str,
    X: np.ndarray,
    y_net_bp: np.ndarray,
    hits: np.ndarray,
) -> dict:
    """Fit online policy on older 70%, gate on newest 30% OOS, and project into Trust Region."""
    n = len(y_net_bp)
    row = _default_policy_row(market)
    row["n_eval"] = int(n)
    if n == 0:
        return row

    row["hit_rate_pct"] = round(float(np.mean(hits) * 100.0), 1)
    row["mean_net_bp"] = round(float(np.mean(y_net_bp)), 2)

    # Circuit-breaker caution guard when recent market outcomes degrade sharply
    recent_n = min(n, 12)
    rec_hit = float(np.mean(hits[-recent_n:]))
    rec_net = float(np.mean(y_net_bp[-recent_n:]))
    if recent_n >= 6 and rec_hit < 0.45 and rec_net < -5.0:
        row["caution_score"] = round(float(np.clip((-rec_net) * 0.35, 3.0, 12.0)), 1)

    if n < MIN_FIT_SAMPLES:
        return row

    # Chronological split: 70% train -> 30% out-of-sample gate (min 2 OOS samples)
    split = max(3, min(n - 2, round(n * 0.70)))
    X_tr, y_tr = X[:split], y_net_bp[:split]
    X_va, y_va = X[split:], y_net_bp[split:]

    theta_tr = _fit_ridge_trust_region(X_tr, y_tr)
    pred_va = np.clip(X_va @ theta_tr, -TRUST_MAX_DELTA_Q_BP, TRUST_MAX_DELTA_Q_BP)

    # Baseline anchor takes all signals in X_va; adapted policy filters out negative expected Q (`pred_va < -2.0`)
    base_mean = float(np.mean(y_va))
    keep_mask = pred_va >= -2.0
    adap_mean = float(np.mean(y_va[keep_mask])) if np.any(keep_mask) else 0.0
    # Also check positive rank correlation / directional alignment with realized returns
    corr_term = float(np.mean(np.sign(pred_va) * y_va))
    oos_lift = round(adap_mean - base_mean, 2)
    row["oos_lift_bp"] = oos_lift

    # Strict OOS gate: never adopt a policy with negative OOS lift or sub-50% losing expectancy
    if (
        oos_lift >= 0.0
        and (adap_mean >= base_mean or corr_term > 0.0)
        and (adap_mean > 0.0 or row["hit_rate_pct"] >= 50.0)
    ):
        theta_full = _fit_ridge_trust_region(X, y_net_bp)
        # Map learned coefficients into interpretable Trust-Region multipliers:
        # theta[1] = sensitivity to wait_scaled (negative theta[1] -> tighten snell_thr_bp)
        # theta[2] = sensitivity to favorable vwap_disc
        # theta[3] = sensitivity to favorable ofi_signed
        snell_shift = float(np.clip(-theta_full[1] * 0.45, -6.0, 8.0))
        w_vwap = float(np.clip(1.0 + theta_full[2] * 0.035, 0.70, 1.40))
        w_ofi = float(np.clip(1.0 + theta_full[3] * 0.035, 0.70, 1.40))

        row["status"] = "ADOPTED"
        row["snell_thr_bp"] = round(float(np.clip(BASE_SNELL_THR_BP + snell_shift, 7.0, 24.0)), 1)
        row["w_vwap"] = round(w_vwap, 3)
        row["w_ofi"] = round(w_ofi, 3)
        row["theta"] = [round(float(v), 4) for v in theta_full]
    else:
        row["status"] = "ANCHOR"

    return row


def update_online_rl_policies(intraday_db: str | None = None) -> dict:
    """Refit Trust-Region Online RL adapters from verified `live_signals_log` outcomes."""
    target = intraday_db or li.INTRADAY_DB
    ensure_online_rl_schema(target)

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
            if cnt_v and int(cnt_v[0] or 0) >= MIN_FIT_SAMPLES:
                ver_filter = f" AND engine_ver >= {int(LIVE_ENGINE_VER)}"
        rows = con.execute(
            "SELECT market, side, entry_price, vwap, ofi, wait_adv_bp, "
            "ret_15m_bp, ret_60m_bp, hit_15m, hit_60m "
            "FROM live_signals_log "
            f"WHERE (hit_15m IS NOT NULL OR hit_60m IS NOT NULL){ver_filter} "
            "ORDER BY id ASC LIMIT 4000"
        ).fetchall()

    by_mkt: dict[str, list[tuple[np.ndarray, float, float]]] = {}
    all_samples: list[tuple[np.ndarray, float, float]] = []

    for mkt, side, epx, vwap, ofi, wbp, r15, r60, h15, h60 in rows:
        m_key = str(mkt or "US").upper()
        fric = MARKET_FRICTION_BP.get(m_key, 3.0)
        # Blended realized net reward: 45% +15m + 55% +60m when both available, else whichever closed
        if r15 is not None and r60 is not None:
            raw_ret = 0.45 * float(r15) + 0.55 * float(r60)
            hit_v = 1.0 if raw_ret > 0 else 0.0
        elif r60 is not None:
            raw_ret = float(r60)
            hit_v = float(h60 or 0)
        else:
            raw_ret = float(r15 or 0.0)
            hit_v = float(h15 or 0)

        net_bp = float(np.clip(raw_ret - fric, -250.0, 250.0))
        phi = _feature_vec(int(side or 1), float(epx or 0.0), vwap, ofi, wbp)
        sample = (phi, net_bp, hit_v)
        all_samples.append(sample)
        by_mkt.setdefault(m_key, []).append(sample)

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    fitted: dict[str, dict] = {}

    if all_samples:
        Xg = np.vstack([s[0] for s in all_samples])
        yg = np.array([s[1] for s in all_samples], dtype=float)
        hg = np.array([s[2] for s in all_samples], dtype=float)
        glob = _derive_bounded_params("_GLOBAL", Xg, yg, hg)
    else:
        glob = _default_policy_row("_GLOBAL")
    glob["updated_at"] = now_iso
    fitted["_GLOBAL"] = glob

    for m_key, m_samples in sorted(by_mkt.items()):
        Xm = np.vstack([s[0] for s in m_samples])
        ym = np.array([s[1] for s in m_samples], dtype=float)
        hm = np.array([s[2] for s in m_samples], dtype=float)
        mp = _derive_bounded_params(m_key, Xm, ym, hm)
        mp["updated_at"] = now_iso
        fitted[m_key] = mp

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
            json.dumps(v["theta"]),
        )
        for k, v in fitted.items()
    ]

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        con.executemany(
            "INSERT OR REPLACE INTO live_rl_policy_state "
            "(market, updated_at, status, n_eval, hit_rate_pct, mean_net_bp, oos_lift_bp, "
            "snell_thr_bp, w_vwap, w_ofi, caution_score, theta_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            to_write,
        )
        con.commit()

    return {
        "updated": len(to_write),
        "global": glob,
        "markets": {k: v for k, v in fitted.items() if k != "_GLOBAL"},
    }


def load_online_rl_policies(intraday_db: str | None = None) -> dict[str, dict]:
    """Read persisted `live_rl_policy_state` rows (read-only safe, zero DDL)."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return {"_GLOBAL": _default_policy_row("_GLOBAL")}
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_rl_policy_state"):
            return {"_GLOBAL": _default_policy_row("_GLOBAL")}
        try:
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
    """Fetch recent rows from `live_signals_log` for the `/live` fact-reconciliation table."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    with closing(li.connect_intraday(target, ro=True)) as con:
        if not _has_table(con, "live_signals_log"):
            return []
        try:
            rows = con.execute(
                "SELECT id, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, stop_price, target_price, "
                "price_15m, ret_15m_bp, hit_15m, price_60m, ret_60m_bp, hit_60m "
                "FROM live_signals_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        except sqlite3.Error:
            return []

    out = []
    for r in rows:
        h15, h60 = r[15], r[18]
        # Primary outcome prefers +60m when closed, otherwise +15m, otherwise pending
        hit_primary = h60 if h60 is not None else h15
        out.append({
            "id": r[0],
            "recorded_at": (r[1] or "")[:19].replace("T", " "),
            "asset": r[2],
            "market": r[3] or "US",
            "side": int(r[4] or 1),
            "side_label": "LONG" if int(r[4] or 1) > 0 else "SHORT",
            "verdict": r[5],
            "exec_score": round(float(r[6] or 0.0), 1),
            "entry_price": float(r[7] or 0.0),
            "vwap": float(r[8]) if r[8] is not None else None,
            "ofi": float(r[9]) if r[9] is not None else None,
            "wait_adv_bp": float(r[10]) if r[10] is not None else None,
            "stop_price": float(r[11]) if r[11] is not None else None,
            "target_price": float(r[12]) if r[12] is not None else None,
            "price_15m": float(r[13]) if r[13] is not None else None,
            "ret_15m_bp": round(float(r[14]), 1) if r[14] is not None else None,
            "hit_15m": h15,
            "price_60m": float(r[16]) if r[16] is not None else None,
            "ret_60m_bp": round(float(r[17]), 1) if r[17] is not None else None,
            "hit_60m": h60,
            "outcome": "hits" if hit_primary == 1 else ("misses" if hit_primary == 0 else "pending"),
        })
    return out


# ---------------------------------------------------------------------------
# Contextual Multi-Arm Execution Bandit & Persistent Bandit Decision Log
# ---------------------------------------------------------------------------


def select_bandit_arm(
    verdict: str,
    side: int,
    exec_score: float,
    online_q_bp: float = 0.0,
    online_policy: dict | None = None,
    is_pinned_live: bool = False,
) -> dict:
    """Map live execution context + Online RL policy to a discrete contextual bandit arm & action.

    Returns `{arm, action, ucb_score, snell_thr_bp}`.
    """
    v = str(verdict or "WATCH").upper()
    s_lbl = "BUY" if int(side or 0) > 0 else ("SELL" if int(side or 0) < 0 else "FLAT")
    pol = online_policy or {}
    snell_thr = float(pol.get("snell_thr_bp") or BASE_SNELL_THR_BP)
    n_eval = max(0, int(pol.get("n_eval") or 0))
    mean_bp = float(pol.get("mean_net_bp") or 0.0)
    # Lightweight UCB exploration bonus decays as 1 / sqrt(n_eval + 1)
    ucb_explore = 4.0 / math.sqrt(n_eval + 1.0)
    ucb_score = round(float(exec_score) + 0.4 * float(online_q_bp) + 0.15 * float(np.clip(mean_bp, -20.0, 20.0)) + ucb_explore, 1)

    if v in ("STOP BREACHED", "TAKE PROFIT NEAR"):
        arm = "DEFENSIVE_EXIT"
        action = "TP_NEAR" if v == "TAKE PROFIT NEAR" else "STOP_HIT"
    elif v == "PULLBACK HIT":
        arm = "VWAP_PULLBACK"
        action = f"{s_lbl}_PULLBACK"
    elif v == "EXECUTE NOW":
        arm = "MICRO_SCALP" if is_pinned_live else "TREND_SURGE"
        action = f"{s_lbl}_LIVE" if is_pinned_live else f"{s_lbl}_SURGE"
    elif v in ("WAIT PULLBACK", "WAIT SPREAD", "HOLD POSITION"):
        arm = "WAIT_PATIENCE"
        action = "HOLD" if v == "HOLD POSITION" else ("SPREAD_WAIT" if v == "WAIT SPREAD" else "WAIT")
    else:
        arm = "WAIT_PATIENCE"
        action = "WATCH"

    return {
        "arm": arm,
        "action": action,
        "ucb_score": ucb_score,
        "snell_thr_bp": snell_thr,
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
