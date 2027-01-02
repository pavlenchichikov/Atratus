"""Entry/exit timing policy (Stage A rules).

The policy decides WHEN to act on the ensemble's signal - never direction
(the ensemble's job) and never size (Kelly + Taleb's job). Actions are
relative to the raw signal; with DEFAULT_PARAMS the policy reproduces the
baseline (signal == action every bar) exactly.

Pure logic: no DB, no model loading. train_timing.py drives .apply over
history; serve drives policy_step one bar at a time (shadow mode).
"""
import json
import math
import os

import numpy as np

PARAM_SPECS = (
    ("entry_margin", 0.0, 0.10, False),
    ("entry_margin_hi_taleb", 0.0, 0.10, False),
    ("entry_margin_risky", 0.0, 0.10, False),
    ("confirm_days", 0, 3, True),
    ("exit_hysteresis", 0.0, 0.10, False),
    ("max_hold_days", 2, 60, True),
    ("trail_atr", 1.0, 8.0, False),
    ("cooldown_days", 0, 10, True),
    # Added 2026-09-05. 677 of the 1113 closed trades in level_log were held
    # exactly one bar and lost 0.867% each: a round trip costs 0.5% and one
    # bar of edge is worth about 0.0001, so a one-bar trade cannot pay for
    # itself whatever the signal says. This is the parameter that can price
    # that, and the fit is free to leave it at 0 if the evidence disagrees.
    ("min_hold_days", 0, 10, True),
)

DEFAULT_PARAMS = {
    "entry_margin": 0.0, "entry_margin_hi_taleb": 0.0,
    "entry_margin_risky": 0.0, "confirm_days": 0,
    "exit_hysteresis": 0.0, "max_hold_days": 60,
    "trail_atr": 8.0, "cooldown_days": 0, "min_hold_days": 0,
}

# Cross-sectional rank (`q` in [0, 1], centered at 0.5) parameter space for
# `train_timing.py --signal session`. Asymmetric long/short margins (> 0.50
# cleanly disables a losing side), explicit `flip_margin` (so minor dips below
# 0.50 use hysteresis + min_hold rather than firing a 1-bar flip), and causal
# 21-day market-trend bounds (`short_mkt_max`, `long_mkt_min`).
SESSION_PARAM_SPECS = (
    ("entry_margin", 0.0, 0.52, False),
    ("entry_margin_short", 0.0, 0.52, False),
    ("entry_margin_hi_taleb", 0.0, 0.10, False),
    ("entry_margin_risky", 0.0, 0.06, False),
    ("confirm_days", 1, 2, True),
    ("exit_hysteresis", -0.35, 0.52, False),
    ("flip_margin", 0.20, 0.52, False),
    ("short_mkt_max", -0.05, 1.0, False),
    ("long_mkt_min", -1.0, 0.04, False),
    ("max_hold_days", 1, 22, True),
    ("trail_atr", 2.0, 8.0, False),
    ("cooldown_days", 0, 3, True),
    ("min_hold_days", 1, 4, True),
    ("min_z_edge", 0.0, 2.6, False),
    ("ov_weight", 0.0, 0.55, False),
    ("ov_min_z", -1.0, 2.2, False),
    ("long_breadth_min", 0.0, 0.72, False),
    ("short_breadth_max", 0.25, 1.0, False),
    ("trend_align", 0, 1, True),
    ("exit_z_floor", -1.0, 0.8, False),
    ("take_profit_atr", 0.0, 2.0, False),
    ("ibs_max", 0.12, 1.0, False),
    ("rsi2_max", 3.0, 100.0, False),
    ("trend_ma200", 0, 1, True),
    ("mkt_trend_ma", 0, 2, True),
    ("min_atr", 0.0, 0.020, False),
    ("long_br50_min", 0.0, 0.70, False),
)

SESSION_DEFAULT_PARAMS = {
    "entry_margin": 0.44,
    "entry_margin_short": 0.46,
    "entry_margin_hi_taleb": 0.02,
    "entry_margin_risky": 0.0,
    "confirm_days": 1,
    "exit_hysteresis": -0.05,
    "flip_margin": 0.42,
    "short_mkt_max": -0.005,
    "long_mkt_min": -0.03,
    "max_hold_days": 5,
    "trail_atr": 5.0,
    "cooldown_days": 1,
    "min_hold_days": 1,
    "min_z_edge": 1.8,
    "ov_weight": 0.0,
    "ov_min_z": -1.0,
    "long_breadth_min": 0.0,
    "short_breadth_max": 1.0,
    "trend_align": 0,
    "exit_z_floor": -1.0,
    "take_profit_atr": 0.0,
    "ibs_max": 1.0,
    "rsi2_max": 100.0,
    "trend_ma200": 0,
    "mkt_trend_ma": 0,
    "min_atr": 0.0,
    "long_br50_min": 0.0,
    "max_open_per_side": 0,
    "min_tp_ret": 0.0,
}

_SWING = {
    **SESSION_DEFAULT_PARAMS,
    "entry_margin": 0.0,
    "entry_margin_short": 0.52,
    "entry_margin_hi_taleb": 0.0,
    "entry_margin_risky": 0.0,
    "confirm_days": 1,
    "exit_hysteresis": 0.52,
    "flip_margin": 0.52,
    "exit_z_floor": -1.0,
    "trail_atr": 3.0,
    "cooldown_days": 1,
    "min_hold_days": 1,
    "long_mkt_min": -1.0,
    "short_mkt_max": 1.0,
}

_SWING_LS = {
    **_SWING,
    "entry_margin_short": 0.0,
}

SESSION_ANCHORS_BY_MARKET = {
    "RUS": (
        {**_SWING, "entry_margin_short": 0.15, "short_breadth_max": 0.56, "min_z_edge": 0.65, "min_atr": 0.0048, "mkt_trend_ma": 1, "take_profit_atr": 0.55, "trail_atr": 3.8, "max_hold_days": 15},
        {**_SWING_LS, "entry_margin": 0.0, "entry_margin_short": 0.34, "short_breadth_max": 0.48, "min_z_edge": 0.95, "min_atr": 0.0049, "mkt_trend_ma": 1, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
    ),
    "US": (
        {**_SWING, "entry_margin": 0.24, "entry_margin_short": 0.42, "short_breadth_max": 0.42, "min_atr": 0.0085, "min_z_edge": 1.15, "ov_min_z": -1.0, "ibs_max": 0.52, "rsi2_max": 42.0, "trend_ma200": 1, "mkt_trend_ma": 2, "take_profit_atr": 0.62, "trail_atr": 3.8, "max_hold_days": 15},
        {**_SWING, "entry_margin": 0.24, "entry_margin_short": 0.50, "short_breadth_max": 0.40, "min_atr": 0.0094, "min_z_edge": 1.20, "ibs_max": 0.52, "rsi2_max": 42.0, "trend_ma200": 1, "mkt_trend_ma": 2, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.30, "entry_margin_short": 0.36, "short_breadth_max": 0.50, "min_atr": 0.0045, "min_z_edge": 0.75, "ibs_max": 0.65, "rsi2_max": 65.0, "take_profit_atr": 0.70, "trail_atr": 4.2, "max_hold_days": 18, "cooldown_days": 0},
    ),
    "EU": (
        {**_SWING, "min_atr": 0.011, "ov_min_z": -1.0, "trend_ma200": 1, "min_z_edge": 1.15, "take_profit_atr": 0.78, "trail_atr": 3.5, "max_hold_days": 14},
        {**_SWING, "min_atr": 0.011, "trend_ma200": 1, "min_z_edge": 1.15, "take_profit_atr": 0.48, "trail_atr": 3.6, "max_hold_days": 14, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.22, "entry_margin_short": 0.52, "min_atr": 0.0045, "min_z_edge": 0.75, "ov_weight": 0.20, "ov_min_z": -1.0, "ibs_max": 0.92, "rsi2_max": 88.0, "take_profit_atr": 1.15, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
    ),
    "COMMOD": (
        {**_SWING_LS, "entry_margin_short": 0.38, "min_atr": 0.011, "min_z_edge": 1.35, "ov_min_z": 0.5, "rsi2_max": 72.0, "long_mkt_min": -0.02, "mkt_trend_ma": 1, "take_profit_atr": 0.80, "trail_atr": 3.8, "max_hold_days": 15},
        {**_SWING, "min_atr": 0.010, "min_z_edge": 1.10, "rsi2_max": 72.0, "long_mkt_min": -0.02, "mkt_trend_ma": 1, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
    ),
    "FOREX": (
        {**_SWING, "entry_margin_short": 0.38, "min_z_edge": 1.15, "min_atr": 0.0026, "trend_ma200": 1, "long_mkt_min": -0.03, "take_profit_atr": 0.55, "trail_atr": 3.6, "max_hold_days": 14},
        {**_SWING, "entry_margin_short": 0.38, "min_z_edge": 1.18, "min_atr": 0.0026, "trend_ma200": 1, "long_mkt_min": -0.03, "take_profit_atr": 0.48, "trail_atr": 3.6, "max_hold_days": 14, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.18, "entry_margin_short": 0.22, "min_z_edge": 0.65, "min_atr": 0.0010, "trend_align": 1, "ibs_max": 0.92, "rsi2_max": 88.0, "take_profit_atr": 0.65, "min_tp_ret": 0.0012, "trail_atr": 3.6, "max_hold_days": 14, "cooldown_days": 0},
    ),
    "CRYPTO": (
        {**_SWING, "entry_margin_short": 0.22, "min_z_edge": 1.20, "ibs_max": 0.45, "mkt_trend_ma": 1, "short_breadth_max": 0.50, "take_profit_atr": 0.65, "trail_atr": 3.8, "max_hold_days": 14},
        {**_SWING_LS, "entry_margin": 0.24, "entry_margin_short": 0.10, "min_z_edge": 0.55, "ibs_max": 0.86, "mkt_trend_ma": 1, "short_breadth_max": 0.62, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 14, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.24, "entry_margin_short": 0.10, "min_z_edge": 0.85, "ibs_max": 0.86, "mkt_trend_ma": 1, "short_breadth_max": 0.62, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 14, "cooldown_days": 0},
    ),
    "INDICES": (
        {**_SWING, "min_atr": 0.009, "rsi2_max": 20.0, "trend_ma200": 1, "mkt_trend_ma": 2, "min_z_edge": 1.20, "take_profit_atr": 0.80, "trail_atr": 3.8, "max_hold_days": 15},
        {**_SWING, "min_atr": 0.0089, "rsi2_max": 20.0, "trend_ma200": 1, "mkt_trend_ma": 2, "min_z_edge": 1.45, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.52, "entry_margin_short": 0.24, "min_atr": 0.0035, "min_z_edge": 0.70, "ibs_max": 0.92, "rsi2_max": 88.0, "take_profit_atr": 0.58, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
    ),
    "ETFS": (
        {**_SWING, "entry_margin_short": 0.52, "min_atr": 0.008, "min_z_edge": 1.10, "rsi2_max": 25.0, "trend_ma200": 1, "take_profit_atr": 0.65, "trail_atr": 3.8, "max_hold_days": 15},
        {**_SWING, "entry_margin_short": 0.52, "min_atr": 0.0084, "min_z_edge": 0.95, "rsi2_max": 25.0, "trend_ma200": 1, "take_profit_atr": 0.48, "trail_atr": 3.8, "max_hold_days": 15, "cooldown_days": 0},
        {**_SWING_LS, "entry_margin": 0.22, "entry_margin_short": 0.20, "min_atr": 0.0035, "min_z_edge": 0.65, "ibs_max": 0.92, "rsi2_max": 88.0, "mkt_trend_ma": 1, "take_profit_atr": 0.65, "trail_atr": 3.6, "max_hold_days": 14, "cooldown_days": 0},
    ),
}

SESSION_ANCHORS = tuple(a for grp in SESSION_ANCHORS_BY_MARKET.values() for a in grp)

EXTRA_PARAM_KEYS = (
    "entry_margin_short", "flip_margin", "short_mkt_max", "long_mkt_min", "min_z_edge",
    "ov_weight", "ov_min_z", "long_breadth_min", "short_breadth_max", "trend_align", "exit_z_floor",
    "take_profit_atr", "ibs_max", "rsi2_max", "trend_ma200", "mkt_trend_ma", "min_atr", "long_br50_min",
    "max_open_per_side", "min_tp_ret",
)

FRESH_STATE = {"pos": 0, "days_held": 0, "seg_peak": 0.0, "seg_ret": 0.0,
               "cooldown_left": 0, "streak": 0, "last_raw": 0}

POLICY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "timing_policy.json")
# The policy fitted on the session-split day probability (train_timing --signal session). Its own file, its own
# log (core.session_timing) and its own strip on the Sessions page, so the radar's policy on the main model's
# signal and this one never share a column, a file or a record.
SESSION_POLICY_PATH = os.path.join(os.path.dirname(POLICY_PATH), "timing_policy_session.json")


def session_atr(close):
    """14-day mean absolute daily move of a close series (pandas): the atr a policy fitted with
    train_timing --signal session reads, in the units its segment return is kept in."""
    return close.pct_change().abs().rolling(14, min_periods=1).mean()


def session_mkt_r21(closes):
    """Causal 21-day compounded median market return from wide close DataFrame `closes`."""
    med = closes.pct_change(fill_method=None).median(axis=1)
    return (1.0 + med).rolling(21, min_periods=5).apply(np.prod, raw=True) - 1.0


def session_mkt_breadth20(closes):
    """Causal share of assets above their 20-day simple moving average."""
    ma20 = closes.rolling(20, min_periods=10).mean()
    valid = closes.notna() & ma20.notna()
    above = (closes > ma20) & valid
    denom = valid.sum(axis=1).replace(0, np.nan)
    return (above.sum(axis=1) / denom).fillna(0.5)


def session_above_ma50(close):
    """Causal boolean series: close strictly above its 50-day SMA (True during warmup)."""
    ma50 = close.rolling(50, min_periods=20).mean()
    return (close > ma50).where(ma50.notna(), True)


def session_ibs(close, high, low):
    """Internal bar strength `(close - low) / (high - low)` in [0, 1], or None when H/L absent."""
    if high is None or low is None:
        return None
    rng = (high - low).replace(0, np.nan)
    return ((close - low) / rng).clip(0.0, 1.0)


def session_rsi2(close):
    """2-period Wilder EWM RSI in [0, 100], neutral 50.0 during warmup."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    dn = (-d).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    rs = up / dn.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def session_above_ma200(close):
    """Causal boolean series: close strictly above its 200-day SMA (True during warmup)."""
    ma200 = close.rolling(200, min_periods=100).mean()
    return (close > ma200).where(ma200.notna(), True)


def session_mkt_above_ma(closes, window=200):
    """Causal boolean series: equal-weight median market index strictly above its `window`-day SMA."""
    med = closes.pct_change(fill_method=None).median(axis=1).fillna(0.0)
    idx = (1.0 + med).cumprod()
    ma = idx.rolling(window, min_periods=max(10, window // 2)).mean()
    return (idx > ma).where(ma.notna(), True)


def session_mkt_breadth50(closes):
    """Causal share of assets above their 50-day simple moving average."""
    ma50 = closes.rolling(50, min_periods=25).mean()
    valid = closes.notna() & ma50.notna()
    above = (closes > ma50) & valid
    denom = valid.sum(axis=1).replace(0, np.nan)
    return (above.sum(axis=1) / denom).fillna(0.5)


def timing_on():
    return os.getenv("GTRADE_TIMING_POLICY") == "1"


def load_policy(path=None, market=None):
    """RulesPolicy from timing_policy.json, or None when absent/corrupt.

    Version 2 (train_timing --signal session) carries `signal` and per-market
    params: with `market` given, that market's own params when its fit passed,
    else the pooled params, else None (the policy does not act there). The
    returned policy's `.signal` and `.input` (`"prob"` or `"q"`) say what input
    it was fitted on, and the caller must feed it that one.
    """
    try:
        with open(path or POLICY_PATH, encoding="utf-8") as fh:
            blob = json.load(fh)
        chosen = blob.get("params")
        if market is not None and market in (blob.get("by_market") or {}):
            chosen = blob["by_market"][market]
        elif chosen is None and blob.get("by_market"):
            if market is not None:
                return None
            chosen = next(iter(blob["by_market"].values()))
        params = dict(DEFAULT_PARAMS)
        params.update({k: chosen[k] for k in DEFAULT_PARAMS if k in chosen})
        for k in EXTRA_PARAM_KEYS:
            if k in chosen and chosen[k] is not None:
                params[k] = chosen[k]
        pol = RulesPolicy(params)
        pol.signal = blob.get("signal", "model")
        pol.input = blob.get("input", "prob")
        return pol
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _raw_side(prob, buy_thr, sell_thr):
    return 1 if prob > buy_thr else (-1 if prob < sell_thr else 0)


_TIMING_LABELS = {
    ("STAY_OUT", "entry_margin"): ("policy: too weak to enter", True),
    ("STAY_OUT", "confirm"): ("policy: waiting for confirmation", True),
    ("STAY_OUT", "cooldown"): ("policy: cooling down after exit", True),
    ("STAY_OUT", "selloff"): ("policy: no new short after a broad sell-off", True),
    ("STAY_OUT", "regime"): ("policy: market trend against trade", True),
    ("STAY_OUT", "ov_confirm"): ("policy: overnight did not confirm", True),
    ("STAY_OUT", "trend"): ("policy: against trend filter", True),
    ("STAY_OUT", "pullback"): ("policy: waiting for pullback", True),
    ("STAY_OUT", "volatility"): ("policy: volatility below target threshold", True),
    ("STAY_OUT", "max_open"): ("policy: market position cap reached", True),
    ("HOLD", "ok"): ("policy: holding", False),
    ("EXIT", "flip"): ("policy: exit - signal flipped", True),
    ("EXIT", "take_profit"): ("policy: exit - take profit target hit", True),
    ("EXIT", "hysteresis"): ("policy: exit - momentum faded", True),
    ("EXIT", "max_hold"): ("policy: exit - max hold reached", True),
    ("EXIT", "trail_stop"): ("policy: exit - trailing stop", True),
    ("EXIT", "retired"): ("policy: exit - market policy retired", True),
    ("HOLD", "min_hold"): ("policy: holding - too early to exit", False),
}


def display_label(action, reason):
    """Map a (timing_action, timing_reason) pair to (text, is_divergence).

    Single source of the display wording. `text` is None when nothing should
    be shown
    (aligned/flat states); `is_divergence` is True when the policy blocks or
    exits against a live signal, which the radar/mobile use to decide whether
    to show a badge at all. `action` may be "ENTER:+1"/"ENTER:-1"."""
    if action and action.startswith("ENTER"):
        return ("policy: entering", False)
    return _TIMING_LABELS.get((action, reason), (None, False))


_WATCHED_LABELS = {
    "HOLD": "watched Q: would hold",
    "EXIT": "watched Q: would exit",
    "STAY_OUT": "watched Q: would stay out",
}


def watched_label(action):
    """Wording for a challenger that is RECORDED but does not decide.

    Cannot go through display_label: that keys on the (action, reason) pair and
    only the action is stored for a watched policy. Says "would" on purpose -
    the whole point of GTRADE_TIMING_STAGE=shadow is that this did not happen,
    and a badge that reads like an instruction would undo the separation.
    """
    if not action:
        return None
    if action.startswith("ENTER"):
        return ("watched Q: would enter long" if action.endswith("+1")
                else "watched Q: would enter short")
    return _WATCHED_LABELS.get(action)


def policy_step(policy, prob, buy_thr, sell_thr, atr_now, taleb_hi_now,
                risky, state, mkt_r21=None, z_edge=None,
                mkt_breadth=None, above_ma50=None, z_ov=None,
                ibs=None, rsi2=None, above_ma200=None,
                mkt_above_ma50=None, mkt_above_ma200=None, mkt_breadth50=None,
                breakout_ok=False, confirmed_signal=False):
    """One-bar decision. Returns (action, reason, new_state).

    `state` keys: see FRESH_STATE. seg_peak/seg_ret are updated by the
    CALLER between bars (they need the realized return); policy_step only
    reads them for the trailing stop and resets them on ENTER/EXIT.
    """
    p = policy.params
    st = dict(state)
    raw = _raw_side(prob, buy_thr, sell_thr)

    z_eff = None
    if z_edge is not None and not math.isnan(float(z_edge)):
        ze_f = float(z_edge)
        ov_w = float(p.get("ov_weight") or 0.0)
        if ov_w > 0.0 and z_ov is not None and not math.isnan(float(z_ov)):
            z_eff = (1.0 - ov_w) * ze_f + ov_w * float(z_ov)
        else:
            z_eff = ze_f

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

    if st["pos"] == 0:
        if raw == 0:
            return "STAY_OUT", "ok", st
        if st["cooldown_left"] > 0:
            return "STAY_OUT", "cooldown", st
        conf_ok = bool(confirmed_signal) and not taleb_hi_now
        m = (p["entry_margin"]
             if (raw == 1 or p.get("entry_margin_short") is None)
             else p["entry_margin_short"])
        side_disabled = float(m) >= 0.49
        if conf_ok and not side_disabled:
            m = max(0.0, float(m) - 0.16)
        if taleb_hi_now:
            m += p["entry_margin_hi_taleb"]
        if risky:
            m += p["entry_margin_risky"]
        strong = prob > buy_thr + m if raw == 1 else prob < sell_thr - m
        if not strong:
            return "STAY_OUT", "entry_margin", st
        min_z = p.get("min_z_edge")
        eff_min_z = (float(min_z) * 0.75 if (conf_ok and not side_disabled and min_z is not None and float(min_z) > 0.0)
                     else (float(min_z) if min_z is not None else None))
        if eff_min_z is not None and eff_min_z > 0.0 and z_eff is not None and raw * z_eff < eff_min_z:
            return "STAY_OUT", "entry_margin", st
        ov_min = p.get("ov_min_z")
        if z_ov is not None and not math.isnan(float(z_ov)):
            if (not conf_ok or side_disabled):
                if ov_min is not None and float(ov_min) > -0.5 and raw * float(z_ov) < float(ov_min):
                    return "STAY_OUT", "ov_confirm", st
            else:
                eff_ov_min = min(0.35, float(ov_min) * 0.30) if (ov_min is not None and float(ov_min) > 0.0) else -0.15
                if raw * float(z_ov) < eff_ov_min:
                    return "STAY_OUT", "ov_confirm", st
        min_atr_v = p.get("min_atr")
        eff_min_atr = (float(min_atr_v) * 0.50 if (conf_ok and min_atr_v is not None and float(min_atr_v) > 0.0)
                       else (float(min_atr_v) if min_atr_v is not None else None))
        if eff_min_atr is not None and eff_min_atr > 0.0 and float(atr_now) < eff_min_atr:
            return "STAY_OUT", "volatility", st
        if mkt_r21 is not None and not math.isnan(float(mkt_r21)):
            mr = float(mkt_r21)
            if raw == 1 and p.get("long_mkt_min") is not None and not conf_ok and mr < float(p["long_mkt_min"]):
                return "STAY_OUT", "regime", st
            if raw == -1 and p.get("short_mkt_max") is not None and not conf_ok and mr > float(p["short_mkt_max"]):
                return "STAY_OUT", "regime", st
        own_trend_ok = (
            (raw == 1 and bool(above_ma50) and (above_ma200 is None or bool(above_ma200)))
            or (raw == -1 and above_ma50 is not None and not bool(above_ma50)
                and (above_ma200 is None or not bool(above_ma200)))
        )
        req_z = float(min_z) if (min_z is not None and float(min_z) > 0.0) else 1.15
        leader_override = own_trend_ok and (
            bool(breakout_ok)
            or bool(confirmed_signal)
            or (z_eff is not None and not math.isnan(float(z_eff)) and raw * float(z_eff) >= req_z + 0.30)
        )
        own_ma50_ok = (
            (raw == 1 and bool(above_ma50))
            or (raw == -1 and above_ma50 is not None and not bool(above_ma50))
        )
        if mkt_breadth is not None and not math.isnan(float(mkt_breadth)):
            br = float(mkt_breadth)
            lbm = p.get("long_breadth_min")
            sbm = p.get("short_breadth_max")
            if raw == 1 and lbm is not None and float(lbm) > 0.0 and not leader_override and br < float(lbm):
                return "STAY_OUT", "regime", st
            if raw == -1 and sbm is not None and float(sbm) < 1.0 and not leader_override and br > float(sbm):
                return "STAY_OUT", "regime", st
        if (int(p.get("trend_align") or 0) == 1 and above_ma50 is not None
                and ((raw == 1 and not bool(above_ma50)) or (raw == -1 and bool(above_ma50)))):
            return "STAY_OUT", "trend", st
        if (int(p.get("trend_ma200") or 0) == 1 and above_ma200 is not None
                and not (conf_ok and own_ma50_ok)
                and ((raw == 1 and not bool(above_ma200)) or (raw == -1 and bool(above_ma200)))):
            return "STAY_OUT", "trend", st
        mtm = int(p.get("mkt_trend_ma") or 0)
        if (mtm == 1 and mkt_above_ma50 is not None and not leader_override
                and ((raw == 1 and not bool(mkt_above_ma50)) or (raw == -1 and bool(mkt_above_ma50)))):
            return "STAY_OUT", "regime", st
        if (mtm == 2 and mkt_above_ma200 is not None and not leader_override
                and ((raw == 1 and not bool(mkt_above_ma200)) or (raw == -1 and bool(mkt_above_ma200)))):
            return "STAY_OUT", "regime", st
        lbr50 = p.get("long_br50_min")
        if (lbr50 is not None and float(lbr50) > 0.0 and raw == 1 and not leader_override
                and mkt_breadth50 is not None and not math.isnan(float(mkt_breadth50))
                and float(mkt_breadth50) < float(lbr50)):
            return "STAY_OUT", "regime", st
        # Pullback filters (IBS / RSI2) are bypassed on clean 20d breakouts, and on non-strict
        # policies when confirmed by multi-engine consensus with MA50 alignment.
        strict_mr_pol = p.get("rsi2_max") is not None and float(p["rsi2_max"]) <= 30.0
        bypass_pullback = bool(breakout_ok) or (
            (not strict_mr_pol)
            and bool(confirmed_signal)
            and own_ma50_ok
        )
        ibs_m = p.get("ibs_max")
        if ibs_m is not None and float(ibs_m) < 0.99:
            if conf_ok:
                eff_ibs_m = min(0.46, float(ibs_m) + 0.10) if strict_mr_pol else max(float(ibs_m), 0.58)
            else:
                eff_ibs_m = float(ibs_m)
            if (not bypass_pullback and ibs is not None and not math.isnan(float(ibs))
                    and ((raw == 1 and float(ibs) > eff_ibs_m) or (raw == -1 and float(ibs) < 1.0 - eff_ibs_m))):
                return "STAY_OUT", "pullback", st
        rsi_m = p.get("rsi2_max")
        if rsi_m is not None and float(rsi_m) < 99.0:
            if conf_ok:
                eff_rsi_m = min(34.0, float(rsi_m) + 10.0) if strict_mr_pol else max(float(rsi_m), 55.0)
            else:
                eff_rsi_m = float(rsi_m)
            if (not bypass_pullback and rsi2 is not None and not math.isnan(float(rsi2))
                    and ((raw == 1 and float(rsi2) > eff_rsi_m) or (raw == -1 and float(rsi2) < 100.0 - eff_rsi_m))):
                return "STAY_OUT", "pullback", st
        if st["streak"] < int(p["confirm_days"]):
            return "STAY_OUT", "confirm", st
        st.update(pos=raw, days_held=0, seg_peak=0.0, seg_ret=0.0)
        return "ENTER", "ok", st

    # in position
    st["days_held"] += 1
    flip_m = p.get("flip_margin")
    if flip_m is not None:
        is_flip = (
            (st["pos"] == 1 and prob < sell_thr - float(flip_m))
            or (st["pos"] == -1 and prob > buy_thr + float(flip_m))
        )
    else:
        is_flip = raw == -st["pos"]

    tp_atr = float(p.get("take_profit_atr") or 0.0)
    min_tp_ret = float(p.get("min_tp_ret") or 0.0)
    is_pullback_pol = (
        (p.get("ibs_max") is not None and float(p["ibs_max"]) < 0.99)
        or (p.get("rsi2_max") is not None and float(p["rsi2_max"]) < 99.0)
    )
    min_z_hold = max(1.15, float(p.get("min_z_edge") or 1.15))
    strong_trend_ride = (
        not is_pullback_pol
        and z_eff is not None
        and not math.isnan(float(z_eff))
        and st["pos"] * float(z_eff) >= min_z_hold
        and st["days_held"] < int(p["max_hold_days"])
        and (st["seg_peak"] - st["seg_ret"]) <= 0.45 * float(p["trail_atr"]) * float(atr_now)
    )
    tp_req = max(tp_atr * float(atr_now), min_tp_ret) if (tp_atr > 0.0 and float(atr_now) > 0.0) else 0.0
    profit_locked_exit = (
        min_tp_ret > 0.0
        and tp_req > 0.0
        and st["seg_peak"] >= tp_req
        and st["seg_ret"] >= min_tp_ret
        and st["seg_ret"] <= 0.70 * st["seg_peak"]
    )
    if is_flip:
        exit_reason = "flip"
    elif tp_req > 0.0 and ((st["seg_ret"] >= tp_req and not strong_trend_ride) or profit_locked_exit):
        exit_reason = "take_profit"
    elif (st["pos"] == 1 and prob < buy_thr - p["exit_hysteresis"]
          or st["pos"] == -1 and prob > sell_thr + p["exit_hysteresis"]):
        exit_reason = "hysteresis"
    elif st["days_held"] >= int(p["max_hold_days"]):
        exit_reason = "max_hold"
    elif st["seg_peak"] - st["seg_ret"] > p["trail_atr"] * float(atr_now):
        exit_reason = "trail_stop"
    elif (p.get("exit_z_floor") is not None and float(p["exit_z_floor"]) > -0.95
          and z_eff is not None and st["pos"] * z_eff < float(p["exit_z_floor"])):
        exit_reason = "hysteresis"
    else:
        exit_reason = None

    # Flips and take-profit hits close regardless of min_hold_days.
    if exit_reason and exit_reason not in ("flip", "take_profit") and st["days_held"] < int(p["min_hold_days"]):
        return "HOLD", "min_hold", st

    if exit_reason:
        st.update(pos=0, days_held=0, seg_peak=0.0, seg_ret=0.0,
                  cooldown_left=int(p["cooldown_days"]))
        return "EXIT", exit_reason, st
    return "HOLD", "ok", st


class RulesPolicy:
    signal = "model"
    input = "prob"

    def __init__(self, params):
        self.params = dict(DEFAULT_PARAMS)
        self.params.update(params or {})

    def apply(self, probs, buy_thr, sell_thr, atr, taleb_hi, risky,
              next_ret=None, mkt_r21=None, z_edge=None,
              mkt_breadth=None, above_ma50=None, z_ov=None,
              ibs=None, rsi2=None, above_ma200=None,
              mkt_above_ma50=None, mkt_above_ma200=None, mkt_breadth50=None):
        """Vector run over history. Returns (sides, actions, reasons)."""
        n = len(probs)
        sides = np.zeros(n, dtype=int)
        actions, reasons = [], []
        st = dict(FRESH_STATE)
        for i in range(n):
            mr = None if mkt_r21 is None else float(mkt_r21[i])
            ze = None if z_edge is None else float(z_edge[i])
            mb = None if mkt_breadth is None else float(mkt_breadth[i])
            ab = None if above_ma50 is None else bool(above_ma50[i])
            zo = None if z_ov is None else float(z_ov[i])
            ib = None if ibs is None else float(ibs[i])
            r2 = None if rsi2 is None else float(rsi2[i])
            ab2 = None if above_ma200 is None else bool(above_ma200[i])
            ma50 = None if mkt_above_ma50 is None else bool(mkt_above_ma50[i])
            ma200 = None if mkt_above_ma200 is None else bool(mkt_above_ma200[i])
            mb50 = None if mkt_breadth50 is None else float(mkt_breadth50[i])
            action, reason, st = policy_step(
                self, float(probs[i]), buy_thr, sell_thr,
                float(atr[i]), bool(taleb_hi[i]), risky, st,
                mkt_r21=mr, z_edge=ze, mkt_breadth=mb, above_ma50=ab, z_ov=zo,
                ibs=ib, rsi2=r2, above_ma200=ab2, mkt_above_ma50=ma50,
                mkt_above_ma200=ma200, mkt_breadth50=mb50)
            sides[i] = st["pos"]
            actions.append(action)
            reasons.append(reason)
            if st["pos"] != 0 and next_ret is not None:
                r = float(next_ret[i])
                if not math.isnan(r):
                    st["seg_ret"] += st["pos"] * r
                    st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
        return sides, actions, reasons

    def apply_sides(self, probs, buy_thr, sell_thr, atr, taleb_hi, risky,
                    next_ret=None, mkt_r21=None, z_edge=None,
                    mkt_breadth=None, above_ma50=None, z_ov=None,
                    ibs=None, rsi2=None, above_ma200=None,
                    mkt_above_ma50=None, mkt_above_ma200=None, mkt_breadth50=None):
        """Vectorized fast path returning `sides` identically to `self.apply(...)[0]`."""
        p = self.params
        probs_a = np.asarray(probs, dtype=float)
        n = len(probs_a)
        if n == 0:
            return np.zeros(0, dtype=int)
        atr_a = np.asarray(atr, dtype=float)
        taleb_a = np.asarray(taleb_hi, dtype=bool)
        raw = np.where(probs_a > buy_thr, 1, np.where(probs_a < sell_thr, -1, 0))

        z_eff = None
        if z_edge is not None:
            ze_a = np.asarray(z_edge, dtype=float)
            ov_w = float(p.get("ov_weight") or 0.0)
            if ov_w > 0.0 and z_ov is not None:
                zo_a = np.asarray(z_ov, dtype=float)
                use_blend = np.isfinite(ze_a) & np.isfinite(zo_a)
                z_eff = np.where(use_blend, (1.0 - ov_w) * ze_a + ov_w * zo_a, ze_a)
            else:
                z_eff = ze_a

        can_enter = raw != 0
        m_long = float(p["entry_margin"])
        m_short = m_long if p.get("entry_margin_short") is None else float(p["entry_margin_short"])
        m_arr = np.where(raw == 1, m_long, m_short).astype(float)
        if float(p["entry_margin_hi_taleb"]):
            m_arr += np.where(taleb_a, float(p["entry_margin_hi_taleb"]), 0.0)
        if risky:
            m_arr += float(p["entry_margin_risky"])
        can_enter &= np.where(
            raw == 1, probs_a > (buy_thr + m_arr),
            np.where(raw == -1, probs_a < (sell_thr - m_arr), False),
        )

        min_z = p.get("min_z_edge")
        if min_z is not None and float(min_z) > 0.0 and z_eff is not None:
            can_enter &= (~np.isfinite(z_eff)) | ((raw * z_eff) >= float(min_z))
        ov_min = p.get("ov_min_z")
        if ov_min is not None and float(ov_min) > -0.5 and z_ov is not None:
            zo_arr = np.asarray(z_ov, dtype=float)
            can_enter &= (~np.isfinite(zo_arr)) | ((raw * zo_arr) >= float(ov_min))
        min_atr_v = p.get("min_atr")
        if min_atr_v is not None and float(min_atr_v) > 0.0:
            can_enter &= ~(atr_a < float(min_atr_v))
        if mkt_r21 is not None:
            mr_a = np.asarray(mkt_r21, dtype=float)
            fin_mr = np.isfinite(mr_a)
            if p.get("long_mkt_min") is not None:
                can_enter &= ~((raw == 1) & fin_mr & (mr_a < float(p["long_mkt_min"])))
            if p.get("short_mkt_max") is not None:
                can_enter &= ~((raw == -1) & fin_mr & (mr_a > float(p["short_mkt_max"])))
        if mkt_breadth is not None:
            br_a = np.asarray(mkt_breadth, dtype=float)
            fin_br = np.isfinite(br_a)
            lbm = p.get("long_breadth_min")
            sbm = p.get("short_breadth_max")
            if lbm is not None and float(lbm) > 0.0:
                can_enter &= ~((raw == 1) & fin_br & (br_a < float(lbm)))
            if sbm is not None and float(sbm) < 1.0:
                can_enter &= ~((raw == -1) & fin_br & (br_a > float(sbm)))
        if int(p.get("trend_align") or 0) == 1 and above_ma50 is not None:
            ab50 = np.asarray(above_ma50, dtype=bool)
            can_enter &= ~(((raw == 1) & (~ab50)) | ((raw == -1) & ab50))
        if int(p.get("trend_ma200") or 0) == 1 and above_ma200 is not None:
            ab200 = np.asarray(above_ma200, dtype=bool)
            can_enter &= ~(((raw == 1) & (~ab200)) | ((raw == -1) & ab200))
        if above_ma50 is not None:
            ab50_ov = np.asarray(above_ma50, dtype=bool)
            ab200_ov = np.ones(n, dtype=bool) if above_ma200 is None else np.asarray(above_ma200, dtype=bool)
            own_tr = ((raw == 1) & ab50_ov & ab200_ov) | (
                (raw == -1) & (~ab50_ov) & (np.ones(n, dtype=bool) if above_ma200 is None else (~ab200_ov))
            )
        else:
            own_tr = np.zeros(n, dtype=bool)
        req_z_v = float(min_z) if (min_z is not None and float(min_z) > 0.0) else 1.15
        if z_eff is not None:
            ldr_ov = own_tr & np.isfinite(z_eff) & ((raw * z_eff) >= (req_z_v + 0.30))
        else:
            ldr_ov = np.zeros(n, dtype=bool)

        mtm = int(p.get("mkt_trend_ma") or 0)
        if mtm == 1 and mkt_above_ma50 is not None:
            ma50 = np.asarray(mkt_above_ma50, dtype=bool)
            can_enter &= ldr_ov | (~(((raw == 1) & (~ma50)) | ((raw == -1) & ma50)))
        if mtm == 2 and mkt_above_ma200 is not None:
            ma200 = np.asarray(mkt_above_ma200, dtype=bool)
            can_enter &= ldr_ov | (~(((raw == 1) & (~ma200)) | ((raw == -1) & ma200)))
        lbr50 = p.get("long_br50_min")
        if lbr50 is not None and float(lbr50) > 0.0 and mkt_breadth50 is not None:
            br50 = np.asarray(mkt_breadth50, dtype=float)
            can_enter &= ldr_ov | (~((raw == 1) & np.isfinite(br50) & (br50 < float(lbr50))))
        ibs_m = p.get("ibs_max")
        if ibs_m is not None and float(ibs_m) < 0.99 and ibs is not None:
            ib_a = np.asarray(ibs, dtype=float)
            fin_ib = np.isfinite(ib_a)
            ib_f = float(ibs_m)
            can_enter &= ~(((raw == 1) & fin_ib & (ib_a > ib_f)) | ((raw == -1) & fin_ib & (ib_a < 1.0 - ib_f)))
        rsi_m = p.get("rsi2_max")
        if rsi_m is not None and float(rsi_m) < 99.0 and rsi2 is not None:
            r2_a = np.asarray(rsi2, dtype=float)
            fin_r2 = np.isfinite(r2_a)
            r2_f = float(rsi_m)
            can_enter &= ~(((raw == 1) & fin_r2 & (r2_a > r2_f)) | ((raw == -1) & fin_r2 & (r2_a < 100.0 - r2_f)))

        cd = int(p["confirm_days"])
        if cd > 1:
            if cd > n:
                return np.zeros(n, dtype=int)
            for lag in range(1, cd):
                can_enter[lag:] &= raw[lag:] == raw[:-lag]
            can_enter[:cd - 1] = False

        if not can_enter.any():
            return np.zeros(n, dtype=int)

        flip_m = p.get("flip_margin")
        if flip_m is not None:
            fm = float(flip_m)
            flip_l = (probs_a < (sell_thr - fm)).tolist()
            flip_s = (probs_a > (buy_thr + fm)).tolist()
        else:
            flip_l = (raw == -1).tolist()
            flip_s = (raw == 1).tolist()
        eh = float(p["exit_hysteresis"])
        hyst_l = (probs_a < (buy_thr - eh)).tolist()
        hyst_s = (probs_a > (sell_thr + eh)).tolist()
        ezf = p.get("exit_z_floor")
        if ezf is not None and float(ezf) > -0.95 and z_eff is not None:
            ef = float(ezf)
            fin_z = np.isfinite(z_eff)
            zfl_l = (fin_z & (z_eff < ef)).tolist()
            zfl_s = (fin_z & ((-z_eff) < ef)).tolist()
        else:
            zfl_l = zfl_s = [False] * n

        is_pullback_pol = (
            (p.get("ibs_max") is not None and float(p["ibs_max"]) < 0.99)
            or (p.get("rsi2_max") is not None and float(p["rsi2_max"]) < 99.0)
        )
        min_z_hold = max(1.15, float(p.get("min_z_edge") or 1.15))
        if z_eff is not None and not is_pullback_pol:
            fin_zh = np.isfinite(z_eff)
            ride_l = (fin_zh & (z_eff >= min_z_hold)).tolist()
            ride_s = (fin_zh & ((-z_eff) >= min_z_hold)).tolist()
        else:
            ride_l = ride_s = [False] * n

        atr_l = atr_a.tolist()
        nr_l = None if next_ret is None else np.asarray(next_ret, dtype=float).tolist()
        raw_l = raw.tolist()
        tp_atr = float(p.get("take_profit_atr") or 0.0)
        min_tp_ret = float(p.get("min_tp_ret") or 0.0)
        max_hold = int(p["max_hold_days"])
        min_hold = int(p["min_hold_days"])
        trail_atr = float(p["trail_atr"])
        cd_step = max(1, int(p["cooldown_days"]))

        sides = np.zeros(n, dtype=int)
        ent_idx = np.flatnonzero(can_enter)
        num_ent = len(ent_idx)
        ptr = 0
        next_allowed = 0
        while ptr < num_ent:
            if ent_idx[ptr] < next_allowed:
                ptr += int(np.searchsorted(ent_idx[ptr:], next_allowed))
                if ptr >= num_ent:
                    break
            i = int(ent_idx[ptr])
            pos = int(raw_l[i])
            sides[i] = pos
            flip_cur = flip_l if pos == 1 else flip_s
            hyst_cur = hyst_l if pos == 1 else hyst_s
            zfl_cur = zfl_l if pos == 1 else zfl_s
            ride_cur = ride_l if pos == 1 else ride_s
            seg_ret = 0.0
            seg_peak = 0.0
            exited = False
            for days_held, j in enumerate(range(i + 1, n), start=1):
                if nr_l is not None:
                    r_prev = nr_l[j - 1]
                    if not math.isnan(r_prev):
                        seg_ret += pos * r_prev
                        seg_peak = max(seg_peak, seg_ret)
                atr_j = atr_l[j]
                tp_req = max(tp_atr * atr_j, min_tp_ret) if (tp_atr > 0.0 and atr_j > 0.0) else 0.0
                profit_locked = (
                    min_tp_ret > 0.0
                    and tp_req > 0.0
                    and seg_peak >= tp_req
                    and seg_ret >= min_tp_ret
                    and seg_ret <= 0.70 * seg_peak
                )
                tp_hit = tp_req > 0.0 and (
                    (
                        seg_ret >= tp_req
                        and not (ride_cur[j] and days_held < max_hold and (seg_peak - seg_ret) <= 0.45 * trail_atr * atr_j)
                    )
                    or profit_locked
                )
                if flip_cur[j] or tp_hit:
                    exit_now = True
                else:
                    disc_exit = (
                        hyst_cur[j]
                        or (days_held >= max_hold)
                        or ((seg_peak - seg_ret) > (trail_atr * atr_j))
                        or zfl_cur[j]
                    )
                    exit_now = disc_exit and (days_held >= min_hold)
                if exit_now:
                    next_allowed = j + cd_step
                    ptr += 1
                    exited = True
                    break
                sides[j] = pos
            if not exited:
                break
        return sides
