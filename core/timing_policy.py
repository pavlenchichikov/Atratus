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
    ("entry_margin", 0.30, 0.52, False),
    ("entry_margin_short", 0.30, 0.52, False),
    ("entry_margin_hi_taleb", 0.0, 0.12, False),
    ("entry_margin_risky", 0.0, 0.08, False),
    ("confirm_days", 1, 3, True),
    ("exit_hysteresis", -0.25, 0.15, False),
    ("flip_margin", 0.15, 0.48, False),
    ("short_mkt_max", -0.05, 0.08, False),
    ("long_mkt_min", -0.08, 0.03, False),
    ("max_hold_days", 2, 28, True),
    ("trail_atr", 1.5, 8.0, False),
    ("cooldown_days", 0, 5, True),
    ("min_hold_days", 1, 12, True),
    ("min_z_edge", 0.0, 2.6, False),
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
    "max_hold_days": 10,
    "trail_atr": 5.0,
    "cooldown_days": 1,
    "min_hold_days": 2,
    "min_z_edge": 0.0,
}

SESSION_ANCHORS = (
    # Primary balanced long+short high-precision anchor (RUS)
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.40, "entry_margin_short": 0.44, "entry_margin_hi_taleb": 0.04,
     "exit_hysteresis": -0.06, "flip_margin": 0.42, "short_mkt_max": -0.01, "long_mkt_min": -0.065,
     "min_hold_days": 1, "max_hold_days": 2, "min_z_edge": 1.35},
    # CRYPTO anchor
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.46, "entry_margin_short": 0.46, "exit_hysteresis": -0.05,
     "flip_margin": 0.44, "short_mkt_max": -0.005, "long_mkt_min": -0.08, "min_hold_days": 1, "max_hold_days": 6,
     "min_z_edge": 0.0},
    # COMMOD anchor
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.4538, "entry_margin_short": 0.52, "entry_margin_hi_taleb": 0.0571,
     "entry_margin_risky": 0.0134, "confirm_days": 2, "exit_hysteresis": 0.0725, "flip_margin": 0.3561,
     "short_mkt_max": -0.0238, "long_mkt_min": -0.059, "min_hold_days": 5, "max_hold_days": 12,
     "trail_atr": 5.0436, "min_z_edge": 0.3763},
    # FOREX high-precision anchor
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.48, "entry_margin_short": 0.47, "exit_hysteresis": -0.02,
     "flip_margin": 0.44, "short_mkt_max": -0.005, "long_mkt_min": -0.08, "min_hold_days": 1, "max_hold_days": 3,
     "min_z_edge": 2.15},
    # EU selective hold anchor
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.46, "entry_margin_short": 0.52, "exit_hysteresis": 0.06,
     "flip_margin": 0.46, "short_mkt_max": -0.02, "long_mkt_min": -0.02, "min_hold_days": 12, "max_hold_days": 24,
     "min_z_edge": 1.60},
    # US selective hold anchor
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.45, "entry_margin_short": 0.52, "exit_hysteresis": 0.10,
     "flip_margin": 0.48, "short_mkt_max": 0.0, "long_mkt_min": -0.08, "min_hold_days": 8, "max_hold_days": 22,
     "min_z_edge": 1.20},
    # Secondary candidates across regimes
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.42, "entry_margin_short": 0.42, "exit_hysteresis": 0.0,
     "flip_margin": 0.42, "short_mkt_max": 0.08, "long_mkt_min": -0.08, "min_hold_days": 3, "max_hold_days": 12,
     "min_z_edge": 0.0},
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.42, "entry_margin_short": 0.47, "entry_margin_hi_taleb": 0.045,
     "exit_hysteresis": 0.08, "flip_margin": 0.45, "short_mkt_max": -0.01, "long_mkt_min": -0.08,
     "min_hold_days": 6, "max_hold_days": 20, "min_z_edge": 0.0},
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.45, "entry_margin_short": 0.52, "exit_hysteresis": 0.08,
     "flip_margin": 0.48, "short_mkt_max": 0.0, "long_mkt_min": -0.08, "min_hold_days": 8, "max_hold_days": 22,
     "min_z_edge": 0.0},
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.46, "entry_margin_short": 0.46, "exit_hysteresis": -0.05,
     "flip_margin": 0.44, "short_mkt_max": -0.005, "long_mkt_min": -0.08, "min_hold_days": 1, "max_hold_days": 3,
     "min_z_edge": 1.85},
    {**SESSION_DEFAULT_PARAMS, "entry_margin": 0.44, "entry_margin_short": 0.46, "exit_hysteresis": 0.0,
     "flip_margin": 0.44, "short_mkt_max": 0.02, "long_mkt_min": -0.08, "min_hold_days": 2, "max_hold_days": 7,
     "min_z_edge": 1.35},
)

EXTRA_PARAM_KEYS = ("entry_margin_short", "flip_margin", "short_mkt_max", "long_mkt_min", "min_z_edge")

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
    ("HOLD", "ok"): ("policy: holding", False),
    ("EXIT", "flip"): ("policy: exit - signal flipped", True),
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
                risky, state, mkt_r21=None, z_edge=None):
    """One-bar decision. Returns (action, reason, new_state).

    `state` keys: see FRESH_STATE. seg_peak/seg_ret are updated by the
    CALLER between bars (they need the realized return); policy_step only
    reads them for the trailing stop and resets them on ENTER/EXIT.
    """
    p = policy.params
    st = dict(state)
    raw = _raw_side(prob, buy_thr, sell_thr)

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
        m = (p["entry_margin"]
             if (raw == 1 or p.get("entry_margin_short") is None)
             else p["entry_margin_short"])
        if taleb_hi_now:
            m += p["entry_margin_hi_taleb"]
        if risky:
            m += p["entry_margin_risky"]
        strong = prob > buy_thr + m if raw == 1 else prob < sell_thr - m
        if not strong:
            return "STAY_OUT", "entry_margin", st
        min_z = p.get("min_z_edge")
        if (min_z is not None and float(min_z) > 0.0
                and z_edge is not None and not math.isnan(float(z_edge))
                and raw * float(z_edge) < float(min_z)):
            return "STAY_OUT", "entry_margin", st
        if mkt_r21 is not None and not math.isnan(float(mkt_r21)):
            mr = float(mkt_r21)
            if raw == 1 and p.get("long_mkt_min") is not None and mr < float(p["long_mkt_min"]):
                return "STAY_OUT", "regime", st
            if raw == -1 and p.get("short_mkt_max") is not None and mr > float(p["short_mkt_max"]):
                return "STAY_OUT", "regime", st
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

    if is_flip:
        exit_reason = "flip"
    elif (st["pos"] == 1 and prob < buy_thr - p["exit_hysteresis"]
          or st["pos"] == -1 and prob > sell_thr + p["exit_hysteresis"]):
        exit_reason = "hysteresis"
    elif st["days_held"] >= int(p["max_hold_days"]):
        exit_reason = "max_hold"
    elif st["seg_peak"] - st["seg_ret"] > p["trail_atr"] * float(atr_now):
        exit_reason = "trail_stop"
    else:
        exit_reason = None

    # A flip is the signal itself reversing, so it closes whatever min_hold
    # says: holding a position against your own model is not a timing choice.
    # The three DISCRETIONARY exits are the ones the floor suppresses.
    if exit_reason and exit_reason != "flip" and st["days_held"] < int(p["min_hold_days"]):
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
              next_ret=None, mkt_r21=None, z_edge=None):
        """Vector run over history. Returns (sides, actions, reasons).

        `next_ret` (optional): per-bar next returns used ONLY to maintain
        the open segment's running return/peak for the trailing stop;
        when None the trail rule never fires.
        `mkt_r21` (optional): causal 21-day market median return per bar.
        `z_edge` (optional): standardized cross-sectional score `(prob - mean_t) / std_t`.
        """
        n = len(probs)
        sides = np.zeros(n, dtype=int)
        actions, reasons = [], []
        st = dict(FRESH_STATE)
        for i in range(n):
            mr = None if mkt_r21 is None else float(mkt_r21[i])
            ze = None if z_edge is None else float(z_edge[i])
            action, reason, st = policy_step(
                self, float(probs[i]), buy_thr, sell_thr,
                float(atr[i]), bool(taleb_hi[i]), risky, st, mkt_r21=mr, z_edge=ze)
            sides[i] = st["pos"]
            actions.append(action)
            reasons.append(reason)
            if st["pos"] != 0 and next_ret is not None:
                r = float(next_ret[i])
                if not math.isnan(r):
                    st["seg_ret"] += st["pos"] * r
                    st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
        return sides, actions, reasons
