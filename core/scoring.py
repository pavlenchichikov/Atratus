"""Serve-time asset scoring shared by predict.py and alert_bot.py.

Given a DataFrame that has already been feature-engineered (via
core.features.engineer_features + the add_* helpers), this loads the champion's
members - CatBoost + LSTM + Transformer + TCN - combines them through the
stacking meta-classifier (or a documented fallback), calibrates, thresholds and
gates the result. Both the console radar and the Telegram bot call this one
function, so their signals cannot drift apart the way two hand-maintained copies
of the scoring block did.

The caller owns data acquisition and feature engineering (predict.py reads from
market.db; alert_bot.py fetches live quotes); this function owns only the model
scoring, which must be identical everywhere.
"""

import os

import joblib
import numpy as np
from catboost import CatBoostClassifier

from core import live_gate, meta_sizer, timing_policy
from core.backtesting import UNRELIABLE_SCORE
from core.calibration import apply_calibrator, apply_live_global, load_calibrator
from core.ensemble import build_stacking_features
from core.features import active_candidate_features
from core.logger import get_logger
from core.scaling import load_or_fit_scaler

logger = get_logger("scoring")

# A champion whose walk-forward Score is below this has a trading result that
# cannot be trusted. Its call is SHOWN and tagged "low-q", not suppressed: the
# Score (profit after an assumed 0.5% round trip, drawdown, Sharpe) says
# whether the trading result is reliable, not whether the model's direction is.
# Suppressing it turned 76% of the honest post-leak champions into WAIT on
# 2026-09-11, before sig_raw was taken, so their accuracy was never measured.
MIN_TRUST_SCORE = 0.0


def thr_scale():
    """Which probability meets the BUY/SELL thresholds and the timing policy: "model" (the
    uncalibrated one they were tuned and fitted on, default) or "calibrated" (before 2026-10-29).
    GTRADE_THR_SCALE, menu [TS]."""
    return "calibrated" if os.getenv("GTRADE_THR_SCALE", "model").strip().lower() == "calibrated" else "model"


def _accuracy_note(reg_entry):
    """The champion's own accuracy, appended to the quality tag when recorded.

    The Score answers whether a TRADING result can be trusted. Since 2026-09-12
    the champion is selected on accuracy instead, so a tag quoting only the
    Score describes a number nothing selects on - and on the 339 assets whose
    Score is the sentinel it describes nothing at all.
    """
    acc = (reg_entry or {}).get("ens_acc")
    if not isinstance(acc, (int, float)):
        return ""
    return ", champion accuracy %.3f" % float(acc)


def missing_champion_features(df, reg_entry):
    """Features this champion was fit on that the frame does not carry.

    Keyed off the champion's OWN stored list, not off the adopted file, because
    that is the real invariant and it holds in both directions. In particular it
    still fires in the window between a revert and the retrain that follows it,
    when the models still expect an adopted feature that is no longer computed -
    a window an adopted-file check would sit through in silence.

    Non-empty means select_features would truncate the vector and the model would
    be scored on inputs it was never fit on.
    """
    return [f for f in ((reg_entry or {}).get("features") or [])
            if f not in df.columns]


def select_features(df, reg_entry):
    """Champion feature list intersected with what the df actually has.

    Uses the registry's stored feature list when present (train/serve parity),
    otherwise the current active candidate set.
    """
    if reg_entry and "features" in reg_entry:
        return [f for f in reg_entry["features"] if f in df.columns]
    return [f for f in active_candidate_features() if f in df.columns]


def combine_members(reg_entry, meta_path, cb_prob, lstm_prob, tf_prob, tcn_prob,
                    trend_val, table=""):
    """(probability, mode or None) from the member probabilities.

    A champion trained with the fixed mix (registry `combiner: fixed`) is served
    the fixed mix: its calibrator and BUY/SELL thresholds were fitted on it. Any
    older champion keeps the path its thresholds were fitted on: the stacker
    when its file exists, else the plain mean. None keeps the caller's mode.
    """
    from core.ensemble import fixed_mix

    if (reg_entry or {}).get("combiner") == "fixed":
        return fixed_mix(cb_prob, lstm_prob, tf_prob, tcn_prob), "FIXED"
    all_probs = [cb_prob, lstm_prob, tf_prob, tcn_prob]
    n_available = sum(1 for p in all_probs if p is not None)
    if n_available >= 3 and os.path.exists(meta_path):
        try:
            meta_clf = joblib.load(meta_path)
            X_meta = build_stacking_features(
                np.array([cb_prob]),
                np.array([lstm_prob if lstm_prob is not None else 0.5]),
                np.array([tf_prob if tf_prob is not None else 0.5]),
                np.array([tcn_prob if tcn_prob is not None else 0.5]),
                np.array([trend_val]))
            return float(meta_clf.predict_proba(X_meta)[:, 1][0]), "STACK"
        except Exception as e:
            logger.debug("Stacking fallback for %s: %s", table, e)
            return float(np.mean([p for p in all_probs if p is not None])), None
    if lstm_prob is not None:
        return float(np.mean([p for p in all_probs if p is not None])), None
    return cb_prob, None


def _forward(model, x_seq):
    """One sample through a network. A direct call, not model.predict: predict builds a
    tf.data pipeline and traces a function for every freshly loaded model, about 0.25 s a
    network, which was a tenth of a full radar run."""
    return float(np.asarray(model(x_seq.astype("float32"), training=False)).flatten()[0])


def score_asset(df, name, table, reg_entry, thresholds, model_dir):
    """Score one asset from an already feature-engineered df.

    Returns a dict, or None when the champion is missing / the data is too short
    / scoring raised:

        {
            "sig":         "BUY" | "SELL" | "WAIT",   # post live-gate
            "prob":        float,   # calibrated + live-global-adjusted probability
            "price":       float,   # last close
            "mode":        str,     # STACK / CB / LSTM (+ " low-q" if suppressed)
            "sig_raw":     "BUY" | "SELL" | "WAIT",   # pre live-gate
            "prob_raw":    float,   # pre live-global-layer probability
            "prob_model":  float,   # the combined members BEFORE any calibration:
                                    # the scale the thresholds were tuned on
            "gate_reason": str | None,   # why sig_raw was gated, None if not gated
            "cb_prob":     float,
            "lstm_prob":   float | None,
            "tf_prob":     float | None,
            "tcn_prob":    float | None,
            "meta_prob":   float | None,   # None unless GTRADE_META_SIZING is on
            "timing_action": str | None,   # the SERVED decision; None unless
            "timing_reason": str | None,   # GTRADE_TIMING_POLICY=1 and a policy exists
            "timing_stage":  str | None,   # "A" or "B", whichever served it
            "shadow_action": str | None,   # the WATCHED challenger, only under
                                           # GTRADE_TIMING_STAGE=shadow
        }
    """
    cb_path = os.path.join(model_dir, f"{table}_cb.cbm")
    if not os.path.exists(cb_path) or len(df) < 50:
        return None

    # A feature this champion was fit on but the frame lacks means the model would
    # be scored on a vector it was never fit on. No signal is better than a wrong
    # one, and this must be loud rather than silently dropped downstream.
    missing = missing_champion_features(df, reg_entry)
    if missing:
        print("  [SKIP] {}: feature(s) the champion needs are unavailable: {}".format(name, ", ".join(missing)))
        return None

    features = select_features(df, reg_entry)
    if len(features) < 3:
        return None

    try:
        curr_price = float(df["close"].iloc[-1])
        n_bars = min(500, len(df))
        x_fit = df[features].iloc[-n_bars:].values
        # Saved train-fold scaler (train/serve parity); fitting on the window is
        # only a fallback for legacy models without a saved scaler.
        scaler, _src = load_or_fit_scaler(model_dir, table, x_fit)
        if _src == "fit":
            logger.debug("No saved scaler for %s; fitting on recent window (retrain to fix)", table)
        X_all = scaler.transform(x_fit)

        cb = CatBoostClassifier()
        cb.load_model(cb_path)
        cb_prob = float(cb.predict_proba(X_all[-1:])[:, 1][0])

        # -- LSTM (2nd member) --------------------------------------------
        from core.model_io import (
            get_lookback,
            load_lstm_model,
            load_tcn_model,
            load_transformer_model,
        )

        lstm_prob = None
        mode = "CB"
        lookback = get_lookback(reg_entry, name)
        lstm_path = os.path.join(model_dir, f"{table}_lstm.keras")
        if os.path.exists(lstm_path) and len(X_all) >= lookback:
            lstm_model, mode, lookback = load_lstm_model(lstm_path, lookback, len(features))
            if lstm_model is not None:
                try:
                    X_seq = X_all[-lookback:].reshape(1, lookback, len(features))
                    lstm_prob = _forward(lstm_model, X_seq)
                except Exception as e:
                    logger.debug("LSTM predict failed for %s: %s", table, e)
                    lstm_prob = None
                    mode = "CB"

        # -- Transformer (3rd member) -------------------------------------
        tf_prob = None
        tf_path = os.path.join(model_dir, f"{table}_transformer.keras")
        if os.path.exists(tf_path):
            try:
                # Not load_lstm_model: its rebuild path builds an LSTM, so a
                # transformer only ever loaded when it was a native Keras 3
                # zip, and every champion written by the training environment
                # (keras 2.10, HDF5 under a .keras name) served as nothing.
                tf_model = load_transformer_model(tf_path, lookback, len(features))
                if tf_model is not None:
                    tf_lookback = tf_model.input_shape[1] or lookback
                    X_seq = X_all[-tf_lookback:].reshape(1, tf_lookback, len(features))
                    tf_prob = _forward(tf_model, X_seq)
            except Exception as e:
                logger.debug("Transformer predict failed for %s: %s", table, e)
                tf_prob = None

        # -- TCN (4th member) ---------------------------------------------
        tcn_prob = None
        tcn_path = os.path.join(model_dir, f"{table}_tcn.keras")
        if os.path.exists(tcn_path):
            try:
                # load_keras_native replays the saved cast Lambda; the plain
                # load_model call used to die at predict on every asset
                # ("could not infer the shape of the Lambda's output"). It is
                # now the FIRST step of load_tcn_model, which falls back to a
                # rebuild for legacy champions it cannot open.
                tcn_model = load_tcn_model(tcn_path, lookback, len(features))
                if tcn_model is not None:
                    tcn_lb = tcn_model.input_shape[1] or lookback
                    X_seq = X_all[-tcn_lb:].reshape(1, tcn_lb, len(features))
                    tcn_prob = _forward(tcn_model, X_seq)
            except Exception as e:
                logger.debug("TCN predict failed for %s: %s", table, e)
                tcn_prob = None

        # -- Combine the members the way this champion was fitted ---------
        meta_path = os.path.join(model_dir, f"{table}_meta.pkl")
        trend_val = float(df["trend_strength"].iloc[-1]) if "trend_strength" in df.columns else 0.01
        prob, _mode = combine_members(reg_entry, meta_path, cb_prob, lstm_prob,
                                      tf_prob, tcn_prob, trend_val, table)
        if _mode:
            mode = _mode

        # Calibrate into an honest up-move frequency (identity when no calibrator),
        # then apply the GLOBAL live-outcome layer (identity until
        # recalibrate_live.py has produced models/live_calib_global.pkl).
        # prob_raw (pre-live-layer) is what performance_tracker logs, so refits
        # always train on a homogeneous raw -> P(up) history.
        # The thresholds below were tuned in train_hybrid on THIS uncalibrated
        # value, and the timing policy was fitted on it too, so by default both
        # read it (GTRADE_THR_SCALE=model). Journal 10-06..10-27: the calibrated
        # scale called 52% of bars, the extra ones at 0.502; the model scale 13%
        # at 0.535, same side and same accuracy where both call.
        # GTRADE_THR_SCALE=calibrated restores the old comparison.
        prob_model = prob
        prob = float(apply_calibrator(load_calibrator(model_dir, table), np.array([prob]))[0])
        prob_raw = prob
        prob = apply_live_global(prob, model_dir)
        model_scale = thr_scale() == "model"
        p_thr = prob_model if model_scale else prob

        thr = thresholds.get(name, {})
        buy_thr = thr.get("buy", 0.55)
        sell_thr = thr.get("sell", 0.45)
        if p_thr > buy_thr:
            sig = "BUY"
        elif p_thr < sell_thr:
            sig = "SELL"
        else:
            sig = "WAIT"

        # Quality tag, not a gate: see MIN_TRUST_SCORE. The "low-q" prefix is
        # load-bearing - templates/radar.html reads it to tell a TAG from a
        # SUPPRESSION, and any other opening word shows this call as "gated".
        score = (reg_entry or {}).get("score")
        ens_acc = (reg_entry or {}).get("ens_acc")
        low_q = None
        if score is not None and score <= UNRELIABLE_SCORE:
            # -999 is not a Score, it is the marker for "too few trades to
            # judge" (core.backtesting.UNRELIABLE_SCORE). If the champion has
            # proven directional edge (ens_acc >= 0.51), it is not low-q.
            if ens_acc is not None and ens_acc >= 0.51:
                pass
            else:
                mode = f"{mode} low-q"
                low_q = ("low-q: too few trades to score, so the walk-forward Score "
                         "is MISSING rather than bad%s; shown, not suppressed"
                         % _accuracy_note(reg_entry))
        elif score is not None and score < MIN_TRUST_SCORE:
            if ens_acc is not None and ens_acc >= 0.52:
                # Strong directional accuracy overrides negative backtest simulation
                pass
            else:
                mode = f"{mode} low-q"
                low_q = ("low-q: walk-forward Score %.2f < %.1f%s, shown, not suppressed"
                         % (score, MIN_TRUST_SCORE, _accuracy_note(reg_entry)))

        # Optional meta-sizing gate (GTRADE_META_SIZING; default off = no-op).
        meta_p = None
        if meta_sizer.meta_enabled() != "off":
            try:
                model = meta_sizer.load_meta(name)
                if model is not None:
                    mcols = [c for c in (meta_sizer.OPINION_COLS + meta_sizer.REGIME_COLS)
                             if c in df.columns]
                    if len(mcols) >= 3:
                        meta_p = meta_sizer.meta_prob(model, df[mcols].iloc[-1].to_numpy())
                        sig, _info = meta_sizer.gate(sig, meta_p)
            except Exception as e:
                logger.debug("meta-sizing skipped for %s: %s", name, e)

        # Live-accuracy gate: the displayed/acted-on signal may be suppressed,
        # but sig_raw keeps flowing into the tracker so a gated segment can
        # rehabilitate itself with fresh statistics.
        sig_raw = sig
        sig, gate_reason = live_gate.gate(name, prob, sig)
        if low_q:
            gate_reason = "%s; %s" % (gate_reason, low_q) if gate_reason else low_q

        # Timing-policy shadow (GTRADE_TIMING_POLICY; default off = no-op). Never
        # allowed to affect sig/prob/gate_reason above, and any failure here must
        # not break scoring - hence the guard clause plus its own try/except.
        timing_action = timing_reason = timing_stage = shadow_action = None
        if timing_policy.timing_on():
            from core import timing_fqi as _fq
            # Two separate questions: which policy DECIDES, and which policy is
            # merely recorded beside it. GTRADE_TIMING_STAGE=b answers the first
            # with the Q, =shadow answers only the second and leaves the rules
            # deciding. Before they were split, setting the flag to watch the Q
            # also handed it the card, the journal and the levels.
            #
            # Either way the Q needs an adopted model AND the ATR its state
            # reads; missing either falls back to the rules, never to nothing.
            want_q = _fq.stage_b_on() or _fq.stage_b_shadow_on()
            q_pol = (_fq.load_served_policy()
                     if want_q and "atr" in df else None)
            serve_q = q_pol if _fq.stage_b_on() else None
            pol = serve_q or timing_policy.load_policy()
            if pol is not None:
                try:
                    import config as _cfg
                    from performance_tracker import timing_state
                    _forex = ("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC")
                    is_forex = any(name in _cfg.ASSET_TYPES.get(g, ())
                                   for g in _forex)
                    risky = is_forex or name in _cfg.ASSET_TYPES.get("CRYPTO", ())
                    atr_now = float(df["atr"].iloc[-1]) if "atr" in df else 0.0
                    from core.features import latest_taleb_risk
                    taleb_val = latest_taleb_risk(df["close"])
                    taleb_now = taleb_val is not None and taleb_val > 0.7

                    def _step(policy, is_q, column):
                        """One bar under one policy, rebuilt from ITS own past.

                        `column` matters: a watched challenger enters and exits
                        on different bars from the served policy, so reading the
                        served history would hand it a position it never took.
                        """
                        if is_q:
                            # Stage B has no cooldown of its own: advance() only
                            # counts an existing one down and never opens one.
                            from performance_tracker import last_logged_prob
                            st = timing_state(name, cooldown_days=0, column=column)
                            return _fq.serve_step(
                                policy, p_thr,
                                last_logged_prob(name, column="model_prob" if model_scale else "probability"),
                                buy_thr,
                                sell_thr,
                                df["close"].tail(_fq.TREND_WINDOW).to_numpy(),
                                df["atr"].tail(_fq.TREND_WINDOW).to_numpy(),
                                taleb_now, risky, is_forex, st)
                        st = timing_state(
                            name,
                            cooldown_days=int(policy.params.get("cooldown_days", 0)),
                            column=column)
                        return timing_policy.policy_step(
                            policy, p_thr, buy_thr, sell_thr, atr_now, taleb_now,
                            risky, st)

                    def _label(act, st2):
                        return (f"ENTER:{'+1' if st2['pos'] == 1 else '-1'}"
                                if act == "ENTER" else act)

                    act, reason, st2 = _step(pol, serve_q is not None,
                                             "timing_action")
                    timing_action = _label(act, st2)
                    timing_reason = reason
                    # no new short in US/EU stocks after a broad sell-off (core.breadth);
                    # logged as STAY_OUT so the next bar rebuilds a flat position
                    if timing_action == "ENTER:-1":
                        from core import breadth
                        if breadth.short_blocked(name):
                            timing_action, timing_reason = "STAY_OUT", "selloff"
                    timing_stage = "B" if serve_q is not None else "A"
                    if q_pol is not None and serve_q is None:
                        b_act, _b_reason, b_st = _step(q_pol, True,
                                                       "shadow_action")
                        shadow_action = _label(b_act, b_st)
                except Exception as e:
                    logger.debug("Timing-policy shadow skipped for %s: %s", name, e)
                    timing_action = timing_reason = timing_stage = None
                    shadow_action = None

        return {
            "sig": sig, "prob": prob, "price": curr_price, "mode": mode,
            "sig_raw": sig_raw, "prob_raw": prob_raw, "prob_model": prob_model,
            "gate_reason": gate_reason,
            "cb_prob": cb_prob, "lstm_prob": lstm_prob,
            "tf_prob": tf_prob, "tcn_prob": tcn_prob, "meta_prob": meta_p,
            "timing_action": timing_action, "timing_reason": timing_reason,
            "timing_stage": timing_stage, "shadow_action": shadow_action,
        }

    except Exception as e:
        logger.error("Scoring failed for %s: %s", table, e)
        return None
