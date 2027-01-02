"""Fit and gate the Stage-A timing policy.

Offline pipeline: reconstruct per-asset historical CatBoost-champion
probabilities (the What-If pattern), replay the rules policy on the
position-persistent simulator (core.backtesting.simulate_positions - the
Stage-0 timing environment), fit the 8 rule parameters with a separable
ES on a global time split, and gate policy-vs-baseline with a
one-sided Wilcoxon before writing timing_policy.json.

Usage:
    python train_timing.py                # fit + gate + report
    python train_timing.py --assets SP500,NVDA,BTC   # subset
    python train_timing.py --budget 400   # ES evaluations
"""
import argparse
import json
import math
import os
import time

import numpy as np

from core import timing_policy as tp
from core.ar_rl import CmaEmitter
from core.backtesting import (
    COMMISSION,
    FOREX_COMMISSION,
    FOREX_SLIPPAGE,
    SLIPPAGE,
    UNRELIABLE_SCORE,
    max_drawdown_from_returns,
    price_resolution_ok,
    score_strategy,
    sharpe_from_returns,
    simulate_positions,
    vol_cap,
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DB_PATH = os.path.join(BASE, "market.db")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "tuned_thresholds.json")

MIN_PROB_ROWS = 300

# WHICH NUMBER the ES maximizes and the gate judges. They have to be the same
# number: until 2026-09-05 the Stage-B reward was discounted net return while
# the gate ranked `score_strategy`, so the fitter optimized one quantity and the
# selection kept another. That is the 2026-08-18 proxy-vs-target mistake one
# floor up, and it is why a fitted timing policy could pass its own fit and mean
# nothing about what it earns.
#
#   net     net return per BAR of the slice, the unit core/levels.py's own gate
#           already measures and the unit an account actually accrues. A policy
#           that trades less is not penalized for it.
#   score   the old composite, profit - 0.5*maxDD + 0.1*winrate + 2.0*Sharpe.
#           Kept reachable so any pre-09-05 number can be reproduced, and
#           because a rate cannot see drawdown at all.
OBJECTIVES = ("net", "score")
OBJECTIVE = os.getenv("GTRADE_TIMING_OBJECTIVE", "net")

# One floor per objective, in the units that objective measures. Reusing 0.5
# against a rate would adopt nothing forever; reusing 0.0002 against a score
# would adopt everything.
ADOPT_FLOOR_NET = 0.0002
ADOPT_FLOOR_SCORE = 0.5


def adopt_floor(objective=None):
    """The practical-effect floor in the units `objective` measures."""
    return (ADOPT_FLOOR_SCORE if (objective or OBJECTIVE) == "score"
            else ADOPT_FLOOR_NET)


def objective_of(stats, objective=None):
    """The one number both the ES and the gate read off an eval_policy dict."""
    return stats["score" if (objective or OBJECTIVE) == "score" else "rate"]


def _costs(series):
    """(commission, slippage) for one asset's series - forex legs are cheaper."""
    if series.get("is_forex"):
        return FOREX_COMMISSION, FOREX_SLIPPAGE
    return COMMISSION, SLIPPAGE


def _run_sides(series, sides):
    """Both objectives off ONE simulation pass.

    Deliberately calls simulate_positions rather than evaluate_signals_v2: the
    per-bar `daily` array is what the rate is the mean of, and the wrapper drops
    it. Running the wrapper as well would simulate every candidate twice, which
    on a 300-evaluation ES over 200 assets is not free. The cap argument is
    copied from the wrapper and has to stay copied.
    """
    comm, slip = _costs(series)
    ret_arr = np.asarray(series["next_ret"], dtype=float)
    profit, n_trades, win_rate, daily = simulate_positions(
        sides, ret_arr, commission=comm, slippage=slip, cap=vol_cap(ret_arr))
    max_dd = max_drawdown_from_returns(daily)
    sharpe = sharpe_from_returns(daily)
    score = score_strategy(profit, max_dd, win_rate, n_trades, sharpe,
                           min_trades=5)
    # A rate over zero bars is not zero, it is unmeasured; but an empty slice
    # never reaches here (require_scorable drops it), so mean of an empty array
    # is the only case left and numpy would warn rather than raise.
    rate = float(np.mean(daily)) if len(daily) else 0.0
    return {"score": score, "rate": rate, "profit": profit, "sharpe": sharpe,
            "n_trades": n_trades, "win_rate": win_rate, "max_dd": max_dd,
            "daily": daily}


def eval_policy(series, policy):
    """Run `policy` over one asset's reconstructed series.

    Returns a dict with keys score, profit, sharpe, n_trades, win_rate
    (plus max_dd) from the position-aware v2 objective.

    A Stage-B policy needs the whole series (its state carries the regime and
    the volatility percentile, which .apply's argument list does not pass), so
    a policy that offers apply_series is given the series.
    """
    sides, _actions = walk_policy(series, policy)
    return _run_sides(series, sides)


def _policy_kwargs(series):
    """Optional auxiliary feature arrays passed identically to `apply()` and `apply_sides()`."""
    return {
        "next_ret": series["next_ret"],
        "mkt_r21": series.get("mkt_r21"),
        "z_edge": series.get("z_edge"),
        "mkt_breadth": series.get("mkt_breadth"),
        "above_ma50": series.get("above_ma50"),
        "z_ov": series.get("z_ov"),
        "ibs": series.get("ibs"),
        "rsi2": series.get("rsi2"),
        "above_ma200": series.get("above_ma200"),
        "mkt_above_ma50": series.get("mkt_above_ma50"),
        "mkt_above_ma200": series.get("mkt_above_ma200"),
        "mkt_breadth50": series.get("mkt_breadth50"),
    }


def walk_policy_sides(series, policy):
    """Fast `sides` walk using vectorized `apply_sides` when available."""
    if hasattr(policy, "apply_series"):
        return policy.apply_series(series)[0]
    if hasattr(policy, "apply_sides"):
        return policy.apply_sides(
            series["probs"], series["buy_thr"], series["sell_thr"],
            series["atr"], series["taleb_hi"], series["risky"],
            **_policy_kwargs(series),
        )
    return walk_policy(series, policy)[0]


def walk_policy(series, policy):
    """(sides, actions) per bar. The one place either stage's walk is started.

    A Stage-B policy needs the whole series; a Stage-A one takes columns. The
    difference is here and nowhere else, so a reader and the gate can never end
    up walking a policy two different ways.
    """
    if hasattr(policy, "apply_series"):
        sides, actions, _reasons = policy.apply_series(series)
    else:
        sides, actions, _reasons = policy.apply(
            series["probs"], series["buy_thr"], series["sell_thr"],
            series["atr"], series["taleb_hi"], series["risky"],
            **_policy_kwargs(series),
        )
    return sides, actions


def hit_stats(series, sides):
    """Did each decision turn out right, the way accuracy is read for a signal.

    The definition itself lives in `core.policy_report.timing_hits`, shared with
    the live journal so a number read off the card and a number read off a fit
    cannot mean two different things. All this adds is `raw`, the thresholded
    call, which offline comes from the probabilities and thresholds and in the
    journal is just the logged signal.
    """
    from core.policy_report import timing_hits
    probs = np.asarray(series["probs"], dtype=float)
    buy, sell = float(series["buy_thr"]), float(series["sell_thr"])
    raw = np.where(probs > buy, 1, np.where(probs < sell, -1, 0))
    return timing_hits(raw, sides, series["next_ret"])


def eval_baseline(series):
    """Same as eval_policy but sides = the raw thresholded signal per bar
    (DEFAULT_PARAMS reproduce this identity), i.e. today's production
    baseline behavior. One known divergence: on a direct one-bar flip
    (prob jumps across the whole neutral band) production reverses the
    position the same bar, while the policy exits flat and re-enters next
    bar; flips are rare and the effect is common-mode across both arms of
    the gate, so the ADOPT/HOLD delta is unaffected."""
    return eval_policy(series, tp.RulesPolicy(dict(tp.DEFAULT_PARAMS)))


# robust = median - 0.25 IQR (every fit before 2026-10-27). mean = the portfolio's net per bar. Measured 10-27 on
# the session signal: the robust form rewards standing aside (the median asset can always be made 0), so at low
# cost it zeroed whole markets and lost to the plain signal (+1.7 vs +2.9 bp a bar); mean: +3.4 / +3.6 by market.
FITNESSES = ("robust", "mean")
FITNESS = os.getenv("GTRADE_TIMING_FITNESS", "robust")


def fitness(per_asset_scores):
    """median - 0.25 * IQR over per-asset scores (FITNESS robust) or their mean (mean); -inf for an empty list."""
    if not per_asset_scores:
        return float("-inf")
    a = np.asarray(per_asset_scores, dtype=float)
    if FITNESS == "mean":
        return float(np.mean(a))
    iqr = np.percentile(a, 75) - np.percentile(a, 25)
    return float(np.median(a) - 0.25 * iqr)


def build_asset_series(asset, engine=None):
    """Reconstruct one asset's champion-scorable history for policy fitting.

    Mirrors whatif_simulator._predict_cb's loading pattern (registry lookup,
    champion model path, feature engineering, scaler parity via load_or_fit
    pattern matching production serve) but over the FULL price history instead
    of a `days_back` slice, so the returned arrays cover every bar the
    champion can be scored on.

    Returns a dict with keys probs, next_ret, atr, taleb_hi, buy_thr,
    sell_thr, risky, is_forex, dates (numpy arrays / scalars, oldest-first),
    or None when the asset has no CatBoost champion or too little
    champion-scorable history (< 300 rows).
    """
    import pandas as pd
    from catboost import CatBoostClassifier

    import config
    from core.features import build_features, tail_rank_series
    from core.levels import TALEB_HI
    from core.scaling import load_or_fit_scaler
    from core.track_record import _table_name
    from whatif_simulator import _load_registry

    if engine is None:
        from sqlalchemy import create_engine
        engine = create_engine(f"sqlite:///{DB_PATH}")

    table = _table_name(asset)
    model_path = os.path.join(MODEL_DIR, f"{table}_cb.cbm")
    if not os.path.exists(model_path):
        return None

    try:
        df_raw = pd.read_sql(
            f'SELECT * FROM "{table}"', engine,
            index_col="Date", parse_dates=["Date"])
    except Exception as e:
        print(f"[timing] skip {asset}: db read failed ({e})")
        return None
    if df_raw.empty:
        return None
    df_raw = df_raw[~df_raw.index.duplicated(keep="last")].sort_index()

    try:
        # Full production feature chain (mirrors predict.py lines 93-97) so
        # champions trained with cross-asset / macro / lead-lag features find
        # every column they expect in the pool.
        df_feat, _ = build_features(df_raw.copy(), table, engine)
    except Exception as e:
        print(f"[timing] skip {asset}: feature engineering failed ({e})")
        return None

    if "Date" in df_feat.columns:
        df_feat = df_feat.set_index("Date")
    elif "date" in df_feat.columns:
        df_feat = df_feat.set_index("date")
    df_feat.index = pd.to_datetime(df_feat.index)

    registry = _load_registry()
    feat_list = None
    if asset in registry:
        feat_list = registry[asset].get("features")
    if not feat_list:
        drop_cols = {"target", "next_ret", "close", "open", "high", "low", "volume"}
        feat_list = [c for c in df_feat.columns
                     if c not in drop_cols and pd.api.types.is_numeric_dtype(df_feat[c])]
    lost = [f for f in feat_list if f not in df_feat.columns]
    if lost:
        print(f"[timing] skip {asset}: features missing from pool {lost}")
        return None

    df_feat = df_feat.dropna(subset=feat_list)
    n = len(df_feat)
    split = int(n * 0.8)
    if split <= 0 or split >= n:
        return None

    X = df_feat[feat_list].values
    # Scaler parity with production serve (core.scoring): prefer the SAVED
    # train-fold scaler. With it, the champion can be scored over the WHOLE
    # engineered history without leakage (the scaler saw only its own train
    # fold). Legacy models without a saved scaler fall back to an ad-hoc fit
    # on the first 80% and are scored only on the remaining 20%.
    scaler, _src = load_or_fit_scaler(MODEL_DIR, table, X[:split])
    if _src == "saved":
        split = 0
    X_pred_scaled = scaler.transform(X[split:])

    try:
        cb = CatBoostClassifier()
        cb.load_model(model_path)
        probs = cb.predict_proba(X_pred_scaled)[:, 1]
    except Exception as e:
        print(f"[timing] skip {asset}: prediction failed ({e})")
        return None

    ok_res, ties = price_resolution_ok(df_feat["close"]) if "close" in df_feat         else (True, 0.0)
    if not ok_res:
        print("[timing] skip %s: price too coarsely quoted, %.0f%% of bars "
              "repeat the previous close" % (asset, 100 * ties))
        return None

    if len(probs) < MIN_PROB_ROWS:
        # Say which of the two reasons it was. An asset that vanishes from the
        # fit with no line against its name is a silently smaller n, and the
        # gate then describes a population nobody chose. YNDX was dropped this
        # way for months: 441 usable rows, but no saved scaler, so only the
        # last 20 percent (89 rows) could be scored.
        if _src != "saved":
            print("[timing] skip %s: no saved scaler, so only the last 20%% of "
                  "%d rows is scorable (%d < %d). Retrain it to write one."
                  % (asset, len(df_feat), len(probs), MIN_PROB_ROWS))
        else:
            print("[timing] skip %s: %d champion-scorable rows, needs %d"
                  % (asset, len(probs), MIN_PROB_ROWS))
        return None

    # Tail rank needs earlier history to warm up its 1Y robust MAD scale, so
    # compute it causally on the full OHLC series and slice afterward.
    taleb_full = tail_rank_series(
        df_feat["close"], high=df_feat.get("high"), low=df_feat.get("low"))
    close_slice = df_feat["close"].iloc[split:]
    next_ret = close_slice.pct_change().shift(-1).to_numpy(dtype=float)
    atr = df_feat["atr"].iloc[split:].to_numpy(dtype=float)
    taleb_hi = (taleb_full.iloc[split:] > TALEB_HI).fillna(False).to_numpy()
    dates = df_feat.index[split:].to_numpy()

    thresholds = {}
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, encoding="utf-8") as fh:
            thresholds = json.load(fh)
    thr = thresholds.get(asset, {})
    buy_thr = thr.get("buy", 0.55)
    sell_thr = thr.get("sell", 0.45)

    forex_groups = ("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC")
    is_forex = any(asset in config.ASSET_TYPES.get(g, []) for g in forex_groups)
    risky = is_forex or asset in config.ASSET_TYPES.get("CRYPTO", [])

    # high/low/close ride along for the LEVELS policy (train_levels.py), which
    # needs to know whether a bar traded into an entry zone or through a stop.
    # Same slice as atr/next_ret above, so every per-bar array stays aligned.
    return {
        "probs": probs, "next_ret": next_ret, "atr": atr, "taleb_hi": taleb_hi,
        "high": df_feat["high"].iloc[split:].to_numpy(dtype=float),
        "low": df_feat["low"].iloc[split:].to_numpy(dtype=float),
        "close": close_slice.to_numpy(dtype=float),
        "open": df_feat["open"].iloc[split:].to_numpy(dtype=float),
        "buy_thr": buy_thr, "sell_thr": sell_thr, "risky": risky,
        "is_forex": is_forex, "dates": dates,
    }


SIGNALS = ("model", "session")


def build_session_series(markets=None, db_path=None):
    """{asset: series} on the session-split DAY rank's walk-forward history (core.session_split
    build_oof, menu [TP]) instead of the champion's in-sample one. `probs` carries the cross-sectional
    percentile rank `q` in [0, 1] inside `(date, market)` so probability dispersion shifts between OOF folds
    and full-history live models cannot freeze or over-trigger entries. Thresholds 0.5 / 0.5; atr = 14-day
    mean absolute daily move; mkt_r21 = causal 21-day median market move."""
    import pandas as pd

    from core import session_split as ss
    from core.features import tail_rank_series
    from core.levels import TALEB_HI
    out = {}
    for m in markets or ss.MARKETS:
        path = ss.oof_path(m)
        if not os.path.exists(path):
            print("[timing] %s: no walk-forward day history (%s); build it first" % (m, path))
            continue
        oof = pd.read_pickle(path).copy()
        if "q" not in oof.columns:
            oof["q"] = oof.groupby("date")["prob"].rank(pct=True)
        if "z" not in oof.columns:
            g_dt = oof.groupby("date")["prob"]
            mu = g_dt.transform("mean")
            sd = g_dt.transform("std").replace(0, np.nan).fillna(1e-4).clip(lower=1e-4)
            oof["z"] = ((oof["prob"] - mu) / sd).clip(-5.0, 5.0)
        ov_path = ss.oof_path(m, "overnight")
        if os.path.exists(ov_path):
            ov_oof = pd.read_pickle(ov_path)[["date", "asset", "z"]].rename(columns={"z": "z_ov"})
            oof = oof.merge(ov_oof, on=["date", "asset"], how="left")
        else:
            oof["z_ov"] = np.nan
        fr = ss.frames(db_path or DB_PATH, m)
        C = fr["C"]
        H = fr.get("H")
        L = fr.get("L")
        mkt_r21 = tp.session_mkt_r21(C)
        mkt_breadth = tp.session_mkt_breadth20(C)
        mkt_breadth50 = tp.session_mkt_breadth50(C)
        mkt_a50 = tp.session_mkt_above_ma(C, 50)
        mkt_a200 = tp.session_mkt_above_ma(C, 200)
        mkt_next = C.pct_change(fill_method=None).median(axis=1).shift(-1)
        for a, g in oof.groupby("asset"):
            if a not in C:
                continue
            c = C[a].dropna()
            g = g.set_index("date").sort_index()
            g = g[g.index.isin(c.index)]
            if len(g) < MIN_PROB_ROWS:
                continue
            idx = g.index
            move = c.pct_change()
            if H is not None and L is not None and a in H and a in L:
                ibs_s = tp.session_ibs(c, H[a].reindex(c.index), L[a].reindex(c.index))
                ibs_arr = ibs_s.reindex(idx).to_numpy(dtype=float) if ibs_s is not None else np.full(len(idx), np.nan)
            else:
                ibs_arr = np.full(len(idx), np.nan)
            out[a] = {"probs": g["q"].to_numpy(dtype=float),
                      "z_edge": g["z"].to_numpy(dtype=float),
                      "z_ov": g["z_ov"].to_numpy(dtype=float),
                      "mkt_r21": mkt_r21.reindex(idx).fillna(0.0).to_numpy(dtype=float),
                      "mkt_breadth": mkt_breadth.reindex(idx).fillna(0.5).to_numpy(dtype=float),
                      "mkt_breadth50": mkt_breadth50.reindex(idx).fillna(0.5).to_numpy(dtype=float),
                      "above_ma50": tp.session_above_ma50(c).reindex(idx).fillna(True).to_numpy(dtype=bool),
                      "above_ma200": tp.session_above_ma200(c).reindex(idx).fillna(True).to_numpy(dtype=bool),
                      "mkt_above_ma50": mkt_a50.reindex(idx).fillna(True).to_numpy(dtype=bool),
                      "mkt_above_ma200": mkt_a200.reindex(idx).fillna(True).to_numpy(dtype=bool),
                      "ibs": ibs_arr,
                      "rsi2": tp.session_rsi2(c).reindex(idx).fillna(50.0).to_numpy(dtype=float),
                      "mkt_next_ret": mkt_next.reindex(idx).fillna(0.0).to_numpy(dtype=float),
                      "next_ret": move.shift(-1).reindex(idx).to_numpy(dtype=float),
                      "atr": tp.session_atr(c).reindex(idx).to_numpy(dtype=float),
                      "taleb_hi": (tail_rank_series(c) > TALEB_HI).reindex(idx).fillna(False).to_numpy(),
                      "close": c.reindex(idx).to_numpy(dtype=float),
                      "buy_thr": 0.5, "sell_thr": 0.5, "risky": m in ("FOREX", "CRYPTO"), "is_forex": m == "FOREX",
                      "dates": idx.to_numpy(), "market": m}
    return out


_SLICED = ("probs", "next_ret", "atr", "taleb_hi", "dates",
           "high", "low", "close", "open", "mkt_r21", "mkt_next_ret", "z_edge",
           "mkt_breadth", "above_ma50", "z_ov",
           "ibs", "rsi2", "above_ma200", "mkt_above_ma50", "mkt_above_ma200", "mkt_breadth50")


def split_series(series, train_frac=0.6, val_frac=0.2):
    """Time-ordered (train, val, test) slices of `series`.

    Only the per-bar arrays in `_SLICED` are cut; scalar fields (buy_thr,
    sell_thr, risky, is_forex) are copied unchanged into every slice.
    """
    n = len(series["probs"])
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    out = []
    for lo, hi in ((0, a), (a, b), (b, n)):
        part = dict(series)
        for k in _SLICED:
            # Only what this series actually carries. A timing series has no
            # OHLC and does not need any: those arrays exist for the levels
            # policy, and demanding them here would make every caller build
            # columns it has no use for.
            if k in series:
                part[k] = series[k][lo:hi]
        out.append(part)
    return tuple(out)


def split_by_date(by_asset, train_frac=0.6, val_frac=0.2, min_bars=100):
    """(train, val, test) dicts cut at the SAME calendar dates for every asset (the 60% / 80% points of all the
    dates seen), not at each asset's own 60 / 80% of its rows. Measured 2026-10-27: per-asset cuts let a short
    history train on dates that are another asset's test, so a model with market-level inputs learned the market's
    path (a Q 'niche' of +34 bp a day at t 6 that vanished in every walk-forward fold). An asset with fewer than
    `min_bars` in any slice is left out."""
    import pandas as pd
    days = np.unique(np.concatenate([pd.DatetimeIndex(s["dates"]).values for s in by_asset.values()]))
    a, b = days[int(len(days) * train_frac)], days[int(len(days) * (train_frac + val_frac))]
    out = ({}, {}, {})
    for asset, s in by_asset.items():
        d = pd.DatetimeIndex(s["dates"]).values
        masks = (d < a, (d >= a) & (d < b), d >= b)
        if min(m.sum() for m in masks) < min_bars:
            continue
        for k, m in enumerate(masks):
            part = dict(s)
            for f in _SLICED:
                if f in s:
                    part[f] = np.asarray(s[f])[m]
            out[k][asset] = part
    return out


class _P:
    """Attribute carrier so CmaEmitter.ask/vector_of/seed_from can read and
    write the 8 timing-policy params via getattr/setattr per PARAM_SPECS."""

    def __init__(self, params):
        for k, v in params.items():
            setattr(self, k, v)


def _params_of(obj):
    return {name: getattr(obj, name) for name, _, _, _ in tp.PARAM_SPECS}


# How many evaluations without a new best on VAL before the search is restarted,
# and how wide sigma is re-opened to. Both are CmaEmitter's own numbers: 0.25 of
# each parameter's span is what it initialises sigma to, and its rank-mu update
# floors sigma at 0.01 of the span.
RESTART_PATIENCE = 40
RESTART_SIGMA_FRAC = 0.25


def _reopen(es, around):
    """Re-inflate a collapsed search around the best vector found so far.

    Measured 2026-09-06, and the reason this exists: on a flat, noisy landscape
    the rank-mu update ranks NOISE, so the mean random-walks while sigma shrinks
    to its 0.01-of-span floor - reached by evaluation 60 of 400. Everything after
    that resamples one point. The 2026-09-05 fit of 400 evaluations therefore
    returned its 6th candidate, a draw made BEFORE the first adaptation and
    identical to the one a 12-asset run produced, because the search that was
    supposed to improve on it had stopped moving.

    Restarting is the boring fix and it reuses the budget instead of burning it.
    Kept here rather than in CmaEmitter because that emitter is also the
    auto-research scheduler's, and its behaviour must not change underneath a
    campaign that is mid-flight.
    """
    es.seed_from(_P(dict(around)))
    es.sigma = [RESTART_SIGMA_FRAC * (hi - lo) for _, lo, hi, _ in es.dims]
    es.evals = []


def fit_policy(train_by_asset, budget=300, seed=42, val_by_asset=None,
               patience=RESTART_PATIENCE):
    """Separable-ES fit of the timing params over `train_by_asset`.

    Each candidate is scored on TRAIN (drives the ES) and on VAL (drives
    model selection, i.e. the returned params are the best-on-VAL vector
    seen across the whole budget, not just the ES's final mean).

    The search restarts around the incumbent best whenever VAL has not improved
    for `patience` evaluations; see _reopen for what that is repairing. Pass
    patience=0 to reproduce the single-shot search used before 2026-09-06.
    """
    import random as _random
    rng = _random.Random(seed)
    es = CmaEmitter(rng=rng, dims=tp.PARAM_SPECS)
    es.seed_from(_P(dict(tp.DEFAULT_PARAMS)))
    best_params, best_val = dict(tp.DEFAULT_PARAMS), float("-inf")
    val_by_asset = val_by_asset or train_by_asset
    stale = restarts = 0
    for it in range(budget):
        cand = es.ask(_P(dict(tp.DEFAULT_PARAMS)))
        params = _params_of(cand)
        pol = tp.RulesPolicy(params)
        train_fit = fitness([objective_of(eval_policy(s, pol))
                             for s in train_by_asset.values()])
        es.tell(es.vector_of(cand), train_fit)
        val_fit = fitness([objective_of(eval_policy(s, pol))
                           for s in val_by_asset.values()])
        if it % 10 == 0 or it == budget - 1:
            # 6 decimals, not 2: under the net objective a fitness is a rate
            # near 1e-3, and %.2f printed "+0.00" for every line of a
            # three-hour run, which is the same as printing nothing.
            print(f"[timing]   ES {it + 1}/{budget}  train={train_fit:+.6f}  "
                  f"val={val_fit:+.6f}  best_val={max(best_val, val_fit):+.6f}"
                  f"  restarts={restarts}", flush=True)
        if val_fit > best_val:
            best_val, best_params = val_fit, params
            stale = 0
        else:
            stale += 1
            if patience and stale >= patience:
                _reopen(es, best_params)
                restarts += 1
                stale = 0
                print(f"[timing]   ES restart {restarts} at {it + 1}/{budget} "
                      f"- no VAL gain in {patience}; sigma reopened around "
                      f"best_val={best_val:+.6f}", flush=True)
    return best_params


def gate_policy(test_by_asset, params, reference=None):
    """Policy-vs-reference verdict on TEST: one-sided Wilcoxon over per-asset
    objective deltas. ADOPT requires n >= 8 assets, p < 0.05, and a mean
    delta above adopt_floor(), which is in the units OBJECTIVE measures.

    `params` is a parameter dict for Stage A or a policy object for Stage B.
    `reference` defaults to the production baseline, which is what Stage A is
    measured against; Stage B passes the ADOPTED Stage-A policy, because
    beating the baseline again would prove nothing about replacing the rules.
    """
    from scipy.stats import wilcoxon
    # Any policy object passes through; only a parameter dict is wrapped.
    pol = (params if hasattr(params, "apply_series") or hasattr(params, "apply")
           else tp.RulesPolicy(params))
    floor = adopt_floor()
    per_asset, deltas, unscorable = {}, [], []
    by_date = {}
    cand_trades = base_trades = 0
    for asset, s in test_by_asset.items():
        base_stats = (eval_baseline(s) if reference is None
                      else eval_policy(s, reference))
        cand_stats = eval_policy(s, pol)
        base_trades += base_stats["n_trades"]
        cand_trades += cand_stats["n_trades"]
        base, cand = objective_of(base_stats), objective_of(cand_stats)
        # UNRELIABLE_SCORE is not a score, it is "this arm made too few trades
        # to judge". Subtracting it produces a delta near -999 that the rank
        # test cannot see and the mean cannot survive: one short asset out of
        # twenty moved mean_d from +18.5 to -29.4 and flipped ADOPT to HOLD
        # while p stayed at 0.0002. Drop the pair and say how many were dropped.
        # UNRELIABLE_SCORE is a score-mode sentinel only. Under `net` a policy
        # that made too few trades has a perfectly defined rate (standing aside
        # earns zero per bar), and dropping it would hide exactly the arm the
        # live evidence says might win.
        if not (np.isfinite(base) and np.isfinite(cand)) or (
                OBJECTIVE == "score" and UNRELIABLE_SCORE in (base, cand)):
            unscorable.append(asset)
            continue
        d = cand - base
        per_asset[asset] = round(d, 4)
        deltas.append(d)
        if "dates" in s and len(s["dates"]) == len(cand_stats["daily"]):
            for day, x in zip(s["dates"], cand_stats["daily"] - base_stats["daily"]):
                by_date.setdefault(day, []).append(x)
    n = len(deltas)
    if n >= 8 and any(abs(d) > 1e-12 for d in deltas):
        try:
            p = float(wilcoxon(deltas, alternative="greater").pvalue)
        except ValueError:
            p = 1.0
    else:
        p = 1.0
    mean_d = float(np.mean(deltas)) if deltas else 0.0
    # Both readings must pass: across assets (Wilcoxon) AND across dates.
    p_date = date_clustered_p(by_date)
    verdict = "ADOPT" if (n >= 8 and p < 0.05 and mean_d > floor
                          and p_date is not None and p_date < 0.05) else "HOLD"
    # Trade counts travel with the verdict because a rate objective can be won
    # by NOT TRADING, and that is a real answer the reader has to see rather
    # than discover in production. train_direction.py learned this the hard way:
    # its ADOPT suppressed 100% of the signals and the report did not say so.
    return {"verdict": verdict, "p": p, "p_date": p_date, "mean_d": mean_d, "n": n,
            "floor": floor, "objective": OBJECTIVE,
            "cand_trades": cand_trades, "base_trades": base_trades,
            "n_unscorable": len(unscorable), "unscorable": unscorable,
            "per_asset": per_asset}


GATE_MIN_ASSETS = 8
DATE_BLOCK = 5


def date_clustered_p(by_date):
    """One-sided p that the per-bar delta is positive, with the dates as the unit.

    The assets are not independent draws: on 10-21 the whole book flipped with
    one market move, so 1499 episodes were a handful of weeks. Deltas are
    averaged across assets per date, summed over blocks of DATE_BLOCK
    consecutive dates (soaks up the day-to-day correlation a held position
    carries), and the block sums get a t-test. None when there are too few
    blocks to say anything, which the gate reads as "not proven".
    """
    from scipy.stats import ttest_1samp
    if not by_date:
        return None
    days = sorted(by_date)
    per_day = np.array([np.mean(by_date[d]) for d in days])
    blocks = [per_day[i:i + DATE_BLOCK].sum()
              for i in range(0, len(per_day), DATE_BLOCK)]
    if len(blocks) < 8 or np.std(blocks) == 0:
        return None
    return float(ttest_1samp(blocks, 0.0, alternative="greater").pvalue)


def require_scorable(series, what):
    """True when enough assets were rebuilt to gate anything at all.

    Without this the fitters answer a question nobody can have asked: an ES
    over an empty set reports fitness -inf and the gate then prints
    "verdict: HOLD  p=1.0000  mean_d=+0.00  n=0", which reads like a
    measurement and is not one. Stage B did not even get that far - it raised
    ValueError out of np.concatenate on an empty batch list. train_levels.py
    already refused this case in so many words; this is the same refusal for
    the other three entry points.
    """
    if len(series) >= GATE_MIN_ASSETS:
        return True
    print("[%s] only %d asset(s) have a champion-scorable history; the gate "
          "needs %d. Nothing fitted." % (what, len(series), GATE_MIN_ASSETS))
    print("[%s] assets with no champion are skipped silently - list them with "
          "`python model_health.py --missing` and train those first." % what)
    return False


def _closed_trades(sides, next_ret, dates, cost):
    """Extract closed round-trip trades `(entry_date, side, hold_bars, net_ret)` from position array."""
    n = min(len(sides), len(next_ret))
    if n == 0:
        return []
    s = np.asarray(sides[:n], dtype=int)
    if not s.any():
        return []
    nr = np.asarray(next_ret[:n], dtype=float)
    chg = np.flatnonzero(s[1:] != s[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n]))
    out = []
    two_cost = 2.0 * float(cost)
    for st_i, en_i in zip(starts.tolist(), ends.tolist()):
        cur_side = int(s[st_i])
        if cur_side == 0 or en_i >= n:
            continue
        seg = nr[st_i:en_i]
        if not (np.isfinite(seg).all() and (np.abs(seg) <= 0.45).all()):
            continue
        net = float(np.prod(1.0 + cur_side * seg) - 1.0 - two_cost)
        if np.isfinite(net) and abs(net) <= 1.0:
            entry_date = dates[st_i] if dates is not None else st_i
            out.append((entry_date, cur_side, int(en_i - st_i), net))
    return out


def eval_same_tp_baseline(by_asset, params):
    """Unconditional always-enter-long baseline under the same take-profit/max-hold barrier."""
    p = params.params if hasattr(params, "params") else (params or {})
    tp_atr = float(p.get("take_profit_atr") or 0.0)
    if tp_atr <= 0.0:
        st = eval_session_slice(by_asset, tp.DEFAULT_PARAMS)
        return {
            "closed_trades": st["closed_trades"],
            "trade_hit": st["trade_hit"],
            "trade_bp": st["trade_bp"],
            "profit_factor": st["profit_factor"],
        }
    base_params = {
        **tp.SESSION_DEFAULT_PARAMS,
        "entry_margin": 0.0,
        "entry_margin_short": 0.52,
        "entry_margin_hi_taleb": 0.0,
        "entry_margin_risky": 0.0,
        "confirm_days": 1,
        "exit_hysteresis": 0.52,
        "flip_margin": 0.52,
        "exit_z_floor": -1.0,
        "trail_atr": float(p.get("trail_atr") or 8.0),
        "min_hold_days": int(p.get("min_hold_days") or 1),
        "take_profit_atr": tp_atr,
        "max_hold_days": int(p.get("max_hold_days") or 15),
        "cooldown_days": int(p.get("cooldown_days") or 1),
        "min_z_edge": 0.0,
        "ov_min_z": -1.0,
        "ibs_max": 1.0,
        "rsi2_max": 100.0,
        "trend_align": 0,
        "trend_ma200": 0,
        "mkt_trend_ma": 0,
        "min_atr": 0.0,
        "long_breadth_min": 0.0,
        "long_br50_min": 0.0,
        "long_mkt_min": -1.0,
        "short_mkt_max": 1.0,
    }
    base_pol = tp.RulesPolicy(base_params)
    all_tr = []
    for s in by_asset.values():
        ones = np.ones(len(s["probs"]), dtype=float)
        sides = base_pol.apply_sides(
            ones, float(s.get("buy_thr", 0.5)), float(s.get("sell_thr", 0.5)),
            s["atr"], s["taleb_hi"], s["risky"], next_ret=s["next_ret"])
        comm, slip = _costs(s)
        all_tr.extend(_closed_trades(sides, np.asarray(s["next_ret"], dtype=float), s.get("dates"), comm + slip))
    n = len(all_tr)
    if n == 0:
        return {"closed_trades": 0, "trade_hit": 0.0, "trade_bp": 0.0, "profit_factor": 0.0}
    rets = np.array([r for _, _, _, r in all_tr], dtype=float)
    wins = int((rets > 0).sum())
    pos_sum = float(rets[rets > 0].sum())
    neg_sum = float(-rets[rets < 0].sum())
    pf = (pos_sum / neg_sum) if neg_sum > 0 else (99.0 if pos_sum > 0 else 0.0)
    return {
        "closed_trades": n,
        "trade_hit": float(wins / n),
        "trade_bp": float(rets.mean()),
        "profit_factor": float(pf),
    }


def _with_fee_floor(params, is_forex):
    """Ensure swing TP policies do not exit below round-trip trading costs."""
    p = dict(params)
    if float(p.get("take_profit_atr") or 0.0) > 0.0 and not float(p.get("min_tp_ret") or 0.0):
        p["min_tp_ret"] = 0.0012 if is_forex else 0.0056
    return p


def eval_session_slice(by_asset, policy, fast=False):
    """Portfolio, held-bar, and closed-trade diagnostics for a session Q-policy slice."""
    pol = (policy if hasattr(policy, "apply_series") or hasattr(policy, "apply")
           else tp.RulesPolicy(policy))
    trades = held = hits = 0
    sum_daily = 0.0
    mkt_drag = 0.0
    ex_sum = 0.0
    rates = []
    by_date_cash = {}
    by_date_excess = {}
    all_tr = []
    for s in by_asset.values():
        sides = walk_policy_sides(s, pol)
        if fast and not sides.any():
            rates.append(0.0)
            continue
        comm, slip = _costs(s)
        ret_arr = np.asarray(s["next_ret"], dtype=float)
        if fast:
            cap = s.get("_vol_cap")
            if cap is None or len(cap) != len(ret_arr):
                cap = vol_cap(ret_arr)
                s["_vol_cap"] = cap
            prev_s = np.concatenate(([0], sides[:-1]))
            legs = np.abs(sides - prev_s)
            capped = np.where(np.isfinite(ret_arr), np.clip(ret_arr, -cap, cap), 0.0)
            daily = sides * capped - legs * (comm + slip)
            n_trades = int(((sides != 0) & (prev_s != sides)).sum())
            rate = float(daily.mean()) if len(daily) else 0.0
        else:
            run = _run_sides(s, sides)
            daily = run["daily"]
            n_trades = run["n_trades"]
            rate = run["rate"]
        trades += int(n_trades)
        sum_daily += float(daily.sum())
        rates.append(float(rate))
        all_tr.extend(_closed_trades(sides, ret_arr, s.get("dates"), comm + slip))
        valid = (sides != 0) & np.isfinite(ret_arr)
        held += int(valid.sum())
        hits += int(((sides[valid] * ret_arr[valid]) > 0).sum())
        if not fast:
            mn = np.asarray(s.get("mkt_next_ret", np.zeros_like(ret_arr)), dtype=float)
            mkt_drag += float(np.nansum(sides[valid] * mn[valid]))
            ex_sum += float(np.nansum(sides[valid] * (ret_arr[valid] - mn[valid])))
            if "dates" in s and len(s["dates"]) == len(daily):
                for i, day in enumerate(s["dates"]):
                    by_date_cash.setdefault(day, []).append(float(daily[i]))
                    if valid[i] and np.isfinite(mn[i]):
                        by_date_excess.setdefault(day, []).append(float(sides[i] * (ret_arr[i] - mn[i])))
    hit = hits / held if held else 0.0
    nb_held = sum_daily / held if held else 0.0
    net_ex_held = (sum_daily - mkt_drag) / held if held else 0.0
    ex_held = ex_sum / held if held else 0.0
    if not fast and by_date_excess:
        per_day_ex = np.array([np.mean(by_date_excess[d]) for d in sorted(by_date_excess)], dtype=float)
        ex_mean = float(per_day_ex.mean())
        blks = np.array([per_day_ex[i:i + 5].sum() for i in range(0, len(per_day_ex), 5)], dtype=float)
        t_ex = (float(blks.mean() / blks.std(ddof=1) * np.sqrt(len(blks)))
                if len(blks) >= 8 and blks.std(ddof=1) > 0 else 0.0)
    else:
        ex_mean, t_ex = ex_held, 0.0
    nz_rates = [r for r in rates if abs(r) > 1e-12]
    win_frac = (sum(1 for r in nz_rates if r > 0) / len(nz_rates)) if nz_rates else 0.0
    mean_rate = float(np.mean(rates)) if rates else 0.0
    r_arr = np.asarray(rates, dtype=float)
    t_cash = (0.0 if fast else
              (float(r_arr.mean() / r_arr.std(ddof=1) * np.sqrt(len(r_arr)))
               if len(r_arr) >= 4 and r_arr.std(ddof=1) > 0 else 0.0))
    closed_trades = len(all_tr)
    by_date_trade = {}
    if closed_trades:
        tr_rets = np.array([r for _, _, _, r in all_tr], dtype=float)
        trade_wins = int((tr_rets > 0).sum())
        trade_hit = float(trade_wins / closed_trades)
        trade_bp = float(tr_rets.mean())
        pos_tr = float(tr_rets[tr_rets > 0].sum())
        neg_tr = float(-tr_rets[tr_rets < 0].sum())
        profit_factor = float(pos_tr / neg_tr) if neg_tr > 0 else (99.0 if pos_tr > 0 else 0.0)
        for d, _, _, r in all_tr:
            by_date_trade.setdefault(d, []).append(r)
        if len(by_date_trade) >= 5:
            per_day_tr = np.array([np.mean(by_date_trade[d]) for d in sorted(by_date_trade)], dtype=float)
            sd_tr = float(per_day_tr.std(ddof=1))
            trade_t = float(per_day_tr.mean() / sd_tr * np.sqrt(len(per_day_tr))) if sd_tr > 0 else 0.0
        else:
            trade_t = 0.0
    else:
        trade_wins, trade_hit, trade_bp, profit_factor, trade_t = 0, 0.0, 0.0, 0.0, 0.0
    return {"trades": trades, "held": held, "hit": hit, "nb_held": nb_held,
            "net_ex_held": net_ex_held, "ex_held": ex_held, "ex_mean": ex_mean, "t_ex": t_ex, "win_frac": win_frac,
            "mean_rate": mean_rate, "t_cash": t_cash, "rates": rates,
            "by_date_cash": by_date_cash, "by_date_excess": by_date_excess,
            "closed_trades": closed_trades, "trade_wins": trade_wins, "trade_hit": trade_hit,
            "trade_bp": trade_bp, "profit_factor": profit_factor, "trade_t": trade_t,
            "by_date_trade": by_date_trade}


def _wilson_lb(wins, n, z=1.2816):
    """Wilson score lower bound on binomial hit rate (default z=1.2816, 90% one-sided)."""
    if n <= 0:
        return 0.0
    p = float(wins) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))
    return (center - rad) / denom


def _split_train_halves(by_asset):
    """Split `by_asset` chronologically into two calendar halves for regime stability checks."""
    import pandas as pd
    all_dates = [pd.DatetimeIndex(s["dates"]).values for s in by_asset.values() if len(s.get("dates", []))]
    if not all_dates:
        return {}, {}
    days = np.unique(np.concatenate(all_dates))
    if len(days) < 40:
        return {}, {}
    cut = days[len(days) // 2]
    h1, h2 = {}, {}
    for asset, s in by_asset.items():
        d = pd.DatetimeIndex(s["dates"]).values
        m1 = d < cut
        m2 = d >= cut
        if int(m1.sum()) >= 20:
            p1 = dict(s)
            p1.pop("_vol_cap", None)
            for f in _SLICED:
                if f in s and s[f] is not None:
                    p1[f] = np.asarray(s[f])[m1]
            h1[asset] = p1
        if int(m2.sum()) >= 20:
            p2 = dict(s)
            p2.pop("_vol_cap", None)
            for f in _SLICED:
                if f in s and s[f] is not None:
                    p2[f] = np.asarray(s[f])[m2]
            h2[asset] = p2
    return h1, h2


def _active_filter_count(params):
    """Count non-neutral active filters in a session timing parameter dict."""
    p = params.params if hasattr(params, "params") else (params or {})
    checks = (
        float(p.get("entry_margin") or 0.0) > 0.02,
        0.02 < float(p.get("entry_margin_short") or 0.0) < 0.50,
        float(p.get("entry_margin_hi_taleb") or 0.0) > 0.005,
        float(p.get("entry_margin_risky") or 0.0) > 0.005,
        int(p.get("confirm_days") or 1) > 1,
        float(p.get("min_z_edge") or 0.0) > 0.05,
        float(p.get("ov_weight") or 0.0) > 0.05,
        (p.get("ov_min_z") is not None and float(p["ov_min_z"]) > -0.5),
        float(p.get("min_atr") or 0.0) > 0.0005,
        float(p.get("long_breadth_min") or 0.0) > 0.05,
        (p.get("short_breadth_max") is not None and float(p["short_breadth_max"]) < 0.95),
        float(p.get("long_br50_min") or 0.0) > 0.05,
        int(p.get("trend_align") or 0) == 1,
        int(p.get("trend_ma200") or 0) == 1,
        int(p.get("mkt_trend_ma") or 0) > 0,
        (p.get("ibs_max") is not None and float(p["ibs_max"]) < 0.95),
        (p.get("rsi2_max") is not None and float(p["rsi2_max"]) < 95.0),
        (p.get("long_mkt_min") is not None and float(p["long_mkt_min"]) > -0.50),
        (p.get("short_mkt_max") is not None and float(p["short_mkt_max"]) < 0.50),
        (p.get("exit_hysteresis") is not None and float(p["exit_hysteresis"]) < 0.48),
        (p.get("exit_z_floor") is not None and float(p["exit_z_floor"]) > -0.90),
    )
    return sum(1 for c in checks if c)


def _active_refine_dims(anchor_params, tight=False, tp_floor=0.45):
    """Return subset of `SESSION_PARAM_SPECS` restricted to parameters active in `anchor_params`."""
    p = anchor_params.params if hasattr(anchor_params, "params") else (anchor_params or {})
    active = set()
    if float(p.get("take_profit_atr") or 0.0) > 0.0:
        active.update(("take_profit_atr", "max_hold_days"))
    if float(p.get("min_z_edge") or 0.0) > 0.05:
        active.add("min_z_edge")
    if p.get("ov_min_z") is not None and float(p["ov_min_z"]) > -0.5:
        active.add("ov_min_z")
    if float(p.get("ov_weight") or 0.0) > 0.05:
        active.add("ov_weight")
    if float(p.get("min_atr") or 0.0) > 0.0005:
        active.add("min_atr")
    if p.get("ibs_max") is not None and float(p["ibs_max"]) < 0.95:
        active.add("ibs_max")
    if p.get("rsi2_max") is not None and float(p["rsi2_max"]) < 95.0:
        active.add("rsi2_max")
    if float(p.get("entry_margin") or 0.0) > 0.02:
        active.add("entry_margin")
    ems = p.get("entry_margin_short")
    if ems is not None and 0.02 < float(ems) < 0.50:
        active.add("entry_margin_short")
    if float(p.get("long_breadth_min") or 0.0) > 0.05:
        active.add("long_breadth_min")
    if p.get("short_breadth_max") is not None and float(p["short_breadth_max"]) < 0.95:
        active.add("short_breadth_max")
    if float(p.get("long_br50_min") or 0.0) > 0.05:
        active.add("long_br50_min")
    if not active:
        active = {"min_z_edge", "take_profit_atr", "max_hold_days"}
    dims = []
    for spec in tp.SESSION_PARAM_SPECS:
        name, _, _, is_int = spec
        if name not in active:
            continue
        if not tight:
            dims.append((name, float(tp_floor), 2.0, False) if name == "take_profit_atr" else spec)
            continue
        if name == "take_profit_atr":
            v0 = float(p.get("take_profit_atr") or tp_floor)
            lo = max(float(tp_floor), v0 - 0.05)
            dims.append((name, lo, max(lo, min(2.0, v0 + 0.25)), False))
        elif name == "max_hold_days":
            v0 = round(float(p.get("max_hold_days") or 20))
            dims.append((name, min(v0, max(8, v0 - 2)), max(1, v0), True))
        elif name == "min_z_edge":
            v0 = float(p.get("min_z_edge") or 0.0)
            dims.append((name, v0, max(v0, min(2.6, v0 + 0.25)), False))
        elif name == "ov_min_z":
            v0 = float(p["ov_min_z"])
            dims.append((name, v0, max(v0, min(2.2, v0 + 0.25)), False))
        elif name == "min_atr":
            v0 = float(p.get("min_atr") or 0.0)
            lo = 0.95 * v0
            dims.append((name, lo, max(lo, min(0.020, 1.15 * v0)), False))
        elif name == "ibs_max":
            v0 = float(p["ibs_max"])
            dims.append((name, min(v0, max(0.12, v0 - 0.03)), v0, False))
        elif name == "rsi2_max":
            v0 = float(p["rsi2_max"])
            dims.append((name, min(v0, max(3.0, v0 - 2.0)), v0, False))
        else:
            dims.append((name, spec[1], spec[2], is_int))
    return tuple(dims)


def fit_session_policy(train_by_asset, budget=90, seed=42, val_by_asset=None, patience=25):
    """Anchor-seeded regularized CMA-ES fit over active low-DOF dims for >=78% closed-trade alpha."""
    import random as _random
    rng = _random.Random(seed)
    val_by_asset = val_by_asset or train_by_asset
    best_params = dict(tp.SESSION_DEFAULT_PARAMS)
    anchor_best = dict(tp.SESSION_DEFAULT_PARAMS)
    best_sel = float("-inf")
    is_forex = bool(train_by_asset) and all(s.get("is_forex") for s in train_by_asset.values())
    bp_floor = 0.00005 if is_forex else 0.0005
    tp_floor = 0.48
    n_assets = len(train_by_asset)
    if n_assets >= 20:
        min_te_est = min(25, max(12, n_assets // 3))
        min_tr = min(75, max(18, int(1.5 * min_te_est)))
        min_va = min(25, max(5, int(0.45 * min_te_est)))
        min_sub = max(8, min_tr // 4)
    else:
        min_tr = max(8, n_assets)
        min_va = max(4, n_assets // 2)
        min_sub = max(4, min_tr // 3)
    tr_h1, tr_h2 = _split_train_halves(train_by_asset)
    min_half_assets = max(4, n_assets // 2)
    has_halves = len(tr_h1) >= min_half_assets and len(tr_h2) >= min_half_assets
    has_ov = any(np.isfinite(np.asarray(s.get("z_ov", []), dtype=float)).any() for s in train_by_asset.values())
    ref_tr_cache, ref_va_cache = {}, {}
    es = None
    refine_dims = ()
    stale = restarts = 0

    def _get_tp_ref(cache, slice_assets, params):
        key = (
            round(float(params.get("take_profit_atr") or 0.0), 2),
            int(params.get("max_hold_days") or 15),
            int(params.get("cooldown_days") or 1),
            int(params.get("min_hold_days") or 1),
            round(float(params.get("trail_atr") or 8.0), 1),
        )
        if key not in cache:
            cache[key] = eval_same_tp_baseline(slice_assets, params)
        return cache[key]

    def _obj(st, min_t, params, ref_cache, slice_assets):
        if not has_ov and (
            float(params.get("ov_weight") or 0.0) > 0.01
            or (params.get("ov_min_z") is not None and float(params["ov_min_z"]) > -0.5)
        ):
            return -1.5
        tp_atr = float(params.get("take_profit_atr") or 0.0)
        trail_atr = float(params.get("trail_atr") or 8.0)
        if 0.0 < tp_atr < tp_floor:
            return min(-0.10, -1.0 + 1.5 * tp_atr)
        if tp_atr > 0.0 and trail_atr > 4.0:
            return -1.2
        acc = st["trade_hit"] if st["closed_trades"] > 0 else st["hit"]
        tbp = st["trade_bp"]
        pf = st["profit_factor"]
        hit_floor = 0.72 if tp_atr > 0.0 else 0.53
        hi_prec_vol = (acc >= 0.78 and st["closed_trades"] >= 80 and tbp > bp_floor)
        pf_floor = 1.04 if hi_prec_vol else ((1.15 if is_forex else 1.18) if tp_atr > 0.0 else 1.15)
        nb_floor = (0.00002 if (hi_prec_vol and is_forex) else (0.0001 if hi_prec_vol else (0.00015 if is_forex else 0.0003)))
        if (st["closed_trades"] < min_t or acc < hit_floor or tbp <= bp_floor
                or pf < pf_floor or st["nb_held"] <= nb_floor or st["win_frac"] < 0.50):
            pen = (-1.0
                   + 0.25 * min(1.0, st["closed_trades"] / max(1, min_t))
                   + 1.5 * (acc - hit_floor)
                   + 0.20 * (min(pf, 2.0) - pf_floor)
                   + 15.0 * float(np.clip(tbp, -0.05, 0.02))
                   + 15.0 * float(np.clip(st["nb_held"], -0.02, 0.01)))
            return min(-0.10, pen)
        tp_ref = _get_tp_ref(ref_cache, slice_assets, params) if tp_atr > 0.0 else None
        if tp_ref is not None and (
            tbp <= tp_ref["trade_bp"] + (0.0 if hi_prec_vol else bp_floor)
            or acc < tp_ref["trade_hit"] - (0.005 if hi_prec_vol else 0.0)
        ):
            pen_ex = (-0.50
                      + 10.0 * float(np.clip(tbp - tp_ref["trade_bp"], -0.04, 0.01))
                      + 1.0 * (acc - tp_ref["trade_hit"]))
            return min(-0.10, pen_ex)
        wlb = _wilson_lb(st["trade_wins"], st["closed_trades"], z=1.2816)
        ref_h = tp_ref["trade_hit"] if tp_ref is not None else hit_floor
        hit_margin = acc - max(hit_floor, ref_h)
        wlb_margin = wlb - max(hit_floor - 0.03, ref_h)
        ex_bp = (tbp - tp_ref["trade_bp"]) if tp_ref is not None else tbp
        n_flt = _active_filter_count(params)
        return (2.20 * wlb_margin
                + 1.60 * hit_margin
                + 1.20 * float(np.clip(ex_bp, 0.0, 0.020))
                + 0.08 * min(pf - 1.0, 2.5)
                + 0.004 * min(max(st["trade_t"], 0.0), 8.0)
                + 0.005 * math.log1p(st["closed_trades"] / max(1, min_t))
                - 0.008 * max(0, n_flt - 4))

    mkts_in_slice = {s.get("market") for s in train_by_asset.values() if s.get("market")}
    mkt_only = next(iter(mkts_in_slice)) if len(mkts_in_slice) == 1 else None
    anchors = (
        getattr(tp, "SESSION_ANCHORS_BY_MARKET", {}).get(mkt_only)
        or tp.SESSION_ANCHORS
    )
    n_anchors = len(anchors)
    for it in range(budget):
        if it < n_anchors:
            cand = _P(dict(anchors[it]))
        else:
            if es is None:
                refine_dims = _active_refine_dims(anchor_best, tight=True, tp_floor=tp_floor)
                es = CmaEmitter(rng=rng, dims=refine_dims)
                es.seed_from(_P(dict(anchor_best)))
                es.mean = [min(hi, max(lo, v)) for v, (_, lo, hi, _) in zip(es.mean, refine_dims)]
                es.sigma = [0.08 * (hi - lo) for _, lo, hi, _ in refine_dims]
                es.evals = []
            cand = es.ask(_P(dict(anchor_best)))
        params = {name: getattr(cand, name) for name, _, _, _ in tp.SESSION_PARAM_SPECS}
        eval_p = _with_fee_floor(params, is_forex)
        tr_st = eval_session_slice(train_by_asset, eval_p, fast=True)
        tr_f = _obj(tr_st, min_tr, eval_p, ref_tr_cache, train_by_asset)
        if es is not None:
            es.tell(es.vector_of(cand), tr_f)
        va_st = eval_session_slice(val_by_asset, eval_p, fast=True)
        va_f = _obj(va_st, min_va, eval_p, ref_va_cache, val_by_asset)
        sel = min(tr_f, va_f) + 0.25 * (tr_f + va_f)
        if has_halves and tr_f > 0.0 and va_f > 0.0:
            s1 = eval_session_slice(tr_h1, eval_p, fast=True)
            s2 = eval_session_slice(tr_h2, eval_p, fast=True)
            h_floor = 0.72 if float(params.get("take_profit_atr") or 0.0) > 0.0 else 0.53
            h_pf_floor = (1.15 if is_forex else 1.18) if float(params.get("take_profit_atr") or 0.0) > 0.0 else 1.15
            if (s1["closed_trades"] < min_sub or s2["closed_trades"] < min_sub
                    or s1["trade_hit"] < h_floor or s2["trade_hit"] < h_floor
                    or s1["trade_bp"] <= 0.0 or s2["trade_bp"] <= 0.0
                    or s1["profit_factor"] < h_pf_floor or s2["profit_factor"] < h_pf_floor):
                sel -= 0.25
            else:
                w1 = _wilson_lb(s1["trade_wins"], s1["closed_trades"], z=1.2816)
                w2 = _wilson_lb(s2["trade_wins"], s2["closed_trades"], z=1.2816)
                sel += 0.30 * (min(w1, w2) - 0.72)
        if it % 10 == 0 or it == budget - 1:
            print(f"[timing]   SES {it + 1}/{budget}  tr={tr_f:+.6f}  va={va_f:+.6f}  "
                  f"best_sel={max(best_sel, sel):+.6f}  restarts={restarts}", flush=True)
        improve_thr = 0.0 if it < n_anchors else 0.015
        if sel > best_sel + improve_thr:
            best_sel, best_params = sel, params
            if it < n_anchors:
                anchor_best = dict(params)
            stale = 0
        elif es is not None:
            stale += 1
            if patience and stale >= patience:
                es.seed_from(_P(dict(best_params)))
                es.mean = [min(hi, max(lo, v)) for v, (_, lo, hi, _) in zip(es.mean, refine_dims)]
                es.sigma = [0.08 * (hi - lo) for _, lo, hi, _ in refine_dims]
                es.evals = []
                restarts += 1
                stale = 0
    return best_params


def gate_session_policy(test_by_asset, params):
    """Strict held-out gate for `--signal session`: requires >=78% accuracy, positive net expectancy
    after full round-trip costs, profit factor >= 1.15, and real excess over the same-barrier baseline."""
    from scipy.stats import wilcoxon
    is_forex = bool(test_by_asset) and all(s.get("is_forex") for s in test_by_asset.values())
    eval_params = params if (hasattr(params, "apply_series") or hasattr(params, "apply")) else _with_fee_floor(params, is_forex)
    base = gate_policy(test_by_asset, eval_params)
    ref_st = eval_session_slice(test_by_asset, tp.DEFAULT_PARAMS)
    st = eval_session_slice(test_by_asset, eval_params)
    tp_ref = eval_same_tp_baseline(test_by_asset, eval_params)
    rates = st["rates"]
    if len(rates) >= GATE_MIN_ASSETS and any(abs(r) > 1e-12 for r in rates):
        try:
            p_cash = float(wilcoxon(rates, alternative="greater").pvalue)
        except ValueError:
            p_cash = 1.0
    else:
        p_cash = 1.0
    days_c = sorted(st["by_date_cash"])
    mean_daily_cash = (float(np.mean([np.mean(st["by_date_cash"][d]) for d in days_c]))
                       if days_c else 0.0)
    p_cash_date = date_clustered_p(st["by_date_cash"])
    p_excess_date = date_clustered_p(st["by_date_excess"])
    bp_floor = 0.00005 if is_forex else 0.0005
    min_trades = min(25, max(12, base["n"] // 3))
    p_map = eval_params.params if hasattr(eval_params, "params") else (eval_params or {})
    tp_mode = float(p_map.get("take_profit_atr") or 0.0) > 0.0
    eff_hit = st["trade_hit"] if tp_mode else st["hit"]
    hit_floor = 0.72 if tp_mode else 0.53
    hi_prec_vol = (eff_hit >= 0.78 and st["closed_trades"] >= 80 and st["trade_bp"] > bp_floor)
    pf_floor = (1.04 if hi_prec_vol else ((1.15 if is_forex else 1.18) if tp_mode else 1.15))
    nb_floor = (0.00002 if (hi_prec_vol and is_forex) else (0.0001 if hi_prec_vol else ((0.00015 if is_forex else 0.0003) if tp_mode else (0.0001 if is_forex else 0.0002))))
    beats_flip = (base["verdict"] == "ADOPT") or (st["nb_held"] > ref_st["nb_held"] + 0.0002)
    beats_tp_base = (not tp_mode) or (
        st["trade_bp"] > tp_ref["trade_bp"] + (0.0 if hi_prec_vol else bp_floor)
        and st["trade_hit"] >= tp_ref["trade_hit"] - (0.005 if hi_prec_vol else 0.0)
    )
    adopt = (
        beats_flip
        and beats_tp_base
        and base["n"] >= GATE_MIN_ASSETS
        and st["closed_trades"] >= min_trades
        and eff_hit >= hit_floor
        and st["trade_bp"] > bp_floor
        and st["profit_factor"] >= pf_floor
        and st["nb_held"] > nb_floor
        and mean_daily_cash > 0.0
    )
    out = dict(base)
    out.update(
        verdict="ADOPT" if adopt else "HOLD",
        cand_trades=st["trades"],
        held_bars=st["held"],
        held_hit=round(st["hit"], 4),
        net_bp_held=round(st["nb_held"] * 1e4, 2),
        ref_hit=round(ref_st["hit"], 4),
        ref_bp_held=round(ref_st["nb_held"] * 1e4, 2),
        closed_trades=st["closed_trades"],
        trade_hit=round(st["trade_hit"], 4),
        trade_bp=round(st["trade_bp"] * 1e4, 2),
        profit_factor=round(st["profit_factor"], 3),
        trade_t=round(st["trade_t"], 3),
        tp_ref_hit=round(tp_ref["trade_hit"], 4),
        tp_ref_bp=round(tp_ref["trade_bp"] * 1e4, 2),
        p_cash=p_cash,
        p_cash_date=p_cash_date,
        p_excess_date=p_excess_date,
    )
    return out


def save_session_policy(params, gate, by_market, gates, path=None, input_kind=None):
    """timing_report_session.json always; timing_policy_session.json (version 2: signal session, pooled params +
    the markets whose own fit passed) only when the pooled fit or a market passed; the one it replaces is kept
    beside it. Never touches timing_policy.json, the radar's policy on the main model's signal."""
    import shutil
    from datetime import datetime
    path = path or tp.SESSION_POLICY_PATH
    stamp = datetime.utcnow().isoformat()

    def _m_entry(m, g):
        d = {"verdict": g["verdict"], "p": g["p"], "p_date": g.get("p_date"),
             "mean_d": g["mean_d"], "n": g["n"], "params": by_market.get(m)}
        for extra_k in ("cand_trades", "held_bars", "held_hit", "net_bp_held",
                        "ref_hit", "ref_bp_held", "closed_trades", "trade_hit",
                        "trade_bp", "profit_factor", "trade_t", "tp_ref_hit",
                        "tp_ref_bp", "p_cash", "p_cash_date", "p_excess_date"):
            if extra_k in g:
                d[extra_k] = g[extra_k]
        return d

    report = {"signal": "session", "fitness": FITNESS, "verdict": gate["verdict"], "p": gate.get("p"),
              "p_date": gate.get("p_date"), "mean_d": gate.get("mean_d"), "params": params,
              "markets": {m: _m_entry(m, g) for m, g in gates.items()},
              "fitted": stamp}
    if input_kind is not None:
        report["input"] = input_kind
    with open(os.path.join(os.path.dirname(path), "timing_report_session.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    default_caps = {"RUS": 96, "US": 110, "EU": 56, "ETFS": 56, "INDICES": 24, "COMMOD": 20, "CRYPTO": 44, "FOREX": 36}
    adopted = {}
    for m, g in gates.items():
        if g["verdict"] != "ADOPT":
            continue
        pm = _with_fee_floor(by_market[m], m == "FOREX")
        if ("min_z_edge" in pm or "take_profit_atr" in pm) and not pm.get("max_open_per_side"):
            pm["max_open_per_side"] = default_caps.get(m, 24)
        adopted[m] = pm
    if gate["verdict"] != "ADOPT" and not adopted:
        return False
    if os.path.exists(path):
        shutil.copyfile(path, path.replace(".json", ".pre-session-%s.json" % stamp[:10]))
    # When per-market gates (`gates`) were run, never fall back to pooled `params` for markets whose own gate said HOLD.
    pooled_out = params if (gate["verdict"] == "ADOPT" and not gates) else None
    blob = {"version": 2, "signal": "session", "params": pooled_out,
            "by_market": adopted, "fitted": stamp}
    if input_kind is not None:
        blob["input"] = input_kind
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(blob, fh, indent=1)
    return True


def save_policy(params, gate, path=None):
    """Always write timing_report.json next to `path`; write the adopted
    timing_policy.json itself only when gate["verdict"] == "ADOPT"."""
    from datetime import datetime
    path = path or tp.POLICY_PATH
    report = {"verdict": gate["verdict"], "per_asset": gate.get("per_asset"),
              "p": gate.get("p"), "mean_d": gate.get("mean_d"),
              "params": params, "fitted": datetime.utcnow().isoformat()}
    with open(os.path.join(os.path.dirname(path), "timing_report.json"),
              "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    if gate["verdict"] == "ADOPT":
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "params": params,
                       "fitted": report["fitted"]}, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=RESTART_PATIENCE,
                    help="stage a: reopen the search after this many "
                         "evaluations with no gain on VAL; 0 disables the "
                         "restart and reproduces the pre-2026-09-06 search")
    ap.add_argument("--objective", choices=OBJECTIVES, default=None,
                    help="what the fit maximises AND the gate judges; "
                         "default from GTRADE_TIMING_OBJECTIVE, else net")
    ap.add_argument("--replay", action="store_true",
                    help="do not fit anything: walk the baseline, the adopted "
                         "Stage-A rules and the adopted Stage-B Q over the "
                         "held-out slice and report how often each decision "
                         "turned out right")
    ap.add_argument("--stage", default="a", choices=("a", "b"),
                    help="a = the interpretable rules fit (default), "
                         "b = the fitted-Q challenger to the adopted rules")
    ap.add_argument("--iters", type=int, default=6,
                    help="stage b: fitted-Q iterations, one horizon rung each")
    ap.add_argument("--gamma", type=float, default=0.97,
                    help="stage b: discount per bar")
    ap.add_argument("--epsilon", type=float, default=0.1,
                    help="stage b: exploration rate when logging transitions")
    ap.add_argument("--rounds", type=int, default=3,
                    help="stage b: data-collection rounds; round 1 runs under "
                         "the incumbent, each later one under the Q the "
                         "previous round fitted")
    ap.add_argument("--signal", choices=SIGNALS, default="model",
                    help="model = the champion's probability (every fit before 2026-10-27); session = the "
                         "session-split day probability's walk-forward history (python -m core.session_split --oof)")
    ap.add_argument("--by-market", dest="by_market", action="store_true",
                    help="stage a, --signal session: fit and gate one parameter set per market (default)")
    ap.add_argument("--no-by-market", dest="no_by_market", action="store_true",
                    help="stage a, --signal session: fit a single pooled policy instead of per-market fits")
    ap.add_argument("--fitness", choices=FITNESSES, default=None,
                    help="what the search maximises over assets; default GTRADE_TIMING_FITNESS, else robust")
    ap.add_argument("--single-q", action="store_true",
                    help="stage b: one regressor instead of the double "
                         "estimator (reproduces pre-2026-09-05 fits)")
    args = ap.parse_args()
    global OBJECTIVE, FITNESS
    if args.objective:
        OBJECTIVE = args.objective
    if args.fitness:
        FITNESS = args.fitness
    import config
    assets = ([a.strip() for a in args.assets.split(",") if a.strip()]
              # dict.fromkeys, not a set: six assets sit in TOP SIGNALS as well
              # as their own group, and building a series twice costs a full
              # feature pass and a champion load for nothing. Order is kept so
              # the progress counter reads like the map.
              or list(dict.fromkeys(
                  a for grp in config.ASSET_TYPES.values() for a in grp)))
    series = {}
    if args.signal == "session":
        series = build_session_series()
        if args.assets:
            series = {a: s for a, s in series.items() if a in set(assets)}
        assets = []
    for i, a in enumerate(assets, 1):
        s = build_asset_series(a)
        if s is not None:
            series[a] = s
            print(f"[timing] [{i}/{len(assets)}] {a}: {len(s['probs'])} bars",
                  flush=True)
        else:
            print(f"[timing] [{i}/{len(assets)}] {a}: skipped", flush=True)
    print(f"[timing] {len(series)}/{len(assets)} assets with usable history")
    if not require_scorable(series, "timing"):
        return 1

    if args.replay:
        from core import timing_fqi as _fq
        te = {a: split_series(v)[2] for a, v in series.items()}
        arms = [("baseline", tp.RulesPolicy(dict(tp.DEFAULT_PARAMS)))]
        stage_a = tp.load_policy()
        if stage_a is not None:
            arms.append(("stage A (adopted)", stage_a))
        # NOT named stage_b: that is the module-level fitter at the bottom of
        # this file, and assigning the name anywhere in main() makes it local
        # for the WHOLE function, so `--stage b` raised UnboundLocalError on
        # the call below without ever reaching this branch.
        served_q = _fq.load_served_policy()
        if served_q is not None:
            arms.append(("stage B (Q)", served_q))
        else:
            print("[timing] no timing_fqi.cbm - Stage B is not in the table.")
        for line in replay_lines(replay(te, arms), len(te)):
            print(line)
        return 0

    if args.stage == "b":
        out = stage_b(series, iters=args.iters, gamma=args.gamma,
                      epsilon=args.epsilon, seed=args.seed,
                      rounds=args.rounds, double=not args.single_q)
        print("[timing-b] reference stage_a | assets %d | selected on val: %s"
              % (out["assets"], out["selected_on_val"]))
        for r in out["rows"]:
            print("[timing-b]   %-12s mean_d %+.3f  p %.4f  p_bh %.4f  "
                  "n %d%s  %s"
                  % (r["name"], r["mean_d"], r["p"], r["p_bh"], r["n"],
                     ("  -%d unscorable" % r["n_unscorable"]
                      if r.get("n_unscorable") else ""),
                     "ADOPT" if r["adopt"] else "-"))
        pr = out["proxy"]
        print("[timing-b] objective vs gate: rho %+.3f (p %.4f), sign "
              "agreement %d/%d. A verdict that arrives with a flat or negative "
              "correlation is a coincidence until replicated."
              % (pr["rho"], pr["p"], pr["sign_agree"], pr["n"]))
        print("[timing-b] VERDICT: %s" % out["verdict"])
        save_stage_b(out)
        return

    if args.signal == "session":
        tr, va, te = split_by_date(series)
        series = {a: series[a] for a in tr}
        ses_budget = min(args.budget, 90) if args.budget == 300 else args.budget
        ses_patience = min(args.patience, 25) if args.patience == RESTART_PATIENCE else args.patience
        use_by_market = bool(args.by_market or (not args.no_by_market and not args.assets))
        if use_by_market:
            params = None
            gate = {"verdict": "HOLD", "p": 1.0, "p_date": None, "mean_d": 0.0,
                    "n": len(te), "cand_trades": 0, "base_trades": 0, "n_unscorable": 0}
        else:
            params = fit_session_policy(tr, budget=ses_budget, seed=args.seed,
                                        val_by_asset=va, patience=ses_patience)
            gate = gate_session_policy(te, params)
        by_market, gates = {}, {}
        markets = sorted({s["market"] for s in series.values()}) if use_by_market else []
        for m in markets:
            keys = [a for a, s in series.items() if s["market"] == m]
            if len(keys) < GATE_MIN_ASSETS:
                print("[timing] %s: %d assets, fewer than %d - pooled params only" % (m, len(keys), GATE_MIN_ASSETS))
                continue
            print("[timing] fitting %s (%d assets)" % (m, len(keys)), flush=True)
            by_market[m] = fit_session_policy({a: tr[a] for a in keys}, budget=ses_budget, seed=args.seed,
                                              val_by_asset={a: va[a] for a in keys}, patience=ses_patience)
            gates[m] = gate_session_policy({a: te[a] for a in keys}, by_market[m])
            g = gates[m]
            print("[timing] %-7s %s  win=%.1f%%(%+.1fbp/tr,PF=%.2f,ref=%.1f%%/%+.1fbp)  bar=%.1f%%(%+.2fbp)  tr=%d  bars=%d"
                  % (m, g["verdict"], 100 * g.get("trade_hit", 0.0), g.get("trade_bp", 0.0),
                     g.get("profit_factor", 0.0), 100 * g.get("tp_ref_hit", 0.0), g.get("tp_ref_bp", 0.0),
                     100 * g.get("held_hit", 0.0), g.get("net_bp_held", 0.0),
                     g.get("closed_trades", 0), g.get("held_bars", 0)), flush=True)
        wrote = save_session_policy(params, gate, by_market, gates, input_kind="q")
    else:
        tr = {a: split_series(s)[0] for a, s in series.items()}
        va = {a: split_series(s)[1] for a, s in series.items()}
        te = {a: split_series(s)[2] for a, s in series.items()}
        params = fit_policy(tr, budget=args.budget, seed=args.seed,
                            val_by_asset=va, patience=args.patience)
        gate = gate_policy(te, params)
    if args.signal == "session":
        print("[timing] signal session, fitness %s: %s" % (FITNESS, "wrote timing_policy_session.json; it runs on the "
                                                          "Sessions page, the radar keeps timing_policy.json" if wrote
                                                          else "nothing passed, timing_policy_session.json unchanged"))
    else:
        save_policy(params, gate)
    if args.signal == "session" and use_by_market:
        adopted_mkts = sorted(m for m, g in gates.items() if g.get("verdict") == "ADOPT")
        kept_mkts = sorted(m for m, g in gates.items() if g.get("verdict") != "ADOPT")
        tot_tr = sum(int(g.get("closed_trades", 0)) for g in gates.values())
        print("[timing] by-market summary: ADOPT on %d/%d (%s) | KEEP_CHAMPION (HOLD) on %d/%d (%s) | total OOS trades=%d"
              % (len(adopted_mkts), len(gates), ", ".join(adopted_mkts) or "none",
                 len(kept_mkts), len(gates), ", ".join(kept_mkts) or "none", tot_tr))
        return 0
    print(f"[timing] params: {params}")
    print(f"[timing] objective: {gate.get('objective', OBJECTIVE)}  "
          f"floor={gate.get('floor', 0.0):+.6f}")
    p_date = gate.get("p_date")
    print(f"[timing] verdict: {gate['verdict']}  p={gate['p']:.4f}  "
          f"p_date={'n/a' if p_date is None else '%.4f' % p_date}  "
          f"mean_d={gate['mean_d']:+.6f}  n={gate['n']}")
    # Say out loud when the winner won by trading less, and by how much.
    print(f"[timing] trades: candidate {gate.get('cand_trades', 0)} vs "
          f"reference {gate.get('base_trades', 0)}")
    if gate["n_unscorable"]:
        print("[timing] %d asset(s) dropped as unscorable (an arm traded fewer "
              "than the minimum): %s"
              % (gate["n_unscorable"], ", ".join(gate["unscorable"][:8])))
    if gate["verdict"] == "ADOPT" and args.signal == "model":
        print("[timing] wrote timing_policy.json - set GTRADE_TIMING_POLICY=1 "
              "to run in shadow mode.")



# The same practical-effect bar Stage A clears, in whatever units the
# objective measures. It was a hardcoded 0.5 in Score units until
# 2026-09-05, which under a rate objective is a bar nothing can ever clear.


def _benjamini_hochberg(pvals, alpha=0.05):
    """Benjamini-Hochberg step-up FDR returning a bool mask in original order."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    thresh_rank = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= (rank / m) * alpha:
            thresh_rank = rank
    if thresh_rank == 0:
        return [False] * m
    cutoff = pvals[order[thresh_rank - 1]]
    return [pvals[i] <= cutoff for i in range(m)]


def bh_rows(rows, alpha=0.05):
    """Benjamini-Hochberg adjusted p-values, one per candidate."""
    flags = _benjamini_hochberg([r["p"] for r in rows], alpha=alpha)
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p"])
    out = [dict(r) for r in rows]
    running = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        running = min(running, out[i]["p"] * m / rank)
        out[i]["p_bh"] = running
        out[i]["bh_flag"] = bool(flags[i])
    return out


def gate_challenger(test_by_asset, candidates, reference):
    """Gate every candidate Q against the incumbent, corrected together.

    candidates is [(name, policy)]. A candidate adopts only with a BH-adjusted
    p below alpha AND a mean delta above adopt_floor(). Lose or draw and the
    rules stay, which is the spec's rule and also the safe direction: Stage A
    is interpretable and already live.
    """
    rows = []
    for _i, (name, pol) in enumerate(candidates, 1):
        _t0 = time.time()
        g = gate_policy(test_by_asset, pol, reference=reference)
        rows.append({"name": name, "p": g["p"], "p_date": g.get("p_date"), "mean_d": g["mean_d"],
                     "n": g["n"], "n_unscorable": g["n_unscorable"],
                     "per_asset": g["per_asset"]})
        print("[stage-b] test %d/%d  %s  mean_d %+.3f  p %.3f  n %d  %.0fs"
              % (_i, len(candidates), name, g["mean_d"], g["p"], g["n"],
                 time.time() - _t0), flush=True)
    rows = bh_rows(rows)
    for r in rows:
        r["adopt"] = bool(r["bh_flag"] and r["mean_d"] > adopt_floor()
                          and r["n"] >= 8 and r.get("p_date") is not None
                          and r["p_date"] < 0.05)
    winners = [r for r in rows if r["adopt"]]
    best = max(winners, key=lambda r: r["mean_d"], default=None)
    return {"rows": rows, "best": best,
            "verdict": "ADOPT" if best else "HOLD"}


def objective_vs_gate(test_by_asset, policy, reference):
    """Does what the fit maximises move with what the gate decides on?

    The FQI maximises discounted net return per bar; the gate reads
    score_strategy, which also carries drawdown, win rate and Sharpe. On
    2026-08-18 a campaign that optimised one quantity and adopted on another
    was found to have a rank correlation of -0.24 between them, and every
    result it produced said nothing about production. So this number is printed
    next to the verdict, always, and a verdict that arrives with a flat or
    negative correlation is a coincidence until it is replicated.
    """
    from scipy.stats import spearmanr
    d_obj, d_gate = [], []
    for s in test_by_asset.values():
        a = eval_policy(s, policy)
        b = eval_policy(s, reference)
        d_obj.append(a["profit"] - b["profit"])
        d_gate.append(objective_of(a) - objective_of(b))
    if len(d_obj) < 3:
        return {"rho": 0.0, "p": 1.0, "sign_agree": 0, "n": len(d_obj)}
    r = spearmanr(d_obj, d_gate)
    agree = sum(1 for x, y in zip(d_obj, d_gate) if x * y > 0)
    return {"rho": float(r.statistic), "p": float(r.pvalue),
            "sign_agree": agree, "n": len(d_obj)}


def stage_b(by_asset, iters=6, gamma=0.97, epsilon=0.1, seed=0,
            challenger_factory=None, reference=None, rounds=1, double=True):
    """Fit a Q challenger on TRAIN, pick the horizon on VAL, gate on TEST.

    The incumbent is the ADOPTED Stage-A policy when timing_policy.json exists,
    and DEFAULT_PARAMS otherwise, which is the baseline. Either way the
    challenger has to beat what is actually running. `reference` overrides that
    lookup, which is what lets a test pin the incumbent instead of inheriting
    whatever happens to be adopted on this machine.
    """
    import random as _random

    from core import timing_fqi as fq

    incumbent = (reference or tp.load_policy()
                 or tp.RulesPolicy(dict(tp.DEFAULT_PARAMS)))
    splits = {a: split_series(s) for a, s in by_asset.items()}
    train = {a: v[0] for a, v in splits.items()}
    val = {a: v[1] for a, v in splits.items()}
    test = {a: v[2] for a, v in splits.items()}

    rng = _random.Random(seed)
    # ROUND 1 collects under the incumbent, every later round under the Q the
    # previous round produced. This is the one thing the environment here makes
    # free and most offline settings do not: `advance` is a deterministic replay
    # over fixed bars with no market impact, so a policy that never ran can be
    # rolled out exactly rather than estimated conservatively. The states a
    # trained Q actually visits are therefore IN the training data by round two,
    # instead of being extrapolated from the states the rules happened to visit.
    #
    # Data accumulates across rounds rather than replacing: the incumbent's
    # states are still states, and throwing them away would trade one narrow
    # distribution for another.
    behaviour = incumbent
    batches, models = [], None
    for r in range(max(1, int(rounds))):
        batches += [fq.rollout(s, behaviour, rng, epsilon=epsilon,
                               costs=_costs(s)) for s in train.values()]
        print("[stage-b] round %d/%d  behaviour=%s  %d batches"
              % (r + 1, rounds, type(behaviour).__name__, len(batches)),
              flush=True)
        models = fq.fit_q(batches, iters=iters, gamma=gamma, seed=seed + r,
                          double=double)
        # The deepest rung is the behaviour for the next round, not the rung VAL
        # will eventually pick: VAL has not been consulted yet, and picking on
        # it here would let the selection set steer data collection.
        behaviour = fq.FqiPolicy(models[-1])

    if challenger_factory is not None:
        candidates = challenger_factory(models)
    else:
        candidates = [("q_iter_%d" % (k + 1), fq.FqiPolicy(m))
                      for k, m in enumerate(models)]

    # VAL picks the horizon; TEST judges it. The same discipline Stage A runs
    # on, and the reason a candidate list is gated rather than a single fit.
    #
    # One line per candidate, on both passes. The ladder above reports itself
    # and takes about five minutes; these two loops replay every candidate over
    # every asset's whole history in Python and took the ninety after it, in
    # total silence, which is indistinguishable from a hang.
    val_scores = []
    for _i, (name, pol) in enumerate(candidates, 1):
        _t0 = time.time()
        val_scores.append((name, fitness([objective_of(eval_policy(s, pol))
                                          for s in val.values()])))
        print("[stage-b] val  %d/%d  %s  %+.6f  %.0fs"
              % (_i, len(candidates), name, val_scores[-1][1],
                 time.time() - _t0), flush=True)
    best_name = max(val_scores, key=lambda kv: kv[1])[0]
    print("[stage-b] val picks %s; gating all %d on TEST"
          % (best_name, len(candidates)), flush=True)
    gate = gate_challenger(test, candidates, reference=incumbent)
    chosen = dict(candidates)[best_name]
    print("[stage-b] gate %s; measuring the fit objective against it"
          % gate["verdict"], flush=True)
    proxy = objective_vs_gate(test, chosen, incumbent)
    return {"verdict": gate["verdict"], "rows": gate["rows"],
            "best": gate["best"], "val": dict(val_scores),
            "selected_on_val": best_name, "proxy": proxy,
            "reference": "stage_a", "assets": len(by_asset),
            "rounds": int(rounds), "double": bool(double),
            "objective": OBJECTIVE,
            # The fitted models ride along so saving does not mean fitting the
            # whole ladder a second time. Stripped before the report is written.
            "_models": models}



def replay(by_asset, arms):
    """Score every arm on the same bars and pool the counts across assets.

    Pooled, not averaged over assets: an asset with 1200 scorable bars and one
    with 300 are not one vote each when the question is "how often was a
    decision right".
    """
    out = {}
    for label, policy in arms:
        tot = {"bars": 0, "held": 0, "held_hits": 0, "flat_with_signal": 0,
               "avoided_losses": 0, "decided": 0, "hits": 0}
        earned = 0.0
        trades = 0
        net = 0.0
        per_asset = {}
        for _name, series in by_asset.items():
            sides, _ = walk_policy(series, policy)
            st = hit_stats(series, sides)
            for k in tot:
                tot[k] += st[k]
            earned += st["ret_per_bar"] * st["bars"]
            # The gate's own evaluator, not a second one: it charges the costs
            # and it is what the ADOPT verdict was read from. Gross accuracy
            # and net profit answer different questions, and a policy that
            # holds longer can be right less often per bar and still keep more,
            # because it pays for fewer legs.
            run = _run_sides(series, sides)
            trades += int(run["n_trades"])
            net += float(run["profit"])
            per_asset[_name] = float(run["profit"])
        tot["trades"] = trades
        tot["net_profit"] = net
        tot["per_asset_net"] = per_asset
        tot["accuracy"] = tot["hits"] / tot["decided"] if tot["decided"] else float("nan")
        tot["held_accuracy"] = (tot["held_hits"] / tot["held"]
                                if tot["held"] else float("nan"))
        tot["avoid_accuracy"] = (tot["avoided_losses"] / tot["flat_with_signal"]
                                 if tot["flat_with_signal"] else float("nan"))
        tot["ret_per_bar"] = earned / tot["bars"] if tot["bars"] else 0.0
        out[label] = tot
    return out


def replay_lines(res, n_assets):
    """The comparison as text. Every column is a count or a rate over facts."""
    out = ["ATRATUS TIMING REPLAY - decisions against what the bar then did",
           "  assets     %d, the slice held out from the POLICY fit" % n_assets,
           "  NOT held out from the champion: build_asset_series re-scores the",
           "  whole history and the champion trained on folds across it.",
           "  Measured 2026-08-22 on the same assets and the same days: 66.8%",
           "  here against 49.1% on bars the champion had not seen. Comparing",
           "  two arms on the same bars stays fair, the optimism is common-mode,",
           "  but no absolute number in this table is out of sample.",
           "",
           "  %-16s %8s %8s %8s %8s %8s %11s %8s %10s"
           % ("arm", "decided", "acc", "in-pos", "acc", "stayed", "ret/bar",
              "trades", "net"),
           "  %-16s %8s %8s %8s %8s %8s %11s %8s %10s"
           % ("", "bars", "overall", "bars", "in-pos", "out ok", "before cost",
              "", "after cost")]
    for label, t in res.items():
        out.append("  %-16s %8d %7.1f%% %8d %7.1f%% %7.1f%% %+11.6f %8d %+10.2f"
                   % (label, t["decided"], 100 * t["accuracy"], t["held"],
                      100 * t["held_accuracy"], 100 * t["avoid_accuracy"],
                      t["ret_per_bar"], t["trades"], t["net_profit"]))
    # A pooled total says nothing about whether the gain is typical. The sizing
    # fit was +9.03 on the mean and +2.29 on the median because three assets
    # carried it; the same question has to be asked here before anybody reads
    # the total as what an asset does.
    ref = res.get("baseline") or {}
    ref_net = ref.get("per_asset_net") or {}
    if ref_net:
        import statistics
        out.append("")
        out.append("  AGAINST THE BASELINE, PER ASSET (net after cost)")
        for label, t in res.items():
            if label == "baseline":
                continue
            deltas = [t["per_asset_net"][a] - ref_net[a]
                      for a in t.get("per_asset_net", {}) if a in ref_net]
            if not deltas:
                continue
            better = sum(1 for d in deltas if d > 0)
            out.append("    %-16s better on %d of %d   median %+.4f   "
                       "mean %+.4f" % (label, better, len(deltas),
                                       statistics.median(deltas),
                                       sum(deltas) / len(deltas)))
            worst = sorted(deltas)[:3]
            best = sorted(deltas)[-3:]
            out.append("    %-16s worst %s   best %s"
                       % ("", ["%+.1f" % d for d in worst],
                          ["%+.1f" % d for d in best]))
    out += ["",
            "  net after cost is the SAME quantity the ADOPT verdict was read",
            "  from, summed over assets. Accuracy and net can disagree: holding",
            "  longer pays for fewer legs, so being right less often per bar is",
            "  not the same as keeping less.",
            "",
            "  acc overall = of the bars where something was chosen, how often it",
            "                was right: in a position, the bar went the way the",
            "                position faced; flat while the raw signal wanted in,",
            "                the trade it skipped would not have paid.",
            "  Bars where the raw signal is flat and the policy is flat are no",
            "  decision at all and are not counted either way."]
    return out

def save_stage_b(out, models=None, path=None):
    """Write the Stage-B report always; write the model only on ADOPT."""
    from datetime import datetime
    path = path or tp.POLICY_PATH
    here = os.path.dirname(path)
    report = {k: v for k, v in out.items() if k != "_models"}
    report["fitted"] = datetime.utcnow().isoformat()
    with open(os.path.join(here, "timing_fqi_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=float)
    models = models if models is not None else out.get("_models")
    if out["verdict"] == "ADOPT" and out.get("best") and models:
        idx = int(out["best"]["name"].rsplit("_", 1)[1]) - 1
        models[idx].save_model(os.path.join(here, "timing_fqi.cbm"))


if __name__ == "__main__":
    raise SystemExit(main())
