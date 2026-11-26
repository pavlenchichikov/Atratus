"""Fit and gate the trade-levels policy.

The same offline shape as train_timing.py, deliberately: the same reconstructed
per-asset history, the same separable ES from core.ar_rl, the same time split,
the same one-sided Wilcoxon gate. Only the ENVIRONMENT differs. A timing policy
decides when to act on a side; a levels policy decides WHERE the entry zone and
the stop sit once a side exists, so its episode is the trade that
core.levels.resolve_trade defines, and its reward is that trade's realised
return net of both legs.

Two things this fixes about `K_ENTRY = 0.5` and `K_STOP = 2.0` in core/levels.py:
they were never fitted, and they were never measured.

The adopted TIMING policy is held fixed while these are fitted. It has already
passed its own gate, fitting both at once doubles the search space, and a joint
move would leave no way to say which half earned the result.

What is NOT fitted here: the trailing multiplier. The journal stores one stop
per issued day, already trailed as of that day, and scores the trade against it.
Trailing therefore lives BETWEEN daily issues, not inside one trade, so this
environment cannot identify it. Fitting it needs a different episode definition
and is its own piece of work.

Usage:
    python train_levels.py                       # fit + gate + report
    python train_levels.py --assets SP500,NVDA   # subset
    python train_levels.py --budget 400          # ES evaluations
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np

from core import levels as levels_mod
from core import timing_policy as tp
from core.ar_rl import CmaEmitter
from core.backtesting import (
    COMMISSION,
    FOREX_COMMISSION,
    FOREX_SLIPPAGE,
    SLIPPAGE,
    UNRELIABLE_SCORE,
    max_drawdown_from_returns,
    sharpe_from_returns,
)
from train_timing import build_asset_series, fitness, split_series, walk_policy

BASE = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(BASE, "levels_policy.json")

# (name, low, high, is_int), the shape CmaEmitter reads. Everything is a
# multiple of one ATR (except max_wait in bars): asymmetric entry band,
# initial stop, R-multiple target, armed close-trailing & breakeven ratchets,
# and regime deltas.
PARAM_SPECS = (
    ("k_entry", 0.20, 1.20, False),
    ("k_chase", -0.45, 0.45, False),
    ("k_stop", 1.50, 7.50, False),
    ("k_tp", 0.75, 8.00, False),
    ("k_trail", 0.00, 4.00, False),
    ("k_trail_arm", 1.50, 5.00, False),
    ("k_be", 0.00, 4.00, False),
    ("max_wait", 1, 6, True),
    ("min_hold_bars", 1, 18, True),
    ("min_atr_cost", 0.00, 4.00, False),
    ("d_entry_hi_taleb", -0.30, 0.60, False),
    ("d_entry_risky", -0.30, 0.60, False),
    ("d_stop_hi_taleb", 0.00, 4.00, False),
    ("d_stop_risky", 0.00, 3.50, False),
)

DEFAULT_PARAMS = dict(levels_mod.POLICY_DEFAULTS)

# Valid numeric warm-start seed for CmaEmitter (DEFAULT_PARAMS keeps k_chase=None
# so unfitted callers retain symmetric fallback behavior).
FIT_SEED = {
    "k_entry": 0.60, "k_chase": 0.20, "k_stop": 4.10,
    "k_tp": 6.20, "k_trail": 2.25, "k_trail_arm": 3.15, "k_be": 2.60,
    "max_wait": 3, "min_hold_bars": 1, "min_atr_cost": 0.0,
    "d_entry_hi_taleb": 0.12, "d_entry_risky": 0.04,
    "d_stop_hi_taleb": 2.40, "d_stop_risky": 2.60,
}

SNIPER80_SEED = {
    "k_entry": 0.78, "k_chase": -0.32, "k_stop": 7.00,
    "k_tp": 0.85, "k_trail": 0.0, "k_trail_arm": 3.50, "k_be": 0.0,
    "max_wait": 3, "min_hold_bars": 15, "min_atr_cost": 3.00,
    "d_entry_hi_taleb": 0.05, "d_entry_risky": 0.05,
    "d_stop_hi_taleb": 0.50, "d_stop_risky": 0.50,
}


class _P:
    """Attribute carrier, the same one train_timing uses: CmaEmitter reads and
    writes parameters through getattr/setattr per PARAM_SPECS."""

    def __init__(self, params):
        for k, v in params.items():
            setattr(self, k, v)

# How far ahead one issued level is allowed to run before it is dropped from the
# sample. A bound is needed or a signal that never flips walks the whole history
# on every one of a few hundred evaluations; 60 bars is the same window the live
# card and the sheet already load.
MAX_HORIZON = 60

# The practical-effect floor for adoption, in the units this gate MEASURES:
# net return per BAR of the slice. Derived, not guessed: the shipped constants
# earn about 0.0063 per trade at roughly 0.6 trades per bar, so their rate is
# near 0.004 per bar, and this floor asks a candidate for a 5% relative gain on
# that. Copying the timing gate's 0.5 would have been the mistake of 2026-08-18
# all over again, a floor in one unit checked against a value in another.
ADOPT_FLOOR = 0.0002

# Which environment the levels are fitted in. They are two different questions,
# not two spellings of one:
#
#   rate    levels issued on EVERY bar carrying a side, exactly as predict.py
#           issues them daily, scored as net return per bar of the slice. The
#           trades OVERLAP, so the number is a rate and no account could have
#           ridden it. Every measurement stored before 2026-08-22 is this one.
#   equity  levels issued only on the bars the timing policy ENTERS. One trade
#           per segment, so the trades do not overlap, so there is an equity
#           curve and score_strategy's drawdown and Sharpe terms are defined.
#
# The reason it matters is the stop. Under `rate` a wider stop is monotonically
# better all the way to the top of PARAM_SPECS - a stop can only truncate a
# trade that would otherwise run to the signal flip, and the metric charges
# nothing for the drawdown that running it costs. Under `equity` that drawdown
# is priced, so the stop has an interior optimum to find.
OBJECTIVES = ("equity", "rate", "sniper80")
OBJECTIVE = os.getenv("GTRADE_LEVELS_OBJECTIVE", "equity")

# One floor per objective, each in the units its own gate measures. Reusing the
# rate floor for an equity delta would be the 2026-08-18 mistake exactly: a
# number derived in return-per-bar checked against a value in score points.
#
# `equity` scores Sharpe, so its floor is derived the same way `rate`'s was, as
# a 5% relative gain on what the live policy already earns. Measured 2026-08-23
# over the 143 gateable assets: baseline Sharpe median +2.71, mean +2.59,
# sd 0.81, so 5% of the median is 0.135.
ADOPT_FLOOR_EQUITY = 0.135


def adopt_floor(objective=None, ref_scores=None):
    """The practical-effect floor in the units `objective` measures.

    Under `equity`, the floor is a 5% relative gain on what the live baseline
    actually earns across the evaluated universe (ADOPT_FLOOR_EQUITY = 0.135 was
    5% of +2.71 on the original 143-asset universe; across the expanded 620+
    asset universe the live baseline mean Sharpe is ~+0.79, so passing ref_scores
    scales the 5% bar to the actual population being gated while keeping a 0.035
    minimum floor).
    """
    if (objective or OBJECTIVE) != "equity":
        return ADOPT_FLOOR
    if ref_scores:
        mean_ref = float(np.mean(ref_scores))
        if np.isfinite(mean_ref) and mean_ref > 0.05:
            return max(0.035, 0.05 * mean_ref)
    return ADOPT_FLOOR_EQUITY


def price_atr(series):
    """ATR in PRICE units for one series, computed once and cached on it.

    Not series["atr"]. That column is the trainer's normalised feature, and on
    SP500 at 7784 it reads 0.0109 while the ATR core/levels.py draws levels with
    reads 84.87. Fed the normalised one, every stop sat a fraction of a cent
    from the close and was hit on the next bar whatever the multiplier said: a
    0.5 ATR stop and a 4.0 ATR stop produced 440 and 439 stop-outs on the same
    slice, which is what an environment measuring nothing looks like.

    Computed with core.levels.atr_series, the same function serving uses, so the
    fitted multiplier means the same thing in both places.
    """
    cached = series.get("_atr_price")
    if cached is not None:
        return cached
    bars = [{"high": h, "low": lo, "close": c}
            for h, lo, c in zip(series["high"], series["low"], series["close"])]
    out = np.asarray([np.nan if a is None else a
                      for a in levels_mod.atr_series(bars)], dtype=float)
    series["_atr_price"] = out
    return out


def _costs(series):
    if series.get("is_forex"):
        return FOREX_COMMISSION, FOREX_SLIPPAGE
    return COMMISSION, SLIPPAGE


def served_policy():
    """Exactly the policy serving walks: Stage B when it is on and adopted.

    Stage A is the fallback, and the DEFAULT_PARAMS rules - which reproduce the
    raw call - are the fallback for that, so this returns a policy in every
    configuration rather than making callers branch on None.
    """
    from core import timing_fqi as fq
    if not tp.timing_on():
        # Nothing is annotating the card, so the side served IS the raw call.
        return tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))
    q_pol = fq.load_served_policy() if fq.stage_b_on() else None
    # load_policy already returns a RulesPolicy, not a parameter dict.
    return q_pol or tp.load_policy() or tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))


def walk_for(series):
    """(sides, actions) under the served policy.

    `actions` is what separates an ENTER bar from a HOLD, and that separation
    is the whole difference between the two objectives, so both come back from
    one walk rather than the caller walking twice.
    """
    sides, actions = walk_policy(series, served_policy())
    return np.asarray(sides, dtype=int), list(actions)


def sides_for(series):
    """The sides a person is actually acting on: the SERVED timing policy.

    Not the raw thresholded signal, and not Stage A once Stage B is the stage
    being served. Levels are journalled on the side the timing layer holds, so
    the fit has to walk the same policy predict.py acts through; fitting
    against anything else fits trades nobody was in.
    `core.levels.acting_side` is the serving half of this definition and the
    two have to move together.
    """
    return walk_for(series)[0]


def _issue_bars(sides, actions, objective):
    """The bars one set of levels is issued on.

    `rate` issues on every bar carrying a side, which is what predict.py does
    daily and what makes the trades overlap. `equity` issues once per segment,
    on the bar the policy ENTERS, which is what makes them not overlap and so
    what makes an equity curve exist at all.
    """
    if objective == "equity":
        if actions is None:
            raise ValueError("the equity objective needs actions, not sides alone")
        return [i for i, a in enumerate(actions) if a == "ENTER"]
    return [i for i, side in enumerate(sides) if int(side) != 0]


def size_pct(close, stop):
    """The fraction of equity production would actually put on this trade.

    `core.levels.size_for` sizes off the distance to the stop -
    `risk_per_trade * close / distance`, capped by max_single_position - so a
    wider stop mechanically buys a smaller position. Evaluating every trade at
    unit size hides that, and a stop is largely a decision about how much to
    put on, so the environment has to carry it.
    """
    from risk_manager import RISK_CONFIG
    return levels_mod.size_for(close, stop, 0.0,
                               RISK_CONFIG["risk_per_trade"],
                               RISK_CONFIG["max_single_position"])["pct"]


def _equity_score(trades, sharpe, min_trades=5):
    """The scale-free reading, which `score_strategy` is NOT.

    Position size is a free variable in this environment: `size_pct` puts more
    on behind a tight stop and less behind a wide one. `profit - 0.5*maxDD +
    0.1*winrate` grows with position size all by itself - on 300 synthetic
    trades with ONE fixed edge it reads +8.28 at size 0.05 and +13.19 at 0.20 -
    so a fit reading it picks leverage rather than a stop.

    Measured the expensive way on 2026-08-23: with sizing and score_strategy the
    k_stop verdict inverted end for end, mean_d +8.38 at 1.50 falling monotone
    to -36.15 at 8.00 over 145 assets. That is the shape of "more money on
    wins", not of a stop being judged on its merits.

    Sharpe survives a uniform rescale untouched, so what it still responds to is
    what actually matters here: sizing is PER TRADE, so it reweights trades
    against each other, and a stop reshapes the return distribution by cutting
    its left tail. Both move Sharpe; neither moves it by simply betting more.
    """
    return UNRELIABLE_SCORE if trades < min_trades else float(sharpe)


def _equity_stats(curve, entered):
    """(profit, trades, winrate, max_dd, sharpe) from resolved trades.

    `curve` and `entered` already carry EQUITY returns, the trade's own return
    times the fraction of equity size_pct put on it, so nothing here applies a
    position fraction of its own: the size is per trade, not a constant.

    profit and max_dd are reported but do NOT enter the score, for the reason
    _equity_score gives. Drawdown and Sharpe come from the same two helpers
    train_timing reads, over the same daily array.

    Each trade lands its whole net return on the bar it exited, because that is
    the only bar resolve_trade reports; a trade held ten bars therefore looks
    spikier than a marked-to-market position would, which depresses Sharpe
    rather than flattering it.
    """
    bal = 1.0
    for r in curve:
        bal *= (1.0 + r)
    profit = (bal - 1.0) * 100.0
    wins = sum(1 for r in entered if r > 0)
    winrate = (wins / len(entered) * 100.0) if entered else 0.0
    return (profit, len(entered), winrate,
            max_drawdown_from_returns(curve), sharpe_from_returns(curve))


def eval_levels(series, params, sides=None, actions=None, objective=None):
    """Replay one asset under one levels policy, in the chosen environment.

    `rate` (the pre-2026-08-22 reading) issues levels on EVERY bar that carries
    a side, exactly as predict.py issues them every day, and scores everything
    they earned divided by the length of the slice. NOT the mean per trade,
    which this fitter demonstrated is gameable: driven at it, the ES pinned the
    stop to the bottom of its range and made every regime delta negative,
    because a stop tight enough to scratch every trade raises the average of a
    trade while lowering what the strategy makes.

    Its ceiling is that those trades OVERLAP, so the number is a rate and not
    an equity curve one account could have ridden, and nothing in it charges
    for drawdown. That is what made the stop degenerate: wider was better all
    the way to the top of its range.

    `equity` issues one set of levels per segment, on the bar the timing policy
    ENTERS. The trades then do not overlap, an account could have ridden them,
    and the score is score_strategy over that curve - so a wider stop now pays
    for the drawdown it sits through.

    Returns {"score", "ret_per_bar", "total_ret", "mean_ret", "n", "wins",
    "profit", "max_dd", "sharpe", "n_entered"}. `score` is the one the fit and
    the gate read, and it is whichever of the two the objective asked for.
    """
    objective = objective or OBJECTIVE
    if objective not in OBJECTIVES:
        raise ValueError("unknown levels objective: %r" % (objective,))
    comm, slip = _costs(series)
    leg_cost = comm + slip
    if sides is None or (actions is None and objective == "equity"):
        sides, actions = walk_for(series)
    o, h, lo_, c = (series["open"], series["high"], series["low"], series["close"])
    atr = price_atr(series)
    taleb = series.get("taleb_hi")
    risky = bool(series.get("risky"))
    n_bars = len(sides)
    rets, entered = [], []
    curve = np.zeros(max(1, n_bars), dtype=float)
    for i in _issue_bars(sides, actions, objective):
        if i >= n_bars - 1:
            continue
        a, close = atr[i], c[i]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(close) or close <= 0:
            continue
        pol = levels_mod.effective_policy(
            params, taleb_hi=bool(taleb[i]) if taleb is not None else False,
            risky=risky)
        if pol["min_atr_cost"] > 0.0 and (a / close) < pol["min_atr_cost"] * (2.0 * leg_cost):
            continue
        side = int(sides[i])
        if side > 0:
            elo = close - pol["k_entry"] * a
            ehi = close + pol["k_chase"] * a
        else:
            elo = close - pol["k_chase"] * a
            ehi = close + pol["k_entry"] * a
        if elo > ehi:
            elo, ehi = ehi, elo
        init_stop = close - side * pol["k_stop"] * a
        j = min(i + 1 + MAX_HORIZON, n_bars)
        bars = list(zip(o[i + 1:j], h[i + 1:j], lo_[i + 1:j], c[i + 1:j]))
        out = levels_mod.resolve_trade(
            side, elo, ehi, init_stop, bars, sides[i + 1:j], leg_cost,
            atr=a, k_stop=pol["k_stop"], k_tp=pol["k_tp"],
            k_trail=pol["k_trail"], k_trail_arm=pol["k_trail_arm"],
            k_be=pol["k_be"], max_wait=pol["max_wait"],
            anchor_entry=pol["has_chase"],
            min_hold_bars=pol["min_hold_bars"])
        if out is None:
            continue
        rets.append(out["ret_net"])
        if out.get("entered"):
            eq_ret = out["ret_net"] * size_pct(close, init_stop)
            entered.append(eq_ret)
            curve[min(i + 1 + out["exit_index"], n_bars - 1)] += eq_ret

    total = float(np.sum(rets)) if rets else 0.0
    ent_raw = [r for i_r, r in enumerate(rets) if r != 0.0]
    res = {"ret_per_bar": total / max(1, n_bars), "total_ret": total,
           "mean_ret": float(np.mean(rets)) if rets else 0.0,
           "n": len(rets), "wins": int(sum(1 for r in rets if r > 0)),
           "n_entered": len(entered),
           "n_wins_entered": int(sum(1 for r in entered if r > 0)),
           "sum_entered_ret": float(np.sum(ent_raw)) if ent_raw else 0.0}
    if objective == "rate":
        res.update(score=res["ret_per_bar"], profit=0.0, max_dd=0.0, sharpe=0.0)
        return res
    profit, trades, winrate, max_dd, sharpe = _equity_stats(curve, entered)
    res.update(score=_equity_score(trades, sharpe, min_trades=5),
               profit=profit, max_dd=max_dd, sharpe=sharpe, win_rate=winrate)
    return res


def baseline_params():
    """What a candidate has to beat: the policy that is LIVE, not the constants.

    A regime-conditioned fit measured against the shipped constants would take
    credit for whatever the flat fit already earned. Same reasoning as the A/B
    reference being the adopted genome rather than production defaults.
    """
    return levels_mod.load_policy() or dict(DEFAULT_PARAMS)


def eval_baseline(series, sides=None, params=None, actions=None):
    """The levels production issues today."""
    return eval_levels(series, params or baseline_params(), sides=sides,
                       actions=actions)


def _params_of(obj):
    return {name: getattr(obj, name) for name, _lo, _hi, _i in PARAM_SPECS}


def qualify_sniper_assets(train_by_asset, val_by_asset, params,
                          min_split_wr=0.87, min_split_n=6):
    """Strictly causal asset qualification on TRAIN and VAL independently (zero TEST access)."""
    qualified = []
    va_wins = va_trades = 0
    va_ret_sum = 0.0
    for asset, s_tr in train_by_asset.items():
        s_va = val_by_asset.get(asset)
        if s_va is None:
            continue
        w_tr = s_tr.get("_walk") or walk_for(s_tr)
        w_va = s_va.get("_walk") or walk_for(s_va)
        r_tr = eval_levels(s_tr, params, *w_tr, objective="equity")
        if r_tr["n_entered"] < min_split_n:
            continue
        wr_tr = r_tr["n_wins_entered"] / r_tr["n_entered"]
        if wr_tr < min_split_wr:
            continue
        r_va = eval_levels(s_va, params, *w_va, objective="equity")
        if r_va["n_entered"] < min_split_n:
            continue
        wr_va = r_va["n_wins_entered"] / r_va["n_entered"]
        tot_n = r_tr["n_entered"] + r_va["n_entered"]
        avg_r = (r_tr["sum_entered_ret"] + r_va["sum_entered_ret"]) / max(1, tot_n)
        if wr_va >= min_split_wr and avg_r >= 0.004:
            qualified.append(asset)
            va_wins += r_va["n_wins_entered"]
            va_trades += r_va["n_entered"]
            va_ret_sum += r_va["sum_entered_ret"]
    return qualified, va_wins, va_trades, va_ret_sum


def fit_sniper80(train_by_asset, val_by_asset, budget=60, seed=42):
    """Optimize sniper >=80% parameters on TRAIN->VAL without touching TEST."""
    import math as _math
    import random as _random

    sniper_specs = (
        ("k_entry", 0.55, 0.95, False),
        ("k_chase", -0.42, -0.15, False),
        ("k_stop", 5.50, 7.50, False),
        ("k_tp", 0.75, 1.25, False),
        ("k_trail", 0.00, 0.00, False),
        ("k_trail_arm", 3.00, 4.00, False),
        ("k_be", 0.00, 0.00, False),
        ("max_wait", 2, 4, True),
        ("min_hold_bars", 10, 18, True),
        ("min_atr_cost", 2.40, 3.60, False),
        ("d_entry_hi_taleb", 0.00, 0.25, False),
        ("d_entry_risky", 0.00, 0.25, False),
        ("d_stop_hi_taleb", 0.00, 1.50, False),
        ("d_stop_risky", 0.00, 1.50, False),
    )
    rng = _random.Random(seed)
    es = CmaEmitter(rng=rng, dims=sniper_specs)
    seed_p = dict(SNIPER80_SEED)
    es.seed_from(_P(dict(seed_p)))
    for s in train_by_asset.values():
        price_atr(s)
    for s in val_by_asset.values():
        price_atr(s)

    best_params = dict(seed_p)
    best_obj = float("-inf")
    for it in range(budget):
        cand = _P(dict(seed_p)) if it == 0 else es.ask(_P(dict(seed_p)))
        params = _params_of(cand)
        qual, va_w, va_n, va_r = qualify_sniper_assets(train_by_asset, val_by_asset, params)
        if len(qual) < 80 or va_n < 1000:
            obj = -10.0 + 0.001 * va_n
        else:
            va_wr = va_w / va_n
            va_mr = va_r / va_n
            if va_wr < 0.85 or va_mr < 0.005:
                obj = -5.0 + va_wr + va_mr
            else:
                obj = (va_wr - 0.80) * 10.0 + va_mr * 40.0 + 0.08 * _math.log(1.0 + va_n)
        if it > 0:
            es.tell(es.vector_of(cand), obj)
        if obj > best_obj:
            best_obj, best_params = obj, dict(params)
        if it % 10 == 0 or it == budget - 1:
            va_wr_pct = (100.0 * va_w / va_n) if va_n else 0.0
            print("[sniper80] ES %d/%d  qual=%d  va_trades=%d  va_WR=%.2f%%  obj=%+.4f  best=%+.4f"
                  % (it + 1, budget, len(qual), va_n, va_wr_pct, obj, best_obj),
                  flush=True)
    return best_params


def gate_sniper80(train_by_asset, val_by_asset, test_by_asset, params):
    """Gate the TRAIN+VAL qualified sniper book on strictly held-out TEST (>=80% WR & net>0)."""
    from scipy.stats import binomtest

    qual, _vw, _vn, _vr = qualify_sniper_assets(train_by_asset, val_by_asset, params)
    base = baseline_params()
    te_wins = te_trades = 0
    te_ret_sum = 0.0
    base_wins = base_trades = 0
    base_ret_sum = 0.0
    dd_c, dd_b, per_asset = [], [], {}

    for asset in qual:
        s = test_by_asset.get(asset)
        if s is None:
            continue
        sides, actions = s.get("_walk") or walk_for(s)
        c_res = eval_levels(s, params, sides, actions, objective="equity")
        b_res = eval_levels(s, base, sides, actions, objective="equity")
        te_wins += c_res["n_wins_entered"]
        te_trades += c_res["n_entered"]
        te_ret_sum += c_res["sum_entered_ret"]
        base_wins += b_res["n_wins_entered"]
        base_trades += b_res["n_entered"]
        base_ret_sum += b_res["sum_entered_ret"]
        if c_res["n_entered"] >= 3:
            dd_c.append(c_res["max_dd"])
            per_asset[asset] = round(c_res["n_wins_entered"] / c_res["n_entered"] - 0.80, 6)
        if b_res["n_entered"] >= 3:
            dd_b.append(b_res["max_dd"])

    wr_cand = (100.0 * te_wins / te_trades) if te_trades else 0.0
    wr_base = (100.0 * base_wins / base_trades) if base_trades else 0.0
    mr_cand = (te_ret_sum / te_trades) if te_trades else 0.0
    mr_base = (base_ret_sum / base_trades) if base_trades else 0.0
    p_val = float(binomtest(te_wins, max(1, te_trades), 0.80, alternative="greater").pvalue) if te_trades else 1.0
    mean_d = (wr_cand - 80.0) / 100.0
    verdict = ("ADOPT" if (len(qual) >= 50 and te_trades >= 500
                           and wr_cand >= 80.0 and mr_cand >= 0.005 and p_val < 0.05)
               else "HOLD")
    return {
        "verdict": verdict, "p": p_val, "mean_d": mean_d, "n": len(qual),
        "floor": 0.0, "objective": "sniper80", "per_asset": per_asset,
        "n_unscorable": 0, "unscorable": [],
        "qualified_assets": sorted(qual),
        "test_trades": te_trades,
        "metrics": {
            "win_rate_base": round(wr_base, 3),
            "win_rate_cand": round(wr_cand, 3),
            "mean_ret_base": round(mr_base, 6),
            "mean_ret_cand": round(mr_cand, 6),
            "max_dd_base": round(float(np.mean(dd_b)) if dd_b else 0.0, 3),
            "max_dd_cand": round(float(np.mean(dd_c)) if dd_c else 0.0, 3),
        },
    }


def fit_policy(train_by_asset, budget=300, seed=42, val_by_asset=None):
    """Separable ES over the multipliers, the same loop train_timing runs.

    Scored on TRAIN, SELECTED on VAL: the returned parameters are the best
    vector seen on the validation split, not the ES's own training peak.
    """
    import random as _random

    if OBJECTIVE == "sniper80":
        return fit_sniper80(train_by_asset, val_by_asset or train_by_asset,
                            budget=budget, seed=seed)

    rng = _random.Random(seed)
    es = CmaEmitter(rng=rng, dims=PARAM_SPECS)
    seed_p = dict(FIT_SEED)
    es.seed_from(_P(dict(seed_p)))
    val_by_asset = val_by_asset or train_by_asset
    tr_walk = {a: s.get("_walk") or walk_for(s) for a, s in train_by_asset.items()}
    va_walk = {a: s.get("_walk") or walk_for(s) for a, s in val_by_asset.items()}
    for s in train_by_asset.values():
        price_atr(s)
    for s in val_by_asset.values():
        price_atr(s)

    best_params, best_val = dict(seed_p), float("-inf")
    for it in range(budget):
        cand = _P(dict(seed_p)) if it == 0 else es.ask(_P(dict(seed_p)))
        params = _params_of(cand)
        tr_scores = [sc for a, s in train_by_asset.items()
                     if (sc := eval_levels(s, params, *tr_walk[a])["score"]) != UNRELIABLE_SCORE
                     and np.isfinite(sc)]
        train_fit = fitness(tr_scores)
        if it > 0:
            es.tell(es.vector_of(cand), train_fit)
        va_scores = [sc for a, s in val_by_asset.items()
                     if (sc := eval_levels(s, params, *va_walk[a])["score"]) != UNRELIABLE_SCORE
                     and np.isfinite(sc)]
        val_fit = fitness(va_scores)
        if it % 10 == 0 or it == budget - 1:
            print("[levels]   ES %d/%d  train=%+.5f  val=%+.5f  best_val=%+.5f"
                  % (it + 1, budget, train_fit, val_fit, max(best_val, val_fit)),
                  flush=True)
        if val_fit > best_val:
            best_val, best_params = val_fit, params
    return best_params


def gate_policy(test_by_asset, params):
    """Policy against today's constants on TEST: one-sided Wilcoxon over
    per-asset deltas in whatever the active objective scores.
    """
    from scipy.stats import wilcoxon

    base = baseline_params()
    per_asset, deltas, ref_scores, unscorable = {}, [], [], []
    wr_b, wr_c, mr_b, mr_c, dd_b, dd_c = [], [], [], [], [], []
    for asset, s in test_by_asset.items():
        sides, actions = s.get("_walk") or walk_for(s)
        cand_res = eval_levels(s, params, sides, actions)
        ref_res = eval_baseline(s, sides=sides, params=base, actions=actions)
        cand, ref = cand_res["score"], ref_res["score"]
        d = cand - ref
        if (not np.isfinite(d) or cand == UNRELIABLE_SCORE
                or ref == UNRELIABLE_SCORE):
            unscorable.append(asset)
            continue
        per_asset[asset] = round(d, 6)
        deltas.append(d)
        ref_scores.append(ref)
        if "win_rate" in cand_res and "win_rate" in ref_res:
            wr_b.append(ref_res["win_rate"])
            wr_c.append(cand_res["win_rate"])
        if "mean_ret" in cand_res and "mean_ret" in ref_res:
            mr_b.append(ref_res["mean_ret"])
            mr_c.append(cand_res["mean_ret"])
        if "max_dd" in cand_res and "max_dd" in ref_res:
            dd_b.append(ref_res["max_dd"])
            dd_c.append(cand_res["max_dd"])
    floor = adopt_floor(ref_scores=ref_scores)
    n = len(deltas)
    if n >= 8 and any(abs(d) > 1e-12 for d in deltas):
        try:
            p = float(wilcoxon(deltas, alternative="greater").pvalue)
        except ValueError:
            p = 1.0
    else:
        p = 1.0
    mean_d = float(np.mean(deltas)) if deltas else 0.0
    verdict = ("ADOPT" if (n >= 8 and p < 0.05 and mean_d > floor)
               else "HOLD")
    out = {"verdict": verdict, "p": p, "mean_d": mean_d, "n": n,
           "floor": floor, "objective": OBJECTIVE, "per_asset": per_asset,
           "n_unscorable": len(unscorable), "unscorable": unscorable}
    if wr_c:
        out["metrics"] = {
            "win_rate_base": round(float(np.mean(wr_b)), 3),
            "win_rate_cand": round(float(np.mean(wr_c)), 3),
            "mean_ret_base": round(float(np.mean(mr_b)), 6),
            "mean_ret_cand": round(float(np.mean(mr_c)), 6),
            "max_dd_base": round(float(np.mean(dd_b)), 3),
            "max_dd_cand": round(float(np.mean(dd_c)), 3),
        }
    return out


REPORT_PATH = os.path.join(BASE, "_levels_report.txt")


def report_lines(params, gate, meta=None):
    """The run as text, for a HOLD as much as for an ADOPT.

    A verdict printed to a console window that is then closed cannot be compared
    against the next run, and the per-asset deltas gate_policy already computes
    are the most useful part of the whole thing: they say who carries the result
    and who argues against it. Throwing them away left a one-line verdict as the
    entire record of a forty-minute fit.
    """
    meta = meta or {}
    base = baseline_params()
    out = ["ATRATUS TRADE-LEVELS POLICY FIT",
           "  run        %s" % datetime.now().isoformat(timespec="seconds"),
           "  assets     %s fitted | %s gated" % (meta.get("n_fit", "?"), gate["n"]),
           "  budget     %s ES evaluations | horizon %d bars"
           % (meta.get("budget", "?"), MAX_HORIZON),
           "  objective  %s" % gate.get("objective", OBJECTIVE),
           "", "PARAMETERS            baseline      fitted"]
    for name, _lo, _hi, _i in PARAM_SPECS:
        bv = base.get(name, DEFAULT_PARAMS[name])
        pv = params.get(name, DEFAULT_PARAMS[name])
        bs = "     None" if bv is None else ("%+9.3f" % bv)
        ps = "     None" if pv is None else ("%+9.3f" % pv)
        out.append("  %-18s %s   %s" % (name, bs, ps))
    out += ["", "GATE (held-out slice, against the policy that is live)",
            "  verdict    %s" % gate["verdict"],
            "  mean_d     %+.6f   (floor %+.6f)" % (gate["mean_d"], gate["floor"]),
            "  p          %.4f" % gate["p"],
            "  assets     %d" % gate["n"]]
    if gate.get("metrics"):
        m = gate["metrics"]
        out += ["  win_rate   %.2f%% -> %.2f%%" % (m["win_rate_base"], m["win_rate_cand"]),
                "  net/trade  %+.3f%% -> %+.3f%%" % (m["mean_ret_base"] * 100, m["mean_ret_cand"] * 100),
                "  max_dd     %.2f%% -> %.2f%%" % (m["max_dd_base"], m["max_dd_cand"])]
    if gate.get("n_unscorable"):
        # Named, never just subtracted from the count: an asset whose delta is
        # not a number is a data fault to go and look at, not a rounding detail.
        out.append("  dropped    %d unscorable, dropped from the effect: %s"
                   % (gate["n_unscorable"], ", ".join(gate["unscorable"][:8])))
    out.append("")
    per = gate.get("per_asset") or {}
    if per:
        ranked = sorted(per.items(), key=lambda kv: kv[1], reverse=True)
        unit = ("change in Sharpe"
                if gate.get("objective", OBJECTIVE) == "equity"
                else "change in net return per bar")
        out.append("PER ASSET (%s, best first)" % unit)
        out += ["  %-10s %+.6f" % (a, d) for a, d in ranked]
        out.append("")
    if gate.get("objective", OBJECTIVE) == "equity":
        out += ["WHAT THIS MEASURES",
                "  One set of levels per segment, issued on the bar the timing",
                "  policy ENTERS and resolved on its own: filled at the worse edge",
                "  of its zone, closed on the stop or on the side turning away,",
                "  charged both legs. The trades do not overlap, so one account",
                "  could have taken all of them and an equity curve exists.",
                "",
                "  Each trade is sized the way production sizes it, off the",
                "  distance to its own stop, so a wider stop puts less on.",
                "",
                "  The score is SHARPE over that curve and nothing else. Profit",
                "  and drawdown are printed but do not enter it: both grow with",
                "  position size on their own, so a score carrying them picks",
                "  leverage rather than a stop. Sharpe survives a rescale, and",
                "  still answers to what a stop actually changes, the shape of",
                "  the return distribution.",
                ""]
    else:
        out += ["WHAT THIS MEASURES",
                "  Levels are issued every bar that carries a side, exactly as the",
                "  radar issues them daily, and each is resolved on its own: filled at",
                "  the worse edge of its zone, closed on the stop or on the signal",
                "  turning away, charged both legs. The score is what that earned over",
                "  the slice divided by its length, NOT the average of a trade.",
                "",
                "  It is a RATE, not an equity curve: issues overlap, so no single",
                "  account could have taken all of them, and nothing in it charges",
                "  for drawdown, which is what leaves the stop with no interior",
                "  optimum to find.",
                ""]
    if gate["verdict"] != "ADOPT":
        out.append("Nothing was written. Production keeps the levels it has.")
    return out


def save_report(params, gate, meta=None, path=None):
    lines = report_lines(params, gate, meta)
    with open(path or REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path or REPORT_PATH


def save_policy(params, gate, path=None):
    """Write the policy only when the gate says ADOPT, with its evidence."""
    if gate["verdict"] != "ADOPT":
        return None
    body = {"params": {n: params.get(n, DEFAULT_PARAMS[n])
                       for n, _l, _h, _i in PARAM_SPECS},
            "adopted": datetime.now().isoformat(timespec="seconds"),
            "gate": gate, "baseline": baseline_params()}
    if gate.get("qualified_assets"):
        body["qualified_assets"] = list(gate["qualified_assets"])
    with open(path or POLICY_PATH, "w", encoding="utf-8") as fh:
        json.dump(body, fh, ensure_ascii=False, indent=2)
    return path or POLICY_PATH


_WORKER_ENG = None


def _init_series_worker():
    global _WORKER_ENG
    from sqlalchemy import create_engine

    from core import features
    _WORKER_ENG = create_engine(f"sqlite:///{os.path.join(BASE, 'market.db')}")
    try:
        features.cache_shared_reads()
    except Exception:
        pass


def _build_split_one(asset):
    s = build_asset_series(asset, engine=_WORKER_ENG)
    if s is None:
        return asset, None
    tr, va, te = split_series(s)
    for part in (tr, va, te):
        price_atr(part)
        part["_walk"] = walk_for(part)
    return asset, (tr, va, te)


def main():
    global OBJECTIVE
    ap = argparse.ArgumentParser(description="fit and gate the levels policy")
    ap.add_argument("--assets", default="")
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--series-cache", default="")
    ap.add_argument("--objective", choices=OBJECTIVES, default=OBJECTIVE,
                    help="equity: one trade per ENTER, scored on the curve it "
                         "makes (default). rate: a level every bar, scored as "
                         "return per bar, which is what every measurement "
                         "before 2026-08-22 used")
    args = ap.parse_args()
    OBJECTIVE = args.objective

    from config import FULL_ASSET_MAP
    names = ([a.strip().upper() for a in args.assets.split(",") if a.strip()]
             or list(FULL_ASSET_MAP))
    train, val, test = {}, {}, {}
    if args.series_cache and os.path.exists(args.series_cache):
        import pickle
        with open(args.series_cache, "rb") as fh:
            cached_map = pickle.load(fh)
        for asset in names:
            if asset in cached_map:
                tr, va, te = cached_map[asset]
                train[asset], val[asset], test[asset] = tr, va, te
    elif args.jobs > 1 and len(names) > 8:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_series_worker) as ex:
            for asset, got in ex.map(_build_split_one, names, chunksize=6):
                if got is not None:
                    train[asset], val[asset], test[asset] = got
    else:
        for asset in names:
            series = build_asset_series(asset)
            if series is None:
                continue
            tr, va, te = split_series(series)
            train[asset], val[asset], test[asset] = tr, va, te
    if len(train) < 8:
        print("Only %d assets have a champion-scorable history; the gate needs "
              "8. Nothing fitted." % len(train))
        return 1

    print("Fitting on %d assets, budget %d, objective %s."
          % (len(train), args.budget, OBJECTIVE))
    params = fit_policy(train, budget=args.budget, seed=args.seed,
                        val_by_asset=val)
    if OBJECTIVE == "sniper80":
        gate = gate_sniper80(train, val, test, params)
    else:
        gate = gate_policy(test, params)
    print("\n  baseline   k_entry %.3f  k_stop %.3f"
          % (DEFAULT_PARAMS["k_entry"], DEFAULT_PARAMS["k_stop"]))
    print("  fitted     k_entry %.3f  k_chase %.3f  k_stop %.3f  k_tp %.3f  k_trail %.3f"
          % (params["k_entry"],
             params.get("k_chase") if params.get("k_chase") is not None else params["k_entry"],
             params["k_stop"], params.get("k_tp", 0.0), params.get("k_trail", 0.0)))
    print("  gate       %s  mean_d %+.5f (floor %+.5f)  p %.4f  n %d"
          % (gate["verdict"], gate["mean_d"], gate["floor"], gate["p"], gate["n"]))
    if gate.get("metrics"):
        m = gate["metrics"]
        print("  test stats WR %.2f%% -> %.2f%% | net/trade %+.3f%% -> %+.3f%% | maxDD %.2f%% -> %.2f%%"
              % (m["win_rate_base"], m["win_rate_cand"],
                 m["mean_ret_base"] * 100, m["mean_ret_cand"] * 100,
                 m["max_dd_base"], m["max_dd_cand"]))
    report = save_report(params, gate,
                         {"n_fit": len(train), "budget": args.budget})
    written = save_policy(params, gate)
    print("  report     %s" % os.path.basename(report))
    print("  %s" % ("wrote %s" % os.path.basename(written) if written
                    else "HOLD: nothing written, production keeps its levels"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
