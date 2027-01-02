"""Session split: the trees + nets assembly on the overnight / intraday split of the daily move.

The daily move is split into the overnight gap (open over the previous close) and the session (close over
the open). For each market (RUS, EU, US) and each part, LightGBM + ExtraTrees (on cross-sectional ranks of
the split's past: 1/5/20/60-day overnight and intraday moves against the market, 5/21-day and 12-1 month
returns, volatility, liquidity, distance to the 52-week high, market state) and Transformer x 2 + GRU x 2
(on 20-day windows of overnight, intraday and full moves against the market, the market move, the size of
the move and liquidity) predict whether a name beats the day's median name. Assembly probability =
(mean of the trees + mean of the nets) / 2, ranked inside the market each day.

The trees also read (v2, 2026-10-25, each group kept only where it raised the daily IC on both 2016-2021 and
2022-2026): the day's range (close and open location in the high-low bar, shadows, range vs its 20-day mean)
on RUS and EU; 120 / 250-day overnight and intraday drift on RUS and EU overnight; turnover surprise on RUS
overnight; on COMMOD overnight (2026-10-26) range + skew / extreme days / overnight autocorrelation + 2-3 day lags +
turnover (top 10% BUY 62.8% vs 56.9% before, SELL 63.2% vs 58.9%, 2022-2026, every day scored); and on RUS the MOEX hourly bars of intraday.db (last hour, last 3 hours, first hour, close vs the
day's and the main session's VWAP, evening and afternoon moves, intraday vol, hour of the high / low, late
volume share, 5 / 20-day sums of the last hour). record() tops up the RUS hourly bars first. Same-day S&P 500
/ oil / FX moves were tried and dropped: New York closes after EU / RU, so they are look-ahead there.

v3 (2026-11-07, walk-forward verified on both 2016-2021 and 2022-2026 in the full trees + nets assembly):
    - Volatility-scaled Huber tree regressor on clip(rel / std20, -3, 3) mapped to posterior probability via
      the normal CDF Phi(z) alongside LightGBM + ExtraTrees, plus native NaN routing in LightGBM and neutral
      0.5 median rank imputation in ExtraTrees (on all non-FOREX markets).
    - Daily microstructure (MICRO: distance to 52w low, move-weighted bar strength, 5/20d overnight-intraday
      tug-of-war, Garman-Klass to close-vol ratio, 20/60d vol slope), idiosyncratic residual / beta (IDIO:
      60d beta, R^2, 1d/5d beta-adjusted moves), and post-Friday CFTC COT positioning (available_date + 1d)
      kept strictly where each block raised daily Rank IC in both periods:
          RUS overnight  IC 0.296 / 0.276 -> 0.301 / 0.281
          RUS intraday   IC 0.089 / 0.140 -> 0.091 / 0.145 (+IDIO; SELL rule 65.6% -> 66.1%)
          RUS day        IC 0.186 / 0.177 -> 0.191 / 0.182 (+VOLUME + LAGS + MICRO)
          EU overnight   IC 0.129 / 0.069 -> 0.130 / 0.069 (+MOMENTS)
          EU day         IC 0.039 / 0.024 -> 0.044 / 0.027 (+VOLUME + IDIO)
          US overnight   IC 0.064 / 0.038 -> 0.083 / 0.048 (+RANGE + PERSIST + VOLUME + MOMENTS + MICRO)
          US day         IC 0.030 / 0.028 -> 0.032 / 0.030 (+PERSIST)
          COMMOD on      IC 0.149 / 0.110 -> 0.151 / 0.112 (+IDIO)
          COMMOD day     IC 0.005 / 0.007 -> 0.030 / 0.029 (+RANGE + VOLUME + MICRO + IDIO + COT)
          FOREX day OOF  IC 0.016 / 0.036 -> 0.023 / 0.041 (walk-forward cur_lgb blended into build_oof)

v4 (2026-11-07, GPU walk-forward verified across all 6 markets on both 2016-2021 and 2022-2026):
    - Oblivious-tree CatBoostRegressor (Huber) + CatBoostClassifier added alongside LightGBM + ExtraTrees +
      LGBM-Huber on all non-FOREX markets (5-head diverse tree ensemble), with assembly blend `0.75 * ptree +
      0.25 * pnet` reflecting the richer tabular/intraday/microstructure/COT feature surface vs 6-channel bars.
    - Standardized cross-sectional score `z = (prob - mean_t) / std_t` emitted in `score_today()` and `build_oof()`
      for high-precision timing-policy entry gating, and `("EU", "day")` routed through `BY_RANK`.

Measured 2026-10-25, walk forward, side and filter chosen on 2016-2020, scored like the main model's correct
(BUY right when the move is up), v2 inputs, 2022-2026 (v1 inputs in brackets):
    RUS overnight  BUY the top 10%, smallest third of predicted moves   82.0% (v1 77%) vs 68.9% BUY-everything
    RUS intraday   SELL the bottom 10%, biggest third of predicted moves 63.3% (63%) vs 56.8% SELL-everything
    RUS day        SELL the bottom 10%                                   60.9% (58%) vs 53.2%
    EU overnight   BUY the top 10%                                       55.6% (55%) vs 53.1%
    EU day         BUY the top 10%                                       54.2% (54%) vs 51.7%
    US overnight   BUY the top 10% on calm-market days                   61.7% (61%) vs 53.2%
Added 2026-10-26 (scored on EVERY day: these names move together, so an every-2nd-day sample swings by several
points; t = day-clustered t of the edge over the same side on every name):
    CRYPTO day     BUY top 10% 49.1% vs 46.8% (t 2.8) / SELL bottom 10% 54.7% vs 53.2% (t 1.5), 2025-2026, a falling
                   market: better than the market's side, not better than a coin
    COMMOD overnight BUY top 10% with the smallest third of predicted moves 63.4% vs 53.0% (2016-21 66.0%), SELL
                   bottom 5% on calm-market days 66.2% vs 47.0% (2016-21 69.3%), 2022-2026, with the COMMOD inputs below
    FOREX day      BUY top 5% with the smallest third of predicted moves 58.6% vs 51.7% (2016-21 54.3% vs 49.9%),
                   SELL bottom 10% 51.3% vs 48.3% (t 3.4; 2016-21 t 1.8), 2022-2026: the weakest with crypto
(the filters and the 5% tails were picked on the early years and beat the plain 10% rule in both periods)
FOREX also has a currency model (2026-10-26): the 16 USD pairs become 16 currencies vs USD, one LightGBM ranks them
(1 / 5 / 21 / 63-day moves, 12-1 momentum, vol, distance to the 52-week high / low, skew, autocorrelation, and carry =
policy rate minus the Fed's, BIS daily series in table cb_rates, two days late); a pair's score = currency score of
the base minus the quote, averaged by rank with the assembly. IC 0.016 / 0.036 -> 0.021 / 0.040 (2016-21 / 2022-26),
BUY top 10% 54.5% -> 56.4% late, 51.1% -> 51.8% early.
FOREX opens equal the previous close and crypto trades round the clock, so only their day part is called;
commodity futures gap from the settlement to the next session, intraday and day showed no edge there.
(RUS and US on point-in-time index members; EU on this project's names. The edge held in the most liquid
fifth of names too.) It runs beside the main model and does not change it: every day's calls are logged
and scored the next bar, against the same side taken on every name of the market that day.

Overnight calls are made from the day's close and resolve at the next open: the record measures the
signal, a real fill needs an order at the close.

    python -m core.session_split             # the forward record
    python -m core.session_split --train     # refit (monthly; ~20 min on a CUDA GPU)
    python -m core.session_split --record    # log today's calls (the data update does this)
"""
import argparse
import datetime as dt
import io
import json
import os
import pickle
import sqlite3
import threading
from contextlib import closing

import numpy as np
import pandas as pd
from scipy.special import ndtr

from core import hybrid_rank as hr

DB_PATH = hr.DB_PATH
MODEL_DIR = os.path.join(hr.BASE_DIR, "models", "session_split")
_DEFAULT_MODEL_DIR = os.path.join(hr.BASE_DIR, "models", "session_split")
TABLE = "session_split_log"
TABLE_ALL = "session_split_all"  # every scored name, every day: the per-asset view
TARGETS = ("overnight", "intraday", "day")
RULES = (                       # market, target, side, filter
    ("RUS", "overnight", "BUY", "small_move"),
    ("RUS", "intraday", "SELL", "big_move"),
    ("RUS", "day", "SELL", None),
    ("EU", "overnight", "BUY", None),
    ("EU", "day", "BUY", None),
    ("US", "overnight", "BUY", "calm_market"),
    ("CRYPTO", "day", "BUY", None),
    ("CRYPTO", "day", "SELL", None),
    ("COMMOD", "overnight", "BUY", "small_move"),
    ("COMMOD", "overnight", "SELL", "calm_market"),
    ("FOREX", "day", "BUY", "small_move"),
    ("FOREX", "day", "SELL", None),
    ("INDICES", "day", "BUY", None),
    ("INDICES", "day", "SELL", None),
    ("ETFS", "day", "BUY", None),
    ("ETFS", "day", "SELL", None),
)
MARKETS = tuple(dict.fromkeys(r[0] for r in RULES))
TIMING_PARTS = {"US": ("day",), "COMMOD": ("day",)}   # no rule calls them; the timing policy reads every market's day
SIDE = {(m, t): sd for m, t, sd, _ in RULES}  # every name gets its market's side for the part; the rank is the confidence
BY_RANK = {("CRYPTO", "day"), ("COMMOD", "overnight"), ("FOREX", "day"), ("US", "day"), ("COMMOD", "day"),
           ("EU", "day"), ("RUS", "day"), ("INDICES", "day"), ("ETFS", "day")}  # no drift to lean on: side = half of the rank


def parts(market):
    """The targets a market's models are trained and scored for: its rules' parts, then the timing policy's."""
    return list(dict.fromkeys([t for m_, t, _, _ in RULES if m_ == market] + list(TIMING_PARTS.get(market, ()))))


def call_side(market, target, q):
    """The every-name call: the market's side for the part, or BUY above the rank cutoff / SELL below
    where the part has no side that wins most of the time (or a tuned cutoff is configured)."""
    rc = _research_config().get("rank_cutoffs") or {}
    if (market, target) in BY_RANK or f"{market}:{target}" in rc:
        cut = float(rc.get(f"{market}:{target}", 0.5))
        return "BUY" if q > cut else "SELL"
    return SIDE[(market, target)]


def high_conviction_side(market, target, q, strong=0, side=None):
    """Return BUY/SELL only when cross-sectional rank q is in a proven high-conviction tail, else WAIT."""
    if q is None or not np.isfinite(q):
        return "WAIT"
    q = float(q)
    if int(strong or 0) == 1 and side in ("BUY", "SELL"):
        return side
    if market == "RUS":
        if target == "day":
            if q >= 0.90:
                return "BUY"
            if q <= 0.10:
                return "SELL"
            return "WAIT"
        if target == "overnight":
            return "BUY" if q >= 0.90 else "WAIT"
        if target == "intraday":
            return "SELL" if q <= 0.10 else "WAIT"
    elif market == "EU":
        if q >= 0.90:
            return "BUY"
        if q <= 0.08 and target == "day":
            return "SELL"
        return "WAIT"
    elif market == "FOREX":
        if q >= 0.95:
            return "BUY"
        if q <= 0.05:
            return "SELL"
        return "WAIT"
    elif market == "CRYPTO":
        if q <= 0.10:
            return "SELL"
        if q >= 0.92:
            return "BUY"
        return "WAIT"
    elif market == "US":
        if target == "overnight":
            return "BUY" if q >= 0.92 else "WAIT"
        if q >= 0.92:
            return "BUY"
        if q <= 0.08:
            return "SELL"
        return "WAIT"
    elif market == "COMMOD":
        if target == "overnight":
            if q >= 0.95:
                return "BUY"
            if q <= 0.05:
                return "SELL"
            return "WAIT"
        if q >= 0.94:
            return "BUY"
        if q <= 0.08:
            return "SELL"
        return "WAIT"
    elif market in ("INDICES", "ETFS"):
        if q >= 0.90:
            return "BUY"
        if q <= 0.10:
            return "SELL"
        return "WAIT"
    return "WAIT"


TOP = 0.10                      # the top / bottom tenth of the day's ranking is called
RATES_TABLE = "cb_rates"
COT_TABLE = "cot"
BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL/D.%s/all?startPeriod=%s&format=csv"
BIS_AREA = {"US": "USD", "XM": "EUR", "GB": "GBP", "JP": "JPY", "CH": "CHF", "AU": "AUD", "NZ": "NZD", "CA": "CAD",
            "RU": "RUB", "TR": "TRY", "MX": "MXN", "ZA": "ZAR", "SG": "SGD", "NO": "NOK", "SE": "SEK", "PL": "PLN",
            "CN": "CNH"}
CUR_FEATS = ["r1", "r5", "r21", "r63", "mom12_1", "vol20", "vol60", "near52", "low52", "skew60", "ac60", "carry", "carry_d3"]
RULE_TOP = {("COMMOD", "overnight", "SELL"): 0.05, ("FOREX", "day", "BUY"): 0.05}   # rules tuned to a twentieth
SEEDS = (0, 1)                  # Transformer and GRU copies per target
STALE_OPEN = 0.30               # EU names whose Yahoo open equals the previous close this often are dropped
RU_GAP = 0.07                   # RUS overnight moves bigger than this are dividend gaps (bars are not adjusted)
REFIT_DAYS = 30
HISTORY_DAYS = 700              # bars read to score today (rolling windows reach 250 bars)
VERSION = 4                     # input set of the saved models; another version needs a refit
W_TREE = 0.75                   # tree-vs-net blend weight verified across all 6 markets on 2016-21 & 2022-26
TREE_WEIGHTS = (0.30, 0.05, 0.25, 0.20, 0.20)
HUBER_MARKETS = {"RUS", "EU", "US", "COMMOD", "CRYPTO", "FOREX", "INDICES", "ETFS"}
INTRA_DB = os.path.join(hr.BASE_DIR, "intraday.db")
RANGE = ["hl1", "hl20", "hl1_20", "clv1", "clv5", "opos1", "ushadow", "lshadow"]
PERSIST = ["on120", "id120", "on250", "id250", "onup250"]
VOLUME = ["liqz1", "liqz5", "amihud20", "on_liq", "id_liq", "vtrend"]
MOMENTS = ["skew60", "max20", "min20", "on_ac60", "id_on_c60", "upfrac20"]
LAGS = ["on_l2", "id_l2", "r_l2", "on_l3", "id_l3", "r_l3"]
MICRO = ["low52", "ibs_r1", "on_id5", "on_id20", "gk_ratio", "vol_slope"]
IDIO = ["beta60", "idio1", "idio5", "r2_60"]
COT = ["cot_net", "cot_chg4", "cot_z52"]
HITRATE = ["onup20", "onup60", "idup20", "idup60", "rup20", "rup60"]
FINRA = ["finra_sr", "finra_sr_z60", "finra_sr_d5", "finra_squeeze"]
MOEX_MACRO = ["rvi_z20", "rgbi_r5", "cnyrub_r5", "rvi_d5"]
HOURLY_INTRA = ["ih_last1", "ih_last3", "ih_first", "ih_vwap", "ih_vtail2", "ih_hi_pos", "ih_lo_pos", "ih_last1_5"]
LEADLAG = ["ll_sp500_h", "ll_oil_h", "ll_gold_h", "ll_fx_h"]
CRYPTO_PERP = ["perp_fr", "perp_fr_z30", "perp_oi_chg5", "perp_taker"]
CRYPTO_MACRO = ["fng_lvl", "fng_d14", "stbl_r7", "stbl_r30"]
VOL_SURFACE = ["vix_term", "skew_z60", "credit_20d", "yc_10y3m", "cyc_def_20d", "rusfar_d20"]
MOEX_MICRO = ["moex_ats_z20", "moex_vwap_d", "moex_legal_d", "moex_tr_z20"]
CRYPTO_OFI = ["ofi_1d", "ofi_5d", "perp_basis", "perp_basis_z20", "cry_ats_z20"]
COT_PRO = ["cotp_smart", "cotp_fast", "cotp_div", "cotp_div_z52"]
MACRO_BETA = ["mb_imp1", "mb_res1", "mb_res5", "mb_b_cred", "mb_b_rate"]
HOURLY = ["h_last1", "h_last3", "h_first", "vwap", "mvwap", "eve", "aft", "open1", "hrv_rel", "hi_pos", "lo_pos",
          "vtail2", "last1_5", "last1_20", "eve_5", "vwap_5"]
EXTRA = {
    ("RUS", "overnight"): RANGE + HOURLY + PERSIST + VOLUME,
    ("RUS", "intraday"): RANGE + HOURLY + PERSIST + IDIO,
    ("RUS", "day"): RANGE + HOURLY + PERSIST + VOLUME + LAGS + MICRO,
    ("EU", "overnight"): RANGE + PERSIST + MOMENTS,
    ("EU", "day"): RANGE + VOLUME + IDIO,
    ("US", "overnight"): RANGE + PERSIST + VOLUME + MOMENTS + MICRO,
    ("US", "day"): PERSIST,
    ("COMMOD", "overnight"): RANGE + MOMENTS + LAGS + VOLUME + IDIO,
    ("COMMOD", "day"): RANGE + VOLUME + MICRO + IDIO + COT,
    ("INDICES", "day"): RANGE + PERSIST + MOMENTS + IDIO,
    ("ETFS", "day"): RANGE + PERSIST + VOLUME + IDIO,
}


# ---------------------------------------------------------------- panel
def frames(db_path, market, start=None):
    """Wide close / open / traded value and the log moves of one market's names."""
    cols = {}
    with closing(sqlite3.connect(db_path)) as con:
        for a, g in hr.members().items():
            if g != market:
                continue
            d = hr._bars(con, a, min_bars=65 if start is not None else 300)
            if d is not None:
                cols[a] = d[d.index >= start] if start is not None else d
    if not cols:
        return None
    C = pd.DataFrame({a: d.close for a, d in cols.items()}).sort_index()
    n = C.notna().sum(axis=1)                # a holiday row a few names carry, or a vendor gap, would blank every window;
    C = C[n >= 0.5 * n.rolling(20, min_periods=1).max()]   # vs the recent count, so a growing universe keeps its early years
    O = pd.DataFrame({a: d.open for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    V = pd.DataFrame({a: d.volume * d.close for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    H = pd.DataFrame({a: d.high for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    L = pd.DataFrame({a: d.low for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    def lr(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(x.where(x > 0)).where(lambda v: v.abs() < 0.4)
    C_prev = C.ffill(limit=3).shift(1)
    on, idr, r = lr(O / C_prev), lr(C / O), lr(C / C_prev)
    if market == "EU":
        keep = on.eq(0).sum() <= STALE_OPEN * on.notna().sum()
        C, O, V, H, L, on, idr, r = (x.loc[:, keep] for x in (C, O, V, H, L, on, idr, r))
    if market == "RUS":
        # ponytail: a size cut, not the dividend calendar; a genuine >7% overnight gap is dropped as well
        gap = on.abs() > RU_GAP
        on, r = on.mask(gap), r.mask(gap)
    M = C.notna() & on.notna() & r.notna()
    return {"C": C, "O": O, "V": V, "H": H, "L": L, "on": on, "id": idr, "r": r, "M": M,
            "market": market, "db_path": db_path}


def hourly(names, idx, db_path=None):
    """RUS: wide frames of the HOURLY inputs from intraday.db (bars stamped by their UTC start; MSK = UTC+3; the
    main session ends inside the 15:00 UTC bar, the evening session runs to 20:00 UTC). NaN where a day has no bars."""
    with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or INTRA_DB), uri=True)) as con:
        h = pd.read_sql("SELECT asset, ts, open, high, low, close, volume FROM bars_1h WHERE asset IN (%s) AND ts >= ?"
                        % ",".join("?" * len(names)), con, params=[*names, str(idx[0].date())])
    t = pd.to_datetime(h.ts, utc=True)
    h["date"] = t.dt.tz_convert("Europe/Moscow").dt.tz_localize(None).dt.normalize()
    h["hr"] = t.dt.hour
    h = h[(h.close > 0)].sort_values(["asset", "ts"])
    key = ["asset", "date"]
    h["lr"] = np.log(h.close / h.groupby(key).close.shift(1))
    h["pv"] = h.close * h.volume.fillna(0)
    g = h.groupby(key)
    n = g.close.transform("size")
    pos = g.cumcount()
    h["pos"] = pos / (n - 1).replace(0, np.nan)
    main, hb = h[h.hr <= 15], h.dropna(subset=["high", "low"])
    gm = main.groupby(key)
    last, mclose = g.close.last(), gm.close.last()
    back = lambda k: h[pos == n - 1 - k].groupby(key).close.last()
    at = lambda hour: main[main.hr == hour].groupby(key).close.last()
    vol = g.volume.sum().replace(0, np.nan)
    out = {"h_last1": np.log(last / back(1)), "h_last3": np.log(last / back(3)),
           "h_first": np.log(g.close.first() / g.open.first()),
           "vwap": np.log(last / (g.pv.sum() / vol)),
           "mvwap": np.log(mclose / (gm.pv.sum() / gm.volume.sum().replace(0, np.nan))),
           "eve": np.log(last / mclose), "aft": np.log(mclose / at(12)), "open1": np.log(at(7) / g.open.first()),
           "hrv": g.lr.std() * np.sqrt(g.close.size()),
           "hi_pos": hb.loc[hb.groupby(key).high.idxmax()].set_index(key).pos,
           "lo_pos": hb.loc[hb.groupby(key).low.idxmin()].set_index(key).pos,
           "vtail2": h[pos >= n - 2].groupby(key).volume.sum() / vol}
    W = {k: v.where(np.isfinite(v)).unstack(0).reindex(index=idx, columns=names) for k, v in out.items()}
    W["last1_5"] = W["h_last1"].rolling(5, min_periods=3).sum()
    W["last1_20"] = W["h_last1"].rolling(20, min_periods=10).sum()
    W["eve_5"] = W["eve"].fillna(0).rolling(5).sum()
    W["vwap_5"] = W["vwap"].rolling(5, min_periods=3).mean()
    return W


def finra_frames(C, r, db_path=None):
    """Causal FINRA consolidated daily short-sale volume features for US equities & ETFs.

    FINRA publishes CNMSshvol after the US close on date d, so row d is known before d+1 opens.
    """
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in FINRA}
    tmap = {col.lower().replace("^", "").replace(".", "").replace("-", ""): col for col in C.columns}
    if not tmap:
        return empty
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='finra_shvol'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql(
                "SELECT date, asset, short, total FROM finra_shvol WHERE date >= ?",
                con,
                params=[str(C.index[0].date())],
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["col"] = raw["asset"].astype(str).str.lower().map(tmap)
    raw = raw.dropna(subset=["col"])
    if raw.empty:
        return empty
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw["sr"] = pd.to_numeric(raw["short"], errors="coerce") / pd.to_numeric(raw["total"], errors="coerce").replace(0, np.nan)
    sr = raw.pivot_table(index="date", columns="col", values="sr", aggfunc="last").reindex(index=C.index, columns=C.columns)
    sr_mean60 = sr.rolling(60, min_periods=20).mean()
    sr_std60 = sr.rolling(60, min_periods=20).std().replace(0, np.nan)
    sr_z60 = ((sr - sr_mean60) / sr_std60).clip(-4.0, 4.0)
    sr_d5 = sr - sr.rolling(5, min_periods=3).mean()
    squeeze = r * sr_z60.clip(-3.0, 3.0)
    return {
        "finra_sr": sr,
        "finra_sr_z60": sr_z60,
        "finra_sr_d5": sr_d5,
        "finra_squeeze": squeeze,
    }


def moex_macro_frames(C, db_path=None):
    """Causal MOEX macro regime features (RVI Russian VIX, RGBI OFZ index, CNYRUB) broadcast across RUS."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in MOEX_MACRO}
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='moex_macro'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql(
                "SELECT date, series, close FROM moex_macro WHERE series IN ('RVI', 'RGBI', 'CNYRUB') AND date >= ?",
                con,
                params=[str(C.index[0].date())],
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    wide = raw.pivot_table(index="date", columns="series", values="close", aggfunc="last").sort_index().ffill(limit=5)
    out = {}
    if "RVI" in wide.columns:
        rvi = wide["RVI"].reindex(C.index).ffill(limit=5)
        rvi_z = (rvi - rvi.rolling(20, min_periods=10).mean()) / (rvi.rolling(20, min_periods=10).std() + 1e-6)
        rvi_d5 = np.log(rvi / rvi.shift(5).replace(0, np.nan))
    else:
        rvi_z = pd.Series(np.nan, index=C.index)
        rvi_d5 = pd.Series(np.nan, index=C.index)
    rgbi_r5 = (
        np.log(wide["RGBI"] / wide["RGBI"].shift(5).replace(0, np.nan)).reindex(C.index).ffill(limit=5)
        if "RGBI" in wide.columns else pd.Series(np.nan, index=C.index)
    )
    cny_r5 = (
        np.log(wide["CNYRUB"] / wide["CNYRUB"].shift(5).replace(0, np.nan)).reindex(C.index).ffill(limit=5)
        if "CNYRUB" in wide.columns else pd.Series(np.nan, index=C.index)
    )
    for k, s in (("rvi_z20", rvi_z), ("rgbi_r5", rgbi_r5), ("cnyrub_r5", cny_r5), ("rvi_d5", rvi_d5)):
        out[k] = pd.DataFrame(np.broadcast_to(s.to_numpy()[:, None], C.shape), index=C.index, columns=C.columns)
    return out


_MARKET_TZ = {
    "RUS": "Europe/Moscow",
    "EU": "Europe/Berlin",
    "US": "America/New_York",
    "ETFS": "America/New_York",
    "INDICES": "America/New_York",
    "CRYPTO": "UTC",
    "FOREX": "UTC",
    "COMMOD": "UTC",
}


def hourly_universal(names, idx, market="US", db_path=None):
    """Universal 1H intraday microstructure from intraday.db for any market (zero look-ahead)."""
    empty = {k: pd.DataFrame(np.nan, index=idx, columns=names) for k in HOURLY_INTRA}
    if not names or len(idx) == 0:
        return empty
    intra_path = db_path or INTRA_DB
    if not os.path.exists(intra_path):
        return empty
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % intra_path, uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars_1h'"
            ).fetchone()
            if not exists:
                return empty
            h = pd.read_sql(
                "SELECT asset, ts, open, high, low, close, volume FROM bars_1h WHERE asset IN (%s) AND ts >= ?"
                % ",".join("?" * len(names)),
                con,
                params=[*names, str(idx[0].date())],
            )
    except Exception:
        return empty
    if h.empty:
        return empty
    tz = _MARKET_TZ.get(market, "UTC")
    t = pd.to_datetime(h.ts, utc=True)
    h["date"] = t.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    h = h[h.close > 0].sort_values(["asset", "ts"])
    if h.empty:
        return empty
    key = ["asset", "date"]
    h["pv"] = h.close * h.volume.fillna(0)
    g = h.groupby(key)
    n = g.close.transform("size")
    pos = g.cumcount()
    h["pos"] = pos / (n - 1).replace(0, np.nan)
    hb = h.dropna(subset=["high", "low"])
    last = g.close.last()
    back = lambda k: h[pos == n - 1 - k].groupby(key).close.last()
    vol = g.volume.sum().replace(0, np.nan)
    out = {
        "ih_last1": np.log(last / back(1)),
        "ih_last3": np.log(last / back(3)),
        "ih_first": np.log(g.close.first() / g.open.first().replace(0, np.nan)),
        "ih_vwap": np.log(last / (g.pv.sum() / vol)),
        "ih_vtail2": h[pos >= n - 2].groupby(key).volume.sum() / vol,
        "ih_hi_pos": hb.loc[hb.groupby(key).high.idxmax()].set_index(key).pos if not hb.empty else pd.Series(dtype=float),
        "ih_lo_pos": hb.loc[hb.groupby(key).low.idxmin()].set_index(key).pos if not hb.empty else pd.Series(dtype=float),
    }
    W = {k: v.where(np.isfinite(v)).unstack(0).reindex(index=idx, columns=names) for k, v in out.items()}
    W["ih_last1_5"] = W["ih_last1"].rolling(5, min_periods=3).sum()
    return W


_MARKET_CLOSE_UTC = {
    "RUS": 15,
    "EU": 16,
    "US": 20,
    "ETFS": 20,
    "INDICES": 20,
    "COMMOD": 21,
    "FOREX": 22,
    "CRYPTO": 23,
}


def hourly_leadlag_frames(C, market, db_path=None):
    """Causal cross-market 24h lead-lag returns sampled strictly at the target market's UTC close hour."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in LEADLAG}
    intra_path = db_path or INTRA_DB
    if not os.path.exists(intra_path) or C.empty:
        return empty
    drivers = {
        "ll_sp500_h": ("SP500", "SPY"),
        "ll_oil_h": ("BRENT", "OIL"),
        "ll_gold_h": ("GOLD", "GLD"),
        "ll_fx_h": ("EURUSD", "DXY"),
    }
    wanted = sorted({a for pair in drivers.values() for a in pair})
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % intra_path, uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars_1h'"
            ).fetchone()
            if not exists:
                return empty
            h = pd.read_sql(
                "SELECT asset, ts, close FROM bars_1h WHERE asset IN (%s) AND ts >= ?"
                % ",".join("?" * len(wanted)),
                con,
                params=[*wanted, str((C.index[0] - pd.Timedelta(days=5)).date())],
            )
    except Exception:
        return empty
    if h.empty:
        return empty
    t = pd.to_datetime(h.ts, utc=True)
    h["date"] = t.dt.tz_localize(None).dt.normalize()
    h["hr"] = t.dt.hour
    cutoff = _MARKET_CLOSE_UTC.get(market, 20)
    # Strictly closed hourly bars at or before the target market's close hour -> zero look-ahead
    h = h[(h.close > 0) & (h.hr <= cutoff)].sort_values(["asset", "ts"])
    daily_close = h.groupby(["date", "asset"]).close.last().unstack("asset").sort_index().ffill(limit=3)
    out = {}
    for feat_name, cands in drivers.items():
        s = None
        for cand in cands:
            if cand in daily_close.columns and daily_close[cand].notna().sum() >= 10:
                s = np.log(daily_close[cand] / daily_close[cand].shift(1).replace(0, np.nan))
                break
        if s is None:
            out[feat_name] = empty[feat_name]
        else:
            aligned = s.reindex(C.index).ffill(limit=2).clip(-0.15, 0.15)
            out[feat_name] = pd.DataFrame(
                np.broadcast_to(aligned.to_numpy()[:, None], C.shape), index=C.index, columns=C.columns
            )
    return out


def crypto_perp_frames(C, db_path=None):
    """Causal crypto perpetual futures positioning features (funding rate, OI change, taker ratio)."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in CRYPTO_PERP}
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='crypto_perp'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql(
                "SELECT date, asset, funding_8h_sum, open_interest, taker_buy_ratio FROM crypto_perp WHERE date >= ?",
                con,
                params=[str(C.index[0].date())],
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    fr = raw.pivot_table(index="date", columns="asset", values="funding_8h_sum", aggfunc="last").reindex(index=C.index, columns=C.columns)
    oi = raw.pivot_table(index="date", columns="asset", values="open_interest", aggfunc="last").reindex(index=C.index, columns=C.columns)
    tk = raw.pivot_table(index="date", columns="asset", values="taker_buy_ratio", aggfunc="last").reindex(index=C.index, columns=C.columns)
    fr_z30 = ((fr - fr.rolling(30, min_periods=7).mean()) / (fr.rolling(30, min_periods=7).std() + 1e-8)).clip(-4.0, 4.0)
    oi_chg5 = np.log(oi / oi.shift(5).replace(0, np.nan)).clip(-1.0, 1.0)
    return {
        "perp_fr": fr,
        "perp_fr_z30": fr_z30,
        "perp_oi_chg5": oi_chg5,
        "perp_taker": tk - 1.0,
    }


def latest_finra_crowding(db_path=None):
    """Read-only latest FINRA short-volume z60 map `{ASSET_UPPER: {'short_ratio': float, 'z60': float, 'crowding': str}}`."""
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='finra_shvol'"
            ).fetchone()
            if not exists:
                return {}
            max_d = con.execute("SELECT MAX(date) FROM finra_shvol").fetchone()[0]
            if not max_d:
                return {}
            since = (pd.Timestamp(max_d) - pd.Timedelta(days=110)).strftime("%Y-%m-%d")
            raw = pd.read_sql(
                "SELECT date, asset, short, total FROM finra_shvol WHERE date >= ? ORDER BY asset, date",
                con,
                params=[since],
            )
    except Exception:
        return {}
    if raw.empty:
        return {}
    raw["sr"] = pd.to_numeric(raw["short"], errors="coerce") / pd.to_numeric(raw["total"], errors="coerce").replace(0, np.nan)
    out = {}
    for asset, g in raw.groupby("asset"):
        sr = g["sr"].dropna()
        if len(sr) < 15:
            continue
        last_sr = float(sr.iloc[-1])
        mu = float(sr.tail(60).mean())
        sd = float(sr.tail(60).std())
        z = (last_sr - mu) / (sd + 1e-6) if sd > 0 else 0.0
        tag = "HEAVY_SHORT" if z >= 1.75 else ("LOW_SHORT" if z <= -1.25 else "NEUTRAL")
        out[str(asset).upper()] = {
            "short_ratio": round(last_sr, 3),
            "z60": round(z, 2),
            "crowding": tag,
        }
    return out


def macro_surface_frames(C, market=None, db_path=None):
    """Causal multi-year volatility surface, credit/yield stress, crypto liquidity & MOEX RUSFAR frames."""
    keys = CRYPTO_MACRO + VOL_SURFACE
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in keys}
    try:
        import macro_stress_fetch
        mf = macro_stress_fetch.macro_stress_frame(db_path or DB_PATH)
    except Exception:
        return empty
    if mf.empty:
        return empty
    # Shift US-close global series by 1 bar for RUS/EU to guarantee zero look-ahead
    g_shift = 1 if str(market or "").upper() in ("RUS", "EU") else 0
    mapping = {
        "fng_lvl": ("crypto_fng", 0),
        "fng_d14": ("crypto_fng_d14", 0),
        "stbl_r7": ("stablecoin_r7", 0),
        "stbl_r30": ("stablecoin_r30", 0),
        "vix_term": ("vix_term_ratio", g_shift),
        "skew_z60": ("skew_z60", g_shift),
        "credit_20d": ("credit_spread_20d", g_shift),
        "yc_10y3m": ("yc_10y3m", g_shift),
        "cyc_def_20d": ("cyc_def_20d", g_shift),
        "rusfar_d20": ("moex_rusfar_d20", 0),
    }
    out = {}
    for feat_k, (src_col, sh) in mapping.items():
        if src_col not in mf.columns:
            out[feat_k] = empty[feat_k]
            continue
        s = mf[src_col].shift(sh) if sh > 0 else mf[src_col]
        aligned = s.reindex(C.index, method="ffill", limit=5).to_numpy()
        out[feat_k] = pd.DataFrame(np.broadcast_to(aligned[:, None], C.shape), index=C.index, columns=C.columns)
    return out


def moex_micro_frames(C, db_path=None):
    """Causal MOEX TQBR per-stock microstructure (average trade size, close vs VWAP, evening impulse)."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in MOEX_MICRO}
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='moex_micro'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql(
                "SELECT date, asset, numtrades, value, waprice, legal_close, close "
                "FROM moex_micro WHERE date >= ?",
                con,
                params=[str(C.index[0].date())],
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw["nt"] = pd.to_numeric(raw["numtrades"], errors="coerce").where(lambda x: x > 0)
    raw["val"] = pd.to_numeric(raw["value"], errors="coerce").where(lambda x: x > 0)
    raw["wap"] = pd.to_numeric(raw["waprice"], errors="coerce").where(lambda x: x > 0)
    raw["leg"] = pd.to_numeric(raw["legal_close"], errors="coerce").where(lambda x: x > 0)
    raw["cl"] = pd.to_numeric(raw["close"], errors="coerce").where(lambda x: x > 0)
    raw["ats"] = np.log(raw["val"] / raw["nt"])
    raw["lnt"] = np.log(raw["nt"])
    raw["vwap_d"] = np.log(raw["cl"] / raw["wap"]).clip(-0.15, 0.15)
    raw["legal_d"] = np.log(raw["cl"] / raw["leg"]).clip(-0.15, 0.15)
    piv = lambda col: raw.pivot_table(index="date", columns="asset", values=col, aggfunc="last").reindex(index=C.index, columns=C.columns)
    ats = piv("ats")
    lnt = piv("lnt")
    return {
        "moex_ats_z20": ((ats - ats.rolling(20, min_periods=10).mean()) / (ats.rolling(20, min_periods=10).std() + 1e-6)).clip(-4.0, 4.0),
        "moex_vwap_d": piv("vwap_d"),
        "moex_legal_d": piv("legal_d"),
        "moex_tr_z20": ((lnt - lnt.rolling(20, min_periods=10).mean()) / (lnt.rolling(20, min_periods=10).std() + 1e-6)).clip(-4.0, 4.0),
    }


def crypto_ofi_frames(C, db_path=None):
    """Causal Binance multi-year per-coin Order Flow Imbalance (OFI), Perp-Spot Basis & whale trade size."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in CRYPTO_OFI}
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='crypto_ofi'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql(
                "SELECT date, asset, spot_close, perp_close, total_vol, taker_buy_vol, quote_vol, num_trades "
                "FROM crypto_ofi WHERE date >= ?",
                con,
                params=[str(C.index[0].date())],
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    tv = pd.to_numeric(raw["total_vol"], errors="coerce").replace(0, np.nan)
    tb = pd.to_numeric(raw["taker_buy_vol"], errors="coerce")
    sp = pd.to_numeric(raw["spot_close"], errors="coerce").where(lambda x: x > 0)
    pp = pd.to_numeric(raw["perp_close"], errors="coerce").where(lambda x: x > 0)
    qv = pd.to_numeric(raw["quote_vol"], errors="coerce").where(lambda x: x > 0)
    nt = pd.to_numeric(raw["num_trades"], errors="coerce").where(lambda x: x > 0)
    raw["ofi"] = (2.0 * (tb / tv) - 1.0).clip(-1.0, 1.0)
    raw["basis"] = np.log(pp / sp).clip(-0.05, 0.05)
    raw["ats"] = np.log(qv / nt)
    piv = lambda col: raw.pivot_table(index="date", columns="asset", values=col, aggfunc="last").reindex(index=C.index, columns=C.columns)
    ofi = piv("ofi")
    basis = piv("basis")
    ats = piv("ats")
    return {
        "ofi_1d": ofi,
        "ofi_5d": ofi.rolling(5, min_periods=3).mean(),
        "perp_basis": basis,
        "perp_basis_z20": ((basis - basis.rolling(20, min_periods=10).mean()) / (basis.rolling(20, min_periods=10).std() + 1e-6)).clip(-4.0, 4.0),
        "cry_ats_z20": ((ats - ats.rolling(20, min_periods=10).mean()) / (ats.rolling(20, min_periods=10).std() + 1e-6)).clip(-4.0, 4.0),
    }


def cot_pro_frames(C, db_path=None):
    """Causal CFTC Disaggregated (Commodities) & TFF (FX/Indices/BTC) smart vs fast money positioning."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in COT_PRO}
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cot_pro'"
            ).fetchone()
            if not exists:
                return empty
            raw = pd.read_sql("SELECT asset, available_date, smart_net, fast_net FROM cot_pro", con)
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["avail"] = pd.to_datetime(raw["available_date"]).dt.normalize() + pd.Timedelta(days=1)
    by_a = dict(tuple(raw.groupby("asset")))
    sm_d, fa_d, dv_d, zv_d = {}, {}, {}, {}
    for col in C.columns:
        c = by_a.get(col)
        sign = 1.0
        if c is None and len(col) == 6:
            inv = col[3:] + col[:3]
            if inv in by_a:
                c = by_a[inv]
                sign = -1.0
        if c is None or c.empty:
            continue
        c = c.sort_values("avail").drop_duplicates("avail", keep="last").set_index("avail")
        sm = sign * pd.to_numeric(c["smart_net"], errors="coerce")
        fa = sign * pd.to_numeric(c["fast_net"], errors="coerce")
        div = sm - fa
        z52 = ((div - div.rolling(52, min_periods=16).mean()) / (div.rolling(52, min_periods=16).std() + 1e-6)).clip(-4.0, 4.0)
        sm_d[col] = sm.reindex(C.index, method="ffill", limit=12)
        fa_d[col] = fa.reindex(C.index, method="ffill", limit=12)
        dv_d[col] = div.reindex(C.index, method="ffill", limit=12)
        zv_d[col] = z52.reindex(C.index, method="ffill", limit=12)
    if not sm_d:
        return empty
    return {
        "cotp_smart": pd.DataFrame(sm_d, index=C.index).reindex(columns=C.columns),
        "cotp_fast": pd.DataFrame(fa_d, index=C.index).reindex(columns=C.columns),
        "cotp_div": pd.DataFrame(dv_d, index=C.index).reindex(columns=C.columns),
        "cotp_div_z52": pd.DataFrame(zv_d, index=C.index).reindex(columns=C.columns),
    }


def macro_beta_frames(C, r, market=None, db_path=None):
    """Per-asset causal 60d rolling macro-factor sensitivity, implied macro return & residual alpha."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in MACRO_BETA}
    mkt = str(market or "US").upper()
    g_shift = 1 if mkt in ("RUS", "EU") else 0
    try:
        with closing(sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)) as con:
            has_ms = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='macro_stress'"
            ).fetchone()
            if not has_ms:
                return empty
            ms_raw = pd.read_sql("SELECT date, series, close FROM macro_stress", con)
            moex_raw = pd.DataFrame()
            if mkt == "RUS" and con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='moex_macro'"
            ).fetchone():
                moex_raw = pd.read_sql(
                    "SELECT date, series, close FROM moex_macro WHERE series IN ('RGBI', 'CNYRUB')",
                    con,
                )
    except Exception:
        return empty
    if ms_raw.empty:
        return empty
    w = ms_raw.pivot_table(index="date", columns="series", values="close", aggfunc="last").sort_index()
    w.index = pd.to_datetime(w.index)
    w = w.ffill(limit=5)
    if not moex_raw.empty:
        wm = moex_raw.pivot_table(index="date", columns="series", values="close", aggfunc="last").sort_index()
        wm.index = pd.to_datetime(wm.index)
        w = w.join(wm.ffill(limit=5), how="outer").ffill(limit=5)

    def _lret(col, sh=0):
        if col not in w.columns:
            return pd.Series(0.0, index=C.index)
        s = np.log(w[col] / w[col].shift(1).replace(0, np.nan)).clip(-0.12, 0.12)
        if sh > 0:
            s = s.shift(sh)
        return s.reindex(C.index).fillna(0.0)

    def _diff(col, sh=0):
        if col not in w.columns:
            return pd.Series(0.0, index=C.index)
        s = (w[col] - w[col].shift(1)).clip(-1.0, 1.0) * 0.01
        if sh > 0:
            s = s.shift(sh)
        return s.reindex(C.index).fillna(0.0)

    if mkt == "RUS":
        f1 = _lret("RGBI", 0)
        f2 = _lret("CNYRUB", 0)
        f3 = _lret("GOLD", 1) - _lret("DXY", 1)
    elif mkt == "EU":
        f1 = _lret("HYG", 1) - _lret("IEF", 1)
        f2 = _diff("ECB_2Y", 0)
        f3 = _lret("DXY", 1)
    elif mkt == "CRYPTO":
        f1 = _lret("STABLECOIN_MCAP", 0)
        f2 = _lret("SPY", 0)
        f3 = _lret("DXY", 0)
    else:
        f1 = _lret("HYG", g_shift) - _lret("IEF", g_shift)
        f2 = _diff("TNX", g_shift)
        f3 = _lret("DXY", g_shift)

    # Strictly causal 60d rolling betas shifted by 1 day before multiplying by day-t macro shock
    def _beta(f_s):
        v = f_s.rolling(60, min_periods=25).var().replace(0, np.nan)
        return r.rolling(60, min_periods=25).cov(f_s).div(v, axis=0).clip(-4.0, 4.0)

    b1 = _beta(f1)
    b2 = _beta(f2)
    b3 = _beta(f3)
    imp1 = (
        b1.shift(1).mul(f1, axis=0).fillna(0.0)
        + b2.shift(1).mul(f2, axis=0).fillna(0.0)
        + b3.shift(1).mul(f3, axis=0).fillna(0.0)
    ).clip(-0.15, 0.15)
    res1 = (r - imp1).where(r.notna())
    res5 = res1.rolling(5, min_periods=3).sum()
    return {
        "mb_imp1": imp1.where(r.notna()),
        "mb_res1": res1,
        "mb_res5": res5,
        "mb_b_cred": b1,
        "mb_b_rate": b2,
    }


def cot_frames(C, db_path=None):
    """Causal CFTC positioning frames (cot_net, cot_chg4, cot_z52) aligned strictly post-Friday close
    (available_date + 1 day -> Monday), carried forward up to 12 trading days; NaN when absent."""
    empty = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in COT}
    try:
        with closing(sqlite3.connect(db_path or DB_PATH)) as con:
            raw = pd.read_sql(
                f"SELECT asset, available_date, open_interest, noncomm_long, noncomm_short FROM {COT_TABLE}",
                con,
            )
    except Exception:
        return empty
    if raw.empty:
        return empty
    raw["avail"] = pd.to_datetime(raw["available_date"]).dt.normalize() + pd.Timedelta(days=1)
    by_a = dict(tuple(raw.groupby("asset")))
    net_d, chg_d, z_d = {}, {}, {}
    for col in C.columns:
        c = by_a.get(col)
        sign = 1.0
        if c is None and len(col) == 6:
            inv = col[3:] + col[:3]
            if inv in by_a:
                c = by_a[inv]
                sign = -1.0
        if c is None or c.empty:
            continue
        c = c.sort_values("avail").drop_duplicates("avail", keep="last").set_index("avail")
        oi = c["open_interest"].replace(0.0, np.nan)
        net = sign * (c["noncomm_long"] - c["noncomm_short"]) / oi
        chg4 = net.diff(4)
        z52 = (net - net.rolling(52, min_periods=20).mean()) / net.rolling(52, min_periods=20).std()
        net_d[col] = net.reindex(C.index, method="ffill", limit=12)
        chg_d[col] = chg4.reindex(C.index, method="ffill", limit=12)
        z_d[col] = z52.reindex(C.index, method="ffill", limit=12)
    if not net_d:
        return empty
    return {
        "cot_net": pd.DataFrame(net_d, index=C.index).reindex(columns=C.columns),
        "cot_chg4": pd.DataFrame(chg_d, index=C.index).reindex(columns=C.columns),
        "cot_z52": pd.DataFrame(z_d, index=C.index).reindex(columns=C.columns),
    }


_COT_ENDPOINT = "https://publicreporting.cftc.gov/resource/6dca-aqww.csv?"
_COT_LAG_DAYS = 3
_COT_FIELDS = (
    "report_date_as_yyyy_mm_dd",
    "open_interest_all",
    "noncomm_positions_long_all",
    "noncomm_positions_short_all",
    "comm_positions_long_all",
    "comm_positions_short_all",
)
_COT_CONTRACTS = {
    "GOLD": "GOLD",
    "SILVER": "SILVER",
    "COPPER": "COPPER",
    "OIL": "CRUDE OIL, LIGHT SWEET",
    "GAS": "NATURAL GAS",
    "WHEAT": "WHEAT-SRW",
    "CORN": "CORN",
    "SOYBEAN": "SOYBEANS",
    "COFFEE": "COFFEE C",
    "SUGAR": "SUGAR NO. 11",
    "COCOA": "COCOA",
    "SP500": "E-MINI S&P 500",
    "NASDAQ": "NASDAQ-100",
    "RUSSELL": "RUSSELL 2000",
    "DOW": "DJIA",
    "VIX": "VIX FUTURES",
    "EURUSD": "EURO FX",
    "GBPUSD": "BRITISH POUND",
    "USDJPY": "JAPANESE YEN",
    "USDCHF": "SWISS FRANC",
    "AUDUSD": "AUSTRALIAN DOLLAR",
    "USDCAD": "CANADIAN DOLLAR",
    "NZDUSD": "NEW ZEALAND DOLLAR",
    "USDRUB": "RUSSIAN RUBLE",
    "BTC": "BITCOIN",
    "PALLADIUM": "PALLADIUM",
    "PLATINUM": "PLATINUM",
}
_COT_SCHEMA = """
CREATE TABLE IF NOT EXISTS cot (
    asset          TEXT NOT NULL,
    report_date    TEXT NOT NULL,
    available_date TEXT NOT NULL,
    open_interest  REAL,
    noncomm_long   REAL,
    noncomm_short  REAL,
    comm_long      REAL,
    comm_short     REAL,
    PRIMARY KEY (asset, report_date)
)
"""


def _store_cot(asset, frame, db_path):
    if frame.empty:
        return 0
    rows = [
        (
            asset,
            pd.Timestamp(r.report_date).strftime("%Y-%m-%d"),
            pd.Timestamp(r.available_date).strftime("%Y-%m-%d"),
            float(r.open_interest_all),
            float(r.noncomm_positions_long_all),
            float(r.noncomm_positions_short_all),
            float(r.comm_positions_long_all),
            float(r.comm_positions_short_all),
        )
        for r in frame.itertuples(index=False)
    ]
    with closing(sqlite3.connect(db_path)) as con:
        con.executescript(_COT_SCHEMA)
        con.executemany(
            "INSERT OR REPLACE INTO cot (asset, report_date, available_date, open_interest, "
            "noncomm_long, noncomm_short, comm_long, comm_short) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        con.commit()
    return len(rows)


def refresh_cot(db_path=None, log=print):
    """Top up table cot from the CFTC public endpoint for recent weeks when stale (>7 days). A missing table in
    a custom db_path or a failed network fetch leaves the database untouched."""
    if not any(set(v) & set(COT) for v in EXTRA.values()):
        return
    target_db = db_path or DB_PATH
    try:
        with closing(sqlite3.connect(target_db)) as con:
            row = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (COT_TABLE,)).fetchone()
            if row is None and db_path is not None:
                return
            last = con.execute(f"SELECT max(report_date) FROM {COT_TABLE}").fetchone()[0] if row else None
    except Exception:
        return
    if last and (dt.date.today() - dt.date.fromisoformat(str(last)[:10])).days <= 7:
        return
    start = str((pd.Timestamp(last) - pd.Timedelta(days=21)).date()) if last else "2000-01-01"
    try:
        import importlib
        import urllib.parse

        net = importlib.import_module("net")

        total = 0
        for asset, prefix in _COT_CONTRACTS.items():
            q = urllib.parse.urlencode({
                "$select": ",".join(_COT_FIELDS),
                "$where": "starts_with(market_and_exchange_names, '%s') AND report_date_as_yyyy_mm_dd >= '%s'"
                          % (prefix, start),
                "$order": "report_date_as_yyyy_mm_dd",
                "$limit": 5000,
            })
            r = net.http_get(_COT_ENDPOINT + q, route="auto", retries=1, timeout=(10, 45))
            if getattr(r, "status_code", 200) != 200 or not r.text.strip():
                continue
            df = pd.read_csv(io.StringIO(r.text))
            if df.empty or _COT_FIELDS[0] not in df.columns:
                continue
            df["report_date"] = pd.to_datetime(df[_COT_FIELDS[0]]).dt.normalize()
            agg = df.groupby("report_date")[list(_COT_FIELDS[1:])].sum().reset_index()
            agg["available_date"] = agg["report_date"] + pd.Timedelta(days=_COT_LAG_DAYS)
            total += _store_cot(asset, agg, target_db)
        if log and total:
            log("  session split: COT topped up (%d weekly rows from %s)" % (total, start))
    except Exception as exc:
        if log:
            log("  session split: COT not refreshed (%s)" % str(exc)[:80])


def extra_frames(p, db_path=None):
    """The v2/v3 inputs of the market's targets (EXTRA): {name: wide frame}, ranked inside the market by rows_at."""
    market, M = p.get("market"), p["M"]
    need = set().union(*[_effective_extra(market, t_) for t_ in parts(market)]) if market else set()
    if not need:
        return {}
    C, O, H, L, V, on, idr, r = (p[k] for k in ("C", "O", "H", "L", "V", "on", "id", "r"))
    xm = lambda X: X.sub(X.where(M).mean(axis=1), axis=0)
    roll = lambda X, n: X.rolling(n, min_periods=max(2, int(n * 0.8)))
    rng = (H - L).where(lambda v: v > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log((H / L).where((H > 0) & (L > 0))).where(lambda v: (v >= 0) & (v < 0.5))
        lv = np.log(V.where(V > 0))
    liqz = lv - lv.rolling(20, min_periods=10).mean()
    vol20_raw = roll(r, 20).std()
    vol60_raw = roll(r, 60).std()
    clv1 = (C - L) / rng
    E = {"hl1": hl, "hl20": hl.rolling(20).mean(), "hl1_20": hl / hl.rolling(20).mean(), "clv1": clv1,
         "opos1": (O - L) / rng, "ushadow": (H - np.maximum(O, C)) / rng, "lshadow": (np.minimum(O, C) - L) / rng,
         "on120": on.rolling(120, min_periods=60).sum(), "id120": idr.rolling(120, min_periods=60).sum(),
         "on250": on.rolling(250, min_periods=125).sum(), "id250": idr.rolling(250, min_periods=125).sum(),
         "onup250": (on > 0).astype(float).where(on.notna()).rolling(250, min_periods=120).mean(),
         "liqz1": liqz, "liqz5": liqz.rolling(5).mean(),
         "amihud20": np.log((r.abs() / V).rolling(20, min_periods=10).mean() + 1e-15),
         "on_liq": xm(on) * liqz.clip(-3, 3), "id_liq": xm(idr) * liqz.clip(-3, 3),
         "vtrend": lv.rolling(5).mean() - lv.rolling(60, min_periods=30).mean(),
         "skew60": r.rolling(60).skew(), "max20": xm(r).rolling(20).max(), "min20": xm(r).rolling(20).min(),
         "on_ac60": on.rolling(60).corr(on.shift(1)), "id_on_c60": on.rolling(60).corr(idr.shift(1)),
         "upfrac20": (on > 0).astype(float).where(on.notna()).rolling(20).mean()}
    for k in (2, 3):
        E["on_l%d" % k], E["id_l%d" % k], E["r_l%d" % k] = xm(on).shift(k - 1), xm(idr).shift(k - 1), xm(r).shift(k - 1)
    E["clv5"] = clv1.rolling(5).mean()
    if need & set(MICRO):
        gk_var = (0.5 * hl ** 2 - (2 * np.log(2) - 1) * idr ** 2).clip(lower=0)
        gk_vol = np.sqrt(gk_var.rolling(20, min_periods=10).mean())
        E["low52"] = C / C.rolling(250, min_periods=200).min()
        E["ibs_r1"] = (clv1 - 0.5) * xm(r).abs()
        E["on_id5"] = xm(roll(on, 5).sum() - roll(idr, 5).sum())
        E["on_id20"] = xm(roll(on, 20).sum() - roll(idr, 20).sum())
        E["gk_ratio"] = np.log((gk_vol + 1e-6) / (vol20_raw + 1e-6))
        E["vol_slope"] = np.log(vol20_raw) - np.log(vol60_raw)
    if need & set(IDIO):
        mk = r.where(M).mean(axis=1)
        mk_var = mk.rolling(60, min_periods=30).var().replace(0, np.nan)
        beta60 = r.rolling(60, min_periods=30).cov(mk).div(mk_var, axis=0).clip(-3, 4)
        E["beta60"] = beta60
        E["idio1"] = r - beta60.mul(mk, axis=0)
        E["idio5"] = roll(r, 5).sum() - beta60.mul(roll(mk, 5).sum(), axis=0)
        E["r2_60"] = r.rolling(60, min_periods=30).corr(mk) ** 2
    if need & set(COT):
        E.update(cot_frames(C, p.get("db_path") or DB_PATH))
    if need & set(FINRA):
        E.update(finra_frames(C, r, p.get("db_path") or DB_PATH))
    if need & set(MOEX_MACRO):
        E.update(moex_macro_frames(C, p.get("db_path") or DB_PATH))
    if need & set(HOURLY_INTRA):
        E.update(hourly_universal(list(C.columns), C.index, market or "US", db_path))
    if need & set(LEADLAG):
        E.update(hourly_leadlag_frames(C, market or "US", db_path))
    if need & set(CRYPTO_PERP):
        E.update(crypto_perp_frames(C, p.get("db_path") or DB_PATH))
    if need & (set(CRYPTO_MACRO) | set(VOL_SURFACE)):
        E.update(macro_surface_frames(C, market, p.get("db_path") or DB_PATH))
    if need & set(MOEX_MICRO):
        E.update(moex_micro_frames(C, p.get("db_path") or DB_PATH))
    if need & set(CRYPTO_OFI):
        E.update(crypto_ofi_frames(C, p.get("db_path") or DB_PATH))
    if need & set(COT_PRO):
        E.update(cot_pro_frames(C, p.get("db_path") or DB_PATH))
    if need & set(MACRO_BETA):
        E.update(macro_beta_frames(C, r, market, p.get("db_path") or DB_PATH))
    if need & set(HITRATE):
        E["onup20"] = (on > 0).astype(float).where(on.notna()).rolling(20, min_periods=10).mean()
        E["onup60"] = (on > 0).astype(float).where(on.notna()).rolling(60, min_periods=20).mean()
        E["idup20"] = (idr > 0).astype(float).where(idr.notna()).rolling(20, min_periods=10).mean()
        E["idup60"] = (idr > 0).astype(float).where(idr.notna()).rolling(60, min_periods=20).mean()
        E["rup20"] = (r > 0).astype(float).where(r.notna()).rolling(20, min_periods=10).mean()
        E["rup60"] = (r > 0).astype(float).where(r.notna()).rolling(60, min_periods=20).mean()
    if need & set(HOURLY):
        Hf = hourly(list(C.columns), C.index, db_path)
        Hf["hrv_rel"] = Hf.pop("hrv") / r.rolling(20).std()
        E.update(Hf)
    return {k: E[k] for k in need}


def _research_config():
    if ("PYTEST_CURRENT_TEST" in os.environ
            and os.path.normcase(os.path.abspath(MODEL_DIR)) == os.path.normcase(os.path.abspath(_DEFAULT_MODEL_DIR))):
        return {}
    p = os.path.join(MODEL_DIR, "research_config.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _effective_extra(market, target):
    cfg = _research_config()
    groups = (cfg.get("extra_groups") or {}).get(f"{market}:{target}")
    if groups is None:
        return EXTRA.get((market, target), [])
    gmap = {"RANGE": RANGE, "PERSIST": PERSIST, "VOLUME": VOLUME, "MOMENTS": MOMENTS,
            "LAGS": LAGS, "MICRO": MICRO, "IDIO": IDIO, "HOURLY": HOURLY, "COT": COT,
            "HITRATE": HITRATE, "FINRA": FINRA, "MOEX_MACRO": MOEX_MACRO,
            "HOURLY_INTRA": HOURLY_INTRA, "LEADLAG": LEADLAG, "CRYPTO_PERP": CRYPTO_PERP,
            "CRYPTO_MACRO": CRYPTO_MACRO, "VOL_SURFACE": VOL_SURFACE,
            "MOEX_MICRO": MOEX_MICRO, "CRYPTO_OFI": CRYPTO_OFI,
            "COT_PRO": COT_PRO, "MACRO_BETA": MACRO_BETA}
    cols, seen = [], set()
    for g in groups:
        for c in gmap.get(g, ()):
            if c not in seen:
                seen.add(c)
                cols.append(c)
    return cols


def columns(market):
    """Tree input columns of a market: the 18 v1 ranks, the market's v2/v3 inputs, market state + weekday."""
    extra = list(dict.fromkeys(
        c for t_ in parts(market) for c in _effective_extra(market, t_)
    ))
    return FEATS[:18] + sorted(extra) + FEATS[18:]


def target_cols(market, target):
    """Indices into columns(market) the trees of this target read."""
    keep = set(FEATS) | set(_effective_extra(market, target))
    return [k for k, c in enumerate(columns(market)) if c in keep]


def _tree_inputs(Ft, market):
    """(X_lgb, X_et) for a target's feature slice Ft = F[:, target_cols(market, t)]: keeps native NaN in ranked
    columns for LightGBM and neutral 0.5 median rank for ExtraTrees on non-FOREX markets (0.0 on state cols and FOREX)."""
    if market == "FOREX" or market not in HUBER_MARKETS:
        Fn = np.nan_to_num(Ft)
        return Fn, Fn
    X_lgb = Ft.copy()
    X_lgb[:, -6:] = np.nan_to_num(X_lgb[:, -6:], nan=0.0)
    X_et = X_lgb.copy()
    X_et[:, :-6] = np.nan_to_num(X_et[:, :-6], nan=0.5)
    return X_lgb, X_et


def _effective_w_tree(market=None, target=None):
    """Tree-vs-net blend weight, optionally tuned per (market, target) in research_config.json."""
    cfg = _research_config()
    if market and target:
        by_t = cfg.get("w_tree_by_target") or {}
        if f"{market}:{target}" in by_t:
            return float(by_t[f"{market}:{target}"])
    return float(cfg.get("w_tree", W_TREE))


def _blend_trees(p_l, p_e, p_h=None, p_cbh=None, p_cbc=None, market=None, target=None):
    """Weighted ensemble of tree heads down-weighting noisy ExtraTrees in favor of gradient-boosted heads."""
    if p_h is not None and p_cbh is not None and p_cbc is not None:
        tw = TREE_WEIGHTS
        if market and target:
            ov = (_research_config().get("tree_weights_by_target") or {}).get(f"{market}:{target}")
            if ov and len(ov) == 5:
                tw = tuple(float(x) for x in ov)
        w0, w1, w2, w3, w4 = tw
        return w0 * p_l + w1 * p_e + w2 * p_h + w3 * p_cbh + w4 * p_cbc
    if p_h is not None:
        return 0.45 * p_l + 0.10 * p_e + 0.45 * p_h
    return 0.80 * p_l + 0.20 * p_e


def _target_vols(p):
    """Causal 20-bar rolling standard deviation of each session leg (up to day i, before shift(-1))."""
    return {
        "overnight": p["on"].rolling(20, min_periods=10).std(),
        "intraday": p["id"].rolling(20, min_periods=10).std(),
        "day": p["r"].rolling(20, min_periods=10).std(),
    }


def features(p):
    """Wide factor frames (relative to the day's market mean), market state and the net input channels."""
    on, idr, r, M, C, V = p["on"], p["id"], p["r"], p["M"], p["C"], p["V"]
    xm = lambda X: X.sub(X.where(M).mean(axis=1), axis=0)
    roll = lambda X, n: X.rolling(n, min_periods=max(2, int(n * 0.8)))   # a local holiday must not blank the window
    F = {"on1": xm(on), "id1": xm(idr), "r1": xm(r)}
    for n in (5, 20, 60):
        F["on%d" % n], F["id%d" % n] = xm(roll(on, n).sum()), xm(roll(idr, n).sum())
    F["r5"], F["r21"] = xm(roll(r, 5).sum()), xm(roll(r, 21).sum())
    F["mom12_1"] = xm(r.shift(21).rolling(231, min_periods=180).sum())
    F["vol20"], F["vol60"] = np.log(roll(r, 20).std()), np.log(roll(r, 60).std())
    F["near52"] = C / C.rolling(250, min_periods=200).max()
    F["liq"] = np.log(V.rolling(20, min_periods=10).mean())
    F["gapvol20"] = np.log(roll(on.abs(), 20).mean() + 1e-6)
    F["onfrac60"] = roll(on, 60).sum() / (roll(r.abs(), 60).sum() + 1e-6)
    mk = r.where(M).mean(axis=1)
    cum = (1 + mk.fillna(0)).cumprod()
    ms = {"m_r1": mk, "m_r5": mk.rolling(5).sum(), "m_r21": mk.rolling(21).sum(),
          "m_vol20": np.log(mk.rolling(20).std()), "m_dd": np.log(cum / cum.rolling(250, min_periods=100).max())}
    liqz = (np.log(V) - np.log(V.rolling(20, min_periods=10).mean())).clip(-3, 3)
    ch = [F["on1"], F["id1"], F["r1"], pd.DataFrame({a: mk for a in C.columns}), F["r1"].abs(), liqz]
    if "H" in p:
        F.update(extra_frames(p))
    return F, ms, ch


FEATS = ["on1", "id1", "r1", "on5", "id5", "on20", "id20", "on60", "id60", "r5", "r21", "mom12_1", "vol20",
         "vol60", "near52", "liq", "gapvol20", "onfrac60", "m_r1", "m_r5", "m_r21", "m_vol20", "m_dd", "dow"]


def rows_at(F, ms, M, ch, ch_std, i, market=None):
    """(names, factor rows, net windows) of every name with data on day index i."""
    cols = np.where(M.iloc[i].to_numpy())[0]
    if i < hr.WIN or not len(cols):
        return cols, None, None
    ranked = [k for k in columns(market) if k not in FEATS[18:]] if market else FEATS[:18]
    rk = [F[k].iloc[i].where(M.iloc[i]).rank(pct=True).to_numpy()[cols] for k in ranked]
    st = [np.full(len(cols), ms[k].iloc[i]) for k in FEATS[18:23]] + [np.full(len(cols), M.index[i].dayofweek)]
    A = np.stack([(c.iloc[i - hr.WIN + 1:i + 1].to_numpy()[:, cols] / s) for c, s in zip(ch, ch_std)], -1)
    X = np.clip(np.nan_to_num(A.transpose(1, 0, 2)), -8, 8).astype(np.float32)
    return cols, np.stack(rk + st, 1), X


def _precompute_day_factors(F, ms, M, ch, ch_std, market=None):
    ranked = [k for k in columns(market) if k not in FEATS[18:]] if market else FEATS[:18]
    rk_2d = [F[k].where(M).rank(axis=1, pct=True).to_numpy(dtype=np.float32) for k in ranked]
    st_1d = [ms[k].to_numpy(dtype=np.float32) for k in FEATS[18:23]]
    dow_1d = M.index.dayofweek.to_numpy(dtype=np.float32)
    m_2d = M.to_numpy(dtype=bool)
    ch_arr = np.stack([(c.to_numpy(dtype=np.float32) / s) for c, s in zip(ch, ch_std)], -1)
    return m_2d, rk_2d, st_1d, dow_1d, ch_arr


def _fast_rows_at(m_2d, rk_2d, st_1d, dow_1d, ch_arr, i):
    cols = np.where(m_2d[i])[0]
    if i < hr.WIN or not len(cols):
        return cols, None, None
    n = len(cols)
    rk = [arr[i, cols] for arr in rk_2d]
    st = [np.full(n, arr[i], dtype=np.float32) for arr in st_1d] + [np.full(n, dow_1d[i], dtype=np.float32)]
    A = ch_arr[i - hr.WIN + 1:i + 1, cols, :]
    X = np.clip(np.nan_to_num(A.transpose(1, 0, 2)), -8, 8).astype(np.float32)
    return cols, np.stack(rk + st, 1), X


def targets(p):
    """Next bar's overnight / intraday / full move of every name."""
    return {"overnight": p["on"].shift(-1), "intraday": p["id"].shift(-1), "day": p["r"].shift(-1)}


# ---------------------------------------------------------------- training
def training_set(db_path, market, log=print):
    p = frames(db_path, market)
    F, ms, ch = features(p)
    T = targets(p)
    tvol = _target_vols(p)
    rel = {k: v.where(p["M"]).sub(v.where(p["M"]).median(axis=1), axis=0) for k, v in T.items()}
    ch_std = [float(np.nanstd(c.where(p["M"]).to_numpy())) or 1.0 for c in ch]
    m_2d, rk_2d, st_1d, dow_1d, ch_arr = _precompute_day_factors(F, ms, p["M"], ch, ch_std, market)
    rel_2d = {k: rel[k].to_numpy(dtype=np.float32) for k in TARGETS}
    tvol_2d = {k: tvol[k].to_numpy(dtype=np.float32) for k in TARGETS}
    absr_2d = T["day"].abs().to_numpy(dtype=np.float32)
    Fs, Xs, Ys, Yzs, R, D = [], [], [], [], [], []
    for i in range(hr.WIN, len(p["M"]) - 1):
        cols, f, X = _fast_rows_at(m_2d, rk_2d, st_1d, dow_1d, ch_arr, i)
        if f is None or len(cols) < 10:
            continue
        Fs.append(f)
        Xs.append(X)
        Ys.append(np.stack([rel_2d[k][i, cols] for k in TARGETS], 1))
        Yzs.append(np.stack([np.clip(rel_2d[k][i, cols] / (tvol_2d[k][i, cols] + 1e-4), -3.0, 3.0)
                             for k in TARGETS], 1))
        R.append(absr_2d[i, cols])
        D.append(np.full(len(cols), i))
    if log:
        log("  session split %s: %d rows" % (market, sum(len(x) for x in Fs)))
    return (np.concatenate(Fs).astype(np.float32), np.concatenate(Xs), np.concatenate(Ys),
            np.concatenate(Yzs).astype(np.float32), np.concatenate(R), p["M"].index[np.concatenate(D)], ch_std)


def refresh_rates(db_path=None, log=print):
    """Top up table cb_rates (date, cur, rate) with the BIS central-bank policy rates (daily, public), from 15 days
    before the newest stored date. A failed fetch leaves the table as it is."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        con.execute(f"CREATE TABLE IF NOT EXISTS {RATES_TABLE} (date TEXT, cur TEXT, rate REAL, PRIMARY KEY (date, cur))")
        last = con.execute(f"SELECT max(date) FROM {RATES_TABLE}").fetchone()[0]
    start = (pd.Timestamp(last) - pd.Timedelta(days=15)).date() if last else "2000-01-01"
    try:
        import net
        r = net.http_get(BIS_URL % ("+".join(BIS_AREA), start), timeout=(10, 120))
        status = int(getattr(r, "status_code", 200) or 200)
        body = getattr(r, "text", "") or ""
        if status != 200 or body.lstrip().startswith("<"):
            kind = f"HTTP {status}" if status != 200 else "HTML response"
            if log:
                log(
                    f"  session split: BIS policy-rates API unavailable ({kind}); "
                    f"keeping stored cb_rates through {last or 'empty'} (ffill)"
                )
            return
        d = pd.read_csv(io.StringIO(body), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    except Exception as exc:
        if log:
            reason = str(exc).replace("\n", " ")[:140]
            log(
                f"  session split: policy rates not refreshed ({reason}); "
                f"keeping stored cb_rates through {last or 'empty'} (ffill)"
            )
        return
    d["cur"] = d.REF_AREA.map(BIS_AREA)
    d = d.dropna(subset=["cur", "OBS_VALUE"])
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        con.executemany(f"INSERT OR REPLACE INTO {RATES_TABLE} VALUES (?,?,?)",
                        list(zip(d.TIME_PERIOD.astype(str), d.cur, d.OBS_VALUE.astype(float))))
        con.commit()


def rates(db_path=None):
    """Policy rates, date x currency, carried forward; empty when the table is missing."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            d = pd.read_sql(f"SELECT date, cur, rate FROM {RATES_TABLE}", con, parse_dates=["date"])
        except Exception:
            return pd.DataFrame()
    return d.pivot_table(index="date", columns="cur", values="rate", aggfunc="last").sort_index().ffill()


def currencies(C):
    """{currency: XUSD close} from the USD pairs (USDJPY inverted, so up = the currency stronger)."""
    out = {}
    for pair in C.columns:
        b, q = pair[:3], pair[3:]
        if q == "USD":
            out[b] = C[pair]
        elif b == "USD":
            out[q] = 1 / C[pair]
    return pd.DataFrame(out)


def currency_frames(p, db_path=None):
    """(ranked CUR_FEATS frames date x currency, daily log move) of the FOREX currencies."""
    X = currencies(p["C"])
    r = np.log(X / X.shift(1)).where(lambda v: v.abs() < 0.2)
    xm = lambda D: D.sub(D.mean(axis=1), axis=0)
    rt = rates(db_path)
    if "USD" in rt:
        rt = rt.shift(2)                                                 # a rate decision reaches the bars two days late
        rt = rt.reindex(rt.index.union(X.index)).ffill().reindex(X.index)
        carry = rt.reindex(columns=X.columns).sub(rt["USD"], axis=0)
    else:
        carry = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    F = {"r1": xm(r), "r5": xm(r.rolling(5).sum()), "r21": xm(r.rolling(21).sum()), "r63": xm(r.rolling(63).sum()),
         "mom12_1": xm(r.shift(21).rolling(231, min_periods=180).sum()), "vol20": np.log(r.rolling(20).std()),
         "vol60": np.log(r.rolling(60).std()), "near52": X / X.rolling(250, min_periods=200).max(),
         "low52": X / X.rolling(250, min_periods=200).min(), "skew60": r.rolling(60).skew(),
         "ac60": r.rolling(60).corr(r.shift(1)), "carry": carry, "carry_d3": carry.diff(63)}
    return {k: v.rank(axis=1, pct=True) for k, v in F.items()}, r


def currency_scores(ranks, day, booster):
    """{currency: P(beats the median currency next day)} on one day, USD at 0.5."""
    rows = pd.DataFrame({k: ranks[k].loc[day] for k in CUR_FEATS}).fillna(0.5)
    out = dict(zip(rows.index, booster.predict(rows[CUR_FEATS].to_numpy())))
    out["USD"] = 0.5
    return out


def pair_scores(names, cur):
    """Pair score = base currency's score minus the quote's (NaN when a currency has none)."""
    return np.array([cur.get(n[:3], np.nan) - cur.get(n[3:], np.nan) for n in names])


def _save_booster(m, path):
    with open(path, "w", encoding="utf-8") as fh:        # LightGBM cannot write to the non-ASCII repo path
        fh.write(m.booster_.model_to_string())


def _cs_z(vals):
    """Cross-sectional z-score `(v - mean) / std` clipped to `[-5, 5]` on one day's probabilities."""
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or not np.isfinite(v).any():
        return np.zeros(len(v), dtype=np.float32)
    mu = float(np.nanmean(v))
    sd = max(float(np.nanstd(v)), 1e-4)
    return np.clip((np.nan_to_num(v, nan=mu) - mu) / sd, -5.0, 5.0).astype(np.float32)


def train(db_path=None, log=print, markets=None):
    """Per market: LightGBM + ExtraTrees (+ volatility-scaled Huber + CatBoost heads) + the nets for every target its
    rules use, and the move-size model when a rule filters on it. Trees on the CPU while the nets train hr.NET_SLOTS at
    a time on the GPU."""
    from concurrent.futures import ThreadPoolExecutor

    import lightgbm as lgb
    import torch
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.ensemble import ExtraTreesClassifier
    os.makedirs(MODEL_DIR, exist_ok=True)
    target_markets = tuple(markets) if markets else MARKETS
    if "RUS" in target_markets:
        refresh_hourly(log)
    if "FOREX" in target_markets:
        refresh_rates(db_path, log)
    if "COMMOD" in target_markets:
        refresh_cot(db_path, log)
    existing_meta = _meta() if markets else None
    meta = {
        "trained": dt.date.today().isoformat(),
        "device": str(hr._device()),
        "version": VERSION,
        "markets": dict((existing_meta or {}).get("markets") or {}),
    }
    tjobs = max(1, hr.CORES - 1)
    for market in target_markets:
        F, X, Y, Yz, R, dates, ch_std = training_set(db_path or DB_PATH, market, log)
        S, norm = hr.scalars(X)
        Fn = np.nan_to_num(F)
        need = parts(market)
        va = dates >= dates.max() - pd.Timedelta(days=365)
        even = (pd.factorize(dates, sort=True)[0] % 2) == 0
        base = os.path.join(MODEL_DIR, market)

        def trees(t, y, yz, ok):
            X_lgb, X_et = _tree_inputs(F[:, target_cols(market, t)], market)
            lgb_ov = ((_research_config().get("lgb_params") or {}).get(f"{market}:{t}")) or {}
            _save_booster(lgb.LGBMClassifier(
                n_estimators=int(lgb_ov.get("n_estimators", 400)),
                learning_rate=float(lgb_ov.get("learning_rate", 0.03)),
                num_leaves=int(lgb_ov.get("num_leaves", 31)),
                min_child_samples=int(lgb_ov.get("min_child_samples", 2000)),
                subsample=float(lgb_ov.get("subsample", 0.7)),
                subsample_freq=1,
                colsample_bytree=float(lgb_ov.get("colsample_bytree", 0.7)),
                verbose=-1, n_jobs=tjobs).fit(X_lgb[ok], y[ok]), "%s_%s_lgb.txt" % (base, t))
            idx = np.where(ok)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=500, max_features=0.4,
                                      n_jobs=min(4, tjobs), random_state=7).fit(X_et[idx], y[idx])
            with open("%s_%s_et.pkl" % (base, t), "wb") as fh:
                pickle.dump(et, fh)
            if market in HUBER_MARKETS:
                ok_z = ok & ~np.isnan(yz)
                _save_booster(lgb.LGBMRegressor(objective="huber", alpha=1.0, n_estimators=400, learning_rate=0.03,
                                                num_leaves=31, min_child_samples=min(2000, max(20, int(ok_z.sum()) // 50)),
                                                subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                                n_jobs=tjobs).fit(X_lgb[ok_z], yz[ok_z]),
                              "%s_%s_hub.txt" % (base, t))
                cbh = CatBoostRegressor(loss_function="Huber:delta=1.0", iterations=500, learning_rate=0.04, depth=6,
                                        verbose=0, random_seed=3, allow_writing_files=False,
                                        thread_count=tjobs).fit(X_lgb[ok_z], yz[ok_z])
                with open("%s_%s_cbh.pkl" % (base, t), "wb") as fh:
                    pickle.dump(cbh, fh)
                cbc = CatBoostClassifier(iterations=500, learning_rate=0.04, depth=6, verbose=0, random_seed=4,
                                         allow_writing_files=False,
                                         thread_count=tjobs).fit(X_lgb[ok], y[ok].astype(int))
                with open("%s_%s_cbc.pkl" % (base, t), "wb") as fh:
                    pickle.dump(cbc, fh)

        def one_net(job):
            t, kind, s, y, ok = job
            tr, v = ok & ~va & even, ok & va & even
            if tr.sum() < 200 or v.sum() < 50:
                tr, v = ok & ~va, ok & va
            net = hr._fit_net(kind, X[tr], S[tr], y[tr], X[v], S[v], y[v], s)
            torch.save({k: w.cpu() for k, w in net.state_dict().items()}, "%s_%s_%s%d.pt" % (base, t, kind, s))

        jobs = []
        with ThreadPoolExecutor(1) as tree_pool:
            futs = []
            for t in need:
                k = TARGETS.index(t)
                ok = ~np.isnan(Y[:, k]) & (Y[:, k] != 0)
                y = (Y[:, k] > 0).astype(np.float32)
                futs.append(tree_pool.submit(trees, t, y, Yz[:, k], ok))
                jobs += [(t, kind, s, y, ok) for kind in ("tf", "gru") for s in SEEDS]
            ok_r = ~np.isnan(R)
            futs.append(tree_pool.submit(lambda: _save_booster(lgb.LGBMRegressor(
                n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=1000, subsample=0.7,
                subsample_freq=1, verbose=-1, n_jobs=max(1, hr.CORES - 1)).fit(Fn[ok_r], np.log(R[ok_r] + 1e-4)),
                base + "_size.txt")))
            with ThreadPoolExecutor(hr.NET_SLOTS) as net_pool:
                list(net_pool.map(one_net, jobs))
            for f_ in futs:
                f_.result()
        if market == "FOREX":
            ranks, r_cur = currency_frames(frames(db_path or DB_PATH, market), db_path)
            y = r_cur.shift(-1)
            L = pd.DataFrame({k: ranks[k].stack(dropna=False) for k in CUR_FEATS})
            L["y"] = y.sub(y.median(axis=1), axis=0).stack(dropna=False)
            L = L[L.r1.notna() & L.y.notna() & (L.y != 0)]
            _save_booster(lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                                             subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                             n_jobs=max(1, hr.CORES - 1)).fit(L[CUR_FEATS].fillna(0.5), L.y > 0),
                          base + "_cur_lgb.txt")
        meta["markets"][market] = {"rows": len(F), "last_day": str(dates.max().date()), "ch_std": ch_std,
                                   "norm_mean": norm[0].tolist(), "norm_std": norm[1].tolist()}
        if log:
            log("  session split %s trained (%s)" % (market, ", ".join(need)))
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)


OOF_SPLITS = [(2013, 2015, 2016, 2019), (2016, 2018, 2019, 2022), (2019, 2021, 2022, 2026)]
OOF_SPLITS_CRYPTO = [(2019, 2020, 2021, 2022), (2021, 2022, 2023, 2024), (2023, 2024, 2025, 2026)]


def oof_path(market, target="day"):
    return os.path.join(MODEL_DIR, "oof_%s_%s.pkl" % (target, market))


def build_oof(db_path=None, log=print, markets=None):
    """Walk-forward history of every market's DAY probability, rank `q`, and standardized `z`, every day, for
    train_timing --signal session: the same assembly as the live models (LightGBM + ExtraTrees + Huber + CatBoost +
    Transformer + GRU on the target's columns, plus walk-forward cur_lgb on FOREX), fitted on the years before each
    test block and scoring only the block, so the timing policy learns on what the model would have said then. Nets
    train on every 2nd day as in train(). Writes MODEL_DIR/oof_day_<MARKET>.pkl = DataFrame(date, asset, prob, q, z)."""
    import lightgbm as lgb
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.ensemble import ExtraTreesClassifier
    os.makedirs(MODEL_DIR, exist_ok=True)
    tjobs = max(1, hr.CORES - 1)
    for market in markets or MARKETS:
        p = frames(db_path or DB_PATH, market)
        F, ms, ch = features(p)
        rel = targets(p)["day"].where(p["M"])
        rel = rel.sub(rel.median(axis=1), axis=0)
        dvol = _target_vols(p)["day"]
        ch_std = [float(np.nanstd(c.where(p["M"]).to_numpy())) or 1.0 for c in ch]
        m_2d, rk_2d, st_1d, dow_1d, ch_arr = _precompute_day_factors(F, ms, p["M"], ch, ch_std, market)
        rel_2d = rel.to_numpy(dtype=np.float32)
        dvol_2d = dvol.to_numpy(dtype=np.float32)
        tcols = target_cols(market, "day")
        Fs, Xs, Y, Yz, D, N = [], [], [], [], [], []
        for i in range(hr.WIN, len(p["M"]) - 1):
            cols, f, X = _fast_rows_at(m_2d, rk_2d, st_1d, dow_1d, ch_arr, i)
            if f is None or len(cols) < 10:
                continue
            Fs.append(f[:, tcols].astype(np.float32))
            Xs.append(X)
            r_row = rel_2d[i, cols]
            Y.append(r_row)
            Yz.append(np.clip(r_row / (dvol_2d[i, cols] + 1e-4), -3.0, 3.0).astype(np.float32))
            D.append(np.full(len(cols), i))
            N.append(p["C"].columns[cols].to_numpy())
        Fraw, X, y, yz = np.concatenate(Fs), np.concatenate(Xs), np.concatenate(Y), np.concatenate(Yz)
        X_lgb, X_et = _tree_inputs(Fraw, market)
        dates, names = p["M"].index[np.concatenate(D)], np.concatenate(N)
        S, _ = hr.scalars(X)
        yr, even = dates.year.to_numpy(), (pd.factorize(dates, sort=True)[0] % 2) == 0
        ok, yb = ~np.isnan(y) & (y != 0), (y > 0).astype(np.float32)
        P = np.full(len(y), np.nan, np.float32)
        Q = np.full(len(y), np.nan, np.float32)
        cur_ranks, r_cur = currency_frames(p, db_path) if market == "FOREX" else (None, None)
        cur_L = None
        if market == "FOREX":
            yc = r_cur.shift(-1)
            cur_L = pd.DataFrame({k: cur_ranks[k].stack(dropna=False) for k in CUR_FEATS})
            cur_L["y"] = yc.sub(yc.median(axis=1), axis=0).stack(dropna=False)
            cur_L = cur_L[cur_L.r1.notna() & cur_L.y.notna() & (cur_L.y != 0)].reset_index()
            cur_L.columns = ["date", "cur", *CUR_FEATS, "y"]
            cur_L["yr"] = pd.to_datetime(cur_L["date"]).dt.year
        for a, b, c, d in OOF_SPLITS_CRYPTO if market == "CRYPTO" else OOF_SPLITS:
            tr, va, te = ok & (yr <= a), ok & (yr > a) & (yr <= b), (yr >= c) & (yr <= d)
            trva = tr | va
            if trva.sum() < 1000 or not te.any():
                continue
            pl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                    min_child_samples=min(2000, trva.sum() // 50), subsample=0.7, subsample_freq=1,
                                    colsample_bytree=0.7, verbose=-1, n_jobs=tjobs
                                    ).fit(X_lgb[trva], yb[trva]).predict_proba(X_lgb[te])[:, 1]
            idx = np.where(trva)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            pe = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=min(500, len(idx) // 200), max_features=0.4,
                                      n_jobs=min(4, tjobs), random_state=7
                                      ).fit(X_et[idx], yb[idx]).predict_proba(X_et[te])[:, 1]
            if market in HUBER_MARKETS:
                ok_z = trva & ~np.isnan(yz)
                ph = ndtr(lgb.LGBMRegressor(
                    objective="huber", alpha=1.0, n_estimators=400, learning_rate=0.03, num_leaves=31,
                    min_child_samples=min(2000, max(20, int(ok_z.sum()) // 50)), subsample=0.7, subsample_freq=1,
                    colsample_bytree=0.7, verbose=-1, n_jobs=tjobs
                ).fit(X_lgb[ok_z], yz[ok_z]).predict(X_lgb[te]))
                pcbh = ndtr(CatBoostRegressor(
                    loss_function="Huber:delta=1.0", iterations=500, learning_rate=0.04, depth=6, verbose=0,
                    random_seed=3, allow_writing_files=False, thread_count=tjobs
                ).fit(X_lgb[ok_z], yz[ok_z]).predict(X_lgb[te]))
                pcbc = CatBoostClassifier(
                    iterations=500, learning_rate=0.04, depth=6, verbose=0, random_seed=4,
                    allow_writing_files=False, thread_count=tjobs
                ).fit(X_lgb[trva], yb[trva].astype(int)).predict_proba(X_lgb[te])[:, 1]
                ptree = _blend_trees(pl, pe, ph, pcbh, pcbc, market=market, target="day")
            else:
                ptree = _blend_trees(pl, pe, market=market, target="day")
            trn, van = tr & even, va & even
            nets = [hr._pred_net(hr._fit_net(kind, X[trn], S[trn], yb[trn], X[van], S[van], yb[van], s), X[te], S[te])
                    for kind in ("tf", "gru") for s in SEEDS]
            w_tree = _effective_w_tree(market, "day")
            prob_te = w_tree * ptree + (1.0 - w_tree) * np.mean(nets, 0)
            if market == "FOREX" and cur_L is not None:
                tr_c = cur_L[cur_L.yr <= b]
                if len(tr_c) >= 100:
                    m_cur = lgb.LGBMClassifier(
                        n_estimators=400, learning_rate=0.03, num_leaves=15,
                        min_child_samples=min(300, max(20, len(tr_c) // 30)), subsample=0.7, subsample_freq=1,
                        colsample_bytree=0.7, verbose=-1, n_jobs=tjobs
                    ).fit(tr_c[CUR_FEATS].fillna(0.5), tr_c.y > 0)
                    te_days = pd.Index(dates[te]).unique()
                    cur_by_day = {day: currency_scores(cur_ranks, day, m_cur.booster_)
                                  for day in te_days if day in cur_ranks["r1"].index}
                    ps = np.array([pair_scores([nm], cur_by_day[dy])[0] if dy in cur_by_day else np.nan
                                   for dy, nm in zip(dates[te], names[te])])
                    d_te = dates[te]
                    rk_p = pd.Series(prob_te).groupby(d_te).rank(pct=True).to_numpy()
                    rk_c = pd.Series(ps).groupby(d_te).rank(pct=True).fillna(0.5).to_numpy()
                    Q[te] = pd.Series((rk_p + rk_c) / 2).groupby(d_te).rank(pct=True).to_numpy()
                    P[te] = np.where(np.isfinite(ps), (prob_te + (0.5 + 0.5 * ps)) / 2, prob_te).astype(np.float32)
                else:
                    P[te] = prob_te
                    Q[te] = pd.Series(prob_te).groupby(dates[te]).rank(pct=True).to_numpy()
            else:
                P[te] = prob_te
                Q[te] = pd.Series(prob_te).groupby(dates[te]).rank(pct=True).to_numpy()
            if log:
                log("  session split %s day walk-forward %d-%d done" % (market, c, d))
        out = pd.DataFrame({"date": dates, "asset": names, "prob": P, "q": Q}).dropna(subset=["prob"])
        g_dt = out.groupby("date")["prob"]
        mu = g_dt.transform("mean")
        sd = g_dt.transform("std").replace(0, np.nan).fillna(1e-4).clip(lower=1e-4)
        out["z"] = ((out["prob"] - mu) / sd).clip(-5.0, 5.0).astype(np.float32)
        out.to_pickle(oof_path(market))
        if log:
            log("  session split %s: %d walk-forward day rows -> %s" % (market, len(out), oof_path(market)))


def build_oof_overnight(db_path=None, log=print, markets=None):
    """Causal walk-forward tree-ensemble history for `overnight` across markets that model overnight."""
    import lightgbm as lgb
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.ensemble import ExtraTreesClassifier
    os.makedirs(MODEL_DIR, exist_ok=True)
    tjobs = max(1, hr.CORES - 1)
    for market in markets or MARKETS:
        if "overnight" not in parts(market):
            continue
        p = frames(db_path or DB_PATH, market)
        F, ms, ch = features(p)
        rel = targets(p)["overnight"].where(p["M"])
        rel = rel.sub(rel.median(axis=1), axis=0)
        dvol = _target_vols(p)["overnight"]
        ch_std = [float(np.nanstd(c.where(p["M"]).to_numpy())) or 1.0 for c in ch]
        m_2d, rk_2d, st_1d, dow_1d, ch_arr = _precompute_day_factors(F, ms, p["M"], ch, ch_std, market)
        rel_2d = rel.to_numpy(dtype=np.float32)
        dvol_2d = dvol.to_numpy(dtype=np.float32)
        tcols = target_cols(market, "overnight")
        Fs, Y, Yz, D, N = [], [], [], [], []
        for i in range(hr.WIN, len(p["M"]) - 1):
            cols, f, _ = _fast_rows_at(m_2d, rk_2d, st_1d, dow_1d, ch_arr, i)
            if f is None or len(cols) < 10:
                continue
            Fs.append(f[:, tcols].astype(np.float32))
            r_row = rel_2d[i, cols]
            Y.append(r_row)
            Yz.append(np.clip(r_row / (dvol_2d[i, cols] + 1e-4), -3.0, 3.0).astype(np.float32))
            D.append(np.full(len(cols), i))
            N.append(p["C"].columns[cols].to_numpy())
        Fraw, y, yz = np.concatenate(Fs), np.concatenate(Y), np.concatenate(Yz)
        X_lgb, X_et = _tree_inputs(Fraw, market)
        dates, names = p["M"].index[np.concatenate(D)], np.concatenate(N)
        yr = dates.year.to_numpy()
        ok, yb = ~np.isnan(y) & (y != 0), (y > 0).astype(np.float32)
        P = np.full(len(y), np.nan, np.float32)
        Q = np.full(len(y), np.nan, np.float32)
        splits = OOF_SPLITS_CRYPTO if market == "CRYPTO" else OOF_SPLITS
        for a, b, c, d in splits:
            trva, te = ok & (yr <= b), (yr >= c) & (yr <= d)
            if trva.sum() < 1000 or not te.any():
                continue
            pl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                    min_child_samples=min(2000, trva.sum() // 50), subsample=0.7, subsample_freq=1,
                                    colsample_bytree=0.7, verbose=-1, n_jobs=tjobs
                                    ).fit(X_lgb[trva], yb[trva]).predict_proba(X_lgb[te])[:, 1]
            idx = np.where(trva)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            pe = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=min(500, len(idx) // 200), max_features=0.4,
                                      n_jobs=min(4, tjobs), random_state=7
                                      ).fit(X_et[idx], yb[idx]).predict_proba(X_et[te])[:, 1]
            if market in HUBER_MARKETS:
                ok_z = trva & ~np.isnan(yz)
                ph = ndtr(lgb.LGBMRegressor(
                    objective="huber", alpha=1.0, n_estimators=400, learning_rate=0.03, num_leaves=31,
                    min_child_samples=min(2000, max(20, int(ok_z.sum()) // 50)), subsample=0.7, subsample_freq=1,
                    colsample_bytree=0.7, verbose=-1, n_jobs=tjobs
                ).fit(X_lgb[ok_z], yz[ok_z]).predict(X_lgb[te]))
                pcbh = ndtr(CatBoostRegressor(
                    loss_function="Huber:delta=1.0", iterations=500, learning_rate=0.04, depth=6, verbose=0,
                    random_seed=3, allow_writing_files=False, thread_count=tjobs
                ).fit(X_lgb[ok_z], yz[ok_z]).predict(X_lgb[te]))
                pcbc = CatBoostClassifier(
                    iterations=500, learning_rate=0.04, depth=6, verbose=0, random_seed=4,
                    allow_writing_files=False, thread_count=tjobs
                ).fit(X_lgb[trva], yb[trva].astype(int)).predict_proba(X_lgb[te])[:, 1]
                ptree = _blend_trees(pl, pe, ph, pcbh, pcbc, market=market, target="overnight")
            else:
                ptree = _blend_trees(pl, pe, market=market, target="overnight")
            P[te] = ptree.astype(np.float32)
            Q[te] = pd.Series(ptree).groupby(dates[te]).rank(pct=True).to_numpy()
            if log:
                log("  session split %s overnight walk-forward %d-%d done" % (market, c, d))
        out = pd.DataFrame({"date": dates, "asset": names, "prob": P, "q": Q}).dropna(subset=["prob"])
        g_dt = out.groupby("date")["prob"]
        mu = g_dt.transform("mean")
        sd = g_dt.transform("std").replace(0, np.nan).fillna(1e-4).clip(lower=1e-4)
        out["z"] = ((out["prob"] - mu) / sd).clip(-5.0, 5.0).astype(np.float32)
        out_p = oof_path(market, "overnight")
        out.to_pickle(out_p)
        if log:
            log("  session split %s: %d walk-forward overnight rows -> %s" % (market, len(out), out_p))


def _meta():
    try:
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def stale(meta=None):
    meta = meta if meta is not None else _meta()
    return (meta is None or meta.get("version", 1) != VERSION
            or (dt.date.today() - dt.date.fromisoformat(meta["trained"])).days > REFIT_DAYS
            or any(not os.path.exists(os.path.join(MODEL_DIR, "%s_%s_lgb.txt" % (m, t)))
                   or (m in HUBER_MARKETS and (
                       not os.path.exists(os.path.join(MODEL_DIR, "%s_%s_hub.txt" % (m, t)))
                       or not os.path.exists(os.path.join(MODEL_DIR, "%s_%s_cbh.pkl" % (m, t)))
                       or not os.path.exists(os.path.join(MODEL_DIR, "%s_%s_cbc.pkl" % (m, t)))
                   ))
                   for m in MARKETS for t in parts(m)))


def refresh_hourly(log=print):
    """Top up the RUS names' MOEX hourly bars in intraday.db (intraday_fetch writes only there). A failed fetch
    leaves the store as it is: those names' hourly inputs then read as missing for the day."""
    if not any(m_ == "RUS" and set(v) & set(HOURLY) for (m_, _), v in EXTRA.items()):
        return
    try:
        import intraday_fetch
        names = [a for a, g in hr.members().items() if g == "RUS"]
        out = intraday_fetch.fetch_all(names, mode="top_up", db_path=INTRA_DB, log=lambda *a: None)
        bad = sum(1 for v in out.values() if v.startswith("error"))
        if log and bad:
            log("  session split: hourly bars failed for %d of %d RUS names" % (bad, len(names)))
    except Exception as exc:
        if log:
            log("  session split: hourly top-up failed (%s)" % exc)


# ---------------------------------------------------------------- today
def _bar_filter_context(p, F, ms, cols, Fn, i, sz_model=None):
    """Causal per-asset and market-regime features at bar `i` used by `apply_rules`."""
    from core import timing_policy as tp
    vol = ms["m_vol20"].iloc[max(0, i - 249):i + 1]                  # trailing 250-bar window (window-invariant)
    calm = bool(vol.rank(pct=True).iloc[-1] < 1 / 3) if vol.notna().sum() >= 60 else False
    size_q = (pd.Series(sz_model.predict(Fn)).rank(pct=True).to_numpy()
              if sz_model is not None else np.full(len(cols), np.nan))
    c_tail = p["C"].iloc[max(0, i - 30):i + 1, cols]
    rsi2_vals = np.array([
        float(tp.session_rsi2(c_tail.iloc[:, j].dropna()).iloc[-1])
        if c_tail.iloc[:, j].notna().sum() > 1 else 50.0
        for j in range(len(cols))
    ], dtype=float)
    return {
        "calm": calm,
        "size_q": size_q,
        "clv1": F["clv1"].iloc[i, cols].to_numpy(),
        "r1": p["r"].iloc[i, cols].to_numpy(),
        "on1": p["on"].iloc[i, cols].to_numpy(),
        "id1": p["id"].iloc[i, cols].to_numpy(),
        "mk1": float(ms["m_r1"].iloc[i]),
        "mk5": float(ms["m_r5"].iloc[i]),
        "rsi2": rsi2_vals,
    }


def _score_today_cache_key(db_path, meta):
    """Freshness key for score_today() snapshot: invalidated by new market bars or model meta change,
    not by unrelated writes to prediction_log / level_log / recommendation_log."""
    db_file = os.path.abspath(str(db_path or DB_PATH))
    bellwethers = ("sp500", "imoex", "btc", "eurusd", "gold", "dax")
    bar_sig = []
    tbl_count = 0
    try:
        with closing(sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=10.0)) as con:
            tbl_count = int(
                con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0] or 0
            )
            for tbl in bellwethers:
                try:
                    row = con.execute(f'SELECT MAX(Date), COUNT(*) FROM "{tbl}"').fetchone()
                    bar_sig.append((tbl, row[0] if row else None, int(row[1] or 0) if row else 0))
                except sqlite3.Error:
                    bar_sig.append((tbl, None, 0))
    except Exception:
        bar_sig.append(("fallback_mtime", round(os.path.getmtime(db_file), 3) if os.path.exists(db_file) else 0.0, 0))
    try:
        import config
        map_len = len(config.FULL_ASSET_MAP)
    except Exception:
        map_len = 0
    meta_path = os.path.join(MODEL_DIR, "meta.json")
    try:
        meta_mt = round(os.path.getmtime(meta_path), 3) if os.path.exists(meta_path) else 0.0
    except OSError:
        meta_mt = 0.0
    return (
        db_file,
        tuple(bar_sig),
        tbl_count,
        map_len,
        dt.date.today().isoformat(),
        meta_mt,
        int((meta or {}).get("version", VERSION)),
    )


def _score_one_market(market, db_path, meta, start):
    """Score one market's latest full bar across all parts."""
    import lightgbm as lgb
    import torch

    mm = meta["markets"].get(market) if meta else None
    p = frames(db_path or DB_PATH, market, start) if mm else None
    if p is None:
        return []
    F, ms, ch = features(p)
    n = p["M"].sum(axis=1)
    if n.empty:
        return []
    idx_candidates = np.where(n >= 0.5 * n.iloc[-60:].max())[0]
    if len(idx_candidates) == 0:
        return []
    i = int(idx_candidates[-1])          # the newest day most names share
    cols, f, X = rows_at(F, ms, p["M"], ch, mm["ch_std"], i, market)
    if f is None or len(cols) < 10:
        return []
    Fn = np.nan_to_num(f)
    S, _ = hr.scalars(X, (np.array(mm["norm_mean"]), np.array(mm["norm_std"])))
    base = os.path.join(MODEL_DIR, market)
    sz_model = None
    if os.path.exists(base + "_size.txt"):
        with open(base + "_size.txt", encoding="utf-8") as fh:
            sz_model = lgb.Booster(model_str=fh.read())
    ctx = _bar_filter_context(p, F, ms, cols, Fn, i, sz_model)

    cur_scores_pair = None
    if market == "FOREX" and os.path.exists(base + "_cur_lgb.txt"):
        with open(base + "_cur_lgb.txt", encoding="utf-8") as fh:
            cur = currency_scores(currency_frames(p, db_path)[0], p["M"].index[i], lgb.Booster(model_str=fh.read()))
        cur_scores_pair = pair_scores(p["C"].columns[cols], cur)

    mkt_out = []
    for t in parts(market):
        if not os.path.exists("%s_%s_lgb.txt" % (base, t)):
            continue                                               # a part added after the last fit: [SS] refits
        X_lgb, X_et = _tree_inputs(f[:, target_cols(market, t)], market)
        with open("%s_%s_lgb.txt" % (base, t), encoding="utf-8") as fh:
            p_l = lgb.Booster(model_str=fh.read()).predict(X_lgb)
        with open("%s_%s_et.pkl" % (base, t), "rb") as fh:
            p_e = pickle.load(fh).predict_proba(X_et)[:, 1]
        hub_path = "%s_%s_hub.txt" % (base, t)
        cbh_path = "%s_%s_cbh.pkl" % (base, t)
        cbc_path = "%s_%s_cbc.pkl" % (base, t)
        if market in HUBER_MARKETS and os.path.exists(hub_path):
            with open(hub_path, encoding="utf-8") as fh:
                p_h = ndtr(lgb.Booster(model_str=fh.read()).predict(X_lgb))
            if os.path.exists(cbh_path) and os.path.exists(cbc_path):
                with open(cbh_path, "rb") as fh:
                    p_cbh = ndtr(pickle.load(fh).predict(X_lgb))
                with open(cbc_path, "rb") as fh:
                    p_cbc = pickle.load(fh).predict_proba(X_lgb)[:, 1]
                ptree = _blend_trees(p_l, p_e, p_h, p_cbh, p_cbc, market=market, target=t)
            else:
                ptree = _blend_trees(p_l, p_e, p_h, market=market, target=t)
        else:
            ptree = _blend_trees(p_l, p_e, market=market, target=t)
        nets = []
        for kind in ("tf", "gru"):
            for s in SEEDS:
                net = hr._make(kind, S.shape[1])
                pt_path = "%s_%s_%s%d.pt" % (base, t, kind, s)
                try:
                    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
                except TypeError:
                    sd = torch.load(pt_path, map_location="cpu")
                net.load_state_dict(sd)
                nets.append(hr._pred_net(net.eval(), X, S))
        w_tree = _effective_w_tree(market, t)
        prob = w_tree * ptree + (1.0 - w_tree) * np.mean(nets, 0)
        rank_of = prob
        if cur_scores_pair is not None:
            ps = cur_scores_pair
            rk = lambda v: pd.Series(v).rank(pct=True).fillna(0.5).to_numpy()
            rank_of = (rk(prob) + rk(ps)) / 2
            prob = np.where(np.isfinite(ps), (prob + (0.5 + 0.5 * ps)) / 2, prob)
        mkt_out.append(pd.DataFrame({"date": p["M"].index[i], "market": market, "target": t,
                                     "asset": p["C"].columns[cols], "prob": prob,
                                     "q": pd.Series(rank_of).rank(pct=True).to_numpy(),
                                     "z": _cs_z(prob), "size_q": ctx["size_q"], "calm": ctx["calm"],
                                     "clv1": ctx["clv1"], "r1": ctx["r1"], "on1": ctx["on1"],
                                     "id1": ctx["id1"], "mk1": ctx["mk1"], "mk5": ctx["mk5"], "rsi2": ctx["rsi2"]}))
    return mkt_out


def score_today(db_path=None, use_cache=True):
    """DataFrame (date, market, target, asset, prob, q, z, size_q, calm, ...) for every market's latest full day."""
    meta = _meta()
    if meta and meta.get("version", 1) != VERSION:
        return pd.DataFrame()                                          # models of another input set: refit first

    target_db = db_path or DB_PATH
    cache_path = os.path.join(os.path.dirname(os.path.abspath(str(target_db))), "_session_score_today_cache.pkl")
    cache_key = None if "PYTEST_CURRENT_TEST" in os.environ else _score_today_cache_key(target_db, meta)
    if use_cache and cache_key is not None:
        try:
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as fh:
                    blob = pickle.load(fh)
                if isinstance(blob, dict) and blob.get("key") == cache_key and isinstance(blob.get("df"), pd.DataFrame):
                    return blob["df"].copy()
        except Exception:
            pass

    start = pd.Timestamp(dt.date.today()) - pd.Timedelta(days=HISTORY_DAYS)
    out = []
    for market in MARKETS:
        out.extend(_score_one_market(market, target_db, meta, start))

    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    ov_sub = res[res.target == "overnight"][["date", "market", "asset", "z"]].rename(columns={"z": "z_ov"})
    final = res.merge(ov_sub, on=["date", "market", "asset"], how="left") if not ov_sub.empty else res
    if cache_key is not None:
        tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                pickle.dump({"key": cache_key, "df": final}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
    return final


def apply_rules(today):
    """The calls of RULES on a score_today frame: list of (date, market, target, asset, side, prob, q)."""
    calls = []
    cfg = _research_config()
    overrides = cfg.get("rule_overrides") or {}
    extra_rules = [tuple(r) for r in (cfg.get("extra_rules") or []) if len(r) == 4]
    active_rules = list(RULES) + [r for r in extra_rules if r not in RULES]
    for market, t, side, flt in active_rules:
        d = today[(today.market == market) & (today.target == t)]
        if d.empty:
            continue
        ov = overrides.get(f"{market}:{t}:{side}") or {}
        if ov.get("enabled") is False:
            continue
        top = float(ov.get("top", RULE_TOP.get((market, t, side), TOP)))
        if top <= 0:
            continue
        eflt = ov.get("filter", flt)
        pick = d.q > 1 - top if side == "BUY" else d.q <= top
        if eflt == "small_move":
            pick &= d.size_q < 1 / 3
        elif eflt == "big_move":
            pick &= d.size_q > 2 / 3
        elif eflt == "calm_market":
            pick &= d.calm.astype(bool)
        elif eflt == "not_calm":
            pick &= ~d.calm.astype(bool)
        elif eflt == "calm_small":
            pick &= d.calm.astype(bool) & (d.size_q < 0.5)
        elif eflt == "clv_hi" and "clv1" in d.columns:
            pick &= d.clv1 >= 0.70
        elif eflt == "clv_lo" and "clv1" in d.columns:
            pick &= d.clv1 <= 0.30
        elif eflt == "r1_pos" and "r1" in d.columns:
            pick &= d.r1 > 0
        elif eflt == "r1_neg" and "r1" in d.columns:
            pick &= d.r1 < 0
        elif eflt == "mk1_neg" and "mk1" in d.columns:
            pick &= d.mk1 < 0
        elif eflt == "mk5_neg" and "mk5" in d.columns:
            pick &= d.mk5 < 0
        elif eflt == "small_on1_pos" and "on1" in d.columns:
            pick &= (d.size_q < 1 / 3) & (d.on1 > 0)
        elif eflt == "small_r1_neg" and "r1" in d.columns:
            pick &= (d.size_q < 1 / 3) & (d.r1 < 0)
        elif eflt == "small_clv_lo" and "clv1" in d.columns:
            pick &= (d.size_q < 1 / 3) & (d.clv1 <= 0.30)
        elif eflt == "gap_up_fade" and {"on1", "id1", "clv1"} <= set(d.columns):
            pick &= (d.on1 > 0.005) & (d.id1 < 0.0) & (d.clv1 >= 0.75)
        elif eflt == "mk5_pos_os" and {"mk5", "rsi2"} <= set(d.columns):
            pick &= (d.mk5 > 0) & (d.rsi2.fillna(50.0) <= 25.0)
        elif eflt == "mk5_neg_ob" and {"mk5", "rsi2"} <= set(d.columns):
            pick &= (d.mk5 < 0) & (d.rsi2.fillna(50.0) >= 75.0)
        elif eflt == "mk1_neg_clv_hi" and {"mk1", "clv1"} <= set(d.columns):
            pick &= (d.mk1 < 0) & (d.clv1 >= 0.70)
        elif eflt == "mk1_pos_clv_lo" and {"mk1", "clv1"} <= set(d.columns):
            pick &= (d.mk1 > 0) & (d.clv1 <= 0.30)
        elif eflt == "clv_hi_ob" and {"clv1", "rsi2"} <= set(d.columns):
            pick &= (d.clv1 >= 0.75) & (d.rsi2.fillna(50.0) >= 75.0)
        elif eflt == "clv_lo_os" and {"clv1", "rsi2"} <= set(d.columns):
            pick &= (d.clv1 <= 0.25) & (d.rsi2.fillna(50.0) <= 25.0)
        elif eflt == "calm_lv45":
            pick &= d.calm.astype(bool) & (d.size_q <= 0.45)
        elif eflt == "r1_neg_lv50" and "r1" in d.columns:
            pick &= (d.r1 < 0) & (d.size_q <= 0.50)
        elif eflt == "r1_pos_lv50" and "r1" in d.columns:
            pick &= (d.r1 > 0) & (d.size_q <= 0.50)
        elif eflt == "on1_pos_lv50" and "on1" in d.columns:
            pick &= (d.on1 > 0) & (d.size_q <= 0.50)
        if ov.get("min_z") is not None and "z" in d.columns:
            pick &= d.z.abs() >= float(ov["min_z"])
        if ov.get("max_rsi2") is not None and "rsi2" in d.columns and side == "BUY":
            pick &= d.rsi2.fillna(50.0) <= float(ov["max_rsi2"])
        if ov.get("min_rsi2") is not None and "rsi2" in d.columns and side == "SELL":
            pick &= d.rsi2.fillna(50.0) >= float(ov["min_rsi2"])
        if ov.get("ov_agree") and "z_ov" in d.columns:
            pick &= (d.z_ov.fillna(0.0) >= -0.25) if side == "BUY" else (d.z_ov.fillna(0.0) <= 0.25)
        calls += [(str(pd.Timestamp(r.date).date()), market, t, r.asset, side, float(r.prob), float(r.q))
                  for r in d[pick].itertuples()]
    return calls


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, "
                "prob REAL, q REAL, written_at TEXT, PRIMARY KEY (date, target, asset))")
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE_ALL} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, "
                "prob REAL, q REAL, strong INTEGER, written_at TEXT, PRIMARY KEY (date, target, asset))")


def _calibrator():
    if ("PYTEST_CURRENT_TEST" in os.environ
            and os.path.normcase(os.path.abspath(MODEL_DIR)) == os.path.normcase(os.path.abspath(_DEFAULT_MODEL_DIR))):
        return {}
    p = os.path.join(MODEL_DIR, "calibrator.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _daily_calibrator_series(p, market, macro_cache=None):
    """Causal daily market-regime series and per-stock auxiliary matrices up to each bar index."""
    from core import timing_policy as tp
    M = p["M"]
    idx = M.index
    ds_arr = np.asarray(idx.strftime("%Y-%m-%d"))
    r = p["r"].where(M)
    on = p["on"].where(M)
    idr = p["id"].where(M)
    rng = (p["H"] - p["L"]).where(lambda v: v > 0)
    clv1 = ((p["C"] - p["L"]) / rng).where(M).fillna(0.5)
    clv5 = clv1.rolling(5, min_periods=2).mean().fillna(0.5)

    delta = p["C"].diff()
    gain = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi2_mat = (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0) / 100.0

    mk_r1 = r.mean(axis=1).fillna(0.0)
    mk_r3 = mk_r1.rolling(3, min_periods=1).sum()
    mk_on1 = on.mean(axis=1).fillna(0.0)
    mk_id1 = idr.mean(axis=1).fillna(0.0)
    mk_ibs1 = clv1.mean(axis=1).fillna(0.5) - 0.5
    mk_ibs3 = mk_ibs1.rolling(3, min_periods=1).mean()
    mk_rsi2 = tp.session_rsi2(np.exp(mk_r1.cumsum())) / 100.0 - 0.5

    ru_eve_mk = pd.Series(0.0, index=idx)
    if market == "RUS":
        try:
            Hf = hourly(list(p["C"].columns), idx, p.get("db_path") if isinstance(p, dict) else None)
            ru_eve_mk = Hf["eve"].where(M).mean(axis=1).fillna(0.0)
        except Exception:
            pass

    mac_df, mac_lag1, eu_r1, us_r1, us_r1_lag1 = macro_cache or (
        pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    )
    mf_src = mac_lag1 if market in ("RUS", "EU") else mac_df
    mf = mf_src.reindex(ds_arr).ffill().fillna(0.0) if not mf_src.empty else pd.DataFrame(index=ds_arr)
    for col in ("VIX_r1", "VIX_r3", "DXY_r1", "TNX_r1", "BRENT_r1"):
        if col not in mf.columns:
            mf[col] = 0.0
    lx_src = us_r1_lag1 if market in ("RUS", "EU") else (us_r1 if market == "CRYPTO" else eu_r1)
    lx = lx_src.reindex(ds_arr).ffill().fillna(0.0) if not lx_src.empty else pd.Series(0.0, index=ds_arr)

    dom = idx.day.to_numpy(dtype=np.float64)
    tom = np.where((dom >= 27) | (dom <= 3), 1.0, 0.0) - 0.23
    dows = [(idx.dayofweek.to_numpy() == d).astype(np.float64) - 0.20 for d in range(5)]

    return {
        "ds_arr": ds_arr, "r": r, "on": on, "idr": idr, "clv5": clv5, "rsi2_mat": rsi2_mat,
        "mk_r1": mk_r1, "mk_r3": mk_r3, "mk_on1": mk_on1, "mk_id1": mk_id1,
        "mk_ibs1": mk_ibs1, "mk_ibs3": mk_ibs3, "mk_rsi2": mk_rsi2,
        "mf": mf, "lx": lx, "ru_eve_mk": ru_eve_mk, "tom": tom, "dows": dows,
    }


def _load_macro_lead_cache(db_path, panels_map):
    mac = {}
    with closing(sqlite3.connect(db_path)) as con:
        for tk in ("VIX", "DXY", "TNX", "BRENT", "GOLD", "SP500"):
            try:
                s = pd.read_sql(
                    f'SELECT substr(Date,1,10) as ds, close FROM "{tk.lower()}" ORDER BY Date', con
                ).drop_duplicates("ds", keep="last").set_index("ds")["close"]
                mac[f"{tk}_r1"] = np.log(s / s.shift(1))
                mac[f"{tk}_r3"] = np.log(s / s.shift(3))
            except Exception:
                pass
    mac_df = pd.DataFrame(mac).sort_index().ffill().fillna(0.0) if mac else pd.DataFrame()
    mac_lag1 = mac_df.shift(1).fillna(0.0) if not mac_df.empty else pd.DataFrame()

    def _mk_lead(m_name):
        pm = panels_map.get(m_name)
        if pm is None:
            return pd.Series(dtype=float)
        s = pm["r"].where(pm["M"]).mean(axis=1).fillna(0.0)
        s.index = pm["M"].index.strftime("%Y-%m-%d")
        return s

    eu_r1 = _mk_lead("EU")
    us_r1 = _mk_lead("US")
    us_r1_lag1 = us_r1.shift(1).fillna(0.0) if not us_r1.empty else pd.Series(dtype=float)
    return mac_df, mac_lag1, eu_r1, us_r1, us_r1_lag1


def _day_feature_matrix(ser, leg_real, M):
    leg_valid = leg_real.notna() & (leg_real != 0)
    up_1d = (leg_real > 0).astype(float).where(leg_valid).mean(axis=1).fillna(0.5)
    up_3d = up_1d.rolling(3, min_periods=1).mean()
    up_5d = up_1d.rolling(5, min_periods=2).mean()
    up_15d = up_1d.rolling(15, min_periods=5).mean()
    up_20d = up_1d.rolling(20, min_periods=5).mean()
    dn_60d = (1.0 - up_1d.rolling(60, min_periods=15).mean()).fillna(0.5)
    dn_mom = ((1.0 - up_3d) - (1.0 - up_15d)).fillna(0.0).to_numpy(dtype=np.float64)

    X_day = np.column_stack([
        (up_3d - up_15d).to_numpy(dtype=np.float64),
        (up_5d - up_20d).to_numpy(dtype=np.float64),
        (up_1d - up_5d).to_numpy(dtype=np.float64),
        ser["mk_r1"].to_numpy(dtype=np.float64),
        ser["mk_r3"].to_numpy(dtype=np.float64),
        ser["mk_on1"].to_numpy(dtype=np.float64),
        ser["mk_id1"].to_numpy(dtype=np.float64),
        (ser["mk_id1"] - ser["mk_on1"]).to_numpy(dtype=np.float64),
        ser["mk_ibs1"].to_numpy(dtype=np.float64),
        ser["mk_ibs3"].to_numpy(dtype=np.float64),
        ser["mk_rsi2"].to_numpy(dtype=np.float64),
        ser["mf"]["VIX_r1"].to_numpy(dtype=np.float64),
        ser["mf"]["VIX_r3"].to_numpy(dtype=np.float64),
        ser["mf"]["DXY_r1"].to_numpy(dtype=np.float64),
        ser["mf"]["TNX_r1"].to_numpy(dtype=np.float64),
        ser["mf"]["BRENT_r1"].to_numpy(dtype=np.float64),
        ser["lx"].to_numpy(dtype=np.float64),
        ser["ru_eve_mk"].to_numpy(dtype=np.float64),
        ser["tom"],
        *ser["dows"],
    ])
    return np.nan_to_num(X_day, nan=0.0), dn_60d.to_numpy(dtype=np.float64), dn_mom


def fit_calibrator(db_path=None, train_before="2026-10-21", log=print):
    """Fit causal session decision calibrator strictly on bars/OOF before `train_before`."""
    db = db_path or DB_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    panels = {m: frames(db, m, start="2015-06-01") for m in MARKETS}
    macro_cache = _load_macro_lead_cache(db, panels)
    cfg_rc = _research_config().get("rank_cutoffs") or {}
    out_targets = {}

    for m in MARKETS:
        p = panels.get(m)
        if p is None:
            continue
        M = p["M"]
        T = targets(p)
        ser = _daily_calibrator_series(p, m, macro_cache)
        ds_arr = ser["ds_arr"]
        ds_to_idx = {d: i for i, d in enumerate(ds_arr)}
        col_to_idx = {c: j for j, c in enumerate(p["C"].columns)}

        for tgt in parts(m):
            leg_real = {"overnight": ser["on"], "intraday": ser["idr"], "day": ser["r"]}[tgt]
            X_day, dn_60d, _ = _day_feature_matrix(ser, leg_real, M)
            t_mat = T[tgt].where(M)
            t_val = t_mat.notna() & (t_mat != 0)
            y_up = (t_mat > 0).astype(float).where(t_val).mean(axis=1).to_numpy(dtype=np.float64)

            valid_d = np.isfinite(y_up) & (t_val.sum(axis=1).to_numpy() >= 5) & (ds_arr >= "2016-02-01")
            tr_d = valid_d & (ds_arr < train_before)
            if tr_d.sum() < 200:
                continue
            avg_n_day = float(t_val.loc[tr_d].sum(axis=1).mean())
            if avg_n_day < 50.0:
                continue

            split_d = "2022-01-01"
            e1 = tr_d & (ds_arr < split_d)
            e2 = tr_d & (ds_arr >= split_d)
            keep_j = []
            for j in range(X_day.shape[1]):
                if e1.sum() < 50 or e2.sum() < 50:
                    continue
                if X_day[e1, j].std() < 1e-6 or X_day[e2, j].std() < 1e-6:
                    continue
                c1 = np.corrcoef(X_day[e1, j], y_up[e1])[0, 1]
                c2 = np.corrcoef(X_day[e2, j], y_up[e2])[0, 1]
                r_all = np.corrcoef(X_day[tr_d, j], y_up[tr_d])[0, 1]
                t_all = r_all * np.sqrt(tr_d.sum() - 2) / np.sqrt(max(1e-6, 1 - r_all ** 2))
                if c1 * c2 > 0 and abs(t_all) >= 2.2:
                    keep_j.append(int(j))

            oof_f = oof_path(m, tgt)
            oof_df = None
            if os.path.exists(oof_f):
                oof_df = pd.read_pickle(oof_f)
                oof_df["ds"] = pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d")
                oof_df = oof_df[(oof_df.ds >= "2022-01-01") & (oof_df.ds < train_before)][["ds", "asset", "q"]]
                T_leg = t_mat.copy()
                T_leg.index = ds_arr
                rl = T_leg.stack().rename("ret").reset_index()
                rl.columns = ["ds", "asset", "ret"]
                oof_df = oof_df.merge(rl[rl.ret != 0], on=["ds", "asset"], how="inner")

            cur_c = float(cfg_rc.get(f"{m}:{tgt}", 0.5))
            entry = {}

            mkt_scale = 0.0
            wf_r = 0.0
            if keep_j:
                Xk = X_day[:, keep_j]
                wf_pred_map = {}
                for yr in (2022, 2023, 2024, 2025, 2026):
                    ftr = tr_d & (ds_arr < f"{yr}-01-01")
                    fva = tr_d & (ds_arr >= f"{yr}-01-01") & (ds_arr < (f"{yr + 1}-01-01" if yr < 2026 else train_before))
                    if ftr.sum() < 150 or fva.sum() == 0:
                        continue
                    mu_k = Xk[ftr].mean(0)
                    sd_k = Xk[ftr].std(0) + 1e-5
                    Zt = np.clip((Xk[ftr] - mu_k) / sd_k, -3.5, 3.5)
                    Zv = np.clip((Xk[fva] - mu_k) / sd_k, -3.5, 3.5)
                    yt_c = y_up[ftr] - y_up[ftr].mean()
                    wk = np.linalg.solve(Zt.T @ Zt + 300.0 * np.eye(Zt.shape[1]), Zt.T @ yt_c)
                    rec_f = ftr & (ds_arr >= str((pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=90)).date()))
                    Zr_f = np.clip((Xk[rec_f] - mu_k) / sd_k, -3.5, 3.5) if rec_f.sum() > 20 else Zt[-60:]
                    pv = (Zv @ wk) - float(np.mean(Zr_f @ wk))
                    for d_s, v_s in zip(ds_arr[fva], pv):
                        wf_pred_map[d_s] = float(v_s)

                if wf_pred_map:
                    ymap = dict(zip(ds_arr[tr_d], y_up[tr_d]))
                    ks_d = [d for d in wf_pred_map if d in ymap]
                    if len(ks_d) >= 50:
                        wf_r = float(np.corrcoef([wf_pred_map[d] for d in ks_d], [ymap[d] for d in ks_d])[0, 1])

                if wf_r >= 0.06:
                    if oof_df is not None and len(oof_df) > 1000:
                        dn_map60 = dict(zip(ds_arr, dn_60d))
                        c_wf0 = oof_df["ds"].map(dn_map60).to_numpy()
                        p_wf = oof_df["ds"].map(wf_pred_map).fillna(0.0).to_numpy()
                        qv = oof_df["q"].to_numpy()
                        rv = oof_df["ret"].to_numpy()
                        base_ok = int(np.where(qv > c_wf0, rv > 0, rv < 0).sum())
                        best_g = 0
                        for sk in (0.35, 0.70, 1.0):
                            bd = np.minimum(0.14, 0.45 * np.minimum(c_wf0, 1.0 - c_wf0))
                            c_try = c_wf0 - np.clip(sk * p_wf, -bd, bd)
                            ok_try = int(np.where(qv > c_try, rv > 0, rv < 0).sum())
                            if ok_try - base_ok > best_g and (ok_try - base_ok) / len(oof_df) * 100 >= 0.04:
                                best_g = ok_try - base_ok
                                mkt_scale = sk
                    elif wf_r >= 0.08:
                        mkt_scale = 0.70

                if mkt_scale > 0:
                    mu_k = Xk[tr_d].mean(0)
                    sd_k = Xk[tr_d].std(0) + 1e-5
                    Zt = np.clip((Xk[tr_d] - mu_k) / sd_k, -3.5, 3.5)
                    yt_c = y_up[tr_d] - y_up[tr_d].mean()
                    wk = np.linalg.solve(Zt.T @ Zt + 300.0 * np.eye(Zt.shape[1]), Zt.T @ yt_c)
                    rec_cut = str((pd.Timestamp(train_before) - pd.Timedelta(days=95)).date())
                    rec_d = tr_d & (ds_arr >= rec_cut)
                    Zr = np.clip((Xk[rec_d] - mu_k) / sd_k, -3.5, 3.5) if rec_d.sum() > 20 else Zt[-60:]
                    entry["mkt_mod"] = {
                        "cols": keep_j,
                        "mu": mu_k.tolist(),
                        "sd": sd_k.tolist(),
                        "w": wk.tolist(),
                        "ref": float(np.mean(Zr @ wk)),
                        "scale": float(mkt_scale),
                        "band": float(min(0.14, 0.45 * min(cur_c, 1.0 - cur_c))),
                    }

            if tgt == "day" and "mkt_mod" not in entry:
                entry["dn_mom"] = {
                    "weight": 0.35,
                    "band": float(min(0.10, 0.40 * min(cur_c, 1.0 - cur_c))),
                }

            if oof_df is not None and len(oof_df) > 5000:
                ri_tr = oof_df["ds"].map(ds_to_idx).to_numpy()
                ci_tr = oof_df["asset"].map(col_to_idx).to_numpy()
                q_tr = oof_df["q"].to_numpy()
                yb_tr = (oof_df["ret"].to_numpy() > 0).astype(float)
                B_tr = np.column_stack([np.ones(len(q_tr)), dn_60d[ri_tr], q_tr])
                bq = np.linalg.lstsq(B_tr, yb_tr, rcond=None)[0]
                if float(bq[2]) >= 0.22:
                    up60_m = (leg_real > 0).astype(float).where(M).rolling(60, min_periods=20).mean().fillna(0.5).to_numpy()
                    up20_m = (leg_real > 0).astype(float).where(M).rolling(20, min_periods=10).mean().fillna(0.5).to_numpy()
                    X_st_tr = np.column_stack([
                        up60_m[ri_tr, ci_tr] - np.nanmean(up60_m, axis=1)[ri_tr],
                        up20_m[ri_tr, ci_tr] - np.nanmean(up20_m, axis=1)[ri_tr],
                        ser["clv5"].to_numpy()[ri_tr, ci_tr] - np.nanmean(ser["clv5"].to_numpy(), axis=1)[ri_tr],
                        ser["rsi2_mat"].to_numpy()[ri_tr, ci_tr] - (ser["mk_rsi2"].to_numpy()[ri_tr] + 0.5),
                        np.nan_to_num(ser["r"].to_numpy()[ri_tr, ci_tr] - ser["mk_r1"].to_numpy()[ri_tr], nan=0.0),
                    ])
                    e_tr = yb_tr - (B_tr @ bq)
                    qm_tr = q_tr - 0.5
                    gam = (X_st_tr.T @ qm_tr) / (qm_tr @ qm_tr + 1e-9)
                    Xo_tr = X_st_tr - np.outer(qm_tr, gam)
                    mu_s = Xo_tr.mean(0)
                    sd_s = Xo_tr.std(0) + 1e-5
                    Zt = np.clip((Xo_tr - mu_s) / sd_s, -4.0, 4.0)
                    ws = np.linalg.solve(Zt.T @ Zt + 5000.0 * np.eye(Zt.shape[1]), Zt.T @ e_tr)
                    entry["stock_mod"] = {
                        "gam": gam.tolist(),
                        "mu": mu_s.tolist(),
                        "sd": sd_s.tolist(),
                        "w": ws.tolist(),
                        "slope": float(max(bq[2], 0.25)),
                        "scale": 0.50,
                        "band": 0.06,
                    }

            if entry:
                out_targets[f"{m}:{tgt}"] = entry

    payload = {"trained_before": train_before, "targets": out_targets}
    cal_path = os.path.join(MODEL_DIR, "calibrator.json")
    with open(cal_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    if log:
        log("  session split calibrator fitted (< %s): %d active targets -> %s"
            % (train_before, len(out_targets), cal_path))
    return payload


def _ordinary_rules_sides(frame, ord_rules, db_path=None, panels_map=None, strong_map=None):
    """Assign causal BUY/SELL/WAIT sides using configured high-precision ordinary rules + strong calls."""
    db = db_path or DB_PATH
    start = pd.Timestamp(frame["date"].min()) - pd.Timedelta(days=360)
    if panels_map is None:
        need_mkts = set(frame["market"].unique())
        panels_map = {m: frames(db, m, start=start) for m in need_mkts if m in MARKETS}

    ds_series = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    z_col = (
        frame.groupby(["date", "market", "target"])["prob"].transform(lambda s: _cs_z(s.to_numpy())).to_numpy(dtype=np.float64)
        if "prob" in frame.columns
        else None
    )
    sides = np.full(len(frame), "WAIT", dtype=object)

    if strong_map:
        for idx_r, (d_s, tgt_s, a_s) in enumerate(zip(ds_series, frame["target"], frame["asset"])):
            st_side = strong_map.get((d_s, tgt_s, a_s))
            if st_side in ("BUY", "SELL"):
                sides[idx_r] = st_side

    rules_by_mt = {}
    for rule in ord_rules:
        if isinstance(rule, dict) and rule.get("market") and rule.get("target") and rule.get("side") in ("BUY", "SELL"):
            rules_by_mt.setdefault((rule["market"], rule["target"]), []).append(rule)

    for m, m_grp in frame.groupby("market", sort=False):
        p = panels_map.get(m)
        if p is None:
            continue
        M = p["M"]
        C, H_df, L_df, on_df, id_df, r_df = p["C"], p["H"], p["L"], p["on"], p["id"], p["r"]
        ds_arr = M.index.strftime("%Y-%m-%d").to_numpy()
        ds_to_idx = {d: i for i, d in enumerate(ds_arr)}
        col_to_idx = {c: j for j, c in enumerate(C.columns)}

        mk_s = r_df.where(M).mean(axis=1).fillna(0.0)
        mk_vol = mk_s.rolling(20, min_periods=10).std()
        calm_s = (mk_vol <= mk_vol.rolling(250, min_periods=60).median()).fillna(False).to_numpy(dtype=bool)
        vq_m = r_df.where(M).rolling(20, min_periods=10).std().rank(axis=1, pct=True).fillna(0.5).to_numpy(dtype=np.float64)
        xm_r1 = r_df.sub(mk_s, axis=0).fillna(0.0).to_numpy(dtype=np.float64)
        mk1_np = mk_s.to_numpy(dtype=np.float64)
        mk5_np = mk_s.rolling(5, min_periods=2).sum().fillna(0.0).to_numpy(dtype=np.float64)
        rng_df = (H_df - L_df).where(lambda v: v > 0)
        clv1_m = ((C - L_df) / rng_df).where(M).fillna(0.5).to_numpy(dtype=np.float64)
        dC_df = C.diff()
        up_r2 = dC_df.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        dn_r2 = (-dC_df).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        rsi2_m = (100.0 - 100.0 / (1.0 + up_r2 / dn_r2.replace(0, np.nan))).fillna(50.0).to_numpy(dtype=np.float64)
        on1_m = on_df.where(M).fillna(0.0).to_numpy(dtype=np.float64)
        id1_m = id_df.where(M).fillna(0.0).to_numpy(dtype=np.float64)

        for tgt, grp in m_grp.groupby("target", sort=False):
            mt_rules = rules_by_mt.get((m, tgt))
            if not mt_rules:
                continue
            pos_idx = grp.index.to_numpy()
            g_ds = ds_series[pos_idx]
            g_assets = grp["asset"].to_numpy()
            g_q = grp["q"].to_numpy(dtype=np.float64)
            valid_rc = np.array([(d in ds_to_idx) and (a in col_to_idx) for d, a in zip(g_ds, g_assets)], dtype=bool)
            if not valid_rc.any():
                continue
            p_ok = pos_idx[valid_rc]
            q_ok = g_q[valid_rc]
            z_ok = z_col[p_ok] if z_col is not None else None
            ri = np.array([ds_to_idx[d] for d in g_ds[valid_rc]], dtype=int)
            ci = np.array([col_to_idx[a] for a in g_assets[valid_rc]], dtype=int)

            leg_df = {"overnight": on_df, "intraday": id_df, "day": r_df}[tgt].where(M)
            leg_val = leg_df.notna() & (leg_df != 0)
            up20_mkt = (leg_df > 0).astype(float).where(leg_val).mean(axis=1).rolling(20, min_periods=5).mean().fillna(0.5).to_numpy(dtype=np.float64)
            up60_m = (leg_df > 0).astype(float).where(leg_val).rolling(60, min_periods=20).mean().fillna(0.5).to_numpy(dtype=np.float64)

            for rule in mt_rules:
                top = float(rule.get("top", 0.10))
                r_side = rule["side"]
                q_mask = (q_ok >= 1.0 - top) if r_side == "BUY" else (q_ok <= top)
                if rule.get("min_z") is not None and z_ok is not None:
                    q_mask &= np.abs(z_ok) >= float(rule["min_z"])
                flt = rule.get("filter") or "none"
                if flt == "mkt_bull_52":
                    f_mask = up20_mkt[ri] >= 0.52
                elif flt == "up60_le_45":
                    f_mask = up60_m[ri, ci] <= 0.45
                elif flt == "up60_le_42":
                    f_mask = up60_m[ri, ci] <= 0.42
                elif flt == "mk1_neg":
                    f_mask = mk1_np[ri] < 0.0
                elif flt == "r1_neg":
                    f_mask = xm_r1[ri, ci] < 0.0
                elif flt == "r1_pos":
                    f_mask = xm_r1[ri, ci] > 0.0
                elif flt == "on1_pos":
                    f_mask = on1_m[ri, ci] > 0.0
                elif flt == "lowvol35":
                    f_mask = vq_m[ri, ci] <= 0.35
                elif flt == "highvol65":
                    f_mask = vq_m[ri, ci] >= 0.65
                elif flt == "calm_lowvol40":
                    f_mask = calm_s[ri] & (vq_m[ri, ci] <= 0.40)
                elif flt == "calm_lowvol50":
                    f_mask = calm_s[ri] & (vq_m[ri, ci] <= 0.50)
                elif flt == "clv_hi":
                    f_mask = clv1_m[ri, ci] >= 0.70
                elif flt == "clv_lo":
                    f_mask = clv1_m[ri, ci] <= 0.30
                elif flt == "gap_up_fade":
                    f_mask = (on1_m[ri, ci] > 0.005) & (id1_m[ri, ci] < 0.0) & (clv1_m[ri, ci] >= 0.75)
                elif flt == "mk5_pos_os":
                    f_mask = (mk5_np[ri] > 0.0) & (rsi2_m[ri, ci] <= 25.0)
                elif flt == "mk5_neg_ob":
                    f_mask = (mk5_np[ri] < 0.0) & (rsi2_m[ri, ci] >= 75.0)
                elif flt == "mk1_neg_clv_hi":
                    f_mask = (mk1_np[ri] < 0.0) & (clv1_m[ri, ci] >= 0.70)
                elif flt == "mk1_pos_clv_lo":
                    f_mask = (mk1_np[ri] > 0.0) & (clv1_m[ri, ci] <= 0.30)
                elif flt == "clv_hi_ob":
                    f_mask = (clv1_m[ri, ci] >= 0.75) & (rsi2_m[ri, ci] >= 75.0)
                elif flt == "clv_lo_os":
                    f_mask = (clv1_m[ri, ci] <= 0.25) & (rsi2_m[ri, ci] <= 25.0)
                elif flt == "calm_lv45":
                    f_mask = calm_s[ri] & (vq_m[ri, ci] <= 0.45)
                elif flt == "r1_neg_lv50":
                    f_mask = (xm_r1[ri, ci] < 0.0) & (vq_m[ri, ci] <= 0.50)
                elif flt == "r1_pos_lv50":
                    f_mask = (xm_r1[ri, ci] > 0.0) & (vq_m[ri, ci] <= 0.50)
                elif flt == "on1_pos_lv50":
                    f_mask = (on1_m[ri, ci] > 0.0) & (vq_m[ri, ci] <= 0.50)
                else:
                    f_mask = np.ones(len(p_ok), dtype=bool)
                hit = p_ok[q_mask & f_mask]
                if len(hit):
                    wait_mask = sides[hit] == "WAIT"
                    sides[hit[wait_mask]] = r_side

    return sides.tolist()


def calibrated_sides(frame, db_path=None, panels_map=None, strong_map=None):
    """Compute causal BUY/SELL (or BUY/SELL/WAIT when `ordinary_rules` is configured) side for `frame`."""
    if frame.empty:
        return []
    ord_rules = _research_config().get("ordinary_rules")
    if ord_rules:
        return _ordinary_rules_sides(frame.reset_index(drop=True), ord_rules, db_path=db_path,
                                     panels_map=panels_map, strong_map=strong_map)
    cal = (_calibrator().get("targets")) or {}
    if not cal:
        return [call_side(r.market, r.target, float(r.q)) for r in frame.itertuples()]

    db = db_path or DB_PATH
    start = pd.Timestamp(frame["date"].min()) - pd.Timedelta(days=360)
    if panels_map is None:
        need_mkts = set(frame["market"].unique()) | {"EU", "US"}
        panels_map = {m: frames(db, m, start=start) for m in need_mkts if m in MARKETS}
    macro_cache = _load_macro_lead_cache(db, panels_map)
    cfg_rc = _research_config().get("rank_cutoffs") or {}

    sides = np.array([call_side(r.market, r.target, float(r.q)) for r in frame.itertuples()], dtype=object)
    ds_series = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d").to_numpy()

    for m, m_grp in frame.groupby("market", sort=False):
        p = panels_map.get(m)
        if p is None:
            continue
        M = p["M"]
        ser = _daily_calibrator_series(p, m, macro_cache)
        ds_arr = ser["ds_arr"]
        ds_to_idx = {d: i for i, d in enumerate(ds_arr)}
        col_to_idx = {c: j for j, c in enumerate(p["C"].columns)}

        for tgt, grp in m_grp.groupby("target", sort=False):
            t_cfg = cal.get(f"{m}:{tgt}")
            if not t_cfg:
                continue
            pos_idx = grp.index.to_numpy()
            g_ds = ds_series[pos_idx]
            g_assets = grp["asset"].to_numpy()
            g_q = grp["q"].to_numpy(dtype=np.float64)

            leg_real = {"overnight": ser["on"], "intraday": ser["idr"], "day": ser["r"]}[tgt]
            X_day, _, dn_mom = _day_feature_matrix(ser, leg_real, M)
            cur_c = float(cfg_rc.get(f"{m}:{tgt}", 0.5))
            c_dyn = np.full(len(ds_arr), cur_c, dtype=np.float64)

            if "mkt_mod" in t_cfg:
                mm = t_cfg["mkt_mod"]
                Xk = X_day[:, mm["cols"]]
                Z = np.clip((Xk - np.asarray(mm["mu"])) / np.asarray(mm["sd"]), -3.5, 3.5)
                pred = (Z @ np.asarray(mm["w"])) - float(mm["ref"])
                bd = float(mm["band"])
                c_dyn = np.clip(cur_c - np.clip(float(mm["scale"]) * pred, -bd, bd), 0.01, 0.99)
            elif "dn_mom" in t_cfg:
                dm = t_cfg["dn_mom"]
                bd = float(dm["band"])
                c_dyn = np.clip(cur_c + np.clip(float(dm["weight"]) * dn_mom, -bd, bd), 0.01, 0.99)

            c_map = dict(zip(ds_arr, c_dyn))
            c_row = np.array([c_map.get(d, cur_c) for d in g_ds], dtype=np.float64)

            dq = np.zeros(len(pos_idx), dtype=np.float64)
            if "stock_mod" in t_cfg:
                sm = t_cfg["stock_mod"]
                up60_m = (leg_real > 0).astype(float).where(M).rolling(60, min_periods=20).mean().fillna(0.5).to_numpy()
                up20_m = (leg_real > 0).astype(float).where(M).rolling(20, min_periods=10).mean().fillna(0.5).to_numpy()
                valid_rc = np.array([(d in ds_to_idx) and (a in col_to_idx) for d, a in zip(g_ds, g_assets)], dtype=bool)
                if valid_rc.any():
                    ri = np.array([ds_to_idx[d] for d in g_ds[valid_rc]], dtype=int)
                    ci = np.array([col_to_idx[a] for a in g_assets[valid_rc]], dtype=int)
                    X_st = np.column_stack([
                        up60_m[ri, ci] - np.nanmean(up60_m, axis=1)[ri],
                        up20_m[ri, ci] - np.nanmean(up20_m, axis=1)[ri],
                        ser["clv5"].to_numpy()[ri, ci] - np.nanmean(ser["clv5"].to_numpy(), axis=1)[ri],
                        ser["rsi2_mat"].to_numpy()[ri, ci] - (ser["mk_rsi2"].to_numpy()[ri] + 0.5),
                        np.nan_to_num(ser["r"].to_numpy()[ri, ci] - ser["mk_r1"].to_numpy()[ri], nan=0.0),
                    ])
                    Xo = X_st - np.outer(g_q[valid_rc] - 0.5, np.asarray(sm["gam"]))
                    Zs = np.clip((Xo - np.asarray(sm["mu"])) / np.asarray(sm["sd"]), -4.0, 4.0)
                    raw_dq = float(sm["scale"]) * (Zs @ np.asarray(sm["w"])) / float(sm["slope"])
                    dq[valid_rc] = np.clip(raw_dq, -float(sm["band"]), float(sm["band"]))

            sides[pos_idx] = np.where((g_q + dq) > c_row, "BUY", "SELL")

    return sides.tolist()


def record(db_path=None, log=print, refit=True):
    """Log today's calls once per market and day (refitting first when stale and `refit`), and every scored
    name into TABLE_ALL with its market's side and strong = 1 for the rule calls. The data update passes
    refit=False: menu [SS] refits on the GPU. Returns (date, rule calls written)."""
    meta = _meta()
    if stale(meta):
        if refit or meta is None:
            train(db_path, log=log)
        elif log:
            log("  session split models are from %s (input set v%s): refit with menu [SS] (GPU) or --train"
                % (meta["trained"], meta.get("version", 1)))
    refresh_hourly(log)
    if "FOREX" in MARKETS:
        refresh_rates(db_path, log)
    if "COMMOD" in MARKETS:
        refresh_cot(db_path, log)
    today = score_today(db_path)
    if today.empty:
        return None, 0
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    calls, every = [], []
    have = lambda con, table, day, market: con.execute(
        f"SELECT 1 FROM {table} WHERE date = ? AND market = ? LIMIT 1", (day, market)).fetchone()
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        _ensure(con)
        for market, part in today.groupby("market"):
            day = str(pd.Timestamp(part.date.iloc[0]).date())
            picked = apply_rules(part)
            if not have(con, TABLE, day, market):
                calls += picked
            existing_all = con.execute(
                f"SELECT COUNT(*) FROM {TABLE_ALL} WHERE date = ? AND market = ?", (day, market)
            ).fetchone()[0]
            if existing_all < len(part):
                strong = {(c[2], c[3]) for c in picked}
                strong_map = {(c[0], c[2], c[3]): c[4] for c in picked}
                part_idx = part.reset_index(drop=True)
                cal_sides = calibrated_sides(part_idx, db_path, strong_map=strong_map)
                every += [(day, market, r.target, r.asset, cal_sides[idx_r], float(r.prob), float(r.q),
                           int((r.target, r.asset) in strong), stamp) for idx_r, r in enumerate(part_idx.itertuples())]
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?)", [c + (stamp,) for c in calls])
        con.executemany(f"INSERT OR IGNORE INTO {TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)", every)
        con.commit()
    try:                                                   # the Sessions page's own timing policy, if one is fitted
        from core import session_timing
        session_timing.step(today, db_path, log)
    except Exception as exc:
        if log:
            log("  session timing skipped: %s" % str(exc)[:120])
    return (max(c[0] for c in calls) if calls else None), len(calls)


def rebuild_log(db_path=None, log=print, since_date=None):
    """Recompute strong rule calls in TABLE and strong flags in TABLE_ALL from logged rows and causal bar context."""
    import lightgbm as lgb
    db = db_path or DB_PATH
    with closing(sqlite3.connect(db)) as con:
        _ensure(con)
        where = " WHERE date >= ?" if since_date else ""
        params = (since_date,) if since_date else ()
        all_df = pd.read_sql_query(
            f"SELECT date, market, target, asset, side, prob, q, strong, written_at FROM {TABLE_ALL}{where}",
            con, params=params)
    if all_df.empty:
        return 0, 0
    meta = _meta()
    start = pd.Timestamp(all_df.date.min()) - pd.Timedelta(days=HISTORY_DAYS)
    ctx_rows = []
    for market in sorted(all_df.market.unique()):
        mm = (meta or {}).get("markets", {}).get(market)
        p = frames(db, market, start) if mm else None
        if p is None:
            continue
        F, ms, ch = features(p)
        base = os.path.join(MODEL_DIR, market)
        sz_model = None
        if os.path.exists(base + "_size.txt"):
            with open(base + "_size.txt", encoding="utf-8") as fh:
                sz_model = lgb.Booster(model_str=fh.read())
        dates = p["M"].index
        for ds in sorted(all_df[all_df.market == market].date.unique()):
            idx = int(dates.searchsorted(pd.Timestamp(ds)))
            if idx >= len(dates) or str(pd.Timestamp(dates[idx]).date()) != ds:
                continue
            cols, f, _ = rows_at(F, ms, p["M"], ch, mm["ch_std"], idx, market)
            if f is None or len(cols) < 10:
                continue
            ctx = _bar_filter_context(p, F, ms, cols, np.nan_to_num(f), idx, sz_model)
            for j, asset in enumerate(p["C"].columns[cols]):
                ctx_rows.append({
                    "date": ds, "market": market, "asset": asset,
                    "calm": ctx["calm"], "size_q": float(ctx["size_q"][j]),
                    "clv1": float(ctx["clv1"][j]), "r1": float(ctx["r1"][j]),
                    "on1": float(ctx["on1"][j]), "id1": float(ctx["id1"][j]),
                    "mk1": ctx["mk1"], "mk5": ctx["mk5"],
                    "rsi2": float(ctx["rsi2"][j]),
                })
    merged = all_df.merge(pd.DataFrame(ctx_rows), on=["date", "market", "asset"], how="left") if ctx_rows else all_df
    if "calm" not in merged.columns:
        merged["calm"] = False
    else:
        merged["calm"] = np.where(merged["calm"].isna(), False, merged["calm"]).astype(bool)
    if "size_q" not in merged.columns:
        merged["size_q"] = np.nan
    merged["z"] = merged.groupby(["date", "market", "target"])["prob"].transform(lambda s: _cs_z(s.to_numpy()))
    ov_sub = merged[merged.target == "overnight"][["date", "market", "asset", "z"]].rename(columns={"z": "z_ov"})
    if not ov_sub.empty:
        merged = merged.merge(ov_sub, on=["date", "market", "asset"], how="left")

    stamp_map = {(r.date, r.target, r.asset): r.written_at for r in all_df.itertuples()}
    fallback_stamp = dt.datetime.now().isoformat(timespec="seconds")
    calls, strong_keys, strong_map = [], set(), {}
    for (_day, _mkt), part in merged.groupby(["date", "market"]):
        picked = apply_rules(part)
        calls += picked
        for c in picked:
            strong_keys.add((c[0], c[2], c[3]))
            strong_map[(c[0], c[2], c[3])] = c[4]

    with closing(sqlite3.connect(db)) as con:
        _ensure(con)
        if since_date:
            con.execute(f"DELETE FROM {TABLE} WHERE date >= ?", (since_date,))
        else:
            con.execute(f"DELETE FROM {TABLE}")
        con.executemany(
            f"INSERT OR REPLACE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?)",
            [c + (stamp_map.get((c[0], c[2], c[3]), fallback_stamp),) for c in calls],
        )
        all_reset = all_df.reset_index(drop=True)
        cal_sides = calibrated_sides(all_reset, db, strong_map=strong_map)
        side_updates = [
            (cal_sides[idx_r], r.date, r.target, r.asset)
            for idx_r, r in enumerate(all_reset.itertuples())
        ]
        con.executemany(
            f"UPDATE {TABLE_ALL} SET side = ? WHERE date = ? AND target = ? AND asset = ?",
            side_updates,
        )
        if since_date:
            con.execute(f"UPDATE {TABLE_ALL} SET strong = 0 WHERE date >= ?", (since_date,))
        else:
            con.execute(f"UPDATE {TABLE_ALL} SET strong = 0")
        con.executemany(
            f"UPDATE {TABLE_ALL} SET strong = 1 WHERE date = ? AND target = ? AND asset = ?",
            list(strong_keys),
        )
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("session_split", "confluence_signals")
    except Exception:
        pass
    if log:
        log("  session split log rebuilt: %d strong calls across %d days"
            % (len(calls), int(all_df.date.nunique())))
    return len(calls), len(strong_keys)


# ---------------------------------------------------------------- forward record
def score_rows(log, panels):
    """Score logged directional calls (BUY / SELL; WAIT rows are abstentions) on the next bar. `panels` =
    {market: frames()}. Adds ret, right (BUY right when ret > 0, SELL when < 0; flat moves are not scored) and
    base (share of the market's names moving the call's way that night / session / day = the same side taken on
    every name)."""
    if log.empty:
        return log.assign(ret=pd.Series(dtype=float), base=pd.Series(dtype=float), right=pd.Series(dtype=int))
    log = log[log.side.isin(["BUY", "SELL"])]
    if log.empty:
        return log.assign(ret=pd.Series(dtype=float), base=pd.Series(dtype=float), right=pd.Series(dtype=int))
    rets, bases = [], []
    tcache, rcache = {}, {}
    for r in log.itertuples():
        p = panels.get(r.market)
        if p is None:
            rets.append(np.nan)
            bases.append(np.nan)
            continue
        if r.market not in tcache:
            tcache[r.market] = targets(p)
        T = tcache[r.market][r.target]
        i = p["C"].index.searchsorted(pd.Timestamp(r.date))
        if i >= len(T) or p["C"].index[i] != pd.Timestamp(r.date) or i + 1 >= len(T):
            rets.append(np.nan)
            bases.append(np.nan)
            continue
        key = (r.market, r.target, i)
        if key not in rcache:
            row = T.iloc[i].where(p["M"].iloc[i])
            rcache[key] = row[row.notna() & (row != 0)]
        row = rcache[key]
        rets.append(row.get(r.asset, np.nan))
        bases.append(float((row > 0).mean() if r.side == "BUY" else (row < 0).mean()) if len(row) else np.nan)
    log = log.assign(ret=rets, base=bases).dropna(subset=["ret", "base"])
    log["right"] = np.where(log.side == "BUY", log.ret > 0, log.ret < 0).astype(int)
    return log


def scored(db_path=None, table=TABLE):
    cols = "date, market, target, asset, side, prob, q" + (", strong" if table == TABLE_ALL else "")
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT {cols} FROM {table}", con)
        except Exception:
            return pd.DataFrame()
    if log.empty:
        return log
    start = pd.Timestamp(log.date.min()) - pd.Timedelta(days=10)
    panels = {m: frames(db_path or DB_PATH, m, start) for m in log.market.unique()}
    return score_rows(log, panels)


def record_summary(db_path=None, scored_df=None):
    """{"rules": [per market / target / side], "total": {...}} or {} before any call is scored."""
    s = scored(db_path) if scored_df is None else scored_df
    if s is None or s.empty:
        return {}

    def one(x):
        return {"calls": len(x), "correct": int(x.right.sum()), "missed": int(len(x) - x.right.sum()),
                "acc": float(x.right.mean()), "base": float(x.base.mean()), "days": int(x.date.nunique())}
    rules = [dict(market=m, target=t, side=sd, **one(x)) for (m, t, sd), x in s.groupby(["market", "target", "side"])]
    return {"rules": rules, "total": one(s)}


def by_asset(db_path=None, scored_df=None):
    """{asset: {"market", "today": newest day's call per part (side, conf = rank toward the side, strong),
    "calls", "correct", "missed", "acc", "strong_calls", "strong_correct", "recent": last scored calls, newest
    first}} for every name of TABLE_ALL, by market, today's strong calls first; `scored_df` reuses a
    scored(table=TABLE_ALL) frame."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, market, target, asset, side, q, strong FROM {TABLE_ALL}", con)
        except Exception:
            return {}
    if log.empty:
        return {}
    s = scored(db_path, TABLE_ALL) if scored_df is None else scored_df
    s_by_asset = (
        {a_k: grp.sort_values("date", ascending=False) for a_k, grp in s.groupby("asset", sort=False)}
        if (s is not None and len(s))
        else {}
    )
    empty_s = s.iloc[0:0] if (s is not None and len(s)) else pd.DataFrame()
    log = log[log.date == log.groupby("market").date.transform("max")]
    out = {}
    for a, x in log.groupby("asset"):
        sa = s_by_asset.get(a, empty_s)
        st = sa[sa.strong == 1] if len(sa) else sa
        n = len(sa)
        today = [{"date": r.date, "target": r.target, "side": r.side, "strong": int(r.strong),
                  "q": float(r.q),
                  "conf": float(r.q if r.side == "BUY" else (1 - r.q if r.side == "SELL" else r.q))}
                 for r in x.sort_values("target").itertuples()]
        out[a] = {"market": x.market.iloc[0], "today": today, "calls": n,
                  "correct": int(sa.right.sum()) if n else 0, "missed": int(n - sa.right.sum()) if n else 0,
                  "acc": float(sa.right.mean()) if n else None,
                  "strong_calls": len(st), "strong_correct": int(st.right.sum()) if len(st) else 0,
                  "recent": sa.head(10)[["date", "target", "side", "ret", "right"]].to_dict("records") if n else []}
    key = lambda kv: (kv[1]["market"],
                      -max(c["strong"] for c in kv[1]["today"]),
                      -max(int(c["side"] in ("BUY", "SELL")) for c in kv[1]["today"]),
                      -max(c["conf"] for c in kv[1]["today"]),
                      kv[0])
    return dict(sorted(out.items(), key=key))


def vs_old(db_path=None, scored_df=None):
    """Old model (prediction_log, shown BUY / SELL on the next close-to-close move) against this page's calls
    on the same names and days, per market: accuracy and base (share of the scored names moving the call's
    way), so edge = acc - base compares the two though the new parts score their own session. The new side
    takes each name's day call where its market has one, else its overnight call; strong = the rule calls.
    [] before both have a scored day in common."""
    s = scored(db_path, TABLE_ALL) if scored_df is None else scored_df
    if s is None or s.empty:
        return []
    s = s[s.target == s.groupby("market").target.transform(lambda t: "day" if (t == "day").any() else "overnight")]
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)").fetchall()}
            mv_filter = " AND COALESCE(model_version, '') != 'session_v4'" if "model_version" in cols else ""
            old = pd.read_sql("SELECT date, asset, sig_shown side, actual_next_ret ret FROM prediction_log "
                              "WHERE actual_next_ret IS NOT NULL AND actual_next_ret != 0" + mv_filter, con)
        except Exception:
            return []
    old = old.merge(s[["date", "asset", "market"]], on=["date", "asset"])
    up = old.groupby(["date", "market"]).ret.transform(lambda r: (r > 0).mean())
    old["base"] = np.where(old.side == "BUY", up, 1 - up)
    old = old[old.side.isin(["BUY", "SELL"])]
    old["right"] = np.where(old.side == "BUY", old.ret > 0, old.ret < 0).astype(int)
    s = s[s.set_index(["date", "asset"]).index.isin(old.set_index(["date", "asset"]).index)]
    if old.empty or s.empty:
        return []

    def one(x):
        return {"calls": len(x), "acc": float(x.right.mean()), "base": float(x.base.mean()),
                "edge": float(x.right.mean() - x.base.mean())} if len(x) else None
    out = []
    for m in sorted(set(old.market) & set(s.market)):
        o, n = old[old.market == m], s[s.market == m]
        out.append({"market": m, "target": n.target.iloc[0], "days": int(n.date.nunique()), "old": one(o),
                    "new": one(n), "strong": one(n[n.strong == 1])})
    allx = {"market": "All markets", "target": "", "days": int(s.date.nunique()), "old": one(old), "new": one(s),
            "strong": one(s[s.strong == 1])}
    return [allx] + out


def latest(db_path=None):
    """{(market, target, side): newest day's calls, best first}."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            d = pd.read_sql(f"SELECT l.* FROM {TABLE} l JOIN (SELECT market, max(date) md FROM {TABLE} GROUP BY market) m "
                            "ON l.market = m.market AND l.date = m.md", con)
        except Exception:
            return []
    out = []
    for (m, t, sd), x in d.groupby(["market", "target", "side"]):
        x = x.sort_values("q", ascending=sd == "SELL")
        out.append({"market": m, "target": t, "side": sd, "date": x.date.iloc[0], "assets": x.asset.tolist()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--oof", action="store_true", help="walk-forward day history for train_timing --signal session")
    ap.add_argument("--oof-overnight", action="store_true", help="walk-forward overnight history for session timing")
    ap.add_argument("--market", default="", help="comma-separated markets to train/OOF (e.g. RUS,US)")
    a = ap.parse_args(argv)
    mkts = [m.strip().upper() for m in a.market.split(",") if m.strip()] if a.market else None
    if a.train:
        train(markets=mkts)
    if a.oof:
        build_oof(markets=mkts)
    if a.oof_overnight:
        build_oof_overnight(markets=mkts)
    if a.record:
        day, n = record()
        print("  %s: %d calls logged" % (day, n) if n else "  today already logged (or no calls)")
    s = record_summary()
    if not s:
        print("  session split: nothing scored yet (a call is scored on the next bar)")
        return
    print("  %-6s %-10s %-5s %6s %8s %8s %7s %9s" % ("market", "target", "side", "calls", "correct", "missed", "acc",
                                                    "same side all"))
    for r in s["rules"] + [dict(market="ALL", target="", side="", **s["total"])]:
        print("  %-6s %-10s %-5s %6d %8d %8d %6.1f%% %8.1f%%" % (r["market"], r["target"], r["side"], r["calls"],
                                                             r["correct"], r["missed"], r["acc"] * 100, r["base"] * 100))


if __name__ == "__main__":
    main()
