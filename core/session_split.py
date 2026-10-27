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
from contextlib import closing

import numpy as np
import pandas as pd

from core import hybrid_rank as hr

DB_PATH = hr.DB_PATH
MODEL_DIR = os.path.join(hr.BASE_DIR, "models", "session_split")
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
)
MARKETS = tuple(dict.fromkeys(r[0] for r in RULES))
TIMING_PARTS = {"US": ("day",), "COMMOD": ("day",)}   # no rule calls them; the timing policy reads every market's day
SIDE = {(m, t): sd for m, t, sd, _ in RULES}  # every name gets its market's side for the part; the rank is the confidence
BY_RANK = {("CRYPTO", "day"), ("COMMOD", "overnight"), ("FOREX", "day"), ("US", "day"), ("COMMOD", "day")}  # no drift to lean on: side = half of the rank


def parts(market):
    """The targets a market's models are trained and scored for: its rules' parts, then the timing policy's."""
    return list(dict.fromkeys([t for m_, t, _, _ in RULES if m_ == market] + list(TIMING_PARTS.get(market, ()))))


def call_side(market, target, q):
    """The every-name call: the market's side for the part, or BUY above the day's median rank / SELL below
    where the part has no side that wins most of the time."""
    return ("BUY" if q > 0.5 else "SELL") if (market, target) in BY_RANK else SIDE[(market, target)]
TOP = 0.10                      # the top / bottom tenth of the day's ranking is called
RATES_TABLE = "cb_rates"
BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL/D.%s/all?startPeriod=%s&format=csv"
BIS_AREA = {"US": "USD", "XM": "EUR", "GB": "GBP", "JP": "JPY", "CH": "CHF", "AU": "AUD", "NZ": "NZD", "CA": "CAD",
            "RU": "RUB", "TR": "TRY", "MX": "MXN", "ZA": "ZAR", "SG": "SGD", "NO": "NOK", "SE": "SEK", "PL": "PLN",
            "CN": "CNH"}
CUR_FEATS = ["r1", "r5", "r21", "r63", "mom12_1", "vol20", "vol60", "near52", "low52", "skew60", "ac60", "carry", "carry_d3"]
RULE_TOP = {("COMMOD", "overnight", "SELL"): 0.05, ("FOREX", "day", "BUY"): 0.05}   # rules tuned to a twentieth
SEEDS = (0, 1)                  # Transformer and GRU copies per target
STALE_OPEN = 0.06               # EU names whose Yahoo open equals the previous close this often are dropped
RU_GAP = 0.07                   # RUS overnight moves bigger than this are dividend gaps (bars are not adjusted)
REFIT_DAYS = 30
HISTORY_DAYS = 700              # bars read to score today (rolling windows reach 250 bars)
VERSION = 2                     # input set of the saved models; another version needs a refit
INTRA_DB = os.path.join(hr.BASE_DIR, "intraday.db")
RANGE = ["hl1", "hl20", "hl1_20", "clv1", "clv5", "opos1", "ushadow", "lshadow"]
PERSIST = ["on120", "id120", "on250", "id250", "onup250"]
VOLUME = ["liqz1", "liqz5", "amihud20", "on_liq", "id_liq", "vtrend"]
MOMENTS = ["skew60", "max20", "min20", "on_ac60", "id_on_c60", "upfrac20"]
LAGS = ["on_l2", "id_l2", "r_l2", "on_l3", "id_l3", "r_l3"]
HOURLY = ["h_last1", "h_last3", "h_first", "vwap", "mvwap", "eve", "aft", "open1", "hrv_rel", "hi_pos", "lo_pos",
          "vtail2", "last1_5", "last1_20", "eve_5", "vwap_5"]
EXTRA = {("RUS", "overnight"): RANGE + HOURLY + PERSIST + VOLUME, ("RUS", "intraday"): RANGE + HOURLY + PERSIST,
         ("RUS", "day"): RANGE + HOURLY + PERSIST, ("EU", "overnight"): RANGE + PERSIST, ("EU", "day"): RANGE,
         ("COMMOD", "overnight"): RANGE + MOMENTS + LAGS + VOLUME}


# ---------------------------------------------------------------- panel
def frames(db_path, market, start=None):
    """Wide close / open / traded value and the log moves of one market's names."""
    cols = {}
    with closing(sqlite3.connect(db_path)) as con:
        for a, g in hr.members().items():
            if g != market:
                continue
            d = hr._bars(con, a)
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
    lr = lambda x: np.log(x).where(lambda v: v.abs() < 0.4)
    on, idr, r = lr(O / C.shift(1)), lr(C / O), lr(C / C.shift(1))
    if market == "EU":
        keep = on.eq(0).sum() <= STALE_OPEN * on.notna().sum()
        C, O, V, H, L, on, idr, r = (x.loc[:, keep] for x in (C, O, V, H, L, on, idr, r))
    if market == "RUS":
        # ponytail: a size cut, not the dividend calendar; a genuine >7% overnight gap is dropped as well
        gap = on.abs() > RU_GAP
        on, r = on.mask(gap), r.mask(gap)
    M = C.notna() & on.notna() & r.notna()
    return {"C": C, "O": O, "V": V, "H": H, "L": L, "on": on, "id": idr, "r": r, "M": M, "market": market}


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


def extra_frames(p, db_path=None):
    """The v2 inputs of the market's targets (EXTRA): {name: wide frame}, ranked inside the market by rows_at."""
    market, M = p.get("market"), p["M"]
    need = set().union(*[v for (m_, _), v in EXTRA.items() if m_ == market]) if market else set()
    if not need:
        return {}
    C, O, H, L, V, on, idr, r = (p[k] for k in ("C", "O", "H", "L", "V", "on", "id", "r"))
    xm = lambda X: X.sub(X.where(M).mean(axis=1), axis=0)
    rng = (H - L).where(lambda v: v > 0)
    hl = np.log(H / L).where(lambda v: (v >= 0) & (v < 0.5))
    lv = np.log(V)
    liqz = lv - lv.rolling(20, min_periods=10).mean()
    E = {"hl1": hl, "hl20": hl.rolling(20).mean(), "hl1_20": hl / hl.rolling(20).mean(), "clv1": (C - L) / rng,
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
    E["clv5"] = E["clv1"].rolling(5).mean()
    if need & set(HOURLY):
        Hf = hourly(list(C.columns), C.index, db_path)
        Hf["hrv_rel"] = Hf.pop("hrv") / r.rolling(20).std()
        E.update(Hf)
    return {k: E[k] for k in need}


def columns(market):
    """Tree input columns of a market: the 18 v1 ranks, the market's v2 inputs, market state + weekday."""
    extra = list(dict.fromkeys(c for (m_, _), v in EXTRA.items() if m_ == market for c in v))
    return FEATS[:18] + sorted(extra) + FEATS[18:]


def target_cols(market, target):
    """Indices into columns(market) the trees of this target read."""
    keep = set(FEATS) | set(EXTRA.get((market, target), []))
    return [k for k, c in enumerate(columns(market)) if c in keep]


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


def targets(p):
    """Next bar's overnight / intraday / full move of every name."""
    return {"overnight": p["on"].shift(-1), "intraday": p["id"].shift(-1), "day": p["r"].shift(-1)}


# ---------------------------------------------------------------- training
def training_set(db_path, market, log=print):
    p = frames(db_path, market)
    F, ms, ch = features(p)
    T = targets(p)
    rel = {k: v.where(p["M"]).sub(v.where(p["M"]).median(axis=1), axis=0) for k, v in T.items()}
    ch_std = [float(np.nanstd(c.where(p["M"]).to_numpy())) or 1.0 for c in ch]
    Fs, Xs, Ys, R, D = [], [], [], [], []
    absr = T["day"].abs()
    for i in range(hr.WIN, len(p["M"]) - 1, 2):                      # every 2nd day
        cols, f, X = rows_at(F, ms, p["M"], ch, ch_std, i, market)
        if f is None or len(cols) < 10:
            continue
        Fs.append(f)
        Xs.append(X)
        Ys.append(np.stack([rel[k].iloc[i].to_numpy()[cols] for k in TARGETS], 1))
        R.append(absr.iloc[i].to_numpy()[cols])
        D.append(np.full(len(cols), i))
    if log:
        log("  session split %s: %d rows" % (market, sum(len(x) for x in Fs)))
    return (np.concatenate(Fs).astype(np.float32), np.concatenate(Xs), np.concatenate(Ys), np.concatenate(R),
            p["M"].index[np.concatenate(D)], ch_std)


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
        d = pd.read_csv(io.StringIO(r.text), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    except Exception as exc:
        if log:
            log("  session split: policy rates not refreshed (%s)" % str(exc)[:80])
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


def train(db_path=None, log=print):
    """Per market: LightGBM + ExtraTrees + the nets for every target its rules use, and the move-size model
    when a rule filters on it. Trees on the CPU while the nets train hr.NET_SLOTS at a time on the GPU."""
    from concurrent.futures import ThreadPoolExecutor

    import lightgbm as lgb
    import torch
    from sklearn.ensemble import ExtraTreesClassifier
    os.makedirs(MODEL_DIR, exist_ok=True)
    refresh_hourly(log)
    if "FOREX" in MARKETS:
        refresh_rates(db_path, log)
    meta = {"trained": dt.date.today().isoformat(), "device": str(hr._device()), "version": VERSION, "markets": {}}
    for market in MARKETS:
        F, X, Y, R, dates, ch_std = training_set(db_path or DB_PATH, market, log)
        S, norm = hr.scalars(X)
        Fn = np.nan_to_num(F)
        need = parts(market)
        va = dates >= dates.max() - pd.Timedelta(days=365)
        base = os.path.join(MODEL_DIR, market)

        def trees(t, y, ok):
            Ft = Fn[:, target_cols(market, t)]
            _save_booster(lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=2000,
                                             subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                             n_jobs=max(1, hr.CORES - 1)).fit(Ft[ok], y[ok]), "%s_%s_lgb.txt" % (base, t))
            idx = np.where(ok)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=500, max_features=0.4,
                                      n_jobs=max(1, hr.CORES - 1), random_state=7).fit(Ft[idx], y[idx])
            with open("%s_%s_et.pkl" % (base, t), "wb") as fh:
                pickle.dump(et, fh)

        def one_net(job):
            t, kind, s, y, ok = job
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
                futs.append(tree_pool.submit(trees, t, y, ok))
                jobs += [(t, kind, s, y, ok) for kind in ("tf", "gru") for s in SEEDS]
            if any(f_ in ("small_move", "big_move") for m_, _, _, f_ in RULES if m_ == market):
                ok = ~np.isnan(R)
                futs.append(tree_pool.submit(lambda: _save_booster(lgb.LGBMRegressor(
                    n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=1000, subsample=0.7,
                    subsample_freq=1, verbose=-1, n_jobs=max(1, hr.CORES - 1)).fit(Fn[ok], np.log(R[ok] + 1e-4)),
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


def oof_path(market):
    return os.path.join(MODEL_DIR, "oof_day_%s.pkl" % market)


def build_oof(db_path=None, log=print, markets=None):
    """Walk-forward history of every market's DAY probability, every day, for train_timing --signal session: the
    same assembly as the live models (LightGBM + ExtraTrees + Transformer + GRU on the target's columns), fitted on
    the years before each test block and scoring only the block, so the timing policy learns on what the model
    would have said then (the champion's history is in-sample). Nets train on every 2nd day as in train().
    Writes MODEL_DIR/oof_day_<MARKET>.pkl = DataFrame(date, asset, prob). About an hour on the GPU."""
    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesClassifier
    os.makedirs(MODEL_DIR, exist_ok=True)
    for market in markets or MARKETS:
        p = frames(db_path or DB_PATH, market)
        F, ms, ch = features(p)
        rel = targets(p)["day"].where(p["M"])
        rel = rel.sub(rel.median(axis=1), axis=0)
        ch_std = [float(np.nanstd(c.where(p["M"]).to_numpy())) or 1.0 for c in ch]
        Fs, Xs, Y, D, N = [], [], [], [], []
        for i in range(hr.WIN, len(p["M"]) - 1):
            cols, f, X = rows_at(F, ms, p["M"], ch, ch_std, i, market)
            if f is None or len(cols) < 10:
                continue
            Fs.append(f[:, target_cols(market, "day")].astype(np.float32))
            Xs.append(X)
            Y.append(rel.iloc[i].to_numpy()[cols])
            D.append(np.full(len(cols), i))
            N.append(p["C"].columns[cols].to_numpy())
        Fn, X, y = np.nan_to_num(np.concatenate(Fs)), np.concatenate(Xs), np.concatenate(Y)
        dates, names = p["M"].index[np.concatenate(D)], np.concatenate(N)
        S, _ = hr.scalars(X)
        yr, even = dates.year.to_numpy(), (pd.factorize(dates, sort=True)[0] % 2) == 0
        ok, yb = ~np.isnan(y) & (y != 0), (y > 0).astype(np.float32)
        P = np.full(len(y), np.nan, np.float32)
        for a, b, c, d in OOF_SPLITS_CRYPTO if market == "CRYPTO" else OOF_SPLITS:
            tr, va, te = ok & (yr <= a), ok & (yr > a) & (yr <= b), (yr >= c) & (yr <= d)
            trva = tr | va
            if trva.sum() < 1000 or not te.any():
                continue
            pl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                    min_child_samples=min(2000, trva.sum() // 50), subsample=0.7, subsample_freq=1,
                                    colsample_bytree=0.7, verbose=-1, n_jobs=max(1, hr.CORES - 1)
                                    ).fit(Fn[trva], yb[trva]).predict_proba(Fn[te])[:, 1]
            idx = np.where(trva)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            pe = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=min(500, len(idx) // 200), max_features=0.4,
                                      n_jobs=max(1, hr.CORES - 1), random_state=7
                                      ).fit(Fn[idx], yb[idx]).predict_proba(Fn[te])[:, 1]
            trn, van = tr & even, va & even
            nets = [hr._pred_net(hr._fit_net(kind, X[trn], S[trn], yb[trn], X[van], S[van], yb[van], s), X[te], S[te])
                    for kind in ("tf", "gru") for s in SEEDS]
            P[te] = ((pl + pe) / 2 + np.mean(nets, 0)) / 2
            if log:
                log("  session split %s day walk-forward %d-%d done" % (market, c, d))
        out = pd.DataFrame({"date": dates, "asset": names, "prob": P}).dropna()
        out.to_pickle(oof_path(market))
        if log:
            log("  session split %s: %d walk-forward day rows -> %s" % (market, len(out), oof_path(market)))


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
def score_today(db_path=None):
    """DataFrame (date, market, target, asset, prob, q, size_q, calm) for every market's latest full day."""
    import lightgbm as lgb
    import torch
    meta = _meta()
    if meta and meta.get("version", 1) != VERSION:
        return pd.DataFrame()                                          # models of another input set: refit first
    start = pd.Timestamp(dt.date.today()) - pd.Timedelta(days=HISTORY_DAYS)
    out = []
    for market in MARKETS:
        mm = meta["markets"].get(market) if meta else None
        p = frames(db_path or DB_PATH, market, start) if mm else None
        if p is None:
            continue
        F, ms, ch = features(p)
        n = p["M"].sum(axis=1)
        i = int(np.where(n >= 0.5 * n.iloc[-60:].max())[0][-1])          # the newest day most names share
        cols, f, X = rows_at(F, ms, p["M"], ch, mm["ch_std"], i, market)
        if f is None or len(cols) < 10:
            continue
        Fn = np.nan_to_num(f)
        S, _ = hr.scalars(X, (np.array(mm["norm_mean"]), np.array(mm["norm_std"])))
        base = os.path.join(MODEL_DIR, market)
        vol = ms["m_vol20"].iloc[:i + 1]                                  # past only
        calm = bool(vol.rank(pct=True).iloc[-1] < 1 / 3) if vol.notna().sum() >= 250 else False
        size_q = np.full(len(cols), np.nan)
        if os.path.exists(base + "_size.txt"):
            with open(base + "_size.txt", encoding="utf-8") as fh:
                size_q = pd.Series(lgb.Booster(model_str=fh.read()).predict(Fn)).rank(pct=True).to_numpy()
        for t in parts(market):
            if not os.path.exists("%s_%s_lgb.txt" % (base, t)):
                continue                                               # a part added after the last fit: [SS] refits
            with open("%s_%s_lgb.txt" % (base, t), encoding="utf-8") as fh:
                p_l = lgb.Booster(model_str=fh.read()).predict(Fn[:, target_cols(market, t)])
            with open("%s_%s_et.pkl" % (base, t), "rb") as fh:
                p_e = pickle.load(fh).predict_proba(Fn[:, target_cols(market, t)])[:, 1]
            nets = []
            for kind in ("tf", "gru"):
                for s in SEEDS:
                    net = hr._make(kind, S.shape[1])
                    net.load_state_dict(torch.load("%s_%s_%s%d.pt" % (base, t, kind, s), map_location="cpu"))
                    nets.append(hr._pred_net(net.eval(), X, S))
            prob = ((p_l + p_e) / 2 + np.mean(nets, 0)) / 2
            rank_of = prob
            if market == "FOREX" and os.path.exists(base + "_cur_lgb.txt"):
                with open(base + "_cur_lgb.txt", encoding="utf-8") as fh:
                    cur = currency_scores(currency_frames(p, db_path)[0], p["M"].index[i], lgb.Booster(model_str=fh.read()))
                rk = lambda v: pd.Series(v).rank(pct=True).fillna(0.5).to_numpy()
                # the calls rank the blend (q); prob stays the assembly's, the number the timing policy was fitted on
                rank_of = (rk(prob) + rk(pair_scores(p["C"].columns[cols], cur))) / 2
            out.append(pd.DataFrame({"date": p["M"].index[i], "market": market, "target": t,
                                     "asset": p["C"].columns[cols], "prob": prob,
                                     "q": pd.Series(rank_of).rank(pct=True).to_numpy(), "size_q": size_q, "calm": calm}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def apply_rules(today):
    """The calls of RULES on a score_today frame: list of (date, market, target, asset, side, prob, q)."""
    calls = []
    for market, t, side, flt in RULES:
        d = today[(today.market == market) & (today.target == t)]
        if d.empty:
            continue
        top = RULE_TOP.get((market, t, side), TOP)
        pick = d.q > 1 - top if side == "BUY" else d.q <= top
        if flt == "small_move":
            pick &= d.size_q < 1 / 3
        elif flt == "big_move":
            pick &= d.size_q > 2 / 3
        elif flt == "calm_market":
            pick &= d.calm.astype(bool)
        calls += [(str(pd.Timestamp(r.date).date()), market, t, r.asset, side, float(r.prob), float(r.q))
                  for r in d[pick].itertuples()]
    return calls


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, "
                "prob REAL, q REAL, written_at TEXT, PRIMARY KEY (date, target, asset))")
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE_ALL} (date TEXT, market TEXT, target TEXT, asset TEXT, side TEXT, "
                "prob REAL, q REAL, strong INTEGER, written_at TEXT, PRIMARY KEY (date, target, asset))")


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
            if not have(con, TABLE_ALL, day, market):
                strong = {(c[2], c[3]) for c in picked}
                every += [(day, market, r.target, r.asset, call_side(market, r.target, r.q), float(r.prob), float(r.q),
                           int((r.target, r.asset) in strong), stamp) for r in part.itertuples()]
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


# ---------------------------------------------------------------- forward record
def score_rows(log, panels):
    """Score logged calls on the next bar. `panels` = {market: frames()}. Adds ret, right (BUY right when
    ret > 0, SELL when < 0; flat moves are not scored) and base (share of the market's names moving the
    call's way that night / session / day = the same side taken on every name)."""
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


def record_summary(db_path=None):
    """{"rules": [per market / target / side], "total": {...}} or {} before any call is scored."""
    s = scored(db_path)
    if s.empty:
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
    log = log[log.date == log.groupby("market").date.transform("max")]
    out = {}
    for a, x in log.groupby("asset"):
        sa = s[s.asset == a].sort_values("date", ascending=False) if len(s) else s
        st = sa[sa.strong == 1] if len(sa) else sa
        n = len(sa)
        today = [{"date": r.date, "target": r.target, "side": r.side, "strong": int(r.strong),
                  "conf": float(r.q if r.side == "BUY" else 1 - r.q)} for r in x.sort_values("target").itertuples()]
        out[a] = {"market": x.market.iloc[0], "today": today, "calls": n,
                  "correct": int(sa.right.sum()) if n else 0, "missed": int(n - sa.right.sum()) if n else 0,
                  "acc": float(sa.right.mean()) if n else None,
                  "strong_calls": len(st), "strong_correct": int(st.right.sum()) if len(st) else 0,
                  "recent": sa.head(10)[["date", "target", "side", "ret", "right"]].to_dict("records") if n else []}
    key = lambda kv: (kv[1]["market"], -max(c["strong"] for c in kv[1]["today"]),
                      -max(c["conf"] for c in kv[1]["today"]), kv[0])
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
            old = pd.read_sql("SELECT date, asset, sig_shown side, actual_next_ret ret FROM prediction_log "
                              "WHERE actual_next_ret IS NOT NULL AND actual_next_ret != 0", con)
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
    a = ap.parse_args(argv)
    if a.train:
        train()
    if a.oof:
        build_oof()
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
