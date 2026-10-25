"""Session split: the trees + nets assembly on the overnight / intraday split of the daily move.

The daily move is split into the overnight gap (open over the previous close) and the session (close over
the open). For each market (RUS, EU, US) and each part, LightGBM + ExtraTrees (on cross-sectional ranks of
the split's past: 1/5/20/60-day overnight and intraday moves against the market, 5/21-day and 12-1 month
returns, volatility, liquidity, distance to the 52-week high, market state) and Transformer x 2 + GRU x 2
(on 20-day windows of overnight, intraday and full moves against the market, the market move, the size of
the move and liquidity) predict whether a name beats the day's median name. Assembly probability =
(mean of the trees + mean of the nets) / 2, ranked inside the market each day.

Measured 2026-10-25, walk forward, side and filter chosen on 2016-2020 and scored on 2021-2026, scored like
the main model's correct (BUY right when the move is up):
    RUS overnight  BUY the top 10%, smallest third of predicted moves   77.3% vs 68.9% BUY-everything, 6/6 yrs
    RUS intraday   SELL the bottom 10%, biggest third of predicted moves 62.8% vs 56.9% SELL-everything, 6/6
    RUS day        SELL the bottom 10%                                   58.0% vs 52.9%, 6/6
    EU overnight   BUY the top 10%                                       56.3% vs 54.0%, 5/6
    EU day         BUY the top 10%                                       54.2% vs 52.3%, 5/6
    US overnight   BUY the top 10% on calm-market days                   61.4% vs 54.7%, 3/5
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
)
MARKETS = tuple(dict.fromkeys(r[0] for r in RULES))
SIDE = {(m, t): sd for m, t, sd, _ in RULES}  # every name gets its market's side for the part; the rank is the confidence
TOP = 0.10                      # the top / bottom tenth of the day's ranking is called
SEEDS = (0, 1)                  # Transformer and GRU copies per target
STALE_OPEN = 0.06               # EU names whose Yahoo open equals the previous close this often are dropped
RU_GAP = 0.07                   # RUS overnight moves bigger than this are dividend gaps (bars are not adjusted)
REFIT_DAYS = 30
HISTORY_DAYS = 700              # bars read to score today (rolling windows reach 250 bars)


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
    O = pd.DataFrame({a: d.open for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    V = pd.DataFrame({a: d.volume * d.close for a, d in cols.items()}).reindex_like(C).where(lambda x: x > 0)
    lr = lambda x: np.log(x).where(lambda v: v.abs() < 0.4)
    on, idr, r = lr(O / C.shift(1)), lr(C / O), lr(C / C.shift(1))
    if market == "EU":
        keep = on.eq(0).sum() <= STALE_OPEN * on.notna().sum()
        C, O, V, on, idr, r = (x.loc[:, keep] for x in (C, O, V, on, idr, r))
    if market == "RUS":
        # ponytail: a size cut, not the dividend calendar; a genuine >7% overnight gap is dropped as well
        gap = on.abs() > RU_GAP
        on, r = on.mask(gap), r.mask(gap)
    M = C.notna() & on.notna() & r.notna()
    return {"C": C, "O": O, "V": V, "on": on, "id": idr, "r": r, "M": M}


def features(p):
    """Wide factor frames (relative to the day's market mean), market state and the net input channels."""
    on, idr, r, M, C, V = p["on"], p["id"], p["r"], p["M"], p["C"], p["V"]
    xm = lambda X: X.sub(X.where(M).mean(axis=1), axis=0)
    F = {"on1": xm(on), "id1": xm(idr), "r1": xm(r)}
    for n in (5, 20, 60):
        F["on%d" % n], F["id%d" % n] = xm(on.rolling(n).sum()), xm(idr.rolling(n).sum())
    F["r5"], F["r21"] = xm(r.rolling(5).sum()), xm(r.rolling(21).sum())
    F["mom12_1"] = xm(r.shift(21).rolling(231, min_periods=180).sum())
    F["vol20"], F["vol60"] = np.log(r.rolling(20).std()), np.log(r.rolling(60).std())
    F["near52"] = C / C.rolling(250, min_periods=200).max()
    F["liq"] = np.log(V.rolling(20, min_periods=10).mean())
    F["gapvol20"] = np.log(on.abs().rolling(20).mean() + 1e-6)
    F["onfrac60"] = on.rolling(60).sum() / (r.abs().rolling(60).sum() + 1e-6)
    mk = r.where(M).mean(axis=1)
    cum = (1 + mk.fillna(0)).cumprod()
    ms = {"m_r1": mk, "m_r5": mk.rolling(5).sum(), "m_r21": mk.rolling(21).sum(),
          "m_vol20": np.log(mk.rolling(20).std()), "m_dd": np.log(cum / cum.rolling(250, min_periods=100).max())}
    liqz = (np.log(V) - np.log(V.rolling(20, min_periods=10).mean())).clip(-3, 3)
    ch = [F["on1"], F["id1"], F["r1"], pd.DataFrame({a: mk for a in C.columns}), F["r1"].abs(), liqz]
    return F, ms, ch


FEATS = ["on1", "id1", "r1", "on5", "id5", "on20", "id20", "on60", "id60", "r5", "r21", "mom12_1", "vol20",
         "vol60", "near52", "liq", "gapvol20", "onfrac60", "m_r1", "m_r5", "m_r21", "m_vol20", "m_dd", "dow"]


def rows_at(F, ms, M, ch, ch_std, i):
    """(names, factor rows, net windows) of every name with data on day index i."""
    cols = np.where(M.iloc[i].to_numpy())[0]
    if i < hr.WIN or not len(cols):
        return cols, None, None
    rk = [F[k].iloc[i].where(M.iloc[i]).rank(pct=True).to_numpy()[cols] for k in FEATS[:18]]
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
        cols, f, X = rows_at(F, ms, p["M"], ch, ch_std, i)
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
    meta = {"trained": dt.date.today().isoformat(), "device": str(hr._device()), "markets": {}}
    for market in MARKETS:
        F, X, Y, R, dates, ch_std = training_set(db_path or DB_PATH, market, log)
        S, norm = hr.scalars(X)
        Fn = np.nan_to_num(F)
        need = [t for m_, t, _, _ in RULES if m_ == market]
        va = dates >= dates.max() - pd.Timedelta(days=365)
        base = os.path.join(MODEL_DIR, market)

        def trees(t, y, ok):
            _save_booster(lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=2000,
                                             subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                             n_jobs=max(1, hr.CORES - 1)).fit(Fn[ok], y[ok]), "%s_%s_lgb.txt" % (base, t))
            idx = np.where(ok)[0]
            if len(idx) > 600000:
                idx = np.random.default_rng(0).choice(idx, 600000, replace=False)
            et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=500, max_features=0.4,
                                      n_jobs=max(1, hr.CORES - 1), random_state=7).fit(Fn[idx], y[idx])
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
        meta["markets"][market] = {"rows": len(F), "last_day": str(dates.max().date()), "ch_std": ch_std,
                                   "norm_mean": norm[0].tolist(), "norm_std": norm[1].tolist()}
        if log:
            log("  session split %s trained (%s)" % (market, ", ".join(need)))
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)


def _meta():
    try:
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def stale(meta=None):
    meta = meta if meta is not None else _meta()
    return meta is None or (dt.date.today() - dt.date.fromisoformat(meta["trained"])).days > REFIT_DAYS


# ---------------------------------------------------------------- today
def score_today(db_path=None):
    """DataFrame (date, market, target, asset, prob, q, size_q, calm) for every market's latest full day."""
    import lightgbm as lgb
    import torch
    meta = _meta()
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
        cols, f, X = rows_at(F, ms, p["M"], ch, mm["ch_std"], i)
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
        for t in dict.fromkeys(t for m_, t, _, _ in RULES if m_ == market):
            with open("%s_%s_lgb.txt" % (base, t), encoding="utf-8") as fh:
                p_l = lgb.Booster(model_str=fh.read()).predict(Fn)
            with open("%s_%s_et.pkl" % (base, t), "rb") as fh:
                p_e = pickle.load(fh).predict_proba(Fn)[:, 1]
            nets = []
            for kind in ("tf", "gru"):
                for s in SEEDS:
                    net = hr._make(kind, S.shape[1])
                    net.load_state_dict(torch.load("%s_%s_%s%d.pt" % (base, t, kind, s), map_location="cpu"))
                    nets.append(hr._pred_net(net.eval(), X, S))
            prob = ((p_l + p_e) / 2 + np.mean(nets, 0)) / 2
            out.append(pd.DataFrame({"date": p["M"].index[i], "market": market, "target": t,
                                     "asset": p["C"].columns[cols], "prob": prob,
                                     "q": pd.Series(prob).rank(pct=True).to_numpy(), "size_q": size_q, "calm": calm}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def apply_rules(today):
    """The calls of RULES on a score_today frame: list of (date, market, target, asset, side, prob, q)."""
    calls = []
    for market, t, side, flt in RULES:
        d = today[(today.market == market) & (today.target == t)]
        if d.empty:
            continue
        pick = d.q > 1 - TOP if side == "BUY" else d.q <= TOP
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
            log("  session split models are from %s: refit with menu [SS] (GPU) or --train" % meta["trained"])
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
                every += [(day, market, r.target, r.asset, SIDE[(market, r.target)], float(r.prob), float(r.q),
                           int((r.target, r.asset) in strong), stamp) for r in part.itertuples()]
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?)", [c + (stamp,) for c in calls])
        con.executemany(f"INSERT OR IGNORE INTO {TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)", every)
        con.commit()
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
    a = ap.parse_args(argv)
    if a.train:
        train()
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
