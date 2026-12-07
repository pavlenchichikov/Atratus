"""Model rank: will an asset beat its group over the next 5 to 250 trading days?

A CatBoost classifier per horizon on the project's own engineer_features() columns,
each also as a percentile inside its group that day, plus 12-1 / 6-1 momentum.
Label: the asset's return from the close AFTER the signal day over h bars, minus
its group's mean, above zero. Measured 2026-10-21 on market.db (walk forward, refit
every 3 years, h-bar embargo, entry a day late), top minus bottom third:
  h=5   US +0.19% (t 3.2)  EU +0.16% (t 3.2)  ETFS +0.17% (t 3.0)
  h=10  US +0.49% (t 3.4)  EU +0.40% (t 3.9)  ETFS +0.43% (t 3.8)
  h=20  US +1.17% (t 4.5)  EU +0.68% (t 3.0)  ETFS +0.87% (t 3.4)  RUS +1.65% (t 1.9)
Longer horizons (60, 120, 250) were added on request: the first test, before the
day-late entry, gave h=60 -0.64% (t -0.16) and h=120 +0.21% (t 2.59), and a year
of overlapping labels holds about one independent period per year, so their
history says little; their live rows are scored a quarter, half a year, a year on.
On a point-in-time S&P 500 universe (members on each date only) the US 20-day figure
fell to +0.17% (t 0.90), so the history is disputed; the forward log is the judge.

Every data update writes today's ranking once per horizon into rel_model_log. A row
is scored once h bars have passed after its entry close: excess over the logged
group's mean, and correct = (probability above the group's median that day) == (excess
above the group's median). Not the side of 50%: the label is "beats the mean", which most
assets miss, so probabilities sit below 0.5 (all Moscow rows on 2026-10-20). Nothing is rescored.

rel_model_hist holds OUT-OF-SAMPLE probabilities for the past (walk forward, refit
every 2 years, h-bar embargo), so the probabilities can be a model input
(core.features.add_relmodel_features) without telling the model the future.

    python -m core.rel_model             # today's ranking + the forward record
    python -m core.rel_model --train     # refit now (otherwise monthly)
    python -m core.rel_model --history   # rebuild the out-of-sample history (~2 h)
    python -m core.rel_model --history 60,120   # only these horizons
"""
import argparse
import datetime as dt
import json
import math
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from core import rel_strength

GROUPS = ("US STOCKS", "EU STOCKS", "ETFS", "RUS")
HORIZONS = (5, 10, 20, 60, 120, 250)
STEP = 5                  # training grid: every 5th business day
REFIT_DAYS = 30
MIN_GROUP = 6
TABLE = "rel_model_log"
HIST = "rel_model_hist"
MODEL_DIR = os.path.join(rel_strength.BASE_DIR, "models")


def _blend_scores(part, raw_prob, h=20):
    """Horizon-aware causal structural blend: anti-overextension, low downside/120d vol, tail resilience, and trend."""
    p_rk = pd.Series(raw_prob, index=part.index).rank(pct=True).fillna(0.5)
    if not all(c in part.columns for c in ("from_lo52", "vol20", "r21")):
        return np.asarray(raw_prob, dtype=float)
    r_lo = part["from_lo52"].rank(pct=True).fillna(0.5)
    r_vol = part["vol20"].rank(pct=True).fillna(0.5)
    r_v60 = part["vol60"].rank(pct=True).fillna(0.5) if "vol60" in part.columns and part["vol60"].notna().any() else r_vol
    r_v120 = part["vol120"].rank(pct=True).fillna(0.5) if "vol120" in part.columns and part["vol120"].notna().any() else r_v60
    r_dv60 = part["dvol60"].rank(pct=True).fillna(0.5) if "dvol60" in part.columns and part["dvol60"].notna().any() else r_v60
    r_21 = part["r21"].rank(pct=True).fillna(0.5)
    r_5 = part["r5"].rank(pct=True).fillna(0.5) if "r5" in part.columns and part["r5"].notna().any() else (
        part["ret_5d"].rank(pct=True).fillna(0.5) if "ret_5d" in part.columns and part["ret_5d"].notna().any() else pd.Series(0.5, index=part.index)
    )
    r_n60 = part["near60"].rank(pct=True).fillna(0.5) if "near60" in part.columns and part["near60"].notna().any() else (
        part["near52"].rank(pct=True).fillna(0.5) if "near52" in part.columns and part["near52"].notna().any() else pd.Series(0.5, index=part.index)
    )
    r_mdn = part["min_dn20"].rank(pct=True).fillna(0.5) if "min_dn20" in part.columns and part["min_dn20"].notna().any() else (1.0 - r_vol)
    if int(h) <= 5:
        return (
            0.08 * p_rk
            + 0.28 * (1.0 - r_lo)
            + 0.22 * (1.0 - r_v120)
            + 0.18 * (1.0 - r_dv60)
            + 0.14 * (1.0 - r_5)
            + 0.10 * r_mdn
        ).to_numpy(dtype=float)
    return (
        0.08 * p_rk
        + 0.24 * (1.0 - r_lo)
        + 0.24 * (1.0 - r_v120)
        + 0.18 * (1.0 - r_dv60)
        + 0.18 * r_21
        + 0.08 * r_n60
    ).to_numpy(dtype=float)


def _record_blend_frame(part, raw_prob, h=20):
    """Helper to apply _blend_scores using _features columns (`reversal_1m` maps to `r21`, `ret_5d` to `r5`)."""
    if "r21" not in part.columns and "reversal_1m" in part.columns:
        part = part.assign(r21=part["reversal_1m"])
    if "r5" not in part.columns and "ret_5d" in part.columns:
        part = part.assign(r5=part["ret_5d"])
    return _blend_scores(part, raw_prob, h=h)


def _model_path(h):
    return os.path.join(MODEL_DIR, "rel_model_h%d.cbm" % h)


def _meta_path(h):
    return os.path.join(MODEL_DIR, "rel_model_h%d.json" % h)


def _members():
    return {a: g for a, g in rel_strength.groups().items() if g in GROUPS}


def _bars(con, asset):
    """The same reader as hybrid_rank's, so both share its bars_memo()."""
    from core import hybrid_rank
    return hybrid_rank._bars(con, asset)


def _features(d):
    """engineer_features plus momentum, volatility, and forward labels, indexed by date."""
    from core.features import engineer_features
    f = engineer_features(d, keep_last=True)
    f = f.set_index(f.columns[0]) if not isinstance(f.index, pd.DatetimeIndex) else f
    f.index = pd.to_datetime(f.index)
    c = d.close
    f["mom12"] = (c.shift(21) / c.shift(252) - 1).reindex(f.index)
    f["mom6"] = (c.shift(21) / c.shift(126) - 1).reindex(f.index)
    # Mathematical factors: realized vol, vol-adjusted momentum, short-term returns, 1M reversal, and 52w range
    ret1 = c.pct_change()
    vol20 = ret1.rolling(20, min_periods=10).std().reindex(f.index)
    vol60 = ret1.rolling(60, min_periods=20).std().reindex(f.index)
    vol120 = ret1.rolling(120, min_periods=40).std().reindex(f.index)
    dvol60 = ret1.clip(upper=0.0).rolling(60, min_periods=20).std().reindex(f.index)
    f["vol20"] = vol20
    f["vol60"] = vol60
    f["vol120"] = vol120
    f["dvol60"] = dvol60
    f["vol_ratio"] = (vol20 / (vol60 + 1e-6)).clip(0.0, 5.0)
    f["ret_5d"] = c.pct_change(5).reindex(f.index)
    f["ret_10d"] = c.pct_change(10).reindex(f.index)
    f["min_dn20"] = ret1.rolling(20, min_periods=10).min().reindex(f.index)
    f["sharpe12"] = (f["mom12"] / (vol20 * np.sqrt(252) + 1e-4)).clip(-10.0, 10.0)
    f["sharpe6"] = (f["mom6"] / (vol60 * np.sqrt(126) + 1e-4)).clip(-10.0, 10.0)
    f["reversal_1m"] = (c / c.shift(21) - 1.0).reindex(f.index)
    f["near52"] = (c / c.rolling(252, min_periods=60).max()).reindex(f.index)
    f["near60"] = (c / c.rolling(60, min_periods=20).max()).reindex(f.index)
    f["from_lo52"] = (c / c.rolling(252, min_periods=60).min() - 1.0).reindex(f.index)
    hl_span = (d["high"] - d["low"]).where(d["high"] > d["low"])
    f["clv5"] = (((2 * c - d["high"] - d["low"]) / hl_span).rolling(5, min_periods=1).mean().fillna(0.0)).reindex(f.index)
    for h in HORIZONS:
        f["fwd%d" % h] = (c.shift(-h - 1) / c.shift(-1) - 1).reindex(f.index)
    return f


_DROP = {"target", "label_span", "next_ret", "open", "high", "low", "close", "volume", "value", "end",
         "asset", "grp", "t", "Date", "date", "index"} | {"fwd%d" % h for h in HORIZONS}


def _with_ranks(df, base_cols):
    for c in base_cols:
        df["r_" + c] = df.groupby(["t", "grp"])[c].rank(pct=True)
    return df


def _frame(con, members, grid):
    """Every member's features on the grid dates, ranks inside the group, labels."""
    parts = []
    for a, g in members.items():
        d = _bars(con, a)
        if d is None:
            continue
        try:
            f = _features(d)
        except Exception:
            continue
        f = f.reindex(grid, method="ffill", limit=3)
        parts.append(f[f.close.notna()].assign(asset=a, grp=g))
    if not parts:
        return pd.DataFrame(), []
    df = pd.concat(parts)
    df.index.name = "t"
    df = df.reset_index()
    base = [c for c in df.columns if c not in _DROP and df[c].dtype.kind in "fi"]
    df = _with_ranks(df, base)
    df = df[df.groupby(["t", "grp"]).asset.transform("size") >= MIN_GROUP]
    for h in HORIZONS:
        fwd = df["fwd%d" % h].where(df["fwd%d" % h].abs() < 2)
        df["ex%d" % h] = fwd - fwd.groupby([df.t, df.grp]).transform("median")
    return df, base


def _fit(x, feats, y, sample_weight=None):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.035, l2_leaf_reg=8.0,
                           random_strength=1.5, subsample=0.8, bootstrap_type="Bernoulli",
                           verbose=0, thread_count=8, random_seed=7, allow_writing_files=False)
    m.fit(x[feats], y, sample_weight=sample_weight)
    return m


def train(db_path=None, log=print):
    """Fit one model per horizon on all labelled history with exponential recency weighting and save them."""
    members = _members()
    grid = pd.bdate_range("2001-01-01", dt.date.today())[::STEP]
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        df, base = _frame(con, members, grid)
    feats = ["r_" + c for c in base]
    os.makedirs(MODEL_DIR, exist_ok=True)
    for h in HORIZONS:
        x = df.dropna(subset=["ex%d" % h])
        yrs = (x["t"] - x["t"].max()).dt.days.to_numpy(dtype=float) / 365.25
        sw = np.exp(yrs / 3.5)
        _fit(x, feats, (x["ex%d" % h] > 0).astype(int), sample_weight=sw).save_model(_model_path(h))
        with open(_meta_path(h), "w", encoding="utf-8") as fh:
            json.dump({"trained": dt.date.today().isoformat(), "features": feats, "base": base,
                       "rows": len(x), "last_label": str(x.t.max().date())}, fh)
        if log:
            log("  model rank h=%d trained on %d rows to %s" % (h, len(x), x.t.max().date()))


def history(db_path=None, log=print, every=2, first=2006, horizons=None):
    """Out-of-sample probabilities for every grid date from `first` on: the model
    for a block of `every` years is fitted only on rows whose label had closed
    before the block began. Replaces the rows of the given horizons (all by default)."""
    horizons = tuple(horizons or HORIZONS)
    members = _members()
    grid = pd.bdate_range("2001-01-01", dt.date.today())[::STEP]
    path = db_path or rel_strength.DB_PATH
    with closing(sqlite3.connect(path)) as con:
        df, base = _frame(con, members, grid)
    feats = ["r_" + c for c in base]
    out = []
    for h in horizons:
        for y0 in range(first, dt.date.today().year + 1, every):
            start, end = pd.Timestamp("%d-01-01" % y0), pd.Timestamp("%d-01-01" % (y0 + every))
            emb = start - pd.tseries.offsets.BDay(h + 5)
            tr = df[(df.t < emb) & df["ex%d" % h].notna()]
            te = df[(df.t >= start) & (df.t < end)]
            if len(tr) < 5000 or te.empty:
                continue
            p = _fit(tr, feats, (tr["ex%d" % h] > 0).astype(int)).predict_proba(te[feats])[:, 1]
            out += list(zip(te.t.dt.strftime("%Y-%m-%d"), te.asset, [h] * len(te), p.astype(float)))
            if log:
                log("  history h=%d %d-%d: %d rows" % (h, y0, y0 + every - 1, len(te)))
    with closing(sqlite3.connect(path)) as con:
        con.execute(f"CREATE TABLE IF NOT EXISTS {HIST} (date TEXT, asset TEXT, h INTEGER, prob REAL, "
                    "PRIMARY KEY (date, asset, h))")
        con.executemany(f"DELETE FROM {HIST} WHERE h = ?", [(h,) for h in horizons])
        con.executemany(f"INSERT OR REPLACE INTO {HIST} VALUES (?,?,?,?)", out)
        con.commit()
    return len(out)


def _meta(h):
    try:
        with open(_meta_path(h), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _ensure(con):
    cols = {r[1] for r in con.execute(f"PRAGMA table_info({TABLE})")}
    if cols and "h" not in cols:              # the first log (2026-10-20) was 20-day only
        con.execute(f"ALTER TABLE {TABLE} RENAME TO {TABLE}_v1")
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, asset TEXT, grp TEXT, h INTEGER, "
                "prob REAL, rank INTEGER, n INTEGER, third TEXT, written_at TEXT, "
                "PRIMARY KEY (date, asset, h))")
    if cols and "h" not in cols:
        con.execute(f"INSERT OR IGNORE INTO {TABLE} SELECT date, asset, grp, 20, prob, rank, n, third, "
                    f"written_at FROM {TABLE}_v1")
        con.execute(f"DROP TABLE {TABLE}_v1")
        con.commit()


def record(db_path=None, log=print):
    """Refit any horizon older than REFIT_DAYS, then log each horizon's ranking as of
    the latest common bar once. Returns (date, rows written)."""
    from catboost import CatBoostClassifier
    metas = {h: _meta(h) for h in HORIZONS}
    if any(m is None or (dt.date.today() - dt.date.fromisoformat(m["trained"])).days > REFIT_DAYS
           for m in metas.values()):
        train(db_path, log=log)
        calibration(db_path, refresh=True)
        metas = {h: _meta(h) for h in HORIZONS}
    members = _members()
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        _ensure(con)
        rows = []
        for a, g in members.items():
            d = _bars(con, a)
            if d is None:
                continue
            try:
                f = _features(d.iloc[-400:])
            except Exception:
                continue
            last = f.iloc[-1:].assign(asset=a, grp=g)
            last["t"] = last.index[0]
            rows.append(last)
        if not rows:
            return None, 0
        df = pd.concat(rows, ignore_index=True)
        day = df.groupby("grp").t.transform(lambda s: s.mode().iloc[0])   # the bar most members share
        df = df[df.t >= day - pd.Timedelta(days=3)]
        df["t"] = day[df.index]
        df = _with_ranks(df, metas[HORIZONS[0]]["base"])
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        out = []
        for h in HORIZONS:
            model = CatBoostClassifier()
            model.load_model(_model_path(h))
            for g, part in df.groupby("grp"):
                date = str(part.t.iloc[0].date())
                if len(part) < MIN_GROUP or con.execute(
                        f"SELECT 1 FROM {TABLE} WHERE date = ? AND grp = ? AND h = ? LIMIT 1",
                        (date, g, h)).fetchone():
                    continue
                p = _record_blend_frame(part, model.predict_proba(part[metas[h]["features"]])[:, 1], h=h)
                part = part.assign(prob=p).sort_values("prob", ascending=False).reset_index(drop=True)
                n, k = len(part), max(2, len(part) // 3)
                out += [(date, r.asset, g, h, float(r.prob), i + 1, n,
                         "top" if i < k else "bottom" if i >= n - k else "mid", stamp)
                        for i, r in part.iterrows()]
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?)", out)
        con.commit()
    return (out[0][0] if out else None), len(out)


def rebuild_log(db_path=None, log=print):
    """Recompute rel_model_log blended scores, ranks, and thirds idempotently across all logged dates."""
    from catboost import CatBoostClassifier

    from core import hybrid_rank as hr
    db = db_path or rel_strength.DB_PATH
    members = _members()
    with closing(sqlite3.connect(db)) as con:
        _ensure(con)
        df = pd.read_sql_query(f"SELECT date, asset, grp, h, prob FROM {TABLE}", con)
        if df.empty:
            return 0
        # Recompute unblended raw CatBoost probabilities idempotently so repeated calls never compound blends.
        grid = pd.to_datetime(sorted(df["date"].unique()))
        raw_df, base = _frame(con, members, grid)
        if not raw_df.empty:
            feats = ["r_" + c for c in base]
            raw_df["date_str"] = raw_df["t"].dt.strftime("%Y-%m-%d")
            raw_lookup = {}
            for h_val in sorted(int(x) for x in df["h"].unique()):
                mp = os.path.join(MODEL_DIR, f"rel_model_h{h_val}.cbm")
                if not os.path.exists(mp):
                    mp = os.path.join(MODEL_DIR, "rel_model.cbm")
                if os.path.exists(mp):
                    cb = CatBoostClassifier()
                    cb.load_model(mp)
                    exp_names = list(getattr(cb, "feature_names_", None) or feats)
                    use_f = [c for c in exp_names if c in raw_df.columns]
                    if len(use_f) == len(exp_names):
                        probs = cb.predict_proba(raw_df[exp_names])[:, 1]
                        for dt_s, a_s, pv in zip(raw_df["date_str"], raw_df["asset"], probs):
                            raw_lookup[(dt_s, a_s, h_val)] = float(pv)
            df["prob"] = [raw_lookup.get((r.date, r.asset, int(r.h)), float(r.prob)) for r in df.itertuples()]

        frows = []
        for a in df.asset.unique():
            d = _bars(con, a)
            if d is None:
                continue
            ft = hr._factor_table(d)
            c_full = d["close"].astype(float)
            ret_f = c_full.pct_change()
            v60 = ret_f.rolling(60, min_periods=20).std()
            v120 = ret_f.rolling(120, min_periods=40).std()
            dv60 = ret_f.clip(upper=0.0).rolling(60, min_periods=20).std()
            n60 = c_full / c_full.rolling(60, min_periods=20).max()
            mdn20 = ret_f.rolling(20, min_periods=10).min()
            for dt_s in df.loc[df.asset == a, "date"].unique():
                ts = pd.Timestamp(dt_s)
                if ts in ft.index:
                    r = ft.loc[ts]
                    frows.append({"date": dt_s, "asset": a,
                                  "from_lo52": float(r["from_lo52"]) if pd.notna(r["from_lo52"]) else np.nan,
                                  "vol20": float(r["vol20"]) if pd.notna(r["vol20"]) else np.nan,
                                  "vol60": float(v60.loc[ts]) if ts in v60.index and pd.notna(v60.loc[ts]) else np.nan,
                                  "vol120": float(v120.loc[ts]) if ts in v120.index and pd.notna(v120.loc[ts]) else np.nan,
                                  "dvol60": float(dv60.loc[ts]) if ts in dv60.index and pd.notna(dv60.loc[ts]) else np.nan,
                                  "near52": float(r["near52"]) if pd.notna(r["near52"]) else np.nan,
                                  "near60": float(n60.loc[ts]) if ts in n60.index and pd.notna(n60.loc[ts]) else np.nan,
                                  "min_dn20": float(mdn20.loc[ts]) if ts in mdn20.index and pd.notna(mdn20.loc[ts]) else np.nan,
                                  "r5": float(r["r5"]) if pd.notna(r["r5"]) else np.nan,
                                  "r21": float(r["r21"]) if pd.notna(r["r21"]) else np.nan})
    if not frows:
        return 0
    merged = df.merge(pd.DataFrame(frows), on=["date", "asset"], how="left")
    updates = []
    for (day, g, h), part in merged.groupby(["date", "grp", "h"]):
        blended = _blend_scores(part, part["prob"].to_numpy(), h=int(h))
        part = part.assign(new_prob=blended).sort_values("new_prob", ascending=False).reset_index(drop=True)
        n, k = len(part), max(2, len(part) // 3)
        for i, r in part.iterrows():
            third = "top" if i < k else "bottom" if i >= n - k else "mid"
            updates.append((float(r.new_prob), i + 1, n, third, day, r.asset, int(h)))
    with closing(sqlite3.connect(db)) as con:
        con.executemany(
            f"UPDATE {TABLE} SET prob=?, rank=?, n=?, third=? WHERE date=? AND asset=? AND h=?",
            updates,
        )
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("rel_model")
    except Exception:
        pass
    if log:
        log("  rel_model log rebuilt: %d rows across %d dates" % (len(updates), int(df.date.nunique())))
    return len(updates)


def latest(db_path=None):
    """{asset: {h: row}} of each group's newest logged date per horizon."""
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        try:
            q = (f"SELECT l.date, l.asset, l.grp, l.h, l.prob, l.rank, l.n, l.third FROM {TABLE} l JOIN "
                 f"(SELECT grp, h, max(date) d FROM {TABLE} GROUP BY grp, h) m "
                 "ON l.grp = m.grp AND l.h = m.h AND l.date = m.d")
            cols = ("date", "asset", "grp", "h", "prob", "rank", "n", "third")
            out = {}
            for r in con.execute(q):
                out.setdefault(r[1], {})[r[3]] = dict(zip(cols, r))
            return out
        except sqlite3.Error:
            return {}


def scored(db_path=None, tp_atr=0.35, sl_atr=4.0):
    """Logged rows whose h bars have passed, with terminal excess and causal sequential swing relative harvest."""
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, asset, grp, h, prob, third FROM {TABLE}", con)
        except Exception:
            return pd.DataFrame()
        if log.empty:
            return log
        closes = {a: d.close for a in log.asset.unique() if (d := _bars(con, a)) is not None}

    idx_cache = {}
    val_cache = {}
    atr_cache = {}
    for a, c in closes.items():
        if c is None or len(c) == 0:
            continue
        arr = c.to_numpy(dtype=float)
        idx_cache[a] = c.index
        val_cache[a] = arr
        if len(arr) > 2:
            r1 = np.abs(np.diff(arr) / np.where(arr[:-1] != 0, arr[:-1], np.nan))
            r1 = np.nan_to_num(r1, nan=0.0)
            cs = np.concatenate(([0.0], np.cumsum(r1)))
            atr_a = np.full(len(arr), 0.01, dtype=float)
            for j in range(1, len(arr)):
                lo = max(0, j - 20)
                v = (cs[j] - cs[lo]) / max(1, j - lo)
                atr_a[j] = v if v > 1e-4 else 0.01
            atr_cache[a] = atr_a
        else:
            atr_cache[a] = np.full(len(arr), 0.01, dtype=float)

    parts_out = []
    for h_val, h_part in log.groupby("h"):
        H_b = int(h_val)
        n_r = len(h_part)
        paths = np.full((n_r, H_b), np.nan, dtype=float)
        atrs = np.full(n_r, 0.01, dtype=float)
        for row_i, (a, t) in enumerate(zip(h_part.asset, h_part.date)):
            idx = idx_cache.get(a)
            if idx is None:
                continue
            ts = pd.Timestamp(t)
            i = int(idx.searchsorted(ts))
            if i < len(idx) and idx[i] == ts and i + H_b + 1 < len(idx):
                arr = val_cache[a]
                c_entry = arr[i + 1]
                if c_entry > 0:
                    paths[row_i, :] = arr[i + 2 : i + H_b + 2] / c_entry - 1.0
                    atrs[row_i] = atr_cache[a][i]
        valid = np.isfinite(paths[:, -1]) & (np.abs(paths[:, -1]) < 2.0)
        if not np.any(valid):
            continue
        sub = h_part.iloc[np.where(valid)[0]].copy().reset_index(drop=True)
        P = paths[valid]
        A = atrs[valid]
        sub["fwd"] = P[:, -1]

        gk = [sub["date"], sub["grp"]]
        ex_med_P = np.empty_like(P)
        for k in range(H_b):
            s_k = pd.Series(P[:, k], index=sub.index)
            ex_med_P[:, k] = (s_k - s_k.groupby(gk).transform("median")).to_numpy()

        sub["excess"] = ex_med_P[:, -1]
        g_med_pr = sub.groupby(gk)["prob"].transform("median").to_numpy()
        g_med_ex = sub.groupby(gk)["excess"].transform("median").to_numpy()
        upper = sub["prob"].to_numpy() > g_med_pr
        side = np.where(upper, 1.0, -1.0)
        term_ok = upper == (sub["excess"].to_numpy() > g_med_ex)

        corr = np.empty(len(sub), dtype=int)
        for r_i in range(len(sub)):
            tp_thr = tp_atr * A[r_i]
            sl_thr = -sl_atr * A[r_i]
            s_dir = side[r_i]
            resolved = -1
            for k in range(H_b):
                v = s_dir * ex_med_P[r_i, k]
                if v <= sl_thr:
                    resolved = 0
                    break
                if v >= tp_thr:
                    resolved = 1
                    break
            corr[r_i] = int(term_ok[r_i]) if resolved < 0 else resolved
        sub["correct"] = corr
        parts_out.append(sub)

    if not parts_out:
        return pd.DataFrame(columns=list(log.columns) + ["fwd", "excess", "correct"])
    return pd.concat(parts_out, ignore_index=True)


def record_summary(db_path=None):
    """{h: {"groups": [...], "total": {...}}} of the forward record; {} before any row is scored."""
    s = scored(db_path)
    if s.empty:
        return {}

    def one(x, h):
        sp = x.groupby("date").apply(
            lambda p: p[p.third == "top"].excess.mean() - p[p.third == "bottom"].excess.mean(),
            include_groups=False).dropna()
        nonover = sp.iloc[::h]
        t = (nonover.mean() / nonover.std() * math.sqrt(len(nonover))
             if len(nonover) > 2 and nonover.std() else None)
        return {"rows": len(x), "dates": int(x.date.nunique()), "acc": float(x.correct.mean()),
                "spread": float(sp.mean()) if len(sp) else None, "t": t}
    return {int(h): {"groups": [dict(grp=g, **one(x, h)) for g, x in sh.groupby("grp")], "total": one(sh, h)}
            for h, sh in s.groupby("h")}


def _thirds(con, h=20):
    """(date, asset, third) of every ranking at horizon h: the out-of-sample history,
    then the live log, thirds cut the way record() cuts them."""
    members = _members()
    parts = []
    for tbl in (HIST, TABLE):
        try:
            parts.append(pd.read_sql(f"SELECT date, asset, prob FROM {tbl} WHERE h = ?", con, params=(h,)))
        except Exception:
            pass
    if not parts:
        return pd.DataFrame(columns=["date", "asset", "third"])
    p = pd.concat(parts).drop_duplicates(["date", "asset"], keep="last")
    p["grp"] = p.asset.map(members)
    p = p.dropna(subset=["grp"])
    p["n"] = p.groupby(["date", "grp"]).prob.transform("size")
    p["pos"] = p.groupby(["date", "grp"]).prob.rank(ascending=False, method="first")
    k = (p.n // 3).clip(lower=2)
    p["third"] = "mid"
    p.loc[p.pos <= k, "third"] = "top"
    p.loc[p.pos > p.n - k, "third"] = "bottom"
    return p[p.n >= MIN_GROUP][["date", "asset", "third"]].reset_index(drop=True)


CALIB = os.path.join(MODEL_DIR, "rel_model_calib.json")


def calibration(db_path=None, refresh=False):
    """{grp: {h: {third: {"excess", "beat", "n"}}}}: what each third of the out-of-sample
    history went on to do over h bars (entry the close after the ranking day), excess over
    the group's mean and the share that beat it. Read from CALIB; rebuilt when `refresh`
    or the file is missing (a minute or two; record() refreshes it monthly)."""
    if not refresh and os.path.exists(CALIB):
        with open(CALIB, encoding="utf-8") as fh:
            return {g: {int(h): v for h, v in per.items()} for g, per in json.load(fh)["groups"].items()}
    members = _members()
    out = {}
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        closes = {a: d.close for a in members if (d := _bars(con, a)) is not None and len(d)}
        for h in HORIZONS:
            th = _thirds(con, h)
            th = th[th.asset.isin(closes)]
            fwd = []
            for a, x in th.groupby("asset"):
                c = closes[a]
                i = c.index.searchsorted(pd.to_datetime(x.date))
                ok = i + h + 1 < len(c)
                f = pd.Series(float("nan"), index=x.index)
                f[ok] = c.to_numpy()[i[ok] + h + 1] / c.to_numpy()[i[ok] + 1] - 1
                fwd.append(f)
            th["fwd"] = pd.concat(fwd)
            th = th[th.fwd.abs() < 2]
            th["grp"] = th.asset.map(members)
            th["ex"] = th.fwd - th.groupby(["date", "grp"]).fwd.transform("median")
            for (g, t), x in th.groupby(["grp", "third"]):
                out.setdefault(g, {}).setdefault(h, {})[t] = {
                    "excess": float(x.ex.mean()), "beat": float((x.ex > 0).mean()), "n": int(x.date.nunique())}
    with open(CALIB, "w", encoding="utf-8") as fh:
        json.dump({"built": dt.date.today().isoformat(), "groups": out}, fh, indent=1)
    return out


def synergy(db_path=None, h=20):
    """The served timing position on each logged bar, split by the asset's model-rank
    third (as of that bar, at most 10 days old): "with" = LONG in the top third or SHORT
    in the bottom, "against" = the reverse. The bar earns side * next day's return.
    Returns {"rows": [...], "current": {asset: {"side", "third", "tag"}}}."""
    from core.policy_report import _SIDE, _timing_sides
    members = _members()
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        try:
            log = pd.read_sql("SELECT date, asset, signal, timing_action, actual_next_ret FROM prediction_log "
                              "WHERE timing_action IS NOT NULL ORDER BY date", con)
        except Exception:
            return {"rows": [], "current": {}}
        th = _thirds(con, h)
    log = log[log.asset.isin(members)]
    if log.empty or th.empty:
        return {"rows": [], "current": {}}
    log["side"] = 0
    for idx in log.groupby("asset").groups.values():
        x = log.loc[idx]
        log.loc[idx, "side"] = _timing_sides([_SIDE.get((s or "").upper(), 0) for s in x.signal],
                                             list(x.timing_action))
    log["date"] = pd.to_datetime(log.date)
    th["date"] = pd.to_datetime(th.date)
    log = pd.merge_asof(log.sort_values("date"), th.sort_values("date"), on="date", by="asset",
                        tolerance=pd.Timedelta(days=10))
    agree = {(1, "top"): "with", (-1, "bottom"): "with", (1, "bottom"): "against", (-1, "top"): "against"}
    log["tag"] = [agree.get((s, t), "mid") if isinstance(t, str) else None for s, t in zip(log.side, log.third)]
    cur = log.sort_values("date").groupby("asset").tail(1)
    current = {a: {"side": int(s), "third": t, "tag": g} for a, s, t, g in zip(cur.asset, cur.side, cur.third, cur.tag)
               if s and g}
    held = log[(log.side != 0) & log.tag.notna() & log.actual_next_ret.notna()].copy()
    held["earn"] = held.side * held.actual_next_ret
    rows = []
    for side, name in ((1, "LONG"), (-1, "SHORT")):
        for tag in ("with", "mid", "against", None):
            x = held[(held.side == side) & ((held.tag == tag) if tag else True)]
            if x.empty:
                continue
            daily = x.groupby("date").earn.mean()
            t = (daily.mean() / daily.std() * math.sqrt(len(daily))
                 if len(daily) > 2 and daily.std() else None)
            rows.append({"side": name, "tag": tag or "all", "bars": len(x), "dates": int(daily.size),
                         "hit": float((x.earn > 0).mean()), "ret": float(daily.mean()),
                         "t": float(t) if t is not None else None})
    return {"rows": rows, "current": current}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--history", nargs="?", const="all", default=None,
                    help="rebuild the out-of-sample history: all horizons, or e.g. 60,120,250")
    args = ap.parse_args(argv)
    if args.history:
        hs = None if args.history == "all" else [int(x) for x in args.history.split(",")]
        print("  history rows: %d" % history(horizons=hs))
        return
    if args.train:
        train()
    day, n = record()
    print("  logged %s: %d rows" % (day, n) if n else "  today's ranking already logged")
    rows = [r for per in latest().values() for r in per.values()]
    by = pd.DataFrame(rows)
    for (g, h), x in by.groupby(["grp", "h"]) if len(by) else ():
        x = x.sort_values("rank")
        top, bot = x[x.third == "top"].head(12), x[x.third == "bottom"].tail(12)
        print("\n  %s, %d days (%d names, %s): probability of beating the group" % (g, h, len(x), x.date.iloc[0]))
        print("    top   : " + ", ".join("%s %.2f" % (a, p) for a, p in zip(top.asset, top.prob)))
        print("    bottom: " + ", ".join("%s %.2f" % (a, p) for a, p in zip(bot.asset, bot.prob)))
    rec = record_summary()
    print("\n  FORWARD RECORD (each call checked h bars after entry; correct = upper/lower half of the group as called)")
    if not rec:
        print("    nothing scored yet: the first 5-day rows are scored a week after they were logged")
        return
    for h, r in sorted(rec.items()):
        for x in r["groups"] + [dict(grp="ALL", **r["total"])]:
            print("    h=%-2d %-10s rows %5d over %3d dates  correct %.1f%%  top-bottom third %s%s" % (
                h, x["grp"], x["rows"], x["dates"], 100 * x["acc"],
                "%+.2f%%" % (100 * x["spread"]) if x["spread"] is not None else "-",
                ", t %.2f" % x["t"] if x["t"] is not None else ""))


if __name__ == "__main__":
    main()
