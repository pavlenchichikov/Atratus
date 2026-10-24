"""Volatility regime: will an asset's next 5 days be rougher than its usual year?

A pooled LightGBM classifier over every asset of the universe. Label: the mean squared daily log return
of the next 5 bars above the asset's median 22-day level of the past year. Inputs: realised variance
over 1/5/22/66 bars, the high-low (Parkinson) variance over 1/5/22 bars, the same against the yearly
median, the downside share, 5/22-day returns, volatility of volatility, VIX and its 5-day change, the
group and the weekday.

Measured 2026-10-24 (walk forward by year, 2010-2026, every 3rd day, ~830 assets): AUC 0.700 and
accuracy 69.6% against 0.691 for a logistic model on the same inputs, better in 13 of 17 years; the base
rate of a rough week is ~39%. Direction is not predicted: this is for sizing and stops (a rough week
calls for a smaller position and a wider stop). Logged every day, scored 5 bars later.

    python -m core.vol_regime            # the forward record
    python -m core.vol_regime --train    # refit (monthly, a few minutes on the CPU)
    python -m core.vol_regime --record   # log today's probabilities (the data update does this)
"""
import argparse
import datetime as dt
import json
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from core import hybrid_rank as hr

DB_PATH = hr.DB_PATH
MODEL_DIR = os.path.join(hr.BASE_DIR, "models", "vol_regime")
TABLE = "vol_regime_log"
H = 5
REFIT_DAYS = 30
STEP = 3                       # every 3rd day in training
ROUGH, CALM = 0.65, 0.35       # probability bands shown as rough / calm
GROUPS = ("US", "EU", "RUS", "ETFS", "INDICES", "FOREX", "COMMOD", "CRYPTO")
FEATS = ["lrv1", "lrv5", "lrv22", "lrv66", "lpk1", "lpk5", "lpk22", "neg5", "ret5", "ret22", "vov",
         "d22", "d5", "dpk", "vix", "vix5", "grp_code", "dow"]


def _vix(con):
    try:
        v = pd.read_sql('SELECT Date, close FROM "vix"', con)
    except Exception:
        return None
    v["Date"] = pd.to_datetime(v.Date.astype(str).str[:10])
    return v.drop_duplicates("Date", keep="last").set_index("Date").close


def features(d, grp, vix=None):
    """Feature frame (and the label column 'y' where the next 5 bars exist) for one asset's bars."""
    c, h, lo = d.close, d.high.where(d.high > 0), d.low.where(d.low > 0)
    r = np.log(c / c.shift(1)).where(lambda x: x.abs() < 0.4)
    r2 = r ** 2
    pk = (np.log(h / lo) ** 2 / (4 * np.log(2))).where(h >= lo)
    lg = lambda s: np.log(s + 1e-8)
    f = pd.DataFrame(index=d.index)
    f["lrv1"], f["lrv5"] = lg(r2), lg(r2.rolling(5).mean())
    f["lrv22"], f["lrv66"] = lg(r2.rolling(22).mean()), lg(r2.rolling(66).mean())
    f["lpk1"], f["lpk5"], f["lpk22"] = lg(pk), lg(pk.rolling(5).mean()), lg(pk.rolling(22).mean())
    f["neg5"] = (r.clip(upper=0) ** 2).rolling(5).mean() / (r2.rolling(5).mean() + 1e-10)
    f["ret5"], f["ret22"] = r.rolling(5).sum(), r.rolling(22).sum()
    f["vov"] = lg(r2).rolling(22).std()
    med = f.lrv22.rolling(250, min_periods=120).median()
    f["med"] = med
    f["d22"], f["d5"], f["dpk"] = f.lrv22 - med, f.lrv5 - med, f.lpk5 - med
    if vix is not None:
        v = vix.reindex(d.index).ffill(limit=5)
        f["vix"], f["vix5"] = np.log(v), np.log(v / v.shift(5))
    else:
        f["vix"], f["vix5"] = np.nan, np.nan
    f["grp_code"] = GROUPS.index(grp) if grp in GROUPS else -1
    f["dow"] = d.index.dayofweek
    nxt = sum(r2.shift(-k) for k in range(1, H + 1)) / H
    f["y"] = (lg(nxt) > med).astype(float).where(nxt.notna() & med.notna())
    return f.replace([np.inf, -np.inf], np.nan)


def _asset_rows(args):
    db_path, a, g = args
    with closing(sqlite3.connect(db_path)) as con:
        d = hr._bars(con, a)
        vix = _vix(con)
    if d is None:
        return None
    f = features(d, g, vix).iloc[::STEP]
    return f.dropna(subset=["y", "lrv22", "med"])


def train(db_path=None, log=print):
    """Pooled fit on every member's history; saves the model and its feature list."""
    from concurrent.futures import ProcessPoolExecutor

    import lightgbm as lgb
    parts = []
    with ProcessPoolExecutor(hr.READERS) as ex:
        for p in ex.map(_asset_rows, [(db_path or DB_PATH, a, g) for a, g in hr.members().items()], chunksize=8):
            if p is not None and len(p):
                parts.append(p)
    X = pd.concat(parts)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=500, subsample=0.7,
                           subsample_freq=1, verbose=-1).fit(X[FEATS], X.y.astype(int))
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "lgb.txt"), "w", encoding="utf-8") as fh:   # non-ASCII repo path
        fh.write(m.booster_.model_to_string())
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"trained": dt.date.today().isoformat(), "rows": len(X), "base_rate": float(X.y.mean()),
                   "features": FEATS}, fh)
    if log:
        log("  vol regime trained on %d rows, rough-week base rate %.1f%%" % (len(X), X.y.mean() * 100))


def _meta():
    try:
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, asset TEXT, grp TEXT, prob REAL, regime TEXT, "
                "written_at TEXT, PRIMARY KEY (date, asset))")


def regime(p):
    return "rough" if p >= ROUGH else "calm" if p <= CALM else "normal"


def record(db_path=None, log=print, refit=True):
    """Log today's probability for every member once (refitting first when stale and `refit`)."""
    import lightgbm as lgb
    meta = _meta()
    if meta is None or (refit and (dt.date.today() - dt.date.fromisoformat(meta["trained"])).days > REFIT_DAYS):
        train(db_path, log=log)
        meta = _meta()
    with open(os.path.join(MODEL_DIR, "lgb.txt"), encoding="utf-8") as fh:
        booster = lgb.Booster(model_str=fh.read())
    rows = []
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        vix = _vix(con)
        for a, g in hr.members().items():
            d = hr._bars(con, a)
            if d is None:
                continue
            f = features(d.iloc[-400:], g, vix).iloc[-1:]
            if f.lrv22.isna().any() or f.med.isna().any():
                continue
            rows.append((str(f.index[0].date()), a, g, f[meta["features"]]))
        if not rows:
            return None, 0
        p = booster.predict(pd.concat([r[3] for r in rows])[meta["features"]])
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        out = [(d_, a, g, float(pr), regime(pr), stamp) for (d_, a, g, _), pr in zip(rows, p)]
        _ensure(con)
        n0 = con.total_changes
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?)", out)
        con.commit()
        n = con.total_changes - n0
    return max(r[0] for r in out), n


def scored(db_path=None):
    """Logged rows whose 5 bars have passed: rough = the next 5 days' variance above the asset's yearly
    median 22-day level at the logged day; correct = (prob >= 0.5) == rough."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, asset, grp, prob, regime FROM {TABLE}", con)
        except Exception:
            return pd.DataFrame()
        if log.empty:
            return log
        frames = {}
        for a in log.asset.unique():
            d = hr._bars(con, a)
            if d is not None:
                frames[a] = features(d, "US")[["y"]]
    ys = []
    for a, t in zip(log.asset, log.date):
        f = frames.get(a)
        ts = pd.Timestamp(t)
        ys.append(f.y.get(ts, np.nan) if f is not None else np.nan)
    log["rough"] = ys
    log = log.dropna(subset=["rough"])
    if log.empty:
        return log
    log["correct"] = ((log.prob >= 0.5) == (log.rough == 1)).astype(int)
    return log


def record_summary(db_path=None):
    """{"groups": [...], "total": {...}} or {} before any row is scored."""
    s = scored(db_path)
    if s.empty:
        return {}

    def one(x):
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(x.rough, x.prob) if x.rough.nunique() == 2 else None
        return {"rows": len(x), "correct": int(x.correct.sum()), "missed": int(len(x) - x.correct.sum()),
                "acc": float(x.correct.mean()), "auc": auc, "base": float(x.rough.mean())}
    return {"groups": [dict(grp=g, **one(x)) for g, x in s.groupby("grp")], "total": one(s)}


def latest(db_path=None, limit=20):
    """The newest day's roughest assets (prob desc) and the count per regime."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            d = pd.read_sql(f"SELECT * FROM {TABLE} WHERE date = (SELECT max(date) FROM {TABLE})", con)
        except Exception:
            return {"rows": [], "counts": {}, "date": None}
    if d.empty:
        return {"rows": [], "counts": {}, "date": None}
    return {"rows": d.sort_values("prob", ascending=False).head(limit).to_dict("records"),
            "counts": d.regime.value_counts().to_dict(), "date": d.date.iloc[0]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.train:
        train()
    if a.record:
        day, n = record()
        print("  %s: %d rows logged" % (day, n) if n else "  today already logged")
    s = record_summary()
    if not s:
        print("  vol regime: nothing scored yet (a row is scored 5 bars after its day)")
        return
    print("  %-8s %6s %8s %8s %6s %6s %6s" % ("group", "rows", "correct", "missed", "acc", "auc", "base"))
    for r in s["groups"] + [dict(grp="ALL", **s["total"])]:
        print("  %-8s %6d %8d %8d %6.3f %6s %6.3f" % (r["grp"], r["rows"], r["correct"], r["missed"], r["acc"],
                                                   "%.3f" % r["auc"] if r["auc"] else "-", r["base"]))


if __name__ == "__main__":
    main()
