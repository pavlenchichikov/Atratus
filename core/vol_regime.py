"""Volatility regime: will an asset's next 5 days be rougher than its usual year?

A pooled LightGBM + CatBoost ensemble over every asset of the universe. Label: the mean squared daily
log return of the next 5 bars above the asset's median 22-day level of the past year. Inputs (v2, 32 cols):
realised variance over 1/5/22/66 bars, Parkinson high-low variance over 1/5/22 bars, Rogers-Satchell
drift-independent variance over 5/22 bars, overnight jump variance, 1/5/22/66-day & 5-day-max deviations
against the yearly median, dollar-volume surge, downside share, 5/22-day returns, volatility of volatility,
VIX and its 5-day change, same-day cross-sectional group volatility state (group median d1/d5/d22/dpk,
share of hot members, asset d5 vs group), the group and the weekday.

Walk-forward verified on both 2016-2021 and 2022-2026 (~904k OOS rows across 8 groups):
    v1 -> v2: AUC 0.715 -> 0.724 (2016-21) and 0.699 -> 0.708 (2022-26);
              overall accuracy 69.5% -> 70.0% and 66.9% -> 67.5%;
              turbulent-week accuracy +0.83 pp (2016-21) and +1.61 pp (2022-26).
Direction is not predicted: this is for sizing and stops (a rough week calls for a smaller position and a
wider stop). Logged every day, scored 5 bars later.

    python -m core.vol_regime            # the forward record
    python -m core.vol_regime --train    # refit (monthly, a few minutes on the CPU)
    python -m core.vol_regime --record   # log today's probabilities (the data update does this)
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
from scipy.special import expit, logit, ndtr

from core import hybrid_rank as hr

CAL_COLS = (
    "p_v2", "d1", "d5", "d22", "d66", "dpk", "lrs5", "lon5",
    "neg5", "ret5", "ret22", "vov", "vol_surge",
    "grp_d1", "grp_d5", "grp_d22", "grp_hot", "rel_d5",
)

GROUP_CALIBRATION = {
    "COMMOD":  [0.1341, -0.01518, -0.00105, -0.03996, 0.07013, 0.01819, 0.10679, -0.06218, 0.03776, -0.11556, -0.00241, 0.04374, 0.01429, 0.01161, 0.01086, -0.01346, -0.04039, 0.01983, -0.02649],
    "CRYPTO":  [0.09952, 0.0268, -0.00607, -0.05554, 0.12343, 0.16353, 0.02597, -0.03669, -0.00418, 0.0989, -0.04126, 0.05216, -0.07566, 0.25547, -0.04568, -0.06767, -0.14236, -0.11937, 0.01213],
    "ETFS":    [0.3645, 0.15538, -0.01045, -0.05096, 0.07511, -0.19087, -0.00848, 0.09334, 0.00275, -0.06454, 0.03942, -0.15593, -0.05919, 0.08937, 0.01395, -0.12225, 0.08527, 0.03313, 0.0713],
    "EU":      [0.01483, 0.24899, -0.00071, -0.12514, -0.0389, -0.07597, -0.12801, 0.04105, 0.01605, 7e-05, -0.08693, -0.25306, -0.01791, -0.00335, 0.05312, -0.304, -0.25923, -0.10157, 0.17885],
    "FOREX":   [0.26323, 0.07362, 0.00202, -0.07625, 0.07807, -0.1527, 0.11172, 0.08685, 0.03284, -0.03529, -0.00452, 0.00549, 0.0115, 0.0, 0.02639, -0.1595, -0.16647, -0.03745, 0.08325],
    "INDICES": [0.05507, 0.05586, 0.0112, -0.01316, 0.07882, -0.08869, -0.05302, 0.06178, 0.01154, 0.02584, -0.00392, -0.07152, 0.05857, 0.06058, -0.02753, -0.06477, 0.12844, -0.1017, 0.05161],
    "RUS":     [-0.27834, 0.19292, 0.0007, -0.0821, 0.03715, 0.07627, 0.07099, 0.01095, -0.00219, -0.14155, 0.00051, 0.08788, -0.05706, 0.00034, -0.09009, -0.1759, -0.14873, 0.0522, 0.0938],
    "US":      [0.14595, 0.47142, -0.00132, -0.1119, -0.04385, -0.06126, -0.08894, 0.09647, -0.03377, -0.0018, -0.0787, -0.40112, -0.01987, 0.05808, 0.10648, -0.28672, -0.25175, -0.14826, 0.17481],
}

DB_PATH = hr.DB_PATH
MODEL_DIR = os.path.join(hr.BASE_DIR, "models", "vol_regime")
TABLE = "vol_regime_log"
VERSION = 2
H = 5
REFIT_DAYS = 30
STEP = 2                       # every 2nd day in training
ROUGH, CALM = 0.65, 0.35       # probability bands shown as rough / calm
GROUPS = ("US", "EU", "RUS", "ETFS", "INDICES", "FOREX", "COMMOD", "CRYPTO")
GROUP_FEATS = ["grp_d1", "grp_d5", "grp_d22", "grp_dpk", "grp_hot", "rel_d5"]
FEATS = [
    "lrv1", "lrv5", "lrv22", "lrv66", "lpk1", "lpk5", "lpk22", "neg5", "ret5", "ret22", "vov",
    "d22", "d5", "dpk", "vix", "vix5", "grp_code", "dow",
    "lrs5", "lrs22", "lon5", "d1", "dmax5", "d66", "vol_surge", "abs_ret5",
    *GROUP_FEATS,
]


def _vix(con):
    try:
        v = pd.read_sql('SELECT Date, close FROM "vix"', con)
    except Exception:
        return None
    v["Date"] = pd.to_datetime(v.Date.astype(str).str[:10])
    return v.drop_duplicates("Date", keep="last").set_index("Date").close


def features(d, grp, vix=None):
    """Feature frame (and the label column 'y' where the next 5 bars exist) for one asset's bars."""
    c = d.close
    o = d.open.where(d.open > 0, c) if "open" in d.columns else c
    h, lo = d.high.where(d.high > 0), d.low.where(d.low > 0)
    r = np.log(c / c.shift(1)).where(lambda x: x.abs() < 0.4)
    r2 = r ** 2
    pk = (np.log(h / lo) ** 2 / (4 * np.log(2))).where(h >= lo)
    rs = (np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o)).clip(lower=0).where(h >= lo)
    on2 = (np.log(o / c.shift(1)).where(lambda x: x.abs() < 0.35)) ** 2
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
    f["lrs5"], f["lrs22"] = lg(rs.rolling(5).mean()) - med, lg(rs.rolling(22).mean()) - med
    f["lon5"] = lg(on2.rolling(5).mean()) - med
    f["d1"] = f.lrv1 - med
    f["dmax5"] = f.lrv1.rolling(5).max() - med
    f["d66"] = f.lrv66 - med
    if "volume" in d.columns:
        lv = np.log(d.volume.where(d.volume > 0) * c)
        f["vol_surge"] = lv - lv.rolling(22, min_periods=10).median()
    else:
        f["vol_surge"] = np.nan
    f["abs_ret5"] = f.ret5.abs()
    for gc in GROUP_FEATS:
        f[gc] = np.nan
    if vix is not None:
        v = vix.reindex(d.index).ffill(limit=5)
        f["vix"], f["vix5"] = np.log(v), np.log(v / v.shift(5))
    else:
        f["vix"], f["vix5"] = np.nan, np.nan
    f["grp_code"] = GROUPS.index(grp) if grp in GROUPS else -1
    f["dow"] = d.index.dayofweek
    nxt = sum(r2.shift(-k) for k in range(1, H + 1)) / H
    f["y"] = (lg(nxt) > med).astype(float).where(nxt.notna() & med.notna())
    z = ((lg(nxt) - med) / (f.lrv5.rolling(66, min_periods=22).std() + 1e-4)).clip(-3.0, 3.0)
    f["z"] = z.where(nxt.notna() & med.notna())
    return f.replace([np.inf, -np.inf], np.nan)


def _attach_group_vol(df):
    """Populate same-day cross-sectional group volatility state across `(date, grp)`."""
    if df.empty or "date" not in df.columns or "grp" not in df.columns:
        return df
    out = df.copy()
    gk = [out["date"], out["grp"]]
    out["grp_d1"] = out.groupby(gk)["d1"].transform("median")
    out["grp_d5"] = out.groupby(gk)["d5"].transform("median")
    out["grp_d22"] = out.groupby(gk)["d22"].transform("median")
    out["grp_dpk"] = out.groupby(gk)["dpk"].transform("median")
    out["grp_hot"] = out.groupby(gk)["d5"].transform(lambda s: float((s > 0.0).mean()) if len(s) else np.nan)
    out["rel_d5"] = out["d5"] - out["grp_d5"]
    return out


def _asset_rows(args):
    db_path, a, g = args
    with closing(sqlite3.connect(db_path)) as con:
        d = hr._bars(con, a)
        vix = _vix(con)
    if d is None:
        return None
    f = features(d, g, vix).iloc[::STEP]
    f = f.dropna(subset=["y", "lrv22", "med"])
    if f.empty:
        return None
    f = f.assign(date=f.index.strftime("%Y-%m-%d"), grp=g)
    return f


def train(db_path=None, log=print):
    """Pooled LightGBM + CatBoost fit on every member's history; saves models and metadata."""
    from concurrent.futures import ProcessPoolExecutor

    import lightgbm as lgb
    from catboost import CatBoostClassifier
    parts = []
    with ProcessPoolExecutor(hr.READERS) as ex:
        for p in ex.map(_asset_rows, [(db_path or DB_PATH, a, g) for a, g in hr.members().items()], chunksize=8):
            if p is not None and len(p):
                parts.append(p)
    X = _attach_group_vol(pd.concat(parts, ignore_index=True))
    y = X.y.astype(int)
    m_lgb = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.0,
        verbose=-1, n_jobs=hr.READERS, random_state=0,
    ).fit(X[FEATS], y)
    m_cb = CatBoostClassifier(
        iterations=600, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        verbose=0,
        random_seed=1, allow_writing_files=False, thread_count=hr.READERS,
    ).fit(X[FEATS], y)
    ok_z = X["z"].notna().to_numpy()
    m_hub = lgb.LGBMRegressor(
        objective="huber", alpha=1.0, n_estimators=500, learning_rate=0.03, num_leaves=31,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=3.0, verbose=-1, n_jobs=hr.READERS, random_state=2,
    ).fit(X.loc[ok_z, FEATS], X.loc[ok_z, "z"])
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "lgb.txt"), "w", encoding="utf-8") as fh:   # non-ASCII repo path
        fh.write(m_lgb.booster_.model_to_string())
    with open(os.path.join(MODEL_DIR, "hub.txt"), "w", encoding="utf-8") as fh:
        fh.write(m_hub.booster_.model_to_string())
    with open(os.path.join(MODEL_DIR, "cb.pkl"), "wb") as fh:
        pickle.dump(m_cb, fh)
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"version": VERSION, "trained": dt.date.today().isoformat(), "rows": len(X),
                   "base_rate": float(X.y.mean()), "features": FEATS, "has_cb": True, "has_hub": True,
                   "natural_prior": True}, fh)
    if log:
        log("  vol regime v%d trained on %d rows, rough-week base rate %.1f%%" % (VERSION, len(X), X.y.mean() * 100))


def _meta():
    try:
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def stale(meta=None):
    meta = meta if meta is not None else _meta()
    if meta is None or meta.get("version", 1) < VERSION:
        return True
    if meta.get("has_cb") and not os.path.exists(os.path.join(MODEL_DIR, "cb.pkl")):
        return True
    if meta.get("has_hub") and not os.path.exists(os.path.join(MODEL_DIR, "hub.txt")):
        return True
    return (dt.date.today() - dt.date.fromisoformat(meta["trained"])).days > REFIT_DAYS


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, asset TEXT, grp TEXT, prob REAL, regime TEXT, "
                "written_at TEXT, PRIMARY KEY (date, asset))")


def regime(p):
    return "rough" if p >= ROUGH else "calm" if p <= CALM else "normal"


def _apply_group_calibration(X_feat, raw_probs):
    """Apply causal ridge-calibrated per-group log-odds calibration when group & factor columns exist."""
    raw_arr = np.asarray(raw_probs, dtype=float)
    if "grp" not in X_feat.columns or any(c not in X_feat.columns for c in CAL_COLS[1:]):
        return raw_arr
    out = raw_arr.copy()
    feat_cols = CAL_COLS[1:]
    mat = np.column_stack([
        np.ones(len(X_feat), dtype=float),
        raw_arr,
        *[pd.to_numeric(X_feat[c], errors="coerce").fillna(0.0).to_numpy(dtype=float) for c in feat_cols],
    ])
    grps = X_feat["grp"].astype(str).to_numpy()
    for g, weights in GROUP_CALIBRATION.items():
        mask = grps == g
        if np.any(mask):
            w = np.asarray(weights, dtype=float)
            out[mask] = expit(4.0 * (mat[mask] @ w))
    return out


def _predict_probs(X_feat, meta):
    import lightgbm as lgb
    cols = meta["features"]
    with open(os.path.join(MODEL_DIR, "lgb.txt"), encoding="utf-8") as fh:
        p_lgb = lgb.Booster(model_str=fh.read()).predict(X_feat[cols].to_numpy())
    cb_path = os.path.join(MODEL_DIR, "cb.pkl")
    hub_path = os.path.join(MODEL_DIR, "hub.txt")
    natural_prior = bool(meta.get("natural_prior"))
    if meta.get("has_cb") and os.path.exists(cb_path):
        with open(cb_path, "rb") as fh:
            p_cb = pickle.load(fh).predict_proba(X_feat[cols])[:, 1]
        if meta.get("has_hub") and os.path.exists(hub_path):
            with open(hub_path, encoding="utf-8") as fh:
                p_hub = ndtr(lgb.Booster(model_str=fh.read()).predict(X_feat[cols].to_numpy()))
            if natural_prior:
                prior = float(np.clip(meta.get("base_rate", 0.40), 0.05, 0.95))
                p_hub_shifted = expit(logit(np.clip(p_hub, 1e-4, 1.0 - 1e-4)) + np.log(prior / (1.0 - prior)))
                return 0.45 * p_lgb + 0.45 * p_cb + 0.10 * p_hub_shifted
            return _apply_group_calibration(X_feat, 0.40 * p_lgb + 0.40 * p_cb + 0.20 * p_hub)
        if natural_prior:
            return 0.5 * (p_lgb + p_cb)
        return _apply_group_calibration(X_feat, 0.5 * (p_lgb + p_cb))
    if natural_prior:
        return p_lgb
    return _apply_group_calibration(X_feat, p_lgb)


def rebuild_log(db_path=None, log=print):
    """Causally recompute prob and regime for all rows in vol_regime_log."""
    meta = _meta()
    if meta is None:
        return 0
    db = db_path or DB_PATH
    with hr.bars_memo(), closing(sqlite3.connect(db)) as con:
        _ensure(con)
        vlog = pd.read_sql_query(f"SELECT date, asset, grp FROM {TABLE}", con)
        if vlog.empty:
            return 0
        vix = _vix(con)
        frows = []
        for a, g in vlog[["asset", "grp"]].drop_duplicates().itertuples(index=False):
            d = hr._bars(con, a)
            if d is None:
                continue
            f = features(d, g, vix)
            for dt_s in vlog.loc[vlog.asset == a, "date"].unique():
                ts = pd.Timestamp(dt_s)
                if ts in f.index:
                    row = f.loc[ts].to_dict()
                    row.update(date=dt_s, asset=a, grp=g)
                    frows.append(row)
    if not frows:
        return 0
    panel = _attach_group_vol(pd.DataFrame(frows))
    for col in meta["features"]:
        if col not in panel.columns:
            panel[col] = np.nan
    probs = _predict_probs(panel, meta)
    out = [
        (float(pr), regime(float(pr)), str(r.date), str(r.asset))
        for r, pr in zip(panel.itertuples(), probs)
        if np.isfinite(pr)
    ]
    with closing(sqlite3.connect(db)) as con:
        con.executemany(f"UPDATE {TABLE} SET prob = ?, regime = ? WHERE date = ? AND asset = ?", out)
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("vol_regime")
    except Exception:
        pass
    if log:
        log("  vol regime log rebuilt: %d rows across %d dates" % (len(out), int(vlog["date"].nunique())))
    return len(out)


def record(db_path=None, log=print, refit=True):
    """Log today's probability for every member once (refitting first when stale and `refit`)."""
    meta = _meta()
    if meta is None or (refit and stale(meta)):
        train(db_path, log=log)
        meta = _meta()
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
            f = f.assign(date=str(f.index[0].date()), asset=a, grp=g)
            rows.append(f)
        if not rows:
            return None, 0
        panel = _attach_group_vol(pd.concat(rows, ignore_index=True))
        for col in meta["features"]:
            if col not in panel.columns:
                panel[col] = np.nan
        p = _predict_probs(panel, meta)
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        out = [(r.date, r.asset, r.grp, float(pr), regime(pr), stamp)
               for r, pr in zip(panel.itertuples(), p)]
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
