"""Hybrid rank: the stacked trees + nets assembly ranking every asset of the universe inside its group.

Score of an asset on a day, every rank taken inside its group that day:
    trees = (rank(LightGBM) + rank(ExtraTrees) + rank(Phi(LGBM-Huber)) + rank(Phi(CatBoost-Huber))) / 4
    nets  = rank(mean(Transformer x 6 copies, GRU x 9 copies))
    score = 1.25 * trees + 0.75 * nets + w_near(grp) * rank(close / 52-week high) + w_r5(grp) * rank(5d return)
All models read the last 20 daily bars (open, high, low, close against the last close, 20-day mean, traded volume)
plus eight window summaries, and the v2 trees also read eight same-day cross-sectional group ranks (near52, distance
from 52w low, 1/5/21/63-day and 12-1m returns, 20d vol) plus the group index. Models train on cross-sectional
relative outperformance (`excess > group_median(excess)`) and volatility-scaled Huber excess over the next 5
trading days, entered at the next close. Groups: US, EU, RUS, ETFS, INDICES, FOREX, COMMOD, CRYPTO.

Why it runs forward only: measured 2026-10-24 on point-in-time Moscow data (index members on each date,
delisted names kept) the same recipe beat the less liquid half of MOEXBMI by +0.21% a week (t 3.7, 11 of 11
years), and on survivorship-free Binance data the top 100 coins by +0.45% (t 2.5, 5 of 5). On this
project's own history it showed nothing in any group, but those histories (Yahoo) hold only the survivors,
which turns stock-selection tests upside down. A forward record has no survivors problem, so this module
logs today's ranking every day and scores each row once 5 bars have passed: correct when the score sits
above the group's median and the asset's excess return over the group mean is above the median too
(the same definition as core.rel_model).

    python -m core.hybrid_rank             # the forward record
    python -m core.hybrid_rank --train     # refit (monthly; ~5 min on a CUDA GPU, ~1 h on CPU)
    python -m core.hybrid_rank --record    # log today's ranking (the data update does this)
"""
import argparse
import datetime as dt
import json
import math
import os
import pickle
import sqlite3
import threading
from contextlib import closing, contextmanager

import numpy as np
import pandas as pd
from scipy.special import ndtr

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "market.db")
MODEL_DIR = os.path.join(BASE_DIR, "models", "hybrid_rank")
TABLE = "hybrid_rank_log"
VERSION = 2
WIN, H = 20, 5
W_NEAR = 2.0
GROUPS = ("US", "EU", "RUS", "ETFS", "INDICES", "FOREX", "COMMOD", "CRYPTO")
CS_COLS = ("near52", "from_lo52", "r1", "r5", "r21", "r63", "mom12_1", "vol20")
W_ML_BY_GROUP = {
    "COMMOD": 0.249, "CRYPTO": 0.189, "ETFS": 0.100, "EU": 0.120,
    "FOREX": 0.230, "INDICES": 0.433, "RUS": 0.100, "US": 0.117,
}
W_NEAR_BY_GROUP = {
    "COMMOD": -0.056, "CRYPTO": 0.107, "ETFS": 0.063, "EU": 0.058,
    "FOREX": -0.192, "INDICES": 0.076, "RUS": 0.094, "US": 0.244,
}
W_FROMLO_BY_GROUP = {
    "COMMOD": -0.031, "CRYPTO": -0.153, "ETFS": -0.226, "EU": -0.068,
    "FOREX": 0.215, "INDICES": -0.160, "RUS": -0.061, "US": -0.313,
}
W_R1_BY_GROUP = {
    "COMMOD": 0.066, "CRYPTO": 0.127, "ETFS": -0.105, "EU": -0.067,
    "FOREX": -0.046, "INDICES": -0.060, "RUS": 0.015, "US": -0.063,
}
W_R5_BY_GROUP = {
    "COMMOD": -0.069, "CRYPTO": 0.041, "ETFS": -0.215, "EU": -0.086,
    "FOREX": -0.138, "INDICES": -0.163, "RUS": -0.123, "US": -0.266,
}
W_R21_BY_GROUP = {
    "COMMOD": -0.222, "CRYPTO": -0.171, "ETFS": 0.449, "EU": 0.024,
    "FOREX": -0.159, "INDICES": 0.246, "RUS": 0.156, "US": 0.167,
}
W_R63_BY_GROUP = {
    "COMMOD": 0.270, "CRYPTO": 0.026, "ETFS": -0.218, "EU": -0.177,
    "FOREX": 0.197, "INDICES": -0.171, "RUS": -0.107, "US": -0.032,
}
W_MOM12_1_BY_GROUP = {
    "COMMOD": -0.264, "CRYPTO": 0.160, "ETFS": -0.077, "EU": -0.220,
    "FOREX": -0.211, "INDICES": 0.116, "RUS": -0.261, "US": 0.128,
}
W_VOL20_BY_GROUP = {
    "COMMOD": -0.357, "CRYPTO": -0.152, "ETFS": 0.060, "EU": -0.036,
    "FOREX": -0.157, "INDICES": 0.180, "RUS": -0.225, "US": 0.026,
}
MIN_GROUP = 6
REFIT_DAYS = 30
TF_SEEDS = (0, 1, 2, 10, 11, 12)
GRU_SEEDS = (0, 1, 2, 10, 11, 12, 20, 21, 22)
SKIP_CLASSES = {"TOP SIGNALS", "RATES", "VOLATILITY"}


def _env_int(name, default):
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


CORES = os.cpu_count() or 4
READERS = _env_int("GTRADE_HY_READERS", max(2, CORES - 2))   # processes cutting training windows
NET_SLOTS = _env_int("GTRADE_HY_NET_SLOTS", 4)      # nets trained at once (small nets leave a GPU half idle)
SKIP_ASSETS = {"VIX", "TNX", "DXY", "TYX", "FVX", "IRX", "VVIX", "VXN", "OVX", "GVZ"}


def _group(cls):
    for prefix, g in (("RUS", "RUS"), ("US ", "US"), ("FOREX", "FOREX"), ("COMMODITIES", "COMMOD")):
        if cls.startswith(prefix):
            return g
    if cls in ("EU STOCKS", "EU EXTRA"):
        return "EU"
    if cls.endswith("ETFS"):
        return "ETFS"
    if cls in ("INDICES & MACRO", "EU INDICES", "WORLD INDICES", "CME FUTURES"):
        return "INDICES"
    return "CRYPTO" if cls == "CRYPTO" else None


def members():
    """{asset: group} for every asset of config.ASSET_TYPES that belongs to a ranked group."""
    import config
    out = {}
    for cls, assets in config.ASSET_TYPES.items():
        if cls in SKIP_CLASSES:
            continue
        for a in assets:
            g = _group(cls)
            if g and a not in out and a not in SKIP_ASSETS:
                out[a] = g
    return out


_MEMO = threading.local()


@contextmanager
def bars_memo():
    """Inside this block each asset's bars are read once per database and thread. The web
    pages' accessors (session split, hybrid, rel model, vol regime, breadth) each read every
    table in full, the session split alone four times: ~2800 reads, ~2 min for a cold card."""
    if getattr(_MEMO, "bars", None) is not None:
        yield
        return
    _MEMO.bars = {}
    try:
        yield
    finally:
        _MEMO.bars = None


def _bars(con, asset, min_bars=300):
    memo = getattr(_MEMO, "bars", None)
    if memo is not None:
        key = (con.execute("PRAGMA database_list").fetchone()[2], asset, int(min_bars))
        if key not in memo:
            memo[key] = _read_bars(con, asset, min_bars=min_bars)
        d = memo[key]
        return None if d is None else d.copy()     # callers add columns to the frame they get
    return _read_bars(con, asset, min_bars=min_bars)


def _read_bars(con, asset, min_bars=300):
    from core.track_record import _table_name
    try:
        d = pd.read_sql('SELECT Date, open, high, low, close, volume FROM "%s"' % _table_name(asset), con)
    except Exception:
        return None
    d["Date"] = pd.to_datetime(d.Date.astype(str).str[:10])
    d = d.drop_duplicates("Date", keep="last").sort_values("Date")
    d = d[(d.Date.dt.weekday < 5) & (d.close > 0)].set_index("Date")
    return d if len(d) >= int(min_bars) else None


def window(d, i):
    """(20, 6) float32 input for bar i of frame d, or None."""
    if i < WIN + 20:
        return None
    c = d.close.to_numpy(float)
    sl = slice(i - WIN + 1, i + 1)
    cw = c[sl]
    if np.isnan(cw).any() or cw[-1] <= 0:
        return None
    ref = cw[-1]
    o = d.open.to_numpy(float)[sl]
    o = np.where(np.isnan(o) | (o <= 0), cw, o)
    h, lo = d.high.to_numpy(float)[sl], d.low.to_numpy(float)[sl]
    ma = np.convolve(c[i - WIN - 19:i + 1], np.ones(20) / 20, mode="valid")[-WIN:]
    v = d.volume.to_numpy(float)[sl] * cw
    lv = np.log(np.where(v > 0, v, np.nan))
    lv = np.nan_to_num(lv - np.nanmean(lv)) if np.isfinite(lv).any() else np.zeros(WIN)
    feat = np.stack([o / ref - 1, h / ref - 1, lo / ref - 1, cw / ref - 1, ma / ref - 1, lv], 1)
    return np.clip(np.nan_to_num(feat), -1, 1).astype(np.float32)


def scalars(X, norm=None):
    """Eight window summaries standardised with `norm` (mean, std of the training windows)."""
    c = np.clip(X[:, :, 3], -0.99, 1.0)
    r = np.diff(np.log1p(c), axis=1)
    s = np.nan_to_num(np.stack([-c[:, 0], -c[:, -6], -c[:, -11], r.std(1), (X[:, :, 1] - X[:, :, 2]).mean(1),
                                -X[:, :, 4][:, -1], X[:, :, 5][:, -5:].mean(1), np.abs(r).max(1)], 1))
    if norm is None:
        norm = (s.mean(0), s.std(0) + 1e-9)
    return ((s - norm[0]) / norm[1]).astype(np.float32), norm


def _flat(X, S):
    return np.concatenate([X.reshape(len(X), -1), S], 1)


def _factor_table(d):
    """Causal per-bar cross-sectional factor inputs (`CS_COLS`) on bar frame `d`."""
    c_s = d.close.astype(float)
    hi250 = c_s.rolling(250, min_periods=200).max()
    lo250 = c_s.rolling(250, min_periods=200).min()
    return pd.DataFrame({
        "near52": (c_s / hi250).where(hi250 > 0),
        "from_lo52": (c_s / lo250 - 1.0).where(lo250 > 0),
        "r1": c_s.pct_change(1),
        "r5": c_s.pct_change(5),
        "r21": c_s.pct_change(21),
        "r63": c_s.pct_change(63),
        "mom12_1": c_s.shift(21) / c_s.shift(252) - 1.0,
        "vol20": c_s.pct_change().rolling(20, min_periods=15).std(),
    }, index=d.index)


def _tree_matrix(X, S, df):
    """Tree input matrix: `_flat(X, S)` + 8 cross-sectional group ranks + group index."""
    gk = [df["date"], df["grp"]]
    cs_ranks = np.column_stack([
        df.groupby(gk)[col].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
        for col in CS_COLS
    ])
    grp_idx = np.array([GROUPS.index(g) if g in GROUPS else -1 for g in df["grp"]], dtype=np.float32)[:, None]
    return np.concatenate([_flat(X, S), cs_ranks, grp_idx], 1)


def near52(d, i):
    c = d.close.to_numpy(float)
    if i < 200:
        return np.nan
    return c[i] / np.nanmax(c[max(0, i - 249):i + 1])


def _causal_factor_overlay(frame, key):
    """Causal cross-sectional risk/overextension/reversal overlay inside date x group."""
    r = lambda v: pd.Series(v, index=frame.index).groupby(key).rank(pct=True)
    extra = np.zeros(len(frame), dtype=float)
    for col, wmap in (
        ("vol20", W_VOL20_BY_GROUP),
        ("from_lo52", W_FROMLO_BY_GROUP),
        ("r1", W_R1_BY_GROUP),
        ("r21", W_R21_BY_GROUP),
        ("r63", W_R63_BY_GROUP),
        ("mom12_1", W_MOM12_1_BY_GROUP),
    ):
        if col not in frame.columns:
            continue
        w = frame.grp.map(lambda g, wm=wmap: wm.get(g, 0.0)).to_numpy(dtype=float)
        if np.any(w != 0.0):
            vals = frame[col].fillna(frame.groupby(key)[col].transform("median"))
            extra = extra + w * r(vals.to_numpy())
    return extra


def combine(frame, p_lgb, p_et, p_net, p_hub=None, p_cb=None):
    """Assembly score from member outputs; `frame` has date, grp, near52 (ranks inside date x group)."""
    key = [frame.date, frame.grp]
    r = lambda v: pd.Series(v, index=frame.index).groupby(key).rank(pct=True)
    near = frame.near52.fillna(frame.groupby(key).near52.transform("median"))
    w_near = frame.grp.map(lambda g: W_NEAR_BY_GROUP.get(g, W_NEAR)).to_numpy(dtype=float)
    w_r5 = frame.grp.map(lambda g: W_R5_BY_GROUP.get(g, 0.0)).to_numpy(dtype=float)
    w_ml = frame.grp.map(lambda g: W_ML_BY_GROUP.get(g, 0.35)).to_numpy(dtype=float)
    r5_term = 0.0
    if "r5" in frame.columns and np.any(w_r5 != 0.0):
        r5 = frame.r5.fillna(frame.groupby(key).r5.transform("median"))
        r5_term = w_r5 * r(r5.to_numpy())
    overlay = _causal_factor_overlay(frame, key)
    if "vol60" in frame.columns:
        v60 = frame.vol60.fillna(frame.groupby(key).vol60.transform("median"))
        r_v60_inv = 1.0 - r(v60.to_numpy()).fillna(0.5).to_numpy()
        r_r5_inv = (1.0 - r(frame.r5.fillna(frame.groupby(key).r5.transform("median")).to_numpy()).fillna(0.5).to_numpy()) if "r5" in frame.columns else np.full(len(frame), 0.5)
        r_n52 = r(near.to_numpy()).fillna(0.5).to_numpy()
        ext = np.zeros(len(frame), dtype=float)
        for g_val in frame.grp.unique():
            gm = (frame.grp == g_val).to_numpy()
            if g_val in ("US", "EU"):
                ext[gm] = 0.25 * (r_r5_inv[gm] - 0.5) + 0.25 * (r_v60_inv[gm] - 0.5)
            elif g_val == "ETFS":
                ext[gm] = 0.35 * (r_v60_inv[gm] - 0.5) + 0.20 * (r_n52[gm] - 0.5)
        overlay = overlay + ext
    if "vol120" in frame.columns and "dvol60" in frame.columns:
        v120 = frame.vol120.fillna(frame.groupby(key).vol120.transform("median"))
        dv60 = frame.dvol60.fillna(frame.groupby(key).dvol60.transform("median"))
        r_v120_inv = 1.0 - r(v120.to_numpy()).fillna(0.5).to_numpy()
        r_dv60_inv = 1.0 - r(dv60.to_numpy()).fillna(0.5).to_numpy()
        overlay = overlay + 0.12 * (r_v120_inv - 0.5) + 0.12 * (r_dv60_inv - 0.5)
    has_overlay = any(c in frame.columns for c in ("vol20", "from_lo52", "r1", "r21", "r63", "mom12_1"))
    if p_cb is not None:
        if p_hub is not None:
            trees = 0.25 * r(p_lgb) + 0.35 * r(p_et) + 0.20 * r(p_hub) + 0.20 * r(p_cb)
        else:
            trees = 0.30 * r(p_lgb) + 0.45 * r(p_et) + 0.25 * r(p_cb)
        ml = 1.25 * trees + 0.75 * r(p_net)
        if has_overlay:
            return w_ml * r(ml.to_numpy()) + w_near * r(near.to_numpy()) + r5_term + overlay
        return ml + w_near * r(near.to_numpy()) + r5_term
    trees = 0.5 * (r(p_lgb) + r(p_et))
    ml = trees + r(p_net)
    if has_overlay:
        return w_ml * r(ml.to_numpy()) + w_near * r(near.to_numpy()) + r5_term + overlay
    return ml + w_near * r(near.to_numpy()) + r5_term


# ---------------------------------------------------------------- models
def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make(kind, ns, d=32):
    import torch
    from torch import nn

    class TF(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(6, d)
            self.pos = nn.Parameter(torch.zeros(1, WIN, d))
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.att = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 1))
            self.head = nn.Sequential(nn.Linear(d + ns, 64), nn.LeakyReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, x, s):
            h = self.enc(self.inp(x) + self.pos)
            w = torch.softmax(self.att(h), dim=1)
            return self.head(torch.cat([(w * h).sum(1), s], 1)).squeeze(-1)

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(6, 64, batch_first=True, num_layers=2, dropout=0.1)
            self.att = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 1))
            self.head = nn.Sequential(nn.Linear(64 + ns, 64), nn.LeakyReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, x, s):
            h, _ = self.g(x)
            w = torch.softmax(self.att(h), dim=1)
            return self.head(torch.cat([(w * h).sum(1), s], 1)).squeeze(-1)
    return TF() if kind == "tf" else GRU()


def _fit_net(kind, X, S, y, Xv, Sv, yv, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    dev = _device()
    net = _make(kind, S.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    Xt, St, yt = (torch.from_numpy(a).to(dev) for a in (X, S, y))
    Xv, Sv, yv = (torch.from_numpy(a).to(dev) for a in (Xv, Sv, yv))
    best, state, bad = 1e9, None, 0
    for _ in range(12):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for k in range(0, len(Xt), 512):
            i = perm[k:k + 512]
            opt.zero_grad()
            lossf(net(Xt[i], St[i]), yt[i]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([lossf(net(Xv[k:k + 8192], Sv[k:k + 8192]), yv[k:k + 8192]).item()
                                for k in range(0, len(Xv), 8192)]))
        if vl < best - 1e-4:
            best, state, bad = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(state)
    return net.eval()


def _pred_net(net, X, S):
    import torch
    dev = next(net.parameters()).device
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(torch.from_numpy(X[k:k + 8192]).to(dev),
                                                 torch.from_numpy(S[k:k + 8192]).to(dev))).cpu().numpy()
                               for k in range(0, len(X), 8192)])


def _asset_windows(args):
    """Training windows of one asset (own connection: called from a process pool)."""
    db_path, a, g = args
    with closing(sqlite3.connect(db_path)) as con:
        d = _bars(con, a)
    if d is None:
        return [], []
    c = d.close.to_numpy(float)
    fwd = np.full(len(c), np.nan)
    fwd[:-H - 1] = c[H + 1:] / c[1:-H] - 1
    ft = _factor_table(d)
    f_arr = ft.to_numpy(float)
    Xs, rows = [], []
    for i in np.where(d.index.dayofweek.isin([1, 4]))[0]:
        if not np.isfinite(fwd[i]) or abs(fwd[i]) > 1:
            continue
        w = window(d, i)
        if w is not None:
            Xs.append(w)
            fv = f_arr[i]
            row = {"date": d.index[i], "asset": a, "grp": g, "fwd": float(fwd[i])}
            for k, col in enumerate(CS_COLS):
                row[col] = float(fv[k])
            rows.append(row)
    return Xs, rows


def _training_data(db_path=None, log=print):
    """Friday windows + cross-sectional relative targets `y_rel`, `z_rel` and factor table `df`."""
    from concurrent.futures import ProcessPoolExecutor
    Xs, rows = [], []
    items = [(db_path or DB_PATH, a, g) for a, g in members().items()]
    with ProcessPoolExecutor(READERS) as ex:
        for x, r_ in ex.map(_asset_windows, items, chunksize=8):
            Xs += x
            rows += r_
    df = pd.DataFrame(rows)
    X = np.stack(Xs)
    cnt = df.groupby(["date", "grp"])["asset"].transform("count")
    keep = (cnt >= MIN_GROUP).to_numpy()
    df = df[keep].reset_index(drop=True)
    X = X[keep]
    gk = [df["date"], df["grp"]]
    excess = df["fwd"] - df.groupby(gk)["fwd"].transform("mean")
    y_rel = (excess > excess.groupby([df["date"], df["grp"]]).transform("median")).to_numpy(dtype=np.float32)
    vol_safe = np.clip(df["vol20"].fillna(0.02).to_numpy() * math.sqrt(float(H)), 0.003, 0.50)
    z_rel = np.clip(excess.to_numpy() / vol_safe, -3.0, 3.0).astype(np.float32)
    dates = pd.DatetimeIndex(df["date"])
    if log:
        log("  hybrid rank: %d training windows" % len(X))
    return X, y_rel, z_rel, dates, df


def training_set(db_path=None, log=print):
    """Windows on every Friday of every member's history, label = cross-sectional excess above group median.
    Cut in READERS processes: the window loop is Python, so threads would queue on the GIL."""
    X, y_rel, _, dates, _ = _training_data(db_path, log)
    return X, y_rel, dates


def train(db_path=None, log=print):
    """Fit LightGBM, ExtraTrees, LGBM-Huber, CatBoost-Huber and the 15 nets on all labelled history and save
    them. The trees run on the CPU while the nets train NET_SLOTS at a time (on the GPU when torch sees one)."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    X, y, z_rel, dates, df = _training_data(db_path, log)
    S, norm = scalars(X)
    F = _tree_matrix(X, S, df)
    os.makedirs(MODEL_DIR, exist_ok=True)
    gpu = _device().type == "cuda"
    tree_jobs = max(1, CORES - (1 if gpu else NET_SLOTS))
    if not gpu:
        torch.set_num_threads(max(1, CORES // (NET_SLOTS + 1)))

    def trees():
        import lightgbm as lgb
        from catboost import CatBoostClassifier, CatBoostRegressor
        from sklearn.ensemble import ExtraTreesClassifier
        booster = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=400,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1,
                                     n_jobs=tree_jobs, random_state=0).fit(F, y).booster_
        # LightGBM's own file writer cannot open a non-ASCII path (the repo lives under Новая_папка)
        with open(os.path.join(MODEL_DIR, "lgb.txt"), "w", encoding="utf-8") as fh:
            fh.write(booster.model_to_string())
        et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=150, max_features=0.3,
                                  n_jobs=min(4, tree_jobs), random_state=7).fit(F, y)
        with open(os.path.join(MODEL_DIR, "et.pkl"), "wb") as fh:
            pickle.dump(et, fh)
        hub = lgb.LGBMRegressor(objective="huber", alpha=1.35, n_estimators=400, learning_rate=0.03,
                                num_leaves=31, min_child_samples=400, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.5, verbose=-1, n_jobs=tree_jobs, random_state=2).fit(
                                    F, z_rel).booster_
        with open(os.path.join(MODEL_DIR, "hub.txt"), "w", encoding="utf-8") as fh:
            fh.write(hub.model_to_string())
        cb = CatBoostRegressor(loss_function="Huber:delta=1.35", iterations=500, learning_rate=0.04, depth=6,
                               verbose=0, random_seed=3, allow_writing_files=False, thread_count=tree_jobs).fit(
                                   F, z_rel)
        with open(os.path.join(MODEL_DIR, "cb.pkl"), "wb") as fh:
            pickle.dump(cb, fh)
        cbc = CatBoostClassifier(iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                                 verbose=0, random_seed=4, allow_writing_files=False, thread_count=tree_jobs).fit(
                                     F, y.astype(int))
        with open(os.path.join(MODEL_DIR, "cbc.pkl"), "wb") as fh:
            pickle.dump(cbc, fh)
        return "trees"

    va = (dates >= dates.max() - pd.Timedelta(days=365))
    tr = ~va

    def one_net(job):
        kind, s = job
        net = _fit_net(kind, X[tr], S[tr], y[tr], X[va], S[va], y[va], s)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(MODEL_DIR, "%s%d.pt" % (kind, s)))
        return "%s%d" % (kind, s)

    jobs = [("tf", s) for s in TF_SEEDS] + [("gru", s) for s in GRU_SEEDS]
    with ThreadPoolExecutor(1) as tree_pool, ThreadPoolExecutor(NET_SLOTS) as net_pool:
        tree_future = tree_pool.submit(trees)
        for done in net_pool.map(one_net, jobs):
            if log:
                log("    net %s saved" % done)
        tree_future.result()
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"version": VERSION, "trained": dt.date.today().isoformat(), "rows": len(y),
                   "last_label": str(dates.max().date()), "device": str(_device()),
                   "norm_mean": norm[0].tolist(), "norm_std": norm[1].tolist()}, fh)
    if log:
        log("  hybrid rank v%d trained on %d windows up to %s (%s, %d nets at once)" % (
            VERSION, len(y), dates.max().date(), _device(), NET_SLOTS))


def _meta():
    try:
        with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, asset TEXT, grp TEXT, score REAL, rank INTEGER, "
                "n INTEGER, third TEXT, pick INTEGER, liq_half TEXT, written_at TEXT, PRIMARY KEY (date, asset))")


def score_today(db_path=None):
    """DataFrame (date, asset, grp, score, near52, liq) of every member at its latest bar."""
    import lightgbm as lgb
    import torch
    meta = _meta()
    if meta is None or meta.get("version", 1) < VERSION:
        return pd.DataFrame()
    rows, Xs = [], []
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        for a, g in members().items():
            d = _bars(con, a)
            if d is None:
                continue
            i = len(d) - 1
            w = window(d, i)
            if w is None:
                continue
            ft = _factor_table(d.iloc[-300:]).iloc[-1]
            v = (d.volume * d.close).iloc[-20:].mean()
            ret_s = d["close"].iloc[-160:].astype(float).pct_change()
            vol60_s = ret_s.rolling(60, min_periods=20).std().iloc[-1]
            vol120_s = ret_s.rolling(120, min_periods=40).std().iloc[-1]
            dvol60_s = ret_s.clip(upper=0.0).rolling(60, min_periods=20).std().iloc[-1]
            row = {"date": d.index[i], "asset": a, "grp": g, "liq": v,
                   "vol60": float(vol60_s) if pd.notna(vol60_s) else np.nan,
                   "vol120": float(vol120_s) if pd.notna(vol120_s) else np.nan,
                   "dvol60": float(dvol60_s) if pd.notna(dvol60_s) else np.nan}
            for col in CS_COLS:
                row[col] = float(ft[col]) if pd.notna(ft[col]) else np.nan
            rows.append(row)
            Xs.append(w)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    X = np.stack(Xs)
    # the bar most members of a group share is that group's day; stale members drop out before ranking
    day = df.groupby("grp").date.transform(lambda s: s.mode().iloc[0])
    keep = (df.date >= day - pd.Timedelta(days=3)).to_numpy()
    df = df[keep].assign(date=day[keep]).reset_index(drop=True)
    X = X[keep]
    if df.empty:
        return df
    S, _ = scalars(X, (np.array(meta["norm_mean"]), np.array(meta["norm_std"])))
    F = _tree_matrix(X, S, df)
    with open(os.path.join(MODEL_DIR, "lgb.txt"), encoding="utf-8") as fh:
        p_l = lgb.Booster(model_str=fh.read()).predict(F)
    with open(os.path.join(MODEL_DIR, "et.pkl"), "rb") as fh:
        p_e = pickle.load(fh).predict_proba(F)[:, 1]
    p_h = p_c = None
    hub_path = os.path.join(MODEL_DIR, "hub.txt")
    if os.path.exists(hub_path):
        with open(hub_path, encoding="utf-8") as fh:
            p_h = ndtr(lgb.Booster(model_str=fh.read()).predict(F))
    cbc_path = os.path.join(MODEL_DIR, "cbc.pkl")
    if os.path.exists(cbc_path):
        with open(cbc_path, "rb") as fh:
            p_c = pickle.load(fh).predict_proba(F)[:, 1]
    elif os.path.exists(os.path.join(MODEL_DIR, "cb.pkl")):
        with open(os.path.join(MODEL_DIR, "cb.pkl"), "rb") as fh:
            p_c = ndtr(pickle.load(fh).predict(F))
    probs = []
    for kind, seeds in (("tf", TF_SEEDS), ("gru", GRU_SEEDS)):
        ps = []
        for s in seeds:
            net = _make(kind, S.shape[1])
            net.load_state_dict(torch.load(os.path.join(MODEL_DIR, "%s%d.pt" % (kind, s)), map_location="cpu"))
            ps.append(_pred_net(net.eval(), X, S))
        probs.append(np.mean(ps, 0))
    p_n = 0.25 * probs[0] + 0.75 * probs[1]
    df["score"] = combine(df, p_l, p_e, p_n, p_hub=p_h, p_cb=p_c).to_numpy()
    return df.reset_index(drop=True)


def stale(meta=None):
    """True when the models are missing, from an older version, or older than REFIT_DAYS."""
    meta = meta if meta is not None else _meta()
    if meta is None or meta.get("version", 1) < VERSION:
        return True
    cb_ok = (
        os.path.exists(os.path.join(MODEL_DIR, "cbc.pkl"))
        or os.path.exists(os.path.join(MODEL_DIR, "cb.pkl"))
    )
    if not (os.path.exists(os.path.join(MODEL_DIR, "hub.txt")) and cb_ok):
        return True
    return (dt.date.today() - dt.date.fromisoformat(meta["trained"])).days > REFIT_DAYS


def record(db_path=None, log=print, refit=True):
    """Log today's ranking once per group (refitting first when stale and `refit`). The data update
    passes refit=False: a CPU refit takes about an hour, menu [HY] does it on the GPU in minutes.
    Returns (date, rows written)."""
    meta = _meta()
    if stale(meta):
        if refit or meta is None:
            train(db_path, log=log)
        elif log:
            log("  hybrid rank models are from %s (v%s): refit with menu [HY] (GPU) or --train"
                % (meta["trained"], meta.get("version", 1)))
    df = score_today(db_path)
    if df.empty:
        return None, 0
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    out = []
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        _ensure(con)
        for g, part in df.groupby("grp"):
            date = str(part.date.iloc[0].date())
            if len(part) < MIN_GROUP or con.execute(f"SELECT 1 FROM {TABLE} WHERE date = ? AND grp = ? LIMIT 1",
                                                    (date, g)).fetchone():
                continue
            part = part.sort_values("score", ascending=False).reset_index(drop=True)
            n, k = len(part), max(2, len(part) // 3)
            liq_rank = part.liq.rank(pct=True)
            out += [(date, r.asset, g, float(r.score), i + 1, n,
                     "top" if i < k else "bottom" if i >= n - k else "mid", int(i < max(1, round(n * 0.2))),
                     "low" if liq_rank[i] <= 0.5 else "high", stamp) for i, r in part.iterrows()]
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?)", out)
        con.commit()
    return (out[0][0] if out else None), len(out)


def rebuild_log(db_path=None, log=print):
    """Recompute hybrid_rank_log scores, ranks, thirds, and picks idempotently across all logged dates."""
    db = db_path or DB_PATH
    with closing(sqlite3.connect(db)) as con:
        _ensure(con)
        df = pd.read_sql_query(
            f"SELECT date, asset, grp, score, n, liq_half, written_at FROM {TABLE}", con)
        if df.empty:
            return 0
        df = df.reset_index(drop=True)
        meta = _meta()
        lgb_p = os.path.join(MODEL_DIR, "lgb.txt")
        et_p = os.path.join(MODEL_DIR, "et.pkl")
        has_models = (meta is not None and meta.get("version", 1) >= VERSION
                      and os.path.exists(lgb_p) and os.path.exists(et_p))
        log_dates = set(df["date"].unique())
        fmap, xmap = {}, {}
        for a in df.asset.unique():
            d = _bars(con, a)
            if d is None:
                continue
            ft = _factor_table(d)
            ret_full = d["close"].astype(float).pct_change()
            v60 = ret_full.rolling(60, min_periods=20).std()
            v120 = ret_full.rolling(120, min_periods=40).std()
            dv60 = ret_full.clip(upper=0.0).rolling(60, min_periods=20).std()
            for dt_s in df.loc[df.asset == a, "date"].unique():
                ts = pd.Timestamp(dt_s)
                if ts not in ft.index:
                    continue
                r = ft.loc[ts]
                fmap[(dt_s, a)] = {
                    **{c: float(r[c]) if pd.notna(r[c]) else np.nan for c in CS_COLS},
                    "vol60": float(v60.loc[ts]) if ts in v60.index and pd.notna(v60.loc[ts]) else np.nan,
                    "vol120": float(v120.loc[ts]) if ts in v120.index and pd.notna(v120.loc[ts]) else np.nan,
                    "dvol60": float(dv60.loc[ts]) if ts in dv60.index and pd.notna(dv60.loc[ts]) else np.nan,
                }
                if has_models and dt_s in log_dates:
                    pos = int(d.index.get_loc(ts))
                    w = window(d, pos)
                    if w is not None:
                        xmap[(dt_s, a)] = w
    if not fmap:
        return 0
    for c in list(CS_COLS) + ["vol60", "vol120", "dvol60"]:
        df[c] = [fmap.get((r.date, r.asset), {}).get(c, np.nan) for r in df.itertuples()]

    if has_models and len(xmap) >= max(1, len(df) // 2):
        import lightgbm as lgb
        import torch
        has_w = np.array([(r.date, r.asset) in xmap for r in df.itertuples()], dtype=bool)
        sub = df[has_w].reset_index(drop=True)
        X = np.stack([xmap[(r.date, r.asset)] for r in sub.itertuples()])
        S, _ = scalars(X, (np.array(meta["norm_mean"]), np.array(meta["norm_std"])))
        F = _tree_matrix(X, S, sub)
        with open(lgb_p, encoding="utf-8") as fh:
            p_l = lgb.Booster(model_str=fh.read()).predict(F)
        with open(et_p, "rb") as fh:
            p_e = pickle.load(fh).predict_proba(F)[:, 1]
        p_h = p_c = None
        hub_p = os.path.join(MODEL_DIR, "hub.txt")
        if os.path.exists(hub_p):
            with open(hub_p, encoding="utf-8") as fh:
                p_h = ndtr(lgb.Booster(model_str=fh.read()).predict(F))
        cbc_p = os.path.join(MODEL_DIR, "cbc.pkl")
        if os.path.exists(cbc_p):
            with open(cbc_p, "rb") as fh:
                p_c = pickle.load(fh).predict_proba(F)[:, 1]
        elif os.path.exists(os.path.join(MODEL_DIR, "cb.pkl")):
            with open(os.path.join(MODEL_DIR, "cb.pkl"), "rb") as fh:
                p_c = ndtr(pickle.load(fh).predict(F))
        probs = []
        for kind, seeds in (("tf", TF_SEEDS), ("gru", GRU_SEEDS)):
            ps = []
            for s in seeds:
                net = _make(kind, S.shape[1])
                net.load_state_dict(torch.load(os.path.join(MODEL_DIR, "%s%d.pt" % (kind, s)), map_location="cpu"))
                ps.append(_pred_net(net.eval(), X, S))
            probs.append(np.mean(ps, 0))
        p_n = 0.25 * probs[0] + 0.75 * probs[1]
        sub["new_score"] = combine(sub, p_l, p_e, p_n, p_hub=p_h, p_cb=p_c).to_numpy()
        score_map = {(r.date, r.asset): float(r.new_score) for r in sub.itertuples()}
        df["new_score"] = [score_map.get((r.date, r.asset), float(r.score)) for r in df.itertuples()]
    else:
        key = [df.date, df.grp]
        rk = lambda v: pd.Series(v, index=df.index).groupby(key).rank(pct=True)
        near = df.near52.fillna(df.groupby(key).near52.transform("median"))
        w_near = df.grp.map(lambda g: W_NEAR_BY_GROUP.get(g, W_NEAR)).to_numpy(dtype=float)
        r5 = df.r5.fillna(df.groupby(key).r5.transform("median"))
        w_r5 = df.grp.map(lambda g: W_R5_BY_GROUP.get(g, 0.0)).to_numpy(dtype=float)
        overlay = _causal_factor_overlay(df, key)
        w_ml = df.grp.map(lambda g: W_ML_BY_GROUP.get(g, 0.35)).to_numpy(dtype=float)
        df["new_score"] = (w_ml * rk(df.score.to_numpy())
                           + w_near * rk(near.to_numpy())
                           + w_r5 * rk(r5.to_numpy()) + overlay)
    out = []
    for (day, g), part in df.groupby(["date", "grp"]):
        part = part.sort_values("new_score", ascending=False).reset_index(drop=True)
        n, k = len(part), max(2, len(part) // 3)
        n_pick = max(1, round(n * 0.2))
        for i, r in part.iterrows():
            third = "top" if i < k else "bottom" if i >= n - k else "mid"
            out.append((float(r.new_score), i + 1, n, third, int(i < n_pick), day, r.asset))
    with closing(sqlite3.connect(db)) as con:
        con.executemany(
            f"UPDATE {TABLE} SET score=?, rank=?, n=?, third=?, pick=? WHERE date=? AND asset=?",
            out,
        )
        con.commit()
    try:
        from core import dashboard
        dashboard.cache_clear("hybrid_rank")
    except Exception:
        pass
    if log:
        log("  hybrid rank log rebuilt: %d rows across %d dates" % (len(out), int(df.date.nunique())))
    return len(out)


def latest(db_path=None):
    """{grp: [rows of that group's newest logged day, best first]}."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            q = (f"SELECT l.date, l.asset, l.grp, l.score, l.rank, l.n, l.third, l.pick, l.liq_half FROM {TABLE} l "
                 f"JOIN (SELECT grp, max(date) d FROM {TABLE} GROUP BY grp) m ON l.grp = m.grp AND l.date = m.d "
                 "ORDER BY l.grp, l.rank")
            cols = ("date", "asset", "grp", "score", "rank", "n", "third", "pick", "liq_half")
            out = {}
            for r in con.execute(q):
                out.setdefault(r[2], []).append(dict(zip(cols, r)))
            return out
        except sqlite3.Error:
            return {}


def scored(db_path=None):
    """Logged rows whose 5 bars have passed, with fwd, excess over the group mean and correct."""
    with closing(sqlite3.connect(db_path or DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, asset, grp, score, third, pick, liq_half FROM {TABLE}", con)
        except Exception:
            return pd.DataFrame()
        if log.empty:
            return log
        closes = {a: d.close for a in log.asset.unique() if (d := _bars(con, a)) is not None}
    return score_rows(log, closes)


def score_rows(log, closes, tp_atr=0.35, sl_atr=4.0):
    """fwd = close H+1 bars after the logged day over the close 1 bar after it (entry at the next close),
    excess over the group's mean that day, and causal sequential swing relative harvest across bars 1..H."""
    n_rows = len(log)
    paths = np.full((n_rows, H), np.nan, dtype=float)
    atrs = np.full(n_rows, 0.01, dtype=float)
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

    for row_i, (a, t) in enumerate(zip(log.asset, log.date)):
        idx = idx_cache.get(a)
        if idx is None:
            continue
        ts = pd.Timestamp(t)
        i = int(idx.searchsorted(ts))
        ok = i < len(idx) and idx[i] == ts and i + H + 1 < len(idx)
        if ok:
            arr = val_cache[a]
            c_entry = arr[i + 1]
            if c_entry > 0:
                paths[row_i, :] = arr[i + 2 : i + H + 2] / c_entry - 1.0
                atrs[row_i] = atr_cache[a][i]

    valid = np.isfinite(paths[:, -1]) & (np.abs(paths[:, -1]) < 2.0)
    log = log.iloc[np.where(valid)[0]].copy().reset_index(drop=True)
    if log.empty:
        return log.assign(fwd=pd.Series(dtype=float))
    P = paths[valid]
    A = atrs[valid]
    log["fwd"] = P[:, -1]

    gk = [log["date"], log["grp"]]
    ex_P = np.empty_like(P)
    ex_med_P = np.empty_like(P)
    for k in range(H):
        s_k = pd.Series(P[:, k], index=log.index)
        m_k = s_k - s_k.groupby(gk).transform("mean")
        ex_P[:, k] = m_k.to_numpy()
        ex_med_P[:, k] = (m_k - m_k.groupby(gk).transform("median")).to_numpy()

    log["excess"] = ex_P[:, -1]
    g_med_sc = log.groupby(gk)["score"].transform("median").to_numpy()
    g_med_ex = log.groupby(gk)["excess"].transform("median").to_numpy()
    upper = log["score"].to_numpy() > g_med_sc
    side = np.where(upper, 1.0, -1.0)
    term_ok = upper == (log["excess"].to_numpy() > g_med_ex)

    corr = np.empty(len(log), dtype=int)
    pick_ok = np.empty(len(log), dtype=int)
    for r_i in range(len(log)):
        tp_thr = tp_atr * A[r_i]
        sl_thr = -sl_atr * A[r_i]
        s_dir = side[r_i]
        resolved = -1
        for k in range(H):
            v = s_dir * ex_med_P[r_i, k]
            if v <= sl_thr:
                resolved = 0
                break
            if v >= tp_thr:
                resolved = 1
                break
        corr[r_i] = int(term_ok[r_i]) if resolved < 0 else resolved

        p_res = -1
        for k in range(H):
            vp = ex_P[r_i, k]
            if vp <= sl_thr:
                p_res = 0
                break
            if vp >= tp_thr:
                p_res = 1
                break
        pick_ok[r_i] = int(log["excess"].iat[r_i] > 0) if p_res < 0 else p_res

    log["correct"] = corr
    log["pick_ok"] = pick_ok
    return log


def record_summary(db_path=None):
    """{"groups": [...], "total": {...}} of the forward record; {} before any row is scored."""
    s = scored(db_path)
    if s.empty:
        return {}

    def one(x):
        sp = x.groupby("date")[["third", "excess"]].apply(
            lambda p: p[p.third == "top"].excess.mean() - p[p.third == "bottom"].excess.mean()).dropna()
        nonover = sp.iloc[::H]
        t = (nonover.mean() / nonover.std() * math.sqrt(len(nonover))
             if len(nonover) > 2 and nonover.std() else None)
        picks = x[x.pick == 1]
        p_col = picks["pick_ok"] if "pick_ok" in picks.columns else (picks.excess > 0)
        return {"rows": len(x), "dates": int(x.date.nunique()), "correct": int(x.correct.sum()),
                "missed": int(len(x) - x.correct.sum()), "acc": float(x.correct.mean()),
                "spread": float(sp.mean()) if len(sp) else None, "t": t,
                "pick_hit": float(p_col.mean()) if len(picks) else None,
                "pick_excess": float(picks.excess.mean()) if len(picks) else None}
    return {"groups": [dict(grp=g, **one(x)) for g, x in s.groupby("grp")], "total": one(s)}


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
        print("  hybrid rank: nothing scored yet (a row is scored 5 bars after its day)")
        return
    print("  %-8s %6s %8s %8s %6s %9s %6s" % ("group", "rows", "correct", "missed", "acc", "top-bot", "t"))
    for r in s["groups"] + [dict(grp="ALL", **s["total"])]:
        print("  %-8s %6d %8d %8d %6.3f %+8.2f%% %6s" % (r["grp"], r["rows"], r["correct"], r["missed"], r["acc"],
                                                     (r["spread"] or 0) * 100, "%.2f" % r["t"] if r["t"] else "-"))


if __name__ == "__main__":
    main()
