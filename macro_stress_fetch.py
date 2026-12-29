"""Multi-Year Macro Stress, Volatility Surface, Crypto Liquidity & MOEX RUSFAR Fetcher (`macro_stress`).

Populates `market.db` table `macro_stress` with 7-15 years of free, no-key daily history:
- CBOE Official CDN CSVs (back to 2011): VIX9D, VIX, VIX3M, VIX6M, VVIX, SKEW
- Yahoo Finance 15y daily series: HYG, IEF, LQD, TLT, SOX, SPY, COPPER, GOLD, DXY,
  TNX (10Y yield), IRX (3M T-Bill yield), XLY (Cyclicals), XLP (Defensives), IWM (Small Cap)
- DeFiLlama Stablecoin Circulating Supply (back to 2017): STABLECOIN_MCAP
- Alternative.me Crypto Fear & Greed Index (back to 2018): CRYPTO_FNG
- MOEX ISS RUSFAR overnight secured repo rate (back to 2019): MOEX_RUSFAR

All query helpers are strictly read-only (`ro=True` safe) and causal.

    python macro_stress_fetch.py               # full multi-year update (15y)
    python macro_stress_fetch.py --range 1y    # fast daily top-up
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing

import numpy as np
import pandas as pd
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
TABLE = "macro_stress"

DDL = """
CREATE TABLE IF NOT EXISTS macro_stress (
    date TEXT NOT NULL,
    series TEXT NOT NULL,
    close REAL NOT NULL,
    PRIMARY KEY (date, series)
)
"""

CBOE_SERIES: dict[str, str] = {
    "VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "VIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VIX6M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX6M_History.csv",
    "VVIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}

SERIES: dict[str, str] = {
    "VIX9D": "^VIX9D",
    "VIX": "^VIX",
    "VIX3M": "^VIX3M",
    "VVIX": "^VVIX",
    "SKEW": "^SKEW",
    "HYG": "HYG",
    "IEF": "IEF",
    "LQD": "LQD",
    "TLT": "TLT",
    "SOX": "^SOX",
    "SPY": "SPY",
    "COPPER": "HG=F",
    "GOLD": "GC=F",
    "DXY": "DX-Y.NYB",
    "TNX": "^TNX",
    "IRX": "^IRX",
    "XLY": "XLY",
    "XLP": "XLP",
    "IWM": "IWM",
}


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _fetch_cboe_csv(name: str, url: str) -> list[tuple[str, str, float]]:
    import net

    try:
        r = net.http_get(url, route="auto", retries=2, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200 or not r.text:
            return []
    except Exception:
        return []

    rows: list[tuple[str, str, float]] = []
    reader = csv.DictReader(io.StringIO(r.text))
    for rec in reader:
        raw_d = (rec.get("DATE") or rec.get("Date") or "").strip()
        raw_c = (rec.get("CLOSE") or rec.get("Close") or rec.get(name) or "").strip()
        if not raw_d or not raw_c:
            continue
        try:
            val = float(raw_c)
            if not np.isfinite(val) or val <= 0:
                continue
            if "/" in raw_d:
                mm, dd, yy = raw_d.split("/")
                d_str = f"{int(yy):04d}-{int(mm):02d}-{int(dd):02d}"
            else:
                d_str = raw_d[:10]
            if d_str >= "2010-01-01":
                rows.append((d_str, name, val))
        except Exception:
            continue
    return rows


def _fetch_series(name: str, sym: str, range_str: str = "15y") -> list[tuple[str, str, float]]:
    import net

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={range_str}&interval=1d"
    try:
        r = net.http_get(url, route="auto", retries=2, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200:
            return []
        body = r.json() or {}
        res = ((body.get("chart") or {}).get("result") or [None])[0]
        if not res:
            return []
        ts_list = res.get("timestamp") or []
        closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    except Exception:
        return []

    rows: list[tuple[str, str, float]] = []
    for ts, cl in zip(ts_list, closes, strict=False):
        if cl is None:
            continue
        try:
            val = float(cl)
            if not np.isfinite(val) or val <= 0:
                continue
            d_str = dt.datetime.fromtimestamp(int(ts), tz=dt.UTC).strftime("%Y-%m-%d")
            rows.append((d_str, name, val))
        except Exception:
            continue
    return rows


def _fetch_crypto_fng(limit: int = 0) -> list[tuple[str, str, float]]:
    """Fetch Alternative.me Crypto Fear & Greed Index (daily back to 2018 when limit=0)."""
    import net

    url = f"https://api.alternative.me/fng/?limit={int(limit)}"
    try:
        r = net.http_get(url, route="auto", retries=2, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200:
            return []
        items = (r.json() or {}).get("data") or []
    except Exception:
        return []

    rows: list[tuple[str, str, float]] = []
    for it in items:
        try:
            ts = int(it["timestamp"])
            val = float(it["value"])
            if not np.isfinite(val):
                continue
            d_str = dt.datetime.fromtimestamp(ts, tz=dt.UTC).strftime("%Y-%m-%d")
            rows.append((d_str, "CRYPTO_FNG", val))
        except Exception:
            continue
    return rows


def _fetch_stablecoins() -> list[tuple[str, str, float]]:
    """Fetch DeFiLlama global USD-pegged stablecoin circulating supply (daily back to 2017)."""
    import net

    url = "https://stablecoins.llama.fi/stablecoincharts/all"
    try:
        r = net.http_get(url, route="auto", retries=2, timeout=(8, 20))
        if getattr(r, "status_code", 0) != 200:
            return []
        items = r.json() or []
    except Exception:
        return []

    rows: list[tuple[str, str, float]] = []
    for it in items:
        try:
            ts = int(it["date"])
            circ = (it.get("totalCirculatingUSD") or it.get("totalCirculating") or {})
            val = float(circ.get("peggedUSD") or 0.0)
            if not np.isfinite(val) or val <= 0:
                continue
            d_str = dt.datetime.fromtimestamp(ts, tz=dt.UTC).strftime("%Y-%m-%d")
            rows.append((d_str, "STABLECOIN_MCAP", val))
        except Exception:
            continue
    return rows


def _fetch_moex_rusfar(since: str = "2019-01-01") -> list[tuple[str, str, float]]:
    """Fetch MOEX ISS RUSFAR overnight secured repo money-market rate (daily back to 2019)."""
    import net

    base_url = "https://iss.moex.com/iss/history/engines/stock/markets/index/securities/RUSFAR.json"
    rows: list[tuple[str, str, float]] = []
    start = 0
    while start < 5000:
        url = f"{base_url}?from={since}&start={start}&iss.meta=off"
        try:
            r = net.http_get(url, route="auto", retries=2, timeout=(6, 15))
            if getattr(r, "status_code", 0) != 200:
                break
            block = (r.json() or {}).get("history") or {}
            cols = block.get("columns") or []
            data = block.get("data") or []
            if not data:
                break
            for item in data:
                rec = dict(zip(cols, item, strict=False))
                d_str = str(rec.get("TRADEDATE") or "")[:10]
                cl = rec.get("CLOSE")
                if not d_str or cl is None:
                    continue
                val = float(cl)
                if np.isfinite(val) and val > 0:
                    rows.append((d_str, "MOEX_RUSFAR", val))
            if len(data) < 100:
                break
            start += len(data)
        except Exception:
            break
    return rows


FRED_SERIES: dict[str, str] = {
    "FRED_HY_OAS": "BAMLH0A0HYM2",   # ICE BofA US High Yield Option-Adjusted Spread (%)
    "FRED_T10Y2Y": "T10Y2Y",         # 10Y-2Y Treasury yield curve spread (%)
    "FRED_DGS2": "DGS2",             # 2Y Treasury constant maturity yield (%)
    "FRED_DGS10": "DGS10",           # 10Y Treasury constant maturity yield (%)
    "FRED_WALCL": "WALCL",           # Fed Total Assets ($M)
    "FRED_TGA": "WTREGEN",           # US Treasury General Account ($M)
    "FRED_RRP": "RRPONTSYD",         # Overnight Reverse Repo ($B)
}

DERIBIT_DVOL_CURRENCIES: tuple[str, ...] = ("BTC", "ETH")
_PLAIN_UA = {"User-Agent": "AtratusResearch/1.0 (personal research tool)"}


def _fetch_fred_csv(name: str, fred_id: str, cosd: str = "2015-01-01") -> list[tuple[str, str, float]]:
    """Fetch daily/weekly macro series from public FRED CSV endpoint (no API key)."""
    import net

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}&cosd={cosd}"
    try:
        r = net.http_get(url, headers=_PLAIN_UA, route="auto", retries=2, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200 or not r.text:
            return []
    except Exception:
        return []

    rows: list[tuple[str, str, float]] = []
    reader = csv.reader(io.StringIO(r.text))
    next(reader, None)  # header
    for rec in reader:
        if len(rec) < 2:
            continue
        d_str = rec[0].strip()[:10]
        raw_v = rec[1].strip()
        if not d_str or not raw_v or raw_v == ".":
            continue
        try:
            val = float(raw_v)
            if np.isfinite(val):
                rows.append((d_str, name, val))
        except ValueError:
            continue
    return rows


def _fetch_deribit_dvol(currency: str, days: int = 365) -> list[tuple[str, str, float]]:
    """Fetch Deribit options-implied volatility index (DVOL) using 12h resolution in 60d chunks."""
    import time

    import net

    now_ms = int(time.time() * 1000)
    total_days = max(30, int(days))
    chunk_days = 60
    by_day: dict[str, float] = {}
    cur = currency.upper()
    for offset in range(0, total_days, chunk_days):
        end_ms = now_ms - offset * 86400 * 1000
        span = min(chunk_days, total_days - offset)
        start_ms = end_ms - span * 86400 * 1000
        url = (
            f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency={cur}&start_timestamp={start_ms}&end_timestamp={end_ms}&resolution=43200"
        )
        try:
            r = net.http_get(url, headers=_PLAIN_UA, route="auto", retries=2, timeout=(6, 15))
            if getattr(r, "status_code", 0) != 200:
                continue
            data = ((r.json() or {}).get("result") or {}).get("data") or []
        except Exception:
            continue
        for item in data:
            if not isinstance(item, list) or len(item) < 5:
                continue
            try:
                d_str = dt.datetime.fromtimestamp(int(item[0]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                cl = float(item[4])
                if np.isfinite(cl) and cl > 0:
                    by_day[d_str] = cl
            except Exception:
                continue
    series_name = f"DERIBIT_DVOL_{cur}"
    return [(d, series_name, v) for d, v in sorted(by_day.items())]


def update(range_str: str = "15y", db_path: str | None = None, workers: int = 10, log=print) -> int:
    """Fetch multi-year volatility surface, credit/yield stress, FRED liquidity, Deribit DVOL & MOEX RUSFAR."""
    target_db = db_path or DB_PATH
    all_rows: list[tuple[str, str, float]] = []
    short_rng = range_str in ("1mo", "3mo")
    med_rng = range_str in ("6mo", "1y")
    fng_limit = 30 if short_rng else (90 if med_rng else 0)
    rusfar_since = (
        (dt.date.today() - dt.timedelta(days=45)).isoformat()
        if short_rng
        else (
            (dt.date.today() - dt.timedelta(days=365)).isoformat()
            if med_rng
            else "2019-01-01"
        )
    )
    fred_cosd = (
        (dt.date.today() - dt.timedelta(days=90)).isoformat()
        if short_rng
        else (
            (dt.date.today() - dt.timedelta(days=400)).isoformat()
            if med_rng
            else "2015-01-01"
        )
    )
    dvol_days = 45 if short_rng else (180 if med_rng else 730)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = []
        # Full CBOE official history first (Yahoo will top up the latest intraday/yesterday close)
        if range_str not in ("1mo", "3mo", "6mo"):
            for name, url in CBOE_SERIES.items():
                futs.append(ex.submit(_fetch_cboe_csv, name, url))
        for name, sym in SERIES.items():
            futs.append(ex.submit(_fetch_series, name, sym, range_str))
        for name, fred_id in FRED_SERIES.items():
            futs.append(ex.submit(_fetch_fred_csv, name, fred_id, fred_cosd))
        for cur in DERIBIT_DVOL_CURRENCIES:
            futs.append(ex.submit(_fetch_deribit_dvol, cur, dvol_days))
        futs.append(ex.submit(_fetch_crypto_fng, fng_limit))
        futs.append(ex.submit(_fetch_stablecoins))
        futs.append(ex.submit(_fetch_moex_rusfar, rusfar_since))

        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    all_rows.extend(res)
            except Exception:
                continue

    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        if all_rows:
            con.executemany(
                f"INSERT OR REPLACE INTO {TABLE} (date, series, close) VALUES (?, ?, ?)",
                all_rows,
            )
            con.commit()
    if log:
        log(f"  Macro stress: {len(all_rows)} rows stored in {TABLE}")
    return len(all_rows)


def macro_stress_frame(db_path: str | None = None, since_date: str | None = None) -> pd.DataFrame:
    """Read-only daily DataFrame of causal volatility surface, credit/yield stress, crypto liquidity & RUSFAR."""
    target_db = db_path or DB_PATH
    try:
        with closing(sqlite3.connect(f"file:{target_db}?mode=ro", uri=True, timeout=10.0)) as con:
            if not _table_exists(con, TABLE):
                return pd.DataFrame()
            if since_date:
                raw = pd.read_sql(
                    f"SELECT date, series, close FROM {TABLE} WHERE date >= ?",
                    con,
                    params=(str(since_date)[:10],),
                )
            else:
                raw = pd.read_sql(f"SELECT date, series, close FROM {TABLE}", con)
    except Exception:
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    wide = raw.pivot_table(index="date", columns="series", values="close", aggfunc="last").sort_index()
    wide.index = pd.to_datetime(wide.index)
    wide = wide.ffill(limit=5)

    out = pd.DataFrame(index=wide.index)
    if {"VIX9D", "VIX3M"} <= set(wide.columns):
        out["vix_term_ratio"] = wide["VIX9D"] / wide["VIX3M"].replace(0, np.nan)
    elif {"VIX", "VIX3M"} <= set(wide.columns):
        out["vix_term_ratio"] = wide["VIX"] / wide["VIX3M"].replace(0, np.nan)
    else:
        out["vix_term_ratio"] = np.nan

    if {"VIX", "VIX3M"} <= set(wide.columns):
        out["vix_slope_3m"] = wide["VIX"] / wide["VIX3M"].replace(0, np.nan)
    else:
        out["vix_slope_3m"] = np.nan

    if "VVIX" in wide.columns:
        out["vvix_z60"] = (wide["VVIX"] - wide["VVIX"].rolling(60, min_periods=20).mean()) / (
            wide["VVIX"].rolling(60, min_periods=20).std() + 1e-6
        )
    else:
        out["vvix_z60"] = np.nan

    if "SKEW" in wide.columns:
        out["skew_z60"] = (wide["SKEW"] - wide["SKEW"].rolling(60, min_periods=20).mean()) / (
            wide["SKEW"].rolling(60, min_periods=20).std() + 1e-6
        )
    else:
        out["skew_z60"] = np.nan

    if {"HYG", "IEF"} <= set(wide.columns):
        cr = np.log(wide["HYG"] / wide["IEF"].replace(0, np.nan))
        out["credit_spread_20d"] = cr - cr.rolling(20, min_periods=10).mean()
        out["credit_spread_5d"] = cr - cr.shift(5)
    else:
        out["credit_spread_20d"] = np.nan
        out["credit_spread_5d"] = np.nan

    if {"TNX", "IRX"} <= set(wide.columns):
        # Yield curve slope 10Y - 3M (percentage points)
        out["yc_10y3m"] = wide["TNX"] - wide["IRX"]
        out["yc_10y3m_d20"] = out["yc_10y3m"] - out["yc_10y3m"].shift(20)
    else:
        out["yc_10y3m"] = np.nan
        out["yc_10y3m_d20"] = np.nan

    if {"XLY", "XLP"} <= set(wide.columns):
        cd = np.log(wide["XLY"] / wide["XLP"].replace(0, np.nan))
        out["cyc_def_20d"] = cd - cd.rolling(20, min_periods=10).mean()
    else:
        out["cyc_def_20d"] = np.nan

    if {"IWM", "SPY"} <= set(wide.columns):
        sm = np.log(wide["IWM"] / wide["SPY"].replace(0, np.nan))
        out["small_large_20d"] = sm - sm.rolling(20, min_periods=10).mean()
    else:
        out["small_large_20d"] = np.nan

    if {"COPPER", "GOLD"} <= set(wide.columns):
        cg = np.log(wide["COPPER"] / wide["GOLD"].replace(0, np.nan))
        out["copper_gold_20d"] = cg - cg.rolling(20, min_periods=10).mean()
    else:
        out["copper_gold_20d"] = np.nan

    if {"SOX", "SPY"} <= set(wide.columns):
        ss = np.log(wide["SOX"] / wide["SPY"].replace(0, np.nan))
        out["sox_spy_20d"] = ss - ss.rolling(20, min_periods=10).mean()
    else:
        out["sox_spy_20d"] = np.nan

    if "CRYPTO_FNG" in wide.columns:
        fng = wide["CRYPTO_FNG"]
        out["crypto_fng"] = fng
        out["crypto_fng_d14"] = fng - fng.shift(14)
    else:
        out["crypto_fng"] = np.nan
        out["crypto_fng_d14"] = np.nan

    if "STABLECOIN_MCAP" in wide.columns:
        st = wide["STABLECOIN_MCAP"].replace(0, np.nan)
        out["stablecoin_r7"] = np.log(st / st.shift(7))
        out["stablecoin_r30"] = np.log(st / st.shift(30))
    else:
        out["stablecoin_r7"] = np.nan
        out["stablecoin_r30"] = np.nan

    if "MOEX_RUSFAR" in wide.columns:
        rf = wide["MOEX_RUSFAR"]
        out["moex_rusfar"] = rf
        out["moex_rusfar_d20"] = rf - rf.shift(20)
    else:
        out["moex_rusfar"] = np.nan
        out["moex_rusfar_d20"] = np.nan

    if "FRED_HY_OAS" in wide.columns:
        hy = wide["FRED_HY_OAS"]
        out["fred_hy_oas"] = hy
        out["fred_hy_oas_z60"] = (hy - hy.rolling(60, min_periods=20).mean()) / (
            hy.rolling(60, min_periods=20).std() + 1e-6
        )
    else:
        out["fred_hy_oas"] = np.nan
        out["fred_hy_oas_z60"] = np.nan

    if "FRED_T10Y2Y" in wide.columns:
        t102 = wide["FRED_T10Y2Y"]
        out["fred_t10y2y"] = t102
        out["fred_t10y2y_d20"] = t102 - t102.shift(20)
    else:
        out["fred_t10y2y"] = np.nan
        out["fred_t10y2y_d20"] = np.nan

    if {"FRED_WALCL", "FRED_TGA", "FRED_RRP"} <= set(wide.columns):
        # WALCL and TGA are weekly Wednesday releases ($M), RRP is daily ($B) -> Fed Net Liquidity in $B
        walcl = wide["FRED_WALCL"].ffill(limit=14)
        tga = wide["FRED_TGA"].ffill(limit=14)
        rrp = wide["FRED_RRP"].ffill(limit=14)
        net_liq = (walcl - tga) / 1000.0 - rrp
        net_liq = net_liq.where(net_liq > 0)
        out["fred_net_liq"] = net_liq
        out["fred_net_liq_r20"] = np.log(net_liq / net_liq.shift(20))
    else:
        out["fred_net_liq"] = np.nan
        out["fred_net_liq_r20"] = np.nan

    if "DERIBIT_DVOL_BTC" in wide.columns:
        dv = wide["DERIBIT_DVOL_BTC"]
        out["deribit_dvol_btc"] = dv
        out["deribit_dvol_btc_z20"] = (dv - dv.rolling(20, min_periods=7).mean()) / (
            dv.rolling(20, min_periods=7).std() + 1e-6
        )
    else:
        out["deribit_dvol_btc"] = np.nan
        out["deribit_dvol_btc_z20"] = np.nan

    if "DERIBIT_DVOL_ETH" in wide.columns:
        out["deribit_dvol_eth"] = wide["DERIBIT_DVOL_ETH"]
    else:
        out["deribit_dvol_eth"] = np.nan

    # Composite leading stress score in [0, 1]
    term_c = ((out["vix_term_ratio"] - 0.85) / 0.30).clip(0.0, 1.0).fillna(0.35)
    cred_c = ((-out["credit_spread_20d"] - 0.005) / 0.030).clip(0.0, 1.0).fillna(0.35)
    vvix_c = ((out["vvix_z60"] - 0.5) / 2.5).clip(0.0, 1.0).fillna(0.35)
    hy_oas_c = ((out["fred_hy_oas_z60"] - 0.5) / 2.5).clip(0.0, 1.0)
    base_stress = 0.50 * term_c + 0.35 * cred_c + 0.15 * vvix_c
    out["stress_score"] = np.where(
        hy_oas_c.notna(),
        0.85 * base_stress + 0.15 * hy_oas_c.fillna(0.35),
        base_stress,
    ).clip(0.0, 1.0)
    return out


def latest_macro_stress(db_path: str | None = None) -> dict:
    """Latest snapshot of volatility term structure, credit stress, crypto liquidity, and MOEX RUSFAR."""
    df = macro_stress_frame(db_path)
    if df.empty:
        return {
            "available": False,
            "regime": "UNKNOWN",
            "stress_score": None,
            "vix_term_ratio": None,
            "credit_spread_20d": None,
            "backwardation": False,
        }
    last = df.iloc[-1]
    vtr = float(last["vix_term_ratio"]) if pd.notna(last["vix_term_ratio"]) else None
    cs20 = float(last["credit_spread_20d"]) if pd.notna(last["credit_spread_20d"]) else None
    score = float(last["stress_score"]) if pd.notna(last["stress_score"]) else 0.35
    backw = bool(vtr is not None and vtr >= 1.0)
    if backw or score >= 0.72:
        regime = "BACKWARDATION_STORM"
    elif score >= 0.52:
        regime = "ELEVATED"
    else:
        regime = "CALM"
    return {
        "available": True,
        "date": str(df.index[-1].date()),
        "regime": regime,
        "stress_score": round(score, 3),
        "vix_term_ratio": round(vtr, 3) if vtr is not None else None,
        "vix_slope_3m": round(float(last["vix_slope_3m"]), 3) if pd.notna(last["vix_slope_3m"]) else None,
        "credit_spread_20d": round(cs20 * 100.0, 2) if cs20 is not None else None,
        "yc_10y3m": round(float(last["yc_10y3m"]), 2) if pd.notna(last["yc_10y3m"]) else None,
        "copper_gold_20d": round(float(last["copper_gold_20d"]) * 100.0, 2) if pd.notna(last["copper_gold_20d"]) else None,
        "sox_spy_20d": round(float(last["sox_spy_20d"]) * 100.0, 2) if pd.notna(last["sox_spy_20d"]) else None,
        "crypto_fng": round(float(last["crypto_fng"]), 1) if pd.notna(last["crypto_fng"]) else None,
        "stablecoin_r30_pct": round(float(last["stablecoin_r30"]) * 100.0, 2) if pd.notna(last["stablecoin_r30"]) else None,
        "moex_rusfar": round(float(last["moex_rusfar"]), 2) if pd.notna(last["moex_rusfar"]) else None,
        "fred_hy_oas": round(float(last["fred_hy_oas"]), 2) if pd.notna(last["fred_hy_oas"]) else None,
        "fred_t10y2y": round(float(last["fred_t10y2y"]), 2) if pd.notna(last["fred_t10y2y"]) else None,
        "fred_net_liq_b": round(float(last["fred_net_liq"]), 1) if pd.notna(last["fred_net_liq"]) else None,
        "deribit_dvol_btc": round(float(last["deribit_dvol_btc"]), 1) if pd.notna(last["deribit_dvol_btc"]) else None,
        "backwardation": backw,
    }


def main():
    p = argparse.ArgumentParser(description="Fetch multi-year macro stress, crypto liquidity & RUSFAR into market.db")
    p.add_argument("--range", default="15y", dest="range_str")
    args = p.parse_args()
    update(range_str=args.range_str)


if __name__ == "__main__":
    main()
