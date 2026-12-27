"""Crypto Perpetual Futures Positioning (Funding Rate, Open Interest, Taker Buy/Sell Ratio).

Uses free public Binance Futures REST endpoints with automatic Bybit v5 fallback (no API keys).
Stores daily-aligned causal snapshots into `market.db` table `crypto_perp`:
    (date, asset, funding_rate, funding_8h_sum, open_interest, oi_value_usd, taker_buy_ratio)

    python crypto_perp_fetch.py              # fetch last 90 days for all CRYPTO assets
    python crypto_perp_fetch.py --days 30    # top up last 30 days
"""

from __future__ import annotations

import argparse
import datetime as dt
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
TABLE = "crypto_perp"

DDL = """
CREATE TABLE IF NOT EXISTS crypto_perp (
    date TEXT NOT NULL,
    asset TEXT NOT NULL,
    funding_rate REAL,
    funding_8h_sum REAL,
    open_interest REAL,
    oi_value_usd REAL,
    taker_buy_ratio REAL,
    top_ls_ratio REAL,
    global_ls_ratio REAL,
    PRIMARY KEY (date, asset)
)
"""

BINANCE_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
BINANCE_OI = "https://fapi.binance.com/futures/data/openInterestHist"
BINANCE_TAKER = "https://fapi.binance.com/futures/data/takerlongshortRatio"
BINANCE_TOP_LS = "https://fapi.binance.com/futures/data/topLongShortAccountRatio"
BINANCE_GLOBAL_LS = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
BYBIT_FUNDING = "https://api.bybit.com/v5/market/funding/history"
BYBIT_OI = "https://api.bybit.com/v5/market/open-interest"


def _ensure_columns(con: sqlite3.Connection) -> None:
    cols = {r[1] for r in con.execute(f"PRAGMA table_info({TABLE})").fetchall()}
    for col in ("top_ls_ratio", "global_ls_ratio"):
        if col not in cols:
            con.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} REAL")


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def crypto_symbols() -> dict[str, str]:
    """Map Atratus CRYPTO asset names -> USDT perpetual symbol (e.g. BTC -> BTCUSDT)."""
    from config import FULL_ASSET_MAP, radar_category

    out: dict[str, str] = {}
    for name in FULL_ASSET_MAP:
        if radar_category(name) != "crypto":
            continue
        base = name.upper().strip()
        if base:
            out[name] = f"{base}USDT"
    return out


def _fetch_binance(symbol: str, days: int) -> dict[str, dict]:
    import net

    by_day: dict[str, dict] = {}
    lim_fund = min(1000, max(30, days * 3))
    lim_day = min(500, max(30, days))

    # 1. Funding rates (8h intervals -> aggregate to daily mean & daily sum)
    r = net.http_get(f"{BINANCE_FUNDING}?symbol={symbol}&limit={lim_fund}", route="auto", retries=1, timeout=(5, 10))
    if getattr(r, "status_code", 0) == 200:
        data = r.json()
        if isinstance(data, list) and data:
            acc: dict[str, list[float]] = {}
            for row in data:
                try:
                    d_str = dt.datetime.fromtimestamp(int(row["fundingTime"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                    acc.setdefault(d_str, []).append(float(row["fundingRate"]))
                except Exception:
                    continue
            for d_str, vals in acc.items():
                rec = by_day.setdefault(d_str, {})
                rec["funding_rate"] = float(np.mean(vals))
                rec["funding_8h_sum"] = float(np.sum(vals))

    # 2. Daily Open Interest
    r_oi = net.http_get(f"{BINANCE_OI}?symbol={symbol}&period=1d&limit={lim_day}", route="auto", retries=1, timeout=(5, 10))
    if getattr(r_oi, "status_code", 0) == 200:
        data = r_oi.json()
        if isinstance(data, list):
            for row in data:
                try:
                    d_str = dt.datetime.fromtimestamp(int(row["timestamp"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                    rec = by_day.setdefault(d_str, {})
                    rec["open_interest"] = float(row["sumOpenInterest"])
                    rec["oi_value_usd"] = float(row["sumOpenInterestValue"])
                except Exception:
                    continue

    # 3. Daily Taker Buy/Sell Ratio
    r_tk = net.http_get(f"{BINANCE_TAKER}?symbol={symbol}&period=1d&limit={lim_day}", route="auto", retries=1, timeout=(5, 10))
    if getattr(r_tk, "status_code", 0) == 200:
        data = r_tk.json()
        if isinstance(data, list):
            for row in data:
                try:
                    d_str = dt.datetime.fromtimestamp(int(row["timestamp"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                    rec = by_day.setdefault(d_str, {})
                    rec["taker_buy_ratio"] = float(row["buySellRatio"])
                except Exception:
                    continue

    # 4. Top Trader & Global Long/Short Account Ratios (smart-money vs retail crowding)
    for ep, field in ((BINANCE_TOP_LS, "top_ls_ratio"), (BINANCE_GLOBAL_LS, "global_ls_ratio")):
        r_ls = net.http_get(f"{ep}?symbol={symbol}&period=1d&limit={lim_day}", route="auto", retries=1, timeout=(5, 10))
        if getattr(r_ls, "status_code", 0) == 200:
            data = r_ls.json()
            if isinstance(data, list):
                for row in data:
                    try:
                        d_str = dt.datetime.fromtimestamp(int(row["timestamp"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                        rec = by_day.setdefault(d_str, {})
                        rec[field] = float(row["longShortRatio"])
                    except Exception:
                        continue

    return by_day


def _fetch_bybit(symbol: str, days: int) -> dict[str, dict]:
    import net

    by_day: dict[str, dict] = {}
    lim = min(200, max(30, days * 3))
    r = net.http_get(f"{BYBIT_FUNDING}?category=linear&symbol={symbol}&limit={lim}", route="auto", retries=1, timeout=(5, 10))
    if getattr(r, "status_code", 0) == 200:
        lst = (((r.json() or {}).get("result") or {}).get("list") or [])
        acc: dict[str, list[float]] = {}
        for row in lst:
            try:
                d_str = dt.datetime.fromtimestamp(int(row["fundingRateTimestamp"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                acc.setdefault(d_str, []).append(float(row["fundingRate"]))
            except Exception:
                continue
        for d_str, vals in acc.items():
            rec = by_day.setdefault(d_str, {})
            rec["funding_rate"] = float(np.mean(vals))
            rec["funding_8h_sum"] = float(np.sum(vals))

    r_oi = net.http_get(f"{BYBIT_OI}?category=linear&symbol={symbol}&intervalTime=1d&limit={min(200, max(30, days))}", route="auto", retries=1, timeout=(5, 10))
    if getattr(r_oi, "status_code", 0) == 200:
        lst = (((r_oi.json() or {}).get("result") or {}).get("list") or [])
        for row in lst:
            try:
                d_str = dt.datetime.fromtimestamp(int(row["timestamp"]) / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                rec = by_day.setdefault(d_str, {})
                rec["open_interest"] = float(row["openInterest"])
            except Exception:
                continue
    return by_day


def _fetch_one(asset: str, symbol: str, days: int) -> list[tuple]:
    by_day = {}
    try:
        by_day = _fetch_binance(symbol, days)
    except Exception:
        by_day = {}
    if not by_day:
        try:
            by_day = _fetch_bybit(symbol, days)
        except Exception:
            by_day = {}
    rows = []
    for d_str, rec in by_day.items():
        rows.append((
            d_str,
            asset,
            rec.get("funding_rate"),
            rec.get("funding_8h_sum"),
            rec.get("open_interest"),
            rec.get("oi_value_usd"),
            rec.get("taker_buy_ratio"),
            rec.get("top_ls_ratio"),
            rec.get("global_ls_ratio"),
        ))
    return rows


def update(days: int = 90, db_path: str | None = None, workers: int = 8, log=print) -> int:
    """Fetch perpetual futures funding, OI, taker ratio, and top/global L/S for CRYPTO assets."""
    target_db = db_path or DB_PATH
    syms = crypto_symbols()
    all_rows: list[tuple] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, a, s, days): a for a, s in syms.items()}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    all_rows.extend(res)
            except Exception:
                continue

    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        _ensure_columns(con)
        if all_rows:
            con.executemany(
                f"INSERT OR REPLACE INTO {TABLE} "
                "(date, asset, funding_rate, funding_8h_sum, open_interest, oi_value_usd, taker_buy_ratio, top_ls_ratio, global_ls_ratio) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                all_rows,
            )
            con.commit()
    if log:
        log(f"  Crypto perps: {len(all_rows)} rows stored across {len(syms)} symbols")
    return len(all_rows)


def latest_crypto_perp(db_path: str | None = None) -> dict[str, dict]:
    """Read-only snapshot of latest crypto perpetual positioning & crowding flags."""
    target_db = db_path or DB_PATH
    try:
        with closing(sqlite3.connect(f"file:{target_db}?mode=ro", uri=True, timeout=10.0)) as con:
            if not _table_exists(con, TABLE):
                return {}
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({TABLE})").fetchall()}
            ls_sel = (
                ", top_ls_ratio, global_ls_ratio"
                if {"top_ls_ratio", "global_ls_ratio"} <= cols
                else ""
            )
            df = pd.read_sql(
                f"SELECT date, asset, funding_rate, funding_8h_sum, open_interest, taker_buy_ratio{ls_sel} "
                f"FROM {TABLE} ORDER BY asset, date",
                con,
            )
    except Exception:
        return {}

    if df.empty:
        return {}

    out: dict[str, dict] = {}
    for asset, g in df.groupby("asset"):
        g = g.sort_values("date")
        fr = pd.to_numeric(g["funding_8h_sum"], errors="coerce")
        oi = pd.to_numeric(g["open_interest"], errors="coerce")
        tk = pd.to_numeric(g["taker_buy_ratio"], errors="coerce")
        top_ls = pd.to_numeric(g["top_ls_ratio"], errors="coerce") if "top_ls_ratio" in g.columns else pd.Series(dtype=float)
        glob_ls = pd.to_numeric(g["global_ls_ratio"], errors="coerce") if "global_ls_ratio" in g.columns else pd.Series(dtype=float)

        fr_last = float(fr.iloc[-1]) if pd.notna(fr.iloc[-1]) else None
        fr_mean = fr.rolling(30, min_periods=7).mean().iloc[-1]
        fr_std = fr.rolling(30, min_periods=7).std().iloc[-1]
        fr_z = (
            float((fr_last - fr_mean) / (fr_std + 1e-8))
            if (fr_last is not None and pd.notna(fr_mean) and pd.notna(fr_std) and fr_std > 0)
            else 0.0
        )
        oi_chg5 = (
            float(np.log(oi.iloc[-1] / oi.iloc[-6]))
            if (len(oi) >= 6 and pd.notna(oi.iloc[-1]) and pd.notna(oi.iloc[-6]) and oi.iloc[-6] > 0)
            else 0.0
        )
        tk_last = float(tk.iloc[-1]) if pd.notna(tk.iloc[-1]) else None
        top_last = float(top_ls.iloc[-1]) if (len(top_ls) and pd.notna(top_ls.iloc[-1])) else None
        glob_last = float(glob_ls.iloc[-1]) if (len(glob_ls) and pd.notna(glob_ls.iloc[-1])) else None
        ls_div = round(top_last - glob_last, 3) if (top_last is not None and glob_last is not None) else None

        crowding = "NEUTRAL"
        if fr_last is not None and (fr_last >= 0.0012 or fr_z >= 2.0):
            crowding = "CROWDED_LONG"
        elif fr_last is not None and (fr_last <= -0.0006 or fr_z <= -2.0):
            crowding = "CROWDED_SHORT"

        out[str(asset).upper()] = {
            "date": str(g["date"].iloc[-1]),
            "funding_daily_bp": round(fr_last * 10000.0, 2) if fr_last is not None else None,
            "funding_z30": round(fr_z, 2),
            "oi_chg5_pct": round(oi_chg5 * 100.0, 2),
            "taker_buy_ratio": round(tk_last, 3) if tk_last is not None else None,
            "top_ls_ratio": round(top_last, 3) if top_last is not None else None,
            "global_ls_ratio": round(glob_last, 3) if glob_last is not None else None,
            "smart_retail_ls_div": ls_div,
            "crowding": crowding,
        }
    return out


def main():
    p = argparse.ArgumentParser(description="Fetch Crypto Perpetual Positioning into market.db")
    p.add_argument("--days", type=int, default=90)
    args = p.parse_args()
    update(days=args.days)


if __name__ == "__main__":
    main()
