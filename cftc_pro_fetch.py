"""CFTC Disaggregated COT (Commodities) + TFF (Financials: FX/Indices/BTC) + ECB 2Y/10Y Yields.

Populates:
  1. `cot_pro` in market.db:
     - Commodities (Disaggregated `72hh-3qpy.csv`): Managed Money Net / OI, Producer Hedging Pressure / OI
     - Financials (TFF `gpe5-46if.csv`): Asset Manager Net / OI, Leveraged Funds Net / OI, AM-Lev Divergence
     Strictly causal: `available_date = report_date + 3 days` (Friday release; read on Monday `+1d`).
  2. `ECB_2Y`, `ECB_10Y` in `macro_stress` (free official ECB Yield Curve CSV back to 2010).

    python cftc_pro_fetch.py
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
TABLE = "cot_pro"

DDL = """
CREATE TABLE IF NOT EXISTS cot_pro (
    asset TEXT NOT NULL,
    report_date TEXT NOT NULL,
    available_date TEXT NOT NULL,
    open_interest REAL,
    smart_net REAL,
    fast_net REAL,
    PRIMARY KEY (asset, report_date)
)
"""

DISAGG_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.csv?"
TFF_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.csv?"

DISAGG_CONTRACTS: dict[str, str] = {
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
    "PALLADIUM": "PALLADIUM",
    "PLATINUM": "PLATINUM",
}

TFF_CONTRACTS: dict[str, str] = {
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
}

ECB_URLS = {
    "ECB_2Y": "https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y?format=csvdata&startPeriod=2010-01-01",
    "ECB_10Y": "https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y?format=csvdata&startPeriod=2010-01-01",
}


def _fetch_disagg(asset: str, pattern: str, since: str) -> list[tuple]:
    import net

    fields = (
        "report_date_as_yyyy_mm_dd",
        "open_interest_all",
        "prod_merc_positions_long",
        "prod_merc_positions_short",
        "m_money_positions_long_all",
        "m_money_positions_short_all",
    )
    q = urlencode({
        "$select": ",".join(fields),
        "$where": f"upper(market_and_exchange_names) like '{pattern}%' AND report_date_as_yyyy_mm_dd >= '{since}'",
        "$order": "report_date_as_yyyy_mm_dd ASC",
        "$limit": 50000,
    })
    try:
        r = net.http_get(DISAGG_URL + q, route="auto", retries=1, timeout=(8, 30))
        if getattr(r, "status_code", 0) != 200 or not r.text.strip():
            return []
        df = pd.read_csv(io.StringIO(r.text))
        if df.empty or fields[0] not in df.columns:
            return []
        df["rd"] = pd.to_datetime(df[fields[0]]).dt.normalize()
        for c in fields[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        agg = df.groupby("rd")[list(fields[1:])].sum().reset_index()
        rows = []
        for row in agg.itertuples(index=False):
            oi = float(row.open_interest_all)
            if oi <= 0:
                continue
            rd_s = pd.Timestamp(row.rd).strftime("%Y-%m-%d")
            av_s = (pd.Timestamp(row.rd) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            # smart_net = Producer/Merchant hedging pressure; fast_net = Managed Money (CTA/HF)
            smart = (float(row.prod_merc_positions_long) - float(row.prod_merc_positions_short)) / oi
            fast = (float(row.m_money_positions_long_all) - float(row.m_money_positions_short_all)) / oi
            rows.append((asset, rd_s, av_s, oi, smart, fast))
        return rows
    except Exception:
        return []


def _fetch_tff(asset: str, pattern: str, since: str) -> list[tuple]:
    import net

    fields = (
        "report_date_as_yyyy_mm_dd",
        "open_interest_all",
        "asset_mgr_positions_long",
        "asset_mgr_positions_short",
        "lev_money_positions_long",
        "lev_money_positions_short",
    )
    q = urlencode({
        "$select": ",".join(fields),
        "$where": f"upper(market_and_exchange_names) like '{pattern}%' AND report_date_as_yyyy_mm_dd >= '{since}'",
        "$order": "report_date_as_yyyy_mm_dd ASC",
        "$limit": 50000,
    })
    try:
        r = net.http_get(TFF_URL + q, route="auto", retries=1, timeout=(8, 30))
        if getattr(r, "status_code", 0) != 200 or not r.text.strip():
            return []
        df = pd.read_csv(io.StringIO(r.text))
        if df.empty or fields[0] not in df.columns:
            return []
        df["rd"] = pd.to_datetime(df[fields[0]]).dt.normalize()
        for c in fields[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        agg = df.groupby("rd")[list(fields[1:])].sum().reset_index()
        rows = []
        for row in agg.itertuples(index=False):
            oi = float(row.open_interest_all)
            if oi <= 0:
                continue
            rd_s = pd.Timestamp(row.rd).strftime("%Y-%m-%d")
            av_s = (pd.Timestamp(row.rd) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            # smart_net = Asset Managers (institutional); fast_net = Leveraged Funds (HF)
            smart = (float(row.asset_mgr_positions_long) - float(row.asset_mgr_positions_short)) / oi
            fast = (float(row.lev_money_positions_long) - float(row.lev_money_positions_short)) / oi
            rows.append((asset, rd_s, av_s, oi, smart, fast))
        return rows
    except Exception:
        return []


def _fetch_ecb(name: str, url: str) -> list[tuple[str, str, float]]:
    import net

    try:
        r = net.http_get(url, route="auto", retries=2, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200 or not r.text:
            return []
        rows: list[tuple[str, str, float]] = []
        for rec in csv.DictReader(io.StringIO(r.text)):
            d_str = (rec.get("TIME_PERIOD") or "").strip()[:10]
            val_s = (rec.get("OBS_VALUE") or "").strip()
            if not d_str or not val_s:
                continue
            try:
                val = float(val_s)
                if np.isfinite(val):
                    rows.append((d_str, name, val))
            except ValueError:
                continue
        return rows
    except Exception:
        return []


def update(since: str = "2010-01-01", db_path: str | None = None, workers: int = 8, log=print) -> tuple[int, int]:
    """Fetch CFTC Disaggregated + TFF positioning and ECB 2Y/10Y sovereign yields."""
    import macro_stress_fetch

    target_db = db_path or DB_PATH
    cot_rows: list[tuple] = []
    ecb_rows: list[tuple[str, str, float]] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        f_cot = [ex.submit(_fetch_disagg, a, p, since) for a, p in DISAGG_CONTRACTS.items()]
        f_cot += [ex.submit(_fetch_tff, a, p, since) for a, p in TFF_CONTRACTS.items()]
        f_ecb = [ex.submit(_fetch_ecb, n, u) for n, u in ECB_URLS.items()]

        for fut in as_completed(f_cot):
            try:
                res = fut.result()
                if res:
                    cot_rows.extend(res)
            except Exception:
                continue
        for fut in as_completed(f_ecb):
            try:
                res = fut.result()
                if res:
                    ecb_rows.extend(res)
            except Exception:
                continue

    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        if cot_rows:
            con.executemany(
                f"INSERT OR REPLACE INTO {TABLE} "
                "(asset, report_date, available_date, open_interest, smart_net, fast_net) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                cot_rows,
            )
        con.execute(macro_stress_fetch.DDL)
        if ecb_rows:
            con.executemany(
                f"INSERT OR REPLACE INTO {macro_stress_fetch.TABLE} (date, series, close) VALUES (?, ?, ?)",
                ecb_rows,
            )
        con.commit()

    if log:
        log(f"  CFTC Pro (Disagg+TFF): {len(cot_rows)} rows | ECB Yields (2Y/10Y): {len(ecb_rows)} rows")
    return len(cot_rows), len(ecb_rows)


def main():
    p = argparse.ArgumentParser(description="Fetch CFTC Disaggregated/TFF COT and ECB 2Y/10Y yields")
    p.add_argument("--since", default="2010-01-01")
    args = p.parse_args()
    update(since=args.since)


if __name__ == "__main__":
    main()
