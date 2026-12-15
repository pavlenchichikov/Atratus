"""Binance Multi-Year Spot & Perpetual Order Flow Imbalance (OFI) + Basis Fetcher (`crypto_ofi`).

Fetches up to 7+ years (2018-2026) of free daily Binance Spot & Perpetual klines for all CRYPTO assets:
  - `taker_buy_vol / total_vol` -> aggressive buyer/seller Order Flow Imbalance (OFI / CVD)
  - `perp_close / spot_close`   -> Perp-Spot Basis (cross-sectional leverage & arbitrage pressure)
  - `quote_vol / num_trades`    -> institutional vs retail average trade size

    python crypto_ofi_fetch.py               # backfill up to 2500 days (~7y)
    python crypto_ofi_fetch.py --days 30     # fast daily top-up
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing

import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
TABLE = "crypto_ofi"

DDL = """
CREATE TABLE IF NOT EXISTS crypto_ofi (
    date TEXT NOT NULL,
    asset TEXT NOT NULL,
    spot_close REAL,
    perp_close REAL,
    total_vol REAL,
    taker_buy_vol REAL,
    quote_vol REAL,
    num_trades REAL,
    PRIMARY KEY (date, asset)
)
"""

SPOT_KLINES = "https://api.binance.com/api/v3/klines"
PERP_KLINES = "https://fapi.binance.com/fapi/v1/klines"


def _fetch_klines_paged(endpoint: str, symbol: str, days: int) -> dict[str, tuple]:
    import net

    out: dict[str, tuple] = {}
    end_ms = int(dt.datetime.now(dt.UTC).timestamp() * 1000)
    remaining = max(5, int(days))
    while remaining > 0:
        lim = min(1000, remaining)
        url = f"{endpoint}?symbol={symbol}&interval=1d&limit={lim}&endTime={end_ms}"
        try:
            r = net.http_get(url, route="auto", retries=1, timeout=(5, 12))
            if getattr(r, "status_code", 0) != 200:
                break
            data = r.json()
            if not isinstance(data, list) or not data:
                break
            earliest_ms = None
            for k in data:
                try:
                    t_ms = int(k[0])
                    earliest_ms = t_ms if earliest_ms is None else min(earliest_ms, t_ms)
                    d_str = dt.datetime.fromtimestamp(t_ms / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                    cl = float(k[4])
                    vol = float(k[5])
                    qvol = float(k[7])
                    ntrades = float(k[8])
                    tbvol = float(k[9])
                    out[d_str] = (cl, vol, tbvol, qvol, ntrades)
                except Exception:
                    continue
            if len(data) < lim or earliest_ms is None:
                break
            end_ms = earliest_ms - 1
            remaining -= len(data)
        except Exception:
            break
    return out


def _fetch_one(asset: str, symbol: str, days: int) -> list[tuple]:
    spot = _fetch_klines_paged(SPOT_KLINES, symbol, days)
    perp = _fetch_klines_paged(PERP_KLINES, symbol, days)
    all_days = sorted(set(spot.keys()) | set(perp.keys()))
    rows: list[tuple] = []
    for d_str in all_days:
        sp = spot.get(d_str)
        pp = perp.get(d_str)
        # Prefer perp volume/OFI where available, else spot
        src = pp if pp is not None else sp
        if src is None:
            continue
        rows.append((
            d_str,
            asset,
            sp[0] if sp is not None else None,
            pp[0] if pp is not None else None,
            src[1],
            src[2],
            src[3],
            src[4],
        ))
    return rows


def update(days: int = 2500, db_path: str | None = None, workers: int = 8, log=print) -> int:
    """Fetch multi-year Binance Spot/Perp Order Flow Imbalance & Basis into market.db."""
    import crypto_perp_fetch

    target_db = db_path or DB_PATH
    syms = crypto_perp_fetch.crypto_symbols()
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
        if all_rows:
            con.executemany(
                f"INSERT OR REPLACE INTO {TABLE} "
                "(date, asset, spot_close, perp_close, total_vol, taker_buy_vol, quote_vol, num_trades) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                all_rows,
            )
            con.commit()
    if log:
        log(f"  Crypto OFI/Basis: {len(all_rows)} rows stored across {len(syms)} symbols")
    return len(all_rows)


def main():
    p = argparse.ArgumentParser(description="Fetch Binance multi-year OFI and Perp-Spot Basis into market.db")
    p.add_argument("--days", type=int, default=2500)
    args = p.parse_args()
    update(days=args.days)


if __name__ == "__main__":
    main()
