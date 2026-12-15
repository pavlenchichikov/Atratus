"""MOEX TQBR Per-Stock Microstructure Fetcher (`moex_micro`).

Fetches free official daily MOEX ISS TQBR microstructure columns back to 2016:
  - NUMTRADES (daily trade count -> average trade size = VALUE / NUMTRADES)
  - VALUE (RUB traded turnover)
  - WAPRICE (official daily exchange VWAP -> close_vs_vwap)
  - LEGALCLOSEPRICE (main session legal close -> evening session impulse)
  - CLOSE

    python moex_micro_fetch.py                 # incremental update (or backfill from 2016-01-01)
    python moex_micro_fetch.py --since 2024-01-01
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
TABLE = "moex_micro"
START_DEFAULT = "2016-01-01"

DDL = """
CREATE TABLE IF NOT EXISTS moex_micro (
    date TEXT NOT NULL,
    asset TEXT NOT NULL,
    numtrades REAL,
    value REAL,
    waprice REAL,
    legal_close REAL,
    close REAL,
    PRIMARY KEY (date, asset)
)
"""


def _num(v) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _fetch_secid(asset: str, secid: str, since: str) -> list[tuple]:
    import net

    base_url = f"https://iss.moex.com/iss/history/engines/stock/markets/shares/boards/TQBR/securities/{secid}.json"
    rows: list[tuple] = []
    start = 0
    while start < 6000:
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
                cl = _num(rec.get("CLOSE"))
                if not d_str or not cl or cl <= 0:
                    continue
                rows.append((
                    d_str,
                    asset,
                    _num(rec.get("NUMTRADES")),
                    _num(rec.get("VALUE")),
                    _num(rec.get("WAPRICE")),
                    _num(rec.get("LEGALCLOSEPRICE")),
                    cl,
                ))
            if len(data) < 100:
                break
            start += len(data)
        except Exception:
            break
    return rows


def update(since: str | None = None, db_path: str | None = None, workers: int = 12, log=print) -> int:
    """Fetch MOEX TQBR microstructure for all MOEX equities into market.db."""
    from config import FULL_ASSET_MAP, MOEX_ASSETS

    target_db = db_path or DB_PATH
    last_by_asset: dict[str, str] = {}
    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        con.commit()
        if since is None:
            for a, md in con.execute(f"SELECT asset, MAX(date) FROM {TABLE} GROUP BY asset").fetchall():
                if md:
                    last_by_asset[str(a)] = str(md)[:10]

    tasks = []
    for asset in MOEX_ASSETS:
        secid = FULL_ASSET_MAP.get(asset)
        if not secid:
            continue
        if since is not None:
            st = since
        elif asset in last_by_asset:
            st = (dt.date.fromisoformat(last_by_asset[asset]) - dt.timedelta(days=3)).isoformat()
        else:
            st = START_DEFAULT
        tasks.append((asset, secid, st))

    all_rows: list[tuple] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_secid, a, s, st): a for a, s, st in tasks}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    all_rows.extend(res)
            except Exception:
                continue

    if all_rows:
        with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
            con.execute(DDL)
            con.executemany(
                f"INSERT OR REPLACE INTO {TABLE} "
                "(date, asset, numtrades, value, waprice, legal_close, close) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                all_rows,
            )
            con.commit()
    if log:
        log(f"  MOEX micro: {len(all_rows)} rows stored across {len(tasks)} equities")
    return len(all_rows)


def main():
    p = argparse.ArgumentParser(description="Fetch MOEX TQBR daily microstructure into market.db")
    p.add_argument("--since", default=None)
    args = p.parse_args()
    update(since=args.since)


if __name__ == "__main__":
    main()
