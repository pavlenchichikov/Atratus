"""Russian market gauges from MOEX ISS, into market.db (table moex_macro).

RVI (the MOEX volatility index, the Russian VIX), the sector indices, the
government bond index RGBI and the yuan (CNYRUB_TOM): free daily history on
ISS. Stored as rows (date, series, open, high, low, close). Raw material for
the analyst; core.features.add_moex_macro_features turns some of it into model
inputs for MOEX names, used only when named in GTRADE_EXTRA_FEATURES (an A/B
decides). FORTS open interest by client type (futoi) is not here: free users
get it 14 days late (checked 2026-10-19), useless for a daily call.

    python moex_macro_fetch.py             fetch what is missing (first run: from 2013)
    python moex_macro_fetch.py --since 2026-01-01   refetch from that date
"""

import argparse
import datetime as dt
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
ISS = "https://iss.moex.com/iss/history/engines/"
INDEX = "stock/markets/index/securities/%s.json"
SERIES = {
    "RVI": INDEX % "RVI",            # implied volatility of the RTS index options
    "RGBI": INDEX % "RGBI",          # government bonds (price index: falls when yields rise)
    "MOEXOG": INDEX % "MOEXOG",      # oil and gas
    "MOEXFN": INDEX % "MOEXFN",      # financials
    "MOEXMM": INDEX % "MOEXMM",      # metals and mining
    "MOEXEU": INDEX % "MOEXEU",      # electric utilities
    "MOEXCN": INDEX % "MOEXCN",      # consumer
    "MOEXCH": INDEX % "MOEXCH",      # chemicals
    "MOEXTN": INDEX % "MOEXTN",      # transport
    "MOEXRE": INDEX % "MOEXRE",      # real estate
    "MOEXIT": INDEX % "MOEXIT",      # information technology
    "CNYRUB": "currency/markets/selt/boards/CETS/securities/CNYRUB_TOM.json",
}
START = "2013-01-01"

DDL = """
CREATE TABLE IF NOT EXISTS moex_macro (
    date TEXT, series TEXT, open REAL, high REAL, low REAL, close REAL,
    PRIMARY KEY (date, series)
)
"""


def _num(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def parse(block, series):
    """[(date, series, open, high, low, close)] from one ISS `history` block; rows
    with no close are skipped (a holiday listed with nulls)."""
    cols = block.get("columns") or []
    rows = []
    for r in block.get("data") or []:
        d = dict(zip(cols, r, strict=False))
        close = _num(d.get("CLOSE"))
        if not d.get("TRADEDATE") or not close:
            continue
        rows.append((d["TRADEDATE"], series, _num(d.get("OPEN")), _num(d.get("HIGH")),
                     _num(d.get("LOW")), close))
    return rows


def fetch_series(series, since, get=None):
    """Every row of one series from `since`, following ISS's 100-row pages."""
    if get is None:
        import net

        def get(url):
            r = net.http_get(url, route="auto", retries=2)
            r.raise_for_status()
            return r.json()
    out, start = [], 0
    while True:
        page = get("%s%s?from=%s&start=%d" % (ISS, SERIES[series], since, start))
        block = page.get("history") or {}
        got = block.get("data") or []
        out += parse(block, series)
        if not got:
            break
        start += len(got)
        cursor = (page.get("history.cursor") or {}).get("data") or []
        if cursor and start >= cursor[0][1]:      # [INDEX, TOTAL, PAGESIZE]
            break
    # one row a date: an index listed on two boards for a day keeps the first
    seen, rows = set(), []
    for r in out:
        if r[0] not in seen:
            seen.add(r[0])
            rows.append(r)
    return rows


def update(since=None, db_path=None, log=print):
    """Fetch what is missing for every series; returns how many rows were stored.
    A series that fails is reported and skipped, never the whole run."""
    con = sqlite3.connect(db_path or DB_PATH)
    try:
        con.execute(DDL)
        last = dict(con.execute("SELECT series, MAX(date) FROM moex_macro GROUP BY series"))
    finally:
        con.close()

    def one(s):
        # from the last stored day itself: a row written mid-session is rewritten whole
        frm = since or last.get(s) or START
        try:
            return s, fetch_series(s, frm), None
        except Exception as exc:
            return s, [], exc

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(one, SERIES))
    rows = [r for _, got, _ in results for r in got]
    con = sqlite3.connect(db_path or DB_PATH)
    try:
        with con:
            con.execute(DDL)
            con.executemany("INSERT OR REPLACE INTO moex_macro VALUES (?,?,?,?,?,?)", rows)
    finally:
        con.close()
    failed = ["%s (%s)" % (s, type(e).__name__) for s, _, e in results if e]
    newest = max((r[0] for r in rows), default="-")
    log("  MOEX gauges: %d row(s) over %d series, newest %s%s"
        % (len(rows), len(SERIES) - len(failed), newest,
           "; failed: " + ", ".join(failed) if failed else ""))
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", default=None, help="YYYY-MM-DD to refetch from")
    args = ap.parse_args(argv)
    if args.since:
        dt.date.fromisoformat(args.since)
    import urllib3  # GTRADE_SSL_VERIFY=0 behind the proxy, as in data_engine
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    update(since=args.since)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
