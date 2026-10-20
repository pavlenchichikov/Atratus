"""Dividend calendar into market.db (table dividends): ex-dates and amounts.

Prices here are not adjusted for dividends, so an ex-date is a known drop of
about the dividend: checked 2026-10-20 on the second half of the history, the
ex-day closed down in 90% of RU cases at a yield >= 3%, 81% / 95% in the US at
>= 1% / 2%, 89% / 94% in Europe. The radar calls SELL on it (core/dividends.py).

Sources (all free, reachable from here):
  RU     dohod.ru, one page per ticker: announcement date, registry date, RUB.
         Ex-date = the registry date from 2023-07-31 (T+1), the business day
         before it earlier (T+2). Forecast rows (no announcement) are skipped.
  US/EU  yfinance history (ex-dates, batched), the next ex-date from
         Ticker.calendar with the last paid amount as the expected one.

    python div_calendar.py            refresh everything (about 5 minutes)
    python div_calendar.py --ru-only
"""

import argparse
import io
import os
import sqlite3

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
T1_FROM = pd.Timestamp("2023-07-31")   # MOEX moved to T+1 settlement

DDL = """
CREATE TABLE IF NOT EXISTS dividends (
    asset TEXT, ex_date TEXT, value REAL, announced TEXT, kind TEXT, source TEXT,
    PRIMARY KEY (asset, ex_date)
)
"""


def ru_ex_date(registry):
    """The first session without the dividend, from the registry date."""
    reg = pd.Timestamp(registry).normalize()
    return reg if reg >= T1_FROM else reg - pd.offsets.BDay(1)


def parse_dohod(html, asset, today=None):
    """[(asset, ex_date, value, announced, kind, source)] from a dohod.ru page. The
    table is the one with four columns: announcement, registry date, year, RUB."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    rows = []
    for t in pd.read_html(io.StringIO(html)):
        if t.shape[1] != 4:
            continue
        for ann, reg, _year, val in t.itertuples(index=False):
            reg_s = str(reg).strip()
            regd = pd.to_datetime(reg_s[:10], format="%d.%m.%Y", errors="coerce")
            v = pd.to_numeric(val, errors="coerce")
            if pd.isna(regd) or pd.isna(v) or v <= 0:
                continue
            annd = pd.to_datetime(str(ann)[:10], format="%d.%m.%Y", errors="coerce")
            future = regd >= today
            # a forecast carries a note after the date and no announcement
            if future and (len(reg_s) > 10 or pd.isna(annd)):
                continue
            rows.append((asset, ru_ex_date(regd).strftime("%Y-%m-%d"), float(v),
                         None if pd.isna(annd) else annd.strftime("%Y-%m-%d"),
                         "announced" if future else "paid", "dohod.ru"))
        break
    return rows


def fetch_ru(assets, get=None, log=print):
    if get is None:
        import net

        def get(url):
            return net.http_get(url, headers={"User-Agent": "Mozilla/5.0"}).text
    from config import FULL_ASSET_MAP
    rows, failed = [], 0
    for a in assets:
        try:
            html = get("https://www.dohod.ru/ik/analytics/dividend/%s"
                       % str(FULL_ASSET_MAP.get(a, a)).lower())
            rows += parse_dohod(html, a)
        except Exception:
            failed += 1
    log("  dividends RU: %d row(s), %d of %d pages failed" % (len(rows), failed, len(assets)))
    return rows


def fetch_yf(assets, log=print):
    """History from batched downloads, then the next ex-date per ticker."""
    import yfinance as yf

    from config import FULL_ASSET_MAP
    tk = {str(FULL_ASSET_MAP.get(a, a)): a for a in assets}
    names, rows, last = list(tk), [], {}
    for i in range(0, len(names), 50):
        batch = names[i:i + 50]
        try:
            d = yf.download(batch, period="max", actions=True, progress=False,
                            auto_adjust=False, threads=True, group_by="ticker")
        except Exception:
            continue
        for t in batch:
            if t not in d.columns.get_level_values(0) or "Dividends" not in d[t]:
                continue
            s = d[t]["Dividends"]
            for day, v in s[s > 0].items():
                rows.append((tk[t], pd.Timestamp(day).strftime("%Y-%m-%d"), float(v),
                             None, "paid", "yfinance"))
                last[t] = float(v)
    today = pd.Timestamp.now().normalize()
    for t, amount in last.items():   # only payers can have a next ex-date worth asking about
        try:
            nxt = (yf.Ticker(t).calendar or {}).get("Ex-Dividend Date")
        except Exception:
            continue
        if nxt is not None and pd.Timestamp(nxt) >= today:
            rows.append((tk[t], pd.Timestamp(nxt).strftime("%Y-%m-%d"), amount,
                         None, "expected", "yfinance"))
    log("  dividends US/EU: %d row(s), %d payer(s)" % (len(rows), len(last)))
    return rows


def store(rows, db_path=None):
    con = sqlite3.connect(db_path or DB_PATH)
    try:
        with con:
            con.execute(DDL)
            # a row already paid is never downgraded to an expectation
            con.executemany(
                "INSERT INTO dividends VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(asset, ex_date) DO UPDATE SET value=excluded.value, "
                "announced=COALESCE(excluded.announced, announced), source=excluded.source, "
                "kind=CASE WHEN kind='paid' THEN 'paid' ELSE excluded.kind END", rows)
    finally:
        con.close()
    return len(rows)


def update(ru_only=False, db_path=None, log=print):
    from config import FULL_ASSET_MAP, radar_category
    cats = {a: radar_category(a) for a in FULL_ASSET_MAP}
    rows = fetch_ru([a for a, c in cats.items() if c == "ru" and a != "IMOEX"], log=log)
    if not ru_only:
        rows += fetch_yf([a for a, c in cats.items() if c in ("us", "eu")], log=log)
    return store(rows, db_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ru-only", action="store_true")
    args = ap.parse_args(argv)
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    update(ru_only=args.ru_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
