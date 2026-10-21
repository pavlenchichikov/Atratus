"""Cheapness of Moscow names from Smart-Lab's annual IFRS pages, point in time.

Measured 2026-10-21, 165 names, 2022-04..2026-09: ranked inside the group each month,
the cheapest third beat the dearest by B/P +1.42% a month (t 2.90) and EBITDA/EV +1.46%
(t 3.05), positive in every year; E/P and dividend yield weaker, ROE and leverage
nothing. Blended with 12-1 momentum the top third earned +2.49% a month against +1.17%
for the whole group (t 3.22). The two are negatively correlated, so the blend is the
ranking used for RUS in core.rel_strength.

Smart-Lab's summary table (guru_report) is the current value only. The per-company
page carries five fiscal years plus the last twelve months, each with its report date,
so a report counts only once it was published. The capitalisation of a fiscal-year
column is at that year's end and of the LTM column is today's; either one gives the
share count, re-priced at every month end.
"""
import datetime as dt
import io
import re
import sqlite3
import time
from contextlib import closing

import pandas as pd

TABLE = "sl_annual"
URL = "https://smart-lab.ru/q/%s/f/y/"
REFRESH_DAYS = 25
ROWS = {"Дата отчета": "rdate", "Чистая прибыль, млрд руб": "np", "Капитализация, млрд руб": "cap",
        "P/BV": "pb", "P/B": "pb", "EV/EBITDA": "evebitda"}


def _num(x):
    s = str(x).replace("\xa0", "").replace(" ", "").replace("%", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse(html):
    """[{rdate, ltm, np, cap, pb, evebitda}] from one page; [] when it has no table."""
    if not html:
        return []
    try:
        t = max(pd.read_html(io.StringIO(html)), key=lambda x: x.shape[0])
    except Exception:             # no table, or lxml's syntax error on a stub page
        return []
    rows = {}
    for i in range(len(t)):
        k = ROWS.get(str(t.iloc[i, 0]).strip())
        if k and k not in rows:
            rows[k] = t.iloc[i, 3:].tolist()
    out = []
    for j, d in enumerate(rows.get("rdate", [])):
        if not isinstance(d, str) or not re.match(r"\d\d\.\d\d\.\d{4}$", d.strip()):
            continue
        rec = {"rdate": "%s-%s-%s" % (d[6:10], d[3:5], d[:2]), "ltm": int(j >= 6)}  # 5 years, gap, LTM
        for k in ("np", "cap", "pb", "evebitda"):
            rec[k] = _num(rows[k][j]) if k in rows and j < len(rows[k]) else None
        out.append(rec)
    return out


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (asset TEXT, rdate TEXT, ltm INTEGER, np REAL, "
                "cap REAL, pb REAL, evebitda REAL, fetched TEXT, PRIMARY KEY (asset, rdate, ltm))")


def fetch(con, assets, get=None, pause=1.0, log=print):
    """Refresh every asset whose page is older than REFRESH_DAYS. Returns pages stored.
    `get(url)` returns html or None; injectable so tests never reach the network."""
    _ensure(con)
    today = dt.date.today().isoformat()
    since = (dt.date.today() - dt.timedelta(days=REFRESH_DAYS)).isoformat()
    fresh = {a for (a,) in con.execute(f"SELECT DISTINCT asset FROM {TABLE} WHERE fetched >= ?", (since,))}
    todo = [a for a in assets if a not in fresh]
    if get is None:
        get = _get
        from guru_report import smartlab_ticker
    else:
        smartlab_ticker = None
    stored = 0
    for i, a in enumerate(todo, 1):
        ticker = (smartlab_ticker(a) if smartlab_ticker else None) or a
        recs = parse(get(URL % ticker) or "")
        if recs:
            con.execute(f"DELETE FROM {TABLE} WHERE asset = ? AND ltm = 1", (a,))  # LTM moves on
            con.executemany(f"INSERT OR REPLACE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?)",
                            [(a, r["rdate"], r["ltm"], r["np"], r["cap"], r["pb"], r["evebitda"], today)
                             for r in recs])
            con.commit()
            stored += 1
        if log and i % 25 == 0:
            log("    smart-lab pages %d/%d" % (i, len(todo)))
        if pause and get is _get:
            time.sleep(pause)
    return stored


def _get(url):
    import warnings

    import net
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = net.http_get(url, timeout=25)
        except Exception:
            return None
    if r is None or r.status_code != 200 or "P/E" not in r.text:
        return None
    r.encoding = "utf-8"
    return r.text


def scores(con, month, closes):
    """{asset: cheapness percentile 0..1 inside the given assets} as of the close of
    `month`. `closes` = {asset: month-close Series indexed by Period('M')}."""
    try:
        df = pd.read_sql(f"SELECT * FROM {TABLE}", con)
    except Exception:
        return {}
    end = month.end_time.date().isoformat()
    rows = []
    for a, part in df[df.rdate < end].groupby("asset"):
        c = closes.get(a)
        if c is None or month not in c.index:
            continue
        r = part.sort_values("rdate").iloc[-1]
        ref_m = pd.Period(r.fetched[:7], "M") if r.ltm else pd.Period("%d-12" % (int(r.rdate[:4]) - 1), "M")
        ref = c.get(ref_m) if ref_m <= c.index[-1] else c.iloc[-1]
        if not ref or not r.cap or pd.isna(r.cap):
            continue
        move = ref / c[month]                       # price then / price now
        rows.append({"asset": a,
                     "ep": r.np / (r.cap / move) if pd.notna(r.np) else None,
                     "bp": move / r.pb if r.pb and r.pb > 0 else None,
                     "ee": 1 / r.evebitda if r.evebitda and r.evebitda > 0 else None})
    if len(rows) < 6:
        return {}
    x = pd.DataFrame(rows).set_index("asset").astype(float)
    return x.rank(pct=True).fillna(0.5).mean(axis=1).rank(pct=True).to_dict()


if __name__ == "__main__":
    from core import rel_strength
    with closing(sqlite3.connect(rel_strength.DB_PATH)) as con:
        ru = [a for a, g in rel_strength.groups().items() if g == "RUS"]
        print("stored", fetch(con, ru))
