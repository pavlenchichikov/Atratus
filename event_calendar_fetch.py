"""Event & Dividend Calendar Shield (Earnings, Ex-Dividend, Macro Rate/CPI Days).

Populates `event_calendar` in market.db with scheduled corporate and macro events:
- Official scheduled macro dates: FOMC, US CPI, US NFP, Bank of Russia (CBR) rate meetings.
- MOEX official dividend registry / ex-dividend dates via MOEX ISS (free JSON).
- Global equity earnings & ex-dividend dates via Yahoo Finance chart/calendar metadata.

All query helpers are strictly read-only (`ro=True` safe) and causal: they only inspect
scheduled dates relative to `as_of_date`, never future price outcomes.

    python event_calendar_fetch.py            # update macro + MOEX divs + equity events
    python event_calendar_fetch.py --macro    # macro schedule only (instant, offline)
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
TABLE = "event_calendar"

DDL = """
CREATE TABLE IF NOT EXISTS event_calendar (
    date TEXT NOT NULL,
    asset TEXT NOT NULL,
    event_type TEXT NOT NULL,
    detail TEXT,
    PRIMARY KEY (date, asset, event_type)
)
"""

# Scheduled official FOMC, US CPI, US NFP, and Bank of Russia (CBR) key-rate dates (2025-2027).
# Stored as (YYYY-MM-DD, scope, event_type, detail).
MACRO_SCHEDULE: tuple[tuple[str, str, str, str], ...] = (
    # FOMC rate decision days (US / FOREX / CRYPTO / INDICES / COMMOD)
    ("2025-01-29", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-03-19", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-05-07", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-06-18", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-07-30", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-09-17", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-10-29", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2025-12-10", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-01-28", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-03-18", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-04-29", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-06-17", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-07-29", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-09-16", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-10-28", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2026-12-09", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-01-27", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-03-17", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-04-28", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-06-09", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-07-28", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-09-15", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-10-27", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    ("2027-12-08", "GLOBAL", "FOMC", "Federal Reserve FOMC Rate Decision"),
    # US CPI release dates (2026-2027)
    ("2026-01-13", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-02-11", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-03-11", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-04-10", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-05-12", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-06-10", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-07-14", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-08-12", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-09-11", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-10-14", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-11-12", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2026-12-10", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2027-01-13", "GLOBAL", "CPI", "US CPI Inflation Release"),
    ("2027-02-10", "GLOBAL", "CPI", "US CPI Inflation Release"),
    # Bank of Russia (CBR) key rate meetings (RUS)
    ("2025-02-14", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-03-21", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-04-25", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-06-06", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-07-25", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-09-12", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-10-24", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2025-12-19", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-02-13", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-03-20", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-04-24", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-06-19", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-07-24", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-09-11", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-10-23", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2026-12-18", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2027-02-12", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
    ("2027-03-19", "RUS", "CBR_RATE", "Bank of Russia Key Rate Decision"),
)


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _fetch_moex_dividends(asset: str, secid: str) -> list[tuple[str, str, str, str]]:
    """Fetch scheduled & historical MOEX dividend registry dates from MOEX ISS."""
    import net

    url = f"https://iss.moex.com/iss/securities/{secid}/dividends.json?iss.meta=off"
    try:
        r = net.http_get(url, route="auto", retries=1, timeout=(5, 10))
        if getattr(r, "status_code", 0) != 200:
            return []
        body = r.json() or {}
        block = body.get("dividends") or {}
        cols = block.get("columns") or []
        data = block.get("data") or []
    except Exception:
        return []

    rows: list[tuple[str, str, str, str]] = []
    cutoff = (dt.date.today() - dt.timedelta(days=365)).isoformat()
    for item in data:
        d = dict(zip(cols, item, strict=False))
        reg = str(d.get("registryclosedate") or "")[:10]
        if not reg or reg < cutoff:
            continue
        val = d.get("value")
        cur = d.get("currencyid") or "RUB"
        detail = f"MOEX div {val} {cur}" if val is not None else "MOEX dividend"
        rows.append((reg, asset, "EX_DIV", detail))
    return rows


def _fetch_yahoo_events(asset: str, sym: str) -> list[tuple[str, str, str, str]]:
    """Fetch upcoming/recent ex-dividend and earnings dates from Yahoo Finance chart/quote API."""
    import net

    rows: list[tuple[str, str, str, str]] = []
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
        "?range=3mo&interval=1d&events=div%2Cearn"
    )
    try:
        r = net.http_get(url, route="auto", retries=1, timeout=(5, 10))
        if getattr(r, "status_code", 0) != 200:
            return []
        body = r.json() or {}
        res = ((body.get("chart") or {}).get("result") or [None])[0]
        if not res:
            return []
        events = res.get("events") or {}
        for ts_str, dv in (events.get("dividends") or {}).items():
            try:
                d_str = dt.datetime.fromtimestamp(int(dv.get("date", ts_str)), tz=dt.UTC).strftime("%Y-%m-%d")
                amt = dv.get("amount")
                rows.append((d_str, asset, "EX_DIV", f"Div {amt}" if amt is not None else "Ex-Dividend"))
            except Exception:
                continue
        for ts_str, ev in (events.get("earnings") or {}).items():
            try:
                d_str = dt.datetime.fromtimestamp(int(ev.get("date", ts_str)), tz=dt.UTC).strftime("%Y-%m-%d")
                rows.append((d_str, asset, "EARNINGS", "Quarterly Earnings"))
            except Exception:
                continue
    except Exception:
        return []
    return rows


def update(
    db_path: str | None = None,
    include_equities: bool = True,
    max_equities: int = 350,
    workers: int = 32,
    force: bool = False,
    min_refresh_hours: float = 20.0,
    log=print,
) -> int:
    """Populate `event_calendar` in market.db with macro + MOEX + equity event dates."""
    target_db = db_path or DB_PATH
    stamp_path = os.path.join(os.path.dirname(os.path.abspath(str(target_db))), "_event_calendar_stamp.json")
    if (
        include_equities
        and not force
        and "PYTEST_CURRENT_TEST" not in os.environ
        and os.path.exists(stamp_path)
    ):
        try:
            age_h = (dt.datetime.now().timestamp() - os.path.getmtime(stamp_path)) / 3600.0
            if age_h < float(min_refresh_hours):
                with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
                    if _table_exists(con, TABLE):
                        cnt = int(con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] or 0)
                        if cnt >= len(MACRO_SCHEDULE):
                            if log:
                                log(f"  Event calendar: fresh ({cnt} rows, {age_h:.1f}h old)")
                            return cnt
        except Exception:
            pass

    all_rows: list[tuple[str, str, str, str]] = list(MACRO_SCHEDULE)

    if include_equities:
        try:
            from config import FULL_ASSET_MAP, MOEX_ASSETS, radar_category
        except Exception:
            FULL_ASSET_MAP, MOEX_ASSETS = {}, {}
            radar_category = lambda _a: "other"

        moex_tasks = [(a, s) for a, s in FULL_ASSET_MAP.items() if a in MOEX_ASSETS]
        yf_tasks = [
            (a, s)
            for a, s in FULL_ASSET_MAP.items()
            if a not in MOEX_ASSETS
            and radar_category(a) in ("us", "eu")
            and not any(c in s for c in "=^")
        ][:max_equities]

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_moex_dividends, a, s) for a, s in moex_tasks]
            futs += [ex.submit(_fetch_yahoo_events, a, s) for a, s in yf_tasks]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if res:
                        all_rows.extend(res)
                except Exception:
                    continue

    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        con.executemany(
            f"INSERT OR REPLACE INTO {TABLE} (date, asset, event_type, detail) VALUES (?, ?, ?, ?)",
            all_rows,
        )
        con.commit()
    if include_equities and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            with open(stamp_path, "w", encoding="utf-8") as fh:
                fh.write(dt.datetime.now().isoformat(timespec="seconds"))
        except OSError:
            pass
    if log:
        log(f"  Event calendar: {len(all_rows)} rows stored in {TABLE}")
    return len(all_rows)


def load_event_map(
    as_of_date: str | dt.date | None = None,
    db_path: str | None = None,
    lookback_days: int = 12,
    lookahead_days: int = 7,
) -> dict[str, dict]:
    """Read-only lookup of nearby earnings, ex-dividend, and macro events per asset.

    Returns `{asset_or_scope: {"days_to_earnings": int|None, "days_since_earnings": int|None,
    "days_to_exdiv": int|None, "macro_events": list[str], "event_risk": "HIGH"|"MED"|"NONE",
    "pead_window": bool, "note": str}}`.
    """
    ref = (
        dt.date.fromisoformat(str(as_of_date)[:10])
        if as_of_date is not None
        else dt.date.today()
    )
    lo = (ref - dt.timedelta(days=lookback_days)).isoformat()
    hi = (ref + dt.timedelta(days=lookahead_days)).isoformat()

    rows: list[tuple[str, str, str, str]] = []
    target_db = db_path or DB_PATH
    try:
        with closing(sqlite3.connect(f"file:{target_db}?mode=ro", uri=True, timeout=10.0)) as con:
            if _table_exists(con, TABLE):
                rows = con.execute(
                    f"SELECT date, asset, event_type, detail FROM {TABLE} WHERE date BETWEEN ? AND ?",
                    (lo, hi),
                ).fetchall()
    except Exception:
        rows = []

    # Always include built-in macro schedule even if table has not been populated yet.
    seen = {(r[0], r[1], r[2]) for r in rows}
    for d_str, scope, etype, detail in MACRO_SCHEDULE:
        if lo <= d_str <= hi and (d_str, scope, etype) not in seen:
            rows.append((d_str, scope, etype, detail))

    by_key: dict[str, list[tuple[int, str, str]]] = {}
    for d_str, asset, etype, detail in rows:
        try:
            delta = (dt.date.fromisoformat(str(d_str)[:10]) - ref).days
        except ValueError:
            continue
        by_key.setdefault(str(asset).upper(), []).append((delta, str(etype), str(detail or "")))

    out: dict[str, dict] = {}
    for key, items in by_key.items():
        d_earn_up = min((d for d, t, _ in items if t == "EARNINGS" and d >= 0), default=None)
        d_earn_past = min((-d for d, t, _ in items if t == "EARNINGS" and -10 <= d < 0), default=None)
        d_exdiv_up = min((d for d, t, _ in items if t == "EX_DIV" and d >= 0), default=None)
        macros = [f"{t}({d:+d}d)" for d, t, _ in items if t in ("FOMC", "CPI", "NFP", "CBR_RATE") and 0 <= d <= 2]

        notes = []
        risk = "NONE"
        if d_earn_up is not None and d_earn_up <= 1:
            risk = "HIGH"
            notes.append(f"Earnings in {d_earn_up}d")
        elif d_earn_up is not None and d_earn_up <= 3:
            risk = "MED"
            notes.append(f"Earnings in {d_earn_up}d")
        if d_exdiv_up is not None and d_exdiv_up <= 2:
            risk = "HIGH" if d_exdiv_up <= 1 else max(risk, "MED")
            notes.append(f"Ex-Div in {d_exdiv_up}d")
        if macros:
            if risk == "NONE":
                risk = "MED"
            notes.extend(macros)
        pead = d_earn_past is not None and 1 <= d_earn_past <= 10
        if pead:
            notes.append(f"PEAD +{d_earn_past}d")

        out[key] = {
            "days_to_earnings": d_earn_up,
            "days_since_earnings": d_earn_past,
            "days_to_exdiv": d_exdiv_up,
            "macro_events": macros,
            "event_risk": risk,
            "pead_window": pead,
            "note": ", ".join(notes),
        }
    return out


def event_for_asset(asset: str, market: str | None, event_map: dict[str, dict]) -> dict:
    """Resolve combined asset + market + global event shield status."""
    a_info = event_map.get(str(asset).upper()) or {}
    m_info = (event_map.get(str(market).upper()) or {}) if market else {}
    g_info = event_map.get("GLOBAL") or {}

    risk_rank = {"NONE": 0, "MED": 1, "HIGH": 2}
    best_risk = "NONE"
    notes = []
    for info in (a_info, m_info, g_info):
        r = info.get("event_risk", "NONE")
        if risk_rank.get(r, 0) > risk_rank.get(best_risk, 0):
            best_risk = r
        if info.get("note"):
            notes.append(info["note"])
    return {
        "event_risk": best_risk,
        "pead_window": bool(a_info.get("pead_window", False)),
        "days_to_earnings": a_info.get("days_to_earnings"),
        "days_to_exdiv": a_info.get("days_to_exdiv"),
        "note": "; ".join(notes),
    }


def main():
    p = argparse.ArgumentParser(description="Update Event & Dividend Calendar Shield in market.db")
    p.add_argument("--macro", action="store_true", help="Store official macro schedule only (offline)")
    p.add_argument("--max-equities", type=int, default=350)
    args = p.parse_args()
    update(include_equities=not args.macro, max_equities=args.max_equities)


if __name__ == "__main__":
    main()
