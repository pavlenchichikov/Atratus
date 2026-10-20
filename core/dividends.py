"""Dividend ex-dates in the radar (div_calendar.py fills the table).

Prices are not dividend-adjusted, so the ex-day closes down by about the
dividend. Measured 2026-10-20, side picked on the first half of the history and
checked on the second: the ex-day was down in 90% of RU cases at a yield >= 3%,
81% / 95% in the US at >= 1% / 2%, 89% / 94% in Europe; the live journal had
called those sessions right 28% of the time. RU only: the next 4 sessions were
down 58.9% against 51.5% (t 5.2); the US and Europe show no such tail.

  override()            the radar: SELL for the ex-day session, and no BUY on a
                        RU name for GTRADE_DIV_POST_DAYS sessions after a big one.
                        Written to the journal as the signal, with the reason, so
                        the record counts it; the model's own probability stays.

Not in the model: ex-date features and a label counting the dividend were A/B'd
2026-10-20 on 40 payers, both HOLD (+0.0035 p 0.26, +0.0026 p 0.32), and removed.
"""

import os
import re

import numpy as np
import pandas as pd

MAX_YIELD = 0.3       # above this the amount and the price disagree on units


def _env_f(name, default):
    try:
        return float((os.getenv(name) or "").strip())
    except ValueError:
        return default


def _rows(con_or_engine, asset):
    # inlined, not bound: the same text must run on a sqlite3 connection and on a
    # SQLAlchemy engine, whose placeholders differ; the key is letters and digits
    key = re.sub(r"[^A-Z0-9]", "", str(asset).upper())
    try:
        d = pd.read_sql("SELECT ex_date, value, announced FROM dividends "
                        "WHERE UPPER(REPLACE(REPLACE(asset, '-', ''), '.', '')) = '%s'" % key,
                        con_or_engine)
    except Exception:
        return pd.DataFrame(columns=["ex_date", "value", "announced"])
    d["ex_date"] = pd.to_datetime(d["ex_date"])
    d["announced"] = pd.to_datetime(d["announced"])
    return d.dropna(subset=["ex_date"]).sort_values("ex_date").reset_index(drop=True)


def override(asset, bar_date, price, sig, con, session=None):
    """(sig, reason) for the session after bar_date, or None to leave the call.

    session: the date the call is for; track_record.next_session when omitted."""
    if (os.getenv("GTRADE_DIV_EXDAY_SELL", "1") or "1").strip() in ("0", "false", "False"):
        return None
    if not price or price <= 0:
        return None
    if session is None:
        from core.track_record import next_session
        session = next_session(bar_date, asset)
    bar, ses = pd.Timestamp(bar_date), pd.Timestamp(session)
    d = _rows(con, asset)
    if d.empty:
        return None
    d["yld"] = d["value"] / price
    d = d[d["yld"] < MAX_YIELD]
    ex = d[(d["ex_date"] > bar) & (d["ex_date"] <= ses)]
    if not ex.empty and ex["yld"].iloc[0] >= _env_f("GTRADE_DIV_MIN_YIELD", 0.005):
        e = ex.iloc[0]
        return "SELL", "dividend: ex-day %s, gap about -%.1f%%" % (
            e["ex_date"].date(), 100 * e["yld"])
    from config import radar_category
    days = int(_env_f("GTRADE_DIV_POST_DAYS", 4))
    if sig == "BUY" and days > 0 and radar_category(asset) == "ru":
        past = d[(d["ex_date"] <= bar) & (d["yld"] >= _env_f("GTRADE_DIV_POST_MIN_YIELD", 0.03))]
        if not past.empty:
            e = past.iloc[-1]
            n = int(np.busday_count(e["ex_date"].date(), ses.date()))
            if 1 <= n <= days:
                return "WAIT", "dividend: session %d after the ex-day %s, BUY held" % (
                    n, e["ex_date"].date())
    return None
