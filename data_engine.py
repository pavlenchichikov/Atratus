import collections
import io
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GTRADE_NO_SWR", "1")

import pandas as pd
import requests
import urllib3
from sqlalchemy import create_engine, event, text

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- SETTINGS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path: sys.path.append(BASE_DIR)

import net
from core.logger import get_logger

logger = get_logger("data_engine")

try:
    from config import FULL_ASSET_MAP, MOEX_ASSETS, moex_iss_board
except ImportError:
    sys.exit(f"[ERR] config.py not found in {BASE_DIR}")

engine = create_engine(f'sqlite:///{os.path.join(BASE_DIR, "market.db")}', connect_args={'timeout': 30.0})
_db_lock = threading.Lock()


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_con, con_record):
    cursor = dbapi_con.cursor()
    try:
        cursor.execute("PRAGMA journal_mode = WAL")
        cursor.execute("PRAGMA synchronous = NORMAL")
        cursor.execute("PRAGMA cache_size = -64000")
        cursor.execute("PRAGMA temp_store = MEMORY")
    finally:
        cursor.close()  # serialize SQLite writes


def _env_int(name, default):
    """int from an environment variable, else default (empty/garbage also falls back to default)."""
    try:
        return int((os.getenv(name) or "").strip() or default)
    except ValueError:
        return default


# Everything is configurable via the environment, no hardcoded constants.
DAILY_WORKERS = _env_int("GTRADE_DAILY_WORKERS", 48)
WEEKLY_WORKERS = _env_int("GTRADE_WEEKLY_WORKERS", 48)
RETRY_SWEEPS = _env_int("GTRADE_RETRY_SWEEPS", 2)   # extra passes over assets with ERROR
MOEX_RETRIES = _env_int("GTRADE_MOEX_RETRIES", 5)   # attempts per request within a single pass

# How far back to fetch on a first/backfill pull. Default 15y (verified that the
# Yahoo chart endpoint returns clean daily over a 15y explicit window - the
# quarterly-degradation issue only affects range=max, not period1/period2).
HISTORY_DAYS = _env_int("GTRADE_HISTORY_DAYS", 15 * 365)
# Backfill mode: re-fetch the full HISTORY_DAYS window for every asset (last_date
# forced to None) so existing tables, which the incremental fetch only extends
# forward, get their missing OLDER bars. _save_df dedupes by date, so this only
# inserts bars not already stored. One-time: GTRADE_BACKFILL=1 python data_engine.py
BACKFILL = (os.getenv("GTRADE_BACKFILL") or "").strip() in ("1", "true", "True")
# MOEX history start used on a first/backfill pull (ISS returns only what exists,
# so requesting earlier than a ticker's listing is harmless).
MOEX_START_STR = (datetime.now() - timedelta(days=HISTORY_DAYS)).strftime('%Y-%m-%d')
# Which keys come from MOEX rather than Yahoo. The list lives in config beside
# the asset map: kept here as a second copy, a ticker added to the map and
# forgotten here was fetched from Yahoo, returned nothing and stayed stale.
MOEX_TARGETS = list(MOEX_ASSETS)

_LAST_DATE_CACHE = None


def _preload_last_dates(tables):
    """Read MAX(Date) for all requested tables in ONE raw sqlite3 connection."""
    import sqlite3
    out = {}
    try:
        con = sqlite3.connect(os.path.join(BASE_DIR, "market.db"), timeout=30.0)
        try:
            con.execute("PRAGMA cache_size = -64000")
            con.execute("PRAGMA temp_store = MEMORY")
            existing = {r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for t in tables:
                if t not in existing:
                    out[t] = None
                    continue
                row = con.execute(f'SELECT MAX(Date) FROM "{t}"').fetchone()
                out[t] = pd.to_datetime(row[0]) if row and row[0] else None
        finally:
            con.close()
    except Exception:
        return None
    return out


def get_last_date(table_name):
    """Find the date of the most recent bar in the database."""
    if _LAST_DATE_CACHE is not None and table_name in _LAST_DATE_CACHE:
        return _LAST_DATE_CACHE[table_name]
    try:
        with engine.connect() as conn:
            check = conn.execute(text(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table_name}'"))
            if not check.fetchone(): return None
            res = conn.execute(text(f'SELECT MAX(Date) FROM "{table_name}"'))
            last_date_str = res.fetchone()[0]
            if last_date_str:
                return pd.to_datetime(last_date_str)
    except Exception as e:
        print(f"SQL Error: {e}")
    return None


def _drop_existing_dates(df, table_name):
    """Remove dates from df that are already in the DB - guards against duplicates."""
    if df is None or df.empty:
        return df
    try:
        min_d = str(df.index.min())[:10]
        with engine.connect() as conn:
            check = conn.execute(text(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table_name}'"))
            if not check.fetchone():
                return df
            rows = conn.execute(
                text(f'SELECT Date FROM "{table_name}" WHERE Date >= :d'),
                {"d": min_d},
            ).fetchall()
            if not rows:
                return df
            existing_set = {str(r[0])[:10] for r in rows}
            mask = ~df.index.astype(str).str[:10].isin(existing_set)
            return df[mask]
    except Exception:
        return df

def _has_weekend_bars(table_name, last=60):
    """Whether the table's last `last` bars include a Saturday or Sunday:
    crypto, MOEX's weekend sessions, EGX30's Sunday. A table that cannot be
    read counts as trading weekends, which keeps the old, holding behaviour."""
    try:
        with engine.connect() as conn:
            dates = [r[0] for r in conn.execute(text(
                f'SELECT Date FROM "{table_name}" ORDER BY Date DESC LIMIT {int(last)}'))]
    except Exception:
        return True
    return not dates or any(pd.Timestamp(x).weekday() >= 5 for x in dates)


def _daily_table(name):
    """The daily table an asset key is stored in."""
    return name.lower().replace("^", "").replace(".", "").replace("-", "")


# A bar is stored only once its session has closed. The fetchers used to store
# the bar of a session in progress and then resume from the NEXT day, so the
# snapshot was never replaced: measured 2026-09-11 against a fresh fetch,
# stored closes were off by more than 0.1% on 38 of 60 recent days for SBER,
# 43 of 59 for BTC, 40 of 52 for GOLD, in every month of daily runs since March
# 2026 and in none of the bulk-fetched months before it.
def _drop_unfinished_session(df, meta, now_ts):
    """Drop Yahoo daily bars that belong to the trading period still running.

    Yahoo says when the current regular session starts and ends; any bar
    stamped at or after that start, while it has not ended, is still being
    written. Without the metadata nothing is dropped.
    """
    reg = ((meta or {}).get("currentTradingPeriod") or {}).get("regular") or {}
    start, end = reg.get("start"), reg.get("end")
    if start is None or end is None:
        return df
    if now_ts < end:
        return df[df["Date"] < pd.Timestamp(datetime.fromtimestamp(start))]
    # The session named by the metadata has ENDED, and that used to mean "keep
    # everything". It does not: between one close and the next open Yahoo also
    # lists a row for the day that has not begun, carrying the previous close or
    # a pre-market print. Stored, it becomes the newest row, and the incremental
    # filter then only asks for dates AFTER it - so the real bar for the day in
    # between is never fetched again.
    #
    # Measured 2026-09-19: NASDAQ and NASDAQ100 have 09-16 and 09-18 and no
    # 09-17, both written by a 08:33 MSK run, hours before the US open. A hole
    # a daily fetch cannot heal is worse than a missing row.
    #
    # By DATE, not by time: asked from a Saturday on, Yahoo returned Monday's
    # finished DAX bar as one row stamped 19:00, after the 18:30 session end
    # (the closing auction), and a cut at the end time dropped it - 179
    # European tables stopped at 2026-09-25. The next day's row is still out.
    end_day = pd.Timestamp(datetime.fromtimestamp(end)).normalize()
    return df[df["Date"].dt.normalize() <= end_day]


# Bars Yahoo lists with empty fields. 2026-09-26 06:31: the 09-25 bar came back
# with close = None for SAP and every field None for BTC, 185 tables in all,
# and dropna() threw them away without a word - the run said "+1 bars" and
# "0 errors" while Friday was missing. On 09-22 the same vendor day left holes
# a daily run can never fill, because it only asks for dates after the newest
# stored bar.
VENDOR_GAPS = {}                 # asset -> [dates], printed by main()
# asset -> [(date, ratio)] of splits Yahoo reported in the bars this run fetched: the history
# already stored is in the old units until repair_splits rescales it (see main)
SPLITS_SEEN = {}
_VENDOR_GAPS_LOCK = threading.Lock()
# How recent an empty bar must be for the table to be HELD before it. Older
# ones are Yahoo's history, not a bar it is still writing: holding there would
# freeze the table for good, so those are stored past and reported.
VENDOR_GAP_HOLD_DAYS = _env_int("GTRADE_VENDOR_GAP_HOLD_DAYS", 7)


def _hold_at_vendor_gap(df, now, trades_weekends=lambda: True):
    """(bars to store, dates Yahoo left empty) for one asset's new bars.

    A recent empty bar stops the table BEFORE it, so the newest stored row stays
    in front of the hole and the next plain run asks for that date again. What
    is stored is otherwise exactly what dropna() used to keep.

    An empty Saturday or Sunday on a table that has no weekend sessions is not
    a hole: it is a row Yahoo lists and will never fill. 2026-10-03: DXY and
    COTTON sat at 09-25 for a week behind an empty 09-27 while Yahoo had every
    weekday since. `trades_weekends` is asked only when such a row turns up."""
    empty = df[["Open", "Close", "High", "Low", "Volume"]].isna().any(axis=1)
    gaps = list(df.loc[empty, "Date"])
    if any(d.weekday() >= 5 for d in gaps) and not trades_weekends():
        gaps = [d for d in gaps if d.weekday() < 5]
    recent = [d for d in gaps if (now - d).days <= VENDOR_GAP_HOLD_DAYS]
    if recent:
        df = df[df["Date"] < min(recent)]
    return df.dropna(), gaps


def vendor_gap_report(gaps, now, show=12):
    """Console lines for VENDOR_GAPS: which dates, which assets, what to do.
    Empty when Yahoo left nothing empty."""
    if not gaps:
        return []
    by_date = {}
    for asset, dates in gaps.items():
        for d in dates:
            by_date.setdefault(pd.Timestamp(d).date(), set()).add(asset)
    held = {a for a, ds in gaps.items()
            if any((now - pd.Timestamp(d)).days <= VENDOR_GAP_HOLD_DAYS for d in ds)}
    lines = ["  Yahoo listed empty bars for %d asset(s), not stored:" % len(gaps)]
    for day in sorted(by_date, reverse=True)[:5]:
        names = sorted(by_date[day])
        more = " +%d more" % (len(names) - show) if len(names) > show else ""
        lines.append("    %s  %4d  %s%s" % (day, len(names), ", ".join(names[:show]), more))
    if len(by_date) > 5:
        lines.append("    ... and %d older date(s)" % (len(by_date) - 5))
    if held:
        lines.append("  %d held BEFORE the gap: run data_engine again later, it asks "
                     "for these dates again on its own." % len(held))
    stored_past = set(gaps) - held
    if stored_past:
        lines.append("  %d stored past an older gap (over %d days, the table cannot "
                     "wait for it): once Yahoo fills it, heal with "
                     "GTRADE_BACKFILL=1 GTRADE_HISTORY_DAYS=<days back>."
                     % (len(stored_past), VENDOR_GAP_HOLD_DAYS))
    return lines


def behind_report(last_by_asset, show=12):
    """Console lines naming the assets whose newest bar is older than the date
    most assets end on. Checked in the database AFTER the fetch, because the
    vendor does not always show the empty bar: for SAP on 2026-09-26 Yahoo's
    narrow incremental window returned one live snapshot row instead of the
    empty 09-25, so the run said "No new data" and nothing else."""
    days = {a: pd.Timestamp(d).date() for a, d in last_by_asset.items() if d is not None}
    if not days:
        return []
    common = collections.Counter(days.values()).most_common(1)[0][0]
    behind = {}
    for a, d in days.items():
        if d < common:
            behind.setdefault(d, []).append(a)
    if not behind:
        return []
    n = sum(len(v) for v in behind.values())
    lines = ["  Most assets end at %s; %d end earlier:" % (common, n)]
    for day in sorted(behind, reverse=True):
        names = sorted(behind[day])
        more = " +%d more" % (len(names) - show) if len(names) > show else ""
        lines.append("    %s  %4d  %s%s" % (day, len(names), ", ".join(names[:show]), more))
    lines.append("  A market holiday, or a bar the vendor has not filled yet: run "
                 "data_engine again later and the filled ones arrive on their own.")
    return lines


def _fx_real_close(df, meta):
    """Yahoo `=X` daily bars carry the day's OPEN as close (see
    repair_fx_close.py: same-bar AUC 0.87-0.90 on the direction label). The
    day's close is the next bar's open, so a bar is stored only once the next
    one exists. Yahoo's live snapshot row - stamped at the last tick, a Saturday
    00:29 or a Friday 23:59 that would replace the real Friday - is not a
    daily bar and goes first."""
    snap = (meta or {}).get("regularMarketTime")
    if snap is not None:
        df = df[df["Date"] != pd.Timestamp(datetime.fromtimestamp(snap))]
    df = df[df["Date"].dt.dayofweek < 5].sort_values("Date").reset_index(drop=True)
    df["Close"] = df["Open"].shift(-1)
    df = df.iloc[:-1].copy()
    df["High"] = df[["High", "Close"]].max(axis=1, skipna=False)
    df["Low"] = df[["Low", "Close"]].min(axis=1, skipna=False)
    return df


def _moex_today():
    """The Moscow calendar date. A MOEX candle for this date is still being
    written until the evening session closes."""
    return datetime.now(ZoneInfo("Europe/Moscow")).date()


def _weekly_from_daily(table, stamps):
    """Weekly bars built from our own daily rows, for weeks the vendor returned
    empty. Yahoo serves TON's weeks after 2026-06-15 with every field null while
    its daily series is intact; dropping them froze TON's weekly table."""
    try:
        daily = pd.read_sql(f'SELECT Date, open, high, low, close, volume FROM "{table}"',
                            engine, parse_dates=["Date"])
    except Exception:
        return pd.DataFrame(columns=["Date", "Open", "Close", "High", "Low", "Volume"])
    rows = []
    for stamp in stamps:
        start = pd.Timestamp(stamp).normalize()
        wk = daily[(daily["Date"] >= start) & (daily["Date"] < start + pd.Timedelta(days=7))]
        wk = wk.sort_values("Date")
        if wk.empty:
            continue
        rows.append({"Date": stamp, "Open": wk["open"].iloc[0], "Close": wk["close"].iloc[-1],
                     "High": wk["high"].max(), "Low": wk["low"].min(),
                     "Volume": wk["volume"].sum()})
    return pd.DataFrame(rows, columns=["Date", "Open", "Close", "High", "Low", "Volume"])


def _yahoo_chart_ok(r) -> bool:
    """True only for a valid Yahoo response. A 200 with error/no result means the
    route landed on the wrong endpoint, so net.http_get tries another one. An empty
    response still has a 'result' key."""
    if r.status_code != 200:
        return False
    try:
        chart = r.json().get('chart', {})
    except Exception:
        return False
    return not chart.get('error') and bool(chart.get('result'))


# Recycled Yahoo tickers whose earlier history belongs to a different security.
# GRAM-USD carries Toncoin from 2026-06-12 onward; bars before that are an old
# unrelated token (~$0.001) and must never enter the table on a backfill.
SYMBOL_MIN_DATE = {
    "GRAM-USD": pd.Timestamp("2026-06-12"),
}


def fetch_yahoo_smart(symbol, last_date):
    y_sym = FULL_ASSET_MAP.get(symbol, symbol)
    if symbol in ['SOL', 'BNB', 'DOGE', 'XRP', 'TON', 'BTC', 'ETH'] and '-USD' not in y_sym:
        y_sym = f"{symbol}-USD"

    now_ts = int(datetime.now().timestamp())
    _orig_last_date = last_date
    min_dt = SYMBOL_MIN_DATE.get(y_sym)

    if last_date is not None:
        next_open = int(last_date.timestamp()) + 86400
        if next_open >= now_ts:
            print(f"   - [YAHOO] {y_sym:<12} [OK] (UP_TO_DATE)")
            return None
        # Back off an hour from that boundary. Measured 2026-09-18 against the
        # live vendor: period1 landing EXACTLY on a daily bar's open returns no
        # completed bar at all, only a single in-progress row stamped with the
        # request time, which the unfinished-session rule then drops - so the
        # run reports "up to date" and the table never advances. One second
        # earlier returns every bar.
        #
        #   period1 = 09-17 00:00 UTC (the bar's own open) -> ['09-18 08:40']
        #   period1 = one second before                    -> ['09-16', '09-17', '09-18']
        #
        # It bites assets whose bars open at 00:00 UTC, which is every crypto:
        # BTC, ETH, SOL, XRP and DOGE all froze at 2026-09-16 while equities,
        # whose bars open mid-session, kept updating. The extra hour can only
        # re-request a bar already stored, and the incremental filter below
        # drops it.
        start_ts = next_open - 3600
    else:
        # Start from HISTORY_DAYS ago using an explicit period1/period2 window.
        # range=max with interval=1d returns quarterly data for long histories;
        # an explicit window does not, so this stays clean daily even at 15y.
        start_ts = now_ts - HISTORY_DAYS * 86400
    if min_dt is not None:
        start_ts = max(start_ts, int(min_dt.timestamp()))

    base_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{y_sym}?interval=1d"
    end_ts = max(now_ts - 300, start_ts + 1)
    # events=split: Yahoo rewrites the past of a split stock, ours stays in the old units
    url = f"{base_url}&period1={start_ts}&period2={end_ts}&events=split"

    print(f"   - [YAHOO] {y_sym:<12}", end=" ", flush=True)

    def _parse_response(r, route_label):
        if r.status_code != 200:
            snippet = (r.text or '')[:180].replace('\n', ' ')
            msg = f"HTTP {r.status_code} | route={route_label} | body={snippet}"
            return None, msg

        payload = r.json()
        chart = payload.get('chart', {})
        err = chart.get('error')
        if err:
            return None, f"Yahoo chart error | route={route_label}: {err}"

        result = chart.get('result') or []
        if not result:
            return None, f"empty result | route={route_label}"

        res = result[0]
        if _orig_last_date is not None:
            # a split after the last stored bar: what is stored is in the old units
            new = [(datetime.fromtimestamp(int(e["date"])).strftime("%Y-%m-%d"),
                    float(e["numerator"]) / float(e["denominator"]))
                   for e in ((res.get('events') or {}).get('splits') or {}).values()
                   if e.get("denominator") and int(e["date"]) > _orig_last_date.timestamp()]
            if new:
                with _VENDOR_GAPS_LOCK:
                    SPLITS_SEEN[symbol] = new
        if 'timestamp' not in res:
            return "UP_TO_DATE", None

        q = res['indicators']['quote'][0]
        df = pd.DataFrame({
            'Date': [datetime.fromtimestamp(ts) for ts in res['timestamp']],
            'Open': q['open'], 'Close': q['close'], 'High': q['high'], 'Low': q['low'], 'Volume': q['volume']
        })

        df['Date'] = pd.to_datetime(df['Date'])
        # Before the session filter: the bar still running is what supplies the
        # previous bar's close.
        if y_sym.endswith("=X"):
            df = _fx_real_close(df, res.get('meta'))
        df = _drop_unfinished_session(df, res.get('meta'), now_ts)
        if min_dt is not None:
            df = df[df['Date'].dt.normalize() >= min_dt]
        if _orig_last_date is not None:
            df = df[df['Date'] > _orig_last_date]
        # After the session and date filters, so a bar still being written or
        # one already stored is never reported as missing.
        df, gaps = _hold_at_vendor_gap(df, datetime.fromtimestamp(now_ts),
                                       lambda: _has_weekend_bars(_daily_table(symbol)))
        if gaps:
            with _VENDOR_GAPS_LOCK:
                VENDOR_GAPS[symbol] = gaps

        if df.empty:
            return "NO_NEW", None

        return df.set_index('Date'), None

    # net.http_get picks the working route itself (direct/SOCKS5) and does a
    # failover on a network error or when validate rejects a 200 with an empty
    # or error body from Yahoo.
    try:
        r = net.http_get(url, route="auto", validate=_yahoo_chart_ok)
    except requests.exceptions.RequestException as exc:
        logger.error(f"{y_sym} yahoo fail: {exc}")
        print(f"[ERR] (RequestException: {exc})")
        return None

    parsed, err = _parse_response(r, "auto")
    if err is not None:
        logger.error(f"{y_sym} yahoo fail: {err}")
        print(f"[ERR] ({err})")
        return None
    if isinstance(parsed, str) and parsed == "UP_TO_DATE":
        print("[OK] (Up to date)")
        return None
    if isinstance(parsed, str) and parsed == "NO_NEW":
        print("[OK] (No new data)")
        return None
    print(f"[OK] (+{len(parsed)} new bars)")
    return parsed

def fetch_moex_smart(symbol, last_date):
    clean = symbol.split('.')[0]
    print(f"   - [MOEX] {clean:<12}", end=" ", flush=True)

    # Already up to date: the next bar would start in the future, MOEX would return
    # nothing. Skip the request (same as Yahoo's start_ts >= now check) to avoid
    # hammering the unstable direct route and piling up transient timeouts in the log.
    if last_date is not None and last_date.date() >= datetime.now().date():
        print("[OK] (Up to date)")
        return None

    # MOEX lets us specify a start date as 'YYYY-MM-DD'
    start_str = (last_date + timedelta(days=1)).strftime('%Y-%m-%d') if last_date else MOEX_START_STR

    all_data = []
    net_failed = False  # distinguish "connection died" from "no new data"
    # Download full multi-year MOEX history in 500-bar pages
    for offset in range(0, 10000, 500):
        eng, mkt, brd = moex_iss_board(clean)
        url = (
            f"https://iss.moex.com/iss/engines/{eng}/markets/{mkt}/boards/{brd}/"
            f"securities/{clean}/candles.json?interval=24&from={start_str}&start={offset}"
        )

        try:
            r = net.http_get(url, route="auto", retries=MOEX_RETRIES)
            data = r.json()['candles']['data']
            if not data: break
            all_data.extend(data)
            cols = r.json()['candles']['columns']
            if len(data) < 500: break # End of data
        except Exception as exc:
            # A failure on the FIRST page means we never reached MOEX - this is
            # an error, NOT "up to date". MOEX needs a Russian IP; a foreign VPN
            # exit gets connection-reset. Report it instead of masking.
            if offset == 0:
                net_failed = True
                logger.warning("MOEX fetch failed for %s: %s", clean, exc)
            break

    if not all_data:
        if net_failed:
            print("[ERR] (MOEX unreachable - need RU IP / direct route)")
            return None
        print("[OK] (Up to date)"); return None

    df = pd.DataFrame(all_data, columns=cols).rename(columns={'begin': 'Date', 'open': 'Open', 'close': 'Close', 'high': 'High', 'low': 'Low', 'volume': 'Volume'})
    df['Date'] = pd.to_datetime(df['Date'])
    # Today's candle is still being written: see _drop_unfinished_session.
    df = df[df['Date'].dt.date < _moex_today()]

    if last_date:
        df = df[df['Date'] > last_date]

    if df.empty:
        print("[OK] (No new data)"); return None

    print(f"[OK] (+{len(df)} new bars)")
    return df.set_index('Date')

# Assets Yahoo quotes too coarsely to use. It rounds these to 1e-6 and 1e-8, so
# measured 2026-09-24 over 120 days 90% of PEPE's closes and 81% of SHIB's
# repeated the previous one, a move of one rounding step read as -20% on the
# radar, and return correlation with Binance was 0.67 and 0.58 (every other
# coin 0.998+). Binance quotes them to 8 significant digits. Only these two: on
# the other coins Binance matches Yahoo to 0.1% but has shorter history and a
# single-venue volume 8-25x smaller, which would shift every volume feature.
BINANCE_ASSETS = {"PEPE": "PEPEUSDT", "SHIB": "SHIBUSDT"}
BINANCE_URL = "https://api.binance.com/api/v3/klines"
# Binance's public market-data domain: the same klines, and it answers from
# regions where api.binance.com returns 451 "restricted location".
BINANCE_MIRROR_URL = "https://data-api.binance.vision/api/v3/klines"


def _binance_frame(klines, now_ms):
    """Binance klines -> the OHLCV frame _save_df takes, finished candles only.

    A candle whose close time is still ahead is the session in progress, the
    defect _drop_unfinished_session exists for on the Yahoo side. Volume is the
    QUOTE volume (USDT), because Yahoo's crypto volume is in dollars too."""
    rows = [k for k in klines if int(k[6]) < now_ms]
    df = pd.DataFrame({
        "Date": pd.to_datetime([int(k[0]) for k in rows], unit="ms"),
        "Open": [float(k[1]) for k in rows], "High": [float(k[2]) for k in rows],
        "Low": [float(k[3]) for k in rows], "Close": [float(k[4]) for k in rows],
        "Volume": [float(k[7]) for k in rows],
    })
    return df.set_index("Date")


def _binance_klines(url, pair, interval, start):
    """Every kline from `start` on, 1000 per page; raises on a non-list reply."""
    klines = []
    while True:
        r = net.http_get(f"{url}?symbol={pair}&interval={interval}"
                         f"&startTime={start}&limit=1000", route="auto")
        batch = r.json()
        if not isinstance(batch, list):
            raise TypeError(str(batch)[:120])
        klines.extend(batch)
        if len(batch) < 1000:
            return klines
        start = int(batch[-1][0]) + 1


def fetch_binance(symbol, last_date, interval="1d"):
    """Daily ("1d") or weekly ("1w") bars for a BINANCE_ASSETS key."""
    pair = BINANCE_ASSETS[symbol]
    print(f"   - [BINANCE] {pair:<12}", end=" ", flush=True)
    now_ms = int(time.time() * 1000)
    start = (int(pd.Timestamp(last_date).timestamp() * 1000) + 1 if last_date is not None
             else now_ms - HISTORY_DAYS * 86400 * 1000)
    klines, errors = None, []
    for url in (BINANCE_URL, BINANCE_MIRROR_URL):
        try:
            klines = _binance_klines(url, pair, interval, start)
            break
        except Exception as exc:
            errors.append("%s: %s" % (url.split("/")[2], exc))
    if klines is None:
        logger.warning("Binance fetch error for %s: %s", pair, " | ".join(errors))
        print("[ERR] (Binance)")
        return None
    df = _binance_frame(klines, now_ms)
    if last_date is not None:
        df = df[df.index > pd.Timestamp(last_date)]
    if df.empty:
        print("[OK] (UP_TO_DATE)")
        return None
    print(f"[OK] (+{len(df)} bars)")
    return df


def fetch_moex_weekly(symbol, last_date):
    """Fetch weekly (interval=7) OHLCV bars from MOEX ISS API."""
    clean = symbol.split('.')[0]
    print(f"   - [WEEKLY RU] {clean:<12}", end=" ", flush=True)

    # A completed weekly bar is >=7 days old (stamped at week start), so if
    # last_date is within 13 days of now, no newer completed week can exist yet.
    if not BACKFILL and last_date is not None:
        cutoff_day = (pd.Timestamp(datetime.now()) - pd.Timedelta(days=13)).normalize()
        if pd.Timestamp(last_date).normalize() >= cutoff_day:
            print("[OK] (Up to date)")
            return None

    start_str = (last_date + timedelta(days=1)).strftime('%Y-%m-%d') if last_date else MOEX_START_STR

    all_data = []
    cols = None
    for offset in range(0, 10000, 500):
        eng, mkt, brd = moex_iss_board(clean)
        url = (
            f"https://iss.moex.com/iss/engines/{eng}/markets/{mkt}/boards/{brd}/"
            f"securities/{clean}/candles.json?interval=7&from={start_str}&start={offset}"
        )
        try:
            r = net.http_get(url, route="auto", retries=MOEX_RETRIES)
            payload = r.json()['candles']
            data = payload['data']
            if not data:
                break
            cols = payload['columns']
            all_data.extend(data)
            if len(data) < 500:
                break
        except Exception:
            break

    if not all_data:
        print("[OK] (Up to date)")
        return None

    df = pd.DataFrame(all_data, columns=cols).rename(columns={
        'begin': 'Date', 'open': 'Open', 'close': 'Close',
        'high': 'High', 'low': 'Low', 'volume': 'Volume',
    })
    df['Date'] = pd.to_datetime(df['Date'])

    # Same rule as the Yahoo weekly fetch, and it belongs here too: ISS also
    # serves the week IN PROGRESS, so a daily update stored a bar whose close
    # was that day rather than the week's. Measured 2026-09-09, after the Yahoo
    # side was fixed, exactly 181 tables still carried one - the 181 MOEX names,
    # which is how this second copy of the defect announced itself.
    #
    # A bar stamped at the start of week W is complete once seven days have
    # passed. Age, not the gap to the previous bar: legitimate holes of 8, 14
    # and 35 days exist all over the history.
    df = df[df['Date'] <= pd.Timestamp(datetime.now()) - pd.Timedelta(days=7)]

    if last_date:
        df = df[df['Date'] > last_date]

    if df.empty:
        print("[OK] (No new data)")
        return None

    print(f"[OK] (+{len(df)} weekly bars)")
    return df.set_index('Date')


def fetch_yahoo_weekly(symbol, last_date):
    """Fetch weekly (1wk) OHLCV bars from Yahoo Finance for multi-timeframe analysis."""
    y_sym = FULL_ASSET_MAP.get(symbol, symbol)
    if symbol in ['SOL', 'BNB', 'DOGE', 'XRP', 'TON', 'BTC', 'ETH'] and '-USD' not in y_sym:
        y_sym = f"{symbol}-USD"

    now_ts = int(datetime.now().timestamp())
    _orig_last_date = last_date  # saved for filtering
    min_dt = SYMBOL_MIN_DATE.get(y_sym)

    if not BACKFILL and last_date is not None:
        cutoff_day = (pd.Timestamp(datetime.fromtimestamp(now_ts)) - pd.Timedelta(days=13)).normalize()
        if pd.Timestamp(last_date).normalize() >= cutoff_day:
            print(f"   - [WEEKLY] {y_sym:<12} [OK] (UP_TO_DATE)")
            return None
        start_ts = int((pd.Timestamp(last_date) - pd.Timedelta(days=14)).timestamp())
    else:
        start_ts = now_ts - HISTORY_DAYS * 86400
    if min_dt is not None:
        start_ts = max(start_ts, int(min_dt.timestamp()))

    base_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{y_sym}?interval=1wk"
    url = f"{base_url}&period1={start_ts}&period2={now_ts}"

    print(f"   - [WEEKLY] {y_sym:<12}", end=" ", flush=True)

    try:
        r = net.http_get(url, route="auto", validate=_yahoo_chart_ok)
    except requests.exceptions.RequestException as exc:
        logger.warning("Weekly fetch error for %s: %s", y_sym, exc)
        print("[ERR] (failed all routes)")
        return None

    chart = r.json().get('chart', {})
    res = chart['result'][0]
    if 'timestamp' not in res:
        print("[OK] (UP_TO_DATE)")
        return None
    q = res['indicators']['quote'][0]
    raw = pd.DataFrame({
        'Date':   [datetime.fromtimestamp(ts) for ts in res['timestamp']],
        'Open':   q['open'], 'Close': q['close'],
        'High':   q['high'], 'Low':   q['low'],
        'Volume': q['volume'],
    })
    empty = raw['Close'].isna()
    df = raw[~empty].dropna()
    if empty.any():
        rebuilt = _weekly_from_daily(_daily_table(symbol), raw.loc[empty, 'Date'])
        if not rebuilt.empty:
            df = pd.concat([df, rebuilt])
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    # DROP EVERY WEEK THAT HAS NOT FINISHED. Measured 2026-09-08: interval=1wk
    # appends a bar for the week in progress, stamped with the day of the
    # request rather than the week's start, at every window length:
    #
    #     20-day window -> Mon 08-17, Mon 08-24, Mon 08-31, Mon 09-07, Tue 09-08
    #
    # A daily update wrote one such row per day, and 665 of the 850 weekly
    # tables filled with daily-spaced rows dated after 2026-03-04.
    #
    # The rule is AGE, not the gap between the last two stamps and not the
    # weekday. A gap rule was tried first and is wrong twice over: the bar above
    # sits 8 days after its predecessor and slips through, while legitimate
    # holes of 8, 14 and 35 days exist all over the history (969 rows before
    # 2026 alone). And when the fetch happens to run ON the grid weekday, the
    # partial bar carries a perfectly ordinary stamp - it would be stored with
    # one day's data as the week's close, and never overwritten afterwards,
    # because the incremental filter only takes dates AFTER the newest row.
    #
    # A bar stamped at the start of week W is complete once seven days have
    # passed. Anything younger is still being written.
    cutoff = pd.Timestamp(datetime.fromtimestamp(now_ts)) - pd.Timedelta(days=7)
    df = df[df['Date'] <= cutoff]
    if min_dt is not None:
        df = df[df['Date'].dt.normalize() >= min_dt]
    if df.empty:
        print("[OK] (no completed week yet)")
        return None
    if _orig_last_date is not None:
        # By date: the stored row is a bare date, the vendor stamp carries a
        # time of day, and 03:00 compared raw is "later" than the row it is.
        df = df[df['Date'].dt.normalize() > pd.Timestamp(_orig_last_date).normalize()]
    if df.empty:
        print("[OK] (No new data)")
        return None
    print(f"[OK] (+{len(df)} weekly bars)")
    return df.set_index('Date')


def scrub_ohlc(df, hold_after=None):
    """Repair or drop bars whose prices are not positive, before they are stored.

    A provider that returns a zero is not reporting a price of nothing, it is
    failing to report. Stored as-is, a bar with high = low = 0 gives a true
    range the size of the whole price and an ATR spike to match, and a trade
    priced off it returns inf - which is how the trade-levels gate came to
    report `mean_d nan` over 316 assets on 2026-08-22 because ONE bar of AZN
    read zero.

    Two treatments, because dropping every bad bar would also throw away real
    trading days: when the close is good but open/high/low are not, fill them
    from what IS known (a bar with only a close has no intraday range,
    and inventing one would be worse than recording none); when the close
    itself is not positive there is no price at all, so the bar goes. A gap is
    honest, a zero is not.

    `hold_after` (a 'YYYY-MM-DD' date) turns the repair off for bars on or
    after it: those are left out, so the next run asks for them again. A fresh
    bar with zeros is usually one the vendor has not filled yet (London,
    2026-09-30 and 10-01, filled a day later), and repaired and stored it stays
    flat for good, because a stored date is never fetched again.

    Returns (clean_df, n_repaired, n_dropped).
    """
    cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    if "close" not in cols or df.empty:
        return df, 0, 0
    df = df.copy()
    price = df[cols].apply(pd.to_numeric, errors="coerce")
    bad = (price <= 0).any(axis=1) | price.isna().any(axis=1)
    if not bad.any():
        return df, 0, 0

    no_price = bad & (~(price["close"] > 0))
    if hold_after is not None:
        recent = pd.Series([str(i)[:10] >= hold_after for i in df.index], index=df.index)
        no_price = no_price | (bad & recent)
    fixable = bad & ~no_price

    if fixable.any():
        close = price.loc[fixable, "close"]
        for c in ("open", "high", "low"):
            if c in cols:
                col = price.loc[fixable, c]
                df.loc[fixable, c] = col.where(col > 0, close)
        # keep the bar internally consistent: the high is the top of what
        # happened that day, the low the bottom.
        known = df.loc[fixable, [c for c in ("open", "high", "low", "close")
                                 if c in cols]].apply(pd.to_numeric, errors="coerce")
        if "high" in cols:
            df.loc[fixable, "high"] = known.max(axis=1)
        if "low" in cols:
            df.loc[fixable, "low"] = known.min(axis=1)

    return df[~no_price], int(fixable.sum()), int(no_price.sum())


def _save_df(df, table_name):
    """Normalize and append DataFrame to SQLite."""
    df.columns = [c.lower() for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex) and 'date' in df.columns:
        df = df.set_index('date')
    df.index = pd.to_datetime(df.index).normalize()
    df.index = df.index.strftime('%Y-%m-%d')
    df = df[~df.index.duplicated(keep='last')]
    hold = (datetime.now() - timedelta(days=VENDOR_GAP_HOLD_DAYS)).strftime("%Y-%m-%d")
    df, _fixed, _dropped = scrub_ohlc(df, hold_after=hold)
    if _fixed or _dropped:
        # Never silent: a repaired bar is a provider fault worth seeing, and a
        # dropped one is a gap somebody may have to explain later.
        print("   - [CLEAN] %s: %d bar(s) repaired, %d dropped (non-positive "
              "prices)" % (table_name, _fixed, _dropped))
        logger.warning("%s: %d bar(s) repaired, %d dropped (non-positive prices)",
                       table_name, _fixed, _dropped)
    df = _drop_existing_dates(df, table_name)
    if not df.empty:
        df.to_sql(table_name, engine, if_exists='append', index=True)
    return len(df)


def heal_splits(seen, apply=None, active=None):
    """Lines for the SPLITS block: rescale the stored history of every asset Yahoo reported
    a split for, once its own history confirms the ratio (repair_splits). Not while a
    training run reads the bars: then it says how to do it afterwards."""
    active = _training_looks_active()[0] if active is None else active
    lines = []
    for asset, events in sorted(seen.items()):
        what = ", ".join("%s %g:1" % (d, r) for d, r in events)
        if active:
            lines.append("  %-12s split %s - training is running: afterwards run "
                         "python repair_splits.py --assets %s --apply" % (asset, what, asset))
            continue
        try:
            import repair_splits
            plans = repair_splits.scan([asset], MARKET_DB)
            done = []
            for cutoff, ratio in plans.get(asset, []):
                (apply or repair_splits.apply_split)(asset, cutoff, ratio)
                done.append("bars up to %s / %g" % (cutoff, ratio))
            lines.append("  %-12s split %s - %s" % (asset, what, "; ".join(done) if done else
                                                     "history already in the new units"))
        except Exception as exc:
            lines.append("  %-12s split %s - rescale failed: %s" % (asset, what, str(exc)[:60]))
    return lines


def _route_reachable(url):
    """Best-effort reachability probe for the startup banner (one quick try)."""
    try:
        net.http_get(url, route="auto", retries=2, timeout=(5, 8))
        return True
    except Exception:
        return False


def route_status_line():
    """Startup banner: report which data routes actually work right now.

    Yahoo is geo-blocked from a bare RU IP and becomes reachable either via the
    SOCKS5 proxy or a full-tunnel VPN (where the direct route already exits
    abroad). So probe real reachability instead of guessing from the proxy
    state alone, which would falsely warn "Yahoo will fail" while a full-tunnel
    VPN is up and working.
    """
    proxy = ("SOCKS5 proxy up" if (net.SOCKS5_PROXY and net.is_proxy_alive(force=True))
             else "no SOCKS5 proxy")
    yahoo_ok = _route_reachable(
        "https://query1.finance.yahoo.com/v8/finance/chart/AAPL?interval=1d&range=5d")
    if yahoo_ok:
        return f"  Routes OK: Yahoo reachable, MOEX direct ({proxy})."
    return (f"  Yahoo UNREACHABLE ({proxy}): start your VPN or SOCKS5 proxy, "
            "otherwise Yahoo fetches will fail. MOEX still uses the direct route.")


def _progress_bar(current, total, width=20):
    filled = int(width * current / total) if total else 0
    bar = '#' * filled + '.' * (width - filled)
    return f"[{bar}] {current}/{total}"


# ---------------------------------------------------------------------------
# Thread-safe stdout proxy: worker threads capture print() to thread-local
# buffers instead of writing to real stdout (contextlib.redirect_stdout is
# NOT thread-safe and corrupts sys.stdout when used from multiple threads).
# ---------------------------------------------------------------------------
_tls = threading.local()
_real_stdout = None  # set in main()


class _StdoutProxy:
    """Proxy that routes write() to a thread-local buffer if one is set."""

    def write(self, text):
        buf = getattr(_tls, 'buf', None)
        if buf is not None:
            buf.write(text)
        elif _real_stdout is not None:
            _real_stdout.write(text)

    def flush(self):
        buf = getattr(_tls, 'buf', None)
        if buf is not None:
            buf.flush()
        elif _real_stdout is not None:
            _real_stdout.flush()

    def isatty(self):
        return _real_stdout.isatty() if _real_stdout else False

    def __getattr__(self, name):
        return getattr(_real_stdout, name) if _real_stdout else None


def _fetch_and_save_daily(n, s):
    """Fetch one asset (daily) and save to DB. Thread-safe."""
    table_name = _daily_table(n)
    last_dt = None if BACKFILL else get_last_date(table_name)
    _tls.buf = io.StringIO()
    try:
        if n in BINANCE_ASSETS:
            df = fetch_binance(n, last_dt, "1d")
        else:
            df = fetch_moex_smart(s, last_dt) if n in MOEX_TARGETS else fetch_yahoo_smart(n, last_dt)
        raw_out = _tls.buf.getvalue()
    except Exception as e:
        logger.error(f"Fetch error {n}: {e}")
        return n, 'ERR', 0
    finally:
        _tls.buf = None
    bars = 0
    if df is not None:
        with _db_lock:
            bars = _save_df(df, table_name)
        status = 'NEW'
    elif '[ERR]' in raw_out or ('ERR' in raw_out.upper() and 'UP_TO_DATE' not in raw_out):
        status = 'ERR'
    else:
        status = 'UP_TO_DATE'
    return n, status, bars


def _fetch_and_save_weekly(n, s):
    """Fetch one asset (weekly) and save to DB. Thread-safe."""
    table_name = _daily_table(n) + "_weekly"
    last_dt = None if BACKFILL else get_last_date(table_name)
    _tls.buf = io.StringIO()
    try:
        if n in BINANCE_ASSETS:
            df = fetch_binance(n, last_dt, "1w")
        else:
            df = fetch_moex_weekly(s, last_dt) if n in MOEX_TARGETS else fetch_yahoo_weekly(n, last_dt)
        raw_out = _tls.buf.getvalue()
    except Exception as e:
        logger.error(f"Weekly fetch error {n}: {e}")
        return n, 'ERR', 0
    finally:
        _tls.buf = None
    bars = 0
    if df is not None:
        with _db_lock:
            bars = _save_df(df, table_name)
        status = 'NEW'
    elif '[ERR]' in raw_out:
        status = 'ERR'
    else:
        status = 'UP_TO_DATE'
    return n, status, bars


def _retry_failed(fetch_fn, sym_for, results, *, sweeps, workers, label):
    """Extra passes over assets with ERR status. Blackholes to iss.moex.com are
    random on each attempt, so a fresh pass usually clears them.
    results (a list of (name, status, bars)) is updated in place."""
    for sweep in range(sweeps):
        failed = [n for n, st, _ in results if st == 'ERR']
        if not failed:
            break
        net.reset_route_cache()  # pick a fresh route on retry
        print(f"  retry {label}: sweep {sweep + 1}/{sweeps}, {len(failed)} assets")
        fixed = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_fn, n, sym_for[n]): n for n in failed}
            for fut in as_completed(futs):
                n, st, b = fut.result()
                fixed[n] = (st, b)
        results[:] = [(n, *fixed[n]) if n in fixed else (n, st, b)
                      for n, st, b in results]
    return results



# Repairing BEFORE the fetch, not after, is the whole point: the weekly repair
# deletes rows and the fetch that follows in this same run is what refills them.
# Run afterwards, the tables would stay short until tomorrow, and a trainer
# started in between would read the hole. Set GTRADE_AUTO_REPAIR=0 to skip.
MARKET_DB = os.path.join(BASE_DIR, "market.db")
AUTO_REPAIR = (os.getenv("GTRADE_AUTO_REPAIR") or "1").strip() not in (
    "0", "false", "False", "no")
REPAIR_PASSES = 8

# A repair rewrites and deletes the very bars a running trainer is reading, and
# a half-repaired history is worse than an unrepaired one. train_chunked touches
# both of these while it works, so a recent stamp means hands off. Skipping a
# repair costs one day; corrupting a 24-hour training run costs the day and the
# champions. Deliberately a file stamp and not a process scan: psutil has not
# been present in every environment this runs in, and a process scan that
# answers wrongly fails in the dangerous direction.
TRAINING_MARKERS = ("_chunk_progress.txt", "_chunk_logs")
# Measured on the 847-asset run of 2026-09-09: the ledger is written once per
# finished chunk and gaps between chunks ran 0.7, 17, 21, 22, 23, 33 and 61
# minutes. The per-chunk log is touched continuously and is what actually keeps
# this fresh, but the window has to cover a stalled writer too, and the two
# errors are not symmetric: a false "busy" costs a deferred repair, a false
# "quiet" costs the training run.
TRAINING_QUIET_MINUTES = 60


def _training_looks_active():
    """(True, minutes) when a chunked training run touched its files recently."""
    newest = None
    for name in TRAINING_MARKERS:
        path = os.path.join(BASE_DIR, name)
        if not os.path.exists(path):
            continue
        stamps = [os.path.getmtime(path)]
        if os.path.isdir(path):
            stamps += [os.path.getmtime(os.path.join(path, f))
                       for f in os.listdir(path)]
        newest = max(stamps) if newest is None else max(newest, max(stamps))
    if newest is None:
        return False, None
    age = (time.time() - newest) / 60.0
    return age < TRAINING_QUIET_MINUTES, age


def _preflight_repair(width):
    """Scan market.db for the two known defects, fix them, and say what it did.

    Both scans are cheap enough to run every time: measured 2026-09-09, 6.8s for
    the daily scan over 850 tables and 0.7s for the weekly one, against a fetch
    that takes minutes. The alternative is what happened before: the defects sat
    in the database for months and training kept reading them.

    See core/features.py and fetch_yahoo_weekly for what each defect is.
    """
    print()
    print('  DATA HEALTH')
    print('  ' + '-' * (width - 2))
    if not AUTO_REPAIR:
        print('  skipped (GTRADE_AUTO_REPAIR=0)')
        return
    active, age = _training_looks_active()
    if active:
        print('  SKIPPED: a training run touched its files %.0f minute(s) ago.'
              % age)
        print('  Repairing now would rewrite bars it is reading. Fetching is')
        print('  safe and continues; run [F] DB Fix once training is done.')
        return
    try:
        import repair_aggregated_bars as agg
        import repair_weekly_tables as wk
    except Exception as exc:                       # never block a data update
        print('  unavailable: %s' % str(exc)[:60])
        return

    try:
        plan = wk.cut_plan(MARKET_DB)
        if plan:
            gone = wk.apply_cuts(MARKET_DB, plan)
            print('  Weekly  : %d table(s) cut, %d row(s) removed - the fetch '
                  'below refills them' % (len(plan), gone))
        else:
            print('  Weekly  : clean')
    except Exception as exc:
        print('  Weekly  : scan failed: %s' % str(exc)[:60])

    try:
        fixed = dropped = 0
        for n in range(REPAIR_PASSES):
            # The filter is relative to each asset's own median, so removing the
            # worst rows exposes the next layer. Four passes were needed on
            # 2026-09-08; it settles when a scan finds nothing left to move.
            f, d, skipped, confirmed = agg.one_pass(MARKET_DB, apply=True, quiet=True)
            fixed += f
            dropped += d
            if not f and not d:
                break
        if fixed or dropped:
            print('  Daily   : %d aggregated row(s) rewritten, %d phantom day(s) '
                  'dropped, in %d pass(es)' % (fixed, dropped, n + 1))
        else:
            print('  Daily   : clean')
        if confirmed or skipped:
            print('            (%d confirmed wide, %d left alone - MOEX or no '
                  'vendor cover)' % (confirmed, skipped))
    except Exception as exc:
        print('  Daily   : scan failed: %s' % str(exc)[:60])

    try:
        import repair_fx_close as fxc
        plans = fxc.scan(MARKET_DB)
        upd, gone, touched = fxc.totals(plans)
        if upd or gone:
            fxc.apply(MARKET_DB, plans)
            print('  Forex   : %d close(s) set from the next open, %d row(s) '
                  'removed, in %d table(s)' % (upd, gone, touched))
        else:
            print('  Forex   : clean')
    except Exception as exc:
        print('  Forex   : scan failed: %s' % str(exc)[:60])

    try:
        import repair_splits
        for a, d, r in repair_splits.moex_jumps(MARKET_DB, since_days=14):
            print('  Split?  : %s moved %gx on %s - MOEX has no adjusted history, check by '
                  'hand (repair_splits.apply_split)' % (a, r, d))
    except Exception as exc:
        print('  Split?  : scan failed: %s' % str(exc)[:60])

    try:
        worst = flat_bar_report(MARKET_DB)
        if worst:
            head = ", ".join("%s %d%%" % (a, pct) for a, pct, _n in worst[:4])
            print('  No range: %d asset(s) whose recent bars carry no high-low '
                  'range (%s)' % (len(worst), head))
            print('            a close-only bar is filled from its close, so its '
                  'range reads 0 - real, but not measured')
        else:
            print('  No range: clean')
    except Exception as exc:
        print('  No range: scan failed: %s' % str(exc)[:60])


# A bar whose four prices are equal records NO intraday range. Two ways it
# happens and both look the same afterwards: scrub_ohlc fills open/high/low
# from the close when the vendor sent only a close, and a sub-cent price
# (PEPE, SHIB) collapses to one value at the vendor's rounding. Either way
# every range-based number derived from it - vol_z, the dossier's range_atr,
# a triple-barrier touch - reads a calm day that was never measured. Measured
# 2026-09-21: 111 assets carry such bars since July, and ARKVX 56 of 56,
# ALUMINIUM 54 of 57, USDCNH 54 of 71, PEPE 68 of 80.
FLAT_BAR_WINDOW = 60
FLAT_BAR_SHARE = 0.3


def flat_bar_report(db_path, window=FLAT_BAR_WINDOW, share=FLAT_BAR_SHARE):
    """[(asset, percent, n)] for assets whose last `window` bars are flat more
    often than `share`, worst first. Pure reading: repairs nothing."""
    import sqlite3

    from config import FULL_ASSET_MAP

    out = []
    con = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    try:
        for asset in FULL_ASSET_MAP:
            table = _daily_table(asset)
            try:
                rows = con.execute(
                    'SELECT Open, High, Low, Close FROM "%s" '
                    'ORDER BY Date DESC LIMIT ?' % table, (window,)).fetchall()
            except sqlite3.OperationalError:
                continue
            rows = [r for r in rows if None not in r]
            if len(rows) < 20:
                continue
            flat = sum(1 for o, h, low, c in rows if o == h == low == c)
            if flat / len(rows) > share:
                out.append((asset, round(100.0 * flat / len(rows)), len(rows)))
    finally:
        con.close()
    return sorted(out, key=lambda x: -x[1])


def main(argv=None):
    import argparse

    global _real_stdout
    _real_stdout = sys.stdout
    sys.stdout = _StdoutProxy()

    ap = argparse.ArgumentParser(description="Atratus Data Engine")
    ap.add_argument(
        "--assets",
        default=os.getenv("GTRADE_ASSETS", ""),
        help="comma-separated asset keys to fetch (default: all assets)",
    )
    ap.add_argument(
        "--new-only",
        action="store_true",
        help="fetch only assets missing from market.db or with fewer than 20 daily rows",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="skip global preflight repair, macro/micro sweep, and full-universe analytics record",
    )
    args = ap.parse_args(argv)

    t_start = time.time()
    W = 60  # line width

    print()
    print('=' * W)
    print('  ATRATUS DATA ENGINE')
    print(f'  {datetime.now().strftime("%Y-%m-%d  %H:%M:%S")}')
    print('=' * W)
    print(route_status_line())

    if not args.fast:
        _preflight_repair(W)
    else:
        print('  Fast mode: skipping preflight repair & global macro/analytics sweeps.')

    assets = list(FULL_ASSET_MAP.items())
    if args.assets and args.assets.strip():
        wanted = {t.strip().upper() for t in args.assets.split(",") if t.strip()}
        assets = [(n, s) for n, s in assets if n.upper() in wanted]
        print(f'  Filter  : --assets ({len(assets)} matched)')
    if args.new_only:
        import sqlite3
        init_ok = set()
        try:
            con = sqlite3.connect(os.path.join(BASE_DIR, "market.db"), timeout=15.0)
            try:
                existing = {
                    r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                stale_cutoff = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
                for n, _s in assets:
                    tbl = _daily_table(n)
                    if tbl in existing:
                        cnt, last_d = con.execute(
                            f'SELECT COUNT(*), MAX(Date) FROM "{tbl}"'
                        ).fetchone()
                        if int(cnt or 0) >= 10 and str(last_d or "")[:10] >= stale_cutoff:
                            init_ok.add(n)
            finally:
                con.close()
        except Exception as exc:
            print(f'  !! --new-only check fallback: {exc}')
        assets = [(n, s) for n, s in assets if n not in init_ok]
        print(f'  Filter  : --new-only ({len(assets)} uninitialized asset(s) to fetch)')
    total = len(assets)
    if total == 0:
        print('  >> Nothing to fetch (0 assets matched).')
        return

    global _LAST_DATE_CACHE
    all_tbls = [_daily_table(n) for n, _ in assets] + [_daily_table(n) + "_weekly" for n, _ in assets]
    _LAST_DATE_CACHE = _preload_last_dates(all_tbls)

    # -- DAILY --------------------------------------------------------------
    print()
    print('  DAILY BARS')
    print('  ' + '-' * (W - 2))

    # Categorize assets into groups (used for summary display)
    from config import ASSET_TYPES
    cat_map = {}
    for cat, members in ASSET_TYPES.items():
        for m in members:
            cat_map[m] = cat

    group_label = {
        'INDICES & MACRO': 'INDICES', 'COMMODITIES': 'COMMODITIES',
        'US TECH': 'US TECH', 'US HEALTHCARE': 'US OTHER', 'US FINANCE': 'US OTHER',
        'US CONSUMER': 'US OTHER', 'US INDUSTRIAL': 'US OTHER',
        'US SEMI': 'US OTHER', 'US SOFTWARE': 'US OTHER',
        'EU INDICES': 'EUROPE', 'EU STOCKS': 'EUROPE',
        'CRYPTO': 'CRYPTO',
        'FOREX MAJORS': 'FOREX', 'FOREX CROSSES': 'FOREX', 'FOREX EXOTIC': 'FOREX',
        'RUS BLUE CHIPS': 'MOEX', 'RUS FINANCE': 'MOEX',
        'RUS TECH': 'MOEX', 'RUS METALS': 'MOEX', 'RUS INFRA': 'MOEX',
        'RUS CONSUMER': 'MOEX', 'RUS PROPERTY': 'MOEX',
    }

    results = []
    _done = [0]
    _done_lock = threading.Lock()
    _is_tty = sys.stdout.isatty()

    def _track_daily(future):
        res = future.result()
        results.append(res)
        name, status, bars = res
        with _done_lock:
            _done[0] += 1
            if _is_tty:
                sys.stdout.write(f"\r  Fetching {_done[0]}/{total}  {name:<12}")
                sys.stdout.flush()
            else:
                # GUI / pipe: one line per asset
                if status == 'NEW':
                    tag = f'+{bars} bars'
                elif status == 'ERR':
                    tag = 'ERROR'
                else:
                    tag = 'up to date'
                print(f"  [{_done[0]:>2}/{total}] {name:<14} {tag}")

    with ThreadPoolExecutor(max_workers=DAILY_WORKERS) as executor:
        futs = {executor.submit(_fetch_and_save_daily, n, s): (n, s)
                for n, s in assets}
        for fut in as_completed(futs):
            _track_daily(fut)
    if _is_tty:
        print()

    _retry_failed(_fetch_and_save_daily, dict(assets), results,
                  sweeps=RETRY_SWEEPS, workers=DAILY_WORKERS, label='daily')

    stats = {
        'ok':       sum(1 for _, st, _ in results if st == 'NEW'),
        'uptodate': sum(1 for _, st, _ in results if st == 'UP_TO_DATE'),
        'err':      sum(1 for _, st, _ in results if st == 'ERR'),
        'new_bars': sum(b for _, _, b in results),
    }

    # Quick summary line (visible in GUI)
    if stats['ok'] == 0 and stats['err'] == 0:
        print(f"  >> All {stats['uptodate']} assets up to date")
    else:
        parts = []
        if stats['ok']:
            parts.append(f"{stats['ok']} updated (+{stats['new_bars']} bars)")
        if stats['uptodate']:
            parts.append(f"{stats['uptodate']} up to date")
        if stats['err']:
            parts.append(f"{stats['err']} errors")
        print(f"  >> {' | '.join(parts)}")

    # Print grouped summary (terminal only - GUI already shows per-asset lines)
    if _is_tty:
        result_map = {n: (st, b) for n, st, b in results}
        group_order = ['INDICES', 'COMMODITIES', 'US TECH', 'US OTHER', 'EUROPE', 'CRYPTO', 'MOEX', 'FOREX', 'OTHER']
        label_map = {
            'INDICES': 'Indices & Macro', 'COMMODITIES': 'Commodities',
            'US TECH': 'US Tech', 'US OTHER': 'US Sectors', 'EUROPE': 'Europe',
            'CRYPTO': 'Crypto',
            'MOEX': 'MOEX (Russia)', 'FOREX': 'Forex', 'OTHER': 'Other',
        }
        for grp in group_order:
            members = [n for n, s in assets
                       if group_label.get(cat_map.get(n, ''), 'OTHER') == grp and n in result_map]
            if not members:
                continue
            print()
            print(f"  {label_map.get(grp, grp)}")
            for name in members:
                status, bars = result_map[name]
                if status == 'NEW':
                    tag = f'+{bars} bars'
                    mark = '[+]'
                elif status == 'ERR':
                    tag = 'ERROR'
                    mark = '[!]'
                else:
                    tag = 'up to date'
                    mark = '   '
                print(f"    {mark} {name:<14} {tag}")

    if SPLITS_SEEN:
        print()
        print('  SPLITS')
        print('  ' + '-' * (W - 2))
        for line in heal_splits(SPLITS_SEEN):
            print(line)

    _LAST_DATE_CACHE = None
    fresh_daily = _preload_last_dates([_daily_table(n) for n, _ in assets]) or {}
    last_by_asset = {n: fresh_daily.get(_daily_table(n)) for n, _ in assets}
    behind_lines = behind_report(last_by_asset)
    gap_lines = vendor_gap_report(VENDOR_GAPS, datetime.now())
    if behind_lines or gap_lines:
        print()
        print('  MISSING BARS')
        print('  ' + '-' * (W - 2))
        for line in behind_lines + gap_lines:
            print(line)

    # -- WEEKLY -------------------------------------------------------------
    weekly_assets = list(assets)  # all assets including MOEX
    total_w = len(weekly_assets)
    _LAST_DATE_CACHE = _preload_last_dates([_daily_table(n) + "_weekly" for n, _ in weekly_assets])

    print()
    print()
    print('  WEEKLY BARS')
    print('  ' + '-' * (W - 2))

    w_results = []
    _done_w = [0]

    def _track_weekly(future):
        res = future.result()
        w_results.append(res)
        name, status, bars = res
        with _done_lock:
            _done_w[0] += 1
            if _is_tty:
                sys.stdout.write(f"\r  Fetching {_done_w[0]}/{total_w}  {name:<12}")
                sys.stdout.flush()
            else:
                if status == 'NEW':
                    tag = f'+{bars} bars'
                elif status == 'ERR':
                    tag = 'ERROR'
                else:
                    tag = 'up to date'
                print(f"  [{_done_w[0]:>2}/{total_w}] {name:<14} {tag}")

    with ThreadPoolExecutor(max_workers=WEEKLY_WORKERS) as executor:
        futs_w = {executor.submit(_fetch_and_save_weekly, n, s): (n, s)
                  for n, s in weekly_assets}
        for fut in as_completed(futs_w):
            _track_weekly(fut)
    if _is_tty:
        print()

    _retry_failed(_fetch_and_save_weekly, dict(weekly_assets), w_results,
                  sweeps=RETRY_SWEEPS, workers=WEEKLY_WORKERS, label='weekly')

    w_ok   = sum(1 for _, st, _ in w_results if st == 'NEW')
    w_upd  = sum(1 for _, st, _ in w_results if st == 'UP_TO_DATE')
    w_err  = sum(1 for _, st, _ in w_results if st == 'ERR')
    w_bars = sum(b for _, _, b in w_results)

    # Quick weekly summary line
    if w_ok == 0 and w_err == 0:
        print(f"  >> All {w_upd} weekly assets up to date")
    else:
        parts = []
        if w_ok:
            parts.append(f"{w_ok} updated (+{w_bars} bars)")
        if w_upd:
            parts.append(f"{w_upd} up to date")
        if w_err:
            parts.append(f"{w_err} errors")
        print(f"  >> {' | '.join(parts)}")

    _LAST_DATE_CACHE = None
    if args.fast:
        elapsed = time.time() - t_start
        print()
        print('=' * W)
        print('  SUMMARY (FAST MODE)')
        print('  ' + '-' * (W - 2))
        print(f'  Daily   : {stats["ok"]} updated  |  {stats["uptodate"]} current  |  {stats["err"]} errors  |  +{stats["new_bars"]} bars')
        print(f'  Weekly  : {w_ok} updated  |  {w_upd} current  |  {w_err} errors  |  +{w_bars} bars')
        print(f'  Time    : {elapsed:.1f}s')
        print('=' * W)
        print()
        return

    print()
    print('  BREADTH / FINRA / MOEX GAUGES (parallel)')
    print('  ' + '-' * (W - 2))

    def _run_breadth():
        import build_breadth
        frame = build_breadth.breadth(build_breadth.close_panel())
        if frame.empty:
            return '  Breadth : nothing to store'
        build_breadth.store(frame)
        return f'  Breadth : rebuilt through {frame.index.max().date()}'

    def _run_finra():
        import finra_fetch
        finra_fetch.update()
        return '  FINRA   : updated'

    def _run_moex_gauges():
        import moex_macro_fetch
        moex_macro_fetch.update()
        return '  MOEX    : gauges updated'

    def _table_needs_backfill(table_name, min_rows=50):
        import sqlite3
        try:
            con = sqlite3.connect(os.path.join(BASE_DIR, "market.db"), timeout=15.0)
            try:
                ex = con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
                ).fetchone()
                if not ex:
                    return True
                cnt = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
                return int(cnt or 0) < min_rows
            finally:
                con.close()
        except Exception:
            return True

    def _run_macro_stress():
        import macro_stress_fetch
        rng = '15y' if _table_needs_backfill('macro_stress', 2000) else '3mo'
        n = macro_stress_fetch.update(range_str=rng, log=None)
        return f'  Macro   : volatility curve & credit stress updated ({n} rows, range={rng})'

    def _run_crypto_perp():
        import crypto_perp_fetch
        days = 90 if _table_needs_backfill('crypto_perp', 200) else 5
        n = crypto_perp_fetch.update(days=days, log=None)
        return f'  Crypto  : perpetual positioning updated ({n} rows, {days}d)'

    def _run_event_calendar():
        import event_calendar_fetch
        n = event_calendar_fetch.update(include_equities=True, max_equities=350, log=None)
        return f'  Events  : earnings/dividends/macro calendar updated ({n} rows)'

    def _run_cftc_pro():
        import cftc_pro_fetch
        if _table_needs_backfill('cot_pro', 1000):
            since = '2010-01-01'
        else:
            since = (datetime.now() - timedelta(days=21)).strftime('%Y-%m-%d')
        nc, ne = cftc_pro_fetch.update(since=since, log=None)
        return f'  CFTCPro : Disagg/TFF ({nc}) + ECB yields ({ne}) [since {since}]'

    def _run_crypto_ofi():
        import crypto_ofi_fetch
        days = 2500 if _table_needs_backfill('crypto_ofi', 2000) else 5
        n = crypto_ofi_fetch.update(days=days, log=None)
        return f'  CryOFI  : Binance OFI & Perp-Spot basis updated ({n} rows, {days}d)'

    def _run_moex_micro():
        import moex_micro_fetch
        n = moex_micro_fetch.update(log=None)
        return f'  MOEXMic : TQBR microstructure updated ({n} rows)'

    def _timed(fn):
        def _wrap():
            ts0 = time.time()
            msg = fn()
            return f"{msg} ({time.time() - ts0:.1f}s)"
        return _wrap

    with ThreadPoolExecutor(max_workers=9) as ex_p1:
        f_p1 = {
            ex_p1.submit(_timed(_run_breadth)): 'Breadth',
            ex_p1.submit(_timed(_run_finra)): 'FINRA',
            ex_p1.submit(_timed(_run_moex_gauges)): 'MOEX gauges',
            ex_p1.submit(_timed(_run_macro_stress)): 'Macro stress',
            ex_p1.submit(_timed(_run_crypto_perp)): 'Crypto perps',
            ex_p1.submit(_timed(_run_event_calendar)): 'Event calendar',
            ex_p1.submit(_timed(_run_cftc_pro)): 'CFTC Pro & ECB',
            ex_p1.submit(_timed(_run_crypto_ofi)): 'Crypto OFI',
            ex_p1.submit(_timed(_run_moex_micro)): 'MOEX Micro',
        }
        for fut in as_completed(f_p1):
            lbl = f_p1[fut]
            try:
                print(fut.result(), flush=True)
            except Exception as exc:
                print(f'  !! {lbl} failed: {exc}', flush=True)

    print()
    print('  ANALYTICS & FORWARD RECORDS (parallel)')
    print('  ' + '-' * (W - 2))

    try:
        from core import rel_strength
        ts_rs = time.time()
        month, n_rs = rel_strength.record()
        msg_rs = f'  Relative strength ({month}): ' + (f'{n_rs} assets ranked' if n_rs else 'already stored')
        print(f'{msg_rs} ({time.time() - ts_rs:.1f}s)', flush=True)
    except Exception as exc:
        print(f'  !! Relative strength failed: {exc}', flush=True)

    analytics_jobs = [
        ('session_split', 'Session split'),
        ('hybrid_rank', 'Hybrid rank'),
        ('vol_regime', 'Volatility regime'),
        ('rel_model', 'Model rank'),
    ]
    n_proc = max(1, min(len(analytics_jobs), os.cpu_count() or 2))
    try:
        with ProcessPoolExecutor(max_workers=n_proc) as ex_p2:
            f_p2 = {ex_p2.submit(_run_analytics_worker, j): lbl for j, lbl in analytics_jobs}
            for fut in as_completed(f_p2):
                lbl = f_p2[fut]
                try:
                    print(fut.result(), flush=True)
                except Exception as exc:
                    print(f'  !! {lbl} failed: {exc}', flush=True)
    except Exception:
        for j, lbl in analytics_jobs:
            try:
                print(_run_analytics_worker(j), flush=True)
            except Exception as exc:
                print(f'  !! {lbl} failed: {exc}', flush=True)

    # -- SUMMARY ------------------------------------------------------------
    elapsed = time.time() - t_start
    print()
    print('=' * W)
    print('  SUMMARY')
    print('  ' + '-' * (W - 2))
    print(f'  Daily   : {stats["ok"]} updated  |  {stats["uptodate"]} current  |  {stats["err"]} errors  |  +{stats["new_bars"]} bars')
    print(f'  Weekly  : {w_ok} updated  |  {w_upd} current  |  {w_err} errors  |  +{w_bars} bars')
    if behind_lines or VENDOR_GAPS:
        print('  Missing : %s - see MISSING BARS'
              % (behind_lines[0].strip() if behind_lines
                 else "%d asset(s) with empty Yahoo bars" % len(VENDOR_GAPS)))
    print(f'  Time    : {elapsed:.1f}s')
    print('=' * W)
    print()

def _run_analytics_worker(job_name: str) -> str:
    """Execute one heavy analytics job in an isolated worker process (bypasses Python GIL)."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    ts0 = time.time()
    if job_name == "rel_model":
        from core import rel_model
        day, n = rel_model.record()
        msg = f"  Model rank ({day}): {n} rows logged" if n else "  Model rank: today already logged"
    elif job_name == "hybrid_rank":
        from core import hybrid_rank
        day, n = hybrid_rank.record(refit=False)
        msg = f"  Hybrid rank ({day}): {n} rows logged" if n else "  Hybrid rank: today already logged"
    elif job_name == "vol_regime":
        from core import vol_regime
        day, n = vol_regime.record()
        msg = f"  Volatility regime ({day}): {n} rows logged" if n else "  Volatility regime: today already logged"
    elif job_name == "session_split":
        from core import session_split
        day, n = session_split.record(refit=False)
        msg = (
            f"  Session split ({day}): {n} calls logged"
            if n
            else "  Session split: today already logged (or no calls)"
        )
    else:
        raise ValueError(f"Unknown analytics job: {job_name}")
    return f"{msg} ({time.time() - ts0:.1f}s)"


if __name__ == "__main__": main()
