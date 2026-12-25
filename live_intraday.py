"""Multi-market 1-minute & 1-second intraday feed collector and CLI live monitor.

Supported free public high-frequency feeds (no API keys required):
  - CRYPTO (Binance Spot API): 1-second (`1s`) klines with taker-buy volume,
    1-minute (`1m`) klines, and batch Level-1 `bookTicker` (bid/ask/qty).
  - RUS (MOEX ISS API): batch real-time `TQBR` marketdata snapshot (second-level
    last/bid/ask/spread/volume), tick-by-tick `trades.json` aggregated to `1s`
    bars with true buyer/seller aggressor OFI, and `interval=1` (`1m`) candles.
  - US, EU, FOREX, COMMOD, INDICES, ETFS (Yahoo Finance v8 chart): 1-minute (`1m`)
    bars with `includePrePost=true` and second-stamped live market price.

All sub-hourly tables (`bars_1m`, `bars_1s`, `live_quotes`, `live_signals_log`)
reside in `intraday.db` (SQLite WAL) so continuous live streaming never touches
`market.db` or invalidates daily radar caches.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTRADAY_DB = os.path.join(BASE_DIR, "intraday.db")
MARKET_DB = os.path.join(BASE_DIR, "market.db")
MOEX_TZ = ZoneInfo("Europe/Moscow")

_WRITE_LOCK = threading.Lock()

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines?symbol={sym}&interval={iv}&limit={limit}"
BINANCE_BOOK_ALL_URL = "https://api.binance.com/api/v3/ticker/bookTicker"

MOEX_SNAPSHOT_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities.json"
    "?iss.meta=off&iss.only=marketdata"
    "&marketdata.columns=SECID,LAST,BID,OFFER,SPREAD,UPDATETIME,VOLTODAY,NUMTRADES,OPEN,HIGH,LOW,WAPRICE"
)
MOEX_1M_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
    "securities/{sym}/candles.json?iss.meta=off&interval=1&from={start}&iss.reverse=true&start={offset}"
)
MOEX_INDEX_1M_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/"
    "securities/{sym}/candles.json?iss.meta=off&interval=1&from={start}&iss.reverse=true&start={offset}"
)
MOEX_TRADES_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
    "securities/{sym}/trades.json?iss.meta=off&reversed=1&limit={limit}"
)

YAHOO_1M_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    "?interval=1m&range={rng}&includePrePost=true"
)

DDL_LIVE = """
CREATE TABLE IF NOT EXISTS bars_1m (
    asset       TEXT NOT NULL,
    ts          TEXT NOT NULL,
    open        REAL,
    high        REAL,
    low         REAL,
    close       REAL,
    volume      REAL,
    buy_volume  REAL,
    trades      INTEGER,
    PRIMARY KEY (asset, ts)
);
CREATE INDEX IF NOT EXISTS idx_bars_1m_ts ON bars_1m (ts);

CREATE TABLE IF NOT EXISTS bars_1s (
    asset       TEXT NOT NULL,
    ts          TEXT NOT NULL,
    open        REAL,
    high        REAL,
    low         REAL,
    close       REAL,
    volume      REAL,
    buy_volume  REAL,
    trades      INTEGER,
    PRIMARY KEY (asset, ts)
);
CREATE INDEX IF NOT EXISTS idx_bars_1s_ts ON bars_1s (ts);

CREATE TABLE IF NOT EXISTS live_quotes (
    asset       TEXT PRIMARY KEY,
    ts          TEXT NOT NULL,
    market      TEXT,
    source      TEXT,
    last        REAL,
    bid         REAL,
    ask         REAL,
    bid_qty     REAL,
    ask_qty     REAL,
    spread_bp   REAL,
    day_open    REAL,
    day_high    REAL,
    day_low     REAL,
    day_vol     REAL,
    waprice     REAL
);

CREATE TABLE IF NOT EXISTS live_signals_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_ts       TEXT NOT NULL,
    recorded_at     TEXT NOT NULL,
    asset           TEXT NOT NULL,
    market          TEXT,
    side            INTEGER NOT NULL,
    verdict         TEXT NOT NULL,
    exec_score      REAL,
    entry_price     REAL NOT NULL,
    vwap            REAL,
    ofi             REAL,
    wait_adv_bp     REAL,
    stop_price      REAL,
    target_price    REAL,
    price_15m       REAL,
    price_60m       REAL,
    ret_15m_bp      REAL,
    ret_60m_bp      REAL,
    hit_15m         INTEGER,
    hit_60m         INTEGER,
    evaluated_at    TEXT,
    engine_ver      INTEGER DEFAULT 1,
    UNIQUE(asset, bucket_ts)
);
CREATE INDEX IF NOT EXISTS idx_live_sig_hit ON live_signals_log (hit_15m, hit_60m);
"""


def connect_intraday(db_path: str | None = None, ro: bool = False) -> sqlite3.Connection:
    target = db_path or INTRADAY_DB
    p = Path(os.path.abspath(target))
    if ro and p.exists():
        try:
            return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30.0)
        except sqlite3.Error:
            pass
    con = sqlite3.connect(str(p), timeout=45.0)
    if not ro:
        try:
            con.execute("PRAGMA journal_mode = WAL")
            con.execute("PRAGMA synchronous = NORMAL")
            con.execute("PRAGMA temp_store = MEMORY")
            con.execute("PRAGMA cache_size = -32000")
        except sqlite3.Error:
            pass
    return con


def ensure_live_schema(db_path: str | None = None) -> None:
    with _WRITE_LOCK, closing(connect_intraday(db_path, ro=False)) as con:
        try:
            con.executescript(DDL_LIVE)
            cols = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            if "engine_ver" not in cols:
                con.execute("ALTER TABLE live_signals_log ADD COLUMN engine_ver INTEGER DEFAULT 1")
            con.commit()
        except sqlite3.OperationalError:
            pass


def _default_http(url: str, timeout=(4, 10)):
    import net

    return net.http_get(url, route="auto", retries=1, timeout=timeout)


def crypto_symbol_map() -> dict[str, str]:
    """Map Atratus CRYPTO asset tickers (e.g. BTC) to Binance USDT pair (e.g. BTCUSDT)."""
    try:
        import crypto_perp_fetch

        return dict(crypto_perp_fetch.crypto_symbols())
    except Exception:
        import config

        out = {}
        for a in config.ASSET_TYPES.get("CRYPTO", ()):
            raw = config.FULL_ASSET_MAP.get(a, a)
            base = raw.replace("-USD", "").replace("USD", "").upper()
            if base:
                out[a] = f"{base}USDT"
        return out


def classify_feed(asset: str) -> tuple[str, str, str]:
    """Return `(feed_source, vendor_symbol, market_group)` for an asset."""
    import config

    c_map = crypto_symbol_map()
    if asset in c_map:
        return "binance", c_map[asset], "CRYPTO"
    if asset in getattr(config, "MOEX_ASSETS", ()):
        return "moex", config.FULL_ASSET_MAP.get(asset, asset), "RUS"

    mkt = "US"
    try:
        from core import hybrid_rank as hr

        grp = hr.members().get(asset)
        if grp:
            mkt = grp
    except Exception:
        cat = str(config.radar_category(asset) or "US").upper()
        if "FOREX" in cat or cat == "FX":
            mkt = "FOREX"
        elif "COMMOD" in cat:
            mkt = "COMMOD"
        elif "EU" in cat:
            mkt = "EU"
        elif "INDICES" in cat:
            mkt = "INDICES"
        elif "ETF" in cat:
            mkt = "ETFS"
    return "yahoo", config.FULL_ASSET_MAP.get(asset, asset), mkt


# ---------------------------------------------------------------------------
# Pure Payload Parsers (unit-testable without sockets)
# ---------------------------------------------------------------------------


def parse_binance_klines(payload: list) -> list[dict]:
    """Parse Binance `/api/v3/klines` array (`1m` or `1s`) including taker-buy volume."""
    if not isinstance(payload, list):
        return []
    out = []
    for k in payload:
        try:
            t_ms = int(k[0])
            ts = datetime.fromtimestamp(t_ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            op, hi, lo, cl = float(k[1]), float(k[2]), float(k[3]), float(k[4])
            vol = float(k[5])
            trades = int(k[8]) if len(k) > 8 and k[8] is not None else 0
            buy_vol = float(k[9]) if len(k) > 9 and k[9] is not None else (0.5 * vol)
            if cl <= 0:
                continue
            out.append({
                "ts": ts,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "buy_volume": buy_vol,
                "trades": trades,
            })
        except (ValueError, TypeError, IndexError):
            continue
    return out


def parse_binance_book_tickers(payload: list | dict, sym_to_asset: dict[str, str], now_iso: str | None = None) -> list[dict]:
    """Parse Binance `/api/v3/ticker/bookTicker` into normalized `live_quotes` rows."""
    ts = now_iso or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    items = [payload] if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        sym = str(it.get("symbol") or "")
        asset = sym_to_asset.get(sym)
        if not asset:
            continue
        try:
            bid = float(it.get("bidPrice") or 0.0)
            ask = float(it.get("askPrice") or 0.0)
            bqty = float(it.get("bidQty") or 0.0)
            aqty = float(it.get("askQty") or 0.0)
            if bid <= 0 and ask <= 0:
                continue
            mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else max(bid, ask)
            spread_bp = ((ask - bid) / mid * 10000.0) if (bid > 0 and ask > bid and mid > 0) else 0.0
            out.append({
                "asset": asset,
                "ts": ts,
                "market": "CRYPTO",
                "source": "binance_l1",
                "last": mid,
                "bid": bid if bid > 0 else None,
                "ask": ask if ask > 0 else None,
                "bid_qty": bqty,
                "ask_qty": aqty,
                "spread_bp": round(spread_bp, 2),
                "day_open": None,
                "day_high": None,
                "day_low": None,
                "day_vol": None,
                "waprice": None,
            })
        except (ValueError, TypeError):
            continue
    return out


def parse_moex_1m(payload: dict) -> list[dict]:
    """Parse MOEX ISS `interval=1` candles from Moscow local time into UTC `1m` bars."""
    try:
        cols = payload["candles"]["columns"]
        data = payload["candles"]["data"]
    except (KeyError, TypeError):
        return []
    idx = {c: i for i, c in enumerate(cols)}
    out = []
    for row in data:
        try:
            naive = datetime.strptime(row[idx["begin"]], "%Y-%m-%d %H:%M:%S")
            ts = naive.replace(tzinfo=MOEX_TZ).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            op = float(row[idx["open"]])
            hi = float(row[idx["high"]])
            lo = float(row[idx["low"]])
            cl = float(row[idx["close"]])
            vol = float(row[idx["volume"]] or 0.0)
            if cl <= 0:
                continue
            # Estimate buyer share via Close Location Value when tick tape is not joined
            rng = max(hi - lo, 1e-12)
            buy_share = max(0.0, min(1.0, (cl - lo) / rng)) if hi > lo else 0.5
            out.append({
                "ts": ts,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "buy_volume": vol * buy_share,
                "trades": 0,
            })
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    out.sort(key=lambda x: x["ts"])
    return out


def parse_moex_trades_to_1s(payload: dict) -> list[dict]:
    """Aggregate MOEX ISS `trades.json` tick tape into 1-second (`1s`) OHLCV+OFI bars."""
    try:
        cols = payload["trades"]["columns"]
        data = payload["trades"]["data"]
    except (KeyError, TypeError):
        return []
    idx = {c: i for i, c in enumerate(cols)}
    buckets: dict[str, dict] = {}
    # `reversed=1` returns newest first; sort chronologically first
    parsed_ticks = []
    for row in data:
        try:
            if "SYSTIME" in idx and row[idx["SYSTIME"]]:
                dt_msk = datetime.strptime(str(row[idx["SYSTIME"]])[:19], "%Y-%m-%d %H:%M:%S")
            else:
                d_str = str(row[idx["TRADEDATE"]])[:10]
                t_str = str(row[idx["TRADETIME"]])[:8]
                dt_msk = datetime.strptime(f"{d_str} {t_str}", "%Y-%m-%d %H:%M:%S")
            ts_utc = dt_msk.replace(tzinfo=MOEX_TZ).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            price = float(row[idx["PRICE"]])
            qty = float(row[idx["QUANTITY"]] or 0.0)
            side = str(row[idx.get("BUYSELL", -1)] if "BUYSELL" in idx else "").upper()
            tno = int(row[idx["TRADENO"]]) if "TRADENO" in idx and row[idx["TRADENO"]] else 0
            if price > 0 and qty > 0:
                parsed_ticks.append((ts_utc, tno, price, qty, side))
        except (ValueError, TypeError, KeyError, IndexError):
            continue

    parsed_ticks.sort(key=lambda x: (x[0], x[1]))
    for ts_utc, _tno, price, qty, side in parsed_ticks:
        b = buckets.get(ts_utc)
        buy_q = qty if side == "B" else (0.0 if side == "S" else 0.5 * qty)
        if b is None:
            buckets[ts_utc] = {
                "ts": ts_utc,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": qty,
                "buy_volume": buy_q,
                "trades": 1,
            }
        else:
            b["high"] = max(b["high"], price)
            b["low"] = min(b["low"], price)
            b["close"] = price
            b["volume"] += qty
            b["buy_volume"] += buy_q
            b["trades"] += 1
    return [buckets[k] for k in sorted(buckets)]


def parse_moex_snapshot(payload: dict, secid_to_asset: dict[str, str], today_msk: str | None = None) -> list[dict]:
    """Parse batch MOEX `TQBR` real-time `marketdata` into normalized `live_quotes`."""
    try:
        cols = payload["marketdata"]["columns"]
        data = payload["marketdata"]["data"]
    except (KeyError, TypeError):
        return []
    idx = {c: i for i, c in enumerate(cols)}
    day_str = today_msk or datetime.now(MOEX_TZ).strftime("%Y-%m-%d")
    out = []
    for row in data:
        try:
            secid = str(row[idx["SECID"]] or "")
            asset = secid_to_asset.get(secid)
            if not asset:
                continue
            last = row[idx["LAST"]]
            bid = row[idx.get("BID", -1)] if "BID" in idx else None
            ask = row[idx.get("OFFER", -1)] if "OFFER" in idx else None
            px = float(last) if last is not None else (
                0.5 * (float(bid) + float(ask)) if (bid and ask) else 0.0
            )
            if px <= 0:
                continue
            upd = str(row[idx.get("UPDATETIME", -1)] or "") if "UPDATETIME" in idx else ""
            if len(upd) == 8 and ":" in upd:
                dt_msk = datetime.strptime(f"{day_str} {upd}", "%Y-%m-%d %H:%M:%S")
                ts_utc = dt_msk.replace(tzinfo=MOEX_TZ).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                ts_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            bid_f = float(bid) if bid is not None and float(bid) > 0 else None
            ask_f = float(ask) if ask is not None and float(ask) > 0 else None
            sp_bp = ((ask_f - bid_f) / px * 10000.0) if (bid_f and ask_f and ask_f >= bid_f) else 0.0
            out.append({
                "asset": asset,
                "ts": ts_utc,
                "market": "RUS",
                "source": "moex_iss_live",
                "last": px,
                "bid": bid_f,
                "ask": ask_f,
                "bid_qty": None,
                "ask_qty": None,
                "spread_bp": round(sp_bp, 2),
                "day_open": float(row[idx["OPEN"]]) if idx.get("OPEN") is not None and row[idx["OPEN"]] is not None else None,
                "day_high": float(row[idx["HIGH"]]) if idx.get("HIGH") is not None and row[idx["HIGH"]] is not None else None,
                "day_low": float(row[idx["LOW"]]) if idx.get("LOW") is not None and row[idx["LOW"]] is not None else None,
                "day_vol": float(row[idx["VOLTODAY"]]) if idx.get("VOLTODAY") is not None and row[idx["VOLTODAY"]] is not None else None,
                "waprice": float(row[idx["WAPRICE"]]) if idx.get("WAPRICE") is not None and row[idx["WAPRICE"]] is not None else None,
            })
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    out.sort(key=lambda x: x["ts"])
    return out


def parse_yahoo_1m(payload: dict, asset: str, market: str) -> tuple[list[dict], dict | None]:
    """Parse Yahoo v8 `interval=1m` chart into `(bars_1m, live_quote)`."""
    try:
        res = payload["chart"]["result"][0]
    except (KeyError, IndexError, TypeError):
        return [], None
    meta = res.get("meta") or {}
    stamps = res.get("timestamp") or []
    q = (res.get("indicators", {}).get("quote") or [{}])[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    bars = []
    for i, t in enumerate(stamps):
        try:
            cl = closes[i] if i < len(closes) else None
            if cl is None or float(cl) <= 0:
                continue
            cl_f = float(cl)
            op_f = float(opens[i]) if i < len(opens) and opens[i] is not None else cl_f
            hi_f = float(highs[i]) if i < len(highs) and highs[i] is not None else max(op_f, cl_f)
            lo_f = float(lows[i]) if i < len(lows) and lows[i] is not None else min(op_f, cl_f)
            vol_f = float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0
            rng = max(hi_f - lo_f, 1e-12)
            buy_share = max(0.0, min(1.0, (cl_f - lo_f) / rng)) if hi_f > lo_f else 0.5
            ts = datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            bars.append({
                "ts": ts,
                "open": op_f,
                "high": hi_f,
                "low": lo_f,
                "close": cl_f,
                "volume": vol_f,
                "buy_volume": vol_f * buy_share,
                "trades": 0,
            })
        except (ValueError, TypeError, IndexError):
            continue

    quote = None
    rmp = meta.get("regularMarketPrice")
    if rmp is not None and float(rmp) > 0:
        rmt = meta.get("regularMarketTime")
        ts_q = (
            datetime.fromtimestamp(int(rmt), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if rmt else (bars[-1]["ts"] if bars else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
        )
        px = bars[-1]["close"] if (bars and bars[-1]["ts"] > ts_q) else float(rmp)
        quote = {
            "asset": asset,
            "ts": max(ts_q, bars[-1]["ts"]) if bars else ts_q,
            "market": market,
            "source": "yahoo_1m",
            "last": px,
            "bid": None,
            "ask": None,
            "bid_qty": None,
            "ask_qty": None,
            "spread_bp": 0.0,
            "day_open": float(meta["regularMarketDayLow"]) if False else None,
            "day_high": float(meta["regularMarketDayHigh"]) if meta.get("regularMarketDayHigh") else None,
            "day_low": float(meta["regularMarketDayLow"]) if meta.get("regularMarketDayLow") else None,
            "day_vol": float(meta["regularMarketVolume"]) if meta.get("regularMarketVolume") else None,
            "waprice": None,
        }
    return bars, quote


# ---------------------------------------------------------------------------
# Persistence & Batch Streaming Refresh
# ---------------------------------------------------------------------------


def store_live_batch(
    bars_1m_by_asset: dict[str, list[dict]] | None = None,
    bars_1s_by_asset: dict[str, list[dict]] | None = None,
    quotes: list[dict] | None = None,
    db_path: str | None = None,
) -> dict[str, int]:
    """Persist `1m` bars, `1s` bars, and `live_quotes` atomically in `intraday.db`."""
    ensure_live_schema(db_path)
    n1m = n1s = nq = 0
    with _WRITE_LOCK, closing(connect_intraday(db_path, ro=False)) as con:
        if bars_1m_by_asset:
            rows_1m = [
                (a, b["ts"], b["open"], b["high"], b["low"], b["close"],
                 b.get("volume", 0.0), b.get("buy_volume", 0.0), b.get("trades", 0))
                for a, blist in bars_1m_by_asset.items()
                for b in blist
            ]
            if rows_1m:
                con.executemany(
                    "INSERT OR REPLACE INTO bars_1m "
                    "(asset, ts, open, high, low, close, volume, buy_volume, trades) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    rows_1m,
                )
                n1m = len(rows_1m)

        if bars_1s_by_asset:
            rows_1s = [
                (a, b["ts"], b["open"], b["high"], b["low"], b["close"],
                 b.get("volume", 0.0), b.get("buy_volume", 0.0), b.get("trades", 0))
                for a, blist in bars_1s_by_asset.items()
                for b in blist
            ]
            if rows_1s:
                con.executemany(
                    "INSERT OR REPLACE INTO bars_1s "
                    "(asset, ts, open, high, low, close, volume, buy_volume, trades) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    rows_1s,
                )
                n1s = len(rows_1s)
                # Trim 1s rolling buffer older than 6 hours to keep intraday.db lean
                cutoff_1s = (datetime.now(UTC) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
                con.execute("DELETE FROM bars_1s WHERE ts < ?", (cutoff_1s,))

        if quotes:
            q_rows = [
                (q["asset"], q["ts"], q.get("market"), q.get("source"), q.get("last"),
                 q.get("bid"), q.get("ask"), q.get("bid_qty"), q.get("ask_qty"),
                 q.get("spread_bp"), q.get("day_open"), q.get("day_high"),
                 q.get("day_low"), q.get("day_vol"), q.get("waprice"))
                for q in quotes if q and q.get("last")
            ]
            if q_rows:
                con.executemany(
                    "INSERT OR REPLACE INTO live_quotes "
                    "(asset, ts, market, source, last, bid, ask, bid_qty, ask_qty, "
                    "spread_bp, day_open, day_high, day_low, day_vol, waprice) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    q_rows,
                )
                nq = len(q_rows)
        con.commit()
    return {"bars_1m": n1m, "bars_1s": n1s, "quotes": nq}


def fetch_live_asset(
    asset: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
    http=None,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch `(bars_1m, bars_1s, quote)` for a single asset from its native exchange."""
    get = http or _default_http
    src, sym, mkt = classify_feed(asset)
    bars_1m: list[dict] = []
    bars_1s: list[dict] = []
    quote: dict | None = None

    if src == "binance":
        r1m = get(BINANCE_KLINES_URL.format(sym=sym, iv="1m", limit=min(1000, max(30, limit_1m))))
        if getattr(r1m, "status_code", 0) == 200:
            bars_1m = parse_binance_klines(r1m.json())
        if include_1s:
            r1s = get(BINANCE_KLINES_URL.format(sym=sym, iv="1s", limit=min(600, max(30, limit_1s))))
            if getattr(r1s, "status_code", 0) == 200:
                bars_1s = parse_binance_klines(r1s.json())
        if bars_1s or bars_1m:
            last_b = (bars_1s or bars_1m)[-1]
            quote = {
                "asset": asset,
                "ts": last_b["ts"],
                "market": "CRYPTO",
                "source": "binance_1s" if bars_1s else "binance_1m",
                "last": last_b["close"],
                "bid": None,
                "ask": None,
                "bid_qty": None,
                "ask_qty": None,
                "spread_bp": 0.0,
                "day_open": bars_1m[0]["open"] if bars_1m else None,
                "day_high": max(b["high"] for b in bars_1m) if bars_1m else None,
                "day_low": min(b["low"] for b in bars_1m) if bars_1m else None,
                "day_vol": sum(b["volume"] for b in bars_1m) if bars_1m else None,
                "waprice": None,
            }
        return bars_1m, bars_1s, quote

    if src == "moex":
        start_msk = (datetime.now(MOEX_TZ) - timedelta(days=3)).strftime("%Y-%m-%d")
        url_tpl = MOEX_INDEX_1M_URL if asset == "IMOEX" else MOEX_1M_URL
        r1m = get(url_tpl.format(sym=sym, start=start_msk, offset=0))
        if getattr(r1m, "status_code", 0) == 200:
            bars_1m = parse_moex_1m(r1m.json())[-limit_1m:]
        if include_1s and asset != "IMOEX":
            rtr = get(MOEX_TRADES_URL.format(sym=sym, limit=min(500, max(60, limit_1s * 3))))
            if getattr(rtr, "status_code", 0) == 200:
                bars_1s = parse_moex_trades_to_1s(rtr.json())[-limit_1s:]
        if bars_1s or bars_1m:
            last_b = (bars_1s or bars_1m)[-1]
            quote = {
                "asset": asset,
                "ts": last_b["ts"],
                "market": "RUS",
                "source": "moex_trades_1s" if bars_1s else "moex_1m",
                "last": last_b["close"],
                "bid": None,
                "ask": None,
                "bid_qty": None,
                "ask_qty": None,
                "spread_bp": 0.0,
                "day_open": None,
                "day_high": None,
                "day_low": None,
                "day_vol": None,
                "waprice": None,
            }
        return bars_1m, bars_1s, quote

    # Yahoo 1m (US, EU, FOREX, COMMOD, INDICES, ETFS)
    ry = get(YAHOO_1M_URL.format(sym=sym, rng="2d"))
    if getattr(ry, "status_code", 0) == 200:
        b1m, quote = parse_yahoo_1m(ry.json(), asset, mkt)
        bars_1m = b1m[-limit_1m:]
    return bars_1m, bars_1s, quote


def refresh_live_universe(
    assets: list[str],
    include_1s: bool = True,
    workers: int = 10,
    db_path: str | None = None,
    http=None,
) -> dict[str, int]:
    """Fast parallel refresh of Level-1 snapshots + `1m` / `1s` bars for `assets`."""
    import config

    get = http or _default_http
    quotes_map: dict[str, dict] = {}
    bars_1m_all: dict[str, list[dict]] = {}
    bars_1s_all: dict[str, list[dict]] = {}

    c_map = crypto_symbol_map()
    sym_to_crypto = {v: k for k, v in c_map.items()}
    moex_sec_to_asset = {
        config.FULL_ASSET_MAP.get(a, a): a for a in getattr(config, "MOEX_ASSETS", ())
    }

    want_crypto = any(a in c_map for a in assets)
    want_moex = any(a in getattr(config, "MOEX_ASSETS", ()) for a in assets)

    # 1. Instant whole-exchange Level-1 snapshots (1 request for all Crypto, 1 for all MOEX!)
    if want_crypto:
        try:
            rb = get(BINANCE_BOOK_ALL_URL)
            if getattr(rb, "status_code", 0) == 200:
                for q in parse_binance_book_tickers(rb.json(), sym_to_crypto):
                    quotes_map[q["asset"]] = q
        except Exception:
            pass

    if want_moex:
        try:
            rm = get(MOEX_SNAPSHOT_URL)
            if getattr(rm, "status_code", 0) == 200:
                for q in parse_moex_snapshot(rm.json(), moex_sec_to_asset):
                    quotes_map[q["asset"]] = q
        except Exception:
            pass

    # 2. Parallel 1m & 1s bar fetch for the requested active watch-universe
    unique_assets = list(dict.fromkeys(assets))
    if unique_assets:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(unique_assets)))) as ex:
            futs = {
                ex.submit(fetch_live_asset, a, include_1s=include_1s, http=get): a
                for a in unique_assets
            }
            for fut in as_completed(futs):
                a = futs[fut]
                try:
                    b1m, b1s, q = fut.result()
                    if b1m:
                        bars_1m_all[a] = b1m
                    if b1s:
                        bars_1s_all[a] = b1s
                    if q:
                        if a in quotes_map:
                            # Merge L1 bid/ask from batch snapshot with newest bar price if fresher
                            existing = quotes_map[a]
                            if q["ts"] > existing["ts"]:
                                existing["last"] = q["last"]
                                existing["ts"] = q["ts"]
                        else:
                            quotes_map[a] = q
                except Exception:
                    continue

    return store_live_batch(
        bars_1m_by_asset=bars_1m_all,
        bars_1s_by_asset=bars_1s_all,
        quotes=list(quotes_map.values()),
        db_path=db_path,
    )


def load_bars(asset: str, timeframe: str = "1m", limit: int = 180, db_path: str | None = None) -> list[dict]:
    """Read latest `1m` or `1s` bars for `asset` from `intraday.db` (read-only safe)."""
    table = "bars_1s" if timeframe == "1s" else "bars_1m"
    target = db_path or INTRADAY_DB
    if not os.path.exists(target):
        return []
    with closing(connect_intraday(target, ro=True)) as con:
        try:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not exists:
                return []
            rows = con.execute(
                f"SELECT ts, open, high, low, close, volume, buy_volume, trades "
                f"FROM {table} WHERE asset = ? ORDER BY ts DESC LIMIT ?",
                (asset, int(limit)),
            ).fetchall()
        except sqlite3.Error:
            return []
    rows.reverse()
    return [
        {
            "ts": r[0],
            "open": r[1],
            "high": r[2],
            "low": r[3],
            "close": r[4],
            "volume": r[5] or 0.0,
            "buy_volume": r[6] if r[6] is not None else 0.5 * (r[5] or 0.0),
            "trades": r[7] or 0,
        }
        for r in rows
    ]


def load_live_quotes(db_path: str | None = None) -> dict[str, dict]:
    """Read all cached `live_quotes` rows keyed by asset."""
    target = db_path or INTRADAY_DB
    if not os.path.exists(target):
        return {}
    with closing(connect_intraday(target, ro=True)) as con:
        try:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_quotes'"
            ).fetchone()
            if not exists:
                return {}
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM live_quotes").fetchall()
            return {r["asset"]: dict(r) for r in rows}
        except sqlite3.Error:
            return {}


# ---------------------------------------------------------------------------
# CLI Live Monitor & Top-Up Runner
# ---------------------------------------------------------------------------


def _format_cli_table(rows: list[dict]) -> str:
    hdr = (
        f"{'ASSET':<8} {'MKT':<6} {'SIDE':<5} {'LIVE VERDICT':<20} "
        f"{'LAST':>10} {'VWAP':>10} {'OFI':>6} {'WAIT_BP':>7} "
        f"{'ENTRY ZONE':>19} {'STOP':>10} {'TARGET':>10} {'FEED':<11}"
    )
    sep = "-" * len(hdr)
    lines = [sep, hdr, sep]
    for r in rows:
        side_s = "LONG" if r["side"] > 0 else "SHORT"
        ez = (
            f"{r['entry_low']:.4g}..{r['entry_high']:.4g}"
            if (r.get("entry_low") and r.get("entry_high"))
            else "-"
        )
        vwap_s = f"{r['vwap']:.5g}" if r.get("vwap") else "-"
        ofi_s = f"{r['ofi']:+.2f}" if r.get("ofi") is not None else "-"
        wbp_s = f"{r['wait_adv_bp']:+.1f}" if r.get("wait_adv_bp") is not None else "-"
        sl_s = f"{r['stop']:.5g}" if r.get("stop") else "-"
        tp_s = f"{r['target']:.5g}" if r.get("target") else "-"
        lines.append(
            f"{r['asset']:<8} {r['market']:<6} {side_s:<5} {r['live_verdict']:<20} "
            f"{r['price']:>10.5g} {vwap_s:>10} {ofi_s:>6} {wbp_s:>7} "
            f"{ez:>19} {sl_s:>10} {tp_s:>10} {r.get('feed_tf', '1m'):<11}"
        )
    lines.append(sep)
    return "\n".join(lines)


_LAST_PRUNE_TS = 0.0


def prune_old_intraday_data(
    db_path: str | None = None,
    keep_1s_days: int = 3,
    keep_1m_days: int = 30,
    keep_bandit_days: int = 30,
    force: bool = False,
) -> dict[str, int]:
    """Rotate old high-frequency ticks and bandit logs so `intraday.db` stays fast 24/7."""
    global _LAST_PRUNE_TS
    now_t = time.time()
    if not force and (now_t - _LAST_PRUNE_TS) < 12 * 3600:
        return {"bars_1s": 0, "bars_1m": 0, "bandit": 0}
    target = db_path or INTRADAY_DB
    if not os.path.exists(target):
        return {"bars_1s": 0, "bars_1m": 0, "bandit": 0}
    now = datetime.now(UTC)
    cut_1s = (now - timedelta(days=max(1, int(keep_1s_days)))).strftime("%Y-%m-%dT%H:%M:%SZ")
    cut_1m = (now - timedelta(days=max(3, int(keep_1m_days)))).strftime("%Y-%m-%dT%H:%M:%SZ")
    cut_bd = (now - timedelta(days=max(3, int(keep_bandit_days)))).strftime("%Y-%m-%dT%H:%M:%SZ")
    deleted = {"bars_1s": 0, "bars_1m": 0, "bandit": 0}
    with _WRITE_LOCK, closing(connect_intraday(target, ro=False)) as con:
        tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "bars_1s" in tbls:
            deleted["bars_1s"] = con.execute("DELETE FROM bars_1s WHERE ts < ?", (cut_1s,)).rowcount
        if "bars_1m" in tbls:
            deleted["bars_1m"] = con.execute("DELETE FROM bars_1m WHERE ts < ?", (cut_1m,)).rowcount
        if "live_bandit_log" in tbls:
            deleted["bandit"] = con.execute("DELETE FROM live_bandit_log WHERE recorded_at < ?", (cut_bd,)).rowcount
        con.execute("PRAGMA optimize")
        con.commit()
    _LAST_PRUNE_TS = now_t
    return deleted


def refresh_pending_signal_assets(
    db_path: str | None = None,
    max_assets: int = 8,
    http=None,
) -> int:
    """Targeted 1m bar refresh for matured (>15m old) pending signals when `/live` UI is closed."""
    target = db_path or INTRADAY_DB
    if not os.path.exists(target):
        return 0
    cutoff = (datetime.now(UTC) - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(connect_intraday(target, ro=True)) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_signals_log'").fetchone():
            return 0
        rows = con.execute(
            "SELECT DISTINCT asset FROM live_signals_log "
            "WHERE (hit_15m IS NULL OR hit_60m IS NULL) AND recorded_at <= ? "
            "ORDER BY id DESC LIMIT ?",
            (cutoff, int(max_assets)),
        ).fetchall()
    assets = [str(r[0]).upper() for r in rows if r and r[0]]
    if not assets:
        return 0
    refresh_live_universe(assets, include_1s=False, workers=min(4, len(assets)), db_path=target, http=http)
    return len(assets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atratus 1m/1s Live Intraday Feed & Execution Monitor")
    parser.add_argument("--monitor", action="store_true", help="Run continuous live console monitor")
    parser.add_argument("--once", action="store_true", help="Fetch once, evaluate live models, and print table")
    parser.add_argument("--top-up", action="store_true", help="Top up 1m/1s bars for active universe and reconcile")
    parser.add_argument("--reconcile", action="store_true", help="Reconcile logged live signals against 1m bars")
    parser.add_argument("--learn", action="store_true", help="Reconcile outcomes and update Trust-Region Online RL")
    parser.add_argument("--bootstrap-rl", action="store_true", help="Fast 100x accelerated Online RL training via causal 1m Experience Replay")
    parser.add_argument("--autolearn", action="store_true", help="Run autonomous local 24/7 feed + mistake-driven RL self-learning loop")
    parser.add_argument("--target-precision", type=float, default=90.0, help="Target OOS precision pct for adaptive RL controller (default 90.0)")
    parser.add_argument("--market", default="ALL", help="Filter by market (ALL, CRYPTO, RUS, US, EU, FOREX, COMMOD)")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds for --monitor / --autolearn")
    parser.add_argument("--limit", type=int, default=30, help="Max active assets to stream simultaneously")
    parser.add_argument("--telegram", action="store_true", help="Send fresh actionable Live RL signals to Telegram")
    args = parser.parse_args(argv)

    from core import live_rl_online as lro
    from core import live_trading as lt

    tp = max(65.0, min(98.0, float(args.target_precision)))

    if args.bootstrap_rl:
        t0 = time.time()
        res = lro.bootstrap_replay_from_bars(target_hit_pct=tp)
        rl = res.get("online_rl") or {}
        g = rl.get("global") or {}
        print(
            f"[Fast Replay RL] Generated {res.get('generated', 0)} causal 1m transitions across {res.get('assets', 0)} assets in {time.time() - t0:.1f}s | "
            f"Global: {g.get('status', 'ANCHOR')} n={g.get('n_eval', 0)} hit={g.get('hit_rate_pct', 0)}% -> OOS {g.get('oos_hit_pct', 0)}% "
            f"(min_score={g.get('min_score_thr', 62)}, min_ofi={g.get('min_ofi_thr', 0.04):.2f})"
        )
        return 0

    if args.reconcile or args.learn:
        rec = lt.reconcile_live_signals(target_hit_pct=tp)
        res = lro.update_online_rl_policies(target_hit_pct=tp)
        g = res["global"]
        print(
            f"[Online RL] Reconciled {rec} new outcomes | Total verified: {g['n_eval']} ({g.get('n_mistakes', 0)} misses) | "
            f"Global: {g['status']} hit={g['hit_rate_pct']}% -> OOS {g.get('oos_hit_pct', 0.0)}% (target {tp:.0f}%) | "
            f"min_score={g.get('min_score_thr', 62.0)}, min_ofi={g.get('min_ofi_thr', 0.04):.2f} | "
            f"blocked={res.get('blocked_sides', 0)} sides, {res.get('blocked_assets', 0)} assets"
        )
        return 0

    if args.autolearn:
        step_sec = max(30.0, float(args.interval) if args.interval != 5.0 else 60.0)
        print(
            f"Starting Atratus Autonomous Live RL Self-Learner (market={args.market}, "
            f"target_precision={tp:.0f}%, interval={step_sec:.0f}s, Ctrl+C to stop)...",
            flush=True,
        )
        cycle_idx = 0
        try:
            while True:
                cycle_idx += 1
                t0 = time.time()
                print(f"[Cycle #{cycle_idx}] Refreshing 1m/1s feeds & quotes ({args.market}, limit={args.limit})...", flush=True)
                snap = lt.build_live_board(
                    market=None if args.market.upper() == "ALL" else args.market.upper(),
                    limit=args.limit,
                    refresh_feeds=True,
                    target_precision=tp,
                )
                fs = snap.get("feed_stats") or {}
                rec = lt.reconcile_live_signals(target_hit_pct=tp)
                res = lro.update_online_rl_policies(target_hit_pct=tp)
                prune_old_intraday_data()
                g = res["global"]
                elapsed = time.time() - t0
                print(
                    f"[{snap['updated_at']} UTC | {elapsed:.1f}s] "
                    f"feeds: +1m={fs.get('bars_1m', 0)}, +1s={fs.get('bars_1s', 0)}, quotes={fs.get('quotes', 0)} | "
                    f"exec={snap['counts']['execute_now']} pull={snap['counts']['pullback_hit']} | rec=+{rec} | "
                    f"{res.get('summary') or g['status']}",
                    flush=True,
                )
                active_now = [
                    f"{r['asset']}({r['side_label']} {r['live_verdict']} {r['exec_score']:.0f})"
                    for r in (snap.get("rows") or [])
                    if r.get("live_verdict") in ("EXECUTE NOW", "PULLBACK HIT")
                ]
                if active_now:
                    print("  Active: " + ", ".join(active_now[:10]), flush=True)
                if args.telegram:
                    tg_res = lt.send_live_signals_telegram(
                        snap.get("rows") or [],
                        market=args.market,
                        updated_at=snap.get("updated_at"),
                    )
                    if tg_res.get("sent"):
                        print(f"  [Telegram] Sent {tg_res['sent']} live signal(s): {', '.join(tg_res['assets'])}", flush=True)
                    elif tg_res.get("error"):
                        print(f"  [Telegram] {tg_res['error']}", flush=True)
                time.sleep(max(5.0, step_sec - (time.time() - t0)))
        except KeyboardInterrupt:
            print("\nAutonomous RL self-learner stopped.")
        return 0

    def run_cycle():
        snap = lt.build_live_board(
            market=None if args.market.upper() == "ALL" else args.market.upper(),
            limit=args.limit,
            refresh_feeds=True,
            target_precision=tp,
        )
        lt.reconcile_live_signals(target_hit_pct=tp)
        if args.telegram:
            tg_res = lt.send_live_signals_telegram(
                snap.get("rows") or [],
                market=args.market,
                updated_at=snap.get("updated_at"),
            )
            if tg_res.get("sent"):
                print(f"[Telegram] Sent {tg_res['sent']} live signal(s): {', '.join(tg_res['assets'])}", flush=True)
            elif tg_res.get("error"):
                print(f"[Telegram] {tg_res['error']}", flush=True)
        return snap

    if args.top_up or args.once or not args.monitor:
        snap = run_cycle()
        print(
            f"[Live {snap['updated_at']}] Active watched: {len(snap['rows'])} | "
            f"Execute Now: {snap['counts']['execute_now']} | "
            f"Pullback Hit: {snap['counts']['pullback_hit']} | "
            f"Wait Pullback: {snap['counts']['wait_pullback']}"
        )
        print(_format_cli_table(snap["rows"]))
        return 0

    print(f"Starting Atratus Live Intraday Monitor (market={args.market}, interval={args.interval}s, Ctrl+C to stop)...")
    try:
        while True:
            t0 = time.time()
            snap = run_cycle()
            if sys.stdout.isatty():
                os.system("cls" if os.name == "nt" else "clear")
            print(
                f"ATRATUS LIVE TRADING MONITOR (1m / 1s)  |  UTC {snap['updated_at']}  |  "
                f"EXEC NOW: {snap['counts']['execute_now']}  |  PULLBACK HIT: {snap['counts']['pullback_hit']}  |  "
                f"WAIT: {snap['counts']['wait_pullback']}"
            )
            print(_format_cli_table(snap["rows"]))
            elapsed = time.time() - t0
            time.sleep(max(1.0, float(args.interval) - elapsed))
    except KeyboardInterrupt:
        print("\nLive monitor stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
