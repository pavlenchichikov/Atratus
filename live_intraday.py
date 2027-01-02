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
_LIVE_FETCH_POOL_LOCK = threading.Lock()
_LIVE_FETCH_POOL: ThreadPoolExecutor | None = None


def _get_live_fetch_pool(max_workers: int = 16) -> ThreadPoolExecutor:
    """Return persistent bounded worker pool so periodic refreshes do not churn OS threads."""
    global _LIVE_FETCH_POOL
    with _LIVE_FETCH_POOL_LOCK:
        if _LIVE_FETCH_POOL is None:
            cap = 12 if os.environ.get("ATRATUS_LOW_RAM") == "1" else 18
            _LIVE_FETCH_POOL = ThreadPoolExecutor(
                max_workers=max(2, min(cap, int(max_workers))),
                thread_name_prefix="live-fetch",
            )
        return _LIVE_FETCH_POOL

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines?symbol={sym}&interval={iv}&limit={limit}"
BINANCE_BOOK_ALL_URL = "https://api.binance.com/api/v3/ticker/bookTicker"

MOEX_SNAPSHOT_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities.json"
    "?iss.meta=off&iss.only=marketdata"
    "&marketdata.columns=SECID,LAST,BID,OFFER,SPREAD,UPDATETIME,SYSTIME,VOLTODAY,NUMTRADES,OPEN,HIGH,LOW,WAPRICE"
)
MOEX_1M_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
    "securities/{sym}/candles.json?iss.meta=off&interval=1&from={start}&iss.reverse=true&start={offset}"
)
MOEX_INDEX_1M_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/"
    "securities/{sym}/candles.json?iss.meta=off&interval=1&from={start}&iss.reverse=true&start={offset}"
)
MOEX_FORTS_SNAPSHOT_URL = (
    "https://iss.moex.com/iss/engines/futures/markets/forts/boards/RFUD/securities.json"
    "?iss.meta=off&iss.only=marketdata"
    "&marketdata.columns=SECID,LAST,BID,OFFER,SPREAD,UPDATETIME,SYSTIME,VOLTODAY,NUMTRADES,OPEN,HIGH,LOW,SETTLEPRICE"
)
MOEX_DYNAMIC_1M_URL = (
    "https://iss.moex.com/iss/engines/{eng}/markets/{mkt}/boards/{brd}/"
    "securities/{sym}/candles.json?iss.meta=off&interval=1&from={start}&iss.reverse=true&start={offset}"
)
MOEX_DYNAMIC_TRADES_URL = (
    "https://iss.moex.com/iss/engines/{eng}/markets/{mkt}/boards/{brd}/"
    "securities/{sym}/trades.json?iss.meta=off&reversed=1&limit={limit}"
)
MOEX_TRADES_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
    "securities/{sym}/trades.json?iss.meta=off&reversed=1&limit={limit}"
)

TINVEST_REST_BASE = "https://invest-public-api.tbank.ru/rest"
TINVEST_SHARES_URL = (
    f"{TINVEST_REST_BASE}/tinkoff.public.invest.api.contract.v1.InstrumentsService/Shares"
)
TINVEST_CANDLES_URL = (
    f"{TINVEST_REST_BASE}/tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles"
)
TINVEST_TRADES_URL = (
    f"{TINVEST_REST_BASE}/tinkoff.public.invest.api.contract.v1.MarketDataService/GetLastTrades"
)
TINVEST_ORDERBOOK_URL = (
    f"{TINVEST_REST_BASE}/tinkoff.public.invest.api.contract.v1.MarketDataService/GetOrderBook"
)
_TINVEST_UID_CACHE: dict[str, object] = {"ts": 0.0, "token": "", "map": {}}
_TINVEST_LOCK = threading.Lock()

FINAM_REST_BASE = "https://api.finam.ru/v1"
_FINAM_JWT_CACHE: dict[str, object] = {"ts": 0.0, "secret": "", "jwt": ""}
_FINAM_LOCK = threading.Lock()

ALOR_OAUTH_URL = "https://oauth.alor.ru/refresh"
ALOR_REST_BASE = "https://api.alor.ru/md/v2"
_ALOR_JWT_CACHE: dict[str, object] = {"ts": 0.0, "refresh": "", "jwt": ""}
_ALOR_LOCK = threading.Lock()

BCS_TOKEN_URL = (
    "https://be.broker.ru/trade-api-keycloak/realms/tradeapi/protocol/openid-connect/token"
)
BCS_MD_BASE = "https://be.broker.ru/trade-api-market-data-connector/api/v1"
_BCS_JWT_CACHE: dict[str, object] = {"ts": 0.0, "refresh": "", "jwt": ""}
_BCS_LOCK = threading.Lock()

_REALTIME_MOEX_PREFIXES = ("moex_apim", "tinvest", "finam", "alor", "bcs")
MOEX_APIM_HOST = "https://apim.moex.com"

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
    horizon_min     INTEGER DEFAULT 60,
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
            cache_kb = -4000 if os.environ.get("ATRATUS_LOW_RAM") == "1" else -32000
            con.execute(f"PRAGMA cache_size = {cache_kb}")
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
            if "horizon_min" not in cols:
                con.execute("ALTER TABLE live_signals_log ADD COLUMN horizon_min INTEGER DEFAULT 60")
            con.commit()
        except sqlite3.OperationalError:
            pass


def _default_http(url: str, timeout=(4, 10)):
    import net

    return net.http_get(url, route="auto", retries=1, timeout=timeout)


_CRYPTO_SYM_MAP_CACHE: dict[str, str] | None = None
_CLASSIFY_FEED_CACHE: dict[str, tuple[str, str, str]] = {}


def crypto_symbol_map() -> dict[str, str]:
    """Map Atratus CRYPTO asset tickers (e.g. BTC) to Binance USDT pair (e.g. BTCUSDT)."""
    global _CRYPTO_SYM_MAP_CACHE
    if _CRYPTO_SYM_MAP_CACHE is not None:
        return _CRYPTO_SYM_MAP_CACHE
    try:
        import crypto_perp_fetch

        _CRYPTO_SYM_MAP_CACHE = dict(crypto_perp_fetch.crypto_symbols())
        return _CRYPTO_SYM_MAP_CACHE
    except Exception:
        import config

        out = {}
        for a in config.ASSET_TYPES.get("CRYPTO", ()):
            raw = config.FULL_ASSET_MAP.get(a, a)
            base = raw.replace("-USD", "").replace("USD", "").upper()
            if base:
                out[a] = f"{base}USDT"
        _CRYPTO_SYM_MAP_CACHE = out
        return out


def classify_feed(asset: str) -> tuple[str, str, str]:
    """Return `(feed_source, vendor_symbol, market_group)` for an asset."""
    cached = _CLASSIFY_FEED_CACHE.get(asset)
    if cached is not None:
        return cached
    import config

    c_map = crypto_symbol_map()
    if asset in c_map:
        res = ("binance", c_map[asset], "CRYPTO")
        _CLASSIFY_FEED_CACHE[asset] = res
        return res
    if asset in getattr(config, "MOEX_ASSETS", ()):
        res = ("moex", config.FULL_ASSET_MAP.get(asset, asset), "RUS")
        _CLASSIFY_FEED_CACHE[asset] = res
        return res

    cme_set = set(getattr(config, "ASSET_TYPES", {}).get("CME FUTURES", ()))
    if asset in cme_set:
        sym = config.FULL_ASSET_MAP.get(asset, asset)
        if asset in ("EUR_F", "JPY_F", "GBP_F", "AUD_F", "CAD_F", "CHF_F", "NZD_F", "MXN_F"):
            res = ("yahoo", sym, "FOREX")
        elif asset in ("ZN_F", "ZB_F", "ZF_F", "ZT_F"):
            res = ("yahoo", sym, "ETFS")
        elif asset in ("BTC_F", "ETH_F"):
            res = ("yahoo", sym, "CRYPTO")
        elif asset in ("SIL_F", "MCL_F", "MHG_F"):
            res = ("yahoo", sym, "COMMOD")
        else:
            res = ("yahoo", sym, "INDICES")
        _CLASSIFY_FEED_CACHE[asset] = res
        return res
    tact_set = set(getattr(config, "ASSET_TYPES", {}).get("TACTICAL ETFS", ()))
    if asset in tact_set:
        res = ("yahoo", config.FULL_ASSET_MAP.get(asset, asset), "ETFS")
        _CLASSIFY_FEED_CACHE[asset] = res
        return res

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
    res = ("yahoo", config.FULL_ASSET_MAP.get(asset, asset), mkt)
    _CLASSIFY_FEED_CACHE[asset] = res
    return res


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


def _env_or_cfg(name: str, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        import config

        return str(getattr(config, name, default) or default).strip()
    except Exception:
        return default


def _tinvest_token() -> str:
    return _env_or_cfg("TINVEST_TOKEN")


def _broker_request(
    method: str,
    url: str,
    *,
    headers: dict | None = None,
    params: dict | None = None,
    json_body: dict | None = None,
    data: dict | None = None,
    timeout=(4, 10),
):
    """HTTP helper for Russian broker REST APIs with clean Russian CA SSL fallback."""
    import requests
    import urllib3

    try:
        return requests.request(
            method, url, headers=headers, params=params, json=json_body, data=data, timeout=timeout
        )
    except requests.exceptions.SSLError:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return requests.request(
            method,
            url,
            headers=headers,
            params=params,
            json=json_body,
            data=data,
            timeout=timeout,
            verify=False,
        )


def _tinvest_quotation(q: dict | None) -> float:
    """Convert T-Invest Quotation `{units, nano}` dict to float."""
    if not isinstance(q, dict):
        return 0.0
    try:
        return float(int(q.get("units") or 0)) + float(int(q.get("nano") or 0)) / 1e9
    except (ValueError, TypeError):
        return 0.0


def _tinvest_iso(ts_raw: str | None) -> str | None:
    if not ts_raw:
        return None
    s = str(ts_raw).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def parse_tinvest_candles(payload: dict) -> list[dict]:
    """Parse T-Invest `GetCandles` JSON response into `bars_1m` records."""
    candles = payload.get("candles") if isinstance(payload, dict) else None
    if not candles:
        return []
    out = []
    for c in candles:
        ts = _tinvest_iso(c.get("time"))
        if not ts:
            continue
        op = _tinvest_quotation(c.get("open"))
        hi = _tinvest_quotation(c.get("high"))
        lo = _tinvest_quotation(c.get("low"))
        cl = _tinvest_quotation(c.get("close"))
        try:
            vol = float(c.get("volume") or 0.0)
        except (ValueError, TypeError):
            vol = 0.0
        if cl <= 0:
            continue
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
    out.sort(key=lambda x: x["ts"])
    return out


def parse_tinvest_trades_to_1s(payload: dict) -> list[dict]:
    """Aggregate T-Invest `GetLastTrades` real-time tick tape into 1s OHLCV+OFI bars."""
    trades = payload.get("trades") if isinstance(payload, dict) else None
    if not trades:
        return []
    ticks = []
    for idx_i, tr in enumerate(trades):
        ts = _tinvest_iso(tr.get("time"))
        px = _tinvest_quotation(tr.get("price"))
        try:
            qty = float(tr.get("quantity") or 0.0)
        except (ValueError, TypeError):
            qty = 0.0
        if not ts or px <= 0 or qty <= 0:
            continue
        direction = str(tr.get("direction") or "").upper()
        ticks.append((ts, idx_i, px, qty, direction))
    ticks.sort(key=lambda x: (x[0], x[1]))
    buckets: dict[str, dict] = {}
    for ts, _i, px, qty, direction in ticks:
        if "BUY" in direction:
            buy_q = qty
        elif "SELL" in direction:
            buy_q = 0.0
        else:
            buy_q = 0.5 * qty
        b = buckets.get(ts)
        if b is None:
            buckets[ts] = {
                "ts": ts,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": qty,
                "buy_volume": buy_q,
                "trades": 1,
            }
        else:
            b["high"] = max(b["high"], px)
            b["low"] = min(b["low"], px)
            b["close"] = px
            b["volume"] += qty
            b["buy_volume"] += buy_q
            b["trades"] += 1
    return [buckets[k] for k in sorted(buckets)]


def parse_tinvest_orderbook(payload: dict, asset: str) -> dict | None:
    """Parse T-Invest `GetOrderBook` response into a Level-1 `live_quotes` record."""
    if not isinstance(payload, dict):
        return None
    bids = payload.get("bids") or []
    asks = payload.get("asks") or []
    last_px = _tinvest_quotation(payload.get("lastPrice"))
    bid = _tinvest_quotation(bids[0].get("price")) if bids else None
    ask = _tinvest_quotation(asks[0].get("price")) if asks else None
    bid_qty = float(bids[0].get("quantity") or 0.0) if bids else None
    ask_qty = float(asks[0].get("quantity") or 0.0) if asks else None
    if bid is not None and bid <= 0:
        bid = None
    if ask is not None and ask <= 0:
        ask = None
    if last_px <= 0:
        if bid and ask:
            last_px = 0.5 * (bid + ask)
        elif bid:
            last_px = bid
        elif ask:
            last_px = ask
        else:
            return None
    mid = 0.5 * (bid + ask) if (bid and ask) else last_px
    spread_bp = ((ask - bid) / mid * 10000.0) if (bid and ask and ask >= bid and mid > 0) else 0.0
    ts = (
        _tinvest_iso(payload.get("orderbookTs") or payload.get("lastPriceTs"))
        or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    return {
        "asset": asset,
        "ts": ts,
        "market": "RUS",
        "source": "tinvest_l1",
        "last": last_px,
        "bid": bid,
        "ask": ask,
        "bid_qty": bid_qty,
        "ask_qty": ask_qty,
        "spread_bp": round(spread_bp, 2),
        "day_open": None,
        "day_high": None,
        "day_low": None,
        "day_vol": None,
        "waprice": None,
    }


def _tinvest_post(url: str, body: dict, token: str, timeout=(4, 10)):
    """POST JSON to T-Invest REST API with clean Russian CA SSL fallback."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    return _broker_request("POST", url, headers=headers, json_body=body, timeout=timeout)


def _tinvest_uid_map(token: str) -> dict[str, str]:
    """Return cached `{MOEX_TICKER: instrument_uid}` map for TQBR shares."""
    now_t = time.time()
    with _TINVEST_LOCK:
        if (
            _TINVEST_UID_CACHE["token"] == token
            and _TINVEST_UID_CACHE["map"]
            and (now_t - float(_TINVEST_UID_CACHE["ts"])) < 21600.0
        ):
            return _TINVEST_UID_CACHE["map"]  # type: ignore[return-value]
    try:
        resp = _tinvest_post(TINVEST_SHARES_URL, {"instrumentStatus": "INSTRUMENT_STATUS_BASE"}, token)
        if getattr(resp, "status_code", 0) != 200:
            return {}
        data = resp.json()
        mapping: dict[str, str] = {}
        for inst in data.get("instruments") or []:
            ticker = str(inst.get("ticker") or "").upper()
            uid = str(inst.get("uid") or "")
            cc = str(inst.get("classCode") or "").upper()
            if not ticker or not uid:
                continue
            if cc == "TQBR" or ticker not in mapping:
                mapping[ticker] = uid
        with _TINVEST_LOCK:
            _TINVEST_UID_CACHE["ts"] = now_t
            _TINVEST_UID_CACHE["token"] = token
            _TINVEST_UID_CACHE["map"] = mapping
        return mapping
    except Exception:
        return {}


def fetch_tinvest_moex_asset(
    asset: str,
    sym: str,
    token: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch zero-delay MOEX `1m` candles, `1s` trades, and L1 orderbook from T-Invest REST API."""
    uid_map = _tinvest_uid_map(token)
    uid = uid_map.get(str(sym).upper()) or uid_map.get(str(asset).upper())
    if not uid:
        return [], [], None

    now = datetime.now(UTC)
    to_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    from_1m = (now - timedelta(hours=max(6, int(limit_1m / 30) + 4))).strftime("%Y-%m-%dT%H:%M:%SZ")
    bars_1m: list[dict] = []
    bars_1s: list[dict] = []
    quote: dict | None = None

    try:
        rc = _tinvest_post(
            TINVEST_CANDLES_URL,
            {"instrumentId": uid, "from": from_1m, "to": to_iso, "interval": "CANDLE_INTERVAL_1_MIN"},
            token,
        )
        if getattr(rc, "status_code", 0) == 200:
            bars_1m = parse_tinvest_candles(rc.json())[-limit_1m:]
    except Exception:
        pass

    if include_1s:
        try:
            from_1s = (now - timedelta(minutes=25)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rt = _tinvest_post(
                TINVEST_TRADES_URL,
                {"instrumentId": uid, "from": from_1s, "to": to_iso},
                token,
            )
            if getattr(rt, "status_code", 0) == 200:
                bars_1s = parse_tinvest_trades_to_1s(rt.json())[-limit_1s:]
        except Exception:
            pass

    try:
        ro = _tinvest_post(TINVEST_ORDERBOOK_URL, {"instrumentId": uid, "depth": 5}, token)
        if getattr(ro, "status_code", 0) == 200:
            quote = parse_tinvest_orderbook(ro.json(), asset)
    except Exception:
        pass

    if quote is None and (bars_1s or bars_1m):
        last_b = (bars_1s or bars_1m)[-1]
        quote = {
            "asset": asset,
            "ts": last_b["ts"],
            "market": "RUS",
            "source": "tinvest_1s" if bars_1s else "tinvest_1m",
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


def _dec_float(val) -> float:
    """Parse plain float/int/str or protobuf decimal wrapper `{"value": "280.5"}`."""
    if isinstance(val, dict):
        val = val.get("value")
    if val is None or val == "":
        return 0.0
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def _ts_to_iso_utc(raw) -> str | None:
    """Convert ISO-8601 string or Unix epoch (s/ms) into `YYYY-MM-DDTHH:MM:SSZ`."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        sec = float(raw)
        if sec > 1e12:
            sec /= 1000.0
        if sec <= 0:
            return None
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _tinvest_iso(str(raw))


def _make_l1_quote(
    asset: str,
    source: str,
    last_px: float,
    bid: float | None = None,
    ask: float | None = None,
    bid_qty: float | None = None,
    ask_qty: float | None = None,
    ts: str | None = None,
) -> dict | None:
    if bid is not None and bid <= 0:
        bid = None
    if ask is not None and ask <= 0:
        ask = None
    if last_px <= 0:
        if bid and ask:
            last_px = 0.5 * (bid + ask)
        elif bid:
            last_px = bid
        elif ask:
            last_px = ask
        else:
            return None
    mid = 0.5 * (bid + ask) if (bid and ask) else last_px
    spread_bp = ((ask - bid) / mid * 10000.0) if (bid and ask and ask >= bid and mid > 0) else 0.0
    return {
        "asset": asset,
        "ts": ts or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "market": "RUS",
        "source": source,
        "last": last_px,
        "bid": bid,
        "ask": ask,
        "bid_qty": bid_qty,
        "ask_qty": ask_qty,
        "spread_bp": round(spread_bp, 2),
        "day_open": None,
        "day_high": None,
        "day_low": None,
        "day_vol": None,
        "waprice": None,
    }


def _aggregate_ticks_1s(ticks: list[tuple[str, float, float, str]]) -> list[dict]:
    """Aggregate `(ts_utc, price, qty, side['B'|'S'|''])` ticks into 1-second OHLCV bars."""
    buckets: dict[str, dict] = {}
    for ts_utc, price, qty, side in ticks:
        buy_q = qty if side == "B" else (0.0 if side == "S" else 0.5 * qty)
        b = buckets.get(ts_utc)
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


# --- Finam Trade API (REST v1: https://api.finam.ru/v1) ---

def _finam_jwt(secret: str) -> str:
    now_t = time.time()
    with _FINAM_LOCK:
        if (
            _FINAM_JWT_CACHE["secret"] == secret
            and _FINAM_JWT_CACHE["jwt"]
            and (now_t - float(_FINAM_JWT_CACHE["ts"])) < 720.0
        ):
            return str(_FINAM_JWT_CACHE["jwt"])
    try:
        resp = _broker_request(
            "POST",
            f"{FINAM_REST_BASE}/sessions",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json_body={"secret": secret},
        )
        if getattr(resp, "status_code", 0) != 200:
            return ""
        jwt_tok = str((resp.json() or {}).get("token") or "").strip()
        if jwt_tok:
            with _FINAM_LOCK:
                _FINAM_JWT_CACHE["ts"] = now_t
                _FINAM_JWT_CACHE["secret"] = secret
                _FINAM_JWT_CACHE["jwt"] = jwt_tok
        return jwt_tok
    except Exception:
        return ""


def parse_finam_bars(payload: dict) -> list[dict]:
    """Parse Finam Trade API `/v1/instruments/{symbol}/bars` response into `bars_1m`."""
    bars = payload.get("bars") if isinstance(payload, dict) else None
    if not bars:
        return []
    out = []
    for c in bars:
        try:
            ts = _ts_to_iso_utc(c.get("timestamp") or c.get("time"))
            cl = _dec_float(c.get("close"))
            if not ts or cl <= 0:
                continue
            op = _dec_float(c.get("open")) or cl
            hi = _dec_float(c.get("high")) or max(op, cl)
            lo = _dec_float(c.get("low")) or min(op, cl)
            vol = max(0.0, _dec_float(c.get("volume")))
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
        except (ValueError, TypeError):
            continue
    out.sort(key=lambda x: x["ts"])
    return out


def parse_finam_trades_to_1s(payload: dict) -> list[dict]:
    """Aggregate Finam `/v1/instruments/{symbol}/trades/latest` ticks into 1-second OHLCV."""
    trades = payload.get("trades") if isinstance(payload, dict) else None
    if not trades:
        return []
    ticks: list[tuple[str, float, float, str]] = []
    for t in trades:
        try:
            ts = _ts_to_iso_utc(t.get("timestamp") or t.get("time"))
            px = _dec_float(t.get("price"))
            qty = _dec_float(t.get("size") if "size" in t else t.get("quantity"))
            if not ts or px <= 0 or qty <= 0:
                continue
            raw_side = str(t.get("side") or t.get("buy_sell") or "").upper()
            side = "B" if "BUY" in raw_side else ("S" if "SELL" in raw_side else "")
            ticks.append((ts, px, qty, side))
        except (ValueError, TypeError):
            continue
    ticks.sort(key=lambda x: x[0])
    return _aggregate_ticks_1s(ticks)


def parse_finam_orderbook(payload: dict, asset: str) -> dict | None:
    """Parse Finam `/v1/instruments/{symbol}/orderbook` or `/quotes/latest` into L1 quote."""
    if not isinstance(payload, dict):
        return None
    ob = payload.get("orderbook") if isinstance(payload.get("orderbook"), dict) else payload
    quote_obj = payload.get("quote") if isinstance(payload.get("quote"), dict) else payload
    rows = ob.get("rows") or []
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    bid = ask = bid_qty = ask_qty = None
    if bids:
        bid = _dec_float(bids[0].get("price"))
        bid_qty = _dec_float(bids[0].get("quantity") or bids[0].get("buy_size"))
    if asks:
        ask = _dec_float(asks[0].get("price"))
        ask_qty = _dec_float(asks[0].get("quantity") or asks[0].get("sell_size"))
    if rows and (bid is None or ask is None):
        b_rows = [r for r in rows if _dec_float(r.get("buy_size")) > 0]
        a_rows = [r for r in rows if _dec_float(r.get("sell_size")) > 0]
        if b_rows:
            best_b = max(b_rows, key=lambda r: _dec_float(r.get("price")))
            bid = _dec_float(best_b.get("price"))
            bid_qty = _dec_float(best_b.get("buy_size"))
        if a_rows:
            best_a = min(a_rows, key=lambda r: _dec_float(r.get("price")))
            ask = _dec_float(best_a.get("price"))
            ask_qty = _dec_float(best_a.get("sell_size"))
    if bid is None:
        bid = _dec_float(quote_obj.get("bid")) or None
    if ask is None:
        ask = _dec_float(quote_obj.get("ask")) or None
    last_px = _dec_float(quote_obj.get("last"))
    ts = _ts_to_iso_utc(quote_obj.get("timestamp") or ob.get("timestamp"))
    return _make_l1_quote(asset, "finam_l1", last_px, bid, ask, bid_qty, ask_qty, ts)


def fetch_finam_moex_asset(
    asset: str,
    sym: str,
    secret: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch zero-delay MOEX `1m` bars, `1s` trades, and L1 orderbook from Finam Trade API."""
    from urllib.parse import quote as urlquote

    jwt_tok = _finam_jwt(secret)
    if not jwt_tok:
        return [], [], None
    headers = {"Authorization": f"Bearer {jwt_tok}", "Accept": "application/json"}
    symbol_enc = urlquote(f"{str(sym).upper()}@MISX", safe="")
    now = datetime.now(UTC)
    to_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    from_1m = (now - timedelta(hours=max(6, int(limit_1m / 30) + 4))).strftime("%Y-%m-%dT%H:%M:%SZ")
    bars_1m: list[dict] = []
    bars_1s: list[dict] = []
    quote: dict | None = None

    try:
        rc = _broker_request(
            "GET",
            f"{FINAM_REST_BASE}/instruments/{symbol_enc}/bars",
            headers=headers,
            params={
                "timeframe": "TIME_FRAME_M1",
                "interval.start_time": from_1m,
                "interval.end_time": to_iso,
            },
        )
        if getattr(rc, "status_code", 0) == 200:
            bars_1m = parse_finam_bars(rc.json())[-limit_1m:]
    except Exception:
        pass

    if include_1s:
        try:
            rt = _broker_request(
                "GET",
                f"{FINAM_REST_BASE}/instruments/{symbol_enc}/trades/latest",
                headers=headers,
            )
            if getattr(rt, "status_code", 0) == 200:
                bars_1s = parse_finam_trades_to_1s(rt.json())[-limit_1s:]
        except Exception:
            pass

    try:
        ro = _broker_request(
            "GET", f"{FINAM_REST_BASE}/instruments/{symbol_enc}/orderbook", headers=headers
        )
        if getattr(ro, "status_code", 0) == 200:
            quote = parse_finam_orderbook(ro.json(), asset)
    except Exception:
        pass

    if quote is None:
        try:
            rq = _broker_request(
                "GET", f"{FINAM_REST_BASE}/instruments/{symbol_enc}/quotes/latest", headers=headers
            )
            if getattr(rq, "status_code", 0) == 200:
                quote = parse_finam_orderbook(rq.json(), asset)
        except Exception:
            pass

    if quote is None and (bars_1s or bars_1m):
        last_b = (bars_1s or bars_1m)[-1]
        quote = _make_l1_quote(
            asset, "finam_1s" if bars_1s else "finam_1m", last_b["close"], ts=last_b["ts"]
        )
    return bars_1m, bars_1s, quote


# --- Alor OpenAPI (REST v2: https://api.alor.ru/md/v2) ---

def _alor_jwt(refresh_token: str) -> str:
    now_t = time.time()
    with _ALOR_LOCK:
        if (
            _ALOR_JWT_CACHE["refresh"] == refresh_token
            and _ALOR_JWT_CACHE["jwt"]
            and (now_t - float(_ALOR_JWT_CACHE["ts"])) < 1200.0
        ):
            return str(_ALOR_JWT_CACHE["jwt"])
    try:
        resp = _broker_request(
            "POST",
            ALOR_OAUTH_URL,
            params={"token": refresh_token},
            headers={"Accept": "application/json"},
        )
        if getattr(resp, "status_code", 0) != 200:
            return ""
        jwt_tok = str((resp.json() or {}).get("AccessToken") or "").strip()
        if jwt_tok:
            with _ALOR_LOCK:
                _ALOR_JWT_CACHE["ts"] = now_t
                _ALOR_JWT_CACHE["refresh"] = refresh_token
                _ALOR_JWT_CACHE["jwt"] = jwt_tok
        return jwt_tok
    except Exception:
        return ""


def parse_alor_history(payload: dict) -> list[dict]:
    """Parse Alor `/md/v2/history` JSON response into `bars_1m` records."""
    rows = payload.get("history") if isinstance(payload, dict) else None
    if not rows:
        return []
    out = []
    for c in rows:
        try:
            ts = _ts_to_iso_utc(c.get("time"))
            cl = float(c.get("close") or 0.0)
            if not ts or cl <= 0:
                continue
            op = float(c.get("open") or cl)
            hi = float(c.get("high") or max(op, cl))
            lo = float(c.get("low") or min(op, cl))
            vol = max(0.0, float(c.get("volume") or 0.0))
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
        except (ValueError, TypeError):
            continue
    out.sort(key=lambda x: x["ts"])
    return out


def parse_alor_trades_to_1s(payload) -> list[dict]:
    """Aggregate Alor `/md/v2/Securities/MOEX/{sym}/alltrades` ticks into 1-second OHLCV."""
    rows = payload if isinstance(payload, list) else (
        payload.get("list") or payload.get("trades") if isinstance(payload, dict) else []
    )
    if not rows:
        return []
    ticks: list[tuple[str, float, float, str]] = []
    for t in rows:
        try:
            ts = _ts_to_iso_utc(t.get("timestamp") or t.get("time"))
            px = float(t.get("price") or 0.0)
            qty = float(t.get("qty") or t.get("volume") or 0.0)
            if not ts or px <= 0 or qty <= 0:
                continue
            raw_side = str(t.get("side") or "").lower()
            side = "B" if raw_side == "buy" else ("S" if raw_side == "sell" else "")
            ticks.append((ts, px, qty, side))
        except (ValueError, TypeError):
            continue
    ticks.sort(key=lambda x: x[0])
    return _aggregate_ticks_1s(ticks)


def parse_alor_orderbook(payload: dict, asset: str) -> dict | None:
    """Parse Alor `/md/v2/orderbooks/MOEX/{sym}` into a normalized L1 quote."""
    if not isinstance(payload, dict):
        return None
    bids = payload.get("bids") or []
    asks = payload.get("asks") or []
    bid = float(bids[0].get("price") or 0.0) if bids else None
    ask = float(asks[0].get("price") or 0.0) if asks else None
    bid_qty = float(bids[0].get("volume") or bids[0].get("qty") or 0.0) if bids else None
    ask_qty = float(asks[0].get("volume") or asks[0].get("qty") or 0.0) if asks else None
    ts = _ts_to_iso_utc(payload.get("ms_timestamp") or payload.get("timestamp"))
    return _make_l1_quote(asset, "alor_l1", 0.0, bid, ask, bid_qty, ask_qty, ts)


def fetch_alor_moex_asset(
    asset: str,
    sym: str,
    refresh_token: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch zero-delay MOEX `1m` bars, `1s` trades, and L1 orderbook from Alor OpenAPI."""
    jwt_tok = _alor_jwt(refresh_token)
    if not jwt_tok:
        return [], [], None
    headers = {"Authorization": f"Bearer {jwt_tok}", "Accept": "application/json"}
    sym_u = str(sym).upper()
    now_ts = int(time.time())
    from_ts = now_ts - max(6, int(limit_1m / 30) + 4) * 3600
    bars_1m: list[dict] = []
    bars_1s: list[dict] = []
    quote: dict | None = None

    try:
        rc = _broker_request(
            "GET",
            f"{ALOR_REST_BASE}/history",
            headers=headers,
            params={
                "exchange": "MOEX",
                "symbol": sym_u,
                "tf": "60",
                "from": from_ts,
                "to": now_ts,
                "instrumentGroup": "TQBR",
                "format": "Simple",
            },
        )
        if getattr(rc, "status_code", 0) == 200:
            bars_1m = parse_alor_history(rc.json())[-limit_1m:]
    except Exception:
        pass

    if include_1s:
        try:
            rt = _broker_request(
                "GET",
                f"{ALOR_REST_BASE}/Securities/MOEX/{sym_u}/alltrades",
                headers=headers,
                params={"instrumentGroup": "TQBR", "take": min(500, max(60, limit_1s * 3)), "descending": "true"},
            )
            if getattr(rt, "status_code", 0) == 200:
                bars_1s = parse_alor_trades_to_1s(rt.json())[-limit_1s:]
        except Exception:
            pass

    try:
        ro = _broker_request(
            "GET",
            f"{ALOR_REST_BASE}/orderbooks/MOEX/{sym_u}",
            headers=headers,
            params={"depth": 5, "instrumentGroup": "TQBR", "format": "Simple"},
        )
        if getattr(ro, "status_code", 0) == 200:
            quote = parse_alor_orderbook(ro.json(), asset)
    except Exception:
        pass

    if quote is None and (bars_1s or bars_1m):
        last_b = (bars_1s or bars_1m)[-1]
        quote = _make_l1_quote(
            asset, "alor_1s" if bars_1s else "alor_1m", last_b["close"], ts=last_b["ts"]
        )
    return bars_1m, bars_1s, quote


# --- BCS Trade API (REST v1: https://be.broker.ru) ---

def _bcs_jwt(refresh_token: str) -> str:
    now_t = time.time()
    with _BCS_LOCK:
        if (
            _BCS_JWT_CACHE["refresh"] == refresh_token
            and _BCS_JWT_CACHE["jwt"]
            and (now_t - float(_BCS_JWT_CACHE["ts"])) < 1200.0
        ):
            return str(_BCS_JWT_CACHE["jwt"])
    try:
        resp = _broker_request(
            "POST",
            BCS_TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            data={
                "client_id": "trade-api-read",
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
        )
        if getattr(resp, "status_code", 0) != 200:
            return ""
        jwt_tok = str((resp.json() or {}).get("access_token") or "").strip()
        if jwt_tok:
            with _BCS_LOCK:
                _BCS_JWT_CACHE["ts"] = now_t
                _BCS_JWT_CACHE["refresh"] = refresh_token
                _BCS_JWT_CACHE["jwt"] = jwt_tok
        return jwt_tok
    except Exception:
        return ""


def parse_bcs_candles(payload) -> list[dict]:
    """Parse BCS `/candles-chart` JSON response into `bars_1m` records."""
    rows = payload.get("bars") or payload.get("candles") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return []
    out = []
    for c in rows:
        try:
            ts = _ts_to_iso_utc(c.get("dateTime") or c.get("time") or c.get("timestamp"))
            cl = float(c.get("close") or 0.0)
            if not ts or cl <= 0:
                continue
            op = float(c.get("open") or cl)
            hi = float(c.get("high") or max(op, cl))
            lo = float(c.get("low") or min(op, cl))
            vol = max(0.0, float(c.get("volume") or 0.0))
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
        except (ValueError, TypeError):
            continue
    out.sort(key=lambda x: x["ts"])
    return out


def parse_bcs_quote(payload, asset: str) -> dict | None:
    """Parse BCS `/quotes` JSON response into a normalized L1 quote."""
    rows = payload.get("quotes") if isinstance(payload, dict) else payload
    if isinstance(rows, list):
        item = rows[0] if rows else None
    elif isinstance(payload, dict):
        item = payload
    else:
        item = None
    if not isinstance(item, dict):
        return None
    last_px = float(item.get("last") or item.get("lastPrice") or item.get("close") or 0.0)
    bid = float(item.get("bid") or 0.0) or None
    ask = float(item.get("ask") or item.get("offer") or 0.0) or None
    ts = _ts_to_iso_utc(item.get("dateTime") or item.get("time") or item.get("timestamp"))
    return _make_l1_quote(asset, "bcs_l1", last_px, bid, ask, None, None, ts)


def fetch_bcs_moex_asset(
    asset: str,
    sym: str,
    refresh_token: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch zero-delay MOEX `1m` bars and L1 quote from BCS Trade API."""
    del include_1s, limit_1s
    jwt_tok = _bcs_jwt(refresh_token)
    if not jwt_tok:
        return [], [], None
    headers = {
        "Authorization": f"Bearer {jwt_tok}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    sym_u = str(sym).upper()
    now = datetime.now(UTC)
    to_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    from_1m = (now - timedelta(hours=max(6, int(limit_1m / 30) + 4))).strftime("%Y-%m-%dT%H:%M:%SZ")
    bars_1m: list[dict] = []
    quote: dict | None = None

    try:
        rc = _broker_request(
            "GET",
            f"{BCS_MD_BASE}/candles-chart",
            headers=headers,
            params={
                "classCode": "TQBR",
                "ticker": sym_u,
                "timeFrame": "M1",
                "startDate": from_1m,
                "endDate": to_iso,
            },
        )
        if getattr(rc, "status_code", 0) == 200:
            bars_1m = parse_bcs_candles(rc.json())[-limit_1m:]
    except Exception:
        pass

    try:
        rq = _broker_request(
            "POST",
            f"{BCS_MD_BASE}/quotes",
            headers=headers,
            json_body={"instruments": [{"ticker": sym_u, "classCode": "TQBR"}]},
        )
        if getattr(rq, "status_code", 0) == 200:
            quote = parse_bcs_quote(rq.json(), asset)
    except Exception:
        pass

    if quote is None and bars_1m:
        last_b = bars_1m[-1]
        quote = _make_l1_quote(asset, "bcs_1m", last_b["close"], ts=last_b["ts"])
    return bars_1m, [], quote


def _moex_apim_url(iss_url: str) -> str:
    """Rewrite a public `iss.moex.com` URL to the authenticated `apim.moex.com` gateway."""
    return iss_url.replace("https://iss.moex.com", MOEX_APIM_HOST, 1)


def fetch_moex_apim_asset(
    asset: str,
    sym: str,
    api_key: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Fetch zero-delay MOEX `1m` candles & `1s` trades via paid MOEX ISS / AlgoPack API key."""
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    start_msk = (datetime.now(MOEX_TZ) - timedelta(days=3)).strftime("%Y-%m-%d")
    url_tpl = MOEX_INDEX_1M_URL if asset == "IMOEX" else MOEX_1M_URL
    bars_1m: list[dict] = []
    bars_1s: list[dict] = []
    quote: dict | None = None

    try:
        r1m = _broker_request(
            "GET",
            _moex_apim_url(url_tpl.format(sym=sym, start=start_msk, offset=0)),
            headers=headers,
        )
        if getattr(r1m, "status_code", 0) == 200:
            bars_1m = parse_moex_1m(r1m.json())[-limit_1m:]
    except Exception:
        pass

    if include_1s and asset != "IMOEX":
        try:
            rtr = _broker_request(
                "GET",
                _moex_apim_url(MOEX_TRADES_URL.format(sym=sym, limit=min(500, max(60, limit_1s * 3)))),
                headers=headers,
            )
            if getattr(rtr, "status_code", 0) == 200:
                bars_1s = parse_moex_trades_to_1s(rtr.json())[-limit_1s:]
        except Exception:
            pass

    if bars_1s or bars_1m:
        last_b = (bars_1s or bars_1m)[-1]
        quote = _make_l1_quote(
            asset,
            "moex_apim_1s" if bars_1s else "moex_apim_1m",
            last_b["close"],
            ts=last_b["ts"],
        )
    return bars_1m, bars_1s, quote


def _moex_provider_order() -> list[str]:
    """Return ordered list of enabled real-time MOEX providers based on `MOEX_LIVE_PROVIDER`."""
    pref = _env_or_cfg("MOEX_LIVE_PROVIDER", "auto").lower()
    if pref in ("moex_iss", "iss", "off", "none"):
        return []
    all_providers = ["moex_apim", "tinvest", "finam", "alor", "bcs"]
    if pref in ("apim", "moex", "algopack"):
        pref = "moex_apim"
    if pref in all_providers:
        return [pref] + [p for p in all_providers if p != pref]
    return all_providers


def fetch_realtime_moex_asset(
    asset: str,
    sym: str,
    include_1s: bool = True,
    limit_1m: int = 180,
    limit_1s: int = 120,
) -> tuple[list[dict], list[dict], dict | None]:
    """Try configured zero-delay MOEX APIs in priority order with automatic failover."""
    dispatch = {
        "moex_apim": ("MOEX_API_KEY", fetch_moex_apim_asset),
        "tinvest": ("TINVEST_TOKEN", fetch_tinvest_moex_asset),
        "finam": ("FINAM_API_SECRET", fetch_finam_moex_asset),
        "alor": ("ALOR_REFRESH_TOKEN", fetch_alor_moex_asset),
        "bcs": ("BCS_REFRESH_TOKEN", fetch_bcs_moex_asset),
    }
    for prov in _moex_provider_order():
        if asset == "IMOEX" and prov != "moex_apim":
            continue
        env_key, fn = dispatch[prov]
        tok = _env_or_cfg(env_key)
        if not tok:
            continue
        b1m, b1s, q = fn(
            asset, sym, tok, include_1s=include_1s, limit_1m=limit_1m, limit_1s=limit_1s
        )
        if b1m or b1s or q:
            return b1m, b1s, q
    return [], [], None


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
            systime_raw = str(row[idx.get("SYSTIME", -1)] or "").strip() if "SYSTIME" in idx else ""
            upd = str(row[idx.get("UPDATETIME", -1)] or "").strip() if "UPDATETIME" in idx else ""
            ts_utc = ""
            if len(systime_raw) >= 19 and systime_raw[4] == "-" and systime_raw[10] == " ":
                try:
                    dt_msk = datetime.strptime(systime_raw[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=MOEX_TZ)
                    ts_utc = dt_msk.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                except ValueError:
                    ts_utc = ""
            if not ts_utc and len(upd) == 8 and ":" in upd:
                dt_msk = datetime.strptime(f"{day_str} {upd}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=MOEX_TZ)
                if today_msk is None:
                    now_msk = datetime.now(MOEX_TZ)
                    # Roll back overnight/holiday UPDATETIME so previous-session quotes are never stamped in the future
                    while dt_msk > now_msk + timedelta(minutes=5):
                        dt_msk -= timedelta(days=1)
                ts_utc = dt_msk.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if not ts_utc:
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
                "waprice": (
                    float(row[idx["WAPRICE"]])
                    if idx.get("WAPRICE") is not None and row[idx["WAPRICE"]] is not None
                    else (
                        float(row[idx["SETTLEPRICE"]])
                        if idx.get("SETTLEPRICE") is not None and row[idx["SETTLEPRICE"]] is not None
                        else None
                    )
                ),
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

    by_min: dict[str, dict] = {}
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
            t_min = (int(t) // 60) * 60
            ts = datetime.fromtimestamp(t_min, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            cur = by_min.get(ts)
            if cur is None:
                rng = max(hi_f - lo_f, 1e-12)
                buy_share = max(0.0, min(1.0, (cl_f - lo_f) / rng)) if hi_f > lo_f else 0.5
                by_min[ts] = {
                    "ts": ts,
                    "open": op_f,
                    "high": hi_f,
                    "low": lo_f,
                    "close": cl_f,
                    "volume": vol_f,
                    "buy_volume": vol_f * buy_share,
                    "trades": 0,
                }
            else:
                cur["high"] = max(cur["high"], hi_f)
                cur["low"] = min(cur["low"], lo_f)
                cur["close"] = cl_f
                cur["volume"] = max(vol_f, cur["volume"])
                rng = max(cur["high"] - cur["low"], 1e-12)
                buy_share = max(0.0, min(1.0, (cur["close"] - cur["low"]) / rng)) if cur["high"] > cur["low"] else 0.5
                cur["buy_volume"] = cur["volume"] * buy_share
        except (ValueError, TypeError, IndexError):
            continue
    bars = [by_min[k] for k in sorted(by_min.keys())]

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
            merged_1m: dict[tuple[str, str], list] = {}
            for a, blist in bars_1m_by_asset.items():
                for b in blist:
                    ts_s = str(b["ts"])
                    if len(ts_s) >= 19 and ts_s[10] == "T" and ts_s.endswith("Z"):
                        ts_s = ts_s[:17] + "00Z"
                    op_v = float(b["open"])
                    hi_v = float(b["high"])
                    lo_v = float(b["low"])
                    cl_v = float(b["close"])
                    vl_v = float(b.get("volume", 0.0) or 0.0)
                    bv_v = float(b.get("buy_volume", 0.0) or 0.0)
                    tr_v = int(b.get("trades", 0) or 0)
                    key = (str(a), ts_s)
                    cur = merged_1m.get(key)
                    if cur is None:
                        merged_1m[key] = [str(a), ts_s, op_v, hi_v, lo_v, cl_v, vl_v, bv_v, tr_v]
                    else:
                        cur[3] = max(cur[3], hi_v)
                        cur[4] = min(cur[4], lo_v)
                        cur[5] = cl_v
                        if vl_v >= cur[6]:
                            cur[6] = vl_v
                            cur[7] = bv_v
                        cur[8] = max(cur[8], tr_v)
            rows_1m = [tuple(merged_1m[k]) for k in sorted(merged_1m.keys())]
            if rows_1m:
                con.executemany(
                    "INSERT INTO bars_1m "
                    "(asset, ts, open, high, low, close, volume, buy_volume, trades) "
                    "VALUES (?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(asset, ts) DO UPDATE SET "
                    "high = MAX(bars_1m.high, excluded.high), "
                    "low = MIN(bars_1m.low, excluded.low), "
                    "close = excluded.close, "
                    "volume = MAX(bars_1m.volume, excluded.volume), "
                    "buy_volume = CASE WHEN excluded.volume >= bars_1m.volume "
                    "THEN excluded.buy_volume ELSE bars_1m.buy_volume END, "
                    "trades = MAX(bars_1m.trades, excluded.trades)",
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


def deduplicate_bars_1m(db_path: str | None = None) -> dict[str, int]:
    """Merge sub-minute `bars_1m` rows (`sec != '00'`) into exact `:00Z` minute candles."""
    ensure_live_schema(db_path)
    n_del = 0
    n_merged = 0
    with _WRITE_LOCK, closing(connect_intraday(db_path, ro=False)) as con:
        sub_assets = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT asset FROM bars_1m WHERE SUBSTR(ts, 18, 2) != '00'"
            ).fetchall()
        ]
        for asset in sub_assets:
            sub_mins = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT SUBSTR(ts, 1, 16) FROM bars_1m "
                    "WHERE asset = ? AND SUBSTR(ts, 18, 2) != '00'",
                    (asset,),
                ).fetchall()
            ]
            if not sub_mins:
                continue
            sub_min_set = set(sub_mins)
            min_prefix = min(sub_mins) + ":00Z"
            max_prefix = max(sub_mins) + ":59Z"
            rows = con.execute(
                "SELECT ts, open, high, low, close, volume, buy_volume, trades "
                "FROM bars_1m WHERE asset = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC",
                (asset, min_prefix, max_prefix),
            ).fetchall()
            grouped: dict[str, list] = {}
            for ts_r, op_r, hi_r, lo_r, cl_r, vl_r, bv_r, tr_r in rows:
                mk = str(ts_r)[:16]
                if mk not in sub_min_set:
                    continue
                op_v = float(op_r or cl_r or 0.0)
                hi_v = float(hi_r or cl_r or 0.0)
                lo_v = float(lo_r or cl_r or 0.0)
                cl_v = float(cl_r or 0.0)
                vl_v = float(vl_r or 0.0)
                bv_v = float(bv_r or 0.0)
                tr_v = int(tr_r or 0)
                if mk not in grouped:
                    grouped[mk] = [asset, mk + ":00Z", op_v, hi_v, lo_v, cl_v, vl_v, bv_v, tr_v]
                else:
                    cur = grouped[mk]
                    cur[3] = max(cur[3], hi_v)
                    cur[4] = min(cur[4], lo_v)
                    cur[5] = cl_v
                    if vl_v >= cur[6]:
                        cur[6] = vl_v
                        cur[7] = bv_v
                    cur[8] = max(cur[8], tr_v)
            del_cur = con.execute(
                "DELETE FROM bars_1m WHERE asset = ? AND SUBSTR(ts, 18, 2) != '00'",
                (asset,),
            )
            n_del += max(0, int(del_cur.rowcount or 0))
            if grouped:
                merged_rows = [tuple(grouped[k]) for k in sorted(grouped.keys())]
                con.executemany(
                    "INSERT OR REPLACE INTO bars_1m "
                    "(asset, ts, open, high, low, close, volume, buy_volume, trades) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    merged_rows,
                )
                n_merged += len(merged_rows)
        remaining = int(
            con.execute(
                "SELECT COUNT(*) FROM bars_1m WHERE SUBSTR(ts, 18, 2) != '00'"
            ).fetchone()[0]
            or 0
        )
        con.commit()
    return {"subminute_deleted": n_del, "minutes_merged": n_merged, "remaining": remaining}


def fetch_live_asset(
    asset: str,
    include_1s: bool = True,
    limit_1m: int = 360,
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
        # Prefer zero-delay MOEX APIs (MOEX AlgoPack / T-Invest / Finam / Alor / BCS) when configured
        if http is None or http is _default_http:
            rt_1m, rt_1s, rt_q = fetch_realtime_moex_asset(
                asset, sym, include_1s=include_1s, limit_1m=limit_1m, limit_1s=limit_1s
            )
            if rt_1m or rt_1s or rt_q:
                return rt_1m, rt_1s, rt_q

        start_msk = (datetime.now(MOEX_TZ) - timedelta(days=3)).strftime("%Y-%m-%d")
        import config

        eng, mkt_m, brd = config.moex_iss_board(sym)
        if eng == "stock" and mkt_m == "shares":
            url_1m = MOEX_1M_URL.format(sym=sym, start=start_msk, offset=0)
        elif eng == "stock" and mkt_m == "index" and asset == "IMOEX":
            url_1m = MOEX_INDEX_1M_URL.format(sym=sym, start=start_msk, offset=0)
        else:
            url_1m = MOEX_DYNAMIC_1M_URL.format(eng=eng, mkt=mkt_m, brd=brd, sym=sym, start=start_msk, offset=0)
        r1m = get(url_1m)
        if getattr(r1m, "status_code", 0) == 200:
            bars_1m = parse_moex_1m(r1m.json())[-limit_1m:]
        if include_1s and brd != "SNDX":
            url_tr = MOEX_DYNAMIC_TRADES_URL.format(
                eng=eng, mkt=mkt_m, brd=brd, sym=sym, limit=min(500, max(60, limit_1s * 3))
            )
            rtr = get(url_tr)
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
        apim_key = _env_or_cfg("MOEX_API_KEY") if (http is None and "moex_apim" in _moex_provider_order()) else ""
        got_apim = False
        if apim_key:
            try:
                rm = _broker_request(
                    "GET",
                    _moex_apim_url(MOEX_SNAPSHOT_URL),
                    headers={"Authorization": f"Bearer {apim_key}", "Accept": "application/json"},
                )
                if getattr(rm, "status_code", 0) == 200:
                    for q in parse_moex_snapshot(rm.json(), moex_sec_to_asset):
                        q["source"] = "moex_apim_live"
                        quotes_map[q["asset"]] = q
                    got_apim = True
            except Exception:
                pass
        if not got_apim:
            try:
                rm = get(MOEX_SNAPSHOT_URL)
                if getattr(rm, "status_code", 0) == 200:
                    for q in parse_moex_snapshot(rm.json(), moex_sec_to_asset):
                        quotes_map[q["asset"]] = q
            except Exception:
                pass
        if any(a in getattr(config, "MOEX_FORTS_ASSETS", ()) for a in assets):
            try:
                rf = get(MOEX_FORTS_SNAPSHOT_URL)
                if getattr(rf, "status_code", 0) == 200:
                    for q in parse_moex_snapshot(rf.json(), moex_sec_to_asset):
                        q["source"] = "moex_forts_l1"
                        quotes_map[q["asset"]] = q
            except Exception:
                pass

    # 2. Parallel 1m & 1s bar fetch for the requested active watch-universe
    unique_assets = list(dict.fromkeys(assets))
    if unique_assets:
        def _collect_futs(pool: ThreadPoolExecutor) -> None:
            futs = {
                pool.submit(fetch_live_asset, a, include_1s=include_1s, http=get): a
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
                            existing = quotes_map[a]
                            # Prefer zero-delay MOEX broker L1 quote over 15m-delayed MOEX ISS snapshot
                            if str(q.get("source") or "").startswith(_REALTIME_MOEX_PREFIXES):
                                quotes_map[a] = {
                                    **existing,
                                    **{k: v for k, v in q.items() if v is not None},
                                }
                            elif q["ts"] > existing["ts"]:
                                existing["last"] = q["last"]
                                existing["ts"] = q["ts"]
                        else:
                            quotes_map[a] = q
                except Exception:
                    continue

        if http is None:
            _collect_futs(_get_live_fetch_pool(workers))
        else:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, len(unique_assets)))) as ex:
                _collect_futs(ex)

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
    max_assets: int = 28,
    http=None,
) -> int:
    """Targeted 1m bar refresh for matured (>3m old) pending signals when `/live` UI is closed."""
    target = db_path or INTRADAY_DB
    if not os.path.exists(target):
        return 0
    cutoff = (datetime.now(UTC) - timedelta(minutes=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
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
    refresh_live_universe(assets, include_1s=False, workers=min(8, len(assets)), db_path=target, http=http)
    return len(assets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atratus 1m/1s Live Intraday Feed & Execution Monitor")
    parser.add_argument("--monitor", action="store_true", help="Run continuous live console monitor")
    parser.add_argument("--once", action="store_true", help="Fetch once, evaluate live models, and print table")
    parser.add_argument("--top-up", action="store_true", help="Top up 1m/1s bars for active universe and reconcile")
    parser.add_argument("--reconcile", action="store_true", help="Reconcile logged live signals against 1m bars")
    parser.add_argument("--learn", action="store_true", help="Reconcile outcomes and update Trust-Region Online RL")
    parser.add_argument("--bootstrap-rl", action="store_true", help="Fast 100x accelerated Online RL training via causal 1m Experience Replay")
    parser.add_argument("--refit-prob-model", action="store_true", help="Run isolated incremental 4-head execution probability refit and exit")
    parser.add_argument("--autolearn", action="store_true", help="Run autonomous local 24/7 feed + mistake-driven RL self-learning loop")
    parser.add_argument("--target-precision", type=float, default=80.0, help="Target OOS precision pct for adaptive RL controller (default 80.0)")
    parser.add_argument("--market", default="ALL", help="Filter by market (ALL, CRYPTO, RUS, US, EU, FOREX, COMMOD)")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds for --monitor / --autolearn")
    parser.add_argument("--limit", type=int, default=220, help="Max active assets to stream simultaneously")
    parser.add_argument("--telegram", action="store_true", help="Send fresh actionable Live RL signals to Telegram")
    args = parser.parse_args(argv)

    from core import live_rl_online as lro
    from core import live_trading as lt

    tp = max(65.0, min(98.0, float(args.target_precision)))

    if args.refit_prob_model:
        t0 = time.time()
        ran = lro.maybe_online_refit_exec_prob_model(target_hit_pct=tp, in_process=True)
        print(f"[Refit Prob Model] ran={ran} target={tp:.1f}% elapsed={time.time() - t0:.1f}s")
        return 0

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

    def _fmt_live_perf(perf: dict) -> str:
        if perf.get("eval_60m", 0) > 0:
            return (
                f"live={perf['hit_rate_60m']:.1f}% "
                f"({perf['eval_60m']}@60m, {perf['mean_60m_bp']:+.1f}bp)"
            )
        if perf.get("eval_15m", 0) > 0:
            return (
                f"live={perf['hit_rate_15m']:.1f}% "
                f"({perf['eval_15m']}@15m, {perf['mean_15m_bp']:+.1f}bp)"
            )
        return f"live=n/a ({perf.get('total', 0)} logged)"

    if args.reconcile or args.learn:
        rec = lt.reconcile_live_signals(target_hit_pct=tp)
        res = lro.update_online_rl_policies(target_hit_pct=tp)
        perf_str = _fmt_live_perf(lt.live_performance_summary())
        g = res["global"]
        print(
            f"[Online RL] Reconciled {rec} new outcomes | {perf_str} | "
            f"Total verified: {g['n_eval']} ({g.get('n_mistakes', 0)} misses) | "
            f"Global: {g['status']} hit={g['hit_rate_pct']}% -> OOS {g.get('oos_hit_pct', 0.0)}% (target {tp:.0f}%) | "
            f"min_score={g.get('min_score_thr', 62.0)}, min_ofi={g.get('min_ofi_thr', 0.04):.2f} | "
            f"blocked={res.get('blocked_sides', 0)} sides, {res.get('blocked_assets', 0)} assets"
        )
        return 0

    if args.autolearn:
        from core import live_ws_stream

        live_ws_stream.start_ws_hub()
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
                perf_str = _fmt_live_perf(lt.live_performance_summary())
                g = res["global"]
                elapsed = time.time() - t0
                print(
                    f"[{snap['updated_at']} UTC | {elapsed:.1f}s] "
                    f"feeds: +1m={fs.get('bars_1m', 0)}, +1s={fs.get('bars_1s', 0)}, quotes={fs.get('quotes', 0)} | "
                    f"exec={snap['counts']['execute_now']} pull={snap['counts']['pullback_hit']} | rec=+{rec} | "
                    f"{perf_str} | {res.get('summary') or g['status']}",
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

    from core import live_ws_stream

    live_ws_stream.start_ws_hub()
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
