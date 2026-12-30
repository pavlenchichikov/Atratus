"""Real-time WebSocket L1/L2 order-book and trade-tape hub (`core/live_ws_stream.py`).

Provides thread-safe in-memory quote and 1-second aggressor-tape buffering with:
- Stoikov **Microprice** (`microprice`, `micro_edge_bp`);
- Distance-decayed **L2 Order Book Imbalance** (`l2_obi`, `depth_ratio`);
- Volume-Synchronized Probability of Informed Trading (**VPIN**, `signed_vpin`);
- Multiplexed Binance Spot WebSocket stream (`!bookTicker` + `@aggTrade`) with
  automatic reconnect and batched SQLite flush to `intraday.db`.

All background threads are automatically disabled under `PYTEST_CURRENT_TEST`
or when `ATRATUS_NO_LIVE_WS=1`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from datetime import UTC, datetime

import numpy as np

from core.logger import get_logger

BINANCE_WS_BASE = "wss://stream.binance.com:9443/stream?streams="
MAX_TRADES_1S_LEN = 180
FLUSH_INTERVAL_S = 8.0

_LOG = get_logger("live_ws_stream")
# Suppress multi-line internal keepalive tracebacks; lifecycle events are logged cleanly below
logging.getLogger("websockets.client").setLevel(logging.CRITICAL)


def compute_stoikov_microprice(
    bid: float | None,
    ask: float | None,
    bid_qty: float | None,
    ask_qty: float | None,
) -> tuple[float | None, float]:
    """Compute Stoikov queue-weighted microprice and signed edge vs mid in bp."""
    try:
        b = float(bid or 0.0)
        a = float(ask or 0.0)
        bq = max(0.0, float(bid_qty or 0.0))
        aq = max(0.0, float(ask_qty or 0.0))
    except (TypeError, ValueError):
        return None, 0.0
    if not (b > 0.0 and a >= b and (bq + aq) > 0.0):
        return None, 0.0
    if math.isnan(b) or math.isnan(a) or math.isnan(bq) or math.isnan(aq):
        return None, 0.0
    imb = bq / (bq + aq)
    mp = imb * a + (1.0 - imb) * b
    mid = 0.5 * (b + a)
    if mid <= 0.0:
        return None, 0.0
    edge_bp = float(np.clip((mp - mid) / mid * 10000.0, -25.0, 25.0))
    return float(mp), round(edge_bp, 2)


def compute_l2_book_metrics(
    bids: list[tuple[float, float]] | list[list[float]],
    asks: list[tuple[float, float]] | list[list[float]],
    levels: int = 5,
) -> dict:
    """Compute distance-decayed L2 order-book imbalance, depth ratio, and spread."""
    n_lv = max(1, int(levels))
    b_lv = [(float(p), max(0.0, float(q))) for p, q in (bids or [])[:n_lv] if float(p) > 0.0]
    a_lv = [(float(p), max(0.0, float(q))) for p, q in (asks or [])[:n_lv] if float(p) > 0.0]
    if not b_lv and not a_lv:
        return {"l2_obi": 0.0, "depth_ratio": 1.0, "spread_bp": 0.0, "microprice": None, "micro_edge_bp": 0.0}

    w_bid = 0.0
    w_ask = 0.0
    raw_bid = 0.0
    raw_ask = 0.0
    for k, (_p, q) in enumerate(b_lv):
        wt = math.exp(-0.35 * k)
        w_bid += wt * q
        raw_bid += q
    for k, (_p, q) in enumerate(a_lv):
        wt = math.exp(-0.35 * k)
        w_ask += wt * q
        raw_ask += q

    denom = w_bid + w_ask
    l2_obi = float(np.clip((w_bid - w_ask) / denom, -1.0, 1.0)) if denom > 0.0 else 0.0
    depth_ratio = float(np.clip(raw_bid / max(raw_ask, 1e-9), 0.05, 20.0)) if raw_bid > 0.0 else 0.0
    spread_bp = 0.0
    mp = None
    edge_bp = 0.0
    if b_lv and a_lv and a_lv[0][0] >= b_lv[0][0]:
        b0, bq0 = b_lv[0]
        a0, aq0 = a_lv[0]
        mid = 0.5 * (b0 + a0)
        if mid > 0.0:
            spread_bp = round((a0 - b0) / mid * 10000.0, 2)
        mp, edge_bp = compute_stoikov_microprice(b0, a0, bq0, aq0)
    return {
        "l2_obi": round(l2_obi, 3),
        "depth_ratio": round(depth_ratio, 3),
        "spread_bp": spread_bp,
        "microprice": mp,
        "micro_edge_bp": edge_bp,
    }


def compute_vpin(bars_or_ticks: list[dict], n_buckets: int = 12) -> tuple[float, float]:
    """Compute `(vpin_0_1, signed_vpin_m1_p1)` across recent volume bars or 1s ticks."""
    if not bars_or_ticks:
        return 0.0, 0.0
    sample = bars_or_ticks[-max(12, min(40, len(bars_or_ticks))):]
    vols = []
    bvols = []
    for b in sample:
        v = max(0.0, float(b.get("volume") or 0.0))
        if v <= 0.0:
            continue
        bv = b.get("buy_volume")
        if bv is None:
            hi = float(b.get("high") or b.get("close") or 0.0)
            lo = float(b.get("low") or b.get("close") or 0.0)
            cl = float(b.get("close") or 0.0)
            share = max(0.0, min(1.0, (cl - lo) / max(hi - lo, 1e-12))) if hi > lo else 0.5
            bv_f = v * share
        else:
            bv_f = max(0.0, min(v, float(bv)))
        vols.append(v)
        bvols.append(bv_f)

    tot_v = float(sum(vols))
    if tot_v <= 0.0 or not vols:
        return 0.0, 0.0

    m = max(1, min(int(n_buckets), len(vols)))
    bucket_v = tot_v / m
    abs_imbs: list[float] = []
    cur_buy = 0.0
    cur_sell = 0.0
    cur_tot = 0.0
    for v, bv in zip(vols, bvols):
        sv = v - bv
        b_frac = bv / v
        s_frac = sv / v
        rem = v
        while rem > 1e-12:
            need = bucket_v - cur_tot
            take = min(rem, max(need, 1e-12))
            cur_buy += take * b_frac
            cur_sell += take * s_frac
            cur_tot += take
            rem -= take
            if cur_tot >= bucket_v * 0.9999:
                abs_imbs.append(abs(cur_buy - cur_sell) / max(cur_tot, 1e-12))
                cur_buy = 0.0
                cur_sell = 0.0
                cur_tot = 0.0
    if cur_tot > bucket_v * 0.25:
        abs_imbs.append(abs(cur_buy - cur_sell) / max(cur_tot, 1e-12))

    vpin = float(np.clip(np.mean(abs_imbs), 0.0, 1.0)) if abs_imbs else 0.0
    net_dir = float(sum(2.0 * bv - v for v, bv in zip(vols, bvols))) / tot_v
    signed_vpin = float(np.clip(net_dir * vpin, -1.0, 1.0))
    return round(vpin, 3), round(signed_vpin, 3)


class LiveWebSocketHub:
    """Thread-safe in-memory L1/L2 quote and 1-second trade-tape buffer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._quotes: dict[str, dict] = {}
        self._trades_1s: dict[str, deque[dict]] = {}
        self._l2_books: dict[str, dict] = {}
        self._liquidations: deque[dict] = deque(maxlen=250)
        self._dirty_quotes: set[str] = set()
        self._dirty_1s: set[str] = set()
        self._running = False
        self._connected = False
        self._msgs_received = 0
        self._reconnects = 0
        self._last_msg_ts = ""
        self._provider = "idle"
        self._last_error = ""
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

    def ingest_l1_or_l2_quote(
        self,
        asset: str,
        quote: dict,
        bids: list | None = None,
        asks: list | None = None,
        mark_dirty: bool = False,
    ) -> None:
        a_up = str(asset or "").upper()
        if not a_up or not isinstance(quote, dict):
            return
        bid = quote.get("bid")
        ask = quote.get("ask")
        bqty = quote.get("bid_qty")
        aqty = quote.get("ask_qty")
        mp, edge_bp = compute_stoikov_microprice(bid, ask, bqty, aqty)
        q_row = {
            **quote,
            "asset": a_up,
            "ts": str(quote.get("ts") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")),
            "microprice": mp,
            "micro_edge_bp": edge_bp,
        }
        l2_info = compute_l2_book_metrics(bids, asks) if (bids or asks) else None
        if l2_info is not None:
            q_row["l2_obi"] = l2_info["l2_obi"]
            q_row["depth_ratio"] = l2_info["depth_ratio"]
            if l2_info["microprice"] is not None:
                q_row["microprice"] = l2_info["microprice"]
                q_row["micro_edge_bp"] = l2_info["micro_edge_bp"]

        with self._lock:
            self._quotes[a_up] = q_row
            if l2_info is not None:
                self._l2_books[a_up] = {**l2_info, "ts": q_row["ts"]}
            self._last_msg_ts = q_row["ts"]
            if mark_dirty:
                self._dirty_quotes.add(a_up)

    def ingest_binance_ws_message(
        self,
        msg: dict,
        sym_to_asset: dict[str, str],
        now_iso: str | None = None,
    ) -> str | None:
        """Ingest one Binance combined-stream (`bookTicker` or `aggTrade`) JSON message."""
        if not isinstance(msg, dict):
            return None
        stream_name = str(msg.get("stream") or "")
        data = msg.get("data") if isinstance(msg.get("data"), dict) else msg
        if not isinstance(data, dict):
            return None

        sym = str(data.get("s") or "").upper()
        asset = sym_to_asset.get(sym)
        if not asset:
            return None
        ts_now = now_iso or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Level-1 bookTicker payload: {s, b, B, a, A}
        if ("b" in data and "a" in data) or "bookTicker" in stream_name:
            try:
                bid = float(data.get("b") or 0.0)
                ask = float(data.get("a") or 0.0)
                bqty = float(data.get("B") or 0.0)
                aqty = float(data.get("A") or 0.0)
            except (TypeError, ValueError):
                return None
            if bid <= 0.0 and ask <= 0.0:
                return None
            mid = 0.5 * (bid + ask) if (bid > 0.0 and ask > 0.0) else max(bid, ask)
            sp_bp = ((ask - bid) / mid * 10000.0) if (bid > 0.0 and ask > bid and mid > 0.0) else 0.0
            mp, edge_bp = compute_stoikov_microprice(bid, ask, bqty, aqty)
            with self._lock:
                prev = self._quotes.get(asset) or {}
                self._quotes[asset] = {
                    **prev,
                    "asset": asset,
                    "ts": ts_now,
                    "market": "CRYPTO",
                    "source": "binance_ws_l1",
                    "last": prev.get("last") if (prev.get("source") == "binance_ws_trade" and prev.get("ts") == ts_now) else mid,
                    "bid": bid if bid > 0.0 else None,
                    "ask": ask if ask > 0.0 else None,
                    "bid_qty": bqty,
                    "ask_qty": aqty,
                    "spread_bp": round(sp_bp, 2),
                    "microprice": mp,
                    "micro_edge_bp": edge_bp,
                }
                self._dirty_quotes.add(asset)
                self._msgs_received += 1
                self._last_msg_ts = ts_now
            return asset

        # 2. aggTrade payload: {e: "aggTrade", s, p, q, T, m}
        #    m == True means buyer is market maker => seller initiated aggressive sell!
        if data.get("e") == "aggTrade" or "aggTrade" in stream_name or ("p" in data and "q" in data and "m" in data):
            try:
                px = float(data.get("p") or 0.0)
                qty = float(data.get("q") or 0.0)
                t_ms = int(data.get("T") or data.get("E") or 0)
                is_buyer_maker = bool(data.get("m", False))
            except (TypeError, ValueError):
                return None
            if px <= 0.0 or qty <= 0.0:
                return None
            ts_bar = (
                datetime.fromtimestamp(t_ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                if t_ms > 0
                else ts_now
            )
            buy_q = 0.0 if is_buyer_maker else qty
            with self._lock:
                dq = self._trades_1s.setdefault(asset, deque(maxlen=MAX_TRADES_1S_LEN))
                if dq and dq[-1]["ts"] == ts_bar:
                    b = dq[-1]
                    b["high"] = max(b["high"], px)
                    b["low"] = min(b["low"], px)
                    b["close"] = px
                    b["volume"] += qty
                    b["buy_volume"] += buy_q
                    b["trades"] += 1
                elif not dq or ts_bar > dq[-1]["ts"]:
                    dq.append({
                        "ts": ts_bar,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "volume": qty,
                        "buy_volume": buy_q,
                        "trades": 1,
                    })
                prev_q = self._quotes.get(asset) or {"asset": asset, "market": "CRYPTO"}
                prev_q = {**prev_q, "ts": ts_bar, "source": "binance_ws_trade", "last": px}
                self._quotes[asset] = prev_q
                self._dirty_1s.add(asset)
                self._dirty_quotes.add(asset)
                self._msgs_received += 1
                self._last_msg_ts = ts_bar
            return asset

        return None

    def get_snapshot(self, asset: str, max_age_s: float = 25.0) -> dict | None:
        a_up = str(asset or "").upper()
        with self._lock:
            q = self._quotes.get(a_up)
            dq = self._trades_1s.get(a_up)
            l2 = self._l2_books.get(a_up)
            if not q and not dq:
                return None
            q_copy = dict(q) if q else None
            bars_1s = [dict(x) for x in dq] if dq else []
            l2_copy = dict(l2) if l2 else None

        ts_ref = (q_copy or {}).get("ts") or (bars_1s[-1]["ts"] if bars_1s else "")
        if ts_ref and max_age_s > 0.0:
            try:
                dt = datetime.fromisoformat(str(ts_ref))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                if (datetime.now(UTC) - dt).total_seconds() > max_age_s:
                    return None
            except ValueError:
                return None
        return {"quote": q_copy, "bars_1s": bars_1s, "l2": l2_copy}

    def drain_dirty_for_db(self) -> tuple[dict[str, list[dict]], list[dict]]:
        with self._lock:
            q_keys = list(self._dirty_quotes)
            t_keys = list(self._dirty_1s)
            self._dirty_quotes.clear()
            self._dirty_1s.clear()
            quotes = [dict(self._quotes[k]) for k in q_keys if k in self._quotes]
            bars_1s = {
                k: [dict(x) for x in list(self._trades_1s[k])[-25:]]
                for k in t_keys
                if self._trades_1s.get(k)
            }
        return bars_1s, quotes

    def ingest_binance_liquidation(self, payload: dict, sym_to_asset: dict[str, str]) -> dict | None:
        """Parse and buffer a Binance USDT-M Futures `@forceOrder` liquidation event."""
        if not isinstance(payload, dict):
            return None
        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        order = data.get("o") if isinstance(data.get("o"), dict) else data
        sym = str(order.get("s") or "").upper()
        if not sym:
            return None
        asset = sym_to_asset.get(sym) or sym.replace("USDT", "")
        side_raw = str(order.get("S") or "").upper()
        if side_raw not in ("BUY", "SELL"):
            return None
        try:
            px = float(order.get("ap") or order.get("p") or 0.0)
            qty = float(order.get("z") or order.get("q") or 0.0)
        except (TypeError, ValueError):
            return None
        if px <= 0.0 or qty <= 0.0:
            return None
        ev_ms = order.get("T") or data.get("E")
        now_s = time.time()
        ts_iso = (
            datetime.fromtimestamp(float(ev_ms) / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if ev_ms
            else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        evt = {
            "asset": asset,
            "symbol": sym,
            "order_side": side_raw,
            "liquidated": "SHORT" if side_raw == "BUY" else "LONG",
            "price": px,
            "qty": qty,
            "usd_notional": round(px * qty, 2),
            "ts": ts_iso,
            "_epoch": now_s,
        }
        with self._lock:
            self._liquidations.append(evt)
            self._msgs_received += 1
            self._last_msg_ts = ts_iso
        return {k: v for k, v in evt.items() if k != "_epoch"}

    def recent_liquidations(self, limit: int = 40, window_s: float = 300.0) -> dict:
        cutoff = time.time() - float(window_s)
        with self._lock:
            items = list(self._liquidations)
        long_usd = sum(x["usd_notional"] for x in items if x.get("_epoch", 0.0) >= cutoff and x["liquidated"] == "LONG")
        short_usd = sum(x["usd_notional"] for x in items if x.get("_epoch", 0.0) >= cutoff and x["liquidated"] == "SHORT")
        clean = [{k: v for k, v in x.items() if k != "_epoch"} for x in reversed(items[-max(1, int(limit)):])]
        return {
            "events": clean,
            "long_liq_5m_usd": round(long_usd, 2),
            "short_liq_5m_usd": round(short_usd, 2),
            "total_5m_usd": round(long_usd + short_usd, 2),
            "bias": (
                "LONG FLUSH"
                if long_usd > short_usd * 1.5 and long_usd >= 50000.0
                else ("SHORT SQUEEZE" if short_usd > long_usd * 1.5 and short_usd >= 50000.0 else "BALANCED")
            ),
        }

    def status(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "connected": self._connected,
                "provider": self._provider,
                "msgs_received": self._msgs_received,
                "reconnects": self._reconnects,
                "assets_live": len(self._quotes),
                "assets_1s_tape": len(self._trades_1s),
                "liquidations_buffered": len(self._liquidations),
                "last_msg_ts": self._last_msg_ts,
                "last_error": self._last_error,
            }

    def _run_binance_loop(self, intraday_db: str | None = None) -> None:
        import live_intraday as li

        c_map = li.crypto_symbol_map()
        sym_to_asset = {v.upper(): k.upper() for k, v in c_map.items()}
        # Multiplex L1 !bookTicker (all symbols in 1 stream) + @aggTrade for top liquid pairs
        top_syms = list(sym_to_asset.keys())[:45]
        streams = ["!bookTicker"] + [f"{s.lower()}@aggTrade" for s in top_syms]
        url = BINANCE_WS_BASE + "/".join(streams)

        backoff = 3.0
        last_flush = time.time()
        ever_connected = False
        self._provider = "binance_ws"

        def _flush_dirty() -> None:
            nonlocal last_flush
            last_flush = time.time()
            b1s, qts = self.drain_dirty_for_db()
            if b1s or qts:
                try:
                    li.store_live_batch(
                        bars_1s_by_asset=b1s or None,
                        quotes=qts or None,
                        db_path=intraday_db,
                    )
                except Exception:
                    pass

        while not self._stop_evt.is_set():
            try:
                from websockets.sync.client import connect as ws_connect

                with ws_connect(
                    url,
                    open_timeout=12,
                    ping_interval=25,
                    ping_timeout=45,
                    close_timeout=4,
                ) as ws:
                    with self._lock:
                        self._connected = True
                        self._last_error = ""
                        msgs_now = self._msgs_received
                        rec_now = self._reconnects
                    if not ever_connected:
                        _LOG.info(
                            "Binance WS connected (%d streams: !bookTicker + %d @aggTrade)",
                            len(streams),
                            len(top_syms),
                        )
                        ever_connected = True
                    else:
                        _LOG.info(
                            "Binance WS reconnected (#%d, %d streams, msgs=%d)",
                            rec_now,
                            len(streams),
                            msgs_now,
                        )
                    backoff = 3.0
                    while not self._stop_evt.is_set():
                        try:
                            raw = ws.recv(timeout=2.0)
                        except TimeoutError:
                            raw = None
                        if raw:
                            try:
                                payload = json.loads(raw)
                                self.ingest_binance_ws_message(payload, sym_to_asset)
                            except Exception:
                                pass
                        if (time.time() - last_flush) >= FLUSH_INTERVAL_S:
                            _flush_dirty()
            except Exception as exc:
                _flush_dirty()
                with self._lock:
                    self._connected = False
                    self._reconnects += 1
                    rec_n = self._reconnects
                    err_msg = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:140]
                    self._last_error = err_msg
                if not self._stop_evt.is_set():
                    _LOG.warning(
                        "Binance WS disconnected (%s); reconnecting in %.1fs (attempt #%d)",
                        err_msg,
                        backoff,
                        rec_n,
                    )
                if self._stop_evt.wait(backoff):
                    break
                backoff = min(15.0, backoff * 1.6)

        with self._lock:
            self._connected = False
            self._running = False

    def start(self, intraday_db: str | None = None) -> bool:
        if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("ATRATUS_NO_LIVE_WS") == "1":
            return False
        with self._lock:
            if self._running:
                return True
            self._running = True
            self._stop_evt.clear()
        t = threading.Thread(
            target=self._run_binance_loop,
            args=(intraday_db,),
            name="atratus-ws-hub",
            daemon=True,
        )
        self._thread = t
        t.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()


_HUB = LiveWebSocketHub()


def start_ws_hub(intraday_db: str | None = None) -> bool:
    """Start the singleton WebSocket L1/L2 & trade-tape daemon (safe to call repeatedly)."""
    return _HUB.start(intraday_db=intraday_db)


def get_ws_snapshot(asset: str, max_age_s: float = 25.0) -> dict | None:
    """Return latest in-memory WS quote, 1s tape, and L2 snapshot for `asset`, or None."""
    return _HUB.get_snapshot(asset, max_age_s=max_age_s)


def ws_status() -> dict:
    """Return current WebSocket hub telemetry."""
    return _HUB.status()


def ingest_l1_or_l2_quote(
    asset: str,
    quote: dict,
    bids: list | None = None,
    asks: list | None = None,
    mark_dirty: bool = False,
) -> None:
    """Enrich the in-memory WS hub with an external L1/L2 broker quote."""
    _HUB.ingest_l1_or_l2_quote(asset, quote, bids=bids, asks=asks, mark_dirty=mark_dirty)


def ingest_binance_liquidation(payload: dict, sym_to_asset: dict[str, str] | None = None) -> dict | None:
    """Parse and buffer a Binance USDT-M Futures `@forceOrder` liquidation message."""
    return _HUB.ingest_binance_liquidation(payload, sym_to_asset or {})


def recent_liquidations(limit: int = 40, window_s: float = 300.0) -> dict:
    """Return buffered Binance Futures liquidation events and 5m USD totals."""
    return _HUB.recent_liquidations(limit=limit, window_s=window_s)
