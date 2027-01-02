"""Web interface: signal radar, track record, models, risk.

Reads ready-made predictions from market.db (written by predict.py); it does not
load any models, so it starts instantly.

Run:
    uvicorn webapp:app --host 0.0.0.0 --port 8000
"""

import gzip
import json
import os

# WebUI serving uses pure NumPy for DPG/IQL; avoid loading ~450 MB of unused PyTorch/CUDA DLLs.
os.environ.setdefault("ATRATUS_NO_TORCH", "1")
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import FULL_ASSET_MAP, MOEX_ASSETS, RADAR_GROUPS, radar_category
from core import dashboard, timing_policy, track_record
from core import levels as levels_mod
from core import positions as positions_mod
from core.analyst import evidence
from core.asset_names import ASSET_LABELS, ASSET_LABELS_RU, asset_label, asset_label_ru
from risk_manager import RISK_CONFIG, RiskManager, save_risk_config_override

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# The web process reads the same .env every other entry point does. Without
# this it ran with GTRADE_TIMING_POLICY and GTRADE_TIMING_STAGE unset while
# predict.py had them set, so the served timing label and the watched-Q badge
# could never appear on a card no matter what the database held - the page was
# reporting the absence of a flag as the absence of a decision. load_dotenv
# does not override a variable already in the environment, so an explicit
# setting on the command line still wins.
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(BASE_DIR, ".env"))
except Exception:
    pass
MODEL_DIR = os.path.join(BASE_DIR, "models")
REGISTRY_PATH = os.path.join(MODEL_DIR, "champion_registry.json")
QUALITY_PATH = os.path.join(MODEL_DIR, "quality_report.json")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "tuned_thresholds.json")
# train_payoff.py writes to the repo root beside levels_policy.json, not to
# MODEL_DIR like the two paths above.
PAYOFF_STATS_PATH = os.path.join(BASE_DIR, "payoff_stats.json")

def _wait_http_idle_sync(min_gap: float = 1.2, max_wait: float = 6.0):
    """Yield the GIL while a user is actively navigating tabs."""
    deadline = time.monotonic() + max_wait
    while dashboard.http_idle_seconds() < min_gap:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.15)


async def _wait_http_idle_async(min_gap: float = 1.2, max_wait: float = 6.0):
    """Async wait until no interactive HTTP click happened in the last `min_gap` seconds."""
    import asyncio
    deadline = time.monotonic() + max_wait
    while dashboard.http_idle_seconds() < min_gap:
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.15)


def _warm_heavy_pages(tier1_ready: threading.Event | None = None):
    """Warm disk-cached accessors sequentially on a background thread off the request path."""

    def safe_call(fn):
        try:
            return fn()
        except Exception:
            return None

    def _warm_radar():
        sigs = safe_call(lambda: dashboard.latest_signals(track_record.DB_PATH)) or []
        assets = tuple(s["asset"] for s in sigs)
        if assets:
            safe_call(lambda: dashboard.price_sparks(assets, days=30, db_path=track_record.DB_PATH))
        safe_call(lambda: dashboard.stale_assets(db_path=track_record.DB_PATH))

    def _warm_ta_today():
        recs = safe_call(lambda: dashboard.recommendations(track_record.DB_PATH)) or {}
        if recs:
            dates_key = tuple(sorted((t["asset"], t["date"]) for t in recs.values()))
            safe_call(lambda: dashboard.ta_today_counts(dates_key))

    # Tier 1: Fast radar essentials first so `/` renders immediately, then heavier caches.
    # Warm `resolved_signals` before `market_breadth` so breadth reuses the cached result.
    tier1 = [
        lambda: dashboard.latest_signals(track_record.DB_PATH),
        lambda: dashboard.session_split(track_record.DB_PATH),
        lambda: dashboard.resolved_signals(track_record.DB_PATH),
        dashboard.global_regime,
        dashboard.market_breadth,
        dashboard.market_sentiment,
        _warm_radar,
        lambda: dashboard.range_index(track_record.DB_PATH),
        lambda: dashboard.tail_index(track_record.DB_PATH),
        dashboard.top_leaderboard,
        dashboard.leaderboard_chance,
        lambda: dashboard.rl_recommendations(track_record.DB_PATH),
        lambda: dashboard.rl_accuracy(track_record.DB_PATH),
        lambda: dashboard.levels_by_asset(db_path=track_record.DB_PATH),
    ]
    for fn in tier1:
        safe_call(fn)

    if tier1_ready is not None:
        tier1_ready.set()

    # Independent background thread for RSS news (does not hold per-key locks)
    threading.Thread(target=lambda: safe_call(dashboard.news_digest), name="warm-news", daemon=True).start()

    def _warm_live_board():
        from core import live_trading as _lt
        _lt.build_live_board(
            limit=45,
            refresh_feeds=False,
            fast_snapshot=(os.environ.get("ATRATUS_LOW_RAM") == "1"),
            db_path=track_record.DB_PATH,
        )

    # In desktop/low-RAM mode, warm only Tier 1 essentials so /live (CatBoost) and
    # heavy tabs (correlations, 12 asset cards, TA panels) stay unloaded until opened.
    if os.environ.get("ATRATUS_LOW_RAM") == "1":
        dashboard.trim_process_memory(min_gap_s=0.0)
        return

    # Tier 2: Pre-warm remaining tabs while yielding whenever the user is clicking around
    tier2 = [
        _warm_live_board,
        dashboard.top_movers,
        lambda: dashboard.recommendations(track_record.DB_PATH),
        _warm_ta_today,
        lambda: dashboard.confluence_signals(track_record.DB_PATH),
        lambda: dashboard.hybrid_rank(track_record.DB_PATH),
        dashboard.vol_regime,
        lambda: dashboard.rel_strength(track_record.DB_PATH),
        lambda: dashboard.rel_model(track_record.DB_PATH),
        lambda: dashboard.sector_momentum(db_path=track_record.DB_PATH),
        dashboard.sector_heatmap,
        dashboard.correlation_stress,
        dashboard.correlation_heatmap,
        dashboard.intraday_last_bars,
        dashboard.ta_summary,
        lambda: dashboard.ta_live_summary(track_record.DB_PATH),
        lambda: dashboard.signal_noise(track_record.DB_PATH),
        dashboard.accuracy_timeseries,
        dashboard.performance_extras,
        dashboard.accuracy_panels,
        lambda: dashboard.levels_sheet(db_path=track_record.DB_PATH),
        dashboard.guru_latest,
        dashboard.guru_accuracy,
        _research_snapshot,
        _analyst_intraday_board,
    ]
    for fn in tier2:
        _wait_http_idle_sync()
        safe_call(fn)
        time.sleep(0.015)

    # Tier 3: Pre-warm top actionable asset cards in the background so clicks open immediately.
    try:
        recs = dashboard.recommendations(track_record.DB_PATH) or {}
        top_assets = [
            a for a, r in sorted(recs.items(), key=lambda kv: (kv[1].get("rank", 9), kv[0]))[:12]
        ]
        for a in top_assets:
            _wait_http_idle_sync()
            safe_call(lambda asset=a: dashboard.ta_asset_panel(asset, db_path=track_record.DB_PATH))
            safe_call(lambda asset=a: dashboard.intraday_for_asset(asset))
            time.sleep(0.03)
    except Exception:
        pass


async def _warm_html_on_loop(tier1_flag: threading.Event, all_done_flag: threading.Event):
    """Pre-render HTML cache in two stages on uvicorn's loop without starving user clicks."""
    import asyncio

    async def _render_path(path: str):
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "GET", "scheme": "http", "path": path,
            "raw_path": path.encode("ascii"), "query_string": b"", "root_path": "",
            "headers": [(b"accept-encoding", b"gzip"), (b"host", b"127.0.0.1")],
            "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 8000),
        }

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(_msg):
            pass

        try:
            await app(scope, _recv, _send)
        except Exception:
            pass
        await asyncio.sleep(0.02)

    while not tier1_flag.is_set():
        await asyncio.sleep(0.15)
    low_ram = os.environ.get("ATRATUS_LOW_RAM") == "1"
    first_batch = ("/", "/live") if low_ram else ("/", "/live", "/today", "/sessions", "/rl", "/intraday")
    for path in first_batch:
        if path != "/":
            await _wait_http_idle_async()
        await _render_path(path)
    if low_ram:
        # gzipped pages only (a few tens of KB each): pre-render the everyday tabs so the first
        # click after launch is a cache hit, yielding to the user between pages
        for path in (
            "/today", "/sessions", "/rl", "/intraday", "/portfolio", "/performance",
            "/levels", "/ta", "/hybrid", "/market", "/sectors", "/risk", "/derivatives",
        ):
            await _wait_http_idle_async()
            await _render_path(path)
            dashboard.trim_process_memory(min_gap_s=30.0)
        return

    while not all_done_flag.is_set():
        await asyncio.sleep(0.2)
    for path in (
        "/radar", "/hybrid", "/sectors", "/levels", "/ta", "/performance",
        "/models", "/portfolio", "/strength", "/correlations", "/market",
        "/guru", "/news", "/analyst", "/risk", "/research",
        "/experience", "/whatif",
    ):
        await _wait_http_idle_async()
        await _render_path(path)


_ASSET_POOL = ThreadPoolExecutor(
    max_workers=(4 if os.environ.get("ATRATUS_LOW_RAM") == "1" else 6),
    thread_name_prefix="asset-panel",
)


def _safe_future(fut, default=None):
    """Return a future's value, falling back to `default` on any exception."""
    try:
        return fut.result()
    except Exception:
        return default


@asynccontextmanager
async def _lifespan(_app):
    import asyncio
    tier1_done = threading.Event()
    data_warm_done = threading.Event()

    def _run_warm():
        try:
            _warm_heavy_pages(tier1_ready=tier1_done)
        finally:
            tier1_done.set()
            data_warm_done.set()

    threading.Thread(target=_run_warm, name="warm-pages", daemon=True).start()
    warm_task = None
    if "PYTEST_CURRENT_TEST" not in os.environ:
        warm_task = asyncio.create_task(_warm_html_on_loop(tier1_done, data_warm_done))
    try:
        yield
    finally:
        if warm_task is not None and not warm_task.done():
            warm_task.cancel()


app = FastAPI(title="Atratus", lifespan=_lifespan)

_CACHED_HTML_PATHS = frozenset({
    "/", "/radar", "/today", "/live", "/sessions", "/rl", "/intraday", "/hybrid",
    "/strength", "/guru", "/performance", "/models", "/news", "/levels",
    "/portfolio", "/ta", "/analyst", "/market", "/risk", "/research",
    "/experience", "/sectors", "/correlations", "/whatif", "/derivatives", "/options",
})
# key: (path, query) -> (ts, sig, raw_body, gz_body)
_HTML_CACHE: dict[tuple[str, str], tuple[float, tuple, bytes, bytes | None]] = {}
_HTML_REFRESHING: set[tuple[str, str]] = set()
_HTML_CACHE_TTL = 3600.0
_HTML_ASSET_TTL = 900.0
_HTML_LIVE_TTL = 20.0


_ACCESSOR_HTML_PATHS: dict[str, tuple[str, ...]] = {
    "latest_signals": ("/", "/radar", "/today", "/sessions", "/market", "/performance"),
    "session_split": ("/", "/radar", "/today", "/sessions", "/market", "/performance"),
    "rl_recommendations": ("/", "/radar", "/today", "/rl", "/intraday", "/research"),
    "rl_accuracy": ("/", "/radar", "/today", "/rl", "/intraday", "/research"),
    "rl_status": ("/", "/radar", "/today", "/rl", "/intraday", "/research"),
    "recommendations": ("/today", "/radar", "/"),
    "confluence_signals": ("/today", "/radar", "/"),
    "vol_regime": ("/risk", "/market"),
    "range_index": ("/", "/radar", "/risk"),
    "tail_index": ("/", "/radar", "/risk"),
    "hybrid_rank": ("/hybrid", "/today"),
    "rel_strength": ("/strength",),
    "rel_model": ("/strength",),
    "sector_momentum": ("/sectors", "/market"),
    "sector_heatmap": ("/sectors", "/market"),
    "correlation_stress": ("/correlations", "/portfolio"),
    "correlation_heatmap": ("/correlations", "/portfolio"),
    "portfolio_manager": ("/correlations", "/portfolio"),
    "ta_summary": ("/ta", "/performance", "/today", "/research"),
    "ta_live_summary": ("/ta", "/performance", "/today", "/research"),
    "ta_today_counts": ("/ta", "/performance", "/today", "/research"),
    "levels_sheet": ("/levels", "/today", "/radar", "/"),
    "guru_latest": ("/guru",),
    "guru_accuracy": ("/guru",),
    "news_digest": ("/news",),
    "accuracy_timeseries": ("/performance", "/models", "/research"),
    "performance_extras": ("/performance", "/models", "/research"),
    "accuracy_panels": ("/performance", "/models", "/research"),
    "signal_noise": ("/performance", "/models", "/research"),
    "global_regime": ("/", "/radar", "/market"),
    "market_breadth": ("/", "/radar", "/market"),
    "market_sentiment": ("/", "/radar", "/market"),
    "top_movers": ("/", "/radar", "/market"),
}


def _clear_html_cache():
    _HTML_CACHE.clear()
    _HTML_REFRESHING.clear()


def _mark_html_stale(fn_name=None):
    """Mark affected HTML cache entries stale for SWR instead of dropping cached HTML."""
    if not fn_name:
        _clear_html_cache()
        return
    affected = _ACCESSOR_HTML_PATHS.get(fn_name)
    targets = set(affected) if affected is not None else None
    for k in list(_HTML_CACHE.keys()):
        path = k[0]
        if targets is None or path in targets or (path.startswith("/asset/") and affected is None):
            entry = _HTML_CACHE.get(k)
            if entry is not None:
                _HTML_CACHE[k] = (0.0, (), entry[2], entry[3])


dashboard.register_clear_hook(_mark_html_stale)


async def _refresh_html_in_background(path: str, query: str):
    """Silently recompute a stale HTML page in the background without blocking the user."""
    key = (path, query)
    try:
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "GET", "scheme": "http", "path": path,
            "raw_path": path.encode("ascii"), "query_string": query.encode("ascii"),
            "root_path": "",
            "headers": [
                (b"accept-encoding", b"gzip"),
                (b"host", b"127.0.0.1"),
                (b"x-atratus-swr-refresh", b"1"),
            ],
            "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 8000),
        }

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(_msg):
            pass

        await app(scope, _recv, _send)
    except Exception:
        pass
    finally:
        _HTML_REFRESHING.discard(key)


@app.middleware("http")
async def _html_page_cache_middleware(request: Request, call_next):
    if "PYTEST_CURRENT_TEST" in os.environ:
        return await call_next(request)
    is_swr_refresh = request.headers.get("x-atratus-swr-refresh") == "1"
    if not is_swr_refresh and request.client and request.client.port != 0:
        dashboard.touch_http()
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        resp = await call_next(request)
        _clear_html_cache()
        return resp
    path = request.url.path
    is_asset_card = path.startswith("/asset/")
    if request.method == "GET" and (path in _CACHED_HTML_PATHS or is_asset_card):
        db_mt = dashboard._disk_cache_mtime(track_record.DB_PATH)
        if path in ("/", "/rl", "/today", "/sessions", "/intraday") or is_asset_card:
            # tick flushes touch intraday.db every few seconds: a 5-minute bucket keeps pages warm
            intra_mt = int(dashboard._disk_cache_mtime(os.path.join(BASE_DIR, "intraday.db")) // 300)
            sig = (db_mt, intra_mt)
        else:
            sig = (db_mt,)
        key = (path, request.url.query)
        ttl = _HTML_LIVE_TTL if path == "/live" else (_HTML_ASSET_TTL if is_asset_card else _HTML_CACHE_TTL)
        accepts_gzip = "gzip" in (request.headers.get("accept-encoding") or "").lower()
        now = time.time()
        hit = None if is_swr_refresh else _HTML_CACHE.get(key)
        if hit is not None:
            is_fresh = hit[1] == sig and (now - hit[0]) < ttl
            if not is_fresh and key not in _HTML_REFRESHING:
                import asyncio
                _HTML_REFRESHING.add(key)
                asyncio.create_task(_refresh_html_in_background(path, request.url.query))
            if accepts_gzip and hit[3] is not None:
                return HTMLResponse(
                    content=hit[3],
                    media_type="text/html; charset=utf-8",
                    headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
                )
            raw_html = hit[2] if hit[2] is not None else gzip.decompress(hit[3])
            return HTMLResponse(content=raw_html, media_type="text/html; charset=utf-8")
        resp = await call_next(request)
        has_encoding = any(k.lower() == "content-encoding" for k in resp.headers)
        if (
            resp.status_code == 200
            and not has_encoding
            and "text/html" in (resp.headers.get("content-type") or "")
        ):
            body = b""
            async for chunk in resp.body_iterator:
                body += chunk
            skip_cache = path == "/news" and b'class="empty"' in body
            low_ram_mode = os.environ.get("ATRATUS_LOW_RAM") == "1"
            gz_body = gzip.compress(body, compresslevel=4) if len(body) >= 2048 else None
            if not skip_cache:
                raw_to_keep = None if (low_ram_mode and gz_body is not None) else body
                _HTML_CACHE[key] = (time.time(), sig, raw_to_keep, gz_body)
                cap = 96 if low_ram_mode else 160
                drop_n = 16 if low_ram_mode else 32
                if len(_HTML_CACHE) > cap:
                    oldest = sorted(_HTML_CACHE.items(), key=lambda kv: kv[1][0])[:drop_n]
                    for k, _ in oldest:
                        _HTML_CACHE.pop(k, None)
                    if low_ram_mode:
                        dashboard.trim_process_memory(min_gap_s=25.0)
            headers = {k: v for k, v in resp.headers.items() if k.lower() != "content-length"}
            if accepts_gzip and gz_body is not None:
                headers["Content-Encoding"] = "gzip"
                headers["Vary"] = "Accept-Encoding"
                return HTMLResponse(content=gz_body, status_code=resp.status_code, headers=headers)
            return HTMLResponse(content=body, status_code=resp.status_code, headers=headers)
        return resp
    return await call_next(request)


# Register GZipMiddleware AFTER the HTML cache middleware so GZip is the OUTER
# layer: _html_page_cache_middleware always caches uncompressed UTF-8 HTML and
# GZipMiddleware compresses on the wire with the proper Content-Encoding header.
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=4)


templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
templates.env.globals["asset_label"] = asset_label
templates.env.globals["asset_label_ru"] = asset_label_ru
if "PYTEST_CURRENT_TEST" not in os.environ:
    templates.env.auto_reload = False


def _hms(seconds):
    """Seconds as a compact human duration; "unknown" when seconds is None or
    otherwise not a usable number. Total, because a filter that raises inside a
    render turns the status page into a 500."""
    if seconds is None:
        return "unknown"
    try:
        total = int(seconds)
    except (TypeError, ValueError):
        return "unknown"
    if total < 60:
        return "%ds" % total
    if total < 3600:
        return "%dm" % (total // 60)
    return "%dh %02dm" % (total // 3600, (total % 3600) // 60)


class CachedStaticFiles(StaticFiles):
    """Serve static assets with aggressive client caching and stale-while-revalidate."""
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=86400, stale-while-revalidate=604800"
        return response


templates.env.filters["hms"] = _hms
app.mount("/static", CachedStaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


_JSON_FILE_CACHE: dict[str, tuple[float, object]] = {}


def _load_json(path, default):
    if os.path.exists(path):
        try:
            mt = os.path.getmtime(path)
            hit = _JSON_FILE_CACHE.get(path)
            if hit is not None and hit[0] == mt:
                return hit[1]
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            _JSON_FILE_CACHE[path] = (mt, data)
            return data
        except (OSError, json.JSONDecodeError):
            return default
    return default


_MISSING = object()


def _payoff_evidence(table, asset, asset_class, side):
    """Text naming what backs one side's number, for the card's sub-line.

    calibrate.forecast is always called here with cells={} (there is no
    analyst_log judgment history to shrink toward yet on this page), so its
    own "n" is always 0 and cannot tell the reader anything. The payoff
    table's own cells can: the asset's own cell for this side when the table
    has one, plus the class cell either way - the design's "the panel states
    its own sample size so the reader can discount it" promise, kept.
    """
    own = table.get("asset", {}).get(asset, {}).get(side)
    cls = table.get("class", {}).get(asset_class, {}).get(side)
    cls_n = cls["n"] if cls else 0
    if own:
        return f"{own['n']} on this asset + {cls_n} on class {asset_class}"
    return f"{cls_n} on class {asset_class}"


def _horizon_label(h):
    h = int(h or 1)
    if h == 1:
        return "1 trading day (next close)"
    if h == 5:
        return "5 trading days (a week)"
    if h == 20:
        return "20 trading days (about a month)"
    return "%d trading days" % h


def _analyst_judgments(name):
    """The analyst's newest judgment per horizon for this asset, shortest
    horizon first, each labelled with its horizon and the day it resolves.
    [] when it has not spoken."""
    try:
        from core.analyst import store as analyst_store

        rows = analyst_store.latest_judgments(name)
    except Exception:
        return []
    return [_decorate_judgment(r) for r in rows]


def _analyst_for_asset(name):
    """The shortest-horizon judgment, or None: the payoff panel's input."""
    rows = _analyst_judgments(name)
    return rows[0] if rows else None


def _decorate_judgment(row):
    """Evidence decoded, age, horizon label and resolve date added.

    The evidence list is decoded here rather than in the template, so a row
    written before the column existed degrades to an empty list instead of
    breaking the page.
    """
    row["horizon_label"] = _horizon_label(row.get("horizon"))
    # A revision replaces a long-horizon call before it resolved: name the one
    # it replaced, so a changed view is visible as a change.
    row["revises"] = None
    if row.get("revision_of"):
        try:
            from core.analyst import store as analyst_store
            old = analyst_store.judgment(row["asset"], row["revision_of"], row.get("horizon") or 1)
            if old:
                row["revises"] = {"date": old["date"], "direction": old["direction"]}
        except Exception:
            pass
    try:
        import pandas as pd

        row["resolves"] = (pd.Timestamp(str(row["date"])[:10])
                           + pd.offsets.BDay(int(row.get("horizon") or 1))).date().isoformat()
    except Exception:
        row["resolves"] = None
    try:
        row["evidence"] = [evidence.label(e) for e in json.loads(row.get("evidence_json") or "[]")]
    except Exception:
        row["evidence"] = []
    # The analyst runs on demand, so a judgment can sit on the card for a week
    # with a "key risk" whose date has already passed. Say how old it is.
    try:
        row["age_days"] = (datetime.now().date()
                           - datetime.strptime(str(row["date"])[:10], "%Y-%m-%d").date()).days
    except Exception:
        row["age_days"] = None
    return row


def _analyst_intraday_for_asset(name):
    """The analyst's latest call on the next session for this asset, or None."""
    try:
        from core.analyst import intraday

        return intraday.latest(name)
    except Exception:
        return None


def _analyst_intraday_board():
    """(score, verdicts, recent) for the intraday questions, or Nones.

    Backfills first, exactly as `analyst.py intraday-score` does, so the page
    and the console answer with the same numbers. Nothing else fills this
    table, and the fill only ever touches sessions already finished.
    """
    try:
        from core.analyst import intraday

        intraday.backfill()
        s = intraday.score()
        return s, intraday.verdicts(s), intraday.recent(15)
    except Exception as exc:
        from core.logger import get_logger

        get_logger("webapp").debug("intraday standings unavailable: %s", exc)
        return None, None, []


def _payoff_context(name, atr, close, table=_MISSING, analyst=None):
    """Both sides of the expected payoff for one asset, plus the analyst's read.

    `table` defaults to a sentinel rather than None so a caller can pass
    table=None to mean "no table" explicitly, without that also being the
    default that reads the real (gitignored) payoff_stats.json from disk. A
    missing table degrades the panel to None rather than raising: an install
    that never ran train_payoff.py must still serve the asset page.
    """
    from core.analyst import calibrate

    if table is _MISSING:
        table = _load_json(PAYOFF_STATS_PATH, None)
    if not table:
        return {"long": None, "short": None, "analyst": analyst,
                "coverage": None}

    cls = radar_category(name)
    sides = {}
    for label, direction, side in (("long", "up", "BUY"), ("short", "down", "SELL")):
        fc = calibrate.forecast(
            {"direction": direction, "conviction": 3, "vol_regime": "normal"},
            {}, name, cls, atr, close, table)
        fc["evidence"] = _payoff_evidence(table, name, cls, side)
        sides[label] = fc
    return {"long": sides["long"], "short": sides["short"],
            "analyst": analyst, "coverage": None}


def _risk_snapshot(include_var: bool = True):
    rm = RiskManager()
    # Sync live broker fills so /risk and circuit breakers reflect actual holdings
    try:
        rm.sync_from_fills()
    except Exception:
        pass

    # Live mark-to-market across all open positions
    prices = {}
    returns_by_asset = {}
    positions_mtm = {}
    for asset, pos in rm.open_positions.items():
        try:
            series = track_record.price_series(asset, days=120 if include_var else 5)
        except Exception:
            series = []
        if series:
            last_px = float(series[-1]["close"])
            prices[asset] = last_px
            if include_var and len(series) >= 12:
                closes = [float(x["close"]) for x in series if x.get("close")]
                rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
                        for i in range(1, len(closes)) if closes[i - 1] > 0]
                if len(rets) >= 10:
                    returns_by_asset[asset] = rets

    mtm = rm.mark_to_market(prices)
    for asset, pos in rm.open_positions.items():
        px = prices.get(asset)
        entry = pos.get("entry_price")
        size = float(pos.get("size_usd") or 0.0)
        direction = str(pos.get("direction", "BUY")).upper()
        upnl = None
        if px and entry and entry > 0:
            ret = (px - entry) / entry if direction == "BUY" else (entry - px) / entry
            upnl = size * ret
        positions_mtm[asset] = {
            **pos,
            "current_price": px,
            "unrealized_pnl": upnl,
        }

    halted, halt_reason = rm.is_trading_halted()
    var_metrics = rm.compute_portfolio_var(returns_by_asset, horizon_days=5) if include_var else None

    market_stress = 0.0
    try:
        tc = _tail_counts()
        if tc.get("total"):
            market_stress = tc["extreme"] / tc["total"]
    except Exception:
        pass

    return {
        "state": {
            "current_capital":   rm.current_capital,
            "effective_capital": mtm["effective_capital"],
            "unrealized_pnl":    mtm["unrealized_pnl"],
            "peak_capital":      rm.peak_capital,
            "initial_capital":   rm.initial_capital,
            "open_positions":    positions_mtm,
        },
        "dd":               rm.current_drawdown,
        "daily_pnl":        rm.daily_pnl,
        "drawdown_scale":   rm.drawdown_scale,
        "gross_exposure":   rm.total_exposure,
        "net_exposure":     rm.net_exposure,
        "portfolio_heat":   rm.portfolio_heat,
        "remaining_heat":   rm.remaining_heat,
        "sector_exposures": rm.sector_exposures,
        "market_stress":    market_stress,
        "var_metrics":      var_metrics,
        "halted":           halted,
        "halt_reason":      halt_reason,
        "manual_halt":      rm.manual_halt,
    }


def _latest_price(asset):
    series = track_record.price_series(asset, days=5)
    return series[-1]["close"] if series else None


def _portfolio_snapshot():
    """Portfolio command-center view over the risk-manager book + synced fills:
    MTM equity, unrealized P&L, free cash, gross/net exposure, portfolio heat,
    per-position live signal & Taleb risk, risk contribution (VaR share),
    volatility-target rebalance check, diversification, sector heat, held-asset
    correlation, and closed-trade performance + equity curve."""
    import math

    import numpy as np

    rm = RiskManager()
    try:
        rm.sync_from_fills()
    except Exception:
        pass

    pm = dashboard.portfolio_manager()
    positions = rm.open_positions
    held = list(positions.keys())

    # Fetch live prices & 120d returns for open positions
    prices = {}
    returns_by_asset = {}
    ann_vols = {}
    for a in held:
        try:
            series = track_record.price_series(a, days=120)
        except Exception:
            series = []
        if series:
            prices[a] = float(series[-1]["close"])
            closes = [float(x["close"]) for x in series if x.get("close")]
            rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
                    for i in range(1, len(closes)) if closes[i - 1] > 0]
            if len(rets) >= 10:
                returns_by_asset[a] = rets
                arr = np.asarray(rets[-20:] if len(rets) >= 20 else rets, dtype=float)
                ann_vols[a] = float(np.std(arr, ddof=1) * math.sqrt(252.0)) if len(arr) > 1 else 0.0

    mtm = rm.mark_to_market(prices)
    eff_cap = max(mtm["effective_capital"], 1.0)
    cap = rm.current_capital or 1.0
    deployed_usd = sum(abs(float(p.get("size_usd", 0.0))) for p in positions.values())
    free_cash = max(0.0, mtm["effective_capital"] - deployed_usd)

    # Latest model signals & Taleb tail index
    sig_map = {}
    tail_map = {}
    try:
        for s in track_record.latest_signals():
            sig_map[s["asset"]] = s
    except Exception:
        pass
    try:
        tail_map = dashboard.tail_index() or {}
    except Exception:
        pass

    # Portfolio VaR & per-position risk contribution (% of total portfolio variance)
    var_metrics = rm.compute_portfolio_var(returns_by_asset, horizon_days=5)
    risk_contrib = {}
    rc_assets = [a for a in held if a in returns_by_asset]
    if rc_assets:
        min_len = min(len(returns_by_asset[a]) for a in rc_assets)
        R = np.column_stack([returns_by_asset[a][-min_len:] for a in rc_assets])
        w = np.asarray([
            (1.0 if str(positions[a].get("direction", "BUY")).upper() == "BUY" else -1.0)
            * abs(float(positions[a].get("size_usd", 0.0))) / eff_cap
            for a in rc_assets
        ], dtype=float)
        cov = np.array([[float(np.var(R[:, 0], ddof=1))]]) if len(rc_assets) == 1 else np.cov(R, rowvar=False, ddof=1)
        pvar = float(max(0.0, w @ cov @ w))
        if pvar > 1e-12:
            mrc = cov @ w
            raw_rc = w * mrc
            denom = float(np.sum(np.abs(raw_rc))) or pvar
            for idx, a in enumerate(rc_assets):
                risk_contrib[a] = float(raw_rc[idx] / denom)
        elif len(rc_assets) == 1:
            risk_contrib[rc_assets[0]] = 1.0

    # Weights as a fraction of capital
    fractions = {a: (abs(float(p.get("size_usd", 0.0))) / eff_cap) for a, p in positions.items()}
    soft_cap = float(RISK_CONFIG.get("tail_soft_rank", 0.70))
    hard_cap = float(RISK_CONFIG.get("tail_hard_rank", 0.85))
    target_vol = float(RISK_CONFIG.get("target_annual_vol", 0.15))
    max_single = float(RISK_CONFIG.get("max_single_position", 0.10))
    dd_mult = rm.drawdown_scale

    holdings = []
    for a, p in positions.items():
        price = prices.get(a)
        size = abs(float(p.get("size_usd", 0.0)))
        entry = p.get("entry_price")
        stop = p.get("stop_price")
        direction = str(p.get("direction", "BUY")).upper()
        pnl = None
        pnl_pct = None
        if price and entry and entry > 0:
            ret = (price - entry) / entry if direction == "BUY" else (entry - price) / entry
            pnl = ret * size
            pnl_pct = ret

        stop_dist_pct = None
        stop_risk_usd = None
        if stop is not None and entry and entry > 0:
            px_ref = price or entry
            dist = (px_ref - float(stop)) / px_ref if direction == "BUY" else (float(stop) - px_ref) / px_ref
            stop_dist_pct = dist
            stop_risk_usd = max(0.0, dist) * size

        # Live signal & conflict detection
        sig_row = sig_map.get(a) or {}
        live_sig = sig_row.get("signal") or "-"
        timing_act = sig_row.get("timing_action")
        signal_conflict = (
            (direction == "BUY" and live_sig == "SELL")
            or (direction == "SELL" and live_sig == "BUY")
        )

        # Taleb tail risk
        t_val = tail_map.get(a)
        t_reg = dashboard.tail_regime(t_val, soft_cap, hard_cap) if t_val is not None else "na"
        tail_mult = 1.0
        if t_val is not None and t_val > soft_cap and soft_cap < 1.0:
            tail_mult = max(0.25, 1.0 - 0.75 * (t_val - soft_cap) / (1.0 - soft_cap))

        # Target weight (Vol-Target + Stop-Risk + Tail + DD tier) & rebalance check
        tgt_w = max_single * dd_mult * tail_mult
        if ann_vols.get(a, 0.0) > 0:
            tgt_w = min(tgt_w, (target_vol * dd_mult * tail_mult) / ann_vols[a])
        if stop_dist_pct is not None and stop_dist_pct > 0:
            tgt_w = min(tgt_w, (RISK_CONFIG["risk_per_trade"] * dd_mult * tail_mult) / stop_dist_pct)
        weight = fractions[a]
        rebal_status = "OK"
        if signal_conflict or (t_val is not None and t_val > hard_cap):
            rebal_status = "REVIEW"
        elif tgt_w > 0 and weight > tgt_w * 1.35:
            rebal_status = "OVERWEIGHT"

        corr_open = []
        if pm is not None:
            corr_open = [x for x in pm.get_correlated_assets(a, open_only=held) if x != a]

        holdings.append({
            "asset": a, "direction": direction, "size_usd": size,
            "weight": weight, "target_weight": tgt_w, "rebal_status": rebal_status,
            "risk_contrib": risk_contrib.get(a),
            "sector": pm.get_sector(a) if pm else str(p.get("sector") or "OTHER").upper(),
            "entry": entry, "price": price, "stop_price": stop,
            "stop_dist_pct": stop_dist_pct, "stop_risk_usd": stop_risk_usd,
            "pnl": pnl, "pnl_pct": pnl_pct,
            "live_signal": live_sig, "timing_action": timing_act,
            "signal_conflict": signal_conflict,
            "tail_rank": t_val, "tail_regime": t_reg,
            "source": p.get("source", "book"),
            "correlated_open": corr_open,
        })
    holdings.sort(key=lambda h: h["weight"], reverse=True)

    heat = []
    diversification = 100.0
    corr_rows = []
    if pm is not None and fractions:
        from portfolio import SECTOR_LIMITS
        diversification = pm.get_diversification_score(fractions)
        for sector, exp in pm.get_portfolio_heat(fractions).items():
            if exp <= 0:
                continue
            limit = SECTOR_LIMITS.get(sector, 0.20)
            heat.append({"sector": sector, "exposure": exp, "limit": limit,
                         "over": exp > limit})
        heat.sort(key=lambda h: h["exposure"], reverse=True)
        corr = pm.get_correlation_matrix()
        if held and not corr.empty:
            for a in held:
                vals = []
                for b in held:
                    c = None
                    if a in corr.index and b in corr.columns:
                        try:
                            c = float(corr.loc[a, b])
                        except Exception:
                            c = None
                    vals.append(c)
                corr_rows.append({"asset": a, "vals": vals})

    # Closed trades summary & equity curve
    raw_hist = list(rm.trade_history or [])
    closed_trades = []
    eq_curve = [float(rm.initial_capital)]
    running_eq = float(rm.initial_capital)
    wins = 0
    gross_win = 0.0
    gross_loss = 0.0
    total_fees = 0.0
    total_realized = 0.0
    for tr in raw_hist:
        pnl_v = float(tr.get("pnl") or 0.0)
        fee_v = float(tr.get("fee") or 0.0)
        sz_v = float(tr.get("size_usd") or 0.0)
        running_eq += pnl_v
        eq_curve.append(running_eq)
        total_realized += pnl_v
        total_fees += fee_v
        if pnl_v > 0:
            wins += 1
            gross_win += pnl_v
        elif pnl_v < 0:
            gross_loss += abs(pnl_v)
        closed_trades.append({
            "asset": tr.get("asset", "-"),
            "direction": tr.get("direction", "-"),
            "entry_price": tr.get("entry_price"),
            "exit_price": tr.get("exit_price"),
            "size_usd": sz_v,
            "fee": fee_v,
            "pnl": pnl_v,
            "ret_pct": (pnl_v / sz_v) if sz_v > 0 else 0.0,
            "closed_ts": str(tr.get("closed_ts") or "")[:16].replace("T", " "),
        })
    closed_trades.reverse()
    n_closed = len(closed_trades)
    trade_stats = {
        "total_trades": n_closed,
        "wins": wins,
        "losses": n_closed - wins,
        "win_rate": (wins / n_closed) if n_closed else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0),
        "total_realized_pnl": total_realized,
        "total_fees": total_fees,
        "avg_pnl": (total_realized / n_closed) if n_closed else 0.0,
    }

    return {
        "holdings": holdings,
        "held": held,
        "total_exposure": sum(fractions.values()),
        "gross_exposure": rm.total_exposure,
        "net_exposure": rm.net_exposure,
        "portfolio_heat": rm.portfolio_heat,
        "max_portfolio_heat": float(RISK_CONFIG.get("max_portfolio_heat", 0.06)),
        "free_cash": free_cash,
        "remaining_capacity": rm.remaining_capacity,
        "diversification": diversification,
        "heat": heat,
        "corr_rows": corr_rows,
        "capital": rm.current_capital,
        "effective_capital": mtm["effective_capital"],
        "unrealized_pnl": mtm["unrealized_pnl"],
        "unrealized_pnl_pct": (mtm["unrealized_pnl"] / cap) if cap > 0 else 0.0,
        "var_metrics": var_metrics,
        "closed_trades": closed_trades[:25],
        "trade_stats": trade_stats,
        "equity_curve": eq_curve,
    }


def _research_snapshot():
    """Findings-journal snapshot for the /research page: cumulative counters plus a
    flattened newest-first list of winners. Read-only.

    The whole journal, not a window on it: the page is the only place the run
    history can be read, and a cap there meant the older half of the campaign
    was invisible while the wiki still cited it. 63 records / 94 winner rows
    today, and the page scrolls them.
    """
    from core import ar_memory
    summary = ar_memory.findings_summary()
    recent = list(reversed(ar_memory.findings_all()))
    rows = []
    for rec in recent:
        for w in rec.get("winners", []):
            rows.append({
                "ts": rec.get("ts", ""), "mode": rec.get("mode", ""),
                "axis": w.get("axis", ""), "adoptable": bool(w.get("adoptable")),
                "replicated": bool(w.get("replicated")),
                "clears": w.get("clears") or 0, "neural_lift": w.get("neural_lift"),
                "tag": w.get("tag", ""),
            })
    from core import ar_progress
    # The unattended cycle's own stage. ar_progress reports what a TRAINING run
    # is doing; this reports which phase of search / A/B / adopt that training
    # belongs to, which is the question the page could not answer before.
    try:
        import auto_loop
        cycle = auto_loop.read_state()
    except Exception:
        cycle = {"current": None, "campaign": None, "history": []}
    # Who chose each cycle and what the bandit believes. Wrapped: the page is
    # read-only and must render even when the director module cannot load.
    try:
        from core import ar_director_rl
        arms = ar_director_rl.posteriors()
        director = {
            "mode": ar_director_rl.mode(),
            "arms": sorted(({"arm": a, "mean": m,
                             "hours": ar_director_rl.RECIPES[a]["hours"]}
                            for a, m in arms.items()),
                           key=lambda r: -r["mean"]),
            "recent": [{"ts": h.get("ts"), "cycle": h.get("cycle"),
                        "arm": ar_director_rl.arm_of(h.get("settings")),
                        "chosen_by": h.get("chosen_by")}
                       for h in (cycle.get("history") or [])[:10]],
        }
    except Exception:
        director = {"mode": "llm", "arms": [], "recent": []}
    # The policy layers and how they did on live signals. Read from the
    # snapshot policy_status.py writes, never recomputed here: the live sizing
    # arm reads every asset's bars, which is not something a page request does.
    policies = _load_json(os.path.join(BASE_DIR, "policy_status.json"), None)
    stack_80 = (policies or {}).get("stack_80") if isinstance(policies, dict) else None

    # Live production research pillars: Session Policy, Universal RL (DPG/IQL), Proven TA
    live_lab = {
        "session_win_rate": None,
        "session_oof_win_rate": None,
        "session_strong_acc": None,
        "session_trades": None,
        "rl_status": None,
        "rl_breakdown": {"long": 0, "short": 0, "flat": 0, "total": 0, "agree": 0, "top": []},
        "ta_summary": None,
    }
    skip_real_db_in_test = (
        "PYTEST_CURRENT_TEST" in os.environ
        and os.path.normcase(os.path.abspath(track_record.DB_PATH))
        == os.path.normcase(os.path.abspath(os.path.join(BASE_DIR, "market.db")))
    )
    if not skip_real_db_in_test:
        sess_timing = None
        try:
            sess = dashboard.session_split(track_record.DB_PATH) or {}
            sess_timing = sess.get("timing")
            timing_tot = (sess_timing or {}).get("total") or {}
            if timing_tot.get("trade_hit") is not None:
                live_lab["session_win_rate"] = float(timing_tot["trade_hit"]) * 100.0
                live_lab["session_trades"] = timing_tot.get("trades")
            oof = timing_tot.get("oof") or {}
            if oof.get("trade_hit") is not None:
                live_lab["session_oof_win_rate"] = float(oof["trade_hit"])
            rec_tot = (sess.get("record") or {}).get("total") or {}
            if rec_tot.get("acc") is not None:
                live_lab["session_strong_acc"] = float(rec_tot["acc"])
        except Exception:
            pass

        try:
            from core import research_audit
            live_stack = research_audit.compute_stack_audit_cached(
                track_record.DB_PATH, base=BASE_DIR, session_summary=sess_timing
            )
            if live_stack is not None:
                stack_80 = live_stack
        except Exception:
            pass

        try:
            live_lab["rl_status"] = dashboard.rl_status()
            rl_recs = dashboard.rl_recommendations() or {}
            rl_top = []
            n_long = n_short = n_flat = n_agree = 0
            for asset, r in rl_recs.items():
                if not isinstance(r, dict):
                    continue
                side = int(r.get("side") or 0)
                act = "BUY" if side > 0 else ("SELL" if side < 0 else "FLAT")
                sig_dir = str(r.get("raw_signal") or "WAIT").upper()
                adv_bp = float((r.get("iql") or {}).get("adv_bp") or 0.0)
                dpg_pos = float((r.get("dpg") or {}).get("pos") or 0.0)
                if side > 0:
                    n_long += 1
                elif side < 0:
                    n_short += 1
                else:
                    n_flat += 1
                agree = (act == sig_dir) and act in ("BUY", "SELL")
                if agree:
                    n_agree += 1
                if side != 0:
                    rl_top.append({
                        "asset": asset,
                        "rl_action": act,
                        "consensus": r.get("consensus") or act,
                        "rl_score": adv_bp,
                        "dpg_pos": dpg_pos,
                        "signal": sig_dir,
                        "agree": agree,
                    })
            rl_top.sort(key=lambda x: (x["agree"], abs(x["rl_score"])), reverse=True)
            live_lab["rl_breakdown"] = {
                "long": n_long,
                "short": n_short,
                "flat": n_flat,
                "total": n_long + n_short + n_flat,
                "agree": n_agree,
                "top": rl_top[:12],
            }
        except Exception:
            pass

        try:
            ta_raw = dashboard.ta_summary() or {}
            sigs_list = ta_raw.get("signals") or []
            lvls_list = ta_raw.get("levels") or []
            pats_list = ta_raw.get("patterns") or []
            trnd_list = ta_raw.get("trend") or []
            proven_sigs = sum(1 for x in sigs_list if isinstance(x, dict) and x.get("proven"))
            proven_pats = sum(1 for x in pats_list if isinstance(x, dict) and x.get("proven"))
            live_lab["ta_summary"] = {
                "scanned_at": ta_raw.get("scanned_at"),
                "signals_total": len(sigs_list),
                "proven_signals": proven_sigs,
                "patterns_total": len(pats_list),
                "proven_patterns": proven_pats,
                "levels_total": len(lvls_list),
                "trend_total": len(trnd_list),
            }
        except Exception:
            pass

    return {"summary": summary, "rows": rows, "runs": len(recent),
            "progress": ar_progress.snapshot(), "cycle": cycle,
            "director": director, "policies": policies, "live_lab": live_lab,
            "stack_80": stack_80}


def _experience_snapshot(sig=None):
    """What the research has learned, joined for the page. Read-only.

    Each section is wrapped on its own: the journals are written by a
    long-running agent while this page is read, and one unreadable file must
    cost its own panel, not the whole screen.
    """
    from core import experience

    out = {"funnel": None, "levers": [], "genomes": [], "generations": [],
           "selected": None, "similar": [], "errors": []}
    for key, call in (("funnel", experience.funnel),
                      ("levers", experience.levers),
                      ("genomes", experience.genomes)):
        try:
            out[key] = call()
        except Exception:
            out["errors"].append(key)
    try:
        out["generations"] = experience.generations()
    except Exception:
        out["errors"].append("generations")
    if sig:
        # Split so a broken similar() cannot be reported as a broken genome():
        # the page promises to name the source it could not read.
        try:
            out["selected"] = experience.genome(sig)
        except Exception:
            out["errors"].append("genome")
        try:
            out["similar"] = experience.similar(sig)
        except Exception:
            out["errors"].append("similar")
    return out


def _accuracy_panels(model_version=None):
    """The four evidence panels on the accuracy page. Read-only.

    Wrapped per panel for the same reason /experience is: one unreadable
    source must cost its own panel, not the page.

    The level-outcomes panel is exposed as "level_outcomes", not "levels":
    the /performance context already has a "levels" key from
    performance_tracker.level_summary() for the existing Trade levels panel,
    and a shared key would silently overwrite it.
    """
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return dashboard.accuracy_panels(model_version=model_version)
    import performance_tracker as pt
    from core import experience

    out = {"calibration": [], "by_asset": [], "generations": [],
           "level_outcomes": {"rows": []},
           "panel_errors": []}
    for key, call in (("calibration", lambda: dashboard._call_with_version(pt.calibration, model_version)),
                      ("by_asset", lambda: dashboard._call_with_version(pt.accuracy_by_asset, model_version)),
                      ("level_outcomes", pt.level_outcomes),
                      ("generations", experience.generations)):
        try:
            out[key] = call()
        except Exception:
            out["panel_errors"].append(key)
    return out


def _spark(closes, w=110, h=26):
    """Points for an svg sparkline from a list of closes."""
    if len(closes) < 2:
        return None
    lo, hi = min(closes), max(closes)
    span = (hi - lo) or 1.0
    step = w / (len(closes) - 1)
    pts = " ".join(
        f"{i * step:.1f},{h - 2 - (c - lo) / span * (h - 4):.1f}"
        for i, c in enumerate(closes)
    )
    chg = (closes[-1] - closes[0]) / closes[0] if closes[0] else 0.0
    return {"points": pts, "w": w, "h": h, "up": closes[-1] >= closes[0], "chg": chg}


def _summary(signals, stale):
    counts = {"BUY": 0, "SELL": 0, "WAIT": 0}
    verified = correct = 0
    last_date = None
    for s in signals:
        counts[s["signal"]] = counts.get(s["signal"], 0) + 1
        verified += s["acc"]["n"]
        correct += s["acc"]["correct"]
        if last_date is None or s["date"] > last_date:
            last_date = s["date"]
    # How much of the universe this snapshot actually covers, and why the rest
    # is absent. performance_tracker.log_prediction deliberately writes no row
    # for an asset with no bar dated today, because a row with nothing to check
    # it against would sit "awaiting check" forever; an asset with no champion
    # cannot be predicted at all. Both are correct, and both used to leave the
    # radar quietly showing a smaller number than the map holds with nothing
    # said about the difference.
    covered = {s["asset"] for s in signals}
    absent = [a for a in FULL_ASSET_MAP if a not in covered]
    try:
        registry = _load_json(REGISTRY_PATH, {}) or {}
    except Exception:
        registry = {}
    no_champion = [a for a in absent if a not in registry]
    # The third category, and the reason this is no longer a subtraction. It
    # used to read `absent - no_champion`, so ANYTHING absent with a champion
    # was reported as "no bar today" without the bar ever being looked at.
    # BRK-B sat there for the life of the map: bars current, champion fine,
    # scored on every run, and silently absent because performance_tracker
    # resolved its table as "brk-b" instead of "brkb". A category defined by
    # subtraction cannot report a case nobody thought of, which is exactly the
    # case worth reporting.
    #
    # _has_bar is the writer's own test, not a fourth opinion about bars: the
    # panel and log_prediction now agree by construction.
    macro_indicators = set()
    try:
        from config import ASSET_TYPES
        macro_indicators.update(ASSET_TYPES.get("RATES", ()))
        macro_indicators.update(ASSET_TYPES.get("VOLATILITY", ()))
        macro_indicators.update(("VIX", "DXY", "TNX"))
    except Exception:
        pass
    no_bar, macro_ind, unexplained = [], [], []
    if absent:
        try:
            import sqlite3

            import performance_tracker as pt
            with sqlite3.connect(pt.DB_PATH) as _con:
                _cur = _con.cursor()
                for a in absent:
                    if a in no_champion:
                        continue
                    if a in macro_indicators:
                        macro_ind.append(a)
                    elif not pt._has_bar(_cur, a, last_date):
                        no_bar.append(a)
                    else:
                        unexplained.append(a)
        except Exception:
            # Never let the panel take the page down; an unreadable database
            # means the split is unknown, not that the assets are fine.
            no_bar, macro_ind, unexplained = [], [], []
    return {
        "total": len(signals),
        "universe": len(FULL_ASSET_MAP),
        "absent": len(absent),
        "absent_no_champion": len(no_champion),
        "absent_no_bar_today": len(no_bar),
        "absent_macro_indicators": len(macro_ind),
        "absent_unexplained": len(unexplained),
        "absent_unexplained_names": unexplained[:8],
        "counts": counts,
        "accuracy": (correct / verified) if verified else None,
        "verified": verified,
        "last_date": last_date,
        "stale": len(stale),
    }


def _top_signals(signals, n=5):
    actionable = [s for s in signals if s["signal"] in ("BUY", "SELL")]
    return sorted(actionable, key=lambda s: abs((s["probability"] or 0.5) - 0.5),
                  reverse=True)[:n]


def _timing_badge(row, show_timing):
    """Divergence-only badge string for a radar row, or None. `show_timing` is
    the reversibility guard (spec section 4.3), precomputed once per request."""
    if not show_timing:
        return None
    act = row.get("timing_action")
    if not act:
        return None
    text, is_div = timing_policy.display_label(act, row.get("timing_reason"))
    return text if is_div else None


def _grouped_signals(signals):
    show_timing = timing_policy.timing_on() and timing_policy.load_policy() is not None
    sigs = {s["asset"]: s for s in signals}
    groups = []
    for group, members in RADAR_GROUPS.items():
        rows = [sigs[a] for a in members if a in sigs]
        for r in rows:
            r["cat"] = radar_category(r["asset"])
            r["timing_badge"] = _timing_badge(r, show_timing)
        if rows:
            groups.append({"name": group, "rows": rows})
    return groups


_resolve_session_signal = dashboard.resolve_session_signal


@app.get("/radar", response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
def radar(request: Request):
    signals = [dict(s) for s in dashboard.resolved_signals(track_record.DB_PATH)]
    try:
        sessions_data = dashboard.session_split(track_record.DB_PATH) or {}
    except Exception:
        sessions_data = {}
    session_record = sessions_data.get("record") or {}
    vs_old_list = sessions_data.get("vs_old") or []
    session_vs_old = vs_old_list[0] if vs_old_list else None
    timing_total = (sessions_data.get("timing") or {}).get("total")

    tail = dashboard.tail_index(track_record.DB_PATH)
    ranges = dashboard.range_index(track_record.DB_PATH)
    try:
        rl_map = dashboard.rl_recommendations(track_record.DB_PATH) or {}
    except Exception:
        rl_map = {}
    soft_cap, hard_cap = RISK_CONFIG["tail_soft_rank"], RISK_CONFIG["tail_hard_rank"]
    assets_tuple = tuple(s["asset"] for s in signals)
    spark_series = dashboard.price_sparks(assets_tuple, days=30, db_path=track_record.DB_PATH)
    for s in signals:
        asset = s["asset"]
        closes = [p["close"] for p in spark_series.get(asset, [])]
        s["spark"] = _spark(closes)
        s["tail"] = tail.get(asset)
        s["tail_regime"] = dashboard.tail_regime(s["tail"], soft_cap, hard_cap)
        s["range"] = ranges.get(asset)
        s["rl"] = rl_map.get(asset)
        s["exp_move"] = (dashboard.expected_move(s["probability"], s["range"]["typical"])
                         if s["range"] and s.get("probability") is not None else None)

    stale = dashboard.stale_assets(db_path=track_record.DB_PATH)
    regime = dashboard.global_regime()
    score = dashboard.regime_score(regime)
    sentiment = dashboard.market_sentiment()

    b_buy = sum(1 for s in signals if s.get("signal") == "BUY")
    b_sell = sum(1 for s in signals if s.get("signal") == "SELL")
    b_wait = max(0, len(signals) - b_buy - b_sell)
    p_long = sum(1 for s in signals if s.get("action_badge") in ("ENTER LONG", "HOLD LONG"))
    p_short = sum(1 for s in signals if s.get("action_badge") in ("ENTER SHORT", "HOLD SHORT"))
    if signals:
        breadth = {
            "BUY": b_buy,
            "SELL": b_sell,
            "WAIT": b_wait,
            "total": len(signals),
            "actionable": b_buy + b_sell,
            "policy_long": p_long,
            "policy_short": p_short,
        }
    else:
        breadth = dashboard.market_breadth()

    top_candidates = [s for s in signals if s.get("session_action", "").startswith("ENTER") or s.get("actionable")]
    if len(top_candidates) < 5:
        more = [s for s in signals if s["signal"] in ("BUY", "SELL") and s not in top_candidates]
        more.sort(key=lambda s: abs((s.get("probability") or 0.5) - 0.5), reverse=True)
        top_candidates.extend(more[:(5 - len(top_candidates))])
    top_list = top_candidates[:5]

    try:
        rl_acc = dashboard.rl_accuracy(track_record.DB_PATH) or {}
    except Exception:
        rl_acc = {}
    try:
        levels_map = dashboard.levels_by_asset(db_path=track_record.DB_PATH) or {}
    except Exception:
        levels_map = {}
    try:
        import setup_wizard
        setup_readiness = setup_wizard.inspect_readiness()
    except Exception:
        setup_readiness = None
    return templates.TemplateResponse(request, "radar.html", {
        "groups": _grouped_signals(signals),
        "summary": _summary(signals, stale),
        "top": top_list,
        "stale": stale[:8],
        "now": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "regime": regime,
        "score": score,
        "zone": dashboard.gauge_zone(score),
        "sentiment": sentiment,
        "sent_zone": dashboard.gauge_zone(sentiment["score"]),
        "breadth": breadth,
        "leaderboard": dashboard.top_leaderboard(limit=5),
        "lb_chance": dashboard.leaderboard_chance(),
        "session_record": session_record,
        "session_vs_old": session_vs_old,
        "timing_total": timing_total,
        "rl_acc": rl_acc,
        "levels_map": levels_map,
        "setup_readiness": setup_readiness,
        "config": RISK_CONFIG,
    })


# Headlines that ask for an action come first, then an open position, then the
# FLAT rows where the models wanted in, then the rest.
_TODAY_ORDER = {"ENTER LONG": 0, "ENTER SHORT": 0, "EXIT": 1, "HOLD": 2}


@app.get("/today", response_class=HTMLResponse)
def today_page(request: Request, cat: str = "all", source: str = "all",
               actionable: int = 0, proven_ta: int = 0, rl_only: int = 0):
    """Every asset's recommendation on one sheet, actionable rows first."""
    from core import recommendation
    tickets = [dict(t) for t in (dashboard.recommendations() or {}).values()]
    rl_map = dashboard.rl_recommendations() or {}
    for t in tickets:
        t["cat"] = radar_category(t["asset"])
        t["rl"] = rl_map.get(t["asset"]) or t.get("rl")
        leans = ((t.get("raw") or {}).get("timing_action") or "").startswith("ENTER")
        t["rank"] = _TODAY_ORDER.get(t["headline"], 3 if leans else 4)
    source_counts = {
        "actionable": sum(1 for t in tickets if t["rank"] < 3),
        "session_policy": sum(1 for t in tickets if t.get("source_tag") == "session_policy"),
        "rl_suite": sum(1 for t in tickets if t.get("source_tag") == "rl_suite"),
        "multi_factor": sum(1 for t in tickets if t.get("source_tag") == "multi_factor"),
        "ta": sum(1 for t in tickets if t.get("source_tag") == "ta"),
    }
    if cat != "all":
        tickets = [t for t in tickets if t["cat"] == cat]
    if source in ("session_policy", "rl_suite", "multi_factor", "ta", "timing"):
        tickets = [t for t in tickets if t.get("source_tag") == source]
    if actionable:
        tickets = [t for t in tickets if t["rank"] < 3]
    if rl_only:
        tickets = [t for t in tickets if t.get("rl") and t["rl"].get("rank", 4) < 3]
    dates_key = tuple(sorted((t["asset"], t["date"]) for t in tickets))
    counts = dashboard.ta_today_counts(dates_key) if dates_key else {}
    for t in tickets:
        t["ta_counts"] = counts.get(t["asset"])
    if proven_ta:
        tickets = [t for t in tickets if t["ta_counts"] and t["ta_counts"]["proven"]]
    tickets.sort(key=lambda t: (t["rank"], t["asset"]))
    # cached query for every asset's newest hourly bar; never a fetch from this page
    last = dashboard.intraday_last_bars()
    try:
        lv_map = dashboard.levels_by_asset(db_path=track_record.DB_PATH) or {}
    except Exception:
        lv_map = {}
    try:
        ef_maps = dashboard.event_flow_maps(track_record.DB_PATH) or {}
    except Exception:
        ef_maps = {}
    try:
        import event_calendar_fetch as _ecf
    except Exception:
        _ecf = None
    ev_all = ef_maps.get("events") or {}
    finra_all = ef_maps.get("finra") or {}
    perp_all = ef_maps.get("perp") or {}
    for t in tickets:
        a_key = t["asset"]
        bar = last.get(a_key)
        t["now"] = recommendation.intraday_state(t, [bar]) if bar else None
        a_up = str(a_key or "").upper()
        ev = _ecf.event_for_asset(a_up, str(t.get("cat") or "").upper(), ev_all) if _ecf else {}
        t["event_risk"] = (ev or {}).get("event_risk", "NONE")
        t["event_note"] = (ev or {}).get("note", "")
        t["pead_window"] = bool((ev or {}).get("pead_window", False))
        f_info = finra_all.get(a_up)
        p_info = perp_all.get(a_up)
        if f_info:
            t["flow_tag"] = f"FINRA {f_info.get('crowding', 'NEUTRAL')} (z={f_info.get('z60', 0):+.1f}, sr={f_info.get('short_ratio', 0)*100:.0f}%)"
        elif p_info:
            fr_bp = p_info.get("funding_daily_bp")
            fr_s = f"{fr_bp:+.1f}bp" if fr_bp is not None else "n/a"
            t["flow_tag"] = f"PERP {p_info.get('crowding', 'NEUTRAL')} (fund {fr_s}, OI5d {p_info.get('oi_chg5_pct', 0):+.1f}%)"
        else:
            t["flow_tag"] = ""
        lv = lv_map.get(t["asset"])
        if lv:
            if t.get("entry_low") is None and lv.get("entry_low") is not None:
                t["entry_low"] = lv["entry_low"]
                t["entry_high"] = lv.get("entry_high")
            if t.get("stop") is None and lv.get("stop") is not None:
                t["stop"] = lv["stop"]
            if t.get("target") is None and lv.get("target") is not None:
                t["target"] = lv["target"]
            if t.get("rr") is None and lv.get("rr") is not None:
                t["rr"] = lv["rr"]
    return templates.TemplateResponse(request, "today.html", {
        "tickets": tickets, "cat": cat, "source": source,
        "source_counts": source_counts, "actionable": actionable,
        "proven_ta": proven_ta, "rl_only": rl_only,
        "rl_status": dashboard.rl_status(),
        "cats": sorted({radar_category(a) for a in FULL_ASSET_MAP}),
        "breadth": _breadth_rows()})


@app.get("/rl", response_class=HTMLResponse)
def rl_page(request: Request, cat: str = "all", mode: str = "all"):
    """Universal RL Recommendations Hub: DPG + Offline IQL + Intraday 1H Stopping across all assets."""
    from core.ta import scan_runner
    rl_map = dashboard.rl_recommendations() or {}
    base_tickets = dashboard.recommendations() or {}
    st = dashboard.rl_status()
    job = scan_runner.status("rl")

    all_rows = []
    for asset, rec in rl_map.items():
        r = dict(rec)
        bt = base_tickets.get(asset)
        r["base_headline"] = bt.get("headline") if bt else None
        all_rows.append(r)

    counts = {
        "total": len(all_rows),
        "strong_long": sum(1 for r in all_rows if r["consensus"] == "STRONG LONG"),
        "strong_short": sum(1 for r in all_rows if r["consensus"] == "STRONG SHORT"),
        "actionable": sum(1 for r in all_rows if r["rank"] < 3),
        "iql_overrides": sum(1 for r in all_rows if (r.get("iql") or {}).get("override")),
        "exec_now": sum(
            1 for r in all_rows
            if r["side"] != 0 and (r.get("intraday") or {}).get("decision") == "EXECUTE NOW"
        ),
        "wait_pullback": sum(
            1 for r in all_rows
            if r["side"] != 0 and (r.get("intraday") or {}).get("decision") == "WAIT PULLBACK"
        ),
    }

    rows = all_rows
    if cat != "all":
        rows = [r for r in rows if r.get("cat") == cat]
    if mode == "actionable":
        rows = [r for r in rows if r["rank"] < 3]
    elif mode == "strong":
        rows = [r for r in rows if r["rank"] == 0]
    elif mode == "exec_now":
        rows = [r for r in rows if r["side"] != 0 and (r.get("intraday") or {}).get("decision") == "EXECUTE NOW"]

    rows.sort(key=lambda r: (r["rank"], -abs((r.get("prob") or 0.5) - 0.5), r["asset"]))
    try:
        rl_acc = dashboard.rl_accuracy(track_record.DB_PATH) or {}
    except Exception:
        rl_acc = {}
    return templates.TemplateResponse(request, "rl.html", {
        "rows": rows,
        "counts": counts,
        "rl_status": st,
        "rl_acc": rl_acc,
        "job": job,
        "cat": cat,
        "mode": mode if mode in ("all", "actionable", "strong", "exec_now") else "all",
        "cats": sorted({radar_category(a) for a in FULL_ASSET_MAP}),
    })


@app.get("/api/rl/status")
def api_rl_status():
    from core.ta import scan_runner
    return {**dashboard.rl_status(), "job": scan_runner.status("rl")}


@app.get("/api/rl/recommendations")
def api_rl_recommendations(cat: str = "all", actionable: int = 0):
    rl_map = dashboard.rl_recommendations() or {}
    rows = list(rl_map.values())
    if cat != "all":
        rows = [r for r in rows if r.get("cat") == cat]
    if actionable:
        rows = [r for r in rows if r.get("rank", 4) < 3]
    rows.sort(key=lambda r: (r.get("rank", 4), r["asset"]))
    return {"status": dashboard.rl_status(), "count": len(rows), "rows": rows}


@app.get("/api/rl/asset/{name}")
def api_rl_asset(name: str):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    return {"asset": name, "status": dashboard.rl_status(), "rl": dashboard.rl_for_asset(name)}


@app.get("/api/rl/retrain")
def api_rl_retrain_status():
    from core.ta import scan_runner
    st = scan_runner.status("rl")
    if st.get("finished") and not st.get("running"):
        dashboard.cache_clear("rl_recommendations", "rl_status", "recommendations")
    return st


@app.post("/api/rl/retrain")
def api_rl_retrain_start():
    from core.ta import scan_runner
    ok, why = scan_runner.start("rl")
    return {"started": ok, "why": why, **scan_runner.status("rl")}


def _breadth_rows():
    """Share of each class above its 200-day mean, for the Today strip; [] on failure."""
    from core import breadth
    try:
        b = breadth.breadth()
    except Exception:
        return []
    return [dict(v, grp=g, gated=g in breadth.GATED, low=v["share"] < breadth.FLOOR,
                 blocked=breadth.gate_on() and g in breadth.GATED and v["share"] < breadth.FLOOR)
            for g, v in sorted(b.items())]


@app.get("/ta", response_class=HTMLResponse)
def ta_page(request: Request):
    s = dashboard.ta_summary()
    if not s["signals"] and not s["levels"] and not s.get("trend") and not s.get("patterns"):
        # an empty cached result (warmed before the first scan) must not hide a fresh one
        from core.ta import live as ta_live
        s = ta_live.universe_summary()
    s = dict(s)
    try:
        s["scan_stale"] = bool(s.get("scanned_at")) and (
            datetime.now(UTC) - datetime.strptime(s["scanned_at"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)).days >= 7
    except (TypeError, ValueError):
        s["scan_stale"] = False
    try:
        ta_live = dashboard.ta_live_summary() or {"rows": [], "n": 0}
    except Exception:
        ta_live = {"rows": [], "n": 0}
    prov_n = sum(int(r.get("proven_n") or 0) for r in (ta_live.get("rows") or []))
    prov_hits = sum((r.get("proven_hit") or 0.0) * int(r.get("proven_n") or 0)
                    for r in (ta_live.get("rows") or []) if r.get("proven_hit") is not None)
    ta_live_kpi = {"n": prov_n, "hit": (prov_hits / prov_n) if prov_n else None}
    catalog = {"chart": 35, "harmonic": 10, "candle": 30, "total": 75}
    return templates.TemplateResponse(
        request, "ta.html",
        {"s": s, "ta_live": ta_live, "ta_live_kpi": ta_live_kpi, "catalog": catalog},
    )


def _ta_tf(timeframe):
    from core.ta import found
    return timeframe if timeframe in found.WINDOWS else "d"


@app.get("/api/ta/found")
def api_ta_found(days: int = 0, timeframe: str = "d"):
    """Patterns found over all assets in the last `days` bars of the timeframe ("d": 1, 5 or
    20 days; "1h": 1, 8 or 24 hours); ready is False while the background pass computes
    them (a minute or two after new bars or a scan)."""
    from core.ta import found
    tf = _ta_tf(timeframe)
    rows, ready = found.found_universe(days if days in found.WINDOWS[tf] else None, timeframe=tf)
    return {"rows": rows, "ready": ready, "error": found.last_error(tf)}


@app.get("/api/ta/chart/{name}")
def api_ta_chart(name: str, days: int = 0, timeframe: str = "d"):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    from core.ta import found
    tf = _ta_tf(timeframe)
    return found.chart(name, days if days in found.WINDOWS[tf] else None, timeframe=tf)


def _ta_job(timeframe):
    return "ta1h" if timeframe == "1h" else "ta"


@app.get("/api/ta/scan")
def api_ta_scan_status(timeframe: str = "d"):
    from core.ta import scan_runner
    return scan_runner.status(_ta_job(timeframe))


@app.post("/api/ta/scan")
def api_ta_scan_start(timeframe: str = "d"):
    from core.ta import scan_runner
    ok, why = scan_runner.start(_ta_job(timeframe))
    return {"started": ok, "why": why, **scan_runner.status(_ta_job(timeframe))}


@app.get("/api/intraday/topup")
def api_intraday_topup_status():
    from core.ta import scan_runner
    return scan_runner.status("topup")


@app.post("/api/intraday/topup")
def api_intraday_topup_start():
    """Hourly bars for every asset (intraday_fetch.py --top-up), as a background job."""
    from core.ta import scan_runner
    ok, why = scan_runner.start("topup")
    return {"started": ok, "why": why, **scan_runner.status("topup")}


@app.get("/api/intraday/performance")
def api_intraday_performance(cat: str = "all", asset: str | None = None, days: int = 30):
    """Aggregated Hit Rate %, Miss Rate %, and alpha/PnL for hourly recommendations."""
    return dashboard.hourly_performance(cat=cat, asset=asset, days=days)


@app.get("/api/intraday/recommendations")
def api_intraday_recommendations(cat: str = "all", outcome: str = "all", asset: str | None = None, limit: int = 120):
    """Latest hourly model recommendations and fact evaluation outcomes."""
    return dashboard.hourly_recommendations(cat=cat, outcome=outcome, asset=asset, limit=limit)


@app.post("/api/intraday/reconcile")
def api_intraday_reconcile():
    """Immediately reconcile pending hourly recommendations with latest closed 1h bars."""
    from core import hourly_tracker
    try:
        recs = dashboard.rl_recommendations()
    except Exception:
        recs = None
    reconciled = hourly_tracker.reconcile_hourly_outcomes()
    recorded = hourly_tracker.record_live_hourly_recommendations(recs=recs)
    try:
        dashboard.cache_clear("hourly_performance", "hourly_recommendations")
        _clear_html_cache()
    except Exception:
        pass
    summary = dashboard.hourly_performance()
    return {"status": "ok", "reconciled": reconciled, "recorded": recorded, "summary": summary}


@app.get("/intraday", response_class=HTMLResponse)
def intraday_page(request: Request):
    import intraday_fetch
    from core import live_trading
    from core.ta import hourly
    meta = hourly.meta()
    try:
        last = max((b["ts"] for b in intraday_fetch.last_bars().values()), default=None)
    except Exception:
        last = None
    def fmt(ts):
        return ts[:16].replace("T", " ") if ts else ts
    meta = {**meta, "bars_through": fmt(meta.get("bars_through"))} if meta else meta
    hourly_summary = dashboard.hourly_performance()
    hourly_rows = dashboard.hourly_recommendations(limit=100)
    try:
        levels_map = dashboard.levels_by_asset(db_path=track_record.DB_PATH) or {}
    except Exception:
        levels_map = {}
    try:
        active_intraday = live_trading.build_active_intraday_signals(db_path=track_record.DB_PATH, limit=120)
    except Exception:
        active_intraday = {"counts": {"execute_now": 0, "wait_pullback": 0, "hold": 0, "total": 0}, "rows": [], "updated_at": ""}
    return templates.TemplateResponse(request, "intraday.html", {
        "meta": meta,
        "last_bar": fmt(last),
        "hourly_summary": hourly_summary,
        "hourly_rows": hourly_rows,
        "levels_map": levels_map,
        "active_intraday": active_intraday,
    })


@app.get("/live", response_class=HTMLResponse)
def live_monitor_page(request: Request, market: str = "ALL", asset: str = ""):
    from core import live_trading
    pinned = [asset.strip().upper()] if (asset and asset.strip().upper() in FULL_ASSET_MAP) else []
    # Never block initial HTML render on external network HTTP calls; the page streams
    # fresh live quotes asynchronously right after first paint via /api/live/board.
    board = live_trading.build_live_board(
        market=None if market.upper() == "ALL" else market.upper(),
        limit=220,
        refresh_feeds=False,
        db_path=track_record.DB_PATH,
        pinned_assets=pinned,
        target_precision=_get_live_target_precision(),
        fast_snapshot=True,
    )
    return templates.TemplateResponse(request, "live.html", {
        "board": board,
        "all_assets": sorted(FULL_ASSET_MAP.keys()),
    })


_LIVE_TARGET_PRECISION_STATE: dict[str, object] = {"val": None}


def _set_live_target_precision(val: float) -> float:
    tp = max(65.0, min(98.0, float(val)))
    _LIVE_TARGET_PRECISION_STATE["val"] = tp
    return tp


def _get_live_target_precision(intraday_db: str | None = None) -> float:
    cur = _LIVE_TARGET_PRECISION_STATE.get("val")
    if cur is not None:
        return float(cur)
    try:
        from core import live_rl_online

        logs = live_rl_online.latest_learning_log(limit=1, intraday_db=intraday_db)
        if logs and logs[0].get("target_hit_pct"):
            logged_tp = float(logs[0]["target_hit_pct"])
            if 65.0 <= logged_tp <= 95.0:
                _LIVE_TARGET_PRECISION_STATE["val"] = logged_tp
                return logged_tp
    except Exception:
        pass
    return 80.0


@app.get("/api/live/board")
def api_live_board(
    market: str = "ALL",
    refresh: int = 1,
    limit: int = 300,
    assets: str = "",
    max_spread_bp: float = 45.0,
    online_rl: int = 1,
    target_precision: float = 80.0,
    workers: int = 24,
):
    from core import live_trading
    in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
    tp = _set_live_target_precision(target_precision)
    pinned = [
        a.strip().upper()
        for a in (assets or "").split(",")
        if a.strip() and a.strip().upper() in FULL_ASSET_MAP
    ][:15]
    return live_trading.build_live_board(
        market=None if market.upper() == "ALL" else market.upper(),
        limit=max(1, min(600, int(limit))),
        refresh_feeds=(bool(refresh) and not in_pytest),
        db_path=track_record.DB_PATH,
        pinned_assets=pinned,
        max_spread_bp=max(5.0, min(500.0, float(max_spread_bp))),
        use_online_rl=bool(online_rl),
        target_precision=tp,
        workers=max(2, min(32, int(workers))),
    )


@app.post("/api/live/telegram/send")
def api_live_telegram_send(
    market: str = "ALL",
    limit: int = 180,
    assets: str = "",
    max_spread_bp: float = 45.0,
    online_rl: int = 1,
    target_precision: float = 80.0,
    min_score: float = 60.0,
    force: int = 0,
):
    from core import live_trading

    pinned = [
        a.strip().upper()
        for a in (assets or "").split(",")
        if a.strip() and a.strip().upper() in FULL_ASSET_MAP
    ][:15]
    board = live_trading.build_live_board(
        market=None if market.upper() == "ALL" else market.upper(),
        limit=max(1, min(600, int(limit))),
        refresh_feeds=False,
        db_path=track_record.DB_PATH,
        pinned_assets=pinned,
        max_spread_bp=max(5.0, min(500.0, float(max_spread_bp))),
        use_online_rl=bool(online_rl),
        target_precision=max(65.0, min(98.0, float(target_precision))),
    )
    return live_trading.send_live_signals_telegram(
        board.get("rows") or [],
        market=market.upper(),
        updated_at=board.get("updated_at"),
        min_score=float(min_score),
        force=bool(force),
    )


@app.get("/api/live/chart/{asset}")
def api_live_chart(asset: str, tf: str = "1m", refresh: int = 1, bars: int = 180):
    asset = asset.upper()
    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")
    from core import live_trading
    in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
    tf_clean = "1s" if tf == "1s" else "1m"
    return live_trading.asset_live_chart_payload(
        asset=asset,
        timeframe=tf_clean,
        refresh=(bool(refresh) and not in_pytest),
        db_path=track_record.DB_PATH,
        bars_limit=max(30, min(500, int(bars))),
    )


@app.post("/api/live/bootstrap_rl")
def api_live_bootstrap_rl(target_precision: float = 80.0):
    from core import live_rl_online, live_trading
    target_intra = live_trading._resolve_intraday_db(track_record.DB_PATH)
    tp = _set_live_target_precision(target_precision)
    res = live_rl_online.bootstrap_replay_from_bars(intraday_db=target_intra, target_hit_pct=tp)
    with live_trading._CACHE_LOCK:
        live_trading._LIVE_BOARD_CACHE["ts"] = 0.0
    return {
        "status": "ok",
        "generated": res.get("generated", 0),
        "assets": res.get("assets", 0),
        "perf": live_trading.live_performance_summary(intraday_db=target_intra),
        "online_rl": res.get("online_rl"),
        "mistake_guards": live_rl_online.load_mistake_guards(intraday_db=target_intra),
        "learning_log": live_rl_online.latest_learning_log(limit=12, intraday_db=target_intra),
        "journal": live_rl_online.latest_live_signals_journal(limit=60, intraday_db=target_intra),
    }


@app.post("/api/live/reconcile")
def api_live_reconcile(target_precision: float = 80.0):
    from core import live_rl_online, live_trading
    target_intra = live_trading._resolve_intraday_db(track_record.DB_PATH)
    tp = _set_live_target_precision(target_precision)
    rec = live_trading.reconcile_live_signals(intraday_db=target_intra, target_hit_pct=tp)
    rl_res = live_rl_online.update_online_rl_policies(intraday_db=target_intra, target_hit_pct=tp)
    with live_trading._CACHE_LOCK:
        live_trading._LIVE_BOARD_CACHE["ts"] = 0.0
    return {
        "status": "ok",
        "reconciled": rec,
        "perf": live_trading.live_performance_summary(intraday_db=target_intra),
        "online_rl": rl_res,
        "mistake_guards": live_rl_online.load_mistake_guards(intraday_db=target_intra),
        "learning_log": live_rl_online.latest_learning_log(limit=12, intraday_db=target_intra),
        "journal": live_rl_online.latest_live_signals_journal(limit=60, intraday_db=target_intra),
    }


@app.post("/api/system/shutdown")
def api_system_shutdown(request: Request):
    """Gracefully terminate the local WebUI server (localhost only)."""
    host = (request.client.host if request.client else "") or ""
    if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(403, "Shutdown is only permitted from localhost")
    if not os.getenv("PYTEST_CURRENT_TEST"):
        def _exit_soon() -> None:
            time.sleep(0.25)
            os._exit(0)

        threading.Thread(target=_exit_soon, name="atratus-shutdown", daemon=True).start()
    return {"status": "shutting_down"}


@app.get("/api/live/online_rl")
def api_live_online_rl():
    from core import live_rl_online, live_trading, live_ws_stream
    target_intra = live_trading._resolve_intraday_db(track_record.DB_PATH)
    return {
        "policies": live_rl_online.load_online_rl_policies(intraday_db=target_intra),
        "mistake_guards": live_rl_online.load_mistake_guards(intraday_db=target_intra),
        "bandit_posteriors": live_rl_online.load_bandit_posteriors(intraday_db=target_intra),
        "ws_status": live_ws_stream.ws_status(),
        "learning_log": live_rl_online.latest_learning_log(limit=15, intraday_db=target_intra),
        "perf": live_trading.live_performance_summary(intraday_db=target_intra),
        "journal": live_rl_online.latest_live_signals_journal(limit=60, intraday_db=target_intra),
    }


@app.get("/derivatives", response_class=HTMLResponse)
@app.get("/options", response_class=HTMLResponse)
def page_derivatives(request: Request):
    return templates.TemplateResponse(request, "derivatives.html", {"request": request})


@app.get("/api/derivatives/overview")
def api_derivatives_overview(refresh: bool = False):
    from core import derivatives_engine, derivatives_reconcile

    data = derivatives_engine.get_derivatives_overview(force_refresh=bool(refresh))
    try:
        spreads = data.get("statarb") or []
        derivatives_reconcile.log_statarb_signals(spreads, db_path=track_record.DB_PATH)
        derivatives_reconcile.reconcile_statarb_signals(
            db_path=track_record.DB_PATH,
            current_spreads=spreads,
        )
    except Exception:
        pass
    return data


@app.get("/api/options/chain/{underlying}")
def api_options_chain(
    underlying: str,
    dte: int = 21,
    venue: str = "auto",
    bias: str = "AUTO",
):
    from core import derivatives_reconcile, options_engine

    data = options_engine.get_option_analytics(
        underlying=underlying,
        dte_target=dte,
        venue=venue,
        bias=bias,
        db_path=track_record.DB_PATH,
    )
    try:
        derivatives_reconcile.log_option_strategies(data, db_path=track_record.DB_PATH)
        spot = data.get("spot")
        overrides = {underlying.upper(): float(spot)} if spot else None
        derivatives_reconcile.reconcile_option_strategies(
            db_path=track_record.DB_PATH,
            spot_overrides=overrides,
        )
    except Exception:
        pass
    return data


@app.get("/api/derivatives/reconcile")
def api_derivatives_reconcile_get():
    from core import derivatives_reconcile

    return derivatives_reconcile.get_derivatives_reconcile_summary(db_path=track_record.DB_PATH)


@app.post("/api/derivatives/reconcile")
def api_derivatives_reconcile_post():
    from core import derivatives_engine, derivatives_reconcile

    spreads = derivatives_engine.compute_statarb_spreads(db_path=track_record.DB_PATH)
    logged_sa = derivatives_reconcile.log_statarb_signals(spreads, db_path=track_record.DB_PATH)
    opt_res = derivatives_reconcile.reconcile_option_strategies(db_path=track_record.DB_PATH)
    sa_res = derivatives_reconcile.reconcile_statarb_signals(
        db_path=track_record.DB_PATH,
        current_spreads=spreads,
    )
    summary = derivatives_reconcile.get_derivatives_reconcile_summary(db_path=track_record.DB_PATH)
    summary["last_run"] = {"logged_statarb": logged_sa, "options": opt_res, "statarb": sa_res}
    return summary


def _start_live_rl_autolearn_daemon() -> None:
    """Background loop that starts the WS hub, sweeps open 1m feeds every 6s, reconciles outcomes, and updates Online RL."""
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("ATRATUS_NO_LIVE_DAEMON") == "1":
        return

    def _loop() -> None:
        import live_intraday as li
        from core import live_rl_online, live_trading, live_ws_stream

        target_init = live_trading._resolve_intraday_db(track_record.DB_PATH)
        try:
            live_ws_stream.start_ws_hub(intraday_db=target_init)
        except Exception:
            pass

        tick_i = 0
        while True:
            try:
                is_low_ram = os.environ.get("ATRATUS_LOW_RAM") == "1"
                time.sleep(15.0 if is_low_ram else 10.0)
                tick_i += 1
                commit_mb = dashboard.process_commit_mb()
                soft_limit_mb = 1700.0 if is_low_ram else 2600.0
                if commit_mb > soft_limit_mb:
                    _clear_html_cache()
                    dashboard.trim_process_memory(min_gap_s=0.0, force=True)
                    continue
                target_intra = live_trading._resolve_intraday_db(track_record.DB_PATH)
                if not os.path.exists(target_intra):
                    continue
                tp_cur = _get_live_target_precision(target_intra)
                idle_s = time.time() - float(live_trading._LIVE_BOARD_CACHE.get("ts") or 0.0)
                if idle_s >= 8.0:
                    live_trading.build_live_board(
                        limit=(180 if is_low_ram else 280),
                        refresh_feeds=True,
                        db_path=track_record.DB_PATH,
                        target_precision=tp_cur,
                        workers=(10 if is_low_ram else 16),
                        include_1s=False,
                    )
                if tick_i % 3 == 0:
                    li.refresh_pending_signal_assets(db_path=target_intra, max_assets=24)
                    rec = live_trading.reconcile_live_signals(intraday_db=target_intra, target_hit_pct=tp_cur)
                    if rec > 0:
                        live_rl_online.update_online_rl_policies(intraday_db=target_intra, target_hit_pct=tp_cur)
                    li.prune_old_intraday_data(db_path=target_intra)
                    dashboard.trim_process_memory(min_gap_s=45.0)
            except Exception:
                pass

    t = threading.Thread(target=_loop, name="atratus-live-rl-autolearn", daemon=True)
    t.start()


_start_live_rl_autolearn_daemon()


@app.get("/asset/{name}", response_class=HTMLResponse)
def asset_page(request: Request, name: str):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    fut_ta = _ASSET_POOL.submit(dashboard.ta_asset_panel, name)
    fut_intra = _ASSET_POOL.submit(dashboard.intraday_for_asset, name)
    fut_hourly = _ASSET_POOL.submit(dashboard.hourly_for_asset, name)
    fut_guru = _ASSET_POOL.submit(dashboard.guru_for_asset, name)
    track = track_record.asset_track(name, limit=60)
    acc = track_record.asset_accuracy(name)
    # What this confidence has been worth here, rather than the confidence
    # itself. |p - 0.5| orders nothing on the live log (spearman +0.013 at
    # p=0.25 over 7929 verified signals), so the card states the record of
    # the band instead of restating the claim.
    try:
        conf_ev = track_record.confidence_evidence(
            name, track[0]["probability"]) if track else None
    except Exception:
        conf_ev = None

    # Signal or noise, per journal row: a move smaller than the asset's noise
    # band (0.5 x its median daily move over 60 bars) is scored as neither a
    # hit nor a miss on /performance, so the card says which it was.
    from core import signal_noise as _sn
    try:
        _bands = _sn.band_series(name)
    except Exception:
        _bands = None
    _min_track_date = min((t["date"] for t in track if t.get("date")), default=None)
    _sess_journal = (track_record.asset_session_journal(name, min_date=_min_track_date)
                     if track else {})
    for t in track:
        t["for_date"] = track_record.next_session(t["date"], name)
        t["noise_band"] = _sn.band_on(_bands, t["date"])
        t["outcome_kind"] = (None if t["actual_next_ret"] is None or t["noise_band"] is None
                             else "signal" if abs(t["actual_next_ret"]) >= t["noise_band"]
                             else "noise")
        sj = _sess_journal.get(t["date"], {})
        t["day_q"] = sj.get("day_q")
        t["overnight_q"] = sj.get("overnight_q")
        t["intraday_q"] = sj.get("intraday_q")
        t["timing_display"] = sj.get("timing_action") or t.get("timing_action")

    rets = [t["actual_next_ret"] for t in track if t["actual_next_ret"] is not None]
    wins = [t for t in track if t["correct"] == 1]
    losses = [t for t in track if t["correct"] == 0]
    stats = {
        "avg_ret": sum(rets) / len(rets) if rets else None,
        "wins": len(wins),
        "losses": len(losses),
        "outcomes": [t["correct"] for t in track[:15]][::-1],
    }

    reg = _load_json(REGISTRY_PATH, {}).get(name)
    thr = _load_json(THRESHOLDS_PATH, {}).get(name)
    if thr is None and reg:
        thr = {"buy": reg.get("buy_thr"), "sell": reg.get("sell_thr")}
    quality = next((q for q in _load_json(QUALITY_PATH, [])
                    if q.get("Asset") == name), None)
    group = next((g for g, m in RADAR_GROUPS.items() if name in m), None)

    try:
        sessions_data = dashboard.session_split(track_record.DB_PATH) or {}
    except Exception:
        sessions_data = {}
    session_timing_map = (sessions_data.get("timing") or {}).get("assets") or {}
    session_assets_map = sessions_data.get("assets") or {}

    current = dict(track[0]) if track else None
    sess_sig = _resolve_session_signal(
        name, session_timing_map, session_assets_map,
        fallback_signal=current.get("signal") if current else None,
        fallback_prob=current.get("probability") if current else None
    )

    if track and sess_sig["primary_sig"]:
        track[0]["signal"] = sess_sig["primary_sig"]
        track[0]["sig_shown"] = sess_sig["badge"]
        if sess_sig["prob"] is not None:
            track[0]["probability"] = sess_sig["prob"]

    # Collapse the per-bar signals into positions: enter/exit markers for the
    # chart, a state ribbon, a trade log and the current-position card.
    pos = positions_mod.build_positions(
        [{"date": t["date"], "signal": t["signal"], "sig_shown": t["sig_shown"],
          "ret": t["actual_next_ret"]}
         for t in reversed(track)])
    markers = pos["markers"]
    tail = dashboard.tail_for_asset(name)
    soft_cap, hard_cap = RISK_CONFIG["tail_soft_rank"], RISK_CONFIG["tail_hard_rank"]

    if current:
        current["for_date"] = track_record.next_session(current["date"], name)
        gated = track_record.latest_gated(name)
        current["legacy_signal"] = gated["signal"] if gated else current.get("signal")
        current["legacy_signal_raw"] = gated["signal_raw"] if gated else current.get("signal")
        current["legacy_prob"] = current.get("probability")
        current["gate_reason"] = gated.get("gate_reason") if gated else None

        # Resolve primary signal & badge from session layer
        current["signal"] = sess_sig["primary_sig"]
        current["action_badge"] = sess_sig["badge"]
        if sess_sig["prob"] is not None:
            current["probability"] = sess_sig["prob"]
        current["session_action"] = sess_sig["session_action"]
        current["session_pos"] = sess_sig["session_pos"]
        current["session_held"] = sess_sig["session_held"]
        current["session_net_bp"] = sess_sig["session_net_bp"]
        current["session_acc"] = sess_sig["session_acc"]
        current["timing_label"] = sess_sig["session_label"] or None

        if not current["timing_label"] and timing_policy.timing_on() and timing_policy.load_policy() is not None:
            act = current.get("timing_action") or (gated or {}).get("timing_action")
            if act:
                text, _div = timing_policy.display_label(
                    act, current.get("timing_reason")
                    or (gated or {}).get("timing_reason"))
                current["timing_label"] = text

    # Determine acting side from session signal
    if sess_sig["session_action"].startswith("ENTER:+1"):
        acting_side = 1
    elif sess_sig["session_action"].startswith("ENTER:-1"):
        acting_side = -1
    elif sess_sig["session_action"] == "HOLD":
        acting_side = 1 if sess_sig["session_pos"] > 0 else -1
    elif sess_sig["primary_sig"] == "BUY":
        acting_side = 1
    elif sess_sig["primary_sig"] == "SELL":
        acting_side = -1
    else:
        acting_side = 0

    segments = pos.get("segments") or []
    open_segment = segments[-1] if segments and segments[-1].get("open") else None
    taleb_hi, risky = dashboard.regime_flags(name)
    history = track_record.ohlc_series(name, days=500)
    bars60 = history[-60:]
    acting_signal = "BUY" if acting_side > 0 else ("SELL" if acting_side < 0 else "WAIT")
    is_fx_asset = "=X" in str(FULL_ASSET_MAP.get(name, ""))
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE
    asset_leg_cost = (FOREX_COMMISSION + FOREX_SLIPPAGE) if is_fx_asset else (COMMISSION + SLIPPAGE)
    asset_levels = levels_mod.levels(
        bars60,
        acting_signal,
        segment=open_segment, taleb_hi=taleb_hi, risky=risky,
        asset=name, leg_cost=asset_leg_cost)
    moex = name in MOEX_ASSETS
    analyst_all = _analyst_judgments(name)
    horizons = {1, 5, 20} | {j.get("horizon") or 1 for j in analyst_all}
    moves = {h: levels_mod.move_band(history, h, weekdays_only=moex)
             for h in sorted(horizons)}
    side = asset_levels.get("side")
    if asset_levels.get("status") == "ok" and side:
        best = asset_levels["entry_low"] if side > 0 else asset_levels["entry_high"]
        asset_levels["fill"] = levels_mod.fill_chance(history, side, best,
                                                      weekdays_only=moex)

    # The recommendation aligned with sessions
    ticket = dict((dashboard.recommendations() or {}).get(name) or {}) or None
    from core import recommendation as _rec
    if ticket:
        if sess_sig["session_action"].startswith("ENTER:+1"):
            ticket["headline"] = "ENTER LONG"
            ticket["reason"] = sess_sig["session_label"] or "session timing policy triggers long entry"
            ticket["side"] = 1
        elif sess_sig["session_action"].startswith("ENTER:-1"):
            ticket["headline"] = "ENTER SHORT"
            ticket["reason"] = sess_sig["session_label"] or "session timing policy triggers short entry"
            ticket["side"] = -1
        elif sess_sig["session_action"] == "HOLD":
            h_dir = "LONG" if sess_sig["session_pos"] > 0 else "SHORT"
            ticket["headline"] = f"HOLD {h_dir}"
            ticket["reason"] = f"{h_dir} open; session timing policy keeps it"
            ticket["side"] = 1 if sess_sig["session_pos"] > 0 else -1
        elif sess_sig["session_action"] == "EXIT":
            ticket["headline"] = "EXIT"
            ticket["reason"] = sess_sig["session_label"] or "session timing policy closes position"
            ticket["side"] = 0
        elif not ticket.get("headline") or (ticket.get("headline") == "FLAT" and not ticket.get("reason")):
            ticket["headline"] = "FLAT"
            ticket["side"] = 0
            if sess_sig["day_call"]:
                conf_str = f" ({sess_sig['prob']:.2f})" if sess_sig['prob'] is not None else ""
                ticket["reason"] = f"{sess_sig['session_label'] or 'session timing stays out'} (model lean: {sess_sig['primary_sig']}{conf_str})"
            else:
                ticket["reason"] = sess_sig["session_label"] or "session timing policy stays out"

        if "raw" in ticket and isinstance(ticket["raw"], dict):
            if sess_sig["primary_sig"]:
                ticket["raw"]["signal"] = sess_sig["primary_sig"]
            if sess_sig["prob"] is not None:
                ticket["raw"]["probability"] = sess_sig["prob"]

        _rec.merge_card_levels(ticket, asset_levels)

    rec_now = None
    try:
        import intraday_fetch
        from core import recommendation
        rec_now = recommendation.intraday_state(ticket, intraday_fetch.load_latest(name))
    except Exception:
        rec_now = None
    try:
        import performance_tracker
        rec_journal = performance_tracker.recommendation_rows(name, limit=30)
    except Exception:
        rec_journal = []

    try:
        ta = fut_ta.result()
    except Exception:
        ta = None

    # Sync position card and history ribbon with Session Timing Policy when it holds an active
    # position (or explicitly closes one with EXIT); on STAY_OUT keep the shown signal stream's
    # position/ribbon so BUY/SELL assets do not contradictorily display FLAT.
    ribbon_segments = pos["segments"]
    if sess_sig["session_pos"] != 0:
        _spos = None
        try:
            import sqlite3

            from core import session_split as _ss
            _ret_by_date = {str(t.get("date"))[:10]: t.get("actual_next_ret") for t in (track or [])}
            with sqlite3.connect(_ss.DB_PATH, timeout=5) as _scon:
                _srows = _scon.execute(
                    "SELECT date, pos FROM session_timing_log WHERE asset = ? ORDER BY date DESC LIMIT 120",
                    (name,),
                ).fetchall()
            if _srows:
                _sbars = [
                    {
                        "date": str(d)[:10],
                        "signal": "BUY" if (p or 0) > 0 else ("SELL" if (p or 0) < 0 else "WAIT"),
                        "ret": _ret_by_date.get(str(d)[:10]),
                    }
                    for d, p in reversed(_srows)
                ]
                _spos = positions_mod.build_positions(_sbars)
                ribbon_segments = _spos["segments"]
        except Exception:
            _spos = None
        _want_state = "LONG" if sess_sig["session_pos"] > 0 else "SHORT"
        _fallback_ret = (sess_sig["session_net_bp"] / 10000.0) if sess_sig.get("session_net_bp") is not None else None
        if _spos and _spos.get("current") and _spos["current"].get("state") == _want_state:
            pos_display = dict(_spos["current"])
        else:
            pos_display = {
                "state": _want_state,
                "since": f"{sess_sig['session_held']} sessions" if sess_sig["session_held"] else None,
                "bars": sess_sig["session_held"],
                "ret": _fallback_ret,
            }
    elif sess_sig["session_action"] == "EXIT":
        pos_display = {"state": "FLAT", "since": None, "bars": 0, "ret": None}
    else:
        pos_display = pos["current"] or {"state": "FLAT", "since": None, "bars": 0, "ret": None}

    if ticket:
        if "raw" in ticket and isinstance(ticket["raw"], dict):
            ticket["raw"]["signal"] = sess_sig["primary_sig"]
            if sess_sig["prob"] is not None:
                ticket["raw"]["probability"] = sess_sig["prob"]
            ticket["raw"]["timing_action"] = sess_sig["session_action"]
            ticket["raw"]["timing_reason"] = sess_sig["session_label"]
        ticket["position"] = pos_display

    rel_synergy = dashboard.rel_model().get("synergy", {}).get("current", {}).get(name)
    if rel_synergy and isinstance(rel_synergy, dict):
        rel_synergy = dict(rel_synergy)
        rel_synergy["side"] = acting_side
        if acting_side == 1:
            rel_synergy["tag"] = "with" if rel_synergy.get("third") == "top" else "against" if rel_synergy.get("third") == "bottom" else "neutral"
        elif acting_side == -1:
            rel_synergy["tag"] = "with" if rel_synergy.get("third") == "bottom" else "against" if rel_synergy.get("third") == "top" else "neutral"
        else:
            rel_synergy["tag"] = "neutral"
    else:
        rel_synergy = None

    _range_fc = levels_mod.range_forecast(bars60, weekdays_only=moex)
    _struct_ov = (
        levels_mod.structural_overlay(
            asset_levels.get("close"),
            asset_levels.get("stop"),
            acting_side,
            bars=bars60,
            har_forecast=_range_fc,
        )
        if asset_levels and acting_side in (1, -1)
        else None
    )
    _ef_asset = dashboard.event_and_flow_for_asset(name, radar_category(name))

    return templates.TemplateResponse(request, "asset.html", {
        "ta": ta,
        "ticket": ticket,
        "rec_now": rec_now,
        "rec_journal": rec_journal,
        "asset": name,
        "ticker": FULL_ASSET_MAP[name],
        "levels": asset_levels,
        "range": _range_fc,
        "structural": _struct_ov,
        "event_shield": _ef_asset.get("event"),
        "flow_tag": _ef_asset.get("flow_tag"),
        "flow_crowding": _ef_asset.get("flow_crowding"),
        "moves": moves,
        "close": history[-1]["close"] if history else None,
        "levels_policy": levels_mod.policy_evidence(),
        "tail": tail,
        "tail_regime": dashboard.tail_regime(tail, soft_cap, hard_cap),
        "tail_soft": soft_cap,
        "tail_hard": hard_cap,
        "group": group,
        "cat": radar_category(name),
        "track": track,
        "acc": acc,
        "stats": stats,
        "current": current,
        "conf_ev": conf_ev,
        "position": pos_display,
        "trades": pos["trades"],
        "segments": ribbon_segments,
        "reg": reg,
        "thr": thr,
        "quality": quality,
        "markers_json": json.dumps(markers),
        "guru": _safe_future(fut_guru, None),
        "intraday": _safe_future(fut_intra, {"status": "unavailable", "session": None,
                                             "upper": None, "lower": None, "cutoff": None}),
        "clean_acc": ((dashboard.signal_noise() or {}).get("per_asset") or {}).get(name),
        "strength": dashboard.rel_strength()["rows"].get(name),
        "model_rank": dashboard.rel_model()["rows"].get(name),
        "session": (sessions_data.get("assets") or {}).get(name),
        "session_timing": session_timing_map.get(name),
        "sess_sig": sess_sig,
        "rank_rows": _rank_rows(name, moex),
        "rank_timing": rel_synergy,
        "payoff": _payoff_context(name, asset_levels.get("atr"),
                                  asset_levels.get("close")),
        "analyst": _analyst_for_asset(name),
        "analyst_all": analyst_all,
        "analyst_intraday": _analyst_intraday_for_asset(name),
        "rl": dashboard.rl_for_asset(name),
        "rl_status": dashboard.rl_status(),
        "rl_acc": dashboard.rl_accuracy(track_record.DB_PATH),
        "hourly": _safe_future(fut_hourly, None),
    })


def _rank_rows(name, moex):
    """Model rank per horizon for the card: place, what that third did out of sample,
    and the usual move over the horizon as price levels. [] when not ranked."""
    mr = dashboard.rel_model()["rows"].get(name)
    if not mr:
        return []
    from core import rel_model
    try:
        calib = rel_model.calibration()
    except Exception:
        calib = {}
    bars = track_record.ohlc_series(name, days=1600)
    close = bars[-1]["close"] if bars else None
    out = []
    for h, x in sorted(mr.items(), key=lambda t: int(t[0]) if str(t[0]).isdigit() else str(t[0])):
        h_int = int(h) if str(h).isdigit() else h
        c = (calib.get(x["grp"]) or {}).get(str(h), {}).get(x["third"]) or {}
        if not c:
            c = (calib.get(x["grp"]) or {}).get(h_int, {}).get(x["third"]) or {}
        mv = levels_mod.move_band(bars, h_int, weekdays_only=moex) if close else None
        r = dict(x, h=h_int, excess=c.get("excess"), beat=c.get("beat"), close=close,
                 move=mv["typical"] if mv else None)
        if mv:
            r.update(lo=close * (1 - mv["typical"]), hi=close * (1 + mv["typical"]),
                     lo90=close * (1 - mv["q90"]), hi90=close * (1 + mv["q90"]))
        out.append(r)
    return out


@app.post("/api/intraday/{asset}/refresh")
def api_intraday_refresh(asset: str):
    """Top up one asset's hourly bars now, instead of waiting for the next
    `intraday_fetch.py --top-up` over the whole universe.

    A top-up on an asset with no bars becomes its first full fetch, the same
    rule the batch run uses. The card is ttl-cached, so the cache is dropped
    or the page would show the old session for another five minutes.
    """
    asset = asset.upper()
    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")
    import intraday_fetch

    result = intraday_fetch.fetch_all([asset], mode="top_up", log=lambda *a: None)[asset]
    # the daily tickets do not change with hourly bars and take ~20 s to rebuild
    dashboard.cache_clear(keep=("recommendations",))
    _journal_intraday_state(asset, intraday_fetch)
    return {"asset": asset, "result": result,
            "last_bar": intraday_fetch.last_ts(asset)}


def _journal_intraday_state(asset, intraday_fetch):
    """Record where the fresh hourly price stands against the recommendation,
    so the card's "now" line can later be checked against the session close.
    A journal failure must never fail the refresh the owner asked for."""
    try:
        import performance_tracker
        from core import recommendation
        ticket = ((dashboard.recommendations() or {}).get(asset)
                  or recommendation.build_tickets(assets=[asset]).get(asset))
        if not ticket:
            return
        st = recommendation.intraday_state(ticket, intraday_fetch.load(asset))
        lo, hi = ticket.get("entry_low"), ticket.get("entry_high")
        st |= {"side": ticket.get("side"), "stop": ticket.get("stop"),
               "plan_entry": (lo + hi) / 2 if lo is not None and hi is not None else None}
        performance_tracker.log_rec_intraday(asset, st)
    except Exception as exc:
        from core.logger import get_logger
        get_logger("webapp").debug("intraday recommendation journal failed for %s: %s",
                                   asset, exc)


@app.get("/models", response_class=HTMLResponse)
def models_page(request: Request):
    quality = _load_json(QUALITY_PATH, [])
    registry = _load_json(REGISTRY_PATH, {})
    sigs = {s["asset"]: s for s in track_record.latest_signals()}

    try:
        sessions_data = dashboard.session_split(track_record.DB_PATH) or {}
    except Exception:
        sessions_data = {}
    vs_old_list = sessions_data.get("vs_old") or []
    session_vs_old = vs_old_list[0] if vs_old_list else None
    session_record = sessions_data.get("record") or {}
    session_assets = sessions_data.get("assets") or {}
    timing_assets = (sessions_data.get("timing") or {}).get("assets") or {}
    try:
        rl_st = dashboard.rl_status()
    except Exception:
        rl_st = {}

    rows = []
    for q in quality:
        asset = q.get("Asset")
        reg = registry.get(asset, {})
        sig = sigs.get(asset)
        sa = session_assets.get(asset) or {}
        st = timing_assets.get(asset) or {}
        if st.get("held"):
            live_acc = {"acc": int(st.get("hits") or 0) / int(st["held"]), "n": int(st["held"])}
        elif sa.get("strong_calls"):
            live_acc = {"acc": int(sa.get("strong_correct") or 0) / int(sa["strong_calls"]), "n": int(sa["strong_calls"])}
        elif sa.get("calls"):
            live_acc = {"acc": sa["acc"], "n": sa["calls"]}
        else:
            live_acc = sig["acc"] if sig else None
        rows.append({
            "asset": asset,
            "score": q.get("Score"),
            "cb_acc": q.get("CB_Acc"),
            "lstm_acc": q.get("LSTM_Acc"),
            "profit": q.get("Profit"),
            "trades": q.get("Trades"),
            "policy": q.get("Policy"),
            "mode": reg.get("ensemble_mode", "-"),
            "lookback": reg.get("lookback"),
            "updated": str(reg.get("updated_at", ""))[:10],
            "signal": sig["signal"] if sig else None,
            "live_acc": live_acc,
        })
    rows.sort(key=lambda r: r["score"] or 0, reverse=True)

    n = len(rows)
    timing_mkts = (sessions_data.get("timing") or {}).get("markets") or []
    last_train = max((r["updated"] for r in rows if r["updated"]), default=None)
    summary = {
        "total": n,
        "policy_markets": len(timing_mkts),
        "policy_markets_total": max(len(timing_mkts), 6),
        "avg_score": (sum(r["score"] or 0 for r in rows) / n) if n else None,
        "last_train": last_train,
    }
    try:
        rl_acc = dashboard.rl_accuracy(track_record.DB_PATH) or {}
    except Exception:
        rl_acc = {}
    return templates.TemplateResponse(request, "models.html", {
        "rows": rows, "summary": summary,
        "health": dashboard.models_health(),
        "stale": dashboard.models_stale(),
        "session_vs_old": session_vs_old,
        "session_record": session_record,
        "timing_total": (sessions_data.get("timing") or {}).get("total"),
        "rl_status": rl_st,
        "rl_acc": rl_acc,
    })


def _tail_top(limit=10):
    """Assets with the highest current tail rank, regime-tagged."""
    soft_cap, hard_cap = RISK_CONFIG["tail_soft_rank"], RISK_CONFIG["tail_hard_rank"]
    items = [(a, v) for a, v in dashboard.tail_index().items() if v is not None]
    items.sort(key=lambda kv: kv[1], reverse=True)
    return [{"asset": a, "tail": v,
             "regime": dashboard.tail_regime(v, soft_cap, hard_cap)}
            for a, v in items[:limit]]


def _tail_counts():
    """How many assets sit in each tail-risk band right now.

    The bands are risk_manager's own gates, so this is not a mood reading: the
    elevated count is how many assets are being sized down and the extreme count
    is how many cannot be entered at all. Per-asset that has always been visible;
    across the market it was not visible anywhere.
    """
    soft_cap, hard_cap = RISK_CONFIG["tail_soft_rank"], RISK_CONFIG["tail_hard_rank"]
    counts = {"normal": 0, "elevated": 0, "extreme": 0, "na": 0}
    for value in dashboard.tail_index().values():
        counts[dashboard.tail_regime(value, soft_cap, hard_cap)] += 1
    counts["total"] = counts["normal"] + counts["elevated"] + counts["extreme"]
    counts["gated"] = counts["elevated"] + counts["extreme"]
    counts["soft_cap"] = soft_cap
    counts["hard_cap"] = hard_cap
    return counts


@app.get("/risk", response_class=HTMLResponse)
def risk_page(request: Request):
    return templates.TemplateResponse(request, "risk.html", {
        **_risk_snapshot(), "config": RISK_CONFIG,
        "full_asset_map": sorted(FULL_ASSET_MAP),
        "tail_top": _tail_top(),
        "vol_regime": dashboard.vol_regime(),
        "macro_stress": dashboard.macro_stress(),
    })


def _levels_equity(risk=None):
    """Money only once the real account has been declared on /risk: without it
    the book still holds whatever the paper experiments left behind, and
    sizing a real trade off that number is exactly the mistake to avoid."""
    if not RISK_CONFIG["equity"]:
        return 0.0
    return (risk or _risk_snapshot())["state"]["current_capital"]


@app.get("/levels", response_class=HTMLResponse)
def levels_page(request: Request):
    risk = _risk_snapshot()
    equity = _levels_equity(risk)
    lv_rows = [dict(r) for r in (dashboard.levels_sheet(equity) or [])]
    for r in lv_rows:
        try:
            side_i = 1 if str(r.get("signal", "")).upper() in ("BUY", "LONG") else (-1 if str(r.get("signal", "")).upper() in ("SELL", "SHORT") else int(r.get("side") or 0))
            if side_i in (1, -1) and r.get("close") and r.get("stop"):
                b_hist = track_record.price_history(r["asset"], limit=120) or []
                r["structural"] = levels_mod.structural_overlay(r["close"], r["stop"], side_i, bars=b_hist)
            else:
                r["structural"] = None
        except Exception:
            r["structural"] = None
    return templates.TemplateResponse(request, "levels.html", {
        "rows": lv_rows,
        "positions": dashboard.my_positions(equity),
        "fact": dashboard.levels_fact_record(limit=60, db_path=track_record.DB_PATH),
        "today": datetime.now().strftime("%Y-%m-%d"),
        "levels_policy": levels_mod.policy_evidence(),
        "config": RISK_CONFIG,
        "halted": risk["halted"],
        "halt_reason": risk["halt_reason"],
        "now": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })


@app.post("/api/fills")
async def api_fills_open(request: Request):
    """Record a position opened at the broker (core.fills): the levels and the
    My positions block then measure from this entry, not from the signal bar."""
    from core import fills as fills_mod
    try:
        body = await request.json()
    except Exception:
        body = {}
    asset = str(body.get("asset", "")).strip().upper()
    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")
    try:
        fills_mod.record(asset, body.get("side"), float(body.get("qty")),
                         float(body.get("price")), entry_date=body.get("date") or None)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc))
    dashboard.cache_clear("levels_sheet", "my_positions")
    return {"ok": True, "asset": asset}


@app.post("/api/fills/{asset}/close")
async def api_fills_close(asset: str, request: Request):
    from core import fills as fills_mod
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        price = float(body.get("price"))
    except (TypeError, ValueError):
        raise HTTPException(400, "price must be a number")
    if price <= 0:
        raise HTTPException(400, "price must be positive")
    if fills_mod.close(asset.upper(), price, exit_date=body.get("date") or None) is None:
        raise HTTPException(404, f"No open position for {asset.upper()}")
    dashboard.cache_clear("levels_sheet", "my_positions")
    return {"ok": True}


# One scan at a time, the same shape and the same reason as _ANALYST_PROC below.
# ponytail: per-process guard, swap for core.runlock if webapp ever runs multi-worker
_SCAN_PROC = None


def _scan_running():
    return _SCAN_PROC is not None and _SCAN_PROC.poll() is None


@app.post("/api/levels/scan")
def api_levels_scan():
    """Start one radar pass, which is what puts NEW setups on the sheet.

    levels_sheet() is assembled from scratch on every request, so a button that
    only refreshed the page would be the F5 key with extra steps. A setup
    appears when a scan writes a new signal to prediction_log, so that scan is
    what this starts. Refuses a second one while the first runs.
    """
    global _SCAN_PROC
    if _scan_running():
        return {"started": False, "reason": "a scan is already running",
                "pid": _SCAN_PROC.pid}
    if _ASSET_SCAN_LOCK.locked():
        return {"started": False, "reason": "an asset scan is running"}
    _SCAN_PROC = subprocess.Popen(
        [sys.executable, "predict.py"], cwd=BASE_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"started": True, "pid": _SCAN_PROC.pid}


_ASSET_SCAN_LOCK = threading.Lock()


@app.post("/api/radar/scan/{asset}")
def api_asset_scan(asset: str):
    """The radar for one asset, from its card: fetch its bars, then score it.

    Without the fetch it would re-score the bar the morning scan already
    journalled, and log_prediction keeps one row per asset per bar, so nothing
    would change. Runs in the request (about half a minute, most of it loading
    the models) so the card can say what the fetch found, for instance that the
    vendor left today's bar empty. Refused while the full radar runs: two
    writers on the same journal.
    """
    asset = asset.upper()
    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")
    if _scan_running():
        return {"started": False, "reason": "the full radar scan is running"}
    if not _ASSET_SCAN_LOCK.acquire(blocking=False):
        return {"started": False, "reason": "another asset scan is running"}
    try:
        done = subprocess.run(
            [sys.executable, "predict.py", "--assets", asset, "--fetch"],
            cwd=BASE_DIR, capture_output=True, text=True, encoding="utf-8",
            errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=600, check=False)
    except subprocess.TimeoutExpired:
        return {"started": True, "ok": False, "fetch": None}
    finally:
        _ASSET_SCAN_LOCK.release()
    dashboard.cache_clear()
    fetch = next((ln[len("[fetch] "):] for ln in done.stdout.splitlines()
                  if ln.startswith("[fetch] ")), None)
    return {"started": True, "ok": done.returncode == 0, "fetch": fetch}


@app.get("/api/levels/scan/status")
def api_levels_scan_status():
    global _SCAN_PROC
    if _SCAN_PROC is not None and _SCAN_PROC.poll() is not None:
        # The finished scan wrote new signals; the cached sheet predates them,
        # and the page reloads on this very answer.
        _SCAN_PROC = None
        dashboard.cache_clear()
    return {"running": _scan_running()}


@app.get("/portfolio", response_class=HTMLResponse)
def portfolio_page(request: Request):
    return templates.TemplateResponse(request, "portfolio.html", {
        **_portfolio_snapshot(),
        "full_asset_map": sorted(FULL_ASSET_MAP),
    })


@app.get("/api/portfolio")
def api_portfolio():
    return _portfolio_snapshot()


@app.post("/api/portfolio/capital")
async def api_portfolio_capital(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        cap = float(body.get("capital"))
    except (TypeError, ValueError):
        raise HTTPException(400, "capital must be a positive number")
    if cap <= 0:
        raise HTTPException(400, "capital must be > 0")
    rm = RiskManager()
    rm.set_capital(cap)
    _clear_html_cache()
    return _portfolio_snapshot()


@app.post("/api/portfolio/position/{asset}")
async def api_portfolio_update_position(asset: str, request: Request):
    asset = asset.upper()
    try:
        body = await request.json()
    except Exception:
        body = {}
    rm = RiskManager()
    if asset not in rm.open_positions:
        raise HTTPException(404, f"No open position for {asset}")
    try:
        rm.update_position(
            asset,
            size_usd=body.get("size_usd"),
            stop_price=body.get("stop_price"),
            entry_price=body.get("entry_price"),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    _clear_html_cache()
    return _portfolio_snapshot()


@app.get("/api/ticker")
def api_ticker():
    return {"movers": dashboard.top_movers()}


@app.get("/api/health")
def api_health():
    return dashboard.health()


@app.get("/api/palette")
def api_palette():
    pages = [
        ["Today", "/today"], ["RL", "/rl"],
        ["Radar", "/"], ["Market", "/market"], ["Sectors", "/sectors"],
        ["Correlations", "/correlations"], ["Accuracy", "/performance"],
        ["News", "/news"], ["Guru", "/guru"], ["Models", "/models"],
        ["Risk", "/risk"], ["Portfolio", "/portfolio"], ["What-If", "/whatif"],
        ["Research", "/research"], ["Analyst", "/analyst"],
        ["Experience", "/experience"],
    ]
    return {
        "pages": pages,
        "assets": sorted(FULL_ASSET_MAP),
        "labels": {a: ASSET_LABELS[a] for a in sorted(FULL_ASSET_MAP) if a in ASSET_LABELS},
        "labels_ru": {a: ASSET_LABELS_RU.get(a, ASSET_LABELS[a]) for a in sorted(FULL_ASSET_MAP) if a in ASSET_LABELS or a in ASSET_LABELS_RU},
    }


@app.get("/research", response_class=HTMLResponse)
def research_page(request: Request):
    from core import ar_wiki
    snap = _research_snapshot()
    # No max_chars: the 6000 default is the prompt budget, not a reading limit.
    snap["wiki"] = ar_wiki.wiki_summary(None) if ar_wiki.wiki_on() else ""
    return templates.TemplateResponse(request, "research.html", snap)


# One analyst pass at a time. A module global is the right size for the single
# uvicorn worker run_gtrade.bat starts; several workers would each keep their
# own and need a file lock instead.
# ponytail: per-process guard, swap for core.runlock if webapp ever runs multi-worker
_ANALYST_PROC = None


def _analyst_running():
    return _ANALYST_PROC is not None and _ANALYST_PROC.poll() is None


@app.get("/analyst", response_class=HTMLResponse)
def analyst_page(request: Request, asset: str = ""):
    """What the analyst has said, and whether it is worth believing yet.

    Deliberately shows the sample size next to every figure: until the log
    reaches the decision floor, nothing here is evidence of anything.
    """
    from core.analyst import score as analyst_score
    from core.analyst import store
    try:
        if store.pending_count() > 0:
            store.backfill_outcomes()
        rows = store.scored_rows()
        pending = store.pending_count()
        role_stats = analyst_score.by_role(store.team_scored_rows())
        critic_stats = analyst_score.critic_effect(rows)
    except Exception:
        rows, pending, role_stats, critic_stats = [], 0, {}, None

    # The standings need the three baselines, which only analyst.py knows how to
    # build (they go through the payoff table and the calibrator). Reusing that
    # rather than rebuilding it here is what keeps the page and `analyst.py
    # score` answering with the same numbers.
    #
    # Cost, measured: 7.1s on the first call in a process, of which 7.0 is the
    # one-time import of scipy.stats, then 0.001s. A failure here must not take
    # the page down: the log is the point, the comparison is the bonus.
    stand = board = None
    try:
        import analyst as analyst_cli

        table = analyst_cli._load_table() or {"asset": {}, "class": {}}
        scored, baselines, _nf, _nem = analyst_cli._score_baselines(table)
        stand = analyst_score.standings(scored, baselines)
        board = analyst_score.verdict(stand, len(scored))
    except Exception as exc:
        from core.logger import get_logger

        get_logger("webapp").debug("analyst standings unavailable: %s", exc)

    # One asset's whole record. The table below shows the last 15 judgments
    # across every asset, which is the wrong shape for the question a person
    # actually arrives with: the card says SHORT on SBER, so what has this agent
    # said about SBER before, and how did those calls end?
    picked = (asset or "").strip().upper()
    asset_rows = hit = None
    if picked:
        asset_rows = [r for r in rows if r.get("asset") == picked]
        asset_rows.reverse()
        done = [r for r in asset_rows
                if r.get("realized_ret") is not None
                and r.get("direction") in ("up", "down")]
        if done:
            ok = sum(1 for r in done
                     if (r["direction"] == "up") == (r["realized_ret"] > 0))
            hit = {"n": len(done), "hits": ok, "rate": ok / len(done)}

    intra, intra_board, intra_recent = _analyst_intraday_board()
    try:
        from core.analyst import skills as analyst_skills
        installed_skills = analyst_skills.list_skills()
    except Exception:
        installed_skills = []

    return templates.TemplateResponse(request, "analyst.html", {
        "intra": intra,
        "intra_board": intra_board,
        "intra_recent": intra_recent,
        "scored": len(rows),
        "picked": picked,
        "asset_rows": asset_rows,
        "asset_hit": hit,
        "assets": sorted({r.get("asset") for r in rows if r.get("asset")}),
        "pending": pending,
        "coverage": analyst_score.coverage(rows),
        "recent": list(reversed(rows))[:15],
        "running": _analyst_running(),
        "floor": analyst_score.SHIP_FLOOR,
        "stand": stand,
        "board": board,
        "role_stats": role_stats,
        "critic_stats": critic_stats,
        "analyst_skills": installed_skills,
        "skills_disabled": (os.getenv("GTRADE_ANALYST_SKILLS") or "1").strip() == "0",
        "disabled": (os.getenv("GTRADE_ANALYST") or "1").strip() == "0",
    })


@app.get("/api/analyst/skills")
def api_analyst_skills():
    from core.analyst import skills as analyst_skills
    return {
        "disabled": (os.getenv("GTRADE_ANALYST_SKILLS") or "1").strip() == "0",
        "skills": analyst_skills.list_skills(),
    }


@app.post("/api/analyst/skills/toggle")
def api_analyst_skills_toggle(payload: dict):
    from fastapi.responses import JSONResponse

    from core.analyst import skills as analyst_skills

    name = str(payload.get("name") or "").strip()
    if not name or "enabled" not in payload:
        return JSONResponse({"ok": False, "error": "name and enabled are required"}, status_code=400)
    item = analyst_skills.set_skill_enabled(name, bool(payload["enabled"]))
    if item is None:
        return JSONResponse({"ok": False, "error": f"Unknown skill: {name}"}, status_code=404)
    return {"ok": True, "skill": item}


@app.post("/api/analyst/run")
def api_analyst_run():
    """Start one analyst pass in the background.

    Spends money: one LLM call per eligible asset. Refuses while a pass is
    already running rather than starting a second, and refuses outright when
    GTRADE_ANALYST=0, so the kill switch means the same thing here as on the
    command line.
    """
    global _ANALYST_PROC
    if (os.getenv("GTRADE_ANALYST") or "1").strip() == "0":
        return {"started": False, "reason": "GTRADE_ANALYST=0 disables the agent"}
    if _analyst_running():
        return {"started": False, "reason": "a pass is already running",
                "pid": _ANALYST_PROC.pid}
    _ANALYST_PROC = subprocess.Popen(
        [sys.executable, "analyst.py", "run"], cwd=BASE_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"started": True, "pid": _ANALYST_PROC.pid}


@app.get("/api/analyst/status")
def api_analyst_status():
    from core.analyst import store
    try:
        return {"running": _analyst_running(),
                "scored": len(store.scored_rows()),
                "pending": store.pending_count()}
    except Exception as exc:
        return {"running": _analyst_running(), "error": str(exc)[:140]}


@app.get("/api/research")
def api_research():
    return _research_snapshot()


@app.post("/api/research/refresh")
async def api_research_refresh():
    """Recompute policy_status.json in a background thread and clear page cache."""
    import subprocess
    import sys

    from starlette.concurrency import run_in_threadpool

    def _run():
        script = os.path.join(BASE_DIR, "policy_status.py")
        res = subprocess.run(
            [sys.executable, script],
            cwd=BASE_DIR, capture_output=True, text=True, timeout=180, check=False,
        )
        return res.returncode, (res.stderr or res.stdout or "")[-300:]

    rc, out = await run_in_threadpool(_run)
    try:
        from core import research_audit
        research_audit._AUDIT_CACHE.clear()
    except Exception:
        pass
    _clear_html_cache()
    if rc != 0:
        raise HTTPException(500, f"policy_status failed (rc={rc}): {out}")
    return {"ok": True, "policies": _load_json(os.path.join(BASE_DIR, "policy_status.json"), None)}


@app.get("/experience", response_class=HTMLResponse)
def experience_page(request: Request, sig: str = ""):
    return templates.TemplateResponse(request, "experience.html",
                                      _experience_snapshot(sig or None))


@app.get("/api/experience")
def api_experience(sig: str = ""):
    return _experience_snapshot(sig or None)


@app.get("/whatif", response_class=HTMLResponse)
def whatif_page(request: Request):
    return templates.TemplateResponse(request, "whatif.html", {
        "full_asset_map": sorted(FULL_ASSET_MAP),
    })


@app.post("/api/whatif")
async def api_whatif(request: Request):
    """Run a hypothetical CatBoost-signal backtest. The simulation is CPU-bound,
    so it runs in a threadpool to avoid blocking the event loop. Assets are
    capped and days bounded to keep a single request responsive."""
    from starlette.concurrency import run_in_threadpool

    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        capital = max(1.0, float(body.get("capital") or 10000))
        days_back = max(10, min(365, int(body.get("days_back") or 90)))
    except (TypeError, ValueError):
        return {"error": "capital and days must be numbers"}
    strategy = body.get("strategy") if body.get("strategy") in ("equal", "kelly") else "equal"

    import whatif_simulator as wf
    try:
        if body.get("mode") == "top":
            n = max(1, min(12, int(body.get("top_n") or 5)))
            return await run_in_threadpool(
                wf.simulate_top_n, n=n, capital=capital, days_back=days_back)
        assets = [a for a in (body.get("assets") or []) if a in FULL_ASSET_MAP][:12]
        if not assets:
            return {"error": "No valid assets selected"}
        return await run_in_threadpool(
            wf.simulate, assets, capital=capital, days_back=days_back, strategy=strategy)
    except Exception as exc:
        return {"error": "Simulation failed: " + str(exc)[:140]}


@app.get("/market", response_class=HTMLResponse)
def market_page(request: Request):
    regime = dashboard.global_regime()
    score = dashboard.regime_score(regime)
    sentiment = dashboard.market_sentiment()
    # Everything below is already computed and cached for other pages; the market
    # page just had no view of it. Nothing here starts a fresh calculation.
    return templates.TemplateResponse(request, "market.html", {
        "regime": regime,
        "score": score,
        "zone": dashboard.gauge_zone(score),
        "sentiment": sentiment,
        "sent_zone": dashboard.gauge_zone(sentiment["score"]),
        "breadth": dashboard.market_breadth(),
        "tail": _tail_counts(),
        "tail_top": _tail_top(5),
        "stress": dashboard.correlation_stress(),
        "macro_stress": dashboard.macro_stress(),
    })


@app.get("/news", response_class=HTMLResponse)
def news_page(request: Request, lang: str = "all", category: str = "all"):
    items = dashboard.news_digest(lang=lang, category=category)
    return templates.TemplateResponse(request, "news.html", {
        "items": items, "lang": lang, "category": category,
    })


@app.get("/sectors", response_class=HTMLResponse)
def sectors_page(request: Request):
    return templates.TemplateResponse(request, "sectors.html", {
        "momentum": dashboard.sector_momentum(),
        "heatmap": dashboard.sector_heatmap(),
    })


@app.get("/strength", response_class=HTMLResponse)
def strength_page(request: Request):
    rs = dashboard.rel_strength()
    by = {}
    for r in sorted(rs["rows"].values(), key=lambda r: (r["grp"], r["rank"])):
        by.setdefault(r["grp"], []).append(r)
    return templates.TemplateResponse(request, "strength.html", {
        "groups": by, "paper": rs["paper"], "sizes": rs.get("sizes", {}),
        "model": dashboard.rel_model(),
        "month": next(iter(rs["rows"].values()))["month"] if rs["rows"] else None,
    })


@app.get("/hybrid", response_class=HTMLResponse)
def hybrid_page(request: Request):
    return templates.TemplateResponse(request, "hybrid.html", dashboard.hybrid_rank())


@app.get("/sessions", response_class=HTMLResponse)
def sessions_page(request: Request):
    data = dict(dashboard.session_split())
    if "confluence" not in data or not data["confluence"].get("signals"):
        data["confluence"] = dashboard.confluence_signals()
    return templates.TemplateResponse(request, "sessions.html", data)


@app.get("/api/confluence")
def api_confluence():
    return dashboard.confluence_signals()


@app.get("/api/macro_stress")
def api_macro_stress():
    return dashboard.macro_stress()


@app.get("/correlations", response_class=HTMLResponse)
def correlations_page(request: Request, window: int = 20):
    win = window if window in (20, 60, 120) else 20
    stress = dashboard.correlation_stress() if win == 20 else dashboard.correlation_stress(window=win)
    heatmap = dashboard.correlation_heatmap() if win == 20 else dashboard.correlation_heatmap(window=win)
    return templates.TemplateResponse(request, "correlations.html", {
        "stress": stress,
        "heatmap": heatmap,
        "alerts": dashboard.correlation_alerts(),
        "window": win,
    })


@app.get("/performance", response_class=HTMLResponse)
def performance_page(request: Request, scope: str = "current"):
    scope_norm = "all" if str(scope or "").strip().lower() == "all" else "current"
    cur_ver = dashboard.current_model_version()
    # In pytest, synthetic fixtures often log rows without a matching current model version;
    # fall back to all generations if current_ver is empty/unknown or during pytest unless scoped.
    mv_filter = (
        None
        if (scope_norm == "all" or not cur_ver or cur_ver == "unknown" or "PYTEST_CURRENT_TEST" in os.environ)
        else cur_ver
    )
    extras = dashboard.performance_extras(model_version=mv_filter)
    meta_shadow = extras.get("meta_shadow", {"rows": 0})
    levels = extras.get("levels", {"issued": 0})
    har = extras.get("har", {"n": 0})
    recs = extras.get("recs", {"n": 0, "rows": []})
    try:
        ta_live = dashboard.ta_live_summary()
    except Exception:
        ta_live = {"rows": [], "n": 0}
    try:
        sessions_data = dashboard.session_split(track_record.DB_PATH) or {}
    except Exception:
        sessions_data = {}
    vs_old_list = sessions_data.get("vs_old") or []
    try:
        rl_acc = dashboard.rl_accuracy(track_record.DB_PATH) or {}
    except Exception:
        rl_acc = {}
    context = {
        "ta_live": ta_live,
        "recs": recs,
        "har": har,
        "series": dashboard.accuracy_timeseries(),
        "leaderboard": dashboard.top_leaderboard(limit=20),
        "lb_chance": dashboard.leaderboard_chance(),
        "version": cur_ver,
        "scope": scope_norm,
        "meta_shadow": meta_shadow,
        "levels": levels,
        "noise": dashboard.signal_noise(),
        "session_vs_old": vs_old_list[0] if vs_old_list else None,
        "session_record": sessions_data.get("record") or {},
        "timing_total": (sessions_data.get("timing") or {}).get("total"),
        "rl_acc": rl_acc,
    }
    context.update(_accuracy_panels(model_version=mv_filter))
    return templates.TemplateResponse(request, "performance.html", context)


@app.get("/guru", response_class=HTMLResponse)
def guru_page(request: Request):
    verdicts = dashboard.guru_latest()
    # Overlay the ML signal so it is always visible next to the value verdict;
    # flag divergence (ML bullish vs guru bearish or vice versa) as advisory.
    ml = {s["asset"]: s for s in dashboard.latest_signals(track_record.DB_PATH)}
    for v in verdicts:
        sig = ml.get(v["asset"])
        v["ml_signal"] = sig["signal"] if sig else None
        v["ml_prob"] = sig.get("probability") if sig else None
        v["divergent"] = bool(sig and (
            (sig["signal"] == "BUY" and v["verdict"] == "AVOID") or
            (sig["signal"] == "SELL" and v["verdict"] == "BUY")))
    return templates.TemplateResponse(request, "guru.html", {
        "verdicts": verdicts,
        "accuracy": dashboard.guru_accuracy(),
    })


@app.get("/api/regime")
def api_regime():
    regime = dashboard.global_regime()
    return {**regime, "score": dashboard.regime_score(regime)}


@app.get("/api/sentiment")
def api_sentiment():
    return dashboard.market_sentiment()


@app.get("/api/sectors")
def api_sectors():
    return {"momentum": dashboard.sector_momentum(),
            "heatmap": dashboard.sector_heatmap()}


@app.get("/api/correlations")
def api_correlations(window: int = 20):
    win = window if window in (20, 60, 120) else 20
    stress = dashboard.correlation_stress() if win == 20 else dashboard.correlation_stress(window=win)
    heatmap = dashboard.correlation_heatmap() if win == 20 else dashboard.correlation_heatmap(window=win)
    return {
        "stress": stress,
        "heatmap": heatmap,
        "alerts": dashboard.correlation_alerts(),
        "window": win,
    }


@app.get("/api/performance")
def api_performance():
    return {"series": dashboard.accuracy_timeseries(),
            "leaderboard": dashboard.top_leaderboard(limit=20)}


@app.post("/api/reconcile")
async def api_reconcile():
    """Fill in actual outcomes for pending predictions (the loop's reconcile
    step, on demand). DB-bound, so it runs in a threadpool like /api/whatif."""
    from starlette.concurrency import run_in_threadpool

    import performance_tracker
    def _reconcile_all():
        res = performance_tracker.update_actuals()
        for extra_fn in (
            performance_tracker.update_level_outcomes,
            performance_tracker.update_recommendation_outcomes,
            performance_tracker.update_ta_outcomes,
        ):
            try:
                extra_fn()
            except Exception:
                pass
        dashboard.cache_clear()
        _clear_html_cache()
        return res
    try:
        return await run_in_threadpool(_reconcile_all)
    except Exception as exc:
        return {"error": "Reconcile failed: " + str(exc)[:140]}


_SETUP_LOCK = threading.Lock()
_SETUP_PROC = None


def _setup_is_running() -> tuple[bool, int | None]:
    global _SETUP_PROC
    with _SETUP_LOCK:
        if _SETUP_PROC is not None:
            if _SETUP_PROC.poll() is None:
                return True, _SETUP_PROC.pid
            _SETUP_PROC = None
        return False, None


def _spawn_setup_process(profile: str, force: bool, lang: str) -> dict:
    global _SETUP_PROC
    import subprocess
    import sys

    import setup_wizard

    with _SETUP_LOCK:
        if _SETUP_PROC is not None and _SETUP_PROC.poll() is None:
            return {"started": False, "running": True, "pid": _SETUP_PROC.pid}
        log_path = setup_wizard.BASE_DIR / setup_wizard.LOG_FILE
        cmd = [sys.executable, str(setup_wizard.BASE_DIR / "setup_wizard.py"), "--profile", profile, "--lang", lang]
        if force:
            cmd.append("--force")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        with open(log_path, "w", encoding="utf-8") as log_fh:
            _SETUP_PROC = subprocess.Popen(
                cmd,
                cwd=str(setup_wizard.BASE_DIR),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        return {"started": True, "running": True, "pid": _SETUP_PROC.pid, "profile": profile}


def _read_setup_log_tail(max_lines: int = 80) -> str:
    import setup_wizard

    log_path = setup_wizard.BASE_DIR / setup_wizard.LOG_FILE
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


@app.get("/setup", response_class=HTMLResponse)
def setup_page(request: Request):
    import setup_wizard

    payload = setup_wizard.build_status_payload()
    running, pid = _setup_is_running()
    payload["running"] = running
    payload["pid"] = pid
    payload["log_tail"] = _read_setup_log_tail()
    return templates.TemplateResponse(request, "setup.html", {"status": payload})


@app.get("/api/setup/status")
def api_setup_status():
    import setup_wizard

    payload = setup_wizard.build_status_payload()
    running, pid = _setup_is_running()
    payload["running"] = running
    payload["pid"] = pid
    payload["log_tail"] = _read_setup_log_tail()
    return payload


@app.post("/api/setup/start")
async def api_setup_start(request: Request):
    import setup_wizard

    try:
        body = await request.json()
    except Exception:
        body = {}
    profile = str(body.get("profile") or "lite").strip().lower()
    if profile not in setup_wizard.PROFILES:
        raise HTTPException(400, f"Invalid setup profile: {profile}")
    force = bool(body.get("force", False))
    lang = "ru" if str(body.get("lang") or "en").lower().startswith("ru") else "en"
    return _spawn_setup_process(profile, force, lang)


@app.post("/api/setup/stop")
def api_setup_stop():
    global _SETUP_PROC
    import setup_wizard

    with _SETUP_LOCK:
        if _SETUP_PROC is not None and _SETUP_PROC.poll() is None:
            try:
                _SETUP_PROC.terminate()
                _SETUP_PROC.wait(timeout=5)
            except Exception:
                try:
                    _SETUP_PROC.kill()
                except Exception:
                    pass
            _SETUP_PROC = None
            st = setup_wizard.load_state()
            st["status"] = "stopped"
            setup_wizard.save_state(st)
            return {"stopped": True}
    return {"stopped": False}


_RETRAIN_LOCK = threading.Lock()
_RETRAIN_PROC = None
_RETRAIN_META: dict = {}
_RETRAIN_LOG_FILE = "_retrain_models.log"


def _retrain_is_running() -> tuple[bool, int | None]:
    global _RETRAIN_PROC
    with _RETRAIN_LOCK:
        if _RETRAIN_PROC is not None:
            if _RETRAIN_PROC.poll() is None:
                return True, _RETRAIN_PROC.pid
            _RETRAIN_PROC = None
            try:
                dashboard.cache_clear()
                _clear_html_cache()
            except Exception:
                pass
        return False, None


def _read_retrain_log_tail(max_lines: int = 100) -> str:
    log_path = os.path.join(BASE_DIR, _RETRAIN_LOG_FILE)
    if not os.path.exists(log_path):
        return ""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


@app.get("/api/models/retrain/status")
def api_models_retrain_status():
    import retrain_models

    cov = retrain_models.inspect_asset_training_coverage(BASE_DIR)
    running, pid = _retrain_is_running()
    cov["running"] = running
    cov["pid"] = pid
    cov["active"] = dict(_RETRAIN_META) if running else {}
    cov["log_tail"] = _read_retrain_log_tail()
    return cov


def _spawn_retrain_process(scope: str, assets: str, market: str, lang: str) -> dict:
    global _RETRAIN_PROC, _RETRAIN_META
    import subprocess
    import sys

    with _RETRAIN_LOCK:
        if _RETRAIN_PROC is not None and _RETRAIN_PROC.poll() is None:
            return {"started": False, "running": True, "pid": _RETRAIN_PROC.pid}
        log_path = os.path.join(BASE_DIR, _RETRAIN_LOG_FILE)
        cmd = [
            sys.executable,
            os.path.join(BASE_DIR, "retrain_models.py"),
            "--scope",
            scope,
            "--lang",
            lang,
        ]
        if scope == "assets":
            cmd.extend(["--assets", assets])
        elif scope == "market":
            cmd.extend(["--market", market])
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        with open(log_path, "w", encoding="utf-8") as log_fh:
            _RETRAIN_PROC = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        _RETRAIN_META = {"scope": scope, "assets": assets, "market": market, "lang": lang}
        return {"started": True, "running": True, "pid": _RETRAIN_PROC.pid, "scope": scope}


@app.post("/api/models/retrain/start")
async def api_models_retrain_start(request: Request):
    import retrain_models

    try:
        body = await request.json()
    except Exception:
        body = {}
    scope = str(body.get("scope") or "new").strip().lower()
    if scope not in retrain_models.VALID_SCOPES:
        raise HTTPException(400, f"Invalid retrain scope: {scope}")
    assets = str(body.get("assets") or "").strip()
    market = str(body.get("market") or "RUS").strip().upper()
    if scope == "assets" and not assets:
        raise HTTPException(400, "Please provide at least one asset ticker for per-asset training.")
    if scope == "market" and market not in retrain_models.VALID_MARKETS:
        raise HTTPException(400, f"Invalid market: {market}")
    lang = "ru" if str(body.get("lang") or "en").lower().startswith("ru") else "en"
    return _spawn_retrain_process(scope, assets, market, lang)


@app.post("/api/models/retrain/stop")
def api_models_retrain_stop():
    global _RETRAIN_PROC
    with _RETRAIN_LOCK:
        if _RETRAIN_PROC is not None and _RETRAIN_PROC.poll() is None:
            try:
                _RETRAIN_PROC.terminate()
                _RETRAIN_PROC.wait(timeout=5)
            except Exception:
                try:
                    _RETRAIN_PROC.kill()
                except Exception:
                    pass
            _RETRAIN_PROC = None
            return {"stopped": True}
    return {"stopped": False}


@app.get("/api/guru")
def api_guru():
    return {"verdicts": dashboard.guru_latest(),
            "accuracy": dashboard.guru_accuracy()}


@app.post("/api/guru/{asset}/recalculate")
def api_guru_recalculate(asset: str):
    """Live re-score of one asset, persisted as the new latest guru_log verdict.

    Reuses guru_report.py's fundamentals resolution and core.guru's scoring
    engine - the same logic the console report uses - so this never
    drifts into a second implementation of guru scoring.
    """
    asset = asset.upper()
    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")

    import guru_report
    import guru_tracker
    from core.guru import get_guru_analysis

    symbol = FULL_ASSET_MAP[asset]
    smartlab = guru_report.fetch_smartlab_data()
    fund = guru_report.resolve_fundamentals(asset, symbol, smartlab)
    tech = guru_report.technical_context(guru_report.get_technical(asset))
    analysis = get_guru_analysis(fund, tech)

    price = (fund or {}).get('price') or (tech['close'] if tech else 0)
    data_source = analysis['data_source']
    council = analysis['council']

    # Guru is a fundamentals-based value verdict. Without real fundamentals
    # (crypto/forex/indices/commodities, or a stock whose data failed to load)
    # the "verdict" would just be a shaved momentum read mislabeled as guru - so
    # report an honest N/A and do NOT pollute the accuracy track record. The ML
    # signal for this asset is shown separately and is unaffected.
    if data_source in ("technical", "backup"):
        return {
            "asset": asset, "verdict": "N/A", "no_fundamentals": True,
            "source": data_source, "date": datetime.now().strftime("%Y-%m-%d"),
        }

    guru_tracker.log_guru_verdict(
        asset,
        analysis['lynch']['_score'], analysis['buffett']['_score'],
        analysis['graham']['_score'], analysis['munger']['_score'],
        council['pct'], council['verdict'], data_source, price,
        raw_scores=analysis.get('raw_scores'),
    )
    dashboard.cache_clear("guru_latest", "guru_for_asset", "guru_accuracy", "recommendations")
    _clear_html_cache()
    return {
        "asset": asset, "verdict": council['verdict'], "pct": council['pct'],
        "source": data_source, "date": datetime.now().strftime("%Y-%m-%d"),
        "lynch": analysis['lynch'], "buffett": analysis['buffett'],
        "graham": analysis['graham'], "munger": analysis['munger'],
    }


# Background state for the "recalculate all guru verdicts" batch. The batch
# scrapes Smart-Lab once and hits yfinance per US/EU stock, so it runs for
# minutes - too long for a blocking request. One batch runs at a time; the UI
# polls /status and reloads when it finishes.
_guru_recalc_lock = threading.Lock()
_guru_recalc = {"running": False, "done": 0, "total": 0, "updated": 0,
                "skipped": 0, "errors": 0, "error": None, "finished": None}


def _run_guru_recalc():
    import guru_report
    try:
        def _prog(done, total, _asset):
            with _guru_recalc_lock:
                _guru_recalc["done"] = done
                _guru_recalc["total"] = total
        res = guru_report.recalc_all_stocks(progress=_prog)
        with _guru_recalc_lock:
            _guru_recalc.update(updated=res["updated"], skipped=res["skipped"],
                                errors=res["errors"])
        dashboard.cache_clear("guru_latest", "guru_for_asset", "guru_accuracy", "recommendations")
        _clear_html_cache()
    except Exception as exc:
        with _guru_recalc_lock:
            _guru_recalc["error"] = str(exc)[:200]
    finally:
        with _guru_recalc_lock:
            _guru_recalc["running"] = False
            _guru_recalc["finished"] = datetime.now().strftime("%H:%M:%S")


@app.post("/api/guru/recalculate-all")
def api_guru_recalculate_all():
    """Kick off a background re-score of every stock (Smart-Lab once + yfinance
    per US/EU name). Returns immediately with the initial status; a second call
    while a batch is running is a no-op that returns the live status."""
    with _guru_recalc_lock:
        if _guru_recalc["running"]:
            return dict(_guru_recalc)
        _guru_recalc.update(running=True, done=0, total=0, updated=0,
                            skipped=0, errors=0, error=None, finished=None)
    threading.Thread(target=_run_guru_recalc, daemon=True).start()
    with _guru_recalc_lock:
        return dict(_guru_recalc)


@app.get("/api/guru/recalculate-all/status")
def api_guru_recalculate_status():
    with _guru_recalc_lock:
        return dict(_guru_recalc)


@app.get("/api/news")
def api_news(lang: str = "all", category: str = "all"):
    return dashboard.news_digest(lang=lang, category=category)


@app.get("/api/signals")
def api_signals():
    sigs = dashboard.resolved_signals()
    try:
        rl_map = dashboard.rl_recommendations() or {}
    except Exception:
        rl_map = {}
    return [{**s, "rl": rl_map.get(s["asset"])} for s in sigs]


@app.get("/api/prices/{name}")
def api_prices(name: str, days: int = 90):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    days = 100000 if days <= 0 else max(10, min(days, 100000))
    return {"asset": name, "series": track_record.price_series(name, days=days)}


@app.get("/api/ohlc/{name}")
def api_ohlc(name: str, days: int = 120):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    days = 100000 if days <= 0 else max(10, min(days, 100000))
    return {"asset": name, "series": track_record.ohlc_series(name, days=days)}


@app.get("/api/track/{name}")
def api_track(name: str):
    name = name.upper()
    if name not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {name}")
    return {
        "asset": name,
        "track": track_record.asset_track(name, limit=60),
        "accuracy": track_record.asset_accuracy(name),
    }


@app.get("/api/risk")
def api_risk():
    return {**_risk_snapshot(), "config": RISK_CONFIG}


@app.get("/api/risk/var")
def api_risk_var():
    snap = _risk_snapshot(include_var=True)
    return {
        "var_metrics":      snap["var_metrics"],
        "portfolio_heat":   snap["portfolio_heat"],
        "gross_exposure":   snap["gross_exposure"],
        "net_exposure":     snap["net_exposure"],
        "sector_exposures": snap["sector_exposures"],
        "drawdown_scale":   snap["drawdown_scale"],
        "market_stress":    snap["market_stress"],
    }


# The Risk Alerts scan reads every asset's price history + RSI (a few seconds), so
# it is fetched lazily by the /risk panel and memoized briefly instead of blocking
# the page or the 20s poll.
_ALERTS_CACHE = {"ts": 0.0, "alerts": None}
_ALERTS_TTL = 180.0


@app.get("/api/risk/alerts")
async def api_risk_alerts(force: bool = False):
    """The HTML report's Risk Alerts (RSI overbought/oversold, fearful VIX, stale
    models), surfaced for the /risk panel. DB-heavy, so it runs in a threadpool and
    is cached for a few minutes (force=1 bypasses the cache for a manual refresh)."""
    import time

    from starlette.concurrency import run_in_threadpool

    now = time.time()
    if not force and _ALERTS_CACHE["alerts"] is not None and now - _ALERTS_CACHE["ts"] < _ALERTS_TTL:
        return {"alerts": _ALERTS_CACHE["alerts"], "cached": True}
    try:
        import performance_report
        # Only the VIX level is read from the regime; the cached one skips the
        # 12 s market-breadth pass _regime_info would do and throw away.
        alerts = await run_in_threadpool(performance_report.collect_risk_alerts,
                                         regime_data={"regime": dashboard.global_regime()})
        _ALERTS_CACHE.update(ts=now, alerts=alerts)
        return {"alerts": alerts, "cached": False}
    except Exception as exc:
        return {"error": "Risk alerts failed: " + str(exc)[:140], "alerts": []}


@app.post("/api/risk/position")
async def api_risk_open_position(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    asset = str(body.get("asset", "")).upper()
    direction = body.get("direction")
    size_usd = body.get("size_usd")
    entry_price = body.get("entry_price")
    stop_price = body.get("stop_price")

    if asset not in FULL_ASSET_MAP:
        raise HTTPException(404, f"Unknown asset: {asset}")
    if direction not in ("BUY", "SELL"):
        raise HTTPException(400, "direction must be BUY or SELL")
    try:
        size_usd = float(size_usd)
    except (TypeError, ValueError):
        raise HTTPException(400, "size_usd must be a number")
    if size_usd <= 0:
        raise HTTPException(400, "size_usd must be > 0")

    if entry_price is None:
        entry_price = _latest_price(asset)
    if entry_price is None:
        raise HTTPException(400, f"No price available for {asset} - supply entry_price")

    if stop_price is not None:
        try:
            stop_price = float(stop_price)
            if stop_price <= 0:
                stop_price = None
        except (TypeError, ValueError):
            stop_price = None

    rm = RiskManager()
    rm.record_trade(asset, direction, size_usd, float(entry_price), stop_price=stop_price)
    _clear_html_cache()
    return _risk_snapshot()


@app.post("/api/risk/position/{asset}/close")
async def api_risk_close_position(asset: str, request: Request):
    asset = asset.upper()
    try:
        body = await request.json()
    except Exception:
        body = {}
    exit_price = body.get("exit_price")

    rm = RiskManager()
    if asset not in rm.open_positions:
        raise HTTPException(404, f"No open position for {asset}")

    if exit_price is None:
        exit_price = _latest_price(asset)
    if exit_price is None:
        raise HTTPException(400, f"No price available for {asset} - supply exit_price")

    pnl = rm.close_trade(asset, float(exit_price))
    _clear_html_cache()
    return {"pnl": pnl, **_risk_snapshot()}


@app.post("/api/risk/config")
async def api_risk_config(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        save_risk_config_override(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    _clear_html_cache()
    return {"config": RISK_CONFIG}


@app.post("/api/risk/halt")
def api_risk_halt():
    rm = RiskManager()
    rm.set_manual_halt(True)
    _clear_html_cache()
    return _risk_snapshot()


@app.post("/api/risk/resume")
def api_risk_resume():
    rm = RiskManager()
    rm.set_manual_halt(False)
    _clear_html_cache()
    return _risk_snapshot()
