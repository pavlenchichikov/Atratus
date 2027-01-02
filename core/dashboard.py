"""Cached data accessors for the web dashboard.

webapp.py stays a thin routing layer: every repeated or heavier computation goes
through a TTL-cached accessor here, so pages start instantly and never load ML
models in a request. Light analytics are computed on the fly behind the cache;
heavy or network work reads precomputed artifacts.
"""

import json
import os
import queue
import threading
import time
from functools import wraps

_CACHE = {}
_REFRESHING = set()
_REFRESH_LOCK = threading.Lock()
_KEY_LOCKS: dict[tuple, threading.RLock] = {}
_KEY_LOCKS_GUARD = threading.Lock()
_NO_WARM_LOCK = frozenset({"news_digest"})
_CLEAR_HOOKS = []                # callbacks notified on cache_clear() (e.g. HTML response cache)
_TLS = threading.local()
_LAST_HTTP_TS = 0.0
_SWR_QUEUE: queue.SimpleQueue = queue.SimpleQueue()
_SWR_WORKER_STARTED = False
_SWR_WORKER_LOCK = threading.Lock()
_SWR_ENABLED = os.environ.get("GTRADE_NO_SWR", "").strip().lower() not in ("1", "true", "yes")
_LAST_TRIM_TS = 0.0
_TIER1_PINNED_FNS = frozenset({
    "latest_signals", "session_split", "resolved_signals", "global_regime",
    "market_breadth", "market_sentiment", "price_sparks", "stale_assets",
    "range_index", "tail_index", "top_leaderboard", "leaderboard_chance",
    "rl_recommendations", "rl_accuracy", "levels_by_asset",
})
_HEAVY_SWR_FNS = frozenset({
    "session_split", "hybrid_rank", "vol_regime", "rel_strength",
    "rel_model", "rl_accuracy",
})
_LOW_RAM_CACHE_MAX = 14


def process_commit_mb() -> float:
    """Return process committed private virtual memory (MB) on Windows (RSS fallback elsewhere)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            h_proc = k32.GetCurrentProcess()
            try:
                fn = k32.K32GetProcessMemoryInfo
            except AttributeError:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(h_proc, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PrivateUsage) / (1024.0 * 1024.0)
        else:
            import resource

            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        pass
    return 0.0


def trim_process_memory(min_gap_s: float = 45.0, force: bool = False) -> None:
    """Collect garbage, enforce virtual commit ceiling, and release idle Windows working-set pages."""
    import gc
    import sys

    global _LAST_TRIM_TS
    gc.collect()
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    low_ram = os.environ.get("ATRATUS_LOW_RAM") == "1"
    ceiling_mb = 1500.0 if low_ram else 2400.0
    commit_mb = process_commit_mb()
    over_ceiling = commit_mb > ceiling_mb
    if not (force or low_ram or over_ceiling):
        return
    if over_ceiling or force:
        _evict_low_ram_cache(max_entries=8 if over_ceiling else _LOW_RAM_CACHE_MAX)
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                cuda_mod = getattr(torch_mod, "cuda", None)
                if cuda_mod is not None and cuda_mod.is_available():
                    cuda_mod.empty_cache()
            except Exception:
                pass
        gc.collect()
    now_m = time.monotonic()
    if not force and not over_ceiling and (now_m - _LAST_TRIM_TS) < min_gap_s:
        return
    _LAST_TRIM_TS = now_m
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetProcessWorkingSetSize(
                kernel32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1)
            )
        except Exception:
            pass


def _evict_low_ram_cache(max_entries: int = _LOW_RAM_CACHE_MAX) -> None:
    """Evict oldest non-pinned `_CACHE` entries so on-demand heavy tabs cannot grow without bound."""
    if len(_CACHE) <= max_entries:
        return
    evictable = [
        (v[0], k) for k, v in _CACHE.items()
        if k and k[0] not in _TIER1_PINNED_FNS
    ]
    if not evictable:
        return
    evictable.sort(key=lambda item: item[0])
    drop_n = min(len(evictable), max(1, len(_CACHE) - max_entries))
    for _, k in evictable[:drop_n]:
        _CACHE.pop(k, None)
    trim_process_memory(min_gap_s=20.0)


def set_swr_enabled(enabled: bool):
    """Enable or disable background stale-while-revalidate refreshes (disabled in CLI tools)."""
    global _SWR_ENABLED
    _SWR_ENABLED = bool(enabled)


def _swr_worker_loop():
    while True:
        job = _SWR_QUEUE.get()
        try:
            job()
        except Exception:
            pass


def _submit_swr(job):
    global _SWR_WORKER_STARTED
    with _SWR_WORKER_LOCK:
        if not _SWR_WORKER_STARTED:
            threading.Thread(target=_swr_worker_loop, name="disk-swr", daemon=True).start()
            _SWR_WORKER_STARTED = True
    _SWR_QUEUE.put(job)


def touch_http():
    """Record user HTTP activity so background SWR yields the GIL during navigation."""
    global _LAST_HTTP_TS
    _LAST_HTTP_TS = time.monotonic()


def http_idle_seconds() -> float:
    """Seconds elapsed since the last interactive user HTTP request."""
    return max(0.0, time.monotonic() - _LAST_HTTP_TS)


def _lock_for(key):
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[key] = lock
        return lock


def register_clear_hook(fn):
    if fn not in _CLEAR_HOOKS:
        _CLEAR_HOOKS.append(fn)

# status to bull/bear gauge score (0 = max bearish, 100 = max bullish)
_REGIME_SCORE = {
    "CRISIS": 10,
    "RISK-OFF": 30,
    "SIDEWAYS": 50,
    "RISK-ON": 85,
    "UNKNOWN": 50,
}

_REGIME_FALLBACK = {
    "status": "UNKNOWN", "vix_level": "UNKNOWN", "vix_value": None,
    "sp500_trend": "UNKNOWN", "sp500_detail": "No data",
    "dxy_trend": "UNKNOWN", "dxy_label": "", "description": "no data",
}


def _sqlite_mtimes(path):
    """Modification timestamps for a SQLite DB and any non-empty -wal file."""
    p = str(path)
    wal = f"{p}-wal"
    mtimes = []
    try:
        if os.path.exists(p):
            mtimes.append(os.path.getmtime(p))
    except OSError:
        pass
    try:
        if os.path.exists(wal) and os.path.getsize(wal) > 0:
            mtimes.append(os.path.getmtime(wal))
    except OSError:
        pass
    return mtimes


def _db_mtime(args, kwargs):
    from core import track_record
    db_path = kwargs.get("db_path")
    if db_path is None and args and isinstance(args[0], (str, os.PathLike)):
        db_path = args[0]
    mtimes = _sqlite_mtimes(db_path or track_record.DB_PATH)
    return tuple(mtimes) if mtimes else None


def ttl_cache(ttl_seconds, stale_ok=False, db_keyed=False):
    """Memoize an accessor for ttl_seconds, keyed on (name, args). No deps.

    stale_ok: once a value exists, an expired hit is returned at once and ONE
    background thread recomputes it. For the pages whose assembly takes tens of
    seconds (the levels sheet opens a sqlite connection per asset, and each
    first query parses a 3300-object schema): only the very first call waits.
    db_keyed: include the target SQLite DB mtime in the key so any DB write
    invalidates the in-memory entry immediately instead of serving stale data.
    """
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            base = (fn.__name__, args, tuple(sorted(kwargs.items())))
            key = base + (_db_mtime(args, kwargs),) if db_keyed else base
            now = time.time()
            hit = _CACHE.get(key)
            if hit is not None and now - hit[0] < ttl_seconds:
                return hit[1]
            if hit is not None and stale_ok:
                with _REFRESH_LOCK:
                    start = key not in _REFRESHING
                    _REFRESHING.add(key)
                if start:
                    def _refresh():
                        try:
                            _CACHE[key] = (time.time(), fn(*args, **kwargs))
                        finally:
                            _REFRESHING.discard(key)
                    threading.Thread(target=_refresh, name="ttl-refresh",
                                     daemon=True).start()
                return hit[1]
            # A visitor arriving while the startup warm-up (or another visitor) computes the
            # same value waits for that result instead of running a second 30-60 s copy.
            if fn.__name__ in _NO_WARM_LOCK:
                value = fn(*args, **kwargs)
                _CACHE[key] = (time.time(), value)
                return value
            with _lock_for(base):
                hit = _CACHE.get(key)
                if hit is not None and (stale_ok or time.time() - hit[0] < ttl_seconds):
                    return hit[1]
                prev_call = getattr(_TLS, "current_call", None)
                _TLS.current_call = (fn, args, kwargs, fn.__name__)
                try:
                    value = fn(*args, **kwargs)
                finally:
                    _TLS.current_call = prev_call
                if db_keyed:
                    for old_k in [k for k in _CACHE if k[:3] == base and k != key]:
                        _CACHE.pop(old_k, None)
                _CACHE[key] = (time.time(), value)
                if os.environ.get("ATRATUS_LOW_RAM") == "1" and "PYTEST_CURRENT_TEST" not in os.environ:
                    _evict_low_ram_cache()
            return value
        return wrapper
    return deco


def cache_clear(*names, keep=()):
    """Drop cached values: all of them, or only those of the named accessors
    (a fill changes the levels pages, not the news digest). `keep` names
    accessors to spare when clearing everything (an hourly top-up does not
    change the daily recommendation tickets, which take ~20 s to rebuild)."""
    if not names:
        for key in [k for k in _CACHE if k[0] not in keep]:
            _CACHE.pop(key, None)
    else:
        for key in [k for k in _CACHE if k[0] in names]:
            _CACHE.pop(key, None)
    for hook in _CLEAR_HOOKS:
        try:
            hook()
        except Exception:
            pass

    if "PYTEST_CURRENT_TEST" in os.environ:
        return

    # Invalidate matching disk cache files
    try:
        from core import track_record
        cdir = os.path.dirname(os.path.abspath(track_record.DB_PATH))
        for fname in os.listdir(cdir):
            if not (fname.startswith("_") and fname.endswith("_cache.json")):
                continue
            base = fname[1:-11]
            if not names:
                if any(base.startswith(k) for k in keep):
                    continue
                try:
                    os.remove(os.path.join(cdir, fname))
                except Exception:
                    pass
            else:
                if any(base.startswith(n) for n in names):
                    try:
                        os.remove(os.path.join(cdir, fname))
                    except Exception:
                        pass
    except Exception:
        pass


def _disk_cache_mtime(db_path):
    """Return latest modification timestamp across SQLite DB and non-empty WAL."""
    mtimes = _sqlite_mtimes(db_path)
    return max(mtimes) if mtimes else 0


_DISK_REFRESHING: set[str] = set()
_DISK_REFRESH_LOCK = threading.Lock()


def _notify_clear_hooks(fn_name=None):
    for fn in _CLEAR_HOOKS:
        try:
            try:
                fn(fn_name)
            except TypeError:
                fn()
        except Exception:
            pass


def _evict_fn_cache(*fn_names):
    targets = set(fn_names)
    for k in [ck for ck in _CACHE if ck and ck[0] in targets]:
        _CACHE.pop(k, None)


def _ta_stats_sig(db_path):
    """Lightweight 0.2ms signature for `ta_signal_stats` (changes only on `ta_scan.py`)."""
    import sqlite3
    try:
        con = sqlite3.connect(db_path)
        try:
            row = con.execute("SELECT max(scanned_at), count(*) FROM ta_signal_stats").fetchone()
            return f"{row[0]}:{row[1]}" if row else "empty"
        finally:
            con.close()
    except Exception:
        return None


def _ta_live_sig(db_path):
    """Lightweight ~1ms indexed signature for `ta_signal_stats` + matured `ta_signal_log`."""
    import sqlite3
    try:
        con = sqlite3.connect(db_path)
        try:
            r1 = con.execute("SELECT max(scanned_at), count(*) FROM ta_signal_stats").fetchone()
            r2 = con.execute("SELECT max(rowid), max(date) FROM ta_signal_log").fetchone()
            r3 = con.execute("SELECT max(date) FROM prediction_log WHERE correct IS NOT NULL").fetchone()
            return f"{r1[0] if r1 else ''}:{r1[1] if r1 else 0}:{r2[0] if r2 else 0}:{r2[1] if r2 else ''}:{r3[0] if r3 else ''}"
        finally:
            con.close()
    except Exception:
        return None


def _load_disk_cache(cache_file, db_path, *, sig=None, refresh_fn=None, fn_name=None, allow_stale=True):
    """Load persisted JSON cache with universal non-blocking stale-while-revalidate.

    When `sig` is provided, validity is checked against `sig` instead of raw DB `mtime`
    so unrelated writes to `market.db` never invalidate static scan summaries.
    When a previous snapshot exists on disk with an older `mtime`/`sig`, returns the
    snapshot immediately (<5ms) and schedules a serialized, idle-aware background
    refresh (`max_workers=1`) so HTTP requests never contend for the Python GIL.
    Pass `allow_stale=False` when the signature changes rarely (e.g. weekly TA scans)
    and callers must see the updated timestamp immediately on the first load.
    """
    if "PYTEST_CURRENT_TEST" in os.environ or getattr(_TLS, "recomputing_disk", False):
        return None
    try:
        if not os.path.exists(cache_file) or not os.path.exists(db_path):
            return None
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "payload" not in data:
            return None
        want = sig if sig is not None else _disk_cache_mtime(db_path)
        have = data.get("sig") if sig is not None else data.get("mtime")
        if have == want:
            return data["payload"]
        if not allow_stale:
            return None

        call_ctx = getattr(_TLS, "current_call", None)
        eff_fn = refresh_fn
        eff_name = fn_name or (call_ctx[3] if call_ctx else None)
        if eff_fn is None and call_ctx is not None:
            raw_fn, c_args, c_kwargs, _ = call_ctx
            eff_fn = lambda: raw_fn(*c_args, **c_kwargs)

        if eff_fn is not None and _SWR_ENABLED:
            # In low-RAM desktop mode, avoid spawning full pandas/scipy SWR rebuilds
            # on startup when a usable snapshot is already on disk.
            if (
                os.environ.get("ATRATUS_LOW_RAM") == "1"
                and "PYTEST_CURRENT_TEST" not in os.environ
                and eff_name in _HEAVY_SWR_FNS
            ):
                try:
                    age_s = time.time() - os.path.getmtime(cache_file)
                    if age_s < 604800.0:
                        return data["payload"]
                except OSError:
                    pass
            norm = os.path.normcase(os.path.abspath(cache_file))
            with _DISK_REFRESH_LOCK:
                should_start = norm not in _DISK_REFRESHING
                if should_start:
                    _DISK_REFRESHING.add(norm)
            if should_start:
                def _bg():
                    try:
                        # Yield GIL while the user is actively clicking pages
                        for _ in range(10):
                            gap = time.monotonic() - _LAST_HTTP_TS
                            if gap >= 1.2:
                                break
                            time.sleep(max(0.15, 1.2 - gap))
                        _TLS.recomputing_disk = True
                        try:
                            fresh = eff_fn()
                        finally:
                            _TLS.recomputing_disk = False
                        if fresh is not None:
                            if eff_name in ("latest_signals", "session_split"):
                                _evict_fn_cache(eff_name, "resolved_signals")
                            elif eff_name:
                                _evict_fn_cache(eff_name)
                            _notify_clear_hooks(eff_name)
                    except Exception:
                        pass
                    finally:
                        with _DISK_REFRESH_LOCK:
                            _DISK_REFRESHING.discard(norm)
                        trim_process_memory(min_gap_s=15.0)
                        trim_process_memory(min_gap_s=15.0)
                _submit_swr(_bg)
            return data["payload"]
    except Exception:
        pass
    return None


def _save_disk_cache(cache_file, db_path, payload, *, sig=None):
    try:
        mtime = _disk_cache_mtime(db_path) if os.path.exists(db_path) else 0
        tmp_file = f"{cache_file}.{threading.get_ident()}.tmp"
        rec = {"mtime": mtime, "payload": payload}
        if sig is not None:
            rec["sig"] = sig
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        os.replace(tmp_file, cache_file)
    except Exception:
        pass


def _compute_global_regime(path, cache_file):
    try:
        from regime_detector import get_global_regime
        res = get_global_regime()
    except Exception:
        res = dict(_REGIME_FALLBACK)
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(300, stale_ok=True)
def global_regime(db_path=None):
    """Global market regime dict; safe default on any failure."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_global_regime_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_global_regime(path, cache_file), fn_name="global_regime"
    )
    if cached is not None:
        return cached
    return _compute_global_regime(path, cache_file)


def _compute_latest_signals(path, cache_file):
    from core import track_record
    res = track_record.latest_signals(db_path=path)
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(30, stale_ok=True, db_keyed=True)
def latest_signals(db_path=None):
    """Cached latest signals for web pages with non-blocking disk SWR."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_latest_signals_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_latest_signals(path, cache_file), fn_name="latest_signals"
    )
    if cached is not None:
        return cached
    return _compute_latest_signals(path, cache_file)


def resolve_session_signal(asset, session_timing_map, session_assets_map,
                           fallback_signal=None, fallback_prob=None):
    """Resolve primary signal, badge, actionable status and probability from
    the cross-sectional session models and session timing policy."""
    st = session_timing_map.get(asset) or {}
    sa = session_assets_map.get(asset) or {}
    today_calls = sa.get("today", [])
    day_call = next((c for c in today_calls if c.get("target") == "day"), None) or (today_calls[0] if today_calls else None)

    act = st.get("action") or ""
    pos = st.get("pos", 0)

    if act.startswith("ENTER:+1"):
        primary_sig = "BUY"
        badge = "ENTER LONG"
        actionable = True
        prob = 0.65
    elif act.startswith("ENTER:-1"):
        primary_sig = "SELL"
        badge = "ENTER SHORT"
        actionable = True
        prob = 0.35
    elif act == "HOLD":
        primary_sig = "BUY" if pos > 0 else "SELL"
        badge = f"HOLD {'LONG' if pos > 0 else 'SHORT'}"
        actionable = True
        prob = 0.65 if pos > 0 else 0.35
    elif act == "EXIT":
        primary_sig = "WAIT"
        badge = "EXIT"
        actionable = False
        prob = 0.50
    else:
        if day_call:
            mkt = sa.get("market")
            if mkt and "q" in day_call:
                from core import session_split as ss

                use_ord_rules = bool(ss._research_config().get("ordinary_rules"))
                if use_ord_rules:
                    hc_sig = day_call["side"] if day_call.get("side") in ("BUY", "SELL") else "WAIT"
                    used_q = float(day_call["q"])
                    if hc_sig == "WAIT":
                        for alt_c in today_calls:
                            if alt_c is day_call or "q" not in alt_c:
                                continue
                            if alt_c.get("side") in ("BUY", "SELL"):
                                hc_sig = alt_c["side"]
                                used_q = float(alt_c["q"])
                                break
                else:
                    hc_sig = ss.high_conviction_side(
                        mkt,
                        day_call.get("target", "day"),
                        day_call["q"],
                        strong=day_call.get("strong", 0),
                        side=day_call.get("side"),
                    )
                    used_q = float(day_call["q"])
                    if hc_sig == "WAIT":
                        for alt_c in today_calls:
                            if alt_c is day_call or "q" not in alt_c:
                                continue
                            alt_sig = ss.high_conviction_side(
                                mkt,
                                alt_c.get("target", "day"),
                                alt_c["q"],
                                strong=alt_c.get("strong", 0),
                                side=alt_c.get("side"),
                            )
                            if alt_sig in ("BUY", "SELL"):
                                hc_sig = alt_sig
                                used_q = float(alt_c["q"])
                                break
                if hc_sig == "WAIT" and fallback_signal in ("BUY", "SELL"):
                    hc_sig = fallback_signal
                primary_sig = hc_sig
                badge = hc_sig
                actionable = hc_sig in ("BUY", "SELL")
                if hc_sig in ("BUY", "SELL"):
                    prob = used_q if used_q is not None else fallback_prob
                else:
                    prob = float(used_q) if "q" in day_call else (float(day_call["conf"]) if day_call.get("conf") is not None else 0.50)
            else:
                primary_sig = day_call.get("side", "WAIT")
                badge = primary_sig
                actionable = bool(day_call.get("strong"))
                prob = float(day_call["conf"]) if day_call.get("conf") is not None else None
        else:
            primary_sig = fallback_signal or "WAIT"
            badge = fallback_signal or "FLAT"
            actionable = False
            prob = fallback_prob

    if (act.startswith("ENTER:") or act in ("HOLD", "EXIT")) and day_call and day_call.get("q") is not None:
        prob = float(day_call["q"])

    all_calls = int(sa.get("calls") or 0)
    all_correct = int(sa.get("correct") or 0)
    all_acc = sa.get("acc")
    strong_calls = int(sa.get("strong_calls") or 0)
    strong_correct = int(sa.get("strong_correct") or 0)
    strong_acc = (strong_correct / strong_calls) if strong_calls else None

    if st.get("held"):
        s_calls = int(st["held"])
        s_correct = int(st.get("hits") or 0)
        s_acc = s_correct / s_calls
    elif strong_calls:
        s_calls = strong_calls
        s_correct = strong_correct
        s_acc = strong_acc
    else:
        s_calls = all_calls
        s_correct = all_correct
        s_acc = all_acc

    return {
        "primary_sig": primary_sig,
        "badge": badge,
        "actionable": actionable,
        "prob": prob,
        "session_action": act,
        "session_label": st.get("label", ""),
        "session_pos": pos,
        "session_held": st.get("held", 0),
        "session_net_bp": st.get("net_bp"),
        "session_hits": st.get("hits", 0),
        "session_calls": s_calls,
        "session_correct": s_correct,
        "session_acc": s_acc,
        "session_all_calls": all_calls,
        "session_all_correct": all_correct,
        "session_all_acc": all_acc,
        "session_strong_calls": strong_calls,
        "session_strong_correct": strong_correct,
        "session_strong_acc": strong_acc,
        "day_call": day_call,
        "today_calls": today_calls,
    }


@ttl_cache(1800, stale_ok=True, db_keyed=True)
def resolved_signals(db_path=None):
    """Latest signals with cross-sectional session timing and consensus resolved.
    Unified canonical signals for radar, /api/signals and asset cards."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    raw = [dict(s) for s in latest_signals(path)]
    try:
        sess = session_split(path) or {}
    except Exception:
        sess = {}
    st_map = (sess.get("timing") or {}).get("assets") or {}
    sa_map = sess.get("assets") or {}

    for s in raw:
        asset = s["asset"]
        s["legacy_signal"] = s.get("signal")
        s["legacy_prob"] = s.get("probability")

        res = resolve_session_signal(
            asset, st_map, sa_map,
            fallback_signal=s.get("signal"),
            fallback_prob=s.get("probability"),
        )
        s["session_action"] = res["session_action"]
        s["session_label"] = res["session_label"]
        s["session_pos"] = res["session_pos"]
        s["session_held"] = res["session_held"]
        s["session_net_bp"] = res["session_net_bp"]
        s["session_hits"] = res["session_hits"]
        s["session_calls"] = res["session_calls"]
        s["session_correct"] = res["session_correct"]
        s["session_acc"] = res["session_acc"]
        s["session_all_calls"] = res["session_all_calls"]
        s["session_all_correct"] = res["session_all_correct"]
        s["session_all_acc"] = res["session_all_acc"]
        s["session_strong_calls"] = res["session_strong_calls"]
        s["session_strong_correct"] = res["session_strong_correct"]
        s["session_strong_acc"] = res["session_strong_acc"]

        s["signal"] = res["primary_sig"]
        s["action_badge"] = res["badge"]
        s["actionable"] = res["actionable"]
        if res["prob"] is not None:
            s["probability"] = res["prob"]

        today_calls = (sa_map.get(asset) or {}).get("today") or []
        ss_dates = [str(c.get("date") or "")[:10] for c in today_calls if c.get("date")]
        if ss_dates:
            ss_dt = max(ss_dates)
            if ss_dt > str(s.get("date") or "")[:10]:
                s["date"] = ss_dt
                s["for_date"] = track_record.next_session(ss_dt, asset)

    # Hide stale predictions older than 14 calendar days relative to the latest universe bar
    # (e.g. excluded macro gauges or delisted/unupdated tickers lingering in prediction_log).
    from datetime import datetime, timedelta
    valid_dates = []
    for s in raw:
        d_str = str(s.get("date") or "")[:10]
        if len(d_str) == 10:
            try:
                valid_dates.append(datetime.strptime(d_str, "%Y-%m-%d").date())
            except ValueError:
                pass
    if valid_dates:
        cutoff = max(valid_dates) - timedelta(days=10)
        fresh = []
        for s in raw:
            d_str = str(s.get("date") or "")[:10]
            try:
                if len(d_str) == 10 and datetime.strptime(d_str, "%Y-%m-%d").date() < cutoff:
                    continue
            except ValueError:
                pass
            fresh.append(s)
        raw = fresh

    return raw


def _compute_price_sparks(assets_tuple, days, path, cache_file):
    from core import track_record
    res = track_record.price_series_many(list(assets_tuple), days=days, db_path=path)
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def price_sparks(assets_tuple, days=30, db_path=None):
    """Cached price series for sparklines with non-blocking disk SWR."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_price_sparks_{days}_cache.json")
    cached = _load_disk_cache(
        cache_file,
        path,
        refresh_fn=lambda: _compute_price_sparks(assets_tuple, days, path, cache_file),
        fn_name="price_sparks",
    )
    if cached is not None and isinstance(cached, dict) and len(cached) >= len(assets_tuple):
        return cached
    return _compute_price_sparks(assets_tuple, days, path, cache_file)


def _compute_stale_assets(max_age_days, path, cache_file):
    from core import track_record
    res = track_record.stale_assets(max_age_days=max_age_days, db_path=path)
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(300, stale_ok=True)
def stale_assets(max_age_days: int = 7, db_path=None):
    """Cached stale assets list for web pages with non-blocking disk SWR."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_stale_assets_cache.json")
    cached = _load_disk_cache(
        cache_file,
        path,
        refresh_fn=lambda: _compute_stale_assets(max_age_days, path, cache_file),
        fn_name="stale_assets",
    )
    if cached is not None:
        return cached
    return _compute_stale_assets(max_age_days, path, cache_file)


# status to the part of the gauge it may occupy; the inputs move the needle inside
_REGIME_BAND = {
    "CRISIS": (0, 20),
    "RISK-OFF": (20, 40),
    "SIDEWAYS": (40, 60),
    "RISK-ON": (60, 100),
}


def regime_score(regime):
    """Map a regime dict to a 0-100 bull/bear gauge score.

    The status picks the band, a blend of VIX and the S&P 500 distance to its
    SMA50/SMA200 (percent) picks the point inside it, so the needle moves day to
    day while the colour still agrees with the label. Missing inputs fall back to
    the fixed per-status value.
    """
    status = regime.get("status")
    band = _REGIME_BAND.get(status)
    vix = regime.get("vix_value")
    gap50, gap200 = regime.get("sp500_gap50"), regime.get("sp500_gap200")
    if band is None or vix is None or gap50 is None or gap200 is None:
        return _REGIME_SCORE.get(status, 50)
    trend = max(0.0, min(100.0, 50.0 + 5.0 * gap50 + 2.5 * gap200))
    raw = 0.5 * _vix_greed(vix) + 0.5 * trend
    lo, hi = band
    return round(max(lo, min(hi, raw)))


@ttl_cache(120)
def market_breadth():
    """Counts of BUY/SELL/WAIT across the latest signal per asset."""
    try:
        if "PYTEST_CURRENT_TEST" in os.environ:
            from core import track_record
            signals = track_record.latest_signals()
        else:
            signals = resolved_signals() or latest_signals()
    except Exception:
        signals = []
    counts = {"BUY": 0, "SELL": 0, "WAIT": 0}
    for s in signals:
        sig = s.get("signal")
        if sig in counts:
            counts[sig] += 1
    counts["total"] = len(signals)
    counts["actionable"] = counts["BUY"] + counts["SELL"]
    return counts


@ttl_cache(300, stale_ok=True)
def top_leaderboard(days=30, limit=8):
    """Top assets by live accuracy (records); empty list on no data."""
    try:
        import performance_tracker as pt
        df = pt.get_leaderboard(days=days)
        if df is None or df.empty:
            return []
        return df.head(limit).to_dict("records")
    except Exception:
        return []


@ttl_cache(300)
def leaderboard_chance(days=30):
    """{"board", "perfect", "coin"}: the 100% count beside a coin's."""
    try:
        import performance_tracker as pt
        return pt.leaderboard_chance(pt.get_leaderboard(days=days))
    except Exception:
        return None


# sp500 trend to greed contribution (0 = fear, 100 = greed)
_SP500_TREND_SCORE = {
    "BULLISH": 85, "ABOVE BOTH SMAs": 70, "MIXED": 50,
    "BELOW BOTH SMAs": 30, "BEARISH": 15, "UNKNOWN": 50,
}


def _vix_greed(vix_value):
    """Low VIX = greed, high VIX = fear. Maps VIX ~12 to ~92, ~30 to ~28."""
    if vix_value is None:
        return 50.0
    return max(0.0, min(100.0, 100.0 - (vix_value - 12.0) * 4.0))


def sentiment_score(regime, breadth):
    """Fear/Greed score 0-100 (0 = extreme fear, 100 = extreme greed).

    Blends three cheap, available inputs: VIX (volatility), the S&P 500 trend
    (momentum), and signal breadth (share of BUY vs SELL across the radar).
    """
    vix = _vix_greed(regime.get("vix_value"))
    trend = _SP500_TREND_SCORE.get(regime.get("sp500_trend"), 50)
    buy = breadth.get("BUY", 0)
    sell = breadth.get("SELL", 0)
    breadth_score = (buy / (buy + sell) * 100.0) if (buy + sell) else 50.0
    return round(0.40 * vix + 0.35 * trend + 0.25 * breadth_score)


def sentiment_label(score):
    """Fear/Greed band label for a 0-100 score."""
    if score < 25:
        return "Extreme Fear"
    if score < 45:
        return "Fear"
    if score < 55:
        return "Neutral"
    if score < 75:
        return "Greed"
    return "Extreme Greed"


@ttl_cache(300, stale_ok=True)
def market_sentiment():
    """Composite Fear/Greed reading plus the components that drove it."""
    regime = global_regime()
    breadth = market_breadth()
    score = sentiment_score(regime, breadth)
    return {
        "score": score,
        "label": sentiment_label(score),
        "vix": regime.get("vix_value"),
        "vix_level": regime.get("vix_level"),
        "sp500_trend": regime.get("sp500_trend"),
        "buy": breadth.get("BUY", 0),
        "sell": breadth.get("SELL", 0),
    }


def gauge_zone(score):
    """CSS modifier for the semicircle gauge: green / amber / red by score.

    Higher is better for both the bull/bear regime gauge and the greed/fear
    gauge, so the colour bands point the same way on each.
    """
    if score >= 60:
        return ""       # green: bullish / greed
    if score >= 35:
        return "g-warn"  # amber: neutral
    return "g-bad"       # red: bearish / fear


@ttl_cache(900, stale_ok=True)
@ttl_cache(1800, stale_ok=True)
def sector_momentum(weeks=4, db_path=None):
    """Per-sector momentum records (score, trend, best/worst); empty on failure.
    Persisted to disk cache keyed on market.db modification time for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_sector_momentum_{weeks}_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        import sector_rotation as sr
        df = sr.get_sector_momentum(weeks=weeks)
        res = [] if df is None or df.empty else df.to_dict("records")
    except Exception:
        res = []
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def rel_model(db_path=None):
    """{"rows": {asset: {h: newest model-rank row}}, "record": {h: forward record},
    "synergy": timing x rank journal}; empty on failure.
    Persisted to disk cache keyed on market.db modification time for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_rel_model_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        from core import hybrid_rank as hr
        from core import rel_model as rm
        with hr.bars_memo():
            res = {"rows": rm.latest(), "record": rm.record_summary(), "synergy": rm.synergy()}
    except Exception:
        res = {"rows": {}, "record": {}, "synergy": {"rows": [], "current": {}}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def hybrid_rank(db_path=None):
    """{"groups": {grp: newest ranking rows}, "record": forward record, "recent": last scored rows};
    empty on failure.
    Persisted to disk cache keyed on market.db modification time for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_hybrid_rank_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        from core import hybrid_rank as hr
        with hr.bars_memo():
            s = hr.scored()
            recent = [] if s.empty else s.sort_values("date").tail(60).iloc[::-1].to_dict("records")
            res = {"groups": hr.latest(), "record": hr.record_summary(), "recent": recent, "meta": hr._meta()}
    except Exception:
        res = {"groups": {}, "record": {}, "recent": [], "meta": None}
    _save_disk_cache(cache_file, path, res)
    return res



def _compute_session_split(path, cache_file):
    try:
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(path)) as con:
            has_table = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_split_log'").fetchone()
        if not has_table:
            return {"calls": [], "record": {}, "recent": [], "meta": None, "assets": {}, "timing": {}, "split": {},
                    "vs_old": [], "confluence": {"signals": [], "high_conviction": [], "market_storm": False, "total": 0}}
    except Exception:
        return {"calls": [], "record": {}, "recent": [], "meta": None, "assets": {}, "timing": {}, "split": {},
                "vs_old": [], "confluence": {"signals": [], "high_conviction": [], "market_storm": False, "total": 0}}

    try:
        from core import confluence_engine, session_timing
        from core import hybrid_rank as hr
        from core import session_split as ss
        with hr.bars_memo():
            s = ss.scored(path)
            recent = [] if s.empty else s.sort_values("date").tail(60).iloc[::-1].to_dict("records")
            every = ss.scored(path, table=ss.TABLE_ALL)
            rec = ss.record_summary(path, scored_df=s) or {}
            if not every.empty and "right" in every.columns:
                rec = dict(rec)
                rec["all_calls"] = len(every)
                rec["all_correct"] = int(every["right"].sum())
                rec["all_missed"] = int(len(every) - every["right"].sum())
                rec["all_acc"] = float(every["right"].mean())
                rec["all_base"] = float(every["base"].mean()) if "base" in every.columns else 0.5
                rec["all_edge"] = float(rec["all_acc"] - rec["all_base"])
                rec["all_days"] = int(every["date"].nunique()) if "date" in every.columns else 0
                ev_buy = every[every["side"] == "BUY"] if "side" in every.columns else every.iloc[0:0]
                ev_sell = every[every["side"] == "SELL"] if "side" in every.columns else every.iloc[0:0]
                rec["all_buy_calls"] = len(ev_buy)
                rec["all_buy_acc"] = float(ev_buy["right"].mean()) if len(ev_buy) else None
                rec["all_sell_calls"] = len(ev_sell)
                rec["all_sell_acc"] = float(ev_sell["right"].mean()) if len(ev_sell) else None
            res = {"calls": ss.latest(path), "record": rec, "recent": recent, "meta": ss._meta(),
                   "assets": ss.by_asset(path, scored_df=every), "timing": session_timing.summary(path),
                   "split": session_timing.split(path), "vs_old": ss.vs_old(path, scored_df=every),
                   "confluence": {"signals": [], "high_conviction": [], "market_storm": False, "total": 0}}
            _save_disk_cache(cache_file, path, res)
            try:
                res["confluence"] = confluence_engine.get_high_conviction_confluence(path, sessions_data=res)
                _save_disk_cache(cache_file, path, res)
            except Exception:
                pass
    except Exception:
        res = {"calls": [], "record": {}, "recent": [], "meta": None, "assets": {}, "timing": {}, "split": {},
               "vs_old": [], "confluence": {"signals": [], "high_conviction": [], "market_storm": False, "total": 0}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True, db_keyed=True)
def session_split(db_path=None):
    """{"calls": newest calls per rule, "record": forward record, "recent": last scored calls,
    "assets": {asset: per-asset calls and correct / missed}}; empty on failure.
    Persisted to disk cache with stale-while-revalidate for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_session_split_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_session_split(path, cache_file), fn_name="session_split"
    )
    if cached is not None:
        return cached
    return _compute_session_split(path, cache_file)


def _compute_vol_regime(path, cache_file):
    try:
        from core import hybrid_rank as hr
        from core import vol_regime as vr
        with hr.bars_memo():
            res = {"latest": vr.latest(), "record": vr.record_summary()}
    except Exception:
        res = {"latest": {"rows": [], "counts": {}, "date": None}, "record": {}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def vol_regime(db_path=None):
    """{"latest": newest day's roughest assets + regime counts, "record": forward record}; empty on failure.
    Persisted to disk cache keyed on market.db modification time with non-blocking SWR."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_vol_regime_cache.json")
    cached = _load_disk_cache(
        cache_file,
        path,
        refresh_fn=lambda: _compute_vol_regime(path, cache_file),
        fn_name="vol_regime",
    )
    if cached is not None:
        return cached
    return _compute_vol_regime(path, cache_file)


@ttl_cache(1800, stale_ok=True)
def rel_strength(db_path=None):
    """{"rows": {asset: ranking row} of the newest stored month, "paper": record,
    "sizes": {grp: book size}}; empty on failure. Changes once a month, so the long
    ttl costs nothing.
    Persisted to disk cache keyed on market.db modification time for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_rel_strength_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        from core import rel_strength as rs
        res = {"rows": rs.latest(), "paper": rs.paper(), "sizes": rs.sizes()}
    except Exception:
        res = {"rows": {}, "paper": {"months": [], "total": None}, "sizes": {}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(900, stale_ok=True)
def sector_heatmap(weeks=8, db_path=None):
    """Sector-by-week return matrix shaped for an ECharts heatmap.

    Returns {xLabels, yLabels, data: [[x, y, value], ...], min, max, colorMin, colorMax, unit}
    with a symmetric full range (min/max) and outlier-resistant colour range (colorMin/colorMax)
    so extreme Volatility swings do not flatten equity/bond sector contrast.
    Persisted to disk cache keyed on market.db modification time for instant startup.
    """
    empty = {"xLabels": [], "yLabels": [], "data": [], "min": -1, "max": 1,
             "colorMin": -1, "colorMax": 1, "unit": "%"}
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_sector_heatmap_v2_{weeks}_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        import numpy as np
        import pandas as pd

        import sector_rotation as sr
        df = sr.get_sector_returns(weeks=weeks)
        if df is None or df.empty:
            return empty
        week_cols = [c for c in df.columns if c != "Sector"]
        sectors = df["Sector"].tolist()
        data = []
        abs_vals = []
        vmax = 1.0
        for si in range(len(df)):
            for xi, col in enumerate(week_cols):
                v = df.iloc[si][col]
                if not pd.isna(v):
                    fv = round(float(v), 2)
                    data.append([xi, si, fv])
                    av = abs(fv)
                    abs_vals.append(av)
                    vmax = max(vmax, av)
        if len(abs_vals) >= 16:
            cmax = float(np.clip(np.percentile(abs_vals, 90), 2.5, 8.0))
        else:
            cmax = vmax
        res = {
            "xLabels": week_cols,
            "yLabels": sectors,
            "data": data,
            "min": round(-vmax, 2),
            "max": round(vmax, 2),
            "colorMin": round(-cmax, 2),
            "colorMax": round(cmax, 2),
            "unit": "%",
        }
    except Exception:
        res = empty
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(600, stale_ok=True)
def correlation_stress(window=20):
    """Market stress from average absolute pairwise correlation, with a gauge score.

    High average |correlation| = everything tightly coupled = systemic stress (red);
    low = dispersed = healthy (green), so the gauge colour is inverted relative to
    the bull/bear gauge.
    """
    try:
        import correlation_alert as ca
        s = ca.get_stress_indicator() if window == 20 else ca.get_stress_indicator(window=window)
        avg = s.get("avg_corr") or 0.0
        score = round(max(0.0, min(1.0, avg)) * 100)
        zone = "g-bad" if score >= 55 else "g-warn" if score >= 38 else ""
        return {**s, "score": score, "zone": zone, "window": window}
    except Exception:
        return {"avg_corr": None, "avg_signed": None, "label": "no data",
                "score": 0, "zone": "", "window": window}


@ttl_cache(600, stale_ok=True)
def correlation_heatmap(window=20):
    """Key-pairs correlation matrix shaped for an ECharts heatmap (range -1..1)."""
    empty = {"xLabels": [], "yLabels": [], "data": [], "min": -1, "max": 1, "isCorr": True}
    try:
        import pandas as pd

        import correlation_alert as ca
        df = ca.get_key_pairs_matrix() if window == 20 else ca.get_key_pairs_matrix(window=window)
        if df is None or df.empty:
            return empty
        labels = list(df.columns)
        data = []
        for yi in range(len(labels)):
            for xi in range(len(labels)):
                v = df.iloc[yi, xi]
                if not pd.isna(v):
                    data.append([xi, yi, round(float(v), 2)])
        return {
            "xLabels": labels,
            "yLabels": labels,
            "data": data,
            "min": -1,
            "max": 1,
            "isCorr": True,
            "window": window,
        }
    except Exception:
        return empty


@ttl_cache(600, stale_ok=True)
def correlation_alerts():
    """Key-pair correlation shifts (20d vs 60d): CONVERGING / DIVERGING / STABLE."""
    try:
        import correlation_alert as ca
        return ca.get_correlation_alerts() or []
    except Exception:
        return []


def current_model_version():
    """Feature-space id of the model generation writing predictions now."""
    from core.features import feature_version
    return feature_version()


@ttl_cache(1800, stale_ok=True, db_keyed=True)
def accuracy_timeseries(window=7):
    """Rolling accuracy over time for Session Split (primary) and legacy generations.

    {"session": [...], "current": [...], "all": [...]} where each list holds
    {date, rolling_acc, predictions_count} records.
    Persisted to disk cache keyed on market.db modification time for instant startup.
    """
    from core import track_record
    path = track_record.DB_PATH
    cache_file = os.path.join(
        os.path.dirname(os.path.abspath(path)),
        f"_accuracy_timeseries_{int(window)}_cache.json",
    )
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    res = {"session": [], "current": [], "all": []}
    try:
        from core import session_split as ss
        s = ss.scored()
        if s is not None and not s.empty:
            daily = (
                s.groupby("date")["right"]
                .agg(correct="sum", calls="count")
                .sort_index()
            )
            cum_c = daily["correct"].cumsum()
            cum_n = daily["calls"].cumsum()
            res["session"] = [
                {
                    "date": str(dt_idx),
                    "rolling_acc": float(c / n) if n else 0.0,
                    "predictions_count": int(n),
                }
                for dt_idx, c, n in zip(daily.index, cum_c, cum_n)
            ]
    except Exception:
        pass
    try:
        import performance_tracker as pt
        from core.features import feature_version
        df_cur = pt.get_accuracy_history(window=window, model_version="session_v4")
        if df_cur is None or df_cur.empty:
            df_cur = pt.get_accuracy_history(window=window, model_version=feature_version())
        if df_cur is not None and not df_cur.empty:
            res["current"] = df_cur.to_dict("records")
        df_all = pt.get_accuracy_history(window=window, model_version=None)
        if df_all is not None and not df_all.empty:
            res["all"] = df_all.to_dict("records")
    except Exception:
        pass
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(300)
def guru_latest(limit=200, db_path=None):
    """Latest Guru Council verdict per asset from guru_log, by council_pct desc.

    Reads guru_log directly (like track_record reads prediction_log); empty list
    if the table is missing.
    """
    import sqlite3
    path = db_path or os.path.join(os.path.dirname(__file__), os.pardir, "market.db")
    try:
        con = sqlite3.connect(path)
        try:
            rows = con.execute(
                "SELECT g.asset, g.date, g.council_verdict, g.council_pct, "
                "g.lynch_score, g.buffett_score, g.graham_score, g.munger_score, "
                "g.data_source, g.correct_5d FROM guru_log g "
                "JOIN (SELECT asset, MAX(date) d FROM guru_log GROUP BY asset) m "
                "ON g.asset = m.asset AND g.date = m.d "
                "ORDER BY g.council_pct DESC"
            ).fetchall()
        finally:
            con.close()
    except Exception:
        return []
    out = []
    for r in rows[:limit]:
        out.append({"asset": r[0], "date": r[1], "verdict": r[2], "pct": r[3],
                    "lynch": r[4], "buffett": r[5], "graham": r[6], "munger": r[7],
                    "source": r[8], "correct_5d": r[9]})
    return out


@ttl_cache(60)
def guru_for_asset(asset, db_path=None):
    """Latest Guru Council verdict for a single asset from guru_log; None if absent."""
    import sqlite3
    path = db_path or os.path.join(os.path.dirname(__file__), os.pardir, "market.db")
    try:
        con = sqlite3.connect(path)
        try:
            row = con.execute(
                "SELECT asset, date, council_verdict, council_pct, "
                "lynch_score, buffett_score, graham_score, munger_score, "
                "data_source, correct_5d FROM guru_log WHERE asset = ? "
                "ORDER BY date DESC LIMIT 1",
                (asset,)
            ).fetchone()
        finally:
            con.close()
    except Exception:
        return None
    if not row:
        return None
    return {"asset": row[0], "date": row[1], "verdict": row[2], "pct": row[3],
            "lynch": row[4], "buffett": row[5], "graham": row[6], "munger": row[7],
            "source": row[8], "correct_5d": row[9]}


@ttl_cache(600)
def guru_accuracy(days=180, horizon="60d"):
    """Council + per-guru forward accuracy from the guru_log track record.

    Defaults to the 60-day value horizon (and a wide window): the Guru Council is
    long-term value analysis, so 1d/5d accuracy measures the wrong thing.
    """
    res = {"council": None, "individual": {}}
    try:
        import guru_tracker as gt
        res["council"] = gt.get_guru_accuracy(days=days, horizon=horizon)
        res["individual"] = gt.get_guru_individual_accuracy(days=days, horizon=horizon)
    except Exception:
        pass
    return res


@ttl_cache(300)
def models_health():
    """Model fleet health summary (counts, average age, best/worst)."""
    try:
        import model_health as mh
        return mh.get_health_summary()
    except Exception:
        return {}


@ttl_cache(300)
def models_stale(max_age_days=30, limit=20):
    """Models flagged for retraining (oldest first); empty on failure."""
    try:
        import model_health as mh
        rows = mh.get_stale_models(max_age_days=max_age_days)
        return rows[:limit] if rows else []
    except Exception:
        return []


_NEWS_REFRESHING = False


def _news_cache_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_news_digest_cache.json")


def _refresh_news_disk_cache():
    global _NEWS_REFRESHING
    try:
        from news_analyzer import fetch_authority_digest
        items = fetch_authority_digest(max_per_source=5, lang_filter="all",
                                       category_filter="all", fetch_summaries=False)
        if items:
            tmp = _news_cache_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"ts": time.time(), "items": items}, fh, ensure_ascii=False, default=str)
            os.replace(tmp, _news_cache_path())
            cache_clear("news_digest")
    except Exception:
        pass
    finally:
        _NEWS_REFRESHING = False


@ttl_cache(1200, stale_ok=True)
def news_digest(lang="all", category="all", limit=40):
    """Ranked authority news digest (console parity); empty list on failure.

    Disk-cached for 30 min with non-blocking stale-while-revalidate so opening
    /news never stalls on live RSS network latency.
    """
    global _NEWS_REFRESHING
    use_disk = "PYTEST_CURRENT_TEST" not in os.environ
    cpath = _news_cache_path()
    if use_disk and os.path.exists(cpath):
        try:
            with open(cpath, encoding="utf-8") as fh:
                blob = json.load(fh)
            age = time.time() - float(blob.get("ts", 0))
            items = blob.get("items") or []
            has_lang = all("lang" in x for x in items) if items else False
            if items and (lang == "all" or has_lang):
                if age > 1800 and not _NEWS_REFRESHING:
                    _NEWS_REFRESHING = True
                    threading.Thread(target=_refresh_news_disk_cache, name="news-refresh", daemon=True).start()
                if lang != "all":
                    items = [x for x in items if str(x.get("lang", "")).lower() == lang.lower()]
                if category != "all":
                    items = [x for x in items if str(x.get("category", "")).lower() == category.lower()]
                return items[:limit]
        except Exception:
            pass
    try:
        from news_analyzer import fetch_authority_digest
        all_items = fetch_authority_digest(max_per_source=5, lang_filter="all",
                                           category_filter="all",
                                           fetch_summaries=False)
        if use_disk and all_items:
            try:
                tmp = cpath + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"ts": time.time(), "items": all_items}, fh, ensure_ascii=False, default=str)
                os.replace(tmp, cpath)
            except Exception:
                pass
        items = all_items
        if lang != "all":
            items = [x for x in items if str(x.get("lang", "")).lower() == lang.lower()]
        if category != "all":
            items = [x for x in items if str(x.get("category", "")).lower() == category.lower()]
        return items[:limit]
    except Exception:
        return []


@ttl_cache(60, stale_ok=True)
def intraday_last_bars():
    """Latest 1H bar per asset from intraday.db, cached 60s to avoid per-request full scans."""
    try:
        import intraday_fetch
        return intraday_fetch.last_bars()
    except Exception:
        return {}


@ttl_cache(1800, stale_ok=True)
def ta_today_counts(dates_key):
    """Cached TA signal counts for /today. Keyed on `(ta_stats_sig, dates_digest)`."""
    import hashlib

    from core import track_record
    path = track_record.DB_PATH
    digest = hashlib.sha1(repr(dates_key).encode("utf-8")).hexdigest()[:12]
    cache_file = os.path.join(
        os.path.dirname(os.path.abspath(path)),
        f"_ta_today_counts_{digest}_cache.json",
    )
    sig = f"{_ta_stats_sig(path)}:{digest}"
    cached = _load_disk_cache(cache_file, path, sig=sig, fn_name="ta_today_counts")
    if cached is not None:
        return cached
    try:
        from core.ta import live as ta_live
        res = ta_live.today_counts(dates=dict(dates_key))
    except Exception:
        res = {}
    _save_disk_cache(cache_file, path, res, sig=sig)
    return res


def _call_with_version(fn, model_version):
    if model_version:
        try:
            return fn(model_version=model_version)
        except TypeError:
            pass
    return fn()


@ttl_cache(1800, stale_ok=True, db_keyed=True)
def performance_extras(model_version=None):
    """Cached SQLite summaries for /performance (meta shadow, levels, HAR range, recs)."""
    import performance_tracker
    from core import track_record
    path = track_record.DB_PATH
    suf = f"_{model_version}" if model_version else ""
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_performance_extras{suf}_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached
    out = {}
    for key, fn, fallback in (
        ("meta_shadow", lambda: performance_tracker.meta_shadow_report(days=30), {"rows": 0}),
        ("levels", performance_tracker.level_summary, {"issued": 0}),
        ("har", lambda: _call_with_version(performance_tracker.range_summary, model_version), {"n": 0}),
        ("recs", performance_tracker.recommendation_summary, {"n": 0, "rows": []}),
    ):
        try:
            out[key] = fn()
        except Exception:
            out[key] = fallback
    _save_disk_cache(cache_file, path, out)
    return out


@ttl_cache(1800, stale_ok=True, db_keyed=True)
def accuracy_panels(model_version=None):
    """Cached SQLite evidence panels for /performance (calibration, by_asset, level_outcomes, generations)."""
    import performance_tracker as pt
    from core import experience, track_record
    path = track_record.DB_PATH
    suf = f"_{model_version}" if model_version else ""
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_accuracy_panels{suf}_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached
    out = {"calibration": [], "by_asset": [], "generations": [],
           "level_outcomes": {"rows": []},
           "panel_errors": []}
    for key, call in (("calibration", lambda: _call_with_version(pt.calibration, model_version)),
                      ("by_asset", lambda: _call_with_version(pt.accuracy_by_asset, model_version)),
                      ("level_outcomes", pt.level_outcomes),
                      ("generations", experience.generations)):
        try:
            out[key] = call()
        except Exception:
            out["panel_errors"].append(key)
    _save_disk_cache(cache_file, path, out)
    return out


def tail_regime(value, soft_cap, hard_cap):
    """Tail-risk band for a tail rank, mirroring risk_manager's gates.

    normal:   below the soft cap (full size)
    elevated: above the soft cap (risk_manager shrinks position size)
    extreme:  above the hard cap (risk_manager blocks new entries, both sides)
    """
    if value is None:
        return "na"
    if value > hard_cap:
        return "extreme"
    if value > soft_cap:
        return "elevated"
    return "normal"


@ttl_cache(300)
def taleb_for_asset(asset):
    """Latest Taleb tail-risk index for one asset, or None if too little data."""
    try:
        from core import features, track_record
        closes = [r["close"] for r in track_record.price_series(asset, days=120)]
        return features.latest_taleb_risk(closes)
    except Exception:
        return None


def intraday_quotes(asset):
    """The card's reach quotes for one asset, in journal shape, or [].

    Deliberately NOT ttl_cached: the journal writes once per session and a
    cached row from a different call would be stored under today's date.
    """
    try:
        from datetime import UTC, datetime, timedelta

        from core import intraday_card
        from intraday_fetch import load, load_tz
        since = (datetime.now(UTC) - timedelta(days=90)).strftime("%Y-%m-%d")
        try:
            bars = load(asset, since=since)
        except TypeError:
            bars = load(asset)
        return intraday_card.reach_quotes(asset, bars, load_tz(asset))
    except Exception:
        return []


@ttl_cache(1800, stale_ok=True)
def intraday_for_asset(asset):
    """Today's intraday levels and the odds of reaching them, or a status.

    Loads only the last 90 days of hourly bars (uses the (asset, ts) PK index)
    instead of scanning two full years from intraday.db.
    """
    try:
        from datetime import UTC, datetime, timedelta

        from core import intraday_card
        from intraday_fetch import load, load_tz
        since = (datetime.now(UTC) - timedelta(days=90)).strftime("%Y-%m-%d")
        try:
            bars = load(asset, since=since)
        except TypeError:
            bars = load(asset)
        return intraday_card.intraday_for_asset(asset, bars, load_tz(asset))
    except Exception:
        return {"status": "unavailable", "session": None, "upper": None,
                "lower": None, "cutoff": None}


@ttl_cache(1800, stale_ok=True)
def vol_storm_map(db_path=None):
    """Latest forward 5d storm probability {asset: prob} from vol_regime table."""
    import sqlite3
    from contextlib import closing

    from core import track_record
    from core import vol_regime as vr

    path = db_path or track_record.DB_PATH
    try:
        with closing(sqlite3.connect(path)) as con:
            rows = con.execute(
                f"SELECT asset, prob FROM {vr.TABLE} "
                f"WHERE date = (SELECT max(date) FROM {vr.TABLE})"
            ).fetchall()
        return {str(a): float(p) for a, p in rows if p is not None}
    except Exception:
        return {}


def _storm_prob_for_asset(asset, db_path=None):
    """Latest forward 5d storm probability from vol_regime, or None if unavailable."""
    return (vol_storm_map(db_path=db_path) or {}).get(asset)


def regime_flags(asset, taleb=None, side=None, allow_fetch=True):
    """(taleb_hi, risky) for one asset, the two conditions a levels policy reads.

    Uses calibrated EWMA+range tail_rank (0..1) combined with directional tail
    and forward vol_regime storm probability when available, compared against
    core.levels.TALEB_HI (0.80).
    """
    import config
    from core import features
    from core.levels import TALEB_HI

    downside = upside = None
    if taleb is None and allow_fetch:
        dt = directional_tail_for_asset(asset)
        taleb = dt.get("tail_rank")
        downside = dt.get("downside_rank")
        upside = dt.get("upside_rank")
    storm = _storm_prob_for_asset(asset)
    eff_tail = features.composite_tail_risk(
        taleb, storm_prob=storm, side=side,
        downside_rank=downside, upside_rank=upside,
    )
    groups = ("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC", "CRYPTO")
    risky = any(asset in config.ASSET_TYPES.get(g, []) for g in groups)
    return bool(eff_tail is not None and eff_tail > TALEB_HI), risky


# Bars behind a tail rank: a year of scale plus about five years to rank against.
TAIL_HISTORY_BARS = 1500


@ttl_cache(300)
def directional_tail_for_asset(asset):
    """Overall, downside (left-tail) and upside (right-tail) ranks (0-1) for one asset."""
    try:
        from core import features, track_record
        bars = track_record.ohlc_series(asset, days=TAIL_HISTORY_BARS)
        if bars:
            return features.directional_tail_ranks(
                [r["close"] for r in bars],
                high=[r["high"] for r in bars],
                low=[r["low"] for r in bars],
            )
        closes = [r["close"] for r in
                  track_record.price_series(asset, days=TAIL_HISTORY_BARS)]
        return features.directional_tail_ranks(closes)
    except Exception:
        return {"tail_rank": None, "downside_rank": None, "upside_rank": None}


@ttl_cache(300)
def tail_for_asset(asset):
    """Tail rank (0-1) for one asset, or None if too little history."""
    return directional_tail_for_asset(asset).get("tail_rank")


@ttl_cache(600, stale_ok=True)
def market_tail_stress(db_path=None, cutoff: float = 0.85):
    """Cross-sectional share (0-1) of the universe currently in high tail stress."""
    idx = tail_index(db_path=db_path) or {}
    vals = [float(v) for v in idx.values() if v is not None]
    if not vals:
        return 0.0
    return sum(1 for v in vals if v > cutoff) / len(vals)


# ponytail: fixed cut points for "wider/calmer than usual"; fit them on the logged
# actual_range (performance_tracker.range_summary) once a few weeks exist.
RANGE_WIDE, RANGE_CALM = 1.25, 0.80
# Mean |next close-to-close return| per unit of HAR typical range: median over
# 845 assets, two years, 0.58 (IQR 0.55-0.61), measured 2026-10-09.
ABS_MOVE_PER_RANGE = 0.58


def expected_move(p, typical):
    """(2p - 1) times the expected size of tomorrow's move: what a call at
    probability `p` is worth before costs, as a share of the close. Only as
    good as p, which live has not confirmed yet."""
    return (2 * p - 1) * ABS_MOVE_PER_RANGE * typical


def range_of(bars, moex=False):
    """Tomorrow's HAR range for one asset, set against its usual day.

    {typical, q90, ratio, regime}: typical/q90 as in core.levels.range_forecast,
    ratio = typical over the median true range of the last 60 bars, regime
    "wide" / "normal" / "calm". MOEX weekend bars are dropped first, as the
    forecast itself does. None under 22 bars."""
    import datetime as _dt
    import statistics

    from core import levels as levels_mod

    if moex:
        bars = [b for b in bars if _dt.date.fromisoformat(str(b["date"])[:10]).weekday() < 5]
    f = levels_mod.range_forecast(bars)
    if not f:
        return None
    rel = [tr / b["close"] for tr, b in zip(levels_mod._true_ranges(bars), bars) if b["close"]]
    usual = statistics.median(rel[-60:]) if rel else 0
    ratio = f["typical"] / usual if usual > 0 else None
    regime = (None if ratio is None else "wide" if ratio >= RANGE_WIDE
              else "calm" if ratio <= RANGE_CALM else "normal")
    return {"typical": f["typical"], "q90": f["q90"], "ratio": ratio, "regime": regime}


def _compute_range_index(path, cache_file):
    from config import FULL_ASSET_MAP, MOEX_ASSETS
    from core import track_record
    out = {}
    con = track_record._connect(path)
    try:
        for asset in FULL_ASSET_MAP:
            r = range_of(track_record.ohlc_series(asset, days=90, con=con),
                         moex=asset in MOEX_ASSETS)
            if r:
                out[asset] = r
    finally:
        con.close()
    _save_disk_cache(cache_file, path, out)
    return out


@ttl_cache(1800, stale_ok=True)
def range_index(db_path=None):
    """{asset: range_of(...)} for every asset with non-blocking disk SWR."""
    from core import track_record

    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_range_index_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_range_index(path, cache_file), fn_name="range_index"
    )
    if cached is not None:
        return cached
    return _compute_range_index(path, cache_file)


def _compute_tail_index(path, cache_file):
    from config import FULL_ASSET_MAP
    from core import features, track_record
    out = {}
    series = track_record.price_series_many(list(FULL_ASSET_MAP),
                                            days=TAIL_HISTORY_BARS,
                                            db_path=path)
    for asset in FULL_ASSET_MAP:
        try:
            out[asset] = features.tail_rank(
                [r["close"] for r in series.get(asset, [])])
        except Exception:
            out[asset] = None
    _save_disk_cache(cache_file, path, out)
    return out


@ttl_cache(1800, stale_ok=True)
def tail_index(db_path=None):
    """Tail rank per asset: {asset: float|None} with non-blocking disk SWR."""
    try:
        from core import track_record
    except Exception:
        return {}

    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_tail_index_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_tail_index(path, cache_file), fn_name="tail_index"
    )
    if cached is not None:
        return cached
    return _compute_tail_index(path, cache_file)


def _save_corr_npz(cache_file, db_path, corr):
    import numpy as np
    mtime = _disk_cache_mtime(db_path) if os.path.exists(db_path) else 0.0
    tmp_file = f"{cache_file[:-4]}.{threading.get_ident()}.tmp.npz"
    try:
        cols = np.asarray([str(c) for c in corr.columns], dtype=str)
        vals = corr.to_numpy(dtype=np.float32, copy=False)
        np.savez_compressed(tmp_file, cols=cols, vals=vals, mtime=np.array(float(mtime), dtype=np.float64))
        os.replace(tmp_file, cache_file)
    except Exception:
        try:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
        except Exception:
            pass


def _refresh_corr_npz(cache_file, path):
    from config import FULL_ASSET_MAP
    from portfolio import PortfolioManager
    pm = PortfolioManager(FULL_ASSET_MAP)
    corr = pm.get_correlation_matrix()
    if corr is not None and not corr.empty:
        _save_corr_npz(cache_file, path, corr)
    return corr


@ttl_cache(1800, stale_ok=True)
def portfolio_manager(db_path=None):
    """Cached PortfolioManager with its correlation matrix pre-warmed.

    Building the correlation matrix reads every asset's recent returns from
    market.db (read-only - safe while training runs, which never writes there),
    so it is cached 30 min and persisted to compressed .npz on disk with non-blocking SWR.
    Returns None if the manager cannot be built.
    """
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_portfolio_corr_cache.npz")
    try:
        import numpy as np
        import pandas as pd

        from config import FULL_ASSET_MAP
        from portfolio import PortfolioManager
        pm = PortfolioManager(FULL_ASSET_MAP)

        if "PYTEST_CURRENT_TEST" not in os.environ and os.path.exists(cache_file) and os.path.exists(path):
            try:
                with np.load(cache_file, allow_pickle=False) as z:
                    cols = [str(c) for c in z["cols"]]
                    vals = z["vals"].astype(np.float64, copy=False)
                    have_mt = float(z["mtime"])
                pm._corr_cache = pd.DataFrame(vals, index=cols, columns=cols)
                want_mt = float(_disk_cache_mtime(path))
                if have_mt != want_mt:
                    norm = os.path.normcase(os.path.abspath(cache_file))
                    with _DISK_REFRESH_LOCK:
                        should_start = norm not in _DISK_REFRESHING
                        if should_start:
                            _DISK_REFRESHING.add(norm)
                    if should_start:
                        def _bg():
                            try:
                                for _ in range(10):
                                    gap = http_idle_seconds()
                                    if gap >= 1.2:
                                        break
                                    time.sleep(max(0.15, 1.2 - gap))
                                corr = _refresh_corr_npz(cache_file, path)
                                if corr is not None and not corr.empty:
                                    _evict_fn_cache("portfolio_manager")
                                    _notify_clear_hooks("portfolio_manager")
                            except Exception:
                                pass
                            finally:
                                with _DISK_REFRESH_LOCK:
                                    _DISK_REFRESHING.discard(norm)
                        _submit_swr(_bg)
                return pm
            except Exception:
                pass

        corr = pm.get_correlation_matrix()
        if corr is not None and not corr.empty and "PYTEST_CURRENT_TEST" not in os.environ:
            _save_corr_npz(cache_file, path, corr)
        return pm
    except Exception:
        return None


@ttl_cache(180, stale_ok=True)
def top_movers(n=24):
    """Largest absolute 1-bar movers among assets that have a live signal, for
    the ticker tape: [{asset, signal, chg}]. Cached 3 min (reads recent prices
    per asset, read-only)."""
    try:
        from core import track_record
    except Exception:
        return []
    out = []
    sigs = track_record.latest_signals()
    series = track_record.price_series_many([s["asset"] for s in sigs], days=4)
    for s in sigs:
        try:
            ps = series.get(s["asset"], [])
            if len(ps) >= 2 and ps[-2]["close"]:
                chg = (ps[-1]["close"] - ps[-2]["close"]) / ps[-2]["close"]
                out.append({"asset": s["asset"], "signal": s.get("signal", "WAIT"),
                            "chg": round(chg, 4)})
        except Exception:
            continue
    out.sort(key=lambda x: abs(x["chg"]), reverse=True)
    return out[:n]


@ttl_cache(120)
def health():
    """Lightweight data-freshness snapshot for the header status LEDs:
    {data_date, age_days, models, live}. Cached 2 min."""
    import glob
    import os
    from datetime import datetime
    info = {"data_date": None, "age_days": None, "models": 0, "live": True}
    try:
        from core import track_record
        dates = [s.get("date") for s in track_record.latest_signals() if s.get("date")]
        if dates:
            info["data_date"] = max(dates)
            try:
                d = datetime.strptime(info["data_date"][:10], "%Y-%m-%d")
                info["age_days"] = (datetime.utcnow() - d).days
            except Exception:
                pass
    except Exception:
        pass
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        mdir = os.path.join(root, "models")
        active_pats = (
            os.path.join(mdir, "session_split", "*.pkl"),
            os.path.join(mdir, "session_split", "*.pt"),
            os.path.join(mdir, "session_split", "*.txt"),
            os.path.join(mdir, "hybrid_rank", "*.pkl"),
            os.path.join(mdir, "hybrid_rank", "*.pt"),
            os.path.join(mdir, "rl", "*.pt"),
            os.path.join(mdir, "vol_regime", "*.pkl"),
            os.path.join(mdir, "vol_regime", "*.txt"),
            os.path.join(mdir, "*_cb.cbm"),
        )
        info["models"] = sum(len(glob.glob(p)) for p in active_pats)
    except Exception:
        pass
    return info


def _tradeable(asset):
    """The whitelist/blacklist the paper trader already uses, so the sheet never
    lists an asset that is not actually traded."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(root, "auto_trader_config.json"),
                  encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        cfg = {}
    white, black = cfg.get("whitelist") or [], cfg.get("blacklist") or []
    if asset in black:
        return False
    return not white or asset in white



@ttl_cache(1800, stale_ok=True)
def signal_noise(db_path=None):
    """core.signal_noise.noise_report over the whole journal; None on failure.
    Reads every journal asset's closes for its noise band, about 18 s.
    Persisted to disk cache keyed on market.db modification time for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_signal_noise_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    try:
        from core import signal_noise as sn
        res = sn.noise_report(db_path=path)
        _save_disk_cache(cache_file, path, res)
        return res
    except Exception:
        return None


def _compute_recommendations(path, cache_file):
    try:
        import performance_tracker
        from core import recommendation
        from core.ta import live as ta_live
        from policy_status import forex_assets
        try:
            ta = ta_live.proven_events()
        except Exception:
            ta = {}
        res = recommendation.build_tickets(
            forex=forex_assets(), journal_record=performance_tracker.recommendation_records().get,
            ta_fn=lambda a: ta.get(a, []))
    except Exception:
        res = {}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def recommendations(db_path=None):
    """Every asset's recommendation ticket (core.recommendation). Heavy: it reads
    the whole journal and computes levels per asset, so it is cached, warmed at
    web startup, and refreshed asynchronously via stale-while-revalidate."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_recommendations_cache.json")
    cached = _load_disk_cache(
        cache_file, path, refresh_fn=lambda: _compute_recommendations(path, cache_file), fn_name="recommendations"
    )
    if cached is not None:
        return cached
    return _compute_recommendations(path, cache_file)


@ttl_cache(300, stale_ok=True)
def my_positions(equity=0.0, today=None):
    """What the account holds (the fills journal) and what each holding risks.

    The sheet below answers "where would a NEW trade go"; this answers the
    trader's own question about a trade already placed: entry, result so far,
    the stop measured from the real fill, the money that stop would cost from
    here, how many ordinary days of movement it sits away (HAR), and whether
    the size fits risk_per_trade. One row per open fill, signal or no signal.
    """
    from config import MOEX_ASSETS
    from core import fills as fills_mod
    from core import levels as levels_mod
    from core import track_record
    from risk_manager import RISK_CONFIG

    out = []
    for asset, fill in sorted(fills_mod.open_fills().items()):
        seg = fills_mod.segment_of(fill, today=today)
        side = seg["side"]
        entry, qty = float(fill["price"]), float(fill["qty"])
        bars = track_record.ohlc_series(asset, days=120)
        taleb_hi, risky = regime_flags(asset)
        lv = levels_mod.levels(bars, "BUY" if side > 0 else "SELL", segment=seg,
                               taleb_hi=taleb_hi, risky=risky)
        row = {"asset": asset, "side": side, "qty": qty, "entry": entry,
               "entry_date": fill["entry_date"], "held_days": seg["bars"],
               "close": lv["close"], "stop": lv["stop"], "trailing": lv["trailing"],
               "status": lv["status"],
               "pnl": None, "pnl_pct": None, "risk_to_stop": None,
               "risk_pct_equity": None, "stop_in_days": None, "typical": None,
               "fit_qty": None}
        close, stop = lv["close"], lv["stop"]
        if close:
            row["pnl"] = side * (close - entry) * qty
            row["pnl_pct"] = side * (close / entry - 1.0)
        if close and stop is not None:
            # From HERE to the stop, not from the entry: what is still at stake.
            gap = max(0.0, side * (close - stop))
            row["risk_to_stop"] = gap * qty
            if equity:
                row["risk_pct_equity"] = row["risk_to_stop"] / equity
                if gap > 0:
                    row["fit_qty"] = equity * RISK_CONFIG["risk_per_trade"] / gap
            f = levels_mod.range_forecast(bars, weekdays_only=asset in MOEX_ASSETS)
            if f and gap > 0:
                row["typical"] = f["typical"] * close
                row["stop_in_days"] = gap / row["typical"]
        out.append(row)
    return out


# Cached again 2026-10-09: 1a8da4d inserted my_positions between this decorator
# and levels_sheet, so the sheet lost it and /levels took 30-50 s on every visit.
@ttl_cache(300, stale_ok=True)
def levels_sheet(equity=0.0, db_path=None):
    """The trade-level sheet: one row per asset carrying an active signal.

    Lives here rather than in webapp.py to expose a unified snapshot
    sheet to the phone, and two copies of this assembly would drift into two
    different sets of prices.

    `equity` is the live book balance, not the configured starting number, so a
    size shrinks as the account draws down instead of being sized off the
    deposit forever. Zero means the account was never declared, and the caller
    shows percentages instead of money.
    Persisted to disk cache keyed on market.db modification time for instant startup.
    """
    from config import FULL_ASSET_MAP, MOEX_ASSETS
    from core import fills as fills_mod
    from core import levels as levels_mod
    from core import positions as positions_mod
    from core import timing_policy, track_record
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE
    from risk_manager import RISK_CONFIG, RiskManager

    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), f"_levels_sheet_{int(equity)}_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached

    # Resolved once per sheet, not per row: this is the reversibility guard, and
    # it must match the radar exactly or the two pages disagree about the same
    # asset. Only a DIVERGENCE is shown - the states where the policy agrees
    # with the signal carry no label, same rule as webapp._timing_badge.
    show_timing = timing_policy.timing_on() and timing_policy.load_policy() is not None

    # Precompute live risk multipliers once per sheet
    tail_map = {}
    stress_mult = 1.0
    dd_mult = 1.0
    try:
        tail_map = tail_index() or {}
        t_vals = [v for v in tail_map.values() if v is not None]
        if t_vals:
            hard_cap = float(RISK_CONFIG.get("tail_hard_rank", 0.85))
            mkt_stress = sum(1 for v in t_vals if v > hard_cap) / len(t_vals)
            if mkt_stress > float(RISK_CONFIG.get("market_stress_threshold", 0.30)):
                stress_mult = max(0.1, float(RISK_CONFIG.get("market_stress_scale", 0.50)))
        dd_mult = RiskManager().drawdown_scale
    except Exception:
        pass
    soft_rank = float(RISK_CONFIG.get("tail_soft_rank", 0.70))
    target_vol = float(RISK_CONFIG.get("target_annual_vol", 0.15))

    rows = []
    # One connection and one fills read for the whole sheet: a connection per
    # asset paid the ~13 ms schema parse 2000+ times (27 of 31 s, 2026-10-09).
    fills_open = fills_mod.open_fills()
    con = track_record._connect(path)
    for s in track_record.latest_signals(db_path=path):
        asset = s["asset"]
        # The side a trade would actually be placed on, not the raw call: the
        # sheet exists to be traded from, so a bar the policy sits out belongs
        # off it, and a position it is still holding belongs on it even after
        # today's signal went quiet.
        side = levels_mod.acting_side(s["signal"], asset, s.get("timing_action"), con=con)
        if not _tradeable(asset) or side not in ("BUY", "SELL"):
            continue
        history = track_record.ohlc_series(asset, days=250, con=con)
        bars = history[-60:]
        segment = None
        held = 0
        # asset_track is newest first and build_positions wants oldest first.
        # The open position is the LAST segment: `current` is the state card and
        # carries no start_date, so it cannot drive the trailing stop.
        track = track_record.asset_track(asset, limit=60, con=con)
        if track:
            segs = positions_mod.build_positions(list(reversed(track)))["segments"]
            if segs and segs[-1]["open"]:
                segment = segs[-1]
                held = segment["bars"]
        # A REAL fill outranks the reconstruction. The trailing stop is the best
        # close - k*ATR since the segment started, so a segment that starts on
        # the bar the signal turned prices a trade nobody took: the order was
        # placed by hand, on a later day, at a different price. Only an open
        # fill overrides; absent one, nothing changes.
        filled = fills_mod.segment_of(fills_open.get(asset))
        if filled:
            segment = filled
            held = filled["bars"]
        taleb_hi, risky = regime_flags(asset)
        is_fx = "=X" in str(FULL_ASSET_MAP.get(asset, ""))
        leg_cost = (FOREX_COMMISSION + FOREX_SLIPPAGE) if is_fx else (COMMISSION + SLIPPAGE)
        lv = levels_mod.levels(bars, side, segment=segment,
                               taleb_hi=taleb_hi, risky=risky,
                               asset=asset, leg_cost=leg_cost)
        if lv["status"] in ("unqualified_80", "low_vol_cost"):
            continue
        if lv["status"] == "ok" and lv.get("side"):
            lv["fill"] = levels_mod.fill_chance(
                history, lv["side"], lv["entry_low"] if lv["side"] > 0 else lv["entry_high"],
                weekdays_only=asset in MOEX_ASSETS)
        t_val = tail_map.get(asset)
        tail_mult = 1.0
        if t_val is not None and t_val > soft_rank and soft_rank < 1.0:
            tail_mult = max(0.25, 1.0 - 0.75 * (t_val - soft_rank) / (1.0 - soft_rank))
        vol_cap_pct = None
        if len(bars) >= 21:
            closes = [float(b["close"]) for b in bars[-21:] if b.get("close")]
            if len(closes) >= 21:
                rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
                        for i in range(1, len(closes)) if closes[i - 1] > 0]
                if len(rets) >= 15:
                    mean_r = sum(rets) / len(rets)
                    var_r = sum((r - mean_r) ** 2 for r in rets) / max(len(rets) - 1, 1)
                    ann_vol = (var_r ** 0.5) * (252.0 ** 0.5)
                    if ann_vol > 0:
                        vol_cap_pct = (target_vol * dd_mult * stress_mult) / ann_vol
        sz = levels_mod.size_for(lv["close"], lv["stop"], equity,
                                 RISK_CONFIG["risk_per_trade"],
                                 RISK_CONFIG["max_single_position"],
                                 tail_mult=tail_mult,
                                 stress_mult=stress_mult,
                                 dd_mult=dd_mult,
                                 vol_cap_pct=vol_cap_pct)
        # The sheet is what a trade is actually placed from: entry, stop and a
        # position size in money. A policy that would NOT take this trade has to
        # be visible right here, not only on the radar.
        badge = None
        if show_timing and s.get("timing_action"):
            text, is_div = timing_policy.display_label(s.get("timing_action"),
                                                       s.get("timing_reason"))
            badge = text if is_div else None
        # `side`, not the raw call: a position held through a quiet bar would
        # otherwise print WAIT beside a live entry and stop.
        # Which entry the stop was measured from travels with the row, because
        # the two answers differ and a reader cannot tell them apart by looking
        # at a price.
        rows.append({"asset": asset, "signal": side, "date": s["date"],
                     "held_days": held, "timing_badge": badge,
                     "entry_source": (segment or {}).get("source", "signal"),
                     "fill_price": (segment or {}).get("entry_price"),
                     **lv, **sz})
    con.close()
    rows.sort(key=lambda r: (r["status"] != "ok", r["asset"]))
    _save_disk_cache(cache_file, path, rows)
    return rows


@ttl_cache(300, stale_ok=True)
def levels_by_asset(db_path=None):
    """Lightweight map {asset: {entry_low, entry_high, stop, target, rr, signal, status}}
    derived from the cached levels_sheet() for quick display on /radar, /today, /intraday."""
    try:
        sheet = levels_sheet(0.0, db_path=db_path) or []
    except Exception:
        return {}
    out = {}
    for r in sheet:
        a = r.get("asset")
        if not a:
            continue
        out[a] = {
            "signal": r.get("signal"),
            "entry_low": r.get("entry_low"),
            "entry_high": r.get("entry_high"),
            "stop": r.get("stop"),
            "target": r.get("target"),
            "rr": r.get("rr"),
            "status": r.get("status"),
        }
    return out


@ttl_cache(300, stale_ok=True)
def levels_fact_record(limit=60, db_path=None):
    """Live fact reconciliation from level_log: current adopted policy vs all-time + recent trades."""
    empty_stats = {
        "closed": 0, "wins": 0, "losses": 0, "win_rate": None, "avg_ret": None,
        "open": 0, "no_entry": 0, "by_exit": {}, "by_side": {},
    }
    empty = {"policy_date": None, "current": dict(empty_stats),
             "all_time": dict(empty_stats), "recent": []}
    import sqlite3

    from core import levels as levels_mod
    from core import track_record
    path = db_path or track_record.DB_PATH
    if not os.path.exists(path):
        return empty
    try:
        pol_ev = levels_mod.policy_evidence() or {}
        policy_date = (pol_ev.get("adopted") or "")[:10] or None
    except Exception:
        policy_date = None

    def _agg(cur, where_sql="", params=()):
        row = cur.execute(
            f"""SELECT COUNT(*),
                       SUM(CASE WHEN ret_net > 0 THEN 1 ELSE 0 END),
                       AVG(ret_net)
                FROM level_log
                WHERE entered = 1 AND ret_net IS NOT NULL {where_sql}""",
            params,
        ).fetchone()
        closed = int(row[0] or 0)
        wins = int(row[1] or 0)
        losses = closed - wins
        win_rate = round(wins / closed * 100.0, 2) if closed else None
        avg_ret = round(float(row[2]) * 100.0, 2) if row[2] is not None else None

        op = int(cur.execute(
            f"SELECT COUNT(*) FROM level_log WHERE exit_reason IS NULL {where_sql}",
            params,
        ).fetchone()[0] or 0)
        ne = int(cur.execute(
            f"SELECT COUNT(*) FROM level_log WHERE exit_reason = 'no_entry' {where_sql}",
            params,
        ).fetchone()[0] or 0)

        by_exit = {}
        for er, cnt, avg_r in cur.execute(
            f"""SELECT exit_reason, COUNT(*), AVG(ret_net)
                FROM level_log
                WHERE entered = 1 AND ret_net IS NOT NULL AND exit_reason IS NOT NULL {where_sql}
                GROUP BY exit_reason""",
            params,
        ).fetchall():
            by_exit[str(er)] = {
                "count": int(cnt),
                "avg_ret": round(float(avg_r) * 100.0, 2) if avg_r is not None else None,
            }

        by_side = {}
        for sd, cnt, w_cnt, avg_r in cur.execute(
            f"""SELECT signal, COUNT(*),
                       SUM(CASE WHEN ret_net > 0 THEN 1 ELSE 0 END),
                       AVG(ret_net)
                FROM level_log
                WHERE entered = 1 AND ret_net IS NOT NULL {where_sql}
                GROUP BY signal""",
            params,
        ).fetchall():
            c_i = int(cnt or 0)
            w_i = int(w_cnt or 0)
            by_side[str(sd)] = {
                "count": c_i,
                "wins": w_i,
                "win_rate": round(w_i / c_i * 100.0, 1) if c_i else None,
                "avg_ret": round(float(avg_r) * 100.0, 2) if avg_r is not None else None,
            }

        return {
            "closed": closed,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "avg_ret": avg_ret,
            "open": op,
            "no_entry": ne,
            "by_exit": by_exit,
            "by_side": by_side,
        }

    try:
        with sqlite3.connect(path) as con:
            cur = con.cursor()
            has_tbl = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='level_log'"
            ).fetchone()
            if not has_tbl:
                return empty
            all_time = _agg(cur)
            if policy_date:
                current = _agg(cur, "AND date >= ?", (policy_date,))
            else:
                current = dict(all_time)

            rows = cur.execute(
                """SELECT date, asset, signal, entry_low, entry_high, entry_price,
                          stop, target, exit_date, exit_price, exit_reason,
                          bars_held, ret_net, entered
                   FROM level_log
                   WHERE exit_reason IS NULL
                      OR (entered = 1 AND ret_net IS NOT NULL)
                   ORDER BY CASE WHEN entered = 1 AND ret_net IS NOT NULL THEN 0 ELSE 1 END,
                            COALESCE(exit_date, date) DESC, date DESC
                   LIMIT ?""",
                (int(limit),),
            ).fetchall()
            recent = []
            for r in rows:
                ret_net = float(r[12]) if r[12] is not None else None
                entered = int(r[13] or 0)
                if entered == 1 and ret_net is not None:
                    hit = 1 if ret_net > 0 else 0
                else:
                    hit = None
                recent.append({
                    "date": r[0],
                    "asset": r[1],
                    "signal": r[2],
                    "entry_low": r[3],
                    "entry_high": r[4],
                    "entry_price": r[5],
                    "stop": r[6],
                    "target": r[7],
                    "exit_date": r[8],
                    "exit_price": r[9],
                    "exit_reason": r[10],
                    "bars_held": r[11],
                    "ret_net": ret_net,
                    "ret_pct": round(ret_net * 100.0, 2) if ret_net is not None else None,
                    "entered": entered,
                    "hit": hit,
                })
        return {
            "policy_date": policy_date,
            "current": current,
            "all_time": all_time,
            "recent": recent,
        }
    except Exception:
        return empty


def _compute_ta_live_summary(path, cache_file, sig):
    try:
        import performance_tracker
        res = performance_tracker.ta_live_summary()
        _save_disk_cache(cache_file, path, res, sig=sig)
        return res
    except Exception:
        return []


@ttl_cache(1800, stale_ok=True)
def ta_live_summary(db_path=None):
    """The Performance/TA page's live TA hit by family.
    Keyed on `(max_scanned_at, ta_signal_log count)` so unrelated DB writes do not invalidate it."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_ta_live_summary_cache.json")
    sig = _ta_live_sig(path)
    cached = _load_disk_cache(
        cache_file,
        path,
        sig=sig,
        refresh_fn=lambda: _compute_ta_live_summary(path, cache_file, sig),
        fn_name="ta_live_summary",
    )
    if cached is not None:
        return cached
    return _compute_ta_live_summary(path, cache_file, sig)


@ttl_cache(600, stale_ok=True)
def ta_asset_panel(asset, db_path=None):
    """Cached TA panel for a single asset's card (/asset/{asset})."""
    try:
        from core.ta import live as ta_live
        return ta_live.asset_panel(asset, db_path=db_path)
    except Exception:
        return None


def _compute_ta_summary(path, cache_file, sig):
    try:
        from core.ta import live as ta_live
        res = ta_live.universe_summary()
    except Exception:
        res = {"signals": [], "levels": [], "scanned_at": None}
    _save_disk_cache(cache_file, path, res, sig=sig)
    return res


@ttl_cache(1800, stale_ok=False, db_keyed=True)
def ta_summary():
    from core import track_record
    path = track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_ta_summary_cache.json")
    sig = _ta_stats_sig(path)
    cached = _load_disk_cache(
        cache_file,
        path,
        sig=sig,
        refresh_fn=lambda: _compute_ta_summary(path, cache_file, _ta_stats_sig(path)),
        fn_name="ta_summary",
        allow_stale=False,
    )
    if cached is not None:
        return cached
    return _compute_ta_summary(path, cache_file, sig)


def _rl_disk_sig(path):
    base_dir = os.path.dirname(os.path.abspath(path))
    base_mt = _disk_cache_mtime(path) if os.path.exists(path) else 0
    intra_p = os.path.join(base_dir, "intraday.db")
    # the tick writer touches intraday.db every few seconds: bucket it so it cannot churn the cache
    intra_mt = int(_disk_cache_mtime(intra_p) // 300) if os.path.exists(intra_p) else 0
    rl_st_p = os.path.join(base_dir, "models", "rl", "rl_status.json")
    rl_mt = int(os.path.getmtime(rl_st_p)) if os.path.exists(rl_st_p) else 0
    return f"{base_mt}:{intra_mt}:{rl_mt}"


def _compute_rl_recommendations(path, cache_file, sig=None):
    try:
        from core import rl_recommendations as rlr
        res = rlr.build_live_rl_recommendations(db_path=path)
    except Exception:
        res = {}
    if res:
        _save_disk_cache(cache_file, path, res, sig=sig)
    return res


@ttl_cache(1800, stale_ok=True, db_keyed=True)
def rl_recommendations(db_path=None):
    """Universal RL recommendations (DPG + Offline IQL + Intraday 1H Stopping)
    across EVERY asset in the project.
    Persisted to disk cache with stale-while-revalidate for instant startup."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_rl_recommendations_cache.json")
    sig = _rl_disk_sig(path)
    cached = _load_disk_cache(
        cache_file,
        path,
        sig=sig,
        refresh_fn=lambda: _compute_rl_recommendations(path, cache_file, sig=_rl_disk_sig(path)),
        fn_name="rl_recommendations",
    )
    if cached:
        return cached
    return _compute_rl_recommendations(path, cache_file, sig=sig)


def rl_for_asset(asset):
    """Universal RL recommendation dict for a single asset, or None."""
    return (rl_recommendations() or {}).get(asset)


def _compute_rl_status(path, cache_file):
    try:
        from core import rl_recommendations as rlr
        res = rlr.rl_status()
    except Exception:
        res = {"ready": False, "models": {"dpg": False, "iql": False, "intraday": False},
               "trained_at": None, "age_days": None, "stale": False, "meta": {}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(600, stale_ok=True)
def rl_status():
    """Freshness, readiness, and OOS metrics of the universal RL model suite."""
    from core import track_record
    path = track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_rl_status_cache.json")
    cached = _load_disk_cache(
        cache_file,
        path,
        refresh_fn=lambda: _compute_rl_status(path, cache_file),
        fn_name="rl_status",
    )
    if cached is not None:
        return cached
    return _compute_rl_status(path, cache_file)


def _compute_rl_accuracy(path, cache_file):
    try:
        from core import rl_recommendations as rlr
        res = rlr.rl_accuracy_report(db_path=path)
    except Exception:
        res = {"strong": {}, "all": {}, "dpg": {}, "iql": {}, "intraday": {}, "by_asset": {}}
    _save_disk_cache(cache_file, path, res)
    return res



@ttl_cache(1800, stale_ok=True)
def rl_accuracy(db_path=None):
    """Live & OOF accuracy summary across DPG, DoubleIQL, Strong Consensus, and 1H Stopping."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_rl_accuracy_cache.json")
    cached = _load_disk_cache(
        cache_file,
        path,
        refresh_fn=lambda: _compute_rl_accuracy(path, cache_file),
        fn_name="rl_accuracy",
    )
    if cached is not None:
        return cached
    return _compute_rl_accuracy(path, cache_file)


@ttl_cache(60, stale_ok=True)
def hourly_performance(cat="all", asset=None, days=30):
    """Aggregated Hit Rate %, Miss Rate %, and PnL productivity of hourly recommendations."""
    try:
        from core import hourly_tracker
        return hourly_tracker.hourly_performance_summary(cat=cat, asset=asset, days=days)
    except Exception:
        return {
            "total": 0, "evaluated": 0, "pending": 0, "hits": 0, "misses": 0,
            "hit_rate": 0.0, "miss_rate": 0.0, "mean_pnl_bp": 0.0, "total_pnl_bp": 0.0,
            "by_model": [], "by_cat": [], "top_assets": []
        }


@ttl_cache(60, stale_ok=True)
def hourly_recommendations(cat="all", outcome="all", asset=None, limit=120):
    """Latest hourly model recommendations with actual fact outcomes."""
    try:
        from core import hourly_tracker
        return hourly_tracker.latest_hourly_recommendations(limit=limit, cat=cat, outcome=outcome, asset=asset)
    except Exception:
        return []


def hourly_for_asset(asset, limit=20):
    """Hourly performance summary and recent hourly outcomes for an individual asset."""
    try:
        from core import hourly_tracker
        return hourly_tracker.hourly_record_for_asset(asset, limit=limit)
    except Exception:
        return {
            "summary": {"total": 0, "evaluated": 0, "pending": 0, "hits": 0, "misses": 0, "hit_rate": 0.0, "mean_pnl_bp": 0.0},
            "recent": [],
            "hit_rate": 0.0,
            "evaluated": 0,
            "mean_bp": 0.0
        }


@ttl_cache(300, stale_ok=True)
def confluence_signals(db_path=None):
    """High-conviction cross-model confluence signals combining session split, hybrid rank, vol regime, and 1H execution."""
    from core import track_record
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_confluence_signals_cache.json")
    cached = _load_disk_cache(cache_file, path)
    if cached is not None:
        return cached
    try:
        from core import confluence_engine
        res = confluence_engine.get_high_conviction_confluence(path)
    except Exception:
        res = {"signals": [], "high_conviction": [], "market_storm": False, "total": 0}
    _save_disk_cache(cache_file, path, res)
    return res


@ttl_cache(120, stale_ok=True, db_keyed=True)
def macro_stress(db_path=None):
    """Cached leading volatility term structure (VIX9D/VIX3M), credit/yields, crypto liquidity & MOEX RVI/RGBI."""
    from core import track_record
    from core import vol_regime as vr_mod
    path = db_path or track_record.DB_PATH
    cache_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_macro_stress_cache.json")
    try:
        if os.path.exists(cache_file) and time.time() - os.path.getmtime(cache_file) < 900:
            with open(cache_file, encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("db") == os.path.abspath(path):
                return rec["payload"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        res = vr_mod.leading_stress_summary(path)
    except Exception:
        return {"global": {"available": False}, "moex": {"available": False}}
    try:
        tmp = f"{cache_file}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"db": os.path.abspath(path), "payload": res}, f, default=str)
        os.replace(tmp, cache_file)
    except (OSError, TypeError, ValueError):
        pass
    return res


@ttl_cache(120, stale_ok=True, db_keyed=True)
def event_flow_maps(db_path=None):
    """Cached Event/Dividend Shield + FINRA short-crowding + Crypto Perp positioning maps."""
    from core import session_split as ss_mod
    from core import track_record
    path = db_path or track_record.DB_PATH
    events, finra, perp = {}, {}, {}
    try:
        import event_calendar_fetch
        events = event_calendar_fetch.load_event_map(db_path=path) or {}
    except Exception:
        events = {}
    try:
        finra = ss_mod.latest_finra_crowding(path) or {}
    except Exception:
        finra = {}
    try:
        import crypto_perp_fetch
        perp = crypto_perp_fetch.latest_crypto_perp(path) or {}
    except Exception:
        perp = {}
    return {"events": events, "finra": finra, "perp": perp}


def event_and_flow_for_asset(asset, market=None, db_path=None):
    """Fast O(1) lookup of Event/Dividend Shield and FINRA/Crypto Perp flow for one asset."""
    maps = event_flow_maps(db_path)
    a_up = str(asset or "").upper()
    mkt_up = str(market or "").upper()
    ev = {"event_risk": "NONE", "pead_window": False, "days_to_earnings": None, "days_to_exdiv": None, "note": ""}
    try:
        import event_calendar_fetch
        ev = event_calendar_fetch.event_for_asset(a_up, mkt_up, maps.get("events") or {})
    except Exception:
        pass
    flow_tag = ""
    flow_crowding = "NEUTRAL"
    f_info = (maps.get("finra") or {}).get(a_up)
    p_info = (maps.get("perp") or {}).get(a_up)
    if f_info:
        flow_crowding = f_info.get("crowding", "NEUTRAL")
        flow_tag = f"FINRA {flow_crowding} (z={f_info.get('z60', 0):+.1f}, sr={f_info.get('short_ratio', 0)*100:.0f}%)"
    elif p_info:
        flow_crowding = p_info.get("crowding", "NEUTRAL")
        fr_bp = p_info.get("funding_daily_bp")
        fr_s = f"{fr_bp:+.1f}bp" if fr_bp is not None else "n/a"
        flow_tag = f"PERP {flow_crowding} (fund {fr_s}, OI5d {p_info.get('oi_chg5_pct', 0):+.1f}%)"
    return {"event": ev, "flow_tag": flow_tag, "flow_crowding": flow_crowding}
