"""Class breadth: the share of a class's assets closing above their 200-day mean.

On 2006-2026 (t over years 3.7-5.7, same sign in both halves) breadth was
contrarian: after a broad sell-off the next 5-60 days ran stronger than usual.
Below 20% a 20-day short lost -3.5% / -7.3% (2006-15 / 2016-26) on US stocks
against -0.3% / -1.2% otherwise; EU stocks and EU indices the same way. RUS held
only in 2006-15, ETFs and commodities showed nothing, so only GATED classes are
blocked. `short_blocked` keeps NEW short entries out then; open shorts are left
to the policy. GTRADE_SHORT_BREADTH_GATE=0 turns the gate off.
"""
import datetime as dt
import os
import sqlite3
from contextlib import closing
from functools import lru_cache

GATED = ("US STOCKS", "EU STOCKS", "EU INDICES")
FLOOR = 0.20


def gate_on():
    return os.getenv("GTRADE_SHORT_BREADTH_GATE", "1").strip() != "0"


def _classes():
    import config
    from core import rel_strength
    out = {}
    for a, g in rel_strength.groups().items():
        if g in ("US STOCKS", "EU STOCKS", "RUS", "ETFS"):
            out.setdefault(g, []).append(a)
    out["EU INDICES"] = list(config.ASSET_TYPES["EU INDICES"])
    return out


def class_of(asset):
    import config
    if asset in config.ASSET_TYPES["EU INDICES"]:
        return "EU INDICES"
    return next((g for g, xs in _classes().items() if asset in xs), None)


@lru_cache(maxsize=2)
def _breadth(day, db_path):
    from core import rel_strength, track_record
    out = {}
    with closing(sqlite3.connect(db_path or rel_strength.DB_PATH)) as con:
        existing = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for g, assets in _classes().items():
            votes = []
            for a in assets:
                tbl = track_record._table_name(a)
                if tbl not in existing:
                    continue
                try:
                    # Fetch newest 230 rows only (dedup by YYYY-MM-DD keeping last) instead of 15y full table
                    raw = con.execute(
                        f'SELECT substr(Date, 1, 10), close FROM "{tbl}" '
                        f"WHERE close IS NOT NULL ORDER BY Date DESC LIMIT 230"
                    ).fetchall()
                except sqlite3.Error:
                    continue
                if len(raw) < 200:
                    continue
                dedup = {}
                for d_str, cl_v in reversed(raw):
                    if d_str:
                        dedup[d_str] = float(cl_v)
                if len(dedup) < 200:
                    continue
                dates_s = sorted(dedup.keys())
                tail_200 = [dedup[k] for k in dates_s[-200:]]
                last_dt = dt.date.fromisoformat(dates_s[-1])
                votes.append((last_dt, tail_200[-1] > (sum(tail_200) / 200.0)))
            if not votes:
                continue
            # stale tables (delisted, vendor gaps) would vote with an old close
            last = max(t for t, _ in votes)
            above = [v for t, v in votes if (last - t).days <= 7]
            if above:
                out[g] = {"share": sum(above) / len(above), "n": len(above),
                          "date": last.isoformat()}
    return out


def _compute_breadth(path, db_path, cache_file):
    _breadth.cache_clear()
    res = _breadth(dt.date.today().isoformat(), db_path)
    if cache_file:
        try:
            from core.dashboard import _save_disk_cache
            _save_disk_cache(cache_file, path, res)
        except Exception:
            pass
    return res


def breadth(db_path=None):
    """{class: {"share", "n", "date"}}, rebuilt once a day per process.
    Persisted to disk cache with non-blocking SWR for instant startup."""
    from core import rel_strength
    path = db_path or rel_strength.DB_PATH
    cache_file = None
    try:
        from core.dashboard import _load_disk_cache
        cache_file = os.path.join(os.path.dirname(os.path.abspath(path)), "_breadth_cache.json")
        cached = _load_disk_cache(
            cache_file,
            path,
            refresh_fn=lambda: _compute_breadth(path, db_path, cache_file),
        )
        if cached is not None:
            return cached
    except Exception:
        pass

    return _compute_breadth(path, db_path, cache_file)


def short_blocked(asset, db_path=None):
    """True when a new short in `asset` falls in a gated class after a broad sell-off."""
    if not gate_on():
        return False
    g = class_of(asset)
    if g not in GATED:
        return False
    b = breadth(db_path).get(g)
    return b is not None and b["share"] < FLOOR
