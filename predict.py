"""Console radar: loads champions and prints BUY/SELL/WAIT for all assets.

The scaler and calibrator are the saved ones; features and thresholds come
from the champion registry.
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GTRADE_NO_SWR", "1")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import pandas as pd
from sqlalchemy import create_engine

_TF_MOD = None


def _get_tf():
    """Lazy TensorFlow import: only needed by legacy neural radar, not run_sessions_radar."""
    global _TF_MOD
    if _TF_MOD is None:
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        try:
            tf.keras.config.enable_unsafe_deserialization()
        except Exception:
            pass
        _TF_MOD = tf
    return _TF_MOD


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

try:
    from config import FULL_ASSET_MAP, RADAR_GROUPS
except ImportError:
    sys.exit("config.py not found!")

from core.logger import get_logger

logger = get_logger("predict")

# Serving scans the whole map in one process, so config resolved the GLOBAL
# genome at import. An asset adopted onto a genome of its own needs ITS genome
# in force while its features are built, or its champion asks for columns that
# no longer exist and the asset is skipped - which is what happened to 211
# assets on 2026-09-05 after a global adoption changed the feature set.
try:
    import config as _config
    from core import adopted as _adopted

    _ADOPT_RECORD = getattr(_config, "_ADOPTED", None)
    _SERVE_KEYS = _adopted.serving_keys(
        _ADOPT_RECORD, getattr(_config, "ADOPTED_ENV_KEYS", []))
except Exception as _exc:  # never let this stop a scan
    print(f"[adopt] per-asset serving disabled: {_exc}")
    _ADOPT_RECORD, _SERVE_KEYS, _adopted = None, [], None

DB_PATH = os.path.join(BASE_DIR, "market.db")
engine = create_engine(f"sqlite:///{DB_PATH}")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REGISTRY_PATH = os.path.join(MODEL_DIR, "champion_registry.json")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "tuned_thresholds.json")


_GROUPS = RADAR_GROUPS  # single source: config.ASSET_TYPES

W = 62  # output width

_CLR = {"BUY": "\033[92m", "SELL": "\033[91m", "WAIT": "\033[90m"}
_RST = "\033[0m"


def _fmt_price(p):
    if p >= 10000:
        return f"{p:>12,.0f}"
    if p >= 100:
        return f"{p:>12,.2f}"
    if p >= 1:
        return f"{p:>12.3f}"
    if 0 < p < 0.01:
        return f"{p:>12.8f}"
    return f"{p:>12.5f}"


def _load_json(path):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    return {}


def _predict_asset(name, registry, thresholds):
    """Returns full scoring dict or None on failure.

    The dict contains: sig (gated), sig_raw, prob, prob_raw, price, mode,
    meta_prob, cb_prob, lstm_prob, gate_reason.

    sig_raw and prob_raw are the raw measurement stream (before gating);
    sig/prob are the gated values shown to the user.
    """
    table = name.lower().replace("^", "").replace(".", "").replace("-", "")
    cb_path = os.path.join(MODEL_DIR, f"{table}_cb.cbm")
    if not os.path.exists(cb_path):
        return None

    if _SERVE_KEYS:
        _adopted.apply_for(name, _ADOPT_RECORD, _SERVE_KEYS)

    try:
        from core.features import build_features
        from core.scoring import score_asset

        df_raw = pd.read_sql(f"SELECT * FROM {table}", engine,
                             index_col="Date", parse_dates=["Date"])
        df_raw.index = pd.to_datetime(df_raw.index).normalize()
        df_raw = df_raw[~df_raw.index.duplicated(keep='last')].sort_index()
        df, _skipped = build_features(df_raw, table, engine, keep_last=True)
        if len(df) < 50:
            return None
    except Exception as e:
        logger.warning("Feature engineering failed for %s: %s", table, e)
        return None

    reg_entry = registry.get(name)
    # Model scoring is shared with alert_bot.py through core.scoring so the two
    # serve paths cannot drift apart (see core/scoring.py).
    res = score_asset(df, name, table, reg_entry, thresholds, MODEL_DIR)
    if res:
        # The bar this prediction was scored from keys the journal, not the wall
        # clock. A morning run scores the US session from yesterday's close and
        # today's US bar does not exist until the evening, so clock-keyed rows
        # were dropped: no US or EU asset was logged 2026-09-04..09-11.
        res["bar_date"] = df_raw.index[-1].strftime("%Y-%m-%d")
        res["har"] = _range_forecast(df_raw, name)
    return res


def _range_forecast(df_raw, name):
    """HAR forecast of the NEXT bar's range from the bars the signal was scored on,
    with its ratio to the usual day: dashboard.range_of, the radar's own numbers
    (typical/q90 equal the asset card's). None when it cannot be formed."""
    from config import MOEX_ASSETS
    from core.dashboard import range_of

    tail = df_raw.tail(90)  # same window as dashboard.range_index
    try:
        bars = [{"date": d.strftime("%Y-%m-%d"), "high": float(r["high"]),
                 "low": float(r["low"]), "close": float(r["close"])}
                for d, r in tail.iterrows()]
        return range_of(bars, moex=name in MOEX_ASSETS)
    except (KeyError, TypeError, ValueError):
        return None


def _refresh_bars(names):
    """Fetch the daily and weekly bars of `names` only, before a scan of them.

    A per-asset scan on yesterday's bar would score the same bar the morning
    radar already logged, and log_prediction keeps one row per asset per bar,
    so without fresh bars the button would change nothing. The data engine's
    own per-asset fetchers are reused, which keeps its unfinished-session and
    vendor-gap guards. Other tables (macro, breadth) stay as the last full
    data update left them.
    """
    import data_engine

    for n in names:
        s = FULL_ASSET_MAP[n]
        _, daily, bars = data_engine._fetch_and_save_daily(n, s)
        _, weekly, _ = data_engine._fetch_and_save_weekly(n, s)
        line = f"{n}: +{bars} daily bar(s)"
        if daily == "ERR" or weekly == "ERR":
            line += ", fetch error"
        gaps = data_engine.VENDOR_GAPS.get(n)
        if gaps:
            line += ", vendor left " + ", ".join(f"{g:%Y-%m-%d}" for g in gaps) + " empty"
        # the web card reads this line back, so it keeps its prefix
        print(f"[fetch] {line}")


def _score_recommendations():
    """Resolve matured recommendation rows and finished hourly states. Never raises."""
    try:
        import performance_tracker
        performance_tracker.update_recommendation_outcomes()
        performance_tracker.update_rec_intraday_outcomes()
        performance_tracker.update_ta_outcomes()
    except Exception as e:
        logger.warning("Recommendation scoring failed: %s", e)


def _journal_recommendations(bar_dates):
    """Journal today's ticket of every asset this run logged, and only those.

    A ticket is dated by its asset's last journal row; an asset this run did not
    reach would otherwise be written under an old date with today's prices."""
    try:
        import performance_tracker
        from core import recommendation
        from core.ta import live as ta_live
        from policy_status import forex_assets
        try:
            ta = ta_live.proven_events()
        except Exception as e:
            logger.warning("TA events unavailable for the recommendation journal: %s", e)
            ta = {}
        tickets = recommendation.build_tickets(
            forex=forex_assets(), journal_record=performance_tracker.recommendation_records().get,
            ta_fn=lambda a: ta.get(a, []))
        performance_tracker.log_recommendations(
            {a: t for a, t in tickets.items() if bar_dates.get(a) == t.get("date")})
    except Exception as e:
        logger.warning("Log recommendations failed: %s", e)


def _ta_events(name, day):
    """Today's TA events of one asset, [(signal, side)], when its newest bar is `day`.
    Computed with the prediction (in the worker), since the full signal table costs
    about half a second an asset. Never raises."""
    try:
        import sqlite3
        from contextlib import closing

        import ta_scan
        from core.ta import live, signals
        from core.track_record import DB_PATH
        with closing(sqlite3.connect(DB_PATH)) as con:
            df = ta_scan._load_with_bench(con, name)
        if df is None or str(df.index[-1].date()) != day:
            return []
        vol = float((signals.prepare(df)["volume"] > 0).mean()) >= 0.9
        return [(e["signal"], e["side"]) for e in live.today_events(df, vol)]
    except Exception as e:
        logger.debug("TA events failed for %s: %s", name, e)
        return []


def _validated_ta_polarity_map(con):
    """Return `{(asset, signal, horizon): polarity}` for dual-half validated continuation (+1) and contrarian (-1) TA rules."""
    out = {}
    try:
        rows = con.execute(
            "SELECT asset, signal, horizon, proven, n, hits, n0, hits0, n1, hits1, family "
            "FROM ta_signal_stats WHERE COALESCE(family, '') != 'system'"
        ).fetchall()
    except Exception:
        return out
    for asset, sig, h, prov, n, hits, n0, hits0, n1, hits1, _fam in rows:
        h_i = int(h)
        if int(prov or 0) == 1:
            out[(asset, sig, h_i)] = 1
            continue
        n_v, n0_v, n1_v = int(n or 0), int(n0 or 0), int(n1 or 0)
        if n_v < 25 or n0_v < 8 or n1_v < 8:
            continue
        r_all = float(hits or 0) / n_v
        r0 = float(hits0 or 0) / n0_v
        r1 = float(hits1 or 0) / n1_v
        if r_all >= 0.62 and r0 >= 0.60 and r1 >= 0.60:
            out[(asset, sig, h_i)] = 1
        elif r_all <= 0.38 and r0 <= 0.38 and r1 <= 0.38:
            out[(asset, sig, h_i)] = -1
    return out


def _ta_rows(events, bar_dates, horizons, polarity_map=None):
    """Journal rows: validated events of logged assets with causal polarity calibration."""
    if polarity_map is not None:
        rows = []
        for asset, evs in events.items():
            if asset not in bar_dates:
                continue
            for sig, side in evs:
                for h in sorted(horizons.get(asset, {1, 5, 20})):
                    pol = polarity_map.get((asset, sig, int(h)))
                    if pol:
                        rows.append({"date": bar_dates[asset], "asset": asset, "signal": sig,
                                     "side": int(side) * pol, "horizon": int(h)})
        return rows
    return [{"date": bar_dates[asset], "asset": asset, "signal": sig, "side": side, "horizon": h}
            for asset, evs in events.items() if asset in bar_dates
            for sig, side in evs
            for h in sorted(horizons.get(asset, {1, 5, 20}))]


def _journal_ta_events(bar_dates, events):
    """Journal today's validated TA events of every asset this run logged. Never raises."""
    try:
        import sqlite3
        from contextlib import closing

        import performance_tracker
        from core.track_record import DB_PATH
        horizons = {}
        pol_map = None
        with closing(sqlite3.connect(DB_PATH)) as con:
            try:
                for a, h in con.execute("SELECT DISTINCT asset, horizon FROM ta_signal_stats"):
                    horizons.setdefault(a, set()).add(h)
                pol_map = _validated_ta_polarity_map(con)
            except sqlite3.Error:
                pol_map = None
        performance_tracker.log_ta_events(_ta_rows(events, bar_dates, horizons, polarity_map=pol_map))
    except Exception as e:
        logger.warning("Log TA events failed: %s", e)


def _eval_ta_chunk(args):
    """Evaluate validated TA signals for a chunk of assets in a worker process (bypasses Python GIL)."""
    db_path, chunk, tail_limit, bench_tables = args
    import sqlite3
    from contextlib import closing

    from core.ta import signals as ta_signals
    from core.ta.bench import benchmark_of, with_bench
    from core.ta.data_check import LEAK_LIMIT, monday_close_leak
    from core.ta.live import TAIL
    from core.track_record import _table_name

    rows_out = []
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)) as con_ro:
        con_ro.execute("PRAGMA cache_size = -16000")
        con_ro.execute("PRAGMA temp_store = MEMORY")
        bench_cache = {}
        for b in bench_tables:
            try:
                bdf = pd.read_sql(
                    f'SELECT * FROM (SELECT * FROM "{_table_name(b)}" ORDER BY Date DESC LIMIT {tail_limit}) '
                    "ORDER BY Date",
                    con_ro,
                )
                if not bdf.empty:
                    bdf.index = pd.to_datetime(bdf["Date"]).dt.normalize()
                    bdf = bdf[~bdf.index.duplicated(keep="last")]
                    if monday_close_leak(bdf) <= LEAK_LIMIT:
                        bench_cache[b] = bdf
            except Exception:
                continue

        for asset, day, sig_map in chunk:
            try:
                df = pd.read_sql(
                    f'SELECT * FROM (SELECT * FROM "{_table_name(asset)}" ORDER BY Date DESC LIMIT {tail_limit}) '
                    "ORDER BY Date",
                    con_ro,
                )
            except Exception:
                continue
            if df is None or df.empty:
                continue
            df.index = pd.to_datetime(df["Date"]).dt.normalize()
            df = df[~df.index.duplicated(keep="last")]
            if df.empty or str(df.index[-1].date()) != day:
                continue
            if "rs_index" in sig_map:
                b = benchmark_of(asset)
                if b and b in bench_cache:
                    df = with_bench(df, bench_cache[b])
            d = ta_signals.prepare(df.tail(TAIL))
            has_vol = float((d["volume"] > 0).mean()) >= 0.9
            for sig_name, h_pol_map in sig_map.items():
                s_obj = ta_signals.SIGNALS[sig_name]
                if s_obj.needs_volume and not has_vol:
                    continue
                try:
                    side = int(s_obj.fn(d).iloc[-1])
                except Exception:
                    side = 0
                if side:
                    for h, pol in sorted(h_pol_map.items()):
                        rows_out.append({
                            "date": day, "asset": asset, "signal": sig_name,
                            "side": side * pol, "horizon": h,
                        })
    return rows_out


def _journal_proven_ta_sessions(bar_dates):
    """Fast multi-process daily journaling of dual-half validated & proven non-system TA signals."""
    try:
        import sqlite3
        from concurrent.futures import ProcessPoolExecutor
        from contextlib import closing

        import performance_tracker
        from core.ta import signals as ta_signals
        from core.ta.bench import benchmark_of
        from core.ta.live import TAIL
        from core.track_record import DB_PATH

        by_asset = {}
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as con:
            pol_map = _validated_ta_polarity_map(con)
            if not pol_map:
                return
            for (asset, sig_name, horizon), pol in pol_map.items():
                if asset in bar_dates and sig_name in ta_signals.SIGNALS:
                    by_asset.setdefault(asset, {}).setdefault(sig_name, {})[int(horizon)] = int(pol)
            if not by_asset:
                return
            try:
                done_pairs = set(
                    con.execute(
                        "SELECT DISTINCT asset, date FROM ta_signal_log WHERE date >= date('now', '-7 days')"
                    ).fetchall()
                )
            except sqlite3.Error:
                done_pairs = set()

        items = [
            (asset, bar_dates[asset], sig_map)
            for asset, sig_map in by_asset.items()
            if (asset, bar_dates[asset]) not in done_pairs
        ]
        if not items:
            return
        tail_limit = int(TAIL) + 60
        needed_benches = sorted({
            benchmark_of(a)
            for a, _d, sm in items
            if "rs_index" in sm and benchmark_of(a)
        })

        n_cpu = os.cpu_count() or 4
        workers = min(10, max(2, n_cpu - 2), len(items))
        journal_rows = []
        if workers > 1 and len(items) >= 24 and "PYTEST_CURRENT_TEST" not in os.environ:
            chunks = [items[i::workers] for i in range(workers)]
            tasks = [(DB_PATH, ch, tail_limit, needed_benches) for ch in chunks if ch]
            with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
                for part in pool.map(_eval_ta_chunk, tasks):
                    if part:
                        journal_rows.extend(part)
        else:
            journal_rows = _eval_ta_chunk((DB_PATH, items, tail_limit, needed_benches))

        if journal_rows:
            performance_tracker.log_ta_events(journal_rows)
    except Exception as e:
        logger.debug("Fast TA journaling failed: %s", e)


_SCAN_STATE = {}


def _scan_init():
    from core import features
    features.cache_shared_reads()       # nine tables every asset reads, once per process
    _SCAN_STATE["registry"] = _load_json(REGISTRY_PATH)
    _SCAN_STATE["thresholds"] = _load_json(THRESHOLDS_PATH)


def _worker_init():
    """One TensorFlow thread a worker: the processes are the parallelism, and N workers
    each spreading over every core only fight for them."""
    try:
        tf = _get_tf()
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:        # the runtime already started: keep its threads
        pass
    _scan_init()


def _scan_one(name):
    """(name, scoring dict or None) of one asset, with its TA events attached. Runs in a
    worker process under --jobs; reads only, the parent journals."""
    if not _SCAN_STATE:
        _scan_init()
    res = _predict_asset(name, _SCAN_STATE["registry"], _SCAN_STATE["thresholds"])
    if res:
        res["ta_events"] = _ta_events(name, res["bar_date"])
    # three networks an asset stay in the Keras session otherwise: 3 GB by the last asset
    _get_tf().keras.backend.clear_session()
    return name, res


def _scan(names, jobs=1):
    """Yield (name, result) in the order of `names`. jobs > 1 scores assets in that many
    processes: loading an asset's networks is most of the run and uses one core."""
    if jobs <= 1 or len(names) < 2 * jobs:
        yield from map(_scan_one, names)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(jobs, initializer=_worker_init) as pool:
        yield from pool.map(_scan_one, names)


def _load_clean_move_context(con, existing_tbls, target_names, day_map):
    """Load causal breakout, trend, range quality, storm regime, and cross-model context for 80%+ precision."""
    import numpy as np

    ctx = {}
    mkt_r5_lists = {}
    mkt_r1_lists = {}
    hyb_q = {}
    rm5_q = {}
    storm_map = {}
    ta_side = {}

    if "hybrid_rank_log" in existing_tbls:
        try:
            for a, rk, n in con.execute(
                "SELECT h.asset, h.rank, h.n FROM hybrid_rank_log h "
                "JOIN (SELECT asset, MAX(date) AS md FROM hybrid_rank_log GROUP BY asset) m "
                "ON h.asset = m.asset AND h.date = m.md"
            ):
                hyb_q[str(a)] = 1.0 - float(int(rk or 1) - 1) / max(1.0, float(int(n or 1) - 1))
        except Exception:
            pass

    if "rel_model_log" in existing_tbls:
        try:
            for a, rk, n in con.execute(
                "SELECT r.asset, r.rank, r.n FROM rel_model_log r "
                "JOIN (SELECT asset, MAX(date) AS md FROM rel_model_log WHERE h = 5 GROUP BY asset) m "
                "ON r.asset = m.asset AND r.date = m.md WHERE r.h = 5"
            ):
                rm5_q[str(a)] = 1.0 - float(int(rk or 1) - 1) / max(1.0, float(int(n or 1) - 1))
        except Exception:
            pass

    if "vol_regime_log" in existing_tbls:
        try:
            for a, pr in con.execute(
                "SELECT v.asset, v.prob FROM vol_regime_log v "
                "JOIN (SELECT asset, MAX(date) AS md FROM vol_regime_log GROUP BY asset) m "
                "ON v.asset = m.asset AND v.date = m.md"
            ):
                if a and pr is not None:
                    storm_map[str(a)] = float(pr)
        except Exception:
            pass

    if "ta_signal_log" in existing_tbls:
        try:
            unique_days = sorted({pd.Timestamp(r.date).strftime("%Y-%m-%d") for r in day_map.values()})
            if unique_days:
                ph = ",".join("?" for _ in unique_days)
                for a, d_s, net_s in con.execute(
                    f"SELECT asset, date, SUM(side) FROM ta_signal_log "
                    f"WHERE date IN ({ph}) AND horizon IN (1, 5) GROUP BY asset, date",
                    unique_days,
                ):
                    if a and net_s:
                        ta_side[(str(a), str(d_s))] = int(net_s)
        except Exception:
            pass

    for nm in target_names:
        tbl = nm.lower().replace("^", "").replace(".", "").replace("-", "")
        if tbl not in existing_tbls:
            continue
        try:
            rows = con.execute(
                f'SELECT substr(Date, 1, 10), high, low, close FROM "{tbl}" WHERE close IS NOT NULL AND close > 0 '
                "ORDER BY Date DESC LIMIT 65"
            ).fetchall()
        except Exception:
            continue
        if not rows:
            continue
        last_bar_date = str(rows[0][0])[:10] if rows[0][0] else ""
        rows_asc = rows[::-1]
        closes = np.array([float(r[3]) for r in rows_asc], dtype=np.float64)
        highs = np.array([float(r[1]) if r[1] is not None else float(r[3]) for r in rows_asc], dtype=np.float64)
        lows = np.array([float(r[2]) if r[2] is not None else float(r[3]) for r in rows_asc], dtype=np.float64)
        c_now = float(closes[-1])
        h_now = float(highs[-1])
        l_now = float(lows[-1])
        m = len(closes)

        rsi2_val = 50.0
        if m >= 3:
            delta = np.diff(closes)
            up = np.maximum(delta, 0.0)
            dn = np.maximum(-delta, 0.0)
            au = float(up[0])
            ad = float(dn[0])
            for k in range(1, len(up)):
                au = 0.5 * au + 0.5 * float(up[k])
                ad = 0.5 * ad + 0.5 * float(dn[k])
            if ad > 1e-12:
                rsi2_val = float(100.0 - 100.0 / (1.0 + au / ad))
            elif au > 1e-12:
                rsi2_val = 100.0

        c_gt_sma20 = bool(c_now > float(closes[-20:].mean())) if m >= 20 else True
        c_gt_sma50 = bool(c_now > float(closes[-50:].mean())) if m >= 50 else c_gt_sma20
        brk_hi20 = bool(c_now > float(highs[-21:-1].max())) if m >= 22 else False
        brk_lo20 = bool(c_now < float(lows[-21:-1].min())) if m >= 22 else False
        r1 = float(closes[-1] / closes[-2] - 1.0) if m >= 2 and closes[-2] > 0 else 0.0
        r5 = float(closes[-1] / closes[-6] - 1.0) if m >= 6 and closes[-6] > 0 else 0.0
        ibs = float((c_now - l_now) / (h_now - l_now)) if h_now > l_now else 0.5
        hl_win = min(m, 20)
        hl_share20 = float(np.mean(highs[-hl_win:] > lows[-hl_win:])) if hl_win >= 5 else 1.0

        rets_abs = np.abs(np.diff(closes) / np.maximum(closes[:-1], 1e-12)) if m >= 2 else np.array([0.012])
        atr20 = float(rets_abs[-20:].mean()) if len(rets_abs) >= 5 else 0.012
        amp_ratio = 1.0
        if len(rets_abs) >= 20:
            med60 = float(np.median(rets_abs))
            if med60 > 0:
                amp_ratio = float(rets_abs[-5:].mean() / med60)

        row_d = day_map.get(nm)
        mkt = str(row_d.market) if row_d is not None else ""
        bdate = pd.Timestamp(row_d.date).strftime("%Y-%m-%d") if row_d is not None else ""
        if mkt:
            mkt_r5_lists.setdefault(mkt, []).append(r5)
            mkt_r1_lists.setdefault(mkt, []).append(r1)

        ctx[nm] = {
            "close": c_now,
            "last_bar_date": last_bar_date,
            "c_gt_sma20": c_gt_sma20,
            "c_gt_sma50": c_gt_sma50,
            "brk_hi20": brk_hi20,
            "brk_lo20": brk_lo20,
            "r1": r1,
            "ibs": ibs,
            "rsi2": rsi2_val,
            "hl_share20": hl_share20,
            "atr20": atr20,
            "amp_ratio": amp_ratio,
            "storm_p": storm_map.get(nm, 0.3),
            "hyb_q": hyb_q.get(nm),
            "rm5_q": rm5_q.get(nm),
            "ta_side": ta_side.get((nm, bdate), 0),
        }

    mkt_r5_map = {k: float(sum(v) / len(v)) for k, v in mkt_r5_lists.items() if v}
    mkt_calm_map = {
        k: bool(float(np.std(v)) <= 0.022)
        for k, v in mkt_r1_lists.items()
        if len(v) >= 5
    }
    return ctx, mkt_r5_map, mkt_calm_map


def run_sessions_radar(names=None):
    """Fast modern radar: scores the universe using cross-sectional session models
    and session timing policy in seconds, without loading hundreds of slow per-asset networks."""
    t0 = time.time()
    try:
        from core.levels import acting_side, issues_levels
        from performance_tracker import (
            log_intraday_reach_batch,
            log_levels,
            log_predictions_batch,
            update_actuals,
            update_intraday_reach,
            update_level_outcomes,
        )
        update_level_outcomes()
        update_intraday_reach()
        _do_log = True
    except Exception as e:
        logger.warning("Actuals update failed: %s", e)
        _do_log = False
    _score_recommendations()

    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    print()
    print("=" * W)
    print(f"  REAL-TIME RADAR (SESSIONS & TIMING)  |  {now}")
    print("=" * W)

    from core import dashboard, session_timing
    from core import session_split as ss

    dashboard.set_swr_enabled(False)

    print("  Scoring cross-sectional session models across all markets...", flush=True)
    t_s = time.time()
    today_df = ss.score_today()
    if today_df is None or today_df.empty:
        print("  [error] No session scores produced.", flush=True)
        return
    print(f"  Session models scored ({len(today_df)} rows, {time.time() - t_s:.1f}s).", flush=True)

    all_names = list(names) if names else list(FULL_ASSET_MAP.keys())
    target_names = set(all_names)
    day_df = today_df[today_df.target == "day"]
    day_map = {r.asset: r for r in day_df.itertuples()}

    if _do_log and day_map:
        pre_bar_dates = {
            a: pd.Timestamp(r.date).strftime("%Y-%m-%d")
            for a, r in day_map.items()
            if a in target_names
        }
        if pre_bar_dates:
            print("  Journaling proven TA signals...", flush=True)
            t_s = time.time()
            _journal_proven_ta_sessions(pre_bar_dates)
            print(f"  TA signals journaled ({time.time() - t_s:.1f}s).", flush=True)

    print("  Evaluating session timing policy...", flush=True)
    t_s = time.time()
    session_timing.step(today_df)

    dashboard.cache_clear("session_split", "latest_signals", "radar_table")
    timing_assets = session_timing.latest_actions(DB_PATH)
    split_data = session_timing.split(DB_PATH) or {}
    print(f"  Session timing & confluence ready ({time.time() - t_s:.1f}s).", flush=True)

    picked = ss.apply_rules(today_df)
    strong_any = {}
    for c in picked:
        # Prefer day target, else overnight, else intraday when multiple targets fire on one asset
        a_nm, t_nm, s_dir = c[3], c[2], c[4]
        if a_nm not in strong_any or t_nm == "day":
            strong_any[a_nm] = (s_dir, t_nm)
    on_map = {r.asset: r for r in today_df[today_df.target == "overnight"].itertuples()}
    intra_map = {r.asset: r for r in today_df[today_df.target == "intraday"].itertuples()}

    results = {}
    logged = 0
    bar_dates = {}
    pending_updates = []
    pred_batch = []
    level_candidates = []
    prev_sigs = {}
    latest_prices = {}
    cm_ctx = {}
    mkt_r5_map = {}
    rl_map = {}
    try:
        _rl_cache = os.path.join(os.path.dirname(os.path.abspath(DB_PATH)), "_rl_recommendations_cache.json")
        if os.path.exists(_rl_cache) and (time.time() - os.path.getmtime(_rl_cache)) < 86400.0:
            with open(_rl_cache, encoding="utf-8") as _rf:
                _raw_rl = json.load(_rf)
            if isinstance(_raw_rl, dict) and isinstance(_raw_rl.get("payload"), dict):
                rl_map = _raw_rl["payload"]
        if not rl_map:
            os.environ.setdefault("ATRATUS_NO_TORCH", "1")
            rl_map = dashboard.rl_recommendations(DB_PATH) or {}
    except Exception:
        rl_map = {}
    try:
        import sqlite3
        with sqlite3.connect(DB_PATH, timeout=30.0) as _pcon:
            _pcon.execute("PRAGMA cache_size = -64000")
            _pcon.execute("PRAGMA temp_store = MEMORY")
            _existing_tbls = {
                r[0] for r in _pcon.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            cm_ctx, mkt_r5_map, _mkt_calm_map = _load_clean_move_context(
                _pcon, _existing_tbls, target_names, day_map
            )
            for _nm, _info in cm_ctx.items():
                latest_prices[_nm] = _info["close"]

            # Staggered exchange holidays: preserve the latest session_split_all score for
            # assets absent from today's market snapshot when it aligns with their last bar.
            missing_ss = sorted(target_names - set(day_map.keys()))
            if missing_ss and "session_split_all" in _existing_tbls:
                from datetime import timedelta
                from types import SimpleNamespace
                ph_m = ",".join("?" for _ in missing_ss)
                min_fb = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
                fb_rows = _pcon.execute(
                    f"SELECT s.date, s.market, s.target, s.asset, s.prob, s.q "
                    f"FROM session_split_all s "
                    f"JOIN (SELECT asset, target, MAX(date) AS md FROM session_split_all "
                    f"      WHERE asset IN ({ph_m}) AND date >= ? GROUP BY asset, target) m "
                    f"ON s.asset = m.asset AND s.target = m.target AND s.date = m.md",
                    (*missing_ss, min_fb),
                ).fetchall()
                for fb_d, fb_mkt, fb_tgt, fb_a, fb_prob, fb_q in fb_rows:
                    fb_d10 = str(fb_d)[:10]
                    last_bd = (cm_ctx.get(fb_a) or {}).get("last_bar_date") or ""
                    if last_bd:
                        try:
                            gap_days = abs((pd.Timestamp(fb_d10) - pd.Timestamp(last_bd)).days)
                        except Exception:
                            gap_days = 99
                        if gap_days > 1:
                            continue
                    ns = SimpleNamespace(
                        date=fb_d10,
                        market=str(fb_mkt),
                        target=str(fb_tgt),
                        asset=str(fb_a),
                        prob=float(fb_prob) if fb_prob is not None else 0.5,
                        q=float(fb_q) if fb_q is not None else 0.5,
                    )
                    if fb_tgt == "day" and fb_a not in day_map:
                        day_map[fb_a] = ns
                    elif fb_tgt == "overnight" and fb_a not in on_map:
                        on_map[fb_a] = ns
                    elif fb_tgt == "intraday" and fb_a not in intra_map:
                        intra_map[fb_a] = ns

            if _do_log and "prediction_log" in _existing_tbls:
                rows_prev = _pcon.execute(
                    "SELECT p.asset, COALESCE(p.sig_shown, p.signal) "
                    "FROM prediction_log p "
                    "JOIN (SELECT asset, MAX(date) AS md FROM prediction_log GROUP BY asset) m "
                    "ON p.asset = m.asset AND p.date = m.md"
                ).fetchall()
                prev_sigs = {r[0]: r[1] for r in rows_prev}
    except Exception:
        pass

    for name in target_names:
        row = day_map.get(name)
        used_row = row
        st = timing_assets.get(name) or {}
        act = st.get("action") or ""
        pos = st.get("pos", 0)
        ac = cm_ctx.get(name) or {}
        mkt_name = str(row.market) if row is not None else ""
        day_q_val = float(row.q) if row is not None and hasattr(row, "q") else 0.5
        on_r = on_map.get(name)
        in_r = intra_map.get(name)
        on_q_val = float(on_r.q) if on_r is not None and hasattr(on_r, "q") else None
        in_q_val = float(in_r.q) if in_r is not None and hasattr(in_r, "q") else None
        mkt_r5 = mkt_r5_map.get(mkt_name, 0.0)
        c_gt_sma20 = bool(ac.get("c_gt_sma20", True))
        c_gt_sma50 = bool(ac.get("c_gt_sma50", True))
        real_hl = float(ac.get("hl_share20", 1.0)) >= 0.80
        atr20 = float(ac.get("atr20", 0.012))
        ibs_val = float(ac.get("ibs", 0.5))
        rsi2_val = float(ac.get("rsi2", 50.0))
        r1_val = float(ac.get("r1", 0.0))
        no_storm = float(ac.get("storm_p", 0.3)) < 0.74
        hyb_q_val = ac.get("hyb_q")
        rm5_q_val = ac.get("rm5_q")
        ta_net = int(ac.get("ta_side", 0))
        rl_info = rl_map.get(name) or {}
        rl_cons = str(rl_info.get("consensus") or "")

        # Priority 1: Strong microstructure rules (82%+ verified session_split_log)
        if name in strong_any and real_hl:
            s_dir, s_tgt = strong_any[name]
            sig = s_dir
            if s_tgt == "overnight" and on_r is not None:
                used_row = on_r
            elif s_tgt == "intraday" and in_r is not None:
                used_row = in_r
            display_sig = "ENTER LONG" if (act.startswith("ENTER:+1") and sig == "BUY") else (
                "ENTER SHORT" if (act.startswith("ENTER:-1") and sig == "SELL") else sig
            )
        elif act.startswith("ENTER:+1") and real_hl:
            sig = "BUY"
            display_sig = "ENTER LONG"
        elif act.startswith("ENTER:-1") and real_hl:
            sig = "SELL"
            display_sig = "ENTER SHORT"
        elif act == "HOLD" and pos != 0:
            stale_long = pos > 0 and day_q_val < 0.38 and not c_gt_sma20
            stale_short = pos < 0 and day_q_val > 0.62 and c_gt_sma20
            if stale_long or stale_short:
                sig = "WAIT"
                display_sig = "WAIT"
            else:
                sig = "BUY" if pos > 0 else "SELL"
                display_sig = f"HOLD {'LONG' if pos > 0 else 'SHORT'}"
        else:
            sig = "WAIT"
            if row and real_hl:
                # Calibrated multi-engine clean-move channels across all 8 markets:
                # A. BUY channels (storm-protected)
                if no_storm:
                    if mkt_name == "RUS" and atr20 >= 0.005 and (
                        day_q_val >= 0.68
                        or (on_q_val is not None and on_q_val >= 0.72 and day_q_val >= 0.54)
                        or (in_q_val is not None and in_q_val >= 0.72 and day_q_val >= 0.50)
                        or (day_q_val >= 0.62 and hyb_q_val is not None and hyb_q_val >= 0.70 and c_gt_sma20)
                    ):
                        sig = "BUY"
                        if day_q_val < 0.68:
                            if on_q_val is not None and on_q_val >= 0.72 and day_q_val >= 0.54 and on_r is not None:
                                used_row = on_r
                            elif in_q_val is not None and in_q_val >= 0.72 and day_q_val >= 0.50 and in_r is not None:
                                used_row = in_r
                    elif mkt_name == "COMMOD" and atr20 >= 0.0055 and (
                        (day_q_val >= 0.75 and (c_gt_sma20 or ibs_val <= 0.55 or (hyb_q_val is not None and hyb_q_val >= 0.70)))
                        or (day_q_val >= 0.68 and hyb_q_val is not None and hyb_q_val >= 0.74 and c_gt_sma20)
                        or (on_q_val is not None and on_q_val >= 0.84 and day_q_val >= 0.58)
                        or (ac.get("brk_hi20") and day_q_val >= 0.70)
                    ):
                        sig = "BUY"
                        if day_q_val < 0.75 and on_q_val is not None and on_q_val >= 0.84 and on_r is not None:
                            used_row = on_r
                    elif any((
                        mkt_name == "EU" and atr20 >= 0.0045 and (
                            (day_q_val >= 0.67 and (c_gt_sma20 or ibs_val <= 0.42))
                            or day_q_val >= 0.72
                            or (on_q_val is not None and on_q_val >= 0.74 and day_q_val >= 0.54)
                            or (day_q_val >= 0.58 and hyb_q_val is not None and hyb_q_val >= 0.72 and c_gt_sma20)
                            or (ac.get("brk_hi20") and day_q_val >= 0.68)
                        ),
                        mkt_name == "ETFS" and atr20 >= 0.0035 and (
                            (day_q_val >= 0.66 and (c_gt_sma20 or ibs_val <= 0.48 or rsi2_val <= 22.0))
                            or (day_q_val >= 0.64 and on_q_val is not None and on_q_val >= 0.70)
                            or (day_q_val >= 0.56 and hyb_q_val is not None and hyb_q_val >= 0.72 and c_gt_sma20)
                            or (ac.get("brk_hi20") and day_q_val >= 0.66)
                        ),
                        mkt_name == "US" and atr20 >= 0.0055 and (
                            (day_q_val >= 0.69 and (c_gt_sma20 or ibs_val <= 0.42 or rsi2_val <= 22.0 or r1_val < 0.0))
                            or (on_q_val is not None and on_q_val >= 0.74 and day_q_val >= 0.53 and (c_gt_sma20 or r1_val < 0.0))
                            or (day_q_val >= 0.68 and on_q_val is not None and on_q_val >= 0.70 and c_gt_sma20)
                            or (
                                day_q_val >= 0.56
                                and hyb_q_val is not None
                                and hyb_q_val >= 0.73
                                and (rm5_q_val is None or rm5_q_val >= 0.62)
                                and c_gt_sma20
                            )
                            or (rsi2_val <= 16.0 and c_gt_sma50 and day_q_val >= 0.54)
                            or (ac.get("brk_hi20") and day_q_val >= 0.70 and mkt_r5 >= -0.005)
                        ),
                        mkt_name == "CRYPTO" and atr20 >= 0.011 and (
                            (day_q_val >= 0.80 and c_gt_sma20 and (hyb_q_val is None or hyb_q_val >= 0.72))
                            or day_q_val >= 0.88
                        ),
                        mkt_name == "FOREX" and atr20 >= 0.0010 and (
                            (day_q_val >= 0.66 and (r1_val < 0.0 or c_gt_sma20 or day_q_val >= 0.74))
                            or (day_q_val >= 0.56 and hyb_q_val is not None and hyb_q_val >= 0.72 and c_gt_sma20)
                            or (ac.get("brk_hi20") and day_q_val >= 0.70)
                        ),
                        mkt_name == "INDICES" and atr20 >= 0.0038 and (
                            (day_q_val >= 0.64 and (c_gt_sma20 or rsi2_val <= 28.0 or ibs_val <= 0.45))
                            or (day_q_val >= 0.56 and hyb_q_val is not None and hyb_q_val >= 0.70)
                            or (ac.get("brk_hi20") and day_q_val >= 0.68 and c_gt_sma20)
                        ),
                        ta_net > 0 and day_q_val >= 0.60 and atr20 >= 0.0055,
                        rl_cons == "STRONG LONG" and day_q_val >= 0.54 and atr20 >= 0.0055 and (c_gt_sma20 or day_q_val >= 0.66),
                        rl_cons == "LONG" and day_q_val >= 0.66 and atr20 >= 0.0065 and c_gt_sma20,
                    )):
                        sig = "BUY"

                # B. SELL channels
                if sig == "WAIT":
                    if mkt_name == "RUS" and atr20 >= 0.005 and (
                        day_q_val <= 0.32
                        or (in_q_val is not None and in_q_val <= 0.24)
                        or (day_q_val <= 0.38 and (not c_gt_sma20 or (in_q_val is not None and in_q_val <= 0.34)))
                        or (day_q_val <= 0.36 and on_q_val is not None and on_q_val <= 0.30)
                        or (day_q_val <= 0.34 and hyb_q_val is not None and hyb_q_val <= 0.25)
                    ):
                        sig = "SELL"
                        if day_q_val > 0.32 and in_r is not None:
                            used_row = in_r
                    elif mkt_name == "COMMOD" and atr20 >= 0.0055 and (
                        day_q_val <= 0.28
                        or (on_q_val is not None and on_q_val <= 0.14 and day_q_val <= 0.50)
                        or (day_q_val <= 0.34 and hyb_q_val is not None and hyb_q_val <= 0.26)
                        or (day_q_val <= 0.34 and not c_gt_sma20 and (hyb_q_val is None or hyb_q_val <= 0.32))
                        or (not c_gt_sma50 and day_q_val <= 0.32)
                        or (ac.get("brk_lo20") and day_q_val <= 0.34)
                    ):
                        sig = "SELL"
                        if day_q_val > 0.28 and on_q_val is not None and on_q_val <= 0.14 and on_r is not None:
                            used_row = on_r
                    elif any((
                        mkt_name == "CRYPTO" and atr20 >= 0.009 and (
                            day_q_val <= 0.32
                            or (day_q_val <= 0.38 and (not c_gt_sma20 or (hyb_q_val is not None and hyb_q_val <= 0.30)))
                            or (ac.get("brk_lo20") and day_q_val <= 0.36)
                        ),
                        mkt_name == "EU" and atr20 >= 0.0050 and not c_gt_sma20 and (
                            day_q_val <= 0.24
                            or (
                                day_q_val <= 0.30
                                and (
                                    (hyb_q_val is not None and hyb_q_val <= 0.26)
                                    or (rm5_q_val is not None and rm5_q_val <= 0.26)
                                    or (on_q_val is not None and on_q_val <= 0.26)
                                )
                            )
                        ),
                        mkt_name == "ETFS" and atr20 >= 0.0040 and not c_gt_sma20 and day_q_val <= 0.28 and (
                            hyb_q_val is None or hyb_q_val <= 0.30 or not c_gt_sma50
                        ),
                        mkt_name == "US" and atr20 >= 0.0065 and (
                            (day_q_val <= 0.26 and (not c_gt_sma20 or ibs_val >= 0.60 or rsi2_val >= 76.0 or (on_q_val is not None and on_q_val <= 0.28)))
                            or day_q_val <= 0.18
                            or (on_q_val is not None and on_q_val <= 0.22 and day_q_val <= 0.40 and not c_gt_sma20)
                            or (
                                day_q_val <= 0.38
                                and hyb_q_val is not None
                                and hyb_q_val <= 0.24
                                and (rm5_q_val is None or rm5_q_val <= 0.34)
                                and not c_gt_sma20
                            )
                            or (ac.get("brk_lo20") and day_q_val <= 0.28 and mkt_r5 <= 0.005)
                        ),
                        mkt_name == "FOREX" and atr20 >= 0.0010 and (
                            (day_q_val <= 0.32 and (ibs_val >= 0.50 or not c_gt_sma20 or day_q_val <= 0.22))
                            or (day_q_val <= 0.40 and hyb_q_val is not None and hyb_q_val <= 0.26 and not c_gt_sma20)
                        ),
                        mkt_name == "INDICES" and atr20 >= 0.0055 and not c_gt_sma20 and not c_gt_sma50 and day_q_val <= 0.15,
                        ta_net < 0 and day_q_val <= 0.40 and atr20 >= 0.0055,
                        rl_cons == "STRONG SHORT" and day_q_val <= 0.46 and atr20 >= 0.0055 and (not c_gt_sma20 or day_q_val <= 0.34),
                        rl_cons == "SHORT" and day_q_val <= 0.32 and atr20 >= 0.0065 and not c_gt_sma20,
                    )):
                        sig = "SELL"

                display_sig = "EXIT" if (act == "EXIT" and sig == "WAIT") else sig
            else:
                sig = "WAIT"
                display_sig = "EXIT" if act == "EXIT" else "FLAT"

        prob = float(used_row.prob) if used_row else 0.5
        raw_q = float(used_row.q) if used_row and hasattr(used_row, "q") else 0.5
        q = raw_q if sig == "BUY" else ((1.0 - raw_q) if sig == "SELL" else raw_q)
        fb_bar_date = ac.get("last_bar_date") if row is None else None
        bar_date = (
            pd.Timestamp(row.date).strftime("%Y-%m-%d")
            if row
            else (str(fb_bar_date)[:10] if fb_bar_date else datetime.now().strftime("%Y-%m-%d"))
        )

        # Fallback journaling for newly listed (<65 bars) or macro/skip series present in market.db
        if row is None and fb_bar_date:
            if rl_cons == "STRONG LONG" and c_gt_sma20 and no_storm:
                sig, display_sig, prob, q = "BUY", "BUY", 0.58, 0.58
            elif rl_cons == "STRONG SHORT" and not c_gt_sma20:
                sig, display_sig, prob, q = "SELL", "SELL", 0.42, 0.58
            elif ta_net > 0 and c_gt_sma20 and no_storm:
                sig, display_sig, prob, q = "BUY", "BUY", 0.56, 0.56
            elif ta_net < 0 and not c_gt_sma20:
                sig, display_sig, prob, q = "SELL", "SELL", 0.44, 0.56

        price = latest_prices.get(name, 0.0)

        results[name] = (display_sig, q, price, "session_v4", prob, act, pos)

        if _do_log and (row or fb_bar_date):
            pred_batch.append({
                "asset": name, "signal": sig, "probability": prob,
                "sig_shown": sig, "timing_action": act or None,
                "timing_reason": st.get("label"), "model_version": "session_v4",
                "date": bar_date,
            })
            pending_updates.append((sig, prob, sig, act or None, st.get("label"), bar_date, name))
            bar_dates[name] = bar_date
            if issues_levels(act) and (act or prev_sigs.get(name) != sig):
                level_candidates.append((name, acting_side(sig, name, act), bar_date))

    logged = 0
    if _do_log and pred_batch:
        try:
            logged = log_predictions_batch(pred_batch)
        except Exception as e:
            logger.debug("Batch prediction logging failed: %s", e)
        for _nm, _sd, _bd in level_candidates:
            try:
                log_levels(_nm, _sd, date=_bd)
            except Exception:
                pass
        try:
            log_intraday_reach_batch(list(bar_dates.keys()))
        except Exception as e:
            logger.debug("Batch intraday reach logging failed: %s", e)

    if _do_log and pending_updates:
        try:
            with engine.begin() as conn:
                for row_args in pending_updates:
                    conn.exec_driver_sql(
                        "UPDATE prediction_log SET signal=?, probability=?, sig_shown=?, timing_action=?, "
                        "timing_reason=? WHERE date=? AND asset=? AND actual_next_ret IS NULL "
                        "AND model_version='session_v4'",
                        row_args,
                    )
        except Exception as e:
            logger.debug("Pending session_v4 update failed: %s", e)

    if _do_log:
        try:
            update_actuals()
        except Exception as e:
            logger.debug("Post-log actuals update failed: %s", e)

    if _do_log and bar_dates:
        print("  Building recommendations...", flush=True)
        t_s = time.time()
        _journal_recommendations(bar_dates)
        print(f"  Recommendations journaled ({time.time() - t_s:.1f}s).", flush=True)

    counts = {"BUY": 0, "SELL": 0, "WAIT": 0}
    col_hdr = f"  {'Asset':<10}  {'Signal':<14}  {'Conf(q)':>7}  {'Price':>12}  Action"

    for group, members in _GROUPS.items():
        rows = [(n, results[n]) for n in members if n in results]
        if not rows:
            continue
        tag = f"  -- {group} "
        print(tag + "-" * max(0, W - len(tag)))
        print(col_hdr)

        for name, (dsig, conf_q, price, mode, raw_p, act, pos) in rows:
            clr = _CLR.get("BUY" if ("BUY" in dsig or "LONG" in dsig) else ("SELL" if ("SELL" in dsig or "SHORT" in dsig) else "WAIT"), _RST)
            sig_col = f"{clr}{dsig:<14}{_RST}"
            act_col = f"{act}" if act else "-"
            print(f"  {name:<10}  {sig_col}  {conf_q:>6.1%}  {_fmt_price(price)}  {act_col}")
            if "BUY" in dsig or "LONG" in dsig:
                counts["BUY"] += 1
            elif "SELL" in dsig or "SHORT" in dsig:
                counts["SELL"] += 1
            else:
                counts["WAIT"] += 1
        print()

    split_cards = (split_data.get("cards") if isinstance(split_data, dict) else None) or []
    if split_cards:
        c0 = split_cards[0]
        print(f"  POLICY BREADTH: LONG {c0.get('LONG', 0)} | SHORT {c0.get('SHORT', 0)} | FLAT {c0.get('FLAT', 0)} (Total {c0.get('total', 0)})")

    try:
        from core import derivatives_engine, derivatives_reconcile
        _sa_spreads = derivatives_engine.compute_statarb_spreads()
        derivatives_reconcile.log_statarb_signals(_sa_spreads)
        derivatives_reconcile.reconcile_option_strategies()
        derivatives_reconcile.reconcile_statarb_signals(current_spreads=_sa_spreads)
    except Exception as _dr_exc:
        logger.debug("Derivatives fact reconciliation skipped: %s", _dr_exc)

    elapsed = time.time() - t0
    scanned = sum(counts.values())
    buy_s  = f"\033[92mBUY  {counts['BUY']:>2}{_RST}"
    sell_s = f"\033[91mSELL {counts['SELL']:>2}{_RST}"
    wait_s = f"\033[90mWAIT {counts['WAIT']:>2}{_RST}"
    print("-" * W)
    log_info = f"  Logged {logged}" if _do_log and logged else ""
    print(f"  {buy_s}   {sell_s}   {wait_s}   Total {scanned}   {elapsed:.1f}s{log_info}")
    print("=" * W)


def run_legacy_radar(names=None, jobs=None):
    """Scan `names` (default: every asset in the map) and journal the signals. The
    journal is written here, in one process, whatever `jobs` is."""
    if jobs is None:
        jobs = int(os.environ.get("GTRADE_PREDICT_JOBS", "6"))
    t0 = time.time()
    registry = _load_json(REGISTRY_PATH)
    thresholds = _load_json(THRESHOLDS_PATH)

    # -- Update actuals for previous predictions ------------------
    try:
        from core.levels import acting_side, issues_levels
        from performance_tracker import (
            log_intraday_reach,
            log_levels,
            log_prediction,
            update_actuals,
            update_intraday_reach,
            update_level_outcomes,
        )
        update_actuals()
        # Levels resolve over several bars, so yesterday's are scored before
        # today's are issued: one pass, same as the prediction reconcile.
        update_level_outcomes()
        # Reach quotes resolve when their session closes, so the same order
        # applies: score what has finished, then quote today.
        update_intraday_reach()
        _do_log = True
    except Exception as e:
        logger.warning("Actuals update failed: %s", e)
        _do_log = False
    # Recommendations resolve over their hold and hourly states at their session
    # close; scored apart so a fault here can never stop today's logging.
    _score_recommendations()

    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    print()
    print("=" * W)
    print(f"  REAL-TIME RADAR  |  {now}")
    print("=" * W)

    # -- Scan all assets with inline progress ----------------------
    all_names = list(names) if names else list(FULL_ASSET_MAP.keys())
    total = len(all_names)
    results = {}
    logged = 0
    bar_dates = {}
    ta_events = {}
    _SCAN_STATE.update(registry=registry, thresholds=thresholds)
    from core import features
    features.cache_shared_reads()

    for idx, (name, res) in enumerate(_scan(all_names, jobs), 1):
        sys.stdout.write(f"\r  Scanned {idx}/{total}  {name:<12}")
        sys.stdout.flush()
        if res:
            ta_events[name] = res.pop("ta_events", [])
            # display tuple keeps the OLD shape so the print section is untouched;
            # sig is the GATED signal (what the user acts on). When model_scale is
            # active (GTRADE_THR_SCALE=model), display the model's true probability.
            from core.scoring import thr_scale
            model_scale = thr_scale() == "model"
            p_display = res.get("prob_model") if (model_scale and res.get("prob_model") is not None) else res["prob"]
            results[name] = (res["sig"], p_display, res["price"], res["mode"],
                             res["meta_prob"], res["cb_prob"], res["lstm_prob"])
            # Log the RAW signal + RAW probability - the measurement stream that
            # rehabilitates a gated class; the gated view goes to sig_shown.
            if _do_log:
                try:
                    p_log = res.get("prob_model") if (model_scale and res.get("prob_model") is not None) else res["prob_raw"]
                    log_prediction(name, res["sig_raw"], p_log,
                                   cb_prob=res["cb_prob"], lstm_prob=res["lstm_prob"],
                                   meta_prob=res["meta_prob"],
                                   tf_prob=res.get("tf_prob"),
                                   tcn_prob=res.get("tcn_prob"),
                                   model_prob=res.get("prob_model"),
                                   sig_shown=res["sig"], gate_reason=res["gate_reason"],
                                   timing_action=res.get("timing_action"),
                                   timing_stage=res.get("timing_stage"),
                                   timing_reason=res.get("timing_reason"),
                                   shadow_action=res.get("shadow_action"),
                                   har_typical=(res.get("har") or {}).get("typical"),
                                   har_q90=(res.get("har") or {}).get("q90"),
                                   har_ratio=(res.get("har") or {}).get("ratio"),
                                   date=res["bar_date"])
                    logged += 1
                    bar_dates[name] = res["bar_date"]
                    # The side the TIMING LAYER is on, which is the side
                    # train_levels fits against: the journal has to record what
                    # the fit assumes or the levels are measured for trades
                    # nobody was in. The gated signal is the fallback for a bar
                    # the layer did not decide.
                    #
                    # And only on the bar that OPENS a position. Re-issuing a
                    # set every held day writes rows that can never resolve into
                    # a trade: 117 of the journal's first 248 closed as "not a
                    # setup: position already open". The fit scores one trade
                    # per entered segment, so a daily re-issue is not what it
                    # measures either. With no timing decision there is no ENTER
                    # to key on, so that case keeps issuing as it always did.
                    act = res.get("timing_action")
                    if issues_levels(act):
                        log_levels(name, acting_side(res["sig"], name, act),
                                   date=res["bar_date"])
                    # The reach quote is not a trade and has no side, so it is
                    # stored for every asset with hourly bars, independently of
                    # the signal and of whether a position opens. It is what the
                    # asset card states as odds, and until it was journalled
                    # those odds could not be checked against a single day.
                    log_intraday_reach(name)
                except Exception as e:
                    logger.debug("Log prediction failed for %s: %s", name, e)

    # Today's recommendation per asset, as shown on /today and the card, goes to
    # the journal once the whole day is logged: its record pools every asset.
    if _do_log and bar_dates:
        # TA events first: the day's recommendations read them
        _journal_ta_events(bar_dates, ta_events)
        _journal_recommendations(bar_dates)

    sys.stdout.write("\r" + " " * 45 + "\r")
    sys.stdout.flush()

    # -- Print grouped results --------------------------------------
    counts = {"BUY": 0, "SELL": 0, "WAIT": 0}
    col_hdr = f"  {'Asset':<10}  {'Sig':<6}  {'Conf':>7}  {'Price':>12}  Mode"

    for group, members in _GROUPS.items():
        rows = [(n, results[n]) for n in members if n in results]
        if not rows:
            continue

        tag = f"  -- {group} "
        print(tag + "-" * max(0, W - len(tag)))
        print(col_hdr)

        for name, (sig, prob, price, mode, _mp, _cbp, _lstmp) in rows:
            clr = _CLR[sig]
            # Pad signal text first, THEN wrap with color codes so
            # surrounding columns stay aligned regardless of escape chars
            sig_col = f"{clr}{sig:<4}{_RST}"
            print(f"  {name:<10}  {sig_col}  {prob:>6.1%}  {_fmt_price(price)}  {mode}")
            counts[sig] += 1

        print()

    # -- Summary ---------------------------------------------------
    elapsed = time.time() - t0
    scanned = sum(counts.values())
    buy_s  = f"\033[92mBUY  {counts['BUY']:>2}{_RST}"
    sell_s = f"\033[91mSELL {counts['SELL']:>2}{_RST}"
    wait_s = f"\033[90mWAIT {counts['WAIT']:>2}{_RST}"
    print("-" * W)
    log_info = f"  Logged {logged}" if _do_log and logged else ""
    print(f"  {buy_s}   {sell_s}   {wait_s}   Total {scanned}   {elapsed:.1f}s{log_info}")
    print("=" * W)


def run_radar(names=None, jobs=None, legacy=False):
    """Entry point for radar scanning.
    By default runs the ultra-fast modern Sessions & Timing engine (~20-25s).
    If `legacy=True`, runs legacy per-asset models as a background shadow scan."""
    if legacy:
        return run_legacy_radar(names=names, jobs=jobs)
    return run_sessions_radar(names=names)


if __name__ == "__main__":
    import argparse
    import subprocess

    ap = argparse.ArgumentParser(description="radar: score assets and journal the signals")
    ap.add_argument("--assets", help="comma-separated names; default is every asset")
    ap.add_argument("--fetch", action="store_true",
                    help="fetch these assets' bars first (needs --assets)")
    ap.add_argument("--update", action="store_true",
                    help="run data_engine.py first to refresh all bars before scoring")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("GTRADE_PREDICT_JOBS", "6")),
                    help="processes scoring assets (default GTRADE_PREDICT_JOBS or 6; "
                         "each holds about 1.5 GB)")
    ap.add_argument("--legacy", action="store_true",
                    help="run legacy per-asset models (slow background shadow scan)")
    args = ap.parse_args()
    names = [a.strip().upper() for a in (args.assets or "").split(",") if a.strip()]
    unknown = [n for n in names if n not in FULL_ASSET_MAP]
    if unknown:
        sys.exit(f"Unknown asset(s): {', '.join(unknown)}")
    if args.fetch and not names:
        sys.exit("--fetch refreshes named assets only; the full refresh is data_engine.py")
    if args.update:
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "data_engine.py")],
                       cwd=BASE_DIR, check=True)
    elif args.fetch:
        _refresh_bars(names)
    run_radar(names, jobs=args.jobs, legacy=args.legacy)
