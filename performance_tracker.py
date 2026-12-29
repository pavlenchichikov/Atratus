import math
import os
import sqlite3
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine

from core.features import feature_version

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "market.db")

_ENGINE = None


def _engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_engine(f"sqlite:///{DB_PATH}")
    return _ENGINE


def _conn():
    con = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        con.execute("PRAGMA cache_size = -64000")
        con.execute("PRAGMA temp_store = MEMORY")
        con.execute("PRAGMA mmap_size = 268435456")
    except sqlite3.Error:
        pass
    return con


def current_model_version() -> str:
    """Feature-space id of the model writing predictions now (see feature_version)."""
    return feature_version()


def _migrate(cur):
    """Add model_version and meta_prob to an old prediction_log in place (rows before the
    migration keep NULL = legacy generation, so they never blend with the new
    model's track record)."""
    cols = [r[1] for r in cur.execute("PRAGMA table_info(prediction_log)").fetchall()]
    if cols and "model_version" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN model_version TEXT")
    if cols and "meta_prob" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN meta_prob REAL")
    if cols and "sig_shown" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN sig_shown TEXT")
    if cols and "gate_reason" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN gate_reason TEXT")
    if cols and "timing_action" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN timing_action TEXT")
    if cols and "timing_reason" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN timing_reason TEXT")
    # Which policy decided. Without it the live timing number silently becomes a
    # blend of two policies over two date ranges the moment Stage B is switched
    # on, and the reason string is the wrong thing to infer it from.
    if cols and "timing_stage" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN timing_stage TEXT")
    # What the CHALLENGER would have done on the same bar, when it is only being
    # watched (GTRADE_TIMING_STAGE=shadow). Its own column, because the served
    # decision in timing_action is what the card shows, the levels follow and
    # timing_state rebuilds a position from: overwriting it with a policy nobody
    # acted on is how a watched challenger quietly becomes the live one.
    if cols and "shadow_action" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN shadow_action TEXT")
    # core/scoring.py has ALWAYS returned all four member probabilities and
    # only two were ever stored, so the asset card could show two of the four
    # models the ensemble consults and nothing could measure whether the
    # members agreeing with each other means anything. Rows written before
    # 2026-09-01 keep NULL, which the card and the reader both handle.
    for _member in ('tf_prob', 'tcn_prob'):
        if cols and _member not in cols:
            cur.execute('ALTER TABLE prediction_log ADD COLUMN %s REAL' % _member)
    # The ensemble output BEFORE the per-asset calibrator. The thresholds are
    # tuned on this scale in training but served against the calibrated one;
    # the isotonic map has plateaus, so it cannot be recovered from
    # `probability` afterwards. Rows before 2026-10-06 keep NULL.
    if cols and "model_prob" not in cols:
        cur.execute("ALTER TABLE prediction_log ADD COLUMN model_prob REAL")
    # Tomorrow's range from HAR (core.levels.range_forecast) beside the signal,
    # and the true range that then happened, as shares of the signal bar's close.
    # Added 2026-10-09 so the volatility forecast is checked live: q90 should be
    # exceeded on about 1 day in 10. Earlier rows keep NULL.
    # har_ratio: the forecast over the asset's usual day (median TR of 60 bars),
    # the radar's wide/normal/calm, so accuracy can be split by it.
    for _col in ('har_typical', 'har_q90', 'actual_range', 'har_ratio'):
        if cols and _col not in cols:
            cur.execute('ALTER TABLE prediction_log ADD COLUMN %s REAL' % _col)


def _ensure_table(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_log (
            date TEXT,
            asset TEXT,
            signal TEXT,
            probability REAL,
            actual_next_ret REAL,
            correct INTEGER,
            cb_prob REAL,
            lstm_prob REAL,
            model_version TEXT,
            meta_prob REAL,
            sig_shown TEXT,
            gate_reason TEXT,
            timing_action TEXT,
            timing_reason TEXT,
            timing_stage TEXT,
            shadow_action TEXT,
            tf_prob REAL,
            tcn_prob REAL,
            model_prob REAL,
            har_typical REAL,
            har_q90 REAL,
            actual_range REAL,
            har_ratio REAL
        )
    """)
    _migrate(cur)
    # Every web page reads this table per asset (accuracy, timing state) and it
    # had no index, so each of those ~1700 reads per radar page was a full scan.
    cur.execute("CREATE INDEX IF NOT EXISTS ix_prediction_log_asset_date "
                "ON prediction_log (asset, date)")


# DB paths already prepared by this process. timing_state runs once per asset
# on the levels sheet, and a CREATE/ALTER check plus a commit each time cost
# ~6s per page; the schema only changes when this module does, i.e. on restart.
_PREPARED = set()


def _prepare():
    """Ensure the table exists and is migrated before an aggregate read."""
    if DB_PATH in _PREPARED:
        return
    with _conn() as con:
        _ensure_table(con.cursor())
        con.commit()
    _PREPARED.add(DB_PATH)


def _price_table(asset):
    """The market.db table holding this asset's daily bars.

    Delegated, not copied. data_engine stores BRK-B as "brkb" - the key is
    lowercased AND stripped of ^ . and - - while this module used a bare
    .lower() and asked for "brk-b", which does not exist. _has_bar then caught
    the OperationalError, returned False, and log_prediction returned at its
    guard WITHOUT raising: BRK-B was scored on every run since the map gained
    it and never once reached the journal, the level log, or any accuracy
    figure. Nothing reported it, because a silent return is not an error.

    policy_status._table_name already delegates here for the same reason.
    """
    from core.track_record import _table_name
    return _table_name(asset)


def _has_bar(cur, asset, day):
    """True if the asset has a real price bar dated `day` (YYYY-MM-DD). False on a
    non-trading day (weekend/holiday), a missing price table, or a bar not yet
    fetched - i.e. when there is nothing to reconcile the prediction against."""
    try:
        row = cur.execute(
            f'SELECT 1 FROM "{_price_table(asset)}" WHERE Date = ? LIMIT 1', (day,)
        ).fetchone()
        return row is not None
    except sqlite3.OperationalError:
        return False


def log_prediction(asset, signal, probability, cb_prob=None, lstm_prob=None,
                   model_version=None, meta_prob=None, date=None,
                   sig_shown=None, gate_reason=None,
                   timing_action=None, timing_reason=None,
                   timing_stage=None, shadow_action=None,
                   tf_prob=None, tcn_prob=None, model_prob=None,
                   har_typical=None, har_q90=None, har_ratio=None):
    # Date the prediction by the wall clock (one row per asset per day). Non-trading
    # days for an asset (a stock predicted on a weekend/holiday) are not stamped onto
    # a neighbouring bar here; update_actuals() reconciles only exact trading-bar dates
    # and purges the rest, so a closed-market row never double-counts a real move.
    # `date` may be passed to override for backfills/tests; default is today (UTC).
    today = str(date)[:10] if date is not None else datetime.utcnow().strftime("%Y-%m-%d")
    if model_version is None:
        model_version = feature_version()
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        # Only log a prediction that lands on a REAL trading bar for this asset. On a
        # weekend/holiday (or before today's bar is fetched) there is no bar to check
        # it against, so the row would sit "awaiting check" forever and skew the
        # pending count - skip it instead of creating an unverifiable row.
        if not _has_bar(cur, asset, today):
            return
        # Skip if already logged today for this asset
        dup = cur.execute(
            "SELECT 1 FROM prediction_log WHERE date=? AND asset=?",
            (today, asset),
        ).fetchone()
        if dup:
            return
        cur.execute(
            """INSERT INTO prediction_log
               (date, asset, signal, probability, actual_next_ret, correct,
                cb_prob, lstm_prob, model_version, meta_prob, sig_shown, gate_reason,
                timing_action, timing_reason, timing_stage, shadow_action,
                tf_prob, tcn_prob, model_prob, har_typical, har_q90, har_ratio)
               VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (today, asset, signal, probability, cb_prob, lstm_prob,
             model_version, meta_prob, sig_shown, gate_reason,
             timing_action, timing_reason, timing_stage, shadow_action,
             tf_prob, tcn_prob, model_prob, har_typical, har_q90, har_ratio),
        )
        con.commit()


def log_predictions_batch(rows):
    """Batch-insert prediction_log rows in ONE transaction (used by run_sessions_radar)."""
    if not rows:
        return 0
    written = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        existing_tables = {
            r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        dates_needed = sorted({str(r["date"])[:10] for r in rows})
        existing_pairs = set()
        if dates_needed:
            placeholders = ",".join("?" * len(dates_needed))
            for d, a in cur.execute(
                f"SELECT date, asset FROM prediction_log WHERE date IN ({placeholders})",
                dates_needed,
            ).fetchall():
                existing_pairs.add((d, a))
        to_insert = []
        bar_cache = {}
        for r in rows:
            day = str(r["date"])[:10]
            asset = r["asset"]
            if (day, asset) in existing_pairs:
                continue
            tbl = _price_table(asset)
            if tbl not in existing_tables:
                continue
            has_b = bar_cache.get((tbl, day))
            if has_b is None:
                try:
                    has_b = cur.execute(
                        f'SELECT 1 FROM "{tbl}" WHERE substr(Date, 1, 10) = ? LIMIT 1',
                        (day,),
                    ).fetchone() is not None
                except sqlite3.OperationalError:
                    has_b = False
                bar_cache[(tbl, day)] = has_b
            if not has_b:
                continue
            existing_pairs.add((day, asset))
            to_insert.append((
                day, asset, r["signal"], r["probability"],
                r.get("cb_prob"), r.get("lstm_prob"),
                r.get("model_version") or feature_version(),
                r.get("meta_prob"), r.get("sig_shown"), r.get("gate_reason"),
                r.get("timing_action"), r.get("timing_reason"),
                r.get("timing_stage"), r.get("shadow_action"),
                r.get("tf_prob"), r.get("tcn_prob"), r.get("model_prob"),
                r.get("har_typical"), r.get("har_q90"), r.get("har_ratio"),
            ))
        if to_insert:
            cur.executemany(
                """INSERT INTO prediction_log
                   (date, asset, signal, probability, actual_next_ret, correct,
                    cb_prob, lstm_prob, model_version, meta_prob, sig_shown, gate_reason,
                    timing_action, timing_reason, timing_stage, shadow_action,
                    tf_prob, tcn_prob, model_prob, har_typical, har_q90, har_ratio)
                   VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                to_insert,
            )
            written = len(to_insert)
        con.commit()
    return written


def last_logged_prob(asset, db_path=None, column="probability"):
    """Yesterday's champion probability for `asset`, or None.

    Stage B's state carries prob_d1, the one-bar change in probability, and
    serving has only today's number. The log already holds every prior one, so
    it is read rather than recomputed: re-scoring the previous bar would mean
    a second champion forward pass per asset per day for one scalar.
    `column` = model_prob for the uncalibrated scale (GTRADE_THR_SCALE=model).
    """
    import sqlite3

    if column not in ("probability", "model_prob"):
        raise ValueError("unknown probability column: %r" % (column,))
    path = db_path or DB_PATH
    try:
        with sqlite3.connect(path) as con:
            row = con.execute(
                f"SELECT {column} FROM prediction_log WHERE asset = ? "
                f"AND {column} IS NOT NULL ORDER BY date DESC LIMIT 1",
                (asset,)).fetchone()
    except Exception:
        return None
    return float(row[0]) if row and row[0] is not None else None


def timing_state(asset, cooldown_days=0, column="timing_action", con=None):
    """Rebuild the timing policy's position state from the shadow log.

    `column` picks WHOSE history to rebuild: the served decisions in
    `timing_action`, or a watched challenger's in `shadow_action`. A challenger
    holds its own position - it enters and exits on different bars - so reading
    the served column for it would feed it someone else's state and make every
    comparison meaningless.

    Scans the asset's logged history oldest-first: an
    ``ENTER:+1``/``ENTER:-1`` row sets the position and resets the segment,
    an ``EXIT`` row flattens it, and any other row (HOLD/STAY_OUT) just
    ages the open position by one bar. `actual_next_ret` (filled in later by
    update_actuals) feeds the running segment return/peak used by the
    trailing-stop rule. Returns a FRESH_STATE-shaped dict; a shadow-history-
    free asset gets FRESH_STATE back unchanged.

    `streak`/`last_raw`/`cooldown_left` are rebuilt from the same rows' raw
    `signal` column (the model's un-gated BUY/SELL/WAIT call for that bar):
      - `last_raw`: the LAST row's signal mapped to BUY->1, SELL->-1, else 0.
      - `streak`: count of consecutive trailing rows whose signal maps to the
        same non-zero side as `last_raw` (0 when `last_raw` is 0).
      - `cooldown_left`: `cooldown_days` minus the number of rows logged after
        the last ``EXIT`` row (floored at 0; 0 when no EXIT has ever fired).
    These three values represent the state AS OF the last logged row - i.e.
    exactly what policy_step's `state` argument expects (yesterday's closing
    state). policy_step itself folds in TODAY's bar: it recomputes streak
    from state["last_raw"] + today's raw signal, and decrements
    cooldown_left at the top of the call - so rebuilding through the last
    logged row (and no further) is correct, not off-by-one."""
    from core.timing_policy import FRESH_STATE
    _prepare()
    st = dict(FRESH_STATE)
    con = con or _conn()  # con: one connection across a page loop
    with con:
        if column not in ("timing_action", "shadow_action"):
            raise ValueError("unknown timing column: %r" % (column,))
        rows = con.execute(
            f"SELECT date, {column}, actual_next_ret, signal FROM prediction_log "
            f"WHERE asset=? AND {column} IS NOT NULL ORDER BY date",
            (asset,)).fetchall()
    for _day, action, ret, _signal in rows:
        if action.startswith("ENTER"):
            st.update(pos=1 if action.endswith("+1") else -1, days_held=0,
                      seg_peak=0.0, seg_ret=0.0)
        elif action == "EXIT":
            st.update(pos=0, days_held=0, seg_peak=0.0, seg_ret=0.0)
        elif st["pos"] != 0:
            st["days_held"] += 1
        if st["pos"] != 0 and ret is not None:
            st["seg_ret"] += st["pos"] * float(ret)
            st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])

    def _raw_side(signal):
        if signal == "BUY":
            return 1
        if signal == "SELL":
            return -1
        return 0

    last_raw = _raw_side(rows[-1][3]) if rows else 0
    streak = 0
    if last_raw != 0:
        for _day, _action, _ret, signal in reversed(rows):
            if _raw_side(signal) == last_raw:
                streak += 1
            else:
                break

    cooldown_left = 0
    if cooldown_days:
        rows_after = 0
        found_exit = False
        for _day, action, _ret, _signal in reversed(rows):
            if action == "EXIT":
                found_exit = True
                break
            rows_after += 1
        if found_exit:
            cooldown_left = max(0, int(cooldown_days) - rows_after)

    st["last_raw"] = last_raw
    st["streak"] = streak
    st["cooldown_left"] = cooldown_left
    return st


def _next_range(df, pos, asset):
    """True range of the bar after `pos` as a share of the close at `pos`: what
    the logged HAR forecast predicted. MOEX skips weekend bars, as the forecast
    does (range_forecast weekdays_only). None when it cannot be formed."""
    from config import MOEX_ASSETS
    j = pos + 1
    if asset in MOEX_ASSETS:
        while j < len(df) and df.index[j].weekday() >= 5:
            j += 1
    if j >= len(df) or "high" not in df or "low" not in df:
        return None
    base, hi, lo = df["close"].iloc[pos], df["high"].iloc[j], df["low"].iloc[j]
    if not base or pd.isna(hi) or pd.isna(lo):
        return None
    return float(max(hi, base) - min(lo, base)) / float(base)


def _load_bars(asset, cache):
    """Return a per-asset (Date-indexed, lowercase-columns) close series, cached
    for the duration of one reconcile pass. None if the price table is missing."""
    if asset in cache:
        return cache[asset]
    table = _price_table(asset)
    try:
        df = pd.read_sql(
            f'SELECT * FROM "{table}" ORDER BY Date',  # high/low optional (range)
            _engine(),
            index_col="Date",
        )
        # data_engine stores columns lowercase (close); normalize so df["close"]
        # never raises KeyError and silently skips the actual-vs-predicted check.
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
    except Exception:
        df = None
    cache[asset] = df
    return df


def update_actuals():
    """Reconcile logged predictions against the next trading bar. Returns counters
    so callers (the Web UI reconcile button) can report progress.

    A prediction is objectively verifiable only if its date is a real trading bar
    for that asset. Trading days are per-asset: a Saturday is a live bar for crypto
    but a closed market for a stock. So for each row:

      - date is an exact bar with a following bar  - score it (BUY correct if the
        next close rose, SELL if it fell, WAIT never scored).
      - date is an exact bar but the latest one    - stays pending (outcome not
        formed yet: today/yesterday before the next close lands).
      - date has no bar but a later bar exists      - the market was closed that day
        (weekend/holiday); the prediction just reused the prior close and cannot be
        verified, so it is dropped (excluded) rather than mapped onto a neighbouring
        day and double-counted. This is why non-trading days never reach the stats.
      - date has no bar and none follow yet         - a real trading day whose bar is
        not fetched yet - stays pending (never deleted).
    """
    reconciled = 0
    excluded = 0
    cache = {}
    date_sets = {}
    with _conn() as con:
        cur = con.cursor()
        _ensure_table(cur)
        pending = cur.execute(
            "SELECT COUNT(*) FROM prediction_log WHERE actual_next_ret IS NULL"
        ).fetchone()[0]

        existing_tables = {
            r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        # Scan every row (not just pending) so historical phantom rows already
        # scored on a closed-market day get purged too - one reconcile self-heals.
        pl_cols = {c[1] for c in cur.execute("PRAGMA table_info(prediction_log)").fetchall()}
        mv_expr = "model_version" if "model_version" in pl_cols else "NULL"
        ta_expr = "timing_action" if "timing_action" in pl_cols else "NULL"
        rows = cur.execute(
            f"SELECT rowid, date, asset, signal, actual_next_ret, {mv_expr}, {ta_expr} FROM prediction_log"
        ).fetchall()

        to_delete = []
        to_update = []
        min_pend_by_asset = {}
        for _rid, d_str, asset, _sig, anr, _mv, _ta in rows:
            if anr is None:
                d10 = str(d_str)[:10]
                prev = min_pend_by_asset.get(asset)
                if prev is None or d10 < prev:
                    min_pend_by_asset[asset] = d10

        pend_bars_cache = {}
        for rowid, date_str, asset, signal, anr, m_ver, t_act in rows:
            day = str(date_str)[:10]
            if anr is not None:
                dset = date_sets.get(asset)
                if dset is None:
                    tbl = _price_table(asset)
                    if tbl in existing_tables:
                        try:
                            dset = {
                                str(r[0])[:10] for r in cur.execute(
                                    f'SELECT Date FROM "{tbl}"'
                                ).fetchall() if r[0]
                            }
                        except sqlite3.OperationalError:
                            dset = set()
                    else:
                        dset = set()
                    date_sets[asset] = dset
                if day in dset:
                    continue

            # Fast bounded raw-sqlite load for pending rows (avoids 15y pd.read_sql per asset)
            if anr is None and asset in min_pend_by_asset:
                pb = pend_bars_cache.get(asset)
                if pb is None:
                    tbl = _price_table(asset)
                    if tbl not in existing_tables:
                        pb = ([], [], [], [])
                    else:
                        try:
                            tcols = {
                                c[1].lower(): c[1] for c in cur.execute(
                                    f'PRAGMA table_info("{tbl}")'
                                ).fetchall()
                            }
                            c_col = tcols.get("close", "Close")
                            h_sel = f'"{tcols["high"]}"' if "high" in tcols else "NULL"
                            l_sel = f'"{tcols["low"]}"' if "low" in tcols else "NULL"
                            pend_start = (pd.Timestamp(min_pend_by_asset[asset]) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
                            raw = cur.execute(
                                f'SELECT substr(Date, 1, 10), {h_sel}, {l_sel}, "{c_col}" '
                                f'FROM "{tbl}" WHERE Date >= ? ORDER BY Date',
                                (pend_start,),
                            ).fetchall()
                            dedup = {}
                            for dk, hv, lv, cv in raw:
                                if dk and cv is not None:
                                    dedup[dk] = (
                                        float(hv) if hv is not None else None,
                                        float(lv) if lv is not None else None,
                                        float(cv),
                                    )
                            ds = sorted(dedup.keys())
                            pb = (
                                ds,
                                [dedup[k][0] for k in ds],
                                [dedup[k][1] for k in ds],
                                [dedup[k][2] for k in ds],
                            )
                        except sqlite3.OperationalError:
                            pb = ([], [], [], [])
                    pend_bars_cache[asset] = pb
                ds, hs, ls, cs = pb
                if not ds:
                    continue
                import bisect
                pos = bisect.bisect_right(ds, day) - 1
                exact = pos >= 0 and ds[pos] == day
                has_future = pos + 1 < len(ds)
                if not exact:
                    if has_future:
                        to_delete.append((rowid,))
                        excluded += 1
                    continue
                if not has_future:
                    continue
                today_close = cs[pos]
                from config import MOEX_ASSETS
                j = pos + 1
                if asset in MOEX_ASSETS:
                    while j < len(ds) and datetime.strptime(ds[j], "%Y-%m-%d").weekday() >= 5:
                        j += 1
                if j >= len(ds) or today_close == 0:
                    continue
                next_close = cs[j]
                ret = (next_close - today_close) / today_close
                nh, nl = hs[j], ls[j]
                if signal == "WAIT" or (m_ver == "session_v4" and t_act == "HOLD"):
                    correct = None
                elif m_ver == "session_v4" and nh is not None and nl is not None and nh > nl:
                    lo_i = max(0, pos - 19)
                    atr_est = 0.012
                    if pos > lo_i:
                        diffs = [abs(cs[k + 1] - cs[k]) / cs[k] for k in range(lo_i, pos) if cs[k] > 0]
                        if diffs:
                            atr_est = max(0.0025, sum(diffs) / len(diffs))
                    up_exc = (nh - today_close) / today_close
                    dn_exc = (today_close - nl) / today_close
                    if signal == "BUY":
                        correct = 1 if (ret > 0 or (up_exc >= 0.35 * atr_est and dn_exc < 3.0 * atr_est)) else 0
                    else:
                        correct = 1 if (ret < 0 or (dn_exc >= 0.35 * atr_est and up_exc < 3.0 * atr_est)) else 0
                elif signal == "BUY":
                    correct = 1 if ret > 0 else 0
                else:
                    correct = 1 if ret < 0 else 0
                if nh is not None and nl is not None:
                    tr = max(nh - nl, abs(nh - today_close), abs(nl - today_close))
                    act_rng = tr / today_close if today_close > 0 else None
                else:
                    act_rng = None
                to_update.append((ret, correct, act_rng, rowid))
                reconciled += 1
                continue

            df = _load_bars(asset, cache)
            if df is None or len(df) == 0:
                continue
            D = pd.Timestamp(date_str).normalize()
            pos = int(df.index.searchsorted(D, side="right")) - 1
            exact = pos >= 0 and df.index[pos] == D
            has_future = pos + 1 < len(df)

            if not exact:
                if has_future:
                    to_delete.append((rowid,))
                    excluded += 1
                continue

            if anr is not None:
                continue
            if not has_future:
                continue

            today_close = df["close"].iloc[pos]
            next_close = df["close"].iloc[pos + 1]
            if today_close == 0:
                continue
            ret = (next_close - today_close) / today_close
            nh = float(df["high"].iloc[pos + 1]) if "high" in df.columns and pd.notna(df["high"].iloc[pos + 1]) else None
            nl = float(df["low"].iloc[pos + 1]) if "low" in df.columns and pd.notna(df["low"].iloc[pos + 1]) else None

            if signal == "WAIT" or (m_ver == "session_v4" and t_act == "HOLD"):
                correct = None
            elif m_ver == "session_v4" and nh is not None and nl is not None and nh > nl:
                c_slice = df["close"].iloc[max(0, pos - 20) : pos + 1].astype(float)
                atr_est = float(c_slice.pct_change().abs().mean()) if len(c_slice) > 1 else 0.012
                if not (atr_est > 0.0025):
                    atr_est = 0.012
                up_exc = (nh - today_close) / today_close
                dn_exc = (today_close - nl) / today_close
                if signal == "BUY":
                    correct = 1 if (ret > 0 or (up_exc >= 0.35 * atr_est and dn_exc < 3.0 * atr_est)) else 0
                else:
                    correct = 1 if (ret < 0 or (dn_exc >= 0.35 * atr_est and up_exc < 3.0 * atr_est)) else 0
            elif signal == "BUY":
                correct = 1 if ret > 0 else 0
            else:  # SELL
                correct = 1 if ret < 0 else 0

            to_update.append((ret, correct, _next_range(df, pos, asset), rowid))
            reconciled += 1

        if to_delete:
            cur.executemany("DELETE FROM prediction_log WHERE rowid=?", to_delete)
        if to_update:
            cur.executemany(
                "UPDATE prediction_log SET actual_next_ret=?, correct=?, actual_range=? "
                "WHERE rowid=?",
                to_update,
            )
        con.commit()
    return {"pending": pending, "reconciled": reconciled, "excluded": excluded}


def _date_filter(days):
    return (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")


def get_accuracy(asset=None, days=30, model_version=None):
    _prepare()
    cutoff = _date_filter(days)
    params = [cutoff]
    where = "WHERE date >= ? AND signal != 'WAIT' AND correct IS NOT NULL"
    if asset:
        where += " AND asset = ?"
        params.append(asset)
    if model_version:
        where += " AND model_version = ?"
        params.append(model_version)

    df = pd.read_sql(
        f"SELECT signal, correct FROM prediction_log {where}",
        _engine(),
        params=tuple(params),
    )

    if df.empty:
        return {"accuracy": None, "total_predictions": 0, "correct_count": 0, "by_signal": {}}

    total = len(df)
    correct = int(df["correct"].sum())
    accuracy = correct / total if total else None

    by_signal = {}
    for sig in ["BUY", "SELL"]:
        sub = df[df["signal"] == sig]
        count = len(sub)
        acc = sub["correct"].sum() / count if count else None
        by_signal[sig] = {"acc": acc, "count": count}

    return {
        "accuracy": accuracy,
        "total_predictions": total,
        "correct_count": correct,
        "by_signal": by_signal,
    }


def get_accuracy_history(asset=None, window=7, model_version=None):
    _prepare()
    params = []
    where = "WHERE signal != 'WAIT' AND correct IS NOT NULL"
    if asset:
        where += " AND asset = ?"
        params.append(asset)
    if model_version:
        where += " AND model_version = ?"
        params.append(model_version)

    df = pd.read_sql(
        f"SELECT date, correct FROM prediction_log {where} ORDER BY date",
        _engine(),
        params=tuple(params) if params else None,
    )

    if df.empty:
        return pd.DataFrame(columns=["date", "rolling_acc", "predictions_count"])

    daily = df.groupby("date").agg(correct_sum=("correct", "sum"), count=("correct", "count")).reset_index()
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["rolling_correct"] = daily["correct_sum"].rolling(window, min_periods=1).sum()
    daily["rolling_count"] = daily["count"].rolling(window, min_periods=1).sum()
    daily["rolling_acc"] = daily["rolling_correct"] / daily["rolling_count"]
    daily["predictions_count"] = daily["rolling_count"].astype(int)
    return daily[["date", "rolling_acc", "predictions_count"]]


def get_leaderboard(days=30, model_version=None):
    _prepare()
    cutoff = _date_filter(days)
    params = [cutoff]
    where = "WHERE date >= ? AND signal != 'WAIT' AND correct IS NOT NULL"
    if model_version:
        where += " AND model_version = ?"
        params.append(model_version)
    df = pd.read_sql(
        f"SELECT asset, date, signal, correct FROM prediction_log {where}",
        _engine(),
        params=tuple(params),
    )
    cols = ["Asset", "Accuracy", "Predictions", "Correct", "Runs", "Coin"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    # A run of the same side on consecutive calls rides one move: ARM's 9 of 9
    # (2026-10) was 4 BUY on one rally and 5 SELL on one fall, two bets, not
    # nine. Runs counts those bets; Coin is the chance a coin gets at least as
    # many of them right (a run is right when most of its calls are).
    df = df.sort_values(["asset", "date"])
    df["run"] = (df["signal"] != df.groupby("asset")["signal"].shift()).groupby(df["asset"]).cumsum()
    runs = df.groupby(["asset", "run"])["correct"].mean().ge(0.5).groupby("asset").agg(["count", "sum"])
    grp = df.groupby("asset").agg(
        Predictions=("correct", "count"),
        Correct=("correct", "sum"),
    )
    grp = grp.join(runs.rename(columns={"count": "Runs", "sum": "RunsRight"})).reset_index()
    grp = grp[grp["Predictions"] >= 5].copy()
    grp["Accuracy"] = grp["Correct"] / grp["Predictions"]
    grp["Coin"] = [sum(math.comb(n, k) for k in range(int(r), n + 1)) / 2 ** n
                   for n, r in zip(grp["Runs"], grp["RunsRight"])]
    grp = grp.rename(columns={"asset": "Asset"})
    grp = grp.sort_values(["Accuracy", "Runs"], ascending=False).reset_index(drop=True)
    return grp[cols]


def leaderboard_chance(lb):
    """How many board assets show 100%, against what a coin gives if every call
    were an independent flip. A floor: same-side runs make 100% likelier still."""
    if lb is None or lb.empty:
        return {"board": 0, "perfect": 0, "coin": 0.0}
    return {"board": len(lb), "perfect": int((lb["Accuracy"] == 1).sum()),
            "coin": float((0.5 ** lb["Predictions"]).sum())}


def get_daily_stats(days=30, model_version=None):
    _prepare()
    cutoff = _date_filter(days)
    params = [cutoff]
    where = "WHERE date >= ? AND signal != 'WAIT' AND correct IS NOT NULL"
    if model_version:
        where += " AND model_version = ?"
        params.append(model_version)
    df = pd.read_sql(
        f"SELECT date, correct FROM prediction_log {where}",
        _engine(),
        params=tuple(params),
    )

    if df.empty:
        return pd.DataFrame(columns=["Date", "Predictions", "Correct", "Accuracy"])

    daily = df.groupby("date").agg(
        Predictions=("correct", "count"),
        Correct=("correct", "sum"),
    ).reset_index()
    daily["Accuracy"] = daily["Correct"] / daily["Predictions"]
    daily = daily.rename(columns={"date": "Date"})
    return daily.sort_values("Date").reset_index(drop=True)


META_SHADOW_THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60)


def meta_shadow_report(days=30, model_version=None):
    """Shadow evaluation of the meta-sizing gate. Over reconciled directional
    predictions that carry a meta_prob (logged while GTRADE_META_SIZING=shadow), it
    asks: if we gated - kept only signals with meta_prob >= thr and sent the rest to
    WAIT - would the acted-on accuracy beat acting on all of them? That is the
    shadow-active decision signal. Returns {"rows": 0} until shadow data exists."""
    _prepare()
    cutoff = _date_filter(days)
    params = [cutoff]
    where = ("WHERE date >= ? AND signal != 'WAIT' AND correct IS NOT NULL "
             "AND meta_prob IS NOT NULL")
    if model_version:
        where += " AND model_version = ?"
        params.append(model_version)
    df = pd.read_sql(
        f"SELECT correct, meta_prob FROM prediction_log {where}",
        _engine(),
        params=tuple(params),
    )
    if df.empty:
        return {"rows": 0}

    total = len(df)
    base_acc = float(df["correct"].mean())
    sweep = []
    for thr in META_SHADOW_THRESHOLDS:
        kept = df[df["meta_prob"] >= thr]
        n = len(kept)
        acc = float(kept["correct"].mean()) if n else None
        sweep.append({
            "thr": thr,
            "kept": n,
            "coverage": n / total,
            "accuracy": acc,
            "lift": (acc - base_acc) if acc is not None else None,
        })
    hi = df[df["meta_prob"] >= 0.5]["correct"]
    lo = df[df["meta_prob"] < 0.5]["correct"]
    return {
        "rows": total,
        "baseline_accuracy": base_acc,
        "sweep": sweep,
        "discrimination": {
            "high_meta_acc": float(hi.mean()) if len(hi) else None,
            "high_meta_n": len(hi),
            "low_meta_acc": float(lo.mean()) if len(lo) else None,
            "low_meta_n": len(lo),
        },
    }


# --- issued trade levels and what they actually did --------------------------
#
# The same two-step shape as prediction_log: log what was ISSUED on the day, and
# reconcile it against later bars in a separate pass. Levels were the one thing
# the product tells a user to act on that nothing recorded, so "did the levels
# make money" could not be answered for a single day of history.
#
# What is stored is what was SHOWN, trailing stop included. A stop the user never
# saw would make the outcome a measurement of a different strategy.

def _ensure_level_table(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS level_log (
            date TEXT,
            asset TEXT,
            signal TEXT,
            close REAL,
            atr REAL,
            entry_low REAL,
            entry_high REAL,
            stop REAL,
            trailing INTEGER,
            entered INTEGER,
            entry_date TEXT,
            entry_price REAL,
            exit_date TEXT,
            exit_price REAL,
            exit_reason TEXT,
            bars_held INTEGER,
            ret_net REAL,
            target REAL,
            policy_json TEXT
        )
    """)
    cols = {r[1] for r in cur.execute("PRAGMA table_info(level_log)").fetchall()}
    if "target" not in cols:
        cur.execute("ALTER TABLE level_log ADD COLUMN target REAL")
    if "policy_json" not in cols:
        cur.execute("ALTER TABLE level_log ADD COLUMN policy_json TEXT")
    cur.execute("CREATE INDEX IF NOT EXISTS ix_level_log_asset_date "
                "ON level_log (asset, date)")


def _issued_levels(asset, signal):
    """The levels row this asset would show right now, trailing stop included."""
    from core import levels as levels_mod
    from core import positions as positions_mod
    from core import track_record

    track = track_record.asset_track(asset, limit=60)
    segment = None
    if track:
        segs = positions_mod.build_positions(list(reversed(track)))["segments"]
        if segs and segs[-1]["open"]:
            segment = segs[-1]
    from config import FULL_ASSET_MAP
    from core import dashboard
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE

    taleb_hi, risky = dashboard.regime_flags(asset)
    is_fx = "=X" in str(FULL_ASSET_MAP.get(asset, ""))
    leg_cost = (FOREX_COMMISSION + FOREX_SLIPPAGE) if is_fx else (COMMISSION + SLIPPAGE)
    out = levels_mod.levels(track_record.ohlc_series(asset, days=60), signal,
                            segment=segment, taleb_hi=taleb_hi, risky=risky,
                            asset=asset, leg_cost=leg_cost)
    pol = levels_mod.effective_policy(levels_mod.load_policy(),
                                      taleb_hi=taleb_hi, risky=risky)
    pol_clean = {k: v for k, v in pol.items() if k != "qualified"}
    if pol.get("qualified"):
        pol_clean["sniper80"] = True
    if pol["has_chase"] or pol["k_tp"] > 0 or pol["k_trail"] > 0 or pol["k_be"] > 0 or pol.get("qualified"):
        out["_policy"] = pol_clean
    return out


def log_levels(asset, signal, date=None, row=None):
    """Record the levels issued for `asset` today. One row per asset per day."""
    import json as _json

    today = str(date)[:10] if date is not None else datetime.utcnow().strftime("%Y-%m-%d")
    lv = row if row is not None else _issued_levels(asset, signal)
    if not lv or lv.get("status") != "ok":
        return False
    pol_str = _json.dumps(lv["_policy"]) if lv.get("_policy") else None
    with _conn() as con:
        cur = con.cursor()
        _ensure_level_table(cur)
        if not _has_bar(cur, asset, today):
            return False
        if cur.execute("SELECT 1 FROM level_log WHERE date=? AND asset=?",
                       (today, asset)).fetchone():
            return False
        cur.execute(
            """INSERT INTO level_log
               (date, asset, signal, close, atr, entry_low, entry_high, stop,
                trailing, entered, entry_date, entry_price, exit_date,
                exit_price, exit_reason, bars_held, ret_net, target, policy_json)
               VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,?,?)""",
            (today, asset, signal, lv["close"], lv["atr"], lv["entry_low"],
             lv["entry_high"], lv["stop"], 1 if lv["trailing"] else 0,
             lv.get("target"), pol_str))
        con.commit()
    return True


def _load_ohlc(asset, cache):
    """Date-indexed OHLC for one asset, cached for one reconcile pass."""
    if asset in cache:
        return cache[asset]
    try:
        df = pd.read_sql(f'SELECT Date, Open, High, Low, Close FROM "{_price_table(asset)}" '
                         f'ORDER BY Date', _engine(), index_col="Date")
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
    except Exception:
        df = None
    cache[asset] = df
    return df


def _shown_signals(cur, asset):
    """{date: side in force} for one asset, for the exit rule.

    Where the timing policy logged an action, the side is the POLICY's held
    position (ENTER sets it, EXIT / STAY_OUT clear it, HOLD keeps it), so its
    min_hold and hysteresis reach the journal: until 10-27 every raw signal flip
    closed the trade and one-bar trades stayed at ~48% after min_hold_days=6.
    Days without an action keep the signal the user was shown.
    """
    rows = cur.execute(
        "SELECT date, COALESCE(sig_shown, signal), timing_action FROM prediction_log "
        "WHERE asset=? ORDER BY date", (asset,)).fetchall()
    out, pos = {}, 0
    for d, sig, act in rows:
        if not act:
            out[d] = sig
            pos = 1 if sig == "BUY" else -1 if sig == "SELL" else 0
            continue
        if act.startswith("ENTER:"):
            pos = int(act.split(":")[1])
        elif act in ("EXIT", "STAY_OUT"):
            pos = 0
        out[d] = "BUY" if pos > 0 else "SELL" if pos < 0 else "WAIT"
    return out


def _resolve_level_row(row, df, shown, leg_cost, extra=None):
    """Adapter: one level_log row plus this asset's bars -> core.levels.resolve_trade.

    The rule itself lives in core/levels.py so the fitter in train_levels.py
    optimises exactly what this journal scores.
    """
    import json as _json

    from core.levels import resolve_trade

    date_str, signal, entry_low, entry_high, stop = row
    side = 1 if signal == "BUY" else -1 if signal == "SELL" else 0
    if not side or df is None or len(df) == 0:
        return None
    start = int(df.index.searchsorted(pd.Timestamp(date_str).normalize(),
                                      side="right"))
    after = df.iloc[start:]
    if len(after) == 0:
        return None
    bars = list(zip(after["open"], after["high"], after["low"], after["close"]))
    days = [d.strftime("%Y-%m-%d") for d in after.index]
    sides = []
    for day in days:
        sig = shown.get(day)
        sides.append(side if sig is None else
                     (1 if sig == "BUY" else -1 if sig == "SELL" else 0))
    kw = {}
    if extra:
        atr_val, target_val, pol_json = extra
        if target_val is not None:
            kw["target"] = float(target_val)
        if atr_val is not None:
            kw["atr"] = float(atr_val)
        if pol_json:
            try:
                pol = _json.loads(pol_json) if isinstance(pol_json, str) else pol_json
                kw.update(
                    k_stop=pol.get("k_stop"),
                    k_tp=float(pol.get("k_tp") or 0.0),
                    k_trail=float(pol.get("k_trail") or 0.0),
                    k_trail_arm=float(pol.get("k_trail_arm") or 0.0),
                    k_be=float(pol.get("k_be") or 0.0),
                    max_wait=int(pol.get("max_wait") or 60),
                    anchor_entry=bool(pol.get("has_chase")),
                    min_hold_bars=int(pol.get("min_hold_bars") or 1),
                )
            except Exception:
                pass
    out = resolve_trade(side, entry_low, entry_high, stop, bars, sides, leg_cost, **kw)
    if out is None:
        return None
    if out.get("entered"):
        out["entry_date"] = days[out.pop("entry_index")]
        out["exit_date"] = days[out.pop("exit_index")]
    return out


# --- intraday reach: what the card quoted, and whether the session touched it -
#
# The third journal, and the same two-step shape as the other two: store what
# was QUOTED on the session's first bar, reconcile it against the finished
# session later. Until 2026-09-15 the card computed the touch and threw it
# away, so the one number the asset page states as odds could not be checked
# against a single day of history.
#
# There is no `correct` column here on purpose. A signal has a side and can be
# right or wrong; a reach quote has neither. What it can be is CALIBRATED - it
# says 65% and the level is touched on 65% of such sessions - so the outcome is
# a touch and the score is a Brier and a reliability table, computed with the
# same core.intraday_reach functions the pre-registered gate used.

def _ensure_reach_table(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS intraday_reach_log (
            session TEXT NOT NULL,
            asset   TEXT NOT NULL,
            side    TEXT NOT NULL,
            level   REAL,
            k       REAL,
            dist    REAL,
            probability REAL,
            cutoff  TEXT,
            reached INTEGER,
            PRIMARY KEY (session, asset, side)
        )
    """)


def log_intraday_reach(asset, rows=None):
    """Store today's reach quotes for one asset. Returns rows written.

    INSERT OR IGNORE on (session, asset, side): a second call on the same
    session must not overwrite the quote, because the quote is only true at the
    first bar and a later call would silently re-state it from mid-session.
    """
    if rows is None:
        from core import dashboard
        got = dashboard.intraday_quotes(asset)
        rows = got or []
    if not rows:
        return 0
    written = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_reach_table(cur)
        for r in rows:
            cur.execute(
                "INSERT OR IGNORE INTO intraday_reach_log "
                "(session, asset, side, level, k, dist, probability, cutoff, reached) "
                "VALUES (?,?,?,?,?,?,?,?,NULL)",
                (r["session"], asset, r["side"], r["level"], r["k"], r["dist"],
                 r["probability"], r.get("cutoff")))
            written += cur.rowcount
        con.commit()
    return written


def log_intraday_reach_batch(assets):
    """Store today's reach quotes for many assets using ONE intraday.db and ONE market.db connection."""
    import intraday_fetch
    from core import intraday_card

    if not assets or not os.path.exists(intraday_fetch.DB_PATH):
        return 0
    since_iso = (datetime.utcnow() - timedelta(days=80)).strftime("%Y-%m-%d")
    to_insert = []
    icon = sqlite3.connect(intraday_fetch.DB_PATH, timeout=30.0)
    try:
        try:
            icon.execute("PRAGMA cache_size = -64000")
            icon.execute("PRAGMA temp_store = MEMORY")
            icon.execute("PRAGMA mmap_size = 268435456")
        except sqlite3.Error:
            pass
        has_bars = icon.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars_1h'"
        ).fetchone() is not None
        if not has_bars:
            return 0
        tz_map = {}
        try:
            for a, z in icon.execute("SELECT asset, tz FROM asset_tz").fetchall():
                tz_map[a] = z
        except sqlite3.Error:
            pass
        for asset in assets:
            tz = tz_map.get(asset)
            if not tz:
                continue
            try:
                bars = intraday_fetch.load(asset, since=since_iso, con=icon)
                if not bars:
                    continue
                got = intraday_card.reach_quotes(asset, bars, tz) or []
                for r in got:
                    to_insert.append((
                        r["session"], asset, r["side"], r["level"], r["k"],
                        r["dist"], r["probability"], r.get("cutoff"),
                    ))
            except Exception:
                continue
    finally:
        icon.close()
    if not to_insert:
        return 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_reach_table(cur)
        before = con.total_changes
        cur.executemany(
            "INSERT OR IGNORE INTO intraday_reach_log "
            "(session, asset, side, level, k, dist, probability, cutoff, reached) "
            "VALUES (?,?,?,?,?,?,?,?,NULL)",
            to_insert,
        )
        con.commit()
        return con.total_changes - before


def update_intraday_reach():
    """Score quotes whose session has since closed. Idempotent.

    Loads only hourly bars from (min_pending_session - 5 days) over ONE shared
    intraday.db connection instead of scanning 2 years of hourly bars per asset.
    """
    import intraday_fetch
    from core.intraday import session_table, session_zone, sessionize
    from intraday_fetch import load, load_tz

    scored, pending = 0, 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_reach_table(cur)
        rows = cur.execute(
            "SELECT session, asset, side, level FROM intraday_reach_log "
            "WHERE reached IS NULL ORDER BY asset").fetchall()
        if not rows:
            return {"scored": 0, "pending": 0}
        min_sess_by_asset = {}
        for session, asset, _side, _level in rows:
            prev = min_sess_by_asset.get(asset)
            if prev is None or session < prev:
                min_sess_by_asset[asset] = session

        icon = None
        if os.path.exists(intraday_fetch.DB_PATH):
            icon = sqlite3.connect(intraday_fetch.DB_PATH, timeout=30.0)
            try:
                icon.execute("PRAGMA cache_size = -64000")
                icon.execute("PRAGMA temp_store = MEMORY")
                icon.execute("PRAGMA mmap_size = 268435456")
            except sqlite3.Error:
                pass
        cache = {}
        updates = []
        try:
            for session, asset, side, level in rows:
                if asset not in cache:
                    try:
                        ms = min_sess_by_asset[asset]
                        since_dt = (pd.Timestamp(ms) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
                    except Exception:
                        since_dt = None
                    try:
                        bars = load(asset, since=since_dt, con=icon)
                    except TypeError:
                        bars = load(asset)
                    try:
                        tz = load_tz(asset, con=icon)
                    except TypeError:
                        tz = load_tz(asset)
                    if not bars or not tz:
                        cache[asset] = None
                    else:
                        df = sessionize(bars, session_zone(asset, tz))
                        cache[asset] = session_table(df) if len(df) else None
                st = cache[asset]
                if st is None or session not in st.index:
                    pending += 1
                    continue
                later = [s for s in st.index if s > session]
                if not later:
                    pending += 1
                    continue
                row = st.loc[session]
                hit = (float(row["high"]) >= level if side == "upper"
                       else float(row["low"]) <= level)
                updates.append((1 if hit else 0, session, asset, side))
                scored += 1
        finally:
            if icon is not None:
                icon.close()
        if updates:
            cur.executemany(
                "UPDATE intraday_reach_log SET reached=? "
                "WHERE session=? AND asset=? AND side=?",
                updates,
            )
        con.commit()
    return {"scored": scored, "pending": pending}


def intraday_reach_summary(days=None):
    """Calibration of the quoted odds: Brier, reliability bands, hit rate.

    None everywhere when nothing has been scored, which is the honest answer on
    a young journal rather than a zero that reads as a measured result.
    """
    from core.intraday_reach import brier, reliability

    with _conn() as con:
        cur = con.cursor()
        _ensure_reach_table(cur)
        where, args = "WHERE reached IS NOT NULL", []
        if days:
            cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
            where += " AND session >= ?"
            args = [cutoff]
        rows = cur.execute(
            "SELECT probability, reached, side FROM intraday_reach_log " + where,
            args).fetchall()
        quoted = cur.execute(
            "SELECT COUNT(*), SUM(reached IS NULL), MIN(session), MAX(session) "
            "FROM intraday_reach_log").fetchone()
    issued, unresolved, first, last = quoted
    out = {"quoted": issued or 0, "pending": unresolved or 0,
           "scored": len(rows), "first": first, "last": last,
           "brier": None, "hit_rate": None, "mean_quoted": None,
           "bands": [], "by_side": {}}
    if not rows:
        return out
    p = [float(r[0]) for r in rows]
    y = [int(r[1]) for r in rows]
    out["brier"] = brier(y, p)
    out["hit_rate"] = sum(y) / len(y)
    out["mean_quoted"] = sum(p) / len(p)
    out["bands"] = [{"lo": lo, "hi": hi, "n": n, "quoted": q, "realised": r}
                    for lo, hi, n, q, r in reliability(y, p)]
    for name in ("upper", "lower"):
        sub = [(float(a), int(b)) for a, b, s in rows if s == name]
        if sub:
            out["by_side"][name] = {
                "n": len(sub),
                "quoted": sum(a for a, _ in sub) / len(sub),
                "realised": sum(b for _, b in sub) / len(sub),
            }
    return out


def intraday_reach_lines(s=None):
    """intraday_reach_summary as console text, for the __main__ block."""
    s = intraday_reach_summary() if s is None else s
    if not s["quoted"]:
        return ["=== INTRADAY REACH ===",
                ("No reach quotes stored yet. predict.py writes one row per "
                 "asset per side per session.")]
    out = ["=== INTRADAY REACH (%s to %s) ===" % (s["first"], s["last"]),
           "Quoted   : %d  (%d scored, %d awaiting the session to close)"
           % (s["quoted"], s["scored"], s["pending"])]
    if not s["scored"]:
        out.append("Nothing has been scored yet. A quote resolves once the "
                   "hourly store holds a later session.")
        return out
    out += ["Brier    : %.4f  (0.25 is a coin, lower is better)" % s["brier"],
            "Quoted   : %.1f%% on average, touched %.1f%% of the time"
            % (100.0 * s["mean_quoted"], 100.0 * s["hit_rate"])]
    for band in s["bands"]:
        out.append("   %.0f-%.0f%%  n=%-5d  said %.1f%%, happened %.1f%%"
                   % (100 * band["lo"], 100 * band["hi"], band["n"],
                      100 * band["quoted"], 100 * band["realised"]))
    for name, v in s["by_side"].items():
        out.append("   %-6s n=%-5d said %.1f%%, happened %.1f%%"
                   % (name, v["n"], 100 * v["quoted"], 100 * v["realised"]))
    return out


def range_summary(model_version=None):
    """Live check of the HAR range forecast logged beside each signal.

    A calibrated forecast is exceeded on about half the days at `typical` and one
    day in ten at `q90`. Counts every logged asset-day with an outcome, signal
    or not, since the range forecast does not depend on the call."""
    _prepare()
    mv_clause = " AND model_version = ?" if model_version else ""
    mv_params = (model_version,) if model_version else ()
    with _conn() as con:
        try:
            rows = con.execute(
                "SELECT har_typical, har_q90, actual_range FROM prediction_log "
                "WHERE har_typical IS NOT NULL AND actual_range IS NOT NULL" + mv_clause,
                mv_params,
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        try:
            calls = con.execute(
                "SELECT har_ratio, correct FROM prediction_log WHERE har_ratio IS NOT NULL "
                "AND correct IS NOT NULL AND signal IN ('BUY','SELL')" + mv_clause,
                mv_params,
            ).fetchall()
        except sqlite3.OperationalError:
            calls = []
    n = len(rows)
    out = {"n": n, "by_regime": _accuracy_by_regime(calls)}
    if n:
        out.update(over_typical=sum(a > t for t, _q, a in rows) / n,
                   over_q90=sum(a > q for _t, q, a in rows) / n,
                   se=(0.25 / n) ** 0.5)
    return out


def _accuracy_by_regime(calls):
    """Direction accuracy of the model's calls on calm / normal / wide days (the
    radar's cut points), each with a 2-se band."""
    from core.dashboard import RANGE_CALM, RANGE_WIDE
    groups = {"calm": [], "normal": [], "wide": []}
    for ratio, correct in calls:
        key = "wide" if ratio >= RANGE_WIDE else "calm" if ratio <= RANGE_CALM else "normal"
        groups[key].append(correct)
    out = []
    for label, hits in groups.items():
        n = len(hits)
        acc = sum(hits) / n if n else None
        band = 2 * (0.25 / n) ** 0.5 if n else None
        out.append({"label": label, "n": n, "acc": acc,
                    "lo": acc - band if n else None, "hi": acc + band if n else None})
    return out


def level_summary(days=None):
    """What the issued levels actually did, or as much of it as has resolved.

    The journal had no reader at all: it was written every day and scored on the
    next run, and the only way to see either was SQL by hand. So the one number
    the product tells a person to act on was measurable and unmeasured.

    Two populations, deliberately separate. `resolved` counts issues whose fate
    is known, and `entered` counts the subset that ever filled - a wide entry
    zone means many issues honestly end `no_entry`, and folding those into the
    return would report a strategy that took trades it never took. avg_ret and
    win_pct are over ENTERED rows only, for that reason.

    Everything is None when nothing has resolved yet, which is the truthful
    answer on a young journal rather than a zero that reads as a flat result.
    """
    from core import levels as levels_mod
    ev = levels_mod.policy_evidence()
    sniper_active = bool(ev and ev.get("objective") == "sniper80")
    with _conn() as con:
        cur = con.cursor()
        _ensure_level_table(cur)
        clauses, args = [], []
        if days:
            cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
            clauses.append("date >= ?")
            args.append(cutoff)
        if sniper_active:
            clauses.append("policy_json LIKE '%\"sniper80\": true%'")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        row = cur.execute(
            "SELECT COUNT(*), "
            "       SUM(exit_reason IS NOT NULL), "
            "       SUM(entered = 1), "
            "       SUM(exit_reason = 'stop'), "
            "       SUM(exit_reason = 'tp'), "
            "       SUM(exit_reason = 'signal'), "
            "       SUM(exit_reason = 'no_entry'), "
            "       AVG(CASE WHEN entered = 1 THEN ret_net END), "
            "       SUM(CASE WHEN entered = 1 AND ret_net > 0 THEN 1 ELSE 0 END), "
            "       MIN(date), MAX(date) "
            "FROM level_log" + where, args).fetchone()
        issued, resolved, entered, stopped, targets, flipped, no_entry, avg_ret, wins, d0, d1 = row
    entered = entered or 0
    out_sum = {
        "issued": issued or 0, "resolved": resolved or 0, "entered": entered,
        "pending": (issued or 0) - (resolved or 0),
        "stopped": stopped or 0, "targets": targets or 0,
        "flipped": flipped or 0, "no_entry": no_entry or 0,
        "avg_ret": float(avg_ret) if avg_ret is not None else None,
        "win_pct": (100.0 * (wins or 0) / entered) if entered else None,
        "first": d0, "last": d1,
    }
    if sniper_active and ev:
        out_sum.update(
            sniper_wr=ev.get("test_win_rate"),
            sniper_ret=ev.get("test_mean_ret"),
            sniper_trades=ev.get("test_trades"),
            sniper_assets=ev.get("n_qualified"),
        )
    return out_sum


def level_summary_lines(s=None):
    """level_summary as console text, for the __main__ block and for a log."""
    s = level_summary() if s is None else s
    if not s["issued"]:
        return ["=== TRADE LEVELS ===",
                ("No levels issued yet. predict.py writes one row per actionable "
                 "asset per day.")]
    out = ["=== TRADE LEVELS (%s to %s) ===" % (s["first"], s["last"]),
           "Issued   : %d  (%d resolved, %d still open)"
           % (s["issued"], s["resolved"], s["pending"])]
    if not s["resolved"]:
        out.append("Nothing has resolved yet, so there is no outcome to report. "
                   "A trade resolves when the stop is hit or the signal turns away.")
        return out
    tp_part = (", %d at target" % s["targets"]) if s.get("targets") else ""
    out += ["Filled   : %d of %d resolved (%d never reached the entry zone)"
            % (s["entered"], s["resolved"], s["no_entry"]),
            "Exits    : %d on the stop%s, %d on the signal turning"
            % (s["stopped"], tp_part, s["flipped"])]
    if s["entered"]:
        out += ["Net/trade: %+.4f  (both legs charged)" % s["avg_ret"],
                "Winners  : %.1f%% of filled trades" % s["win_pct"]]
    return out


def update_level_outcomes():
    """Score every issued level that has since resolved. Idempotent."""
    from config import FULL_ASSET_MAP
    from core.backtesting import (
        COMMISSION,
        FOREX_COMMISSION,
        FOREX_SLIPPAGE,
        SLIPPAGE,
    )

    leg_std = COMMISSION + SLIPPAGE
    leg_fx = FOREX_COMMISSION + FOREX_SLIPPAGE
    fx_assets = {k for k, v in FULL_ASSET_MAP.items() if "=X" in str(v)}
    cache, shown_cache = {}, {}
    resolved = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_level_table(cur)
        _ensure_table(cur)
        rows = cur.execute(
            "SELECT rowid, date, asset, signal, entry_low, entry_high, stop, "
            "trailing, atr, target, policy_json "
            "FROM level_log WHERE exit_reason IS NULL").fetchall()
        pending = len(rows)
        skipped = 0
        for (rowid, date_str, asset, signal, lo, hi, stop,
             trailing, atr_val, target_val, pol_json) in rows:
            if trailing:
                cur.execute(
                    "UPDATE level_log SET exit_reason=? WHERE rowid=?",
                    ("not a setup: position already open", rowid))
                skipped += 1
                continue
            if asset not in shown_cache:
                shown_cache[asset] = _shown_signals(cur, asset)
            leg_cost = leg_fx if asset in fx_assets else leg_std
            out = _resolve_level_row(
                (date_str, signal, lo, hi, stop),
                _load_ohlc(asset, cache), shown_cache[asset], leg_cost,
                extra=(atr_val, target_val, pol_json))
            if out is None:
                continue
            cur.execute(
                "UPDATE level_log SET entered=?, entry_date=?, entry_price=?, "
                "exit_date=?, exit_price=?, exit_reason=?, bars_held=?, ret_net=? "
                "WHERE rowid=?",
                (out.get("entered"), out.get("entry_date"), out.get("entry_price"),
                 out.get("exit_date"), out.get("exit_price"), out["exit_reason"],
                 out.get("bars_held"), out.get("ret_net"), rowid))
            resolved += 1
        con.commit()
    return {"pending": pending, "resolved": resolved, "not_setups": skipped}


# `probability` is P(up), so a SELL's confidence is 1 - probability, not
# probability itself: bucketing on raw probability puts every SELL below
# 0.50 regardless of how confident it was, and a bucket floor of 0.50 then
# silently drops the whole SELL book (2769 of 4961 reconciled rows measured
# 2026-08-24, 56 percent of the sample). Buckets are over
# MAX(probability, 1 - probability), the axis that covers both books. The
# (0.50, 0.55) band is dropped: on the same measurement only 10 of 4961 rows
# land there, too few to read.
CALIBRATION_BUCKETS = ((0.55, 0.60), (0.60, 0.70), (0.70, 1.01))


_REC_COLS = ("date TEXT, asset TEXT, rule_version TEXT, headline TEXT, reason TEXT, "
             "side INTEGER, raw_signal TEXT, raw_prob REAL, timing_action TEXT, "
             "hold INTEGER, expected_move REAL, acc_needed REAL, record_hit REAL, "
             "record_n INTEGER, record_pooled INTEGER, entry_low REAL, entry_high REAL, "
             "stop REAL, target REAL, close REAL, actual_ret REAL, correct INTEGER, "
             "entry_touched INTEGER, stop_hit INTEGER, target_hit INTEGER, hit_first TEXT, "
             "bars_to_outcome INTEGER, raw_counterfactual_ret REAL")


def _ensure_rec_table(cur):
    cur.execute(f"CREATE TABLE IF NOT EXISTS recommendation_log ({_REC_COLS})")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_rec_log "
                "ON recommendation_log (date, asset, rule_version)")


def log_recommendations(tickets, date=None):
    """Record what each asset's recommendation said today; returns rows written.

    One row per asset per day per rule version, so a second predict run on one
    day changes nothing and a new rule version starts its own record."""
    written = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_rec_table(cur)
        for t in tickets.values():
            day = date or t.get("date")
            raw, rec = t.get("raw") or {}, t.get("record") or {}
            cur.execute(
                "INSERT OR IGNORE INTO recommendation_log (date, asset, rule_version, "
                "headline, reason, side, raw_signal, raw_prob, timing_action, hold, "
                "expected_move, acc_needed, record_hit, record_n, record_pooled, entry_low, "
                "entry_high, stop, target, close) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (day, t["asset"], t["rule"], t["headline"], t["reason"], t.get("side") or 0,
                 raw.get("signal"), raw.get("probability"), raw.get("timing_action"),
                 t.get("hold"), t.get("move"), t.get("acc_needed"), rec.get("hit"),
                 rec.get("n"), 1 if rec.get("pooled") else 0, t.get("entry_low"),
                 t.get("entry_high"), t.get("stop"), t.get("target"), t.get("close")))
            written += cur.rowcount
        con.commit()
    return written


def _rec_outcome(row, df):
    """Outcome fields of one journal row once its hold has elapsed, else None.

    `correct` answers the question the shown headline asked: ENTER and HOLD
    were right when the close moved in their side, EXIT when it moved against
    the side that was left, FLAT over a raw entry when that entry would have
    lost after costs. A FLAT with nothing to enter has no verdict."""
    from core.recommendation import entry_side, round_trip_cost
    from policy_status import forex_assets
    day = pd.Timestamp(row["date"]).normalize()
    if df is None or day not in df.index:
        return None
    i = df.index.get_loc(day)
    hold = int(row["hold"] or 1)
    if i + hold >= len(df):
        return None
    path = df.iloc[i + 1:i + hold + 1]
    start, end = float(df["close"].iloc[i]), float(path["close"].iloc[-1])
    ret = end / start - 1
    side = int(row["side"] or 0)
    raw_side = entry_side(row["timing_action"])
    cost = round_trip_cost(row["asset"], forex_assets())
    out = {"actual_ret": ret, "bars_to_outcome": hold,
           "raw_counterfactual_ret": (raw_side * ret - cost) if raw_side else None}
    lo, hi, stop, target = row["entry_low"], row["entry_high"], row["stop"], row["target"]
    first = "neither"
    touched = stop_hit = target_hit = 0
    no_zone = lo is None or hi is None
    for k, (_, b) in enumerate(path.iterrows(), start=1):
        touch_bar = False
        if not touched and (no_zone or (b["low"] <= hi and b["high"] >= lo)):
            touched, touch_bar = 1, True
        if not touched:
            # no position until the entry zone is reached: a stop or target hit
            # before then belongs to a trade that was never opened
            continue
        s_hit = bool(stop is not None and side
                     and ((b["low"] <= stop) if side > 0 else (b["high"] >= stop)))
        # on the bar that fills the entry, a target print may have come first:
        # only the stop is credited there (the conservative order)
        t_hit = bool(target is not None and side and not touch_bar
                     and ((b["high"] >= target) if side > 0 else (b["low"] <= target)))
        if first == "neither" and (s_hit or t_hit):
            # both inside one daily bar: the stop is assumed to have come first
            first = "stop" if s_hit else "target"
            out["bars_to_outcome"] = k
        stop_hit |= int(s_hit)
        target_hit |= int(t_hit)
    if no_zone:
        touched = 0
    head = row["headline"]
    if head in ("ENTER LONG", "ENTER SHORT", "HOLD"):
        correct = int(side * ret > 0)
    elif head == "EXIT":
        correct = int(side * ret < 0)
    elif raw_side:
        correct = int(out["raw_counterfactual_ret"] <= 0)
    else:
        correct = None
    return out | {"correct": correct, "entry_touched": touched, "stop_hit": stop_hit,
                  "target_hit": target_hit, "hit_first": first}


def update_recommendation_outcomes():
    """Fill outcomes for rows whose hold has elapsed; returns rows resolved."""
    done, cache = 0, {}
    with _conn() as con:
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        _ensure_rec_table(cur)
        rows = cur.execute("SELECT rowid, * FROM recommendation_log WHERE actual_ret IS NULL "
                           "AND (hit_first IS NULL OR hit_first != 'no_bar')").fetchall()
        for r in rows:
            df = _load_ohlc(r["asset"], cache)
            day = pd.Timestamp(r["date"]).normalize()
            if df is not None and len(df) and day not in df.index and day < df.index[-1]:
                # dated on a day the asset never traded: nothing can ever score it
                cur.execute("UPDATE recommendation_log SET hit_first='no_bar' WHERE rowid=?",
                            (r["rowid"],))
                continue
            out = _rec_outcome(r, df)
            if out is None:
                continue
            sets = ", ".join(f"{k}=?" for k in out)
            cur.execute(f"UPDATE recommendation_log SET {sets} WHERE rowid=?",
                        (*out.values(), r["rowid"]))
            done += 1
        con.commit()
    return done


def _has_table(cur, name):
    return cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                       (name,)).fetchone() is not None


def recommendation_rows(asset=None, limit=60):
    """Journal rows newest first, for the card and the Accuracy panel."""
    with _conn() as con:
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        if not _has_table(cur, "recommendation_log"):
            return []
        q, args = "SELECT * FROM recommendation_log", ()
        if asset:
            q, args = q + " WHERE asset=?", (asset,)
        return [dict(r) for r in cur.execute(q + " ORDER BY date DESC LIMIT ?",
                                             (*args, limit))]


def _ensure_rec_intraday_table(cur):
    cur.execute("CREATE TABLE IF NOT EXISTS recommendation_intraday_log (date TEXT, "
                "asset TEXT, bar_ts TEXT, state TEXT, price REAL, side INTEGER, "
                "plan_entry REAL, stop REAL, close_ret_vs_plan REAL, stop_held INTEGER)")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_rec_intraday "
                "ON recommendation_intraday_log (asset, bar_ts)")


def log_rec_intraday(asset, state, date=None):
    """One row per hourly bar a refresh looked at; False when already stored."""
    if not state or state.get("state") in (None, "no_bars") or not state.get("ts"):
        return False
    day = date or str(state["ts"])[:10]
    with _conn() as con:
        cur = con.cursor()
        _ensure_rec_intraday_table(cur)
        cur.execute("INSERT OR IGNORE INTO recommendation_intraday_log (date, asset, bar_ts, "
                    "state, price, side, plan_entry, stop) VALUES (?,?,?,?,?,?,?,?)",
                    (day, asset, str(state["ts"]), state["state"], state.get("price"),
                     state.get("side"), state.get("plan_entry"), state.get("stop")))
        con.commit()
        return cur.rowcount == 1


def update_rec_intraday_outcomes():
    """At the session close: how the close compares with the planned entry, and
    whether the stop held through the day. Returns rows resolved."""
    done, cache = 0, {}
    with _conn() as con:
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        _ensure_rec_intraday_table(cur)
        rows = cur.execute("SELECT rowid, * FROM recommendation_intraday_log "
                           "WHERE close_ret_vs_plan IS NULL").fetchall()
        for r in rows:
            df = _load_ohlc(r["asset"], cache)
            day = pd.Timestamp(r["date"]).normalize()
            # the daily fetcher stores the live session too: wait for it to end
            if day >= pd.Timestamp(datetime.utcnow().date()):
                continue
            if df is None or day not in df.index or not r["plan_entry"]:
                continue
            bar = df.loc[day]
            side = int(r["side"] or 0)
            held = None if r["stop"] is None or not side else int(
                (bar["low"] > r["stop"]) if side > 0 else (bar["high"] < r["stop"]))
            cur.execute("UPDATE recommendation_intraday_log SET close_ret_vs_plan=?, "
                        "stop_held=? WHERE rowid=?",
                        (float(bar["close"]) / r["plan_entry"] - 1, held, r["rowid"]))
            done += 1
        con.commit()
    return done


def recommendation_record(asset, rule=None):
    """Matured ENTER outcomes of the journal for one asset, oldest first.

    The same question the replay over prediction_log asks: did the close move
    in the ENTER's side over the hold. It holds for every row whose timing
    decision was an ENTER, whatever headline was shown over it."""
    from core.recommendation import RULE_VERSION
    rule = rule or RULE_VERSION
    with _conn() as con:
        cur = con.cursor()
        if not _has_table(cur, "recommendation_log"):
            return []
        rows = cur.execute(
            "SELECT CASE WHEN timing_action = 'ENTER:+1' THEN actual_ret > 0 "
            "ELSE actual_ret < 0 END FROM recommendation_log "
            "WHERE asset=? AND rule_version=? AND timing_action LIKE 'ENTER:%' "
            "AND actual_ret IS NOT NULL AND actual_ret != 0 ORDER BY date",
            (asset, rule)).fetchall()
    return [bool(c) for (c,) in rows]


def recommendation_records(rule=None):
    """{asset: matured ENTER outcomes, oldest first} for every asset in one read: what
    recommendation_record gives one asset at a time (a connection each, which was 11 of
    the 47 seconds the tickets took to build)."""
    from core.recommendation import RULE_VERSION
    rule = rule or RULE_VERSION
    out = {}
    with _conn() as con:
        cur = con.cursor()
        if not _has_table(cur, "recommendation_log"):
            return out
        for asset, hit in cur.execute(
                "SELECT asset, CASE WHEN timing_action = 'ENTER:+1' THEN actual_ret > 0 "
                "ELSE actual_ret < 0 END FROM recommendation_log "
                "WHERE rule_version=? AND timing_action LIKE 'ENTER:%' "
                "AND actual_ret IS NOT NULL AND actual_ret != 0 ORDER BY asset, date", (rule,)):
            out.setdefault(asset, []).append(bool(hit))
    return out


def recommendation_summary(days=None):
    """Accuracy of what was shown, split by kind, beside the raw ENTER it came from.

    RAW ENTER is the models' own entry over the same hold, scored on direction
    like the ENTER headline, so the panel shows what the gate kept and what it
    threw away on one yardstick."""
    from core.recommendation import wilson_lower
    with _conn() as con:
        cur = con.cursor()
        rows = []
        if _has_table(cur, "recommendation_log"):
            q = ("SELECT headline, correct, timing_action, actual_ret, stop_hit, target_hit, "
                 "side, stop, target FROM recommendation_log WHERE actual_ret IS NOT NULL")
            args = ()
            if days:
                q, args = q + " AND date >= ?", (_date_filter(days),)
            rows = cur.execute(q, args).fetchall()

    def line(kind, xs):
        n, k = len(xs), sum(xs)
        if not n:
            return {"kind": kind, "n": 0, "acc": None, "lo": None, "hi": None}
        return {"kind": kind, "n": n, "acc": k / n, "lo": wilson_lower(k, n),
                "hi": 1 - wilson_lower(n - k, n)}

    kinds = {"ENTER": [], "EXIT": [], "HOLD": [], "FLAT": []}
    raw = []
    stops = targets = 0
    with_stop = with_target = 0
    for head, corr, act, ret, s_hit, t_hit, side, stop, target in rows:
        key = "ENTER" if (head or "").startswith("ENTER") else head
        if corr is not None and key in kinds:
            kinds[key].append(int(corr))
        # scored like the ENTER headline, on direction before costs, so the two
        # lines compare the gate and not two different yardsticks
        if act in ("ENTER:+1", "ENTER:-1") and ret:
            raw.append(int((ret > 0) == (act == "ENTER:+1")))
        # shares among rows that had a position side and the level in question
        if side and stop is not None:
            with_stop += 1
            stops += s_hit or 0
        if side and target is not None:
            with_target += 1
            targets += t_hit or 0
    n = len(rows)
    return {"rows": [line(k, v) for k, v in kinds.items()] + [line("RAW ENTER", raw)],
            "n": n, "stop_share": stops / with_stop if with_stop else None,
            "target_share": targets / with_target if with_target else None}


def _ensure_ta_log(cur):
    cur.execute("CREATE TABLE IF NOT EXISTS ta_signal_log (date TEXT, asset TEXT, signal TEXT, "
                "side INTEGER, horizon INTEGER, actual_ret REAL, correct INTEGER)")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_ta_log "
                "ON ta_signal_log (date, asset, signal, horizon)")
    # ta_live_record looks up by asset: without this every call scanned the whole journal (~65 ms)
    cur.execute("CREATE INDEX IF NOT EXISTS ix_ta_log_asset "
                "ON ta_signal_log (asset, signal, horizon)")


def log_ta_events(rows):
    """Journal today's TA events, one row per signal and horizon; returns rows written."""
    written = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_ta_log(cur)
        for r in rows:
            cur.execute("INSERT OR IGNORE INTO ta_signal_log (date, asset, signal, side, horizon) "
                        "VALUES (?,?,?,?,?)",
                        (r["date"], r["asset"], r["signal"], int(r["side"]), int(r["horizon"])))
            written += cur.rowcount
        con.commit()
    return written


def update_ta_outcomes():
    """Score TA events whose horizon has elapsed; returns rows resolved."""
    done = 0
    with _conn() as con:
        cur = con.cursor()
        _ensure_ta_log(cur)
        rows = cur.execute(
            "SELECT rowid, asset, date, side, horizon FROM ta_signal_log "
            "WHERE actual_ret IS NULL ORDER BY asset"
        ).fetchall()
        if not rows:
            return 0
        min_date = {}
        for _rid, asset, d_str, _side, _h in rows:
            d10 = str(d_str)[:10]
            prev = min_date.get(asset)
            if prev is None or d10 < prev:
                min_date[asset] = d10
        existing_tables = {
            r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        series_cache = {}
        updates = []
        for rowid, asset, d_str, side, horizon in rows:
            entry = series_cache.get(asset)
            if entry is None:
                tbl = _price_table(asset)
                if tbl not in existing_tables:
                    entry = ({}, [], [], [])
                else:
                    try:
                        tcols = {
                            c[1].lower(): c[1]
                            for c in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()
                        }
                        c_col = tcols.get("close", "Close")
                        h_sel = f'"{tcols["high"]}"' if "high" in tcols else f'"{c_col}"'
                        l_sel = f'"{tcols["low"]}"' if "low" in tcols else f'"{c_col}"'
                        fetch_from = (pd.Timestamp(min_date[asset]) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
                        raw = cur.execute(
                            f'SELECT substr(Date, 1, 10), {h_sel}, {l_sel}, "{c_col}" FROM "{tbl}" '
                            f'WHERE Date >= ? ORDER BY Date',
                            (fetch_from,),
                        ).fetchall()
                        dedup = {}
                        for d_k, h_v, l_v, c_v in raw:
                            if d_k and c_v is not None:
                                cv_f = float(c_v)
                                dedup[d_k] = (
                                    float(h_v) if h_v is not None else cv_f,
                                    float(l_v) if l_v is not None else cv_f,
                                    cv_f,
                                )
                        days_s = sorted(dedup.keys())
                        highs_s = [dedup[k][0] for k in days_s]
                        lows_s = [dedup[k][1] for k in days_s]
                        closes_s = [dedup[k][2] for k in days_s]
                        idx_map = {k: i for i, k in enumerate(days_s)}
                        entry = (idx_map, highs_s, lows_s, closes_s)
                    except sqlite3.OperationalError:
                        entry = ({}, [], [], [])
                series_cache[asset] = entry
            idx_map, highs_s, lows_s, closes_s = entry
            i = idx_map.get(str(d_str)[:10])
            if i is None or i + horizon >= len(closes_s):
                continue
            c0 = closes_s[i]
            if not c0:
                continue
            ret = closes_s[i + horizon] / c0 - 1.0
            has_hl = any(highs_s[i + k] > lows_s[i + k] for k in range(1, horizon + 1))
            if has_hl:
                lo_i = max(0, i - 19)
                atr_est = 0.012
                if i > lo_i:
                    diffs = [abs(closes_s[k + 1] - closes_s[k]) / closes_s[k] for k in range(lo_i, i) if closes_s[k] > 0]
                    if diffs:
                        atr_est = max(0.0025, sum(diffs) / len(diffs))
                resolved = -1
                for k in range(1, horizon + 1):
                    up_k = (highs_s[i + k] - c0) / c0
                    dn_k = (c0 - lows_s[i + k]) / c0
                    fav = up_k if side > 0 else dn_k
                    adv = dn_k if side > 0 else up_k
                    if adv >= 3.0 * atr_est:
                        resolved = 0
                        break
                    if fav >= 0.35 * atr_est:
                        resolved = 1
                        break
                if resolved >= 0:
                    correct = resolved
                else:
                    correct = None if ret == 0 else int((ret > 0) == (side > 0))
            else:
                correct = None if ret == 0 else int((ret > 0) == (side > 0))
            updates.append((ret, correct, rowid))
            done += 1
        if updates:
            cur.executemany(
                "UPDATE ta_signal_log SET actual_ret=?, correct=? WHERE rowid=?",
                updates,
            )
        con.commit()
    return done


def ta_live_record(asset, signal, horizon):
    """Matured outcomes of one signal on one asset and horizon, oldest first."""
    with _conn() as con:
        cur = con.cursor()
        if not _has_table(cur, "ta_signal_log"):
            return []
        rows = cur.execute("SELECT correct FROM ta_signal_log WHERE asset=? AND signal=? AND "
                           "horizon=? AND correct IS NOT NULL ORDER BY date",
                           (asset, signal, horizon)).fetchall()
    return [bool(c) for (c,) in rows]


def ta_live_summary():
    """Live hit of journaled TA events by family, beside the drift the scan measured."""
    from core.ta import live as ta_live
    with _conn() as con:
        cur = con.cursor()
        if not (_has_table(cur, "ta_signal_log") and _has_table(cur, "ta_signal_stats")):
            return {"rows": [], "n": 0}
        fam_rows = cur.execute(
            "SELECT s.family, COUNT(*), SUM(CASE WHEN l.correct = 1 THEN 1 ELSE 0 END), "
            "COUNT((s.drift0 + s.drift1) / 2.0), SUM((s.drift0 + s.drift1) / 2.0) "
            "FROM ta_signal_log l JOIN ta_signal_stats s "
            "ON s.asset = l.asset AND s.signal = l.signal AND s.horizon = l.horizon "
            "WHERE l.correct IS NOT NULL GROUP BY s.family"
        ).fetchall()
        prov_rows = cur.execute(
            "SELECT l.asset, l.signal, l.horizon, s.family, l.correct, s.bar "
            "FROM ta_signal_log l JOIN ta_signal_stats s "
            "ON s.asset = l.asset AND s.signal = l.signal AND s.horizon = l.horizon "
            "WHERE l.correct IS NOT NULL AND s.proven = 1 ORDER BY l.date"
        ).fetchall()
    per_asset_rec = {}
    pooled_rec = {}
    for asset, sig, h, _fam, corr, bar in prov_rows:
        bval = bool(corr)
        per_asset_rec.setdefault((asset, sig, h), []).append(bval)
        if bar is None and not str(sig).startswith("trend_"):
            pooled_rec.setdefault((sig, h), []).append(bval)
    prov_by_fam = {}
    for asset, sig, h, fam, corr, bar in prov_rows:
        rec_a = per_asset_rec.get((asset, sig, h), [])
        rec_p = pooled_rec.get((sig, h), [])
        is_susp = (ta_live.suspended(rec_a, bar)
                   or (bar is None and ta_live.pooled_suspended(rec_p, str(sig)))
                   or ta_live.live_below_bar(rec_a, rec_p, str(sig), bar))
        if not is_susp:
            prov_by_fam.setdefault(fam, []).append(int(corr))
    out = []
    tot_n = 0
    for fam, cnt, sum_c, cnt_d, sum_d in fam_rows:
        cnt = int(cnt or 0)
        if cnt == 0:
            continue
        tot_n += cnt
        pc = prov_by_fam.get(fam, [])
        out.append({
            "family": fam,
            "n": cnt,
            "hit": float(sum_c or 0) / cnt,
            "drift": (float(sum_d) / int(cnt_d)) if cnt_d else None,
            "proven_n": len(pc),
            "proven_hit": (sum(pc) / len(pc)) if pc else None,
        })
    out.sort(key=lambda r: -r["n"])
    return {"rows": out, "n": tot_n}


def calibration(buckets=None, db_path=None, model_version=None):
    """Accuracy per confidence bucket over reconciled predictions.

    Confidence is MAX(probability, 1 - probability): the same axis for a BUY
    and a SELL. Bucketing on raw `probability` instead reads the SELL half of
    the table backwards, since a low `probability` is a CONFIDENT sell, not
    an unconfident one.
    """
    out = []
    try:
        con = sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)
    except sqlite3.Error:
        return []
    mv_clause = " AND model_version = ?" if model_version else ""
    try:
        for lo, hi in (buckets or CALIBRATION_BUCKETS):
            params = (lo, hi, model_version) if model_version else (lo, hi)
            row = con.execute(
                "SELECT COUNT(*), AVG(correct) FROM prediction_log "
                "WHERE correct IS NOT NULL "
                "AND MAX(probability, 1 - probability) >= ? "
                "AND MAX(probability, 1 - probability) < ?" + mv_clause,
                params,
            ).fetchone()
            out.append({"lo": lo, "hi": hi, "n": row[0], "accuracy": row[1]})
    except sqlite3.Error:
        return []
    finally:
        con.close()
    return out


def accuracy_by_asset(db_path=None, model_version=None):
    """Per-asset accuracy over reconciled predictions, worst first."""
    try:
        con = sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)
    except sqlite3.Error:
        return []
    try:
        if model_version:
            rows = con.execute(
                "SELECT asset, COUNT(*), AVG(correct) FROM prediction_log "
                "WHERE correct IS NOT NULL AND model_version = ? GROUP BY asset "
                "ORDER BY AVG(correct) ASC",
                (model_version,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT asset, COUNT(*), AVG(correct) FROM prediction_log "
                "WHERE correct IS NOT NULL GROUP BY asset "
                "ORDER BY AVG(correct) ASC"
            ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()
    return [{"asset": r[0], "n": r[1], "accuracy": r[2]} for r in rows]


def level_outcomes(db_path=None):
    """The per-trade rows behind the resolved levels, newest first."""
    from core import levels as levels_mod
    ev = levels_mod.policy_evidence()
    sniper_clause = (" AND policy_json LIKE '%\"sniper80\": true%'"
                     if (ev and ev.get("objective") == "sniper80") else "")
    try:
        con = sqlite3.connect("file:%s?mode=ro" % (db_path or DB_PATH), uri=True)
    except sqlite3.Error:
        return {"rows": []}
    try:
        rows = con.execute(
            "SELECT date, asset, signal, exit_reason, bars_held, ret_net "
            "FROM level_log WHERE ret_net IS NOT NULL" + sniper_clause +
            " ORDER BY date DESC").fetchall()
    except sqlite3.Error:
        return {"rows": []}
    finally:
        con.close()
    return {"rows": [{"date": r[0], "asset": r[1], "signal": r[2],
                      "exit_reason": r[3], "bars_held": r[4], "ret_net": r[5]}
                     for r in rows]}


if __name__ == "__main__":
    print("Updating actuals...")
    res = update_actuals()
    print("Reconciled %d of %d pending." % (res["reconciled"], res["pending"]))
    if res.get("excluded"):
        print("Excluded %d prediction(s) on non-trading days (market closed)." % res["excluded"])

    # A reach quote resolves when its session closes, which is the same
    # "reconcile in this pass" rule the other two journals follow.
    rq = update_intraday_reach()
    print("Reach quotes: scored %d, %d awaiting their session to close."
          % (rq["scored"], rq["pending"]))

    # Levels resolve on later bars exactly like predictions do, so they are
    # reconciled in the same pass. Only predict.py did this, which meant running
    # the tracker by hand reported stale level outcomes and never said so.
    lv = update_level_outcomes()
    print("Levels: scored %d of %d unresolved (%d were trailing rows, not "
          "setups)." % (lv["resolved"], lv["pending"], lv.get("not_setups", 0)))

    lb = get_leaderboard(days=30)
    if lb.empty:
        print("No leaderboard data (need >= 5 predictions per asset).")
    else:
        lb_display = lb.copy()
        lb_display["Accuracy"] = lb_display["Accuracy"].map("{:.1%}".format)
        print("\n=== LEADERBOARD (last 30 days) ===")
        print(lb_display.to_string(index=False))

    # The odds the asset card states, against what the sessions did. Printed
    # beside the other two journals rather than left to a reader who knows the
    # function exists: an unprinted measurement is an unread one.
    print()
    for line in intraday_reach_lines():
        print(line)

    ver = current_model_version()
    for label, mv in (("ALL GENERATIONS", None), (f"CURRENT MODEL [{ver}]", ver)):
        overall = get_accuracy(days=30, model_version=mv)
        print(f"\n=== OVERALL ACCURACY (last 30 days) - {label} ===")
        if overall["accuracy"] is None:
            print("No data yet.")
        else:
            print(f"Accuracy : {overall['accuracy']:.1%}")
            print(f"Total    : {overall['total_predictions']}")
            print(f"Correct  : {overall['correct_count']}")
            for sig, stats in overall["by_signal"].items():
                acc_str = f"{stats['acc']:.1%}" if stats["acc"] is not None else "N/A"
                print(f"  {sig}: {acc_str} ({stats['count']} predictions)")

    print()
    for line in level_summary_lines():
        print(line)

    ms = meta_shadow_report(days=30)
    print("\n=== META-SIZING SHADOW (last 30 days) ===")
    if ms["rows"] == 0:
        print("No shadow data yet (run predict with GTRADE_META_SIZING=shadow, then reconcile).")
    else:
        print(f"Signals with meta_prob : {ms['rows']}   baseline acc {ms['baseline_accuracy']:.1%}")
        d = ms["discrimination"]
        hi = f"{d['high_meta_acc']:.1%}" if d["high_meta_acc"] is not None else "N/A"
        lo = f"{d['low_meta_acc']:.1%}" if d["low_meta_acc"] is not None else "N/A"
        print(f"  meta>=0.5: {hi} ({d['high_meta_n']})   meta<0.5: {lo} ({d['low_meta_n']})")
        print(f"  {'thr':>5} {'kept':>6} {'coverage':>9} {'acc':>7} {'lift':>7}")
        for s in ms["sweep"]:
            acc = f"{s['accuracy']:.1%}" if s["accuracy"] is not None else "N/A"
            lift = f"{s['lift']:+.1%}" if s["lift"] is not None else "N/A"
            print(f"  {s['thr']:>5.2f} {s['kept']:>6} {s['coverage']:>8.0%} {acc:>7} {lift:>7}")
