"""Timing policy on the session-split day probability: its own decisions, log and record, kept apart from the
radar's policy on the main model's signal (timing_policy.json, prediction_log.timing_action).

The policy is fitted by train_timing --signal session (menu [TP], signal 2) into timing_policy_session.json, one
parameter set per market that passed its gate. Every data update, after the session scores are logged, each name
with a day probability gets one policy_step at the close (thresholds 0.5 / 0.5, atr = 14-day mean absolute move,
the inputs it was fitted on); the full state is stored with the row, so the next day continues exactly where it
left off. A held position is scored on the next close-to-close move, net of the legs of every change at the costs
the fit used (core.backtesting). Shown on the Sessions page only.
"""
import datetime as dt
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from core import timing_policy as tp

TABLE = "session_timing_log"
BLOCK = 5


def _ensure(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (date TEXT, market TEXT, asset TEXT, prob REAL, action TEXT, "
                "reason TEXT, pos INTEGER, state TEXT, written_at TEXT, PRIMARY KEY (date, asset))")


def _cost(market):
    from core import backtesting as bt
    return (bt.FOREX_COMMISSION + bt.FOREX_SLIPPAGE) if market == "FOREX" else (bt.COMMISSION + bt.SLIPPAGE)


def _active_markets(markets):
    """Subset of `markets` with an active session policy (all of them if no session policy file is present)."""
    if tp.load_policy(tp.SESSION_POLICY_PATH) is None:
        return set(markets)
    return {m for m in markets if tp.load_policy(tp.SESSION_POLICY_PATH, market=m) is not None}


def _overnight_map(today):
    """Build causal `(market, asset, YYYY-MM-DD) -> (q_ov, p_ov)` lookup from `target == 'overnight'` rows."""
    if "target" not in today.columns:
        return {}
    ov_rows = today[today.target == "overnight"]
    if ov_rows.empty:
        return {}
    ov_map = {}
    for (m_ov, d_ov), grp in ov_rows.groupby(["market", "date"]):
        day_ov = str(pd.Timestamp(d_ov).date())
        probs = pd.to_numeric(grp.prob, errors="coerce")
        q_vals = probs.rank(pct=True) if len(grp) > 1 else probs
        if "prob_rank_pct" in grp.columns:
            rp = pd.to_numeric(grp.prob_rank_pct, errors="coerce")
            q_vals = rp.where(rp.notna(), q_vals)
        if "q" in grp.columns:
            qv = pd.to_numeric(grp.q, errors="coerce")
            q_vals = qv.where(qv.notna(), q_vals)
        for asset_ov, q_v, p_v in zip(grp.asset, q_vals, probs):
            if np.isfinite(q_v) and np.isfinite(p_v):
                ov_map[(str(m_ov), str(asset_ov), day_ov)] = (float(q_v), float(p_v))
    return ov_map


def step(today, db_path=None, log=print):
    """One decision per name with today's day probability (a session_split score_today frame). Returns the
    number of rows written; nothing when no session policy is fitted."""
    from core import session_split as ss
    from core.features import compute_taleb_risk
    if tp.load_policy(tp.SESSION_POLICY_PATH) is None or today is None or today.empty:
        return 0
    day_rows = today[today.target == "day"]
    ov_map = _overnight_map(today)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    out = []
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        _ensure(con)
        for market, part in day_rows.groupby("market"):
            day = str(pd.Timestamp(part.date.iloc[0]).date())
            if con.execute(f"SELECT 1 FROM {TABLE} WHERE date = ? AND market = ? LIMIT 1", (day, market)).fetchone():
                continue
            pol = tp.load_policy(tp.SESSION_POLICY_PATH, market=market)
            if pol is None:
                for r in part.itertuples():
                    prev = con.execute(
                        f"SELECT pos FROM {TABLE} WHERE asset = ? AND date < ? ORDER BY date DESC LIMIT 1",
                        (r.asset, day),
                    ).fetchone()
                    if prev is not None and int(prev[0]) != 0:
                        out.append((day, market, r.asset, float(r.prob), "EXIT", "retired", 0,
                                    json.dumps(dict(tp.FRESH_STATE)), stamp))
                continue
            C = ss.frames(db_path or ss.DB_PATH, market, pd.Timestamp(day) - pd.Timedelta(days=ss.HISTORY_DAYS))["C"]
            C.index = C.index.strftime("%Y-%m-%d")
            mkt_r21_s = tp.session_mkt_r21(C)
            mkt_now = (float(mkt_r21_s.loc[day])
                       if day in mkt_r21_s.index and pd.notna(mkt_r21_s.loc[day]) else 0.0)
            use_q = getattr(pol, "input", "prob") == "q"
            q_map = (dict(zip(part.asset, part.q))
                     if (use_q and "q" in part.columns)
                     else dict(zip(part.asset, part.prob.rank(pct=True))))
            if "z" in part.columns:
                z_map = dict(zip(part.asset, part.z))
            else:
                z_map = dict(zip(part.asset, ss._cs_z(part.prob.to_numpy(dtype=float))))
            for r in part.itertuples():
                if r.asset not in C or day not in C.index:
                    continue
                c = C[r.asset].loc[:day].dropna()
                prev = con.execute(f"SELECT date, state FROM {TABLE} WHERE asset = ? AND date < ? ORDER BY date DESC "
                                   "LIMIT 1", (r.asset, day)).fetchone()
                st = dict(tp.FRESH_STATE) if prev is None else json.loads(prev[1])
                if prev is not None and st["pos"] and prev[0] in c.index:
                    ret = float(c.iloc[-1] / c.loc[prev[0]] - 1)
                    st["seg_ret"] += st["pos"] * ret
                    st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
                atr = float(tp.session_atr(c).iloc[-1]) if len(c) > 1 else 0.0
                taleb = compute_taleb_risk(c)
                taleb_hi = bool(len(taleb) and taleb.iloc[-1] > 0.7)
                sig_in = float(q_map[r.asset]) if use_q else float(r.prob)
                z_edge = float(z_map[r.asset])
                ov = ov_map.get((str(market), str(r.asset), day))
                if ov is not None:
                    q_ov, _ = ov
                    day_dir = sig_in - 0.5
                    ov_dir = q_ov - 0.5
                    if day_dir * ov_dir > 0.0 and abs(ov_dir) >= 0.25:
                        sig_in = float(np.clip(sig_in + 0.15 * ov_dir, 0.0, 1.0))
                        z_edge = float(z_edge * (1.0 + 0.35 * abs(ov_dir)))
                    elif day_dir * ov_dir < 0.0 and abs(ov_dir) >= 0.30:
                        sig_in = float(0.5 + 0.5 * day_dir)
                        z_edge = float(z_edge * 0.5)
                act, reason, st2 = tp.policy_step(pol, sig_in, 0.5, 0.5, atr, taleb_hi,
                                                  market in ("FOREX", "CRYPTO"), st, mkt_r21=mkt_now,
                                                  z_edge=z_edge)
                label = ("ENTER:%+d" % st2["pos"]) if act == "ENTER" else act
                out.append((day, market, r.asset, float(r.prob), label, reason, int(st2["pos"]), json.dumps(st2), stamp))
        con.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?)", out)
        con.commit()
    if log and out:
        log("  session timing: %d decisions logged" % len(out))
    return len(out)


def rebuild_log(db_path=None, log=print):
    """Causally replay `session_split_all` dates chronologically through `step()` to sync `session_timing_log`."""
    from core import session_split as ss
    path = db_path or ss.DB_PATH
    with closing(sqlite3.connect(path)) as con:
        try:
            all_rows = pd.read_sql(f"SELECT * FROM {ss.TABLE_ALL} ORDER BY date, market, asset", con)
        except Exception:
            return pd.DataFrame()
        if all_rows.empty:
            return pd.DataFrame()
        _ensure(con)
        con.execute(f"DELETE FROM {TABLE}")
        con.commit()
    total = 0
    for _day, df_day in all_rows.groupby("date", sort=True):
        total += step(df_day, db_path=path, log=None)
    with closing(sqlite3.connect(path)) as con:
        res = pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY date, market, asset", con)
    if log:
        log("  session timing: rebuilt %d decisions across %d days" % (total, int(all_rows["date"].nunique())))
    return res


def scored(log, closes):
    """Rows of the log with the next close-to-close move (ret), legs of the change into this row's position and
    net = pos x ret - legs x cost. `closes` = {market: wide close frame indexed by 'YYYY-MM-DD'}."""
    log = log.sort_values(["asset", "date"]).copy()
    log["legs"] = (log.pos - log.groupby("asset").pos.shift(1).fillna(0)).abs()
    rets = []
    for r in log.itertuples():
        C = closes.get(r.market)
        if C is None or r.asset not in C or r.date not in C.index:
            rets.append(np.nan)
            continue
        c = C[r.asset].dropna()
        i = c.index.get_indexer([r.date])[0]
        rets.append(float(c.iloc[i + 1] / c.iloc[i] - 1) if 0 <= i < len(c) - 1 else np.nan)
    log["ret"] = rets
    log["net"] = log.pos * log.ret - log.legs * log.market.map(_cost)
    return log


def split(db_path=None):
    """The Sessions page's LONG / SHORT / FLAT strip (the radar's breadth card, from this page's own source):
    the session policy's positions on each market's newest logged day, all markets first; before a policy is
    fitted, the newest day calls (BUY = upper half of the day rank, SELL = lower) with FLAT 0, marked as calls.
    {} when neither exists."""
    from core import session_split as ss
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        try:
            d = pd.read_sql(f"SELECT date, market, pos FROM {TABLE}", con)
            if not d.empty:
                d = d[d.market.isin(_active_markets(d.market.unique()))]
            source = "policy"
        except Exception:
            d = pd.DataFrame()
        if d.empty:
            try:
                d = pd.read_sql(f"SELECT date, market, q FROM {ss.TABLE_ALL} WHERE target = 'day'", con)
            except Exception:
                return {}
            d["pos"] = np.where(d.q > 0.5, 1, -1)
            source = "calls"
    if d.empty:
        return {}
    d = d[d.date == d.groupby("market").date.transform("max")]

    def card(name, x):
        return {"name": name, "date": x.date.max(), "LONG": int((x.pos > 0).sum()), "SHORT": int((x.pos < 0).sum()),
                "FLAT": int((x.pos == 0).sum()), "total": len(x)}
    return {"source": source, "cards": [card("All markets", d)] + [card(m, x) for m, x in d.groupby("market")]}


def _t(daily):
    x = daily.to_numpy()
    b = np.add.reduceat(x, np.arange(0, len(x), BLOCK)) if len(x) else x
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std() > 0 else None


def summary(db_path=None):
    """{"markets": [per market: day, longs, shorts, held bars scored, hit, net bp a held bar, t, cumulative bp],
    "assets": {asset: newest action / label / pos + held, hits, net bp}}; {} before the first decision."""
    from core import session_split as ss
    with closing(sqlite3.connect(db_path or ss.DB_PATH)) as con:
        try:
            log = pd.read_sql(f"SELECT date, market, asset, prob, action, reason, pos FROM {TABLE}", con)
        except Exception:
            return {}
    if not log.empty:
        log = log[log.market.isin(_active_markets(log.market.unique()))]
    if log.empty:
        return {}
    start = pd.Timestamp(log.date.min()) - pd.Timedelta(days=10)
    closes = {}
    for m in log.market.unique():
        p = ss.frames(db_path or ss.DB_PATH, m, start)
        if p is not None:
            C = p["C"]
            C.index = C.index.strftime("%Y-%m-%d")
            closes[m] = C
    s = scored(log, closes)
    held = s[(s.pos != 0) & s.ret.notna()]
    markets, assets = [], {}
    for m, x in s.groupby("market"):
        day = x.date.max()
        today = x[x.date == day]
        h = held[held.market == m]
        row = {"market": m, "date": day, "longs": sorted(today[today.pos > 0].asset),
               "shorts": sorted(today[today.pos < 0].asset), "entered": int(today.action.str.startswith("ENTER").sum()),
               "held": len(h), "hit": None, "net_bp": None, "t": None, "cum_bp": None}
        if len(h):
            daily = h.groupby("date").net.mean()
            row.update(hit=float((h.pos * h.ret > 0).mean()), net_bp=float(h.net.mean() * 1e4), t=_t(daily),
                       cum_bp=float(daily.sum() * 1e4))
        markets.append(row)
    for a, x in s.groupby("asset"):
        last = x.iloc[-1]
        h = held[held.asset == a]
        label, _ = tp.display_label(last.action, last.reason)
        assets[a] = {"action": last.action, "label": label or ("policy: holding" if last.pos else "policy: flat"),
                     "pos": int(last.pos), "held": len(h), "hits": int((h.pos * h.ret > 0).sum()),
                     "net_bp": float(h.net.sum() * 1e4) if len(h) else None}
    return {"markets": markets, "assets": assets}
