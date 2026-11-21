"""What to do with an asset today, gated by what that kind of decision has earned.

The models' direction call is not predictable on the live log (accuracy 47-50%,
no grade separates), so a recommendation that simply repeats it would promise
more than the record supports. The headline here is therefore FLAT unless the
asset's own ENTER decisions have been right often enough, over the holding
period, to clear the break-even accuracy after costs. The raw output always
travels beside it, so nothing the models compute is hidden.
"""
import math
import os
import sqlite3
from contextlib import closing
from statistics import median

RULE_VERSION = "rec-v3"
MIN_RECORD = 30
MIN_POSITIONS = 10
MOVE_WINDOW = 250
Z = 1.96


def round_trip_cost(asset, forex=()):
    """Entry plus exit, the same charge the backtest and policy_report use."""
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE
    c, s = (FOREX_COMMISSION, FOREX_SLIPPAGE) if asset in forex else (COMMISSION, SLIPPAGE)
    return 2 * (c + s)


def acc_needed(cost, move):
    """Accuracy at which a trade of typical size breaks even after `cost`.

    Expected net per trade is acc*move - (1-acc)*move - cost; it is positive
    above 0.5 + cost / (2*move)."""
    if not move or move <= 0:
        return None
    return min(1.0, 0.5 + cost / (2 * move))


def wilson_lower(hits, n, z=Z):
    """Lower end of the Wilson interval for hits/n, or None without data."""
    if n <= 0:
        return None
    p = hits / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d


def typical_move(closes, hold, window=MOVE_WINDOW):
    """Median absolute close-to-close move over `hold` bars, last `window` bars."""
    xs = list(closes)[-(window + hold):]
    # pairs keep their positions: a missing close drops its pairs, it does not
    # shift every later pair by one bar
    moves = [abs(b / a - 1) for a, b in zip(xs, xs[hold:])
             if a and b and not (math.isnan(a) or math.isnan(b))]
    return median(moves) if moves else None


def hold_from_positions(lengths, pooled):
    """Median closed-position length on this asset, else the pooled median."""
    own = [n for n in lengths if n and n > 0]
    if len(own) >= MIN_POSITIONS:
        return max(1, round(median(own)))
    return max(1, round(pooled)) if pooled else 1


def entry_side(action):
    """+1 / -1 for the logged ENTER forms, 0 for anything else."""
    if action == "ENTER:+1":
        return 1
    if action == "ENTER:-1":
        return -1
    return 0


def entry_outcomes(rows, closes_by_date, dates, hold):
    """Was each past ENTER right over `hold` bars? Immature entries are skipped."""
    idx = {d: i for i, d in enumerate(dates)}
    out = []
    for r in rows:
        side = entry_side(r.get("timing_action"))
        i = idx.get(r.get("date"))
        if not side or i is None or i + hold >= len(dates):
            continue
        a = closes_by_date.get(dates[i])
        b = closes_by_date.get(dates[i + hold])
        if a and b and a != b:
            out.append((1 if b > a else -1) == side)
    return out


def record_of(outcomes, pooled):
    """{hit, n, lower, pooled}: the asset's own record, or all assets' below MIN_RECORD."""
    use_pool = len(outcomes) < MIN_RECORD
    xs = pooled if use_pool else outcomes
    n = len(xs)
    hits = sum(1 for x in xs if x)
    return {"hit": hits / n if n else None, "n": n,
            "lower": wilson_lower(hits, n), "pooled": use_pool}


def headline(action, position_state, record, need, hold):
    """(headline, reason) for the latest timing decision."""
    side = entry_side(action)
    if action == "EXIT":
        return "EXIT", "the timing layer closes the position"
    if side:
        name = "ENTER LONG" if side > 0 else "ENTER SHORT"
        lo = record.get("lower")
        if need is not None and lo is not None and lo > need:
            return name, ("entry hit %.0f%% (n=%d), lower bound %.0f%% above the %.0f%% needed"
                          % (record["hit"] * 100, record["n"], lo * 100, need * 100))
        got = ("no record" if record.get("hit") is None
               else "entry hit %.0f%% (n=%d)" % (record["hit"] * 100, record["n"]))
        needs = "" if need is None else ", needs %.0f%%" % (need * 100)
        return "FLAT", "no proven edge: %s%s for a %d-bar hold" % (got, needs, hold)
    if action == "HOLD" and position_state in ("LONG", "SHORT"):
        return "HOLD", "%s open; the timing layer keeps it" % position_state
    if action == "HOLD":
        return "FLAT", "the timing layer holds a position the shown signal does not"
    if action == "STAY_OUT":
        return "FLAT", "the timing layer stays out"
    return "FLAT", "no timing decision on the latest bar"



def ta_headline(events):
    """(headline, reason, side, hold) from today's proven TA events, or None.

    Only consulted when the models' headline is FLAT: EXIT, HOLD and a proven
    model entry keep priority."""
    if not events:
        return None
    sides = {e["side"] for e in events}
    if len(sides) > 1:
        names = ", ".join(sorted(e["signal"] for e in events))
        return "FLAT", "conflicting proven signals: %s" % names, 0, None
    best = max(events, key=lambda e: (e.get("hit") or 0, e.get("n") or 0))
    side = best["side"]
    if best.get("evidence"):
        # proven pooled (trend systems, patterns with the trend): the pooled numbers are
        # the proof, the asset's own thin hit rate is not
        reason = "TA: %s. %s" % (best["label"], best["evidence"])
        return ("ENTER LONG" if side > 0 else "ENTER SHORT"), reason, side, int(best["horizon"])
    reason = ("TA: %s, hit %.0f%% (n=%d) on this asset, needs %.0f%%, drift %.0f%%, "
              "both halves, q=%.2f" % (best["label"], (best["hit"] or 0) * 100, best["n"] or 0,
                                       (best["bar"] or 0) * 100, (best["drift"] or 0) * 100,
                                       best["q"] or 0))
    return ("ENTER LONG" if side > 0 else "ENTER SHORT"), reason, side, int(best["horizon"])

_RAW = ("signal", "probability", "cb_prob", "lstm_prob", "tf_prob", "tcn_prob",
        "meta_prob", "model_prob", "timing_action", "timing_reason", "shadow_action",
        "gate_reason", "har_typical", "har_q90")


def _default_levels(asset, row, segment, con=None, tail_map=None):
    """The same levels the card and the Levels sheet quote (dashboard.levels_sheet). `con`
    is one connection for a whole build: a new one per asset cost 13 ms of schema parse."""
    from core import dashboard, track_record
    from core import levels as levels_mod
    side = levels_mod.acting_side(row.get("sig_shown") or row.get("signal"), asset,
                                  row.get("timing_action"))
    if tail_map is not None:
        taleb = tail_map.get(asset)
        taleb_hi, risky = dashboard.regime_flags(asset, taleb, side=side, allow_fetch=False)
    else:
        taleb = None
        if con is not None:     # the tail index from the shared connection too (847 x 15 ms)
            from core import features
            try:
                bars = track_record.ohlc_series(asset, days=dashboard.TAIL_HISTORY_BARS, con=con)
                taleb = features.tail_rank(
                    [r["close"] for r in bars],
                    high=[r["high"] for r in bars],
                    low=[r["low"] for r in bars],
                )
            except Exception:
                taleb = None
        taleb_hi, risky = dashboard.regime_flags(asset, taleb, side=side)
    return levels_mod.levels(track_record.ohlc_series(asset, days=60, con=con), side,
                             segment=segment, taleb_hi=taleb_hi, risky=risky)


def _journal(con):
    """Every journal row, grouped by asset, oldest first."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}
    except sqlite3.Error:
        return {}
    if not cols:
        return {}
    want = ["date", "asset", "sig_shown", "actual_next_ret", *_RAW]
    sel = ", ".join(c if c in cols else "NULL AS " + c for c in want)
    rows = con.execute(f"SELECT {sel} FROM prediction_log ORDER BY asset, date").fetchall()
    by = {}
    for r in rows:
        d = dict(zip(want, r))
        by.setdefault(d["asset"], []).append(d)
    return by


def _closes(con, asset):
    """(dates, {date: close}) of an asset's daily bars, empty when it has none."""
    from core.track_record import _table_name
    try:
        rows = con.execute(f'SELECT Date, close FROM "{_table_name(asset)}" '
                           f"ORDER BY Date").fetchall()
    except sqlite3.Error:
        return [], {}
    dates = [str(d)[:10] for d, _ in rows]
    return dates, {d: c for d, (_, c) in zip(dates, rows)}


def build_tickets(db_path=None, assets=None, levels_fn=None, forex=(),
                  journal_record=None, ta_fn=None):
    """{asset: ticket} for every asset in the journal (or only `assets`).

    The pooled record and the pooled hold need every asset's history, so the
    whole journal is read even when `assets` names one. `journal_record(asset)`
    returns the asset's matured ENTER outcomes from recommendation_log; from
    MIN_RECORD of them on, they replace the replay over prediction_log."""
    from core.track_record import DB_PATH
    target_db = db_path or DB_PATH
    is_default_db = (db_path is None or os.path.abspath(str(db_path)) == os.path.abspath(str(DB_PATH)))
    bars_con = None
    if levels_fn is None:
        from functools import partial
        bars_con = sqlite3.connect(target_db)
        tail_map = None
        if is_default_db and assets is None:
            from core import dashboard
            tail_map = dashboard.tail_index(DB_PATH)
        levels_fn = partial(_default_levels, con=bars_con, tail_map=tail_map)
    try:
        return _build_tickets(target_db, assets, levels_fn, forex, journal_record, ta_fn,
                              use_cached_rl=(is_default_db and assets is None))
    finally:
        if bars_con is not None:
            bars_con.close()


def _build_tickets(db_path, assets, levels_fn, forex, journal_record, ta_fn, use_cached_rl=False):
    from core import positions as positions_mod
    with closing(sqlite3.connect(db_path)) as con:
        journal = _journal(con)
        prices = {a: _closes(con, a) for a in journal}
    per = {}
    for asset, rows in journal.items():
        bars = [{"date": r["date"], "signal": r["signal"], "sig_shown": r["sig_shown"],
                 "ret": r["actual_next_ret"]} for r in rows]
        pos = positions_mod.build_positions(bars)
        per[asset] = {"rows": rows, "pos": pos,
                      "lengths": [t["bars"] for t in pos["trades"]]}
    every = [n for p in per.values() for n in p["lengths"]]
    pooled_hold = median(every) if every else None
    outcomes, pooled = {}, []
    for asset, p in per.items():
        dates, by_date = prices[asset]
        p["hold"] = hold_from_positions(p["lengths"], pooled_hold)
        outcomes[asset] = entry_outcomes(p["rows"], by_date, dates, p["hold"])
        pooled.extend(outcomes[asset])
    try:
        if use_cached_rl:
            from core import dashboard
            from core.track_record import DB_PATH
            rl_map = dashboard.rl_recommendations(DB_PATH) or {}
        else:
            from core import rl_recommendations as rlr
            rl_map = rlr.build_live_rl_recommendations(db_path=db_path, assets=assets)
    except Exception:
        try:
            from core import rl_recommendations as rlr
            rl_map = rlr.build_live_rl_recommendations(db_path=db_path, assets=assets)
        except Exception:
            rl_map = {}
    out = {}
    for asset in (assets or per):
        p = per.get(asset)
        if not p:
            continue
        last = p["rows"][-1]
        dates, by_date = prices[asset]
        closes = [by_date[d] for d in dates]
        hold = p["hold"]
        move = typical_move(closes, hold)
        cost = round_trip_cost(asset, forex)
        need = acc_needed(cost, move)
        record = record_of(outcomes[asset], pooled) | {"source": "replay"}
        if journal_record is not None:
            got = journal_record(asset) or []
            if len(got) >= MIN_RECORD:
                record = record_of(got, got) | {"source": "journal"}
        position = p["pos"]["current"]
        head, reason = headline(last.get("timing_action"), position.get("state"),
                                record, need, hold)
        # only events of this ticket's own bar: a quiet day must not repeat the last loud one
        ta = []
        if ta_fn is not None:
            ta = [e for e in (ta_fn(asset) or []) if e.get("date") in (None, last["date"])]
        lv_row = last
        if head == "FLAT" and ta:
            got = ta_headline(ta)
            if got:
                head, reason = got[0], got[1]
                if got[2]:
                    # levels for the TA side, not for whatever the timing layer leaned to
                    lv_row = {**last, "timing_action": "ENTER:%+d" % got[2],
                              "sig_shown": "BUY" if got[2] > 0 else "SELL"}
                if got[3]:
                    hold = got[3]
                    move = typical_move(closes, hold)
                    need = acc_needed(cost, move)
                if got[2]:
                    best = max((e for e in ta if e["side"] == got[2]),
                               key=lambda e: (e.get("hit") or 0, e.get("n") or 0))
                    nums = ta_ticket_numbers(best)
                    need, record = nums["acc_needed"], nums["record"]
        side = ({"ENTER LONG": 1, "ENTER SHORT": -1}.get(head)
                or {"LONG": 1, "SHORT": -1}.get(position.get("state"), 0))
        if head == "EXIT":
            # the side being left is the timing layer's last entry; on the
            # EXIT bar the ribbon (built from the shown signal) is usually flat
            side = next((entry_side(r.get("timing_action")) for r in reversed(p["rows"])
                         if entry_side(r.get("timing_action"))), side)
        segs = p["pos"]["segments"]
        segment = segs[-1] if segs and segs[-1].get("open") else None
        try:
            lv = levels_fn(asset, lv_row, segment) or {}
        except Exception:
            lv = {}
        # the close of the journal row's own bar, not of a later one
        close = by_date.get(last["date"]) or (closes[-1] if closes else None)
        raw = {k: last.get(k) for k in _RAW}
        raw["signal"] = last.get("sig_shown") or last.get("signal")
        out[asset] = {
            "asset": asset, "date": last["date"], "rule": RULE_VERSION,
            "headline": head, "reason": reason, "side": side, "raw": raw,
            "position": position, "hold": hold, "move": move, "cost": cost,
            "acc_needed": need, "record": record, "close": close,
            "entry_low": lv.get("entry_low"), "entry_high": lv.get("entry_high"),
            "stop": lv.get("stop"), "trailing": bool(lv.get("trailing")),
            "target": close * (1 + side * move) if close and move and side else None,
            "ta": ta,
            "rl": rl_map.get(asset),
        }
    return out


def intraday_state(ticket, bars, now=None, stale_hours=24):
    """Where the last hourly price stands against the ticket's levels.

    The daily decision does not change here: the models are daily. This only
    says whether the plan is still on (in the entry zone), late (chasing),
    early (before the zone), done (target) or broken (stop), and whether the
    hourly store is too old to say."""
    import pandas as pd
    if not bars:
        return {"state": "no_bars", "price": None, "ts": None, "stale": True}
    last = bars[-1]
    price, ts = last.get("close"), last.get("ts")
    try:
        stamp = pd.Timestamp(ts)
    except (TypeError, ValueError):
        stamp = pd.NaT
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if pd.isna(stamp):
        stale = True                      # a bar we cannot date is not a fresh bar
    else:
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        stale = (now - stamp).total_seconds() > stale_hours * 3600
    out = {"price": price, "ts": ts, "stale": stale}
    side = ticket.get("side") or 0
    low, high = ticket.get("entry_low"), ticket.get("entry_high")
    stop, target = ticket.get("stop"), ticket.get("target")
    if not side or price is None or low is None or high is None:
        return out | {"state": "no_levels"}
    if stop is not None and (price - stop) * side <= 0:
        return out | {"state": "stop_crossed"}
    if target is not None and (price - target) * side >= 0:
        return out | {"state": "target_reached"}
    if low <= price <= high:
        return out | {"state": "in_entry_zone"}
    beyond = price > high if side > 0 else price < low
    return out | {"state": "chasing" if beyond else "before_zone"}


def merge_card_levels(ticket, levels):
    """The card's fresh levels in place of the cached ticket's, but only for the
    ticket's own side: a zone and stop computed for the other side would put the
    stop on the wrong side of the price."""
    if levels.get("status") == "ok" and levels.get("side") == ticket.get("side"):
        for k in ("entry_low", "entry_high", "stop"):
            ticket[k] = levels.get(k)
    return ticket


def ta_ticket_numbers(event):
    """The record and break-even a TA-driven ticket states: the event's own, so
    the reason and the ticket quote one set of numbers. A pooled event's proof is in its
    evidence (the reason); the asset's own few events are not a record to show."""
    if event.get("evidence"):
        return {"acc_needed": None,
                "record": {"hit": None, "n": None, "lower": None, "pooled": True, "source": "pooled"}}
    return {"acc_needed": event.get("bar"),
            "record": {"hit": event.get("hit"), "n": event.get("n"), "lower": None,
                       "pooled": False, "source": "ta"}}
