"""What every policy layer decided, and what it was worth on live signals.

Run:  python policy_status.py [--days N]

Two halves, deliberately separated. The first is what each offline fit
concluded, read straight out of its own report file. The second is the
reconciliation: the signals production actually emitted, the returns that
actually happened, and what each layer would have earned on them, charged the
same commission and slippage the backtest charges.

A backtest verdict and a live reading are not the same claim, and a layer with
no live decisions logged reads as "no data" rather than as a neutral result.
"""
import argparse
import bisect
import json
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

import config
from core import policy_report as pr
from core import research_audit
from core import sizing_policy as sp
from core.features import (
    TAIL_EWMA_HALFLIFE,
    TAIL_MIN_HISTORY,
    TAIL_SCALE_WINDOW,
    TAIL_WINDOW,
    _ewma_range_vol,
)
from core.levels import TALEB_HI

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "market.db")
THRESHOLDS_PATH = os.path.join(BASE, "models", "tuned_thresholds.json")

FOREX_GROUPS = ("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC")


def forex_assets():
    return {a for g in FOREX_GROUPS for a in config.ASSET_TYPES.get(g, [])}


def _table_name(asset):
    from core.track_record import _table_name as tn
    return tn(asset)


def live_rows(conn, days=None):
    """prediction_log as dicts, newest window first if `days` is given."""
    # timing_stage arrives by migration on the first write after the upgrade, so
    # a database that has only been READ since then does not have it yet. Absent
    # means Stage A: it is the only policy that had ever served.
    have = {r[1] for r in conn.execute("PRAGMA table_info(prediction_log)")}
    stage = "timing_stage" if "timing_stage" in have else "NULL AS timing_stage"
    shadow = ("shadow_action" if "shadow_action" in have
              else "NULL AS shadow_action")
    q = ("SELECT date, asset, signal, probability, actual_next_ret, "
         "timing_action, %s, %s FROM prediction_log" % (stage, shadow))
    if days:
        q += (" WHERE date >= (SELECT MAX(date) FROM prediction_log)"
              " AND 1=1")
    df = pd.read_sql(q, conn)
    if days:
        keep = sorted(df["date"].unique())[-int(days):]
        df = df[df["date"].isin(keep)]
    return df.to_dict("records")


def _tail_taleb_hi_from_idx(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    start_idx: int,
) -> np.ndarray:
    """Exact causal `tail_rank_series > TALEB_HI` evaluated only for `[start_idx:]`.

    `tail_rank_series` uses an expanding percentile rank over all historical bars
    `O(N^2)`, even when callers only inspect the last ~130 prediction_log dates.
    Sorting the valid prefix `rel[:start_idx]` once and ranking only the tail slice
    yields identical boolean indicators at ~20x lower CPU time.
    """
    n = len(close)
    out = np.zeros(n, dtype=bool)
    if n < TAIL_MIN_HISTORY or start_idx >= n:
        return out
    s = pd.Series(close, dtype="float64")
    ratio = s / s.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_ret = np.log(ratio.where(ratio > 0))
    vol = _ewma_range_vol(
        log_ret,
        high=pd.Series(high, dtype="float64"),
        low=pd.Series(low, dtype="float64"),
        window=TAIL_WINDOW,
        ewma_halflife=TAIL_EWMA_HALFLIFE,
    )
    scale = 1.4826 * log_ret.abs().rolling(
        TAIL_SCALE_WINDOW, min_periods=max(20, int(TAIL_SCALE_WINDOW * 0.8))
    ).median()
    rel = (vol / scale).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)

    k0 = max(0, int(start_idx))
    prefix = rel[:k0]
    sorted_valid = sorted(float(x) for x in prefix[np.isfinite(prefix)])
    for t in range(k0, n):
        v = rel[t]
        if not np.isfinite(v):
            continue
        pos = bisect.bisect_right(sorted_valid, float(v))
        sorted_valid.insert(pos, float(v))
        m = len(sorted_valid)
        if m < TAIL_MIN_HISTORY:
            continue
        lo_eq = bisect.bisect_left(sorted_valid, float(v))
        hi_eq = bisect.bisect_right(sorted_valid, float(v))
        # pandas average-tie pct rank: (0.5 * ((lo_eq + 1) + hi_eq)) / m
        pct_rank = (0.5 * (lo_eq + 1 + hi_eq)) / m
        if pct_rank > TALEB_HI:
            out[t] = True
    return out


def sizing_sizes(conn, thresholds, policy):
    """A callable for policy_report.reconcile that sizes one asset's rows.

    The features the rule needs are the ones the offline fit used, rebuilt from
    the raw bars: nothing about the size depends on the champion, so this needs
    no model and no feature engineering run.
    """
    cache = {}

    def _bars(asset, min_date):
        if asset in cache:
            return cache[asset]
        try:
            raw = conn.execute(
                'SELECT substr(Date, 1, 10), high, low, close FROM "%s" ORDER BY Date'
                % _table_name(asset)
            ).fetchall()
        except Exception:
            cache[asset] = None
            return None
        if not raw:
            cache[asset] = None
            return None
        # Deduplicate keeping last per YYYY-MM-DD while preserving sorted order
        dates: list[str] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        for d_str, h_v, l_v, c_v in raw:
            if not d_str or c_v is None:
                continue
            hi_f = float(c_v if h_v is None else h_v)
            lo_f = float(c_v if l_v is None else l_v)
            cl_f = float(c_v)
            if dates and dates[-1] == d_str:
                highs[-1] = hi_f
                lows[-1] = lo_f
                closes[-1] = cl_f
            else:
                dates.append(d_str)
                highs.append(hi_f)
                lows.append(lo_f)
                closes.append(cl_f)
        if not dates:
            cache[asset] = None
            return None
        hi_arr = np.asarray(highs, dtype=np.float64)
        lo_arr = np.asarray(lows, dtype=np.float64)
        cl_arr = np.asarray(closes, dtype=np.float64)
        prev_cl = np.empty_like(cl_arr)
        prev_cl[0] = np.nan
        prev_cl[1:] = cl_arr[:-1]
        tr = np.fmax(hi_arr - lo_arr, np.fmax(np.abs(hi_arr - prev_cl), np.abs(lo_arr - prev_cl)))
        atr_arr = (
            pd.Series(tr, dtype="float64").rolling(14).mean().to_numpy(dtype=np.float64)
            / (cl_arr + 1e-9)
        )
        start_idx = max(0, bisect.bisect_left(dates, min_date) - 2) if min_date else 0
        taleb_arr = _tail_taleb_hi_from_idx(cl_arr, hi_arr, lo_arr, start_idx)
        entry = (dates, cl_arr, atr_arr, taleb_arr)
        cache[asset] = entry
        return entry

    def sizes(asset, rows, probs, sides):
        q_dates = [str(r["date"])[:10] for r in rows]
        min_d = min(q_dates) if q_dates else ""
        entry = _bars(asset, min_d)
        if entry is None:
            return None
        dates, cl_arr, atr_arr, taleb_arr = entry
        # Exact causal reindex + ffill via bisect_right - 1
        idxs = [bisect.bisect_right(dates, d) - 1 for d in q_dates]
        if all(i < 0 for i in idxs):
            return None
        cl_out = np.array([cl_arr[i] if i >= 0 else np.nan for i in idxs], dtype=float)
        if np.isnan(cl_out).all():
            return None
        atr_out = np.array([atr_arr[i] if i >= 0 else 0.0 for i in idxs], dtype=float)
        taleb_out = np.array([bool(taleb_arr[i]) if i >= 0 else False for i in idxs], dtype=bool)
        thr = thresholds.get(asset, {})
        series = {
            "probs": probs,
            "close": cl_out,
            "atr": np.nan_to_num(atr_out),
            "taleb_hi": taleb_out,
            "buy_thr": float(thr.get("buy", 0.55)),
            "sell_thr": float(thr.get("sell", 0.45)),
        }
        return sp.match_exposure(policy.sizes_for(series), sides)

    return sizes


def lines(reports, recon, days_seen):
    out = ["=== WHAT EACH POLICY CONCLUDED (backtest) ==="]
    for r in reports:
        if not r["present"]:
            out.append("  %-14s not fitted yet (%s)" % (r["name"], r["file"]))
            continue
        head = "  %-14s %-12s" % (r["name"], r.get("verdict") or "-")
        if r.get("n"):
            head += " n=%-4s" % r["n"]
        if r.get("mean_d") is not None:
            head += " mean %+.3f" % r["mean_d"]
        if r.get("median_d") is not None:
            head += " median %+.3f" % r["median_d"]
        if r.get("up") is not None:
            head += " up %d/%d" % (r["up"], r["up"] + r["down"])
        out.append(head)
        out.append("                 %s" % r["what"])
    out += ["", "=== WHAT HAPPENED ON LIVE SIGNALS (%d trading days) ===" % days_seen,
            "  %-14s %7s %7s %9s %8s %8s %7s"
            % ("arm", "assets", "rows", "profit%", "winrate", "sharpe", "trades")]
    for name in ("session_timing", "emitted", "timing A", "timing B", "sizing"):
        a = recon.get(name) or {}
        if a.get("status") != "measured":
            out.append("  %-14s %s" % (name, "no live decisions logged"))
            continue
        out.append("  %-14s %7d %7d %+9.3f %8.1f %8.3f %7d"
                   % (name, a["assets"], a["rows"], a["profit"], a["winrate"],
                      a["sharpe"], a["trades"]))
    out += ["",
            "  emitted  = the signal production actually sent, as a position.",
            "  timing A = the adopted rules' shadow decision, logged beside it.",
            "  timing B = the fitted Q's, when GTRADE_TIMING_STAGE=b is set.",
            "  timing B (watched) = the Q under GTRADE_TIMING_STAGE=shadow,",
            "    recorded beside the rules on the SAME bars while the rules",
            "    decided. The one arm here that is a like-for-like comparison.",
            "             Separate rows on separate days: the two are NOT",
            "             comparable until both have run over the same ones.",
            "  sizing   = the fitted rule, at matched exposure so it cannot win",
            "             by simply holding more."]
    return out


def accuracy_by_confidence(conn):
    """Live directional accuracy in confidence buckets.

    The one reading that decides whether an overlay can help at all: a policy
    that sizes up on strong signals is worth nothing if strong signals are the
    wrong ones. Measured 2026-08-21 over 4717 rows, accuracy FELL as confidence
    rose, so this belongs next to every policy verdict rather than in a
    one-off script.
    """
    out = []
    for lo, hi in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.50)):
        row = conn.execute(
            "SELECT COUNT(*), AVG(CASE WHEN correct=1 THEN 1.0 ELSE 0.0 END), "
            "AVG(CASE WHEN signal='BUY' THEN actual_next_ret "
            "         ELSE -actual_next_ret END) "
            "FROM prediction_log WHERE actual_next_ret IS NOT NULL "
            "AND signal IN ('BUY','SELL') AND correct IS NOT NULL "
            "AND ABS(probability-0.5) >= ? AND ABS(probability-0.5) < ?",
            (lo, hi)).fetchone()
        n, acc, ret = row
        if n:
            out.append({"bucket": "%.2f-%.2f" % (lo, hi), "rows": int(n),
                        "accuracy": float(acc) * 100.0,
                        "mean_ret": float(ret or 0.0)})
    return out


# Where each adopted policy recorded the assets its gate actually scored. A
# policy cannot be validated out of sample without knowing what its sample was,
# and all three already write it - so the unseen set is derived, never guessed.
_FIT_SETS = {
    "timing (Stage A)": ("timing_report.json", ("per_asset",)),
    "sizing":           ("sizing_report.json", ("per_asset",)),
    "levels":           ("levels_policy.json", ("gate", "per_asset")),
}


def print_unseen():
    """Per adopted policy, the assets it has never been scored on.

    These are the only assets on which a rule that is already adopted can be
    checked without the check being a re-reading of the data that adopted it.
    """
    from config import FULL_ASSET_MAP

    for name, (fname, path) in _FIT_SETS.items():
        blob = pr._read(os.path.join(BASE, fname))
        if not blob:
            print("  %-18s %s is not there - nothing was fitted yet."
                  % (name, fname))
            continue
        note = blob.get("per_asset_lost") if isinstance(blob, dict) else None
        for key in path:
            blob = (blob or {}).get(key) or {}
        if not blob:
            # An empty fit set is not "it saw nothing" - it is "this file no
            # longer says". Reporting every asset as unseen would invite a
            # replication run against a set nobody can check.
            print("  %-18s %s records no per-asset set, so the unseen set "
                  "cannot be derived." % (name, fname))
            if note:
                print("    %s" % note)
            print()
            continue
        unseen = [a for a in FULL_ASSET_MAP if a not in blob]
        print("  %-18s scored on %d, never scored on %d"
              % (name, len(blob), len(unseen)))
        if unseen:
            print("    " + ",".join(unseen))
        print()
    print("  An asset with no champion cannot be scored at all - run")
    print("  `python model_health.py --missing` first and train those.")


def main():
    ap = argparse.ArgumentParser(description="policy results and live check")
    ap.add_argument("--days", type=int, default=0,
                    help="reconcile only the last N trading days (0 = all)")
    ap.add_argument("--unseen", action="store_true",
                    help="per adopted policy, the assets its gate never scored "
                         "- the only honest out-of-sample set for it")
    args = ap.parse_args()

    if args.unseen:
        print_unseen()
        return

    conn = sqlite3.connect(DB_PATH)
    rows = live_rows(conn, args.days or None)
    days_seen = len({r["date"] for r in rows})
    thresholds = pr._read(THRESHOLDS_PATH) or {}
    fitted = pr._read(os.path.join(BASE, "sizing_report.json")) or {}
    policy = (sp.SizingPolicy(fitted.get("params"))
              if fitted.get("params") else None)
    sizes = sizing_sizes(conn, thresholds, policy) if policy else None
    recon = pr.reconcile(rows, forex=forex_assets(), sizing=sizes)
    st_sum = None
    try:
        from core import session_timing as st_mod
        st_sum = st_mod.summary(db_path=DB_PATH) or {}
        st_tot = st_sum.get("total") or {}
        st_assets = st_sum.get("assets") or {}
        if st_tot.get("trades") or st_tot.get("held"):
            tr_n = int(st_tot.get("trades") or 0)
            wr = float((st_tot.get("trade_hit") if tr_n > 0 else st_tot.get("hit")) or 0.0) * 100.0
            prof = float(st_tot.get("trade_bp") or st_tot.get("net_bp") or 0.0) / 100.0
            ts = [float(m["t"]) for m in (st_sum.get("markets") or []) if m.get("t") is not None]
            recon = {
                "session_timing": {
                    "status": "measured",
                    "assets": len(st_assets),
                    "rows": int(st_tot.get("held") or 0),
                    "profit": prof,
                    "winrate": wr,
                    "sharpe": float(np.mean(ts)) if ts else 0.0,
                    "trades": tr_n,
                },
                **recon,
            }
    except Exception:
        pass
    buckets = accuracy_by_confidence(conn)
    reports = pr.reports()
    stack_80 = research_audit.compute_stack_audit(
        conn, base=BASE, db_path=DB_PATH, session_summary=st_sum
    )
    for line in lines(reports, recon, days_seen):
        print(line)
    print()
    print("=== 80%+ PRECISION STACK (HOLDOUT VS LIVE) ===")
    print("  %-28s %9s %9s %9s %10s %s"
          % ("pillar", "holdout", "baseline", "live", "wilson_lb", "verdict"))
    for p in stack_80.get("pillars_80") or []:
        h_s = ("%.1f%%" % p["holdout_wr"]) if p.get("holdout_wr") is not None else "-"
        b_s = ("%.1f%%" % p["baseline_wr"]) if p.get("baseline_wr") is not None else "-"
        l_s = ("%.1f%%" % p["live_wr"]) if p.get("live_wr") is not None else "-"
        w_s = ("%.1f%%" % p["wilson_lb"]) if p.get("wilson_lb") is not None else "-"
        print("  %-28s %9s %9s %9s %10s %s"
              % (p["name"][:28], h_s, b_s, l_s, w_s, p["verdict"]))
    print()
    print("=== MULTI-LAYER CONFLUENCE MATRIX ===")
    for c in stack_80.get("confluence_matrix") or []:
        print("  %-44s n=%-6d wr=%5.1f%% (LB %4.1f%%) lift=%+5.1fpp [%s]"
              % (c["layer"][:44], c["trades"], c["win_rate"],
                 c["wilson_lb"], c["lift_pp"], c["status"]))
    print()
    print("=== LIVE ACCURACY BY CONFIDENCE ===")
    print("  %-12s %7s %9s %12s" % ("|prob-0.5|", "rows", "accuracy", "mean ret"))
    for b in buckets:
        print("  %-12s %7d %8.1f%% %+12.5f"
              % (b["bucket"], b["rows"], b["accuracy"], b["mean_ret"]))
    # Written for the /research page, which must never recompute this on a
    # request: the sizing arm reads every asset's bars.
    with open(os.path.join(BASE, "policy_status.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"computed": datetime.now().isoformat(timespec="seconds"),
                   "days": days_seen, "reports": reports, "live": recon,
                   "buckets": buckets, "stack_80": stack_80},
                  fh, indent=1, default=float)
    conn.close()


if __name__ == "__main__":
    main()
