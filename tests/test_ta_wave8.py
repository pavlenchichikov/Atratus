"""Wave 8: a shape's long and short sides pooled into one test (twice the trades), and a
weak side carried by it when it holds up itself and does not differ from the other side."""
import numpy as np
import pandas as pd

import ta_scan
from core.ta import evaluate as ev


def _recs(key, mean, n, seed, start="2015-01-01"):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n, freq="D")
    side = -1 if "short" in key else 1
    return [(key, side, float(r), 0.0, False, 0.0, day) for r, day in zip(rng.normal(mean, 1.0, n), days)]


def test_both_sides_row_pools_long_and_short_trades():
    st = ev.pooled_patterns(_recs("wedge_trend_long", 0.1, 200, 1) + _recs("wedge_trend_short", 0.1, 300, 2)
                            + _recs("cdl_hammer_trend_short_vol", 0.1, 100, 3, "2023-01-01"))
    assert st["wedge_trend_both"]["n"] == 500 and st["wedge_trend_both"]["kind"] == "sides"
    assert st["cdl_hammer_trend_both_vol"]["n"] == 100
    assert st["family_trend_long"]["n"] == 200          # the family does not count them twice


def _rows(long_edge=0.12, long_t=1.8, long_halves=(0.07, 0.09), short_edge=0.12, short_var=0.0016,
          both_q=0.01, no_other=False):
    rows = [{"signal": "wedge_trend_long", "kind": "pattern", "n": 800, "edge": long_edge,
             "edge0": long_halves[0], "edge1": long_halves[1], "t": long_t, "p": 0.08, "q": 0.3,
             "var": (long_edge / long_t) ** 2},
            {"signal": "wedge_trend_short", "kind": "pattern", "n": 800, "edge": short_edge, "edge0": 0.1,
             "edge1": 0.14, "t": 3.0, "p": 0.001, "q": 0.01, "var": short_var},
            ][:1 if no_other else 2] + [
             {"signal": "wedge_trend_both", "kind": "sides", "n": 1600, "edge": 0.1, "edge0": 0.09,
             "edge1": 0.11, "t": 3.2, "p": 0.0007, "q": both_q, "var": 0.001}]
    ta_scan._prove_patterns(rows, 0.05)
    return {r["signal"]: r for r in rows}


def test_a_weak_side_is_carried_by_its_proven_both_sides_test():
    by = _rows()
    assert by["wedge_trend_long"]["proven"] and by["wedge_trend_long"]["proven_by"] == "sides"


def test_no_carry_without_a_proven_both_sides_test():
    assert not _rows(both_q=0.2)["wedge_trend_long"]["proven"]


def test_no_carry_when_the_side_fails_a_half():
    assert not _rows(long_halves=(-0.02, 0.15))["wedge_trend_long"]["proven"]


def test_no_carry_when_the_sides_differ():
    # short +0.60 +- 0.04 against long +0.08 +- 0.057: one side carries the pool alone
    assert not _rows(short_edge=0.6)["wedge_trend_long"]["proven"]


def test_evidence_names_the_both_sides_test():
    by = _rows()
    sig = [{"signal": "wedge_trend_long", "family": "pattern", "asset": "BTC"}]
    rows = list(by.values())
    for r in rows:
        r.update(hit=0.4, placebo_hit=0.35)
    ta_scan._mark_pooled(sig, [], rows)
    assert sig[0]["proven"] and "both sides" in sig[0]["evidence"]


def test_a_side_must_reach_one_sided_5_percent_itself():
    # 10-13 review: at t >= 1.0 a null side next to a real one was carried ~9% of the time
    assert not _rows(long_t=1.4)["wedge_trend_long"]["proven"]


def test_no_carry_when_the_other_side_has_no_row():
    assert not _rows(no_other=True)["wedge_trend_long"]["proven"]


def test_both_sides_rows_do_not_dilute_the_side_bh():
    rng = np.random.default_rng(0)
    extras = {}
    for k, name in enumerate(["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"]):
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))),
                      index=pd.bdate_range("2020-01-01", periods=900))
        d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
        x = ta_scan._pooled_inputs(d, None)
        day = pd.Timestamp("2021-01-01") + pd.Timedelta(days=k)
        x["patterns"] = [(f"s{i}_trend_{side}", 1 if side == "long" else -1, float(r), 0.0, False, 0.0,
                          day + pd.Timedelta(days=j))
                         for i in range(6) for side in ("long", "short")
                         for j, r in enumerate(rng.normal(0.1 if i == 0 else 0.0, 1.0, 40))]
        extras[name] = x
    _t, pats = ta_scan._pooled(extras, {a: 0.005 for a in extras}, 0.05, "now")
    sides = [r for r in pats if r["kind"] != "sides" and r["scope"] == "ALL"]           # the side rows and their families
    assert [r["q"] for r in sides] == ev.bh([r["p"] for r in sides], 0.05)
