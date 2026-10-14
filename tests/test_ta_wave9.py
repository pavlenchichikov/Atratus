"""Wave 9: patterns also judged AGAINST the 200-day trend (classical reversal use), in their
own BH families, and every pattern test also run per asset class."""
import numpy as np
import pandas as pd

import ta_scan
from core.ta import evaluate as ev
from core.ta import signals
from core.ta.indicators import sma


def _falling(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 200 * np.exp(np.cumsum(rng.normal(-0.002, 0.01, n)))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0},
                        index=pd.bdate_range("2015-01-01", periods=n))


def test_a_long_breakout_in_a_downtrend_is_a_counter_trend_trade():
    d = _falling()
    i = 300
    c = float(d.close.iloc[i])
    g = {"name": "wedge", "bar": i, "side": 1, "level": c, "stop": c * 0.97, "target": c * 1.06}
    (rec,) = ev.pattern_trades(d, [g])
    assert rec[0] == "wedge_counter_long" and rec[1] == 1


def test_counter_rows_have_their_own_families_and_pools():
    assert ev._family_of("wedge_counter_long") == "_counter_long"
    assert ev._family_of("cdl_hammer_counter_short_vol") == "_cdl_counter_short_vol"
    assert ev._both_of("cdl_hammer_counter_short_vol") == "cdl_hammer_counter_both_vol"
    days = pd.date_range("2015-01-01", periods=300, freq="D")
    recs = [("wedge_counter_long", 1, 0.1, 0.0, False, 0.0, d) for d in days]
    recs += [("wedge_trend_long", 1, 0.1, 0.0, False, 0.0, d) for d in days[:100]]
    st = ev.pooled_patterns(recs)
    assert st["family_counter_long"]["n"] == 300 and st["family_trend_long"]["n"] == 100
    assert st["wedge_counter_both"]["kind"] == "sides"


def test_counter_signals_are_registered_and_pooled():
    assert "wedge_counter_long" in ta_scan.POOLED and "cdl_hammer_counter_long_vol" in ta_scan.POOLED
    d = signals.prepare(_falling(900, 3))
    base = signals.SIGNALS["engulfing"].fn(d).to_numpy()
    var = signals.SIGNALS["cdl_engulfing_counter_long"].fn(d).to_numpy()
    down = (d.close < sma(d.close, 200)).to_numpy()
    assert set(np.flatnonzero(var)) <= set(np.flatnonzero((base == 1) & down))


CRYPTO = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"]


def _extras(rng, edge_by_asset):
    extras = {}
    for k, name in enumerate(edge_by_asset):
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))),
                      index=pd.bdate_range("2020-01-01", periods=900))
        d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
        x = ta_scan._pooled_inputs(d, None)
        day = pd.Timestamp("2018-01-01") + pd.Timedelta(days=k)
        x["patterns"] = [("wedge_trend_long", 1, float(r), 0.0, False, 0.0, day + pd.Timedelta(days=3 * j))
                         for j, r in enumerate(rng.normal(edge_by_asset[name], 1.0, 150))]
        extras[name] = x
    return extras


def test_patterns_are_also_judged_per_asset_class():
    rng = np.random.default_rng(1)
    edges = {a: 0.4 for a in CRYPTO} | {f"ZZ{i}": -0.3 for i in range(14)}     # crypto works, others not
    _t, pats = ta_scan._pooled(_extras(rng, edges), {a: 0.005 for a in edges}, 0.05, "now")
    by = {(r["scope"], r["signal"]): r for r in pats}
    assert not by[("ALL", "wedge_trend_long")]["proven"]
    assert by[("CRYPTO", "wedge_trend_long")]["proven"]
    assert "[CRYPTO]" in by[("CRYPTO", "wedge_trend_long")]["label"]


def test_each_scope_mode_and_kind_is_its_own_bh_family():
    rng = np.random.default_rng(2)
    edges = {a: 0.1 for a in CRYPTO} | {f"ZZ{i}": 0.0 for i in range(6)}
    _t, pats = ta_scan._pooled(_extras(rng, edges), {a: 0.005 for a in edges}, 0.05, "now")
    fam = [r for r in pats if r["scope"] == "CRYPTO" and r["kind"] != "sides"]
    assert [r["q"] for r in fam] == ev.bh([r["p"] for r in fam], 0.05)


def test_an_asset_takes_its_class_verdict_when_all_assets_do_not_prove_it():
    pats = [{"scope": "ALL", "signal": "wedge_trend_long", "n": 900, "edge": 0.01, "edge0": 0.0, "edge1": 0.02,
             "hit": 0.4, "placebo_hit": 0.4, "q": 0.6, "proven": 0, "proven_by": None},
            {"scope": "CRYPTO", "signal": "wedge_trend_long", "n": 300, "edge": 0.3, "edge0": 0.3, "edge1": 0.3,
             "hit": 0.5, "placebo_hit": 0.4, "q": 0.01, "proven": 1, "proven_by": "own"}]
    sig = [{"signal": "wedge_trend_long", "family": "pattern", "asset": "BTC"},
           {"signal": "wedge_trend_long", "family": "pattern", "asset": "SBER"}]
    ta_scan._mark_pooled(sig, [], pats)
    assert sig[0]["proven"] and sig[0]["scope"] == "CRYPTO" and "CRYPTO" in sig[0]["evidence"]
    assert not sig[1]["proven"] and sig[1]["scope"] == "universe"


def test_the_ta_tab_shows_a_class_row_only_where_it_proves(tmp_path):
    import sqlite3

    from core.ta import live
    path = str(tmp_path / "m.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, proven, "
                "scope, evidence, lower1, scanned_at)")
    con.execute("CREATE TABLE ta_trend_stats (scope, system, kind, label, n_assets, sharpe, sharpe0, sharpe1, "
                "bench, bench0, bench1, maxdd, bench_maxdd, sharpe_low_cost, q, proven)")
    con.execute("CREATE TABLE ta_level_stats (asset, kind, horizon, n, held, placebo, proven, lower1)")
    con.execute("CREATE TABLE ta_pattern_stats (%s)" % ", ".join(ta_scan.PATTERN_COLS))
    for scope, proven in (("ALL", 0), ("CRYPTO", 1), ("STOCKS", 0)):
        con.execute("INSERT INTO ta_pattern_stats (scope, signal, label, kind, n, edge, proven) "
                    "VALUES (?, 'wedge_trend_long', 'Wedge', 'pattern', 100, 0.1, ?)", (scope, proven))
    con.commit()
    con.close()
    rows = live.universe_summary(path)["patterns"]
    assert sorted(r["scope"] for r in rows) == ["ALL", "CRYPTO"]


def test_class_rows_share_one_bh_family_per_mode_and_kind_across_classes():
    # 10-13 review: one family per class made ~128 families and ~4-5 false proofs a scan
    rows = [{"scope": s, "signal": "wedge_trend_long", "kind": "pattern"} for s in ("CRYPTO", "US TECH")]
    rows.append({"scope": "ALL", "signal": "wedge_trend_long", "kind": "pattern"})
    fams = {ta_scan._bh_family(r) for r in rows}
    assert len(fams) == 2


def test_a_class_row_is_proven_only_on_its_own():
    rows = [{"scope": "CRYPTO", "signal": "family_trend_long", "kind": "family", "n": 5000, "edge": 0.1,
             "edge0": 0.1, "edge1": 0.1, "t": 5.0, "p": 1e-7, "q": 1e-6},
            {"scope": "CRYPTO", "signal": "wedge_trend_long", "kind": "pattern", "n": 300, "edge": 0.12,
             "edge0": 0.1, "edge1": 0.14, "t": 1.6, "p": 0.055, "q": 0.2, "shrunk": 0.1, "shrunk_sd": 0.02,
             "family": "family_trend_long"}]
    ta_scan._prove_patterns(rows, 0.05, routes=False)
    assert not rows[1]["proven"]


def test_class_scope_clusters_by_month_across_assets():
    # ten assets of one class breaking out the same days: one market event, not ten trades
    rng = np.random.default_rng(4)
    recs = []
    for m in range(60):
        day = pd.Timestamp("2016-01-01") + pd.DateOffset(months=m)
        v = float(rng.normal(0.15, 1.0))
        recs += [("wedge_trend_long", 1, v + float(rng.normal(0, 0.05)), 0.0, False, 0.0, day, f"A{j}")
                 for j in range(10)]
    by_asset = ev.pooled_patterns(recs)["wedge_trend_long"]["t"]
    by_month = ev.pooled_patterns(recs, by_month=True)["wedge_trend_long"]["t"]
    assert by_month < by_asset / 2


def test_bars_without_a_trend_state_are_skipped():
    d = _falling()
    c = float(d.close.iloc[100])
    g = {"name": "wedge", "bar": 100, "side": 1, "level": c, "stop": c * 0.97, "target": c * 1.06}
    assert ev.pattern_trades(d, [g]) == []


def test_no_shape_name_can_be_mistaken_for_a_mode_or_side():
    from core.ta.signals_bars import BAR_BASES
    from core.ta.signals_patterns import LABELS
    for name in (*LABELS, *BAR_BASES):
        for word in ("trend", "counter", "long", "short", "both", "fade"):
            assert word not in name.split("_"), name


def test_the_placebo_can_be_matched_to_the_signal_bar_key():
    # hourly bars: a placebo from any hour mixes in hour-of-day drift; match draws it from the same hour
    d = _falling(3000, 5)     # the key also carries the bar key (wave 10): needs a longer pool
    i = 2400
    c = float(d.close.iloc[i])
    g = {"name": "wedge", "bar": i, "side": -1, "level": c, "stop": c * 1.03, "target": c * 0.94}
    key = np.arange(len(d)) % 7
    picks = []
    orig = ev._trade_r_many

    def spy(hi_w, lo_w, cl, idx, *a, **k):
        picks.extend(int(j) for j in np.ravel(idx))      # the breakout's bar, then its placebo
        return orig(hi_w, lo_w, cl, idx, *a, **k)
    ev._trade_r_many = spy
    try:
        ev.pattern_trades(d, [g], match=key)
    finally:
        ev._trade_r_many = orig
    assert len(picks) == 1 + ev.PLACEBO_K and all(key[j] == key[i] for j in picks)
