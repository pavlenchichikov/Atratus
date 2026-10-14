"""TA in the web UI: found patterns carry the points to draw them, their state since the
breakout, and their proof flag."""
import numpy as np
import pandas as pd

from core.ta import evaluate as ev
from core.ta import patterns


def _bars(n=600, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, 0.006, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w), "low": np.minimum(o, c) * (1 - w),
                         "close": c, "volume": 1000.0}, index=pd.bdate_range("2020-01-01", periods=n))


def test_every_shape_breakout_carries_points_before_it_and_a_draw_kind():
    geo = []
    for seed in range(6):
        g = []
        patterns.swing_shapes(_bars(seed=seed), geometry=g)
        geo += g
    assert len({g["name"] for g in geo}) >= 6
    for g in geo:
        assert g["draw"] in ("zigzag", "rails", "curve", "box"), g["name"]
        pts = g.get("points") or []
        assert pts or g.get("box"), g["name"]
        assert all(p[0] <= g["bar"] for p in pts), g["name"]
        if g.get("box"):
            assert g["box"][0] <= g["box"][1] <= g["bar"] and g["box"][2] <= g["box"][3]


def test_bar_patterns_are_drawn_as_a_box_over_their_bars():
    d = _bars()
    e = np.zeros(len(d), dtype=int)
    e[300] = 1
    (g,) = ev.bar_geometry(d, e, "cdl_engulfing")
    assert g["draw"] == "box" and g["box"][:2] == [298, 300]
    assert g["box"][2] == float(d.low.iloc[298:301].min()) and g["box"][3] == float(d.high.iloc[298:301].max())


def test_the_drawing_keys_do_not_change_the_pattern_test():
    d = _bars(900, 3)
    geo = []
    patterns.swing_shapes(d, geometry=geo)
    bare = [{k: v for k, v in g.items() if k not in ("points", "draw", "box")} for g in geo]
    assert ev.pattern_trades(d, geo) == ev.pattern_trades(d, bare)


from core.ta import found


def _flat(n=60, price=100.0):
    return pd.DataFrame({"open": price, "high": price + 1, "low": price - 1, "close": price, "volume": 1.0},
                        index=pd.bdate_range("2024-01-01", periods=n))


def test_state_since_the_breakout_is_target_stop_or_open():
    d = _flat()
    g = {"bar": 40, "side": 1, "level": 100.0, "stop": 95.0, "target": 105.0}
    assert found.state(d, g) == "open"
    up = d.copy()
    up.iloc[45, up.columns.get_loc("high")] = 106.0
    assert found.state(up, g) == "target"
    dn = d.copy()
    dn.iloc[44, dn.columns.get_loc("low")] = 94.0
    dn.iloc[45, dn.columns.get_loc("high")] = 106.0
    assert found.state(dn, g) == "stop"
    both = d.copy()          # one bar touching both: the stop is assumed first
    both.iloc[45, both.columns.get_loc("low")] = 94.0
    both.iloc[45, both.columns.get_loc("high")] = 106.0
    assert found.state(both, g) == "stop"


def test_found_patterns_are_recent_named_like_the_signals_and_flagged_from_the_proofs():
    d = _bars(700, 1)
    allf = [f for f in found.found_for(d, True, 300) if f["signal"]]   # None: before SMA 200
    assert allf
    sig = allf[0]["signal"]
    got = found.found_for(d, True, 300, proven={sig})
    assert all(f["proven"] == (f["signal"] == sig) for f in got)
    for f in (f for f in got if f["signal"]):
        assert f["signal"].split("_")[-1] in ("long", "short", "vol")
        assert ("_trend_" in f["signal"]) != ("_counter_" in f["signal"])
        assert f["date"] in {str(x.date()) for x in d.index[-300:]}
        assert all(p[0] <= f["date"] for p in f["points"])
    last5 = found.found_for(d, True, 5)
    assert all(f["date"] >= str(d.index[-5].date()) for f in last5)


def test_a_volume_confirmed_breakout_takes_the_vol_signal_when_that_one_is_proven():
    d = _bars(700, 1)
    cdl = next(f for f in found.found_for(d, True, 200) if f["signal"] and f["name"].startswith("cdl_"))
    d.loc[cdl["date"], "volume"] = 1e6          # a candle has no height: volume alone confirms it
    plain = cdl["signal"].removesuffix("_vol")

    def pick(proven):
        return next(f for f in found.found_for(d, True, 200, proven=proven)
                    if f["name"] == cdl["name"] and f["date"] == cdl["date"])
    assert pick({plain + "_vol"})["signal"] == plain + "_vol" and pick({plain + "_vol"})["proven"]
    assert pick({plain})["signal"] == plain and pick({plain})["proven"]


def test_the_chart_starts_before_every_found_pattern(tmp_path, monkeypatch):
    import ta_scan
    d = _bars(700, 1)
    monkeypatch.setattr(ta_scan, "_load_with_bench", lambda con, a: d)
    c = found.chart("X", 20, db_path=str(tmp_path / "m.db"))
    dates = {b[0] for b in c["bars"]}
    assert len(c["bars"]) >= found.CHART_BARS["d"]
    for f in c["found"]:
        assert all(p[0] in dates for p in f["points"]) and f["date"] in dates


def test_found_signals_are_exactly_the_breakouts_the_scan_counts():
    # a breakout the pattern test drops (no stop, target already passed) must not carry a
    # signal name, or it would borrow a proof it never contributed to
    d = _bars(3000, 1)
    full = found.signals_mod.prepare(d)
    tested = {(r[0], str(r[6].date())) for r in ev.pattern_trades(full, found._geometry(full))}
    named = {(f["signal"].removesuffix("_vol"), f["date"]) for f in found.found_for(d, True, 200)
             if f["signal"] and f["bars_ago"] > ev.EXPIRY}        # the test needs EXPIRY bars after
    assert len(named) > 20 and named <= tested


def test_an_untradable_breakout_is_shown_but_never_proven(monkeypatch):
    d = _bars(700, 1)
    sig = next(f["signal"] for f in found.found_for(d, True, 200) if f["signal"])
    monkeypatch.setattr(ev, "tradable", lambda g, close, atr: None)
    got = found.found_for(d, True, 200, proven={sig})
    assert got and all(f["signal"] is None and not f["proven"] for f in got)


def test_the_edge_comes_from_the_scope_that_proved_the_signal():
    edges = {("ALL", "wedge_trend_long"): 0.1, ("CRYPTO", "wedge_trend_long"): -0.05}
    assert found._edges_for(edges, {"wedge_trend_long": "universe"}) == {"wedge_trend_long": 0.1}
    assert found._edges_for(edges, {"wedge_trend_long": "CRYPTO"}) == {"wedge_trend_long": -0.05}


def test_state_on_the_short_side_and_without_a_stop():
    d = _flat()
    g = {"bar": 40, "side": -1, "level": 100.0, "stop": 105.0, "target": 95.0}
    dn = d.copy()
    dn.iloc[45, dn.columns.get_loc("low")] = 94.0
    assert found.state(dn, g) == "target"
    up = d.copy()
    up.iloc[45, up.columns.get_loc("high")] = 106.0
    assert found.state(up, g) == "stop" and found.state(up, {**g, "stop": None}) == "open"


def test_a_failed_universe_pass_is_not_cached_as_complete(tmp_path, monkeypatch):
    import config
    import ta_scan
    db = str(tmp_path / "m.db")
    monkeypatch.setattr(config, "FULL_ASSET_MAP", {"AAA": "a", "BBB": "b"})
    monkeypatch.setattr(found, "_CACHE", {tf: {"key": None, "rows": None, "busy": False, "error": None}
                                          for tf in found.WINDOWS})
    calls = []

    def load(con, asset):
        calls.append(asset)
        if asset == "BBB" and len(calls) <= 2:
            raise RuntimeError("database is locked")
        return _bars(700, 1)
    monkeypatch.setattr(ta_scan, "_load_with_bench", load)
    monkeypatch.setattr(ta_scan, "_class_of", lambda a: "X")
    rows, ready = found.found_universe(20, db_path=db, wait=True)
    assert not ready and rows == []                 # the broken pass shows nothing as final
    assert "database is locked" in found.last_error()
    rows, ready = found.found_universe(20, db_path=db, wait=True)
    assert ready and {r["asset"] for r in rows} == {"AAA", "BBB"}
    n = len(calls)
    found.found_universe(20, db_path=db, wait=True)
    assert len(calls) == n                          # cached: no third pass


def test_a_breakout_with_no_distance_to_its_stop_or_target_is_not_listed(monkeypatch):
    # a candle whose stop equals its close has nothing to draw and nothing to trade
    d = _bars(700, 1)
    real = found._geometry

    def flat(dd):
        geo = real(dd)
        for g in geo:
            if g["name"].startswith("cdl_"):
                g["stop"] = g["level"]
        return geo
    got = found.found_for(d, True, 200, geometry=flat)
    assert got and not any(f["name"].startswith("cdl_") for f in got)


def test_an_isolated_pass_is_handed_to_a_child_process(monkeypatch):
    import concurrent.futures as cf
    monkeypatch.setattr(found, "ISOLATE", True)
    monkeypatch.setattr(found, "_CACHE", {tf: {"key": None, "rows": None, "busy": False, "error": None}
                                          for tf in found.WINDOWS})
    monkeypatch.setattr(found, "_rows", lambda db, tf: 1 / 0)       # must not run in this process
    sent = []

    class Pool:
        def __init__(self, n):
            sent.append(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def submit(self, fn, *args):
            sent.append(args)
            return type("F", (), {"result": lambda self: [{"asset": "X", "bars_ago": 0}]})()
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Pool)
    found._compute("db", ("k",), "1h")
    assert sent == [1, ("db", "1h")]
    assert found._CACHE["1h"]["rows"] == [{"asset": "X", "bars_ago": 0}] and found._CACHE["1h"]["error"] is None


def test_an_asset_whose_bars_stopped_is_not_found_now(monkeypatch):
    rows = [{"asset": "LIVE", "bars_ago": 0, "last": "2026-10-13"},
            {"asset": "DEAD", "bars_ago": 0, "last": "2026-09-10"},
            {"asset": "HOLIDAY", "bars_ago": 0, "last": "2026-10-09"}]
    assert [r["asset"] for r in found._fresh(rows)] == ["LIVE", "HOLIDAY"]
    hourly = [{"asset": "A", "bars_ago": 0, "last": "2026-10-13 22:00"},
              {"asset": "B", "bars_ago": 0, "last": "2026-10-01 10:00"}]
    assert [r["asset"] for r in found._fresh(hourly)] == ["A"]
    assert found._fresh([]) == []


def test_the_move_since_the_breakout_is_measured_from_its_close():
    d = _bars(700, 1)
    f = next(x for x in found.found_for(d, True, 200) if x["bars_ago"] > 3 and x["moved_atr"] is not None)
    i = len(d.tail(found.TAIL)) - 1 - f["bars_ago"]
    tail = found.signals_mod.prepare(d).tail(found.TAIL)
    from core.ta.indicators import atr
    a = float(atr(tail.high, tail.low, tail.close).iloc[-1])
    want = f["side"] * (float(tail.close.iloc[-1]) - float(tail.close.iloc[i])) / a
    assert abs(f["moved_atr"] - want) < 1e-9 and f["last"] == str(d.index[-1].date())
