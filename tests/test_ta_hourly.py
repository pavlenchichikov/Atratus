"""Hourly TA: patterns on 1-hour bars from intraday.db, judged against the same hour on a
like bar, pooled over all assets and per class; reversed candles are tested as their own
signals; an asset takes the ALL verdict, or its class's."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from core.ta import hourly


def _store(path, assets, n=1500, seed=0, start="2025-01-06 07:00", tz="Europe/Moscow", hours=None):
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE bars_1h (asset TEXT NOT NULL, ts TEXT NOT NULL, open REAL, high REAL, low REAL, "
                "close REAL, volume REAL, PRIMARY KEY (asset, ts))")
    con.execute("CREATE TABLE asset_tz (asset TEXT PRIMARY KEY, tz TEXT NOT NULL)")
    if hours:       # a 4-hour session: enough bars per hour for the same-hour placebo
        days = pd.bdate_range(start[:10], periods=n // len(hours) + 1, tz="UTC")
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in hours])[:n]
    else:
        idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    for a in assets:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
        o = np.r_[c[0], c[:-1]]
        w = np.abs(rng.normal(0, 0.002, n))
        con.executemany("INSERT INTO bars_1h VALUES (?,?,?,?,?,?,?)", [
            (a, t.isoformat(), float(o[i]), float(max(o[i], c[i]) * (1 + w[i])),
             float(min(o[i], c[i]) * (1 - w[i])), float(c[i]), 1000.0) for i, t in enumerate(idx)])
        con.execute("INSERT INTO asset_tz VALUES (?,?)", (a, tz))
    con.commit()
    con.close()


def test_load_gives_local_hours_and_drops_weekend_bars_of_moex_assets(tmp_path, monkeypatch):
    db = str(tmp_path / "i.db")
    _store(db, ["SBER", "BTC"], n=400)
    monkeypatch.setattr(hourly, "_is_moex", lambda a: a == "SBER")
    sber, hour = hourly.load("SBER", db)
    btc, _ = hourly.load("BTC", db)
    assert len(btc) == 400 and len(sber) < 400
    assert (sber.index.tz_convert("Europe/Moscow").dayofweek < 5).all()
    assert hour[0] == sber.index[0].tz_convert("Europe/Moscow").hour     # 07:00 UTC = 10:00 Moscow
    assert list(sber.columns) == ["open", "high", "low", "close", "volume"]


def test_load_starts_after_the_last_impossible_price_jump(tmp_path):
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=300)
    con = sqlite3.connect(db)
    con.execute("UPDATE bars_1h SET open=open*10, high=high*10, low=low*10, close=close*10 "
                "WHERE ts < (SELECT ts FROM bars_1h ORDER BY ts LIMIT 1 OFFSET 100)")
    con.commit()
    con.close()
    d, _ = hourly.load("AAA", db)
    assert len(d) == 200


def test_reversed_candles_are_tested_as_their_own_signals(tmp_path):
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=6000, start="2015-01-05 07:00", hours=(7, 8, 9, 10))
    _asset, trades = hourly.asset_trades((db, "AAA"))
    names = {t[0] for t in trades}
    assert any(n.startswith("cdl_fade_") for n in names) and any(
        n.startswith("cdl_") and not n.startswith("cdl_fade_") for n in names)


def test_the_scan_writes_pooled_rows_and_its_meta_and_a_rerun_replaces_them(tmp_path, monkeypatch):
    import ta_scan
    import ta_scan_hourly
    db = str(tmp_path / "i.db")
    names = [f"A{i}" for i in range(6)]
    _store(db, names, n=6000, start="2015-01-05 07:00", hours=(7, 8, 9, 10))
    monkeypatch.setattr(ta_scan, "_class_of", lambda a: "CRYPTO")
    out = ta_scan_hourly.scan(db_path=db, assets=names, jobs=1)
    con = sqlite3.connect(db)
    scopes = {r[0] for r in con.execute("SELECT DISTINCT scope FROM ta_pattern_stats_1h")}
    n1 = con.execute("SELECT count(*) FROM ta_pattern_stats_1h").fetchone()[0]
    meta = con.execute("SELECT assets, bars_through FROM ta_scan_1h_meta").fetchall()
    con.close()
    assert scopes == {"ALL", "CRYPTO"} and n1 == out["rows"] and meta[0][0] == 6
    assert meta[0][1] > "2015"
    ta_scan_hourly.scan(db_path=db, assets=names, jobs=1)
    con = sqlite3.connect(db)
    assert con.execute("SELECT count(*) FROM ta_pattern_stats_1h").fetchone()[0] == n1
    assert con.execute("SELECT count(*) FROM ta_scan_1h_meta").fetchone()[0] == 1
    con.close()


def test_a_reversed_candle_row_is_labelled_as_reversed():
    import ta_scan
    (row,) = ta_scan._pattern_rows("ALL", {"cdl_fade_hammer_trend_short": {"n": 1}}, "now")
    assert "(reversed)" in row["label"] and "Hammer" in row["label"]


@pytest.mark.parametrize("all_proven, cls_proven, want", [(1, 0, ("ALL", 0.2)), (0, 1, ("CRYPTO", 0.5)),
                                                          (1, 1, ("ALL", 0.2)), (0, 0, None)])
def test_an_asset_takes_the_all_verdict_or_else_its_class(tmp_path, all_proven, cls_proven, want):
    db = str(tmp_path / "i.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_pattern_stats_1h (scope, signal, kind, edge, proven)")
    con.executemany("INSERT INTO ta_pattern_stats_1h VALUES (?,?,?,?,?)", [
        ("ALL", "wedge_trend_long", "pattern", 0.2, all_proven),
        ("CRYPTO", "wedge_trend_long", "pattern", 0.5, cls_proven),
        ("ALL", "wedge_trend_both", "sides", 0.9, 1)])
    con.commit()
    con.close()
    got = hourly.proofs("CRYPTO", db)
    assert got.get("wedge_trend_long") == want and "wedge_trend_both" not in got
    assert hourly.proofs("CRYPTO", str(tmp_path / "none.db")) == {}


def test_the_hourly_chart_names_bars_by_local_time_and_flags_proofs(tmp_path, monkeypatch):
    import ta_scan
    from core.ta import found
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=1200, hours=(7, 8, 9, 10))          # 07:00 UTC = 10:00 Moscow
    monkeypatch.setattr(ta_scan, "_class_of", lambda a: "CRYPTO")
    c = found.chart("AAA", 24, db_path=db, timeframe="1h")
    assert len(c["bars"]) >= found.CHART_BARS["1h"] and c["bars"][-1][0][11:] in ("10:00", "11:00", "12:00", "13:00")
    stamps = {b[0] for b in c["bars"]}
    assert c["found"] and all(f["date"] in stamps and f["bars_ago"] < 24 for f in c["found"])
    assert all(p[0] in stamps for f in c["found"] for p in f["points"])
    assert not any(f["proven"] for f in c["found"])
    sig = next(f["signal"] for f in c["found"] if f["signal"])
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_pattern_stats_1h (scope, signal, kind, edge, proven)")
    con.execute("INSERT INTO ta_pattern_stats_1h VALUES ('ALL', ?, 'pattern', 0.3, 1)", (sig,))
    con.commit()
    con.close()
    c = found.chart("AAA", 24, db_path=db, timeframe="1h")
    hit = [f for f in c["found"] if f["signal"] == sig]
    assert hit and all(f["proven"] and f["edge"] == 0.3 for f in hit)


def test_reversed_candles_are_found_on_hourly_bars_and_named_as_such(tmp_path):
    from core.ta import found
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=1200, hours=(7, 8, 9, 10))
    got = found.chart("AAA", 24, db_path=db, timeframe="1h")["found"]
    fades = [f for f in got if f["name"].startswith("cdl_fade_")]
    assert fades and all("(reversed)" in f["label"] for f in fades)


def test_the_hourly_universe_has_its_own_cache_and_windows(tmp_path, monkeypatch):
    import config
    import ta_scan
    from core.ta import found
    db = str(tmp_path / "i.db")
    _store(db, ["AAA", "BBB"], n=1200, hours=(7, 8, 9, 10))
    monkeypatch.setattr(config, "FULL_ASSET_MAP", {"AAA": "a", "BBB": "b"})
    monkeypatch.setattr(ta_scan, "_class_of", lambda a: "CRYPTO")
    monkeypatch.setattr(found, "_CACHE", {tf: {"key": None, "rows": None, "busy": False, "error": None}
                                          for tf in found.WINDOWS})
    rows, ready = found.found_universe(24, db_path=db, wait=True, timeframe="1h")
    assert ready and {r["asset"] for r in rows} == {"AAA", "BBB"}
    one, _ = found.found_universe(1, db_path=db, timeframe="1h")
    assert all(r["bars_ago"] == 0 for r in one) and len(one) < len(rows)
    assert found._CACHE["d"]["rows"] is None


def test_a_reversed_candle_is_the_same_bar_taken_the_other_way():
    from core.ta import found
    rng = np.random.default_rng(3)
    n = 900
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, 0.006, n))
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w), "low": np.minimum(o, c) * (1 - w),
                      "close": c, "volume": 1.0}, index=pd.date_range("2025-01-01", periods=n, freq="h"))
    geo = hourly.geometry(found.signals_mod.prepare(d))
    side = {(g["name"], g["bar"]): g["side"] for g in geo if g["name"].startswith("cdl_")}
    fades = [(k, s) for k, s in side.items() if k[0].startswith("cdl_fade_")]
    assert fades and all(side[("cdl_" + name[len("cdl_fade_"):], bar)] == -s for (name, bar), s in fades)


def test_the_hourly_placebo_is_matched_to_the_local_hour(tmp_path, monkeypatch):
    from core.ta import evaluate as ev
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=1200, hours=(7, 8, 9, 10))
    seen = {}
    monkeypatch.setattr(ev, "pattern_trades", lambda d, geo, **kw: seen.update(kw, n=len(d)) or [])
    hourly.asset_trades((db, "AAA"))
    assert set(np.unique(seen["match"])) == {10, 11, 12, 13} and len(seen["match"]) == seen["n"]
    assert seen["min_pool"] == hourly.MIN_POOL < 50


def test_a_smaller_pool_minimum_keeps_breakouts_of_thin_cells():
    from core.ta import evaluate as ev
    rng = np.random.default_rng(5)
    n = 1500
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, 0.006, n))
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w), "low": np.minimum(o, c) * (1 - w),
                      "close": c, "volume": 1.0}, index=pd.date_range("2025-01-01", periods=n, freq="h"))
    geo = hourly.geometry(d)
    hour = np.arange(n) % 7
    assert len(ev.pattern_trades(d, geo, match=hour, min_pool=20)) > len(ev.pattern_trades(d, geo, match=hour))


def test_an_hourly_volume_row_must_hold_in_both_halves_too():
    import ta_scan
    row = {"scope": "ALL", "signal": "wedge_trend_long_vol", "kind": "pattern", "n": 900, "edge": 0.2,
           "edge0": -0.1, "edge1": 0.4, "t": 4.0, "p": 1e-5, "q": 1e-4}
    daily, hourly_row = dict(row), dict(row)
    ta_scan._prove_patterns([daily], 0.05)
    ta_scan._prove_patterns([hourly_row], 0.05, vol_first_half=True)
    assert daily["proven"] and not hourly_row["proven"]
    ok = dict(row, edge0=0.1)
    ta_scan._prove_patterns([ok], 0.05, vol_first_half=True)
    assert ok["proven"]


def test_a_partial_scan_does_not_replace_the_universe_proofs(tmp_path, monkeypatch):
    import ta_scan
    import ta_scan_hourly
    db = str(tmp_path / "i.db")
    _store(db, ["A0", "A1"], n=1500, hours=(7, 8, 9, 10))
    monkeypatch.setattr(ta_scan, "_class_of", lambda a: "CRYPTO")
    out = ta_scan_hourly.scan(db_path=db, assets=["A0"], jobs=1, write=False)
    con = sqlite3.connect(db)
    assert out["assets"] == 1 and not con.execute(
        "SELECT name FROM sqlite_master WHERE name='ta_pattern_stats_1h'").fetchone()
    con.close()


def test_new_hourly_bars_refresh_the_found_list(tmp_path, monkeypatch):
    from core.ta import found, scan_runner
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=600, hours=(7, 8, 9, 10))
    monkeypatch.setattr(scan_runner, "BASE", str(tmp_path))
    monkeypatch.setattr(scan_runner, "LOGS", str(tmp_path))
    k1 = found._universe_key(db, "1h")
    (tmp_path / "ta_job_topup_ui.log").write_text("mode top_up: 1 fetched")
    assert found._universe_key(db, "1h") != k1


def test_a_locked_store_is_an_error_not_an_asset_without_bars(tmp_path, monkeypatch):
    db = str(tmp_path / "i.db")
    _store(db, ["AAA"], n=50)

    def boom(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(hourly.sqlite3, "connect", boom)
    with pytest.raises(sqlite3.OperationalError):
        hourly.load("AAA", db)
