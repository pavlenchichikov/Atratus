"""Tests for core.dashboard - cached accessors for the web dashboard."""

import core.dashboard as dash


def test_ttl_cache_returns_cached_value():
    dash.cache_clear()
    calls = {"n": 0}

    @dash.ttl_cache(100)
    def f():
        calls["n"] += 1
        return calls["n"]

    assert f() == 1
    assert f() == 1          # served from cache, not recomputed
    assert calls["n"] == 1


def test_stale_ok_serves_the_old_value_and_refreshes_behind_it(monkeypatch):
    """A heavy page must not make the visitor wait for its recompute once it
    has been computed at least once."""
    import threading
    dash.cache_clear()
    clock = {"t": 1000.0}
    monkeypatch.setattr(dash.time, "time", lambda: clock["t"])
    release = threading.Event()
    calls = {"n": 0}

    @dash.ttl_cache(10, stale_ok=True)
    def heavy():
        calls["n"] += 1
        if calls["n"] > 1:
            release.wait(5)          # the refresh is slow; the reader is not
        return calls["n"]

    assert heavy() == 1
    clock["t"] += 11                 # expired
    assert heavy() == 1              # old value, returned at once
    assert heavy() == 1              # still old, and no second refresh started
    release.set()
    for t in list(threading.enumerate()):
        if t.name == "ttl-refresh":
            t.join(5)
    assert calls["n"] == 2
    assert heavy() == 2              # the refreshed value


def test_a_second_caller_waits_for_the_first_compute_instead_of_repeating_it():
    """A visitor arriving while the startup warm-up builds a 60 s page must not start a copy."""
    import threading
    dash.cache_clear()
    started, release = threading.Event(), threading.Event()
    calls = {"n": 0}

    @dash.ttl_cache(100)
    def heavy():
        calls["n"] += 1
        started.set()
        release.wait(5)
        return calls["n"]

    got = []
    first = threading.Thread(target=lambda: got.append(heavy()))
    first.start()
    started.wait(5)
    second = threading.Thread(target=lambda: got.append(heavy()))
    second.start()
    second.join(0.2)
    assert second.is_alive()         # waiting on the first compute, not running its own
    release.set()
    first.join(5)
    second.join(5)
    assert got == [1, 1] and calls["n"] == 1


def test_global_regime_fallback_on_failure(monkeypatch):
    dash.cache_clear()
    import regime_detector
    monkeypatch.setattr(regime_detector, "get_global_regime",
                        lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    r = dash.global_regime()
    assert r["status"] == "UNKNOWN"
    assert r["vix_value"] is None


def test_regime_score_maps_status():
    assert dash.regime_score({"status": "RISK-ON"}) > 70
    assert dash.regime_score({"status": "CRISIS"}) < 25
    assert dash.regime_score({"status": "UNKNOWN"}) == 50


def test_regime_score_moves_inside_its_status_band():
    base = {"status": "RISK-ON", "vix_value": 15.0,
            "sp500_gap50": 1.3, "sp500_gap200": 7.8}
    calm = dash.regime_score({**base, "vix_value": 13.0})
    jumpy = dash.regime_score({**base, "vix_value": 19.0})
    assert calm > jumpy                      # the number follows the inputs
    assert 60 <= jumpy <= calm <= 100        # but never leaves RISK-ON's band
    # a strong input cannot push SIDEWAYS out of 40..60
    side = dash.regime_score({"status": "SIDEWAYS", "vix_value": 10.0,
                              "sp500_gap50": 10.0, "sp500_gap200": 20.0})
    assert side == 60


def test_tail_regime_bands():
    # soft cap 2.5, hard cap 5.0 (the RISK_CONFIG defaults)
    assert dash.tail_regime(0.50, 0.70, 0.85) == "normal"
    assert dash.tail_regime(0.80, 0.70, 0.85) == "elevated"
    assert dash.tail_regime(0.90, 0.70, 0.85) == "extreme"
    assert dash.tail_regime(None, 0.70, 0.85) == "na"


def test_tail_regime_boundaries_inclusive_of_lower_band():
    # exactly at a cap stays in the lower band (strictly-greater thresholds)
    assert dash.tail_regime(0.70, 0.70, 0.85) == "normal"
    assert dash.tail_regime(0.85, 0.70, 0.85) == "elevated"


def test_market_breadth_counts(monkeypatch):
    dash.cache_clear()
    from core import track_record
    monkeypatch.setattr(track_record, "latest_signals",
                        lambda: [{"signal": "BUY"}, {"signal": "BUY"},
                                 {"signal": "SELL"}, {"signal": "WAIT"}])
    b = dash.market_breadth()
    assert b["BUY"] == 2 and b["SELL"] == 1 and b["WAIT"] == 1
    assert b["total"] == 4 and b["actionable"] == 3


def test_top_leaderboard_graceful_empty(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import performance_tracker as pt
    monkeypatch.setattr(pt, "get_leaderboard",
                        lambda days=30, model_version=None: pd.DataFrame())
    assert dash.top_leaderboard() == []


def test_top_leaderboard_records(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import performance_tracker as pt
    df = pd.DataFrame([
        {"Asset": "BTC", "Accuracy": 0.6, "Predictions": 10, "Correct": 6},
        {"Asset": "ETH", "Accuracy": 0.5, "Predictions": 8, "Correct": 4},
    ])
    monkeypatch.setattr(pt, "get_leaderboard",
                        lambda days=30, model_version=None: df)
    rows = dash.top_leaderboard(limit=1)
    assert len(rows) == 1 and rows[0]["Asset"] == "BTC"


def test_sentiment_score_extremes():
    fear = dash.sentiment_score(
        {"vix_value": 40, "sp500_trend": "BEARISH"}, {"BUY": 0, "SELL": 10})
    greed = dash.sentiment_score(
        {"vix_value": 12, "sp500_trend": "BULLISH"}, {"BUY": 10, "SELL": 0})
    assert fear < 30
    assert greed > 70


def test_sentiment_label_bands():
    assert dash.sentiment_label(10) == "Extreme Fear"
    assert dash.sentiment_label(50) == "Neutral"
    assert dash.sentiment_label(90) == "Extreme Greed"


def test_market_sentiment_composes(monkeypatch):
    dash.cache_clear()
    monkeypatch.setattr(dash, "global_regime", lambda: {
        "vix_value": 12, "vix_level": "CALM", "sp500_trend": "BULLISH"})
    monkeypatch.setattr(dash, "market_breadth", lambda: {"BUY": 8, "SELL": 2})
    s = dash.market_sentiment()
    assert s["score"] > 60
    assert s["label"] in ("Greed", "Extreme Greed")


def test_gauge_zone():
    assert dash.gauge_zone(80) == ""        # green / bullish / greed
    assert dash.gauge_zone(45) == "g-warn"  # amber / neutral
    assert dash.gauge_zone(20) == "g-bad"   # red / bearish / fear


def _make_guru_log(path):
    import sqlite3
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE guru_log (
            date TEXT, asset TEXT, lynch_score INTEGER, buffett_score INTEGER,
            graham_score INTEGER, munger_score INTEGER, council_pct REAL,
            council_verdict TEXT, data_source TEXT, price_at_signal REAL,
            ret_1d REAL, ret_5d REAL, ret_20d REAL,
            correct_1d INTEGER, correct_5d INTEGER, correct_20d INTEGER
        )
    """)
    con.execute("INSERT INTO guru_log (date, asset, lynch_score, buffett_score, "
                "graham_score, munger_score, council_pct, council_verdict, "
                "data_source, correct_5d) VALUES "
                "('2026-06-10','BTC',2,1,1,2,75.0,'BUY','yfinance_live',1)")
    con.execute("INSERT INTO guru_log (date, asset, lynch_score, buffett_score, "
                "graham_score, munger_score, council_pct, council_verdict, "
                "data_source, correct_5d) VALUES "
                "('2026-06-12','BTC',1,1,0,1,37.5,'AVOID','smartlab',NULL)")
    con.commit()
    con.close()


def test_guru_for_asset_returns_latest(tmp_path):
    path = str(tmp_path / "market.db")
    _make_guru_log(path)
    v = dash.guru_for_asset("BTC", db_path=path)
    assert v["verdict"] == "AVOID"      # latest by date, not the first row
    assert v["date"] == "2026-06-12"
    assert v["pct"] == 37.5


def test_guru_for_asset_missing_returns_none(tmp_path):
    import sqlite3
    path = str(tmp_path / "empty.db")
    sqlite3.connect(path).close()
    assert dash.guru_for_asset("NOPE", db_path=path) is None


def test_sector_momentum_records(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import sector_rotation as sr
    df = pd.DataFrame([{"Sector": "Crypto", "Momentum_Score": -3.8,
                        "Trend": "RISING", "Best_Asset": "UNI", "Worst_Asset": "ADA"}])
    monkeypatch.setattr(sr, "get_sector_momentum", lambda weeks=4: df)
    rows = dash.sector_momentum()
    assert rows[0]["Sector"] == "Crypto" and rows[0]["Trend"] == "RISING"


def test_sector_heatmap_shape(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import sector_rotation as sr
    df = pd.DataFrame([{"Sector": "Crypto", "W1": 2.0, "W2": -16.0},
                       {"Sector": "US Tech", "W1": 1.0, "W2": 0.5}])
    monkeypatch.setattr(sr, "get_sector_returns", lambda weeks=8: df)
    h = dash.sector_heatmap()
    assert h["yLabels"] == ["Crypto", "US Tech"]
    assert h["xLabels"] == ["W1", "W2"]
    assert len(h["data"]) == 4
    assert h["max"] >= 16.0 and h["min"] <= -16.0  # symmetric range


def test_correlation_stress_zone(monkeypatch):
    dash.cache_clear()
    import correlation_alert as ca
    monkeypatch.setattr(ca, "get_stress_indicator",
                        lambda: {"avg_corr": 0.8, "label": "HIGH"})
    s = dash.correlation_stress()
    assert s["score"] == 80 and s["zone"] == "g-bad"
    dash.cache_clear()
    monkeypatch.setattr(ca, "get_stress_indicator",
                        lambda: {"avg_corr": 0.03, "label": "LOW"})
    assert dash.correlation_stress()["zone"] == ""


def test_correlation_heatmap_square(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import correlation_alert as ca
    df = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]],
                      index=["BTC", "ETH"], columns=["BTC", "ETH"])
    monkeypatch.setattr(ca, "get_key_pairs_matrix", lambda: df)
    h = dash.correlation_heatmap()
    assert h["xLabels"] == ["BTC", "ETH"] and len(h["data"]) == 4


def test_accuracy_timeseries_current_and_all(monkeypatch):
    dash.cache_clear()
    import pandas as pd

    import performance_tracker as pt
    df = pd.DataFrame([{"date": "2026-06-18", "rolling_acc": 0.6, "predictions_count": 10}])
    monkeypatch.setattr(pt, "get_accuracy_history",
                        lambda window=7, model_version=None: df)
    ts = dash.accuracy_timeseries()
    assert ts["current"] and ts["all"]
    assert ts["current"][0]["rolling_acc"] == 0.6


def test_guru_latest_picks_latest_per_asset(tmp_path):
    dash.cache_clear()
    import sqlite3
    db = str(tmp_path / "market.db")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE guru_log (date TEXT, asset TEXT, lynch_score INT, "
        "buffett_score INT, graham_score INT, munger_score INT, council_pct REAL, "
        "council_verdict TEXT, data_source TEXT, price_at_signal REAL, ret_1d REAL, "
        "ret_5d REAL, ret_20d REAL, correct_1d INT, correct_5d INT, correct_20d INT)")
    con.executemany(
        "INSERT INTO guru_log (date,asset,lynch_score,buffett_score,graham_score,"
        "munger_score,council_pct,council_verdict,data_source,correct_5d) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)", [
            ("2026-06-10", "BTC", 2, 2, 1, 2, 87.5, "BUY", "yfinance", 1),
            ("2026-06-12", "BTC", 1, 1, 0, 1, 37.5, "AVOID", "yfinance", 0),
            ("2026-06-11", "ETH", 0, 0, 0, 2, 25.0, "AVOID", "technical", None),
        ])
    con.commit(); con.close()
    rows = dash.guru_latest(db_path=db)
    by = {r["asset"]: r for r in rows}
    assert by["BTC"]["date"] == "2026-06-12" and by["BTC"]["verdict"] == "AVOID"
    assert by["ETH"]["verdict"] == "AVOID" and by["ETH"]["source"] == "technical"


def test_guru_accuracy_wraps(monkeypatch):
    dash.cache_clear()
    import guru_tracker as gt
    monkeypatch.setattr(gt, "get_guru_accuracy",
                        lambda days=30, horizon="5d": {"accuracy": 0.6, "total": 10,
                                                       "correct": 6, "by_verdict": {}})
    monkeypatch.setattr(gt, "get_guru_individual_accuracy",
                        lambda days=30, horizon="5d": {"Lynch": {"accuracy": 0.7}})
    a = dash.guru_accuracy()
    assert a["council"]["accuracy"] == 0.6 and "Lynch" in a["individual"]


def test_models_health_and_stale(monkeypatch):
    dash.cache_clear()
    import model_health as mh
    monkeypatch.setattr(mh, "get_health_summary",
                        lambda: {"cb_count": 154, "avg_age_days": 11.2})
    monkeypatch.setattr(mh, "get_stale_models",
                        lambda max_age_days=30: [{"asset": "ASTR", "status": "RETRAIN",
                                                  "score": 1.4, "cb_age_days": 91.7}])
    assert dash.models_health()["cb_count"] == 154
    assert dash.models_stale()[0]["asset"] == "ASTR"


def test_news_digest_passes_filters(monkeypatch):
    dash.cache_clear()
    import news_analyzer
    seen = {}

    def fake(max_per_source=5, lang_filter="all", category_filter="all",
             fetch_summaries=True):
        seen["lang"] = lang_filter
        seen["cat"] = category_filter
        return [
            {"title": "Skip", "lang": "en", "category": "macro", "weighted_score": 0.9},
            {"title": "A", "lang": "ru", "category": "macro", "weighted_score": 0.5},
            {"title": "B", "lang": "ru", "category": "macro", "weighted_score": 0.2},
        ]

    monkeypatch.setattr(news_analyzer, "fetch_authority_digest", fake)
    items = dash.news_digest(lang="ru", category="macro", limit=1)
    assert seen == {"lang": "all", "cat": "all"}
    assert len(items) == 1 and items[0]["title"] == "A"


def test_news_digest_empty_on_failure(monkeypatch):
    dash.cache_clear()
    import news_analyzer
    monkeypatch.setattr(news_analyzer, "fetch_authority_digest",
                        lambda **k: (_ for _ in ()).throw(RuntimeError("net")))
    assert dash.news_digest() == []


def test_levels_sheet_is_cached_and_clears_by_name():
    # 1a8da4d slid a function in under this decorator and /levels went to 30-50 s
    # per visit; a fill must still drop only the levels pages, not the news.
    from core import dashboard

    assert hasattr(dashboard.levels_sheet, "__wrapped__")
    calls = []

    @dashboard.ttl_cache(300)
    def news_like():
        calls.append(1)
        return len(calls)

    dashboard.cache_clear()
    news_like()
    dashboard._CACHE[("levels_sheet", (0.0,), ())] = (9e18, ["stale"])
    dashboard.cache_clear("levels_sheet", "my_positions")
    assert ("levels_sheet", (0.0,), ()) not in dashboard._CACHE
    assert news_like() == 1


def test_range_of_flags_a_wide_day_and_drops_moex_weekends():
    import datetime as dt

    import pytest

    from core import dashboard

    start = dt.date(2026, 6, 1)
    days = [start + dt.timedelta(d) for d in range(120)]
    weekdays = [d for d in days if d.weekday() < 5][:80]
    bars = [{"date": d.isoformat(), "high": 100.5, "low": 99.5, "close": 100.0} for d in weekdays]
    calm = dashboard.range_of(bars)
    assert calm["regime"] == "normal" and calm["ratio"] == pytest.approx(1.0, rel=0.3)
    for b in bars[-5:]:
        b["high"], b["low"] = 102.0, 98.0               # a week four times wider
    assert dashboard.range_of(bars)["regime"] == "wide"
    sat = (dt.date.fromisoformat(bars[-1]["date"]) + dt.timedelta(1))
    sat += dt.timedelta((5 - sat.weekday()) % 7)
    thin = bars + [{"date": sat.isoformat(), "high": 100.01, "low": 99.99, "close": 100.0}]
    assert dashboard.range_of(thin, moex=True) == dashboard.range_of(bars)


def test_leaderboard_runs_and_coin(tmp_path, monkeypatch):
    """Same-side calls in a row are one run; 5 of 5 on one run is a coin's 50%."""
    import sqlite3

    import performance_tracker as pt
    db = tmp_path / "m.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, correct INTEGER)")
    rows = [("2099-01-0%d" % i, "ONE", "SELL", 1) for i in range(1, 6)]
    rows += [("2099-01-0%d" % i, "TWO", s, c) for i, (s, c) in
             enumerate([("BUY", 1), ("BUY", 1), ("SELL", 1), ("SELL", 0), ("SELL", 1)], 1)]
    con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?)", rows)
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", str(db))
    monkeypatch.setattr(pt, "_prepare", lambda: None)
    monkeypatch.setattr(pt, "_engine", lambda: sqlite3.connect(db))
    monkeypatch.setattr(pt, "_date_filter", lambda days: "2000-01-01")
    lb = pt.get_leaderboard(30).set_index("Asset")
    assert lb.loc["ONE", "Runs"] == 1 and lb.loc["ONE", "Coin"] == 0.5
    assert lb.loc["TWO", "Runs"] == 2 and lb.loc["TWO", "Coin"] == 0.25
    ch = pt.leaderboard_chance(lb.reset_index())
    assert ch["perfect"] == 1 and ch["board"] == 2 and abs(ch["coin"] - 2 / 32) < 1e-9


def test_disk_cache_save_and_load(tmp_path, monkeypatch):
    db_file = tmp_path / "test_market.db"
    db_file.write_text("dummy")
    cache_file = tmp_path / "_test_cache.json"
    payload = {"status": "ok", "items": [1, 2, 3]}

    dash._save_disk_cache(str(cache_file), str(db_file), payload)
    assert cache_file.exists()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    loaded = dash._load_disk_cache(str(cache_file), str(db_file))
    assert loaded == payload


def test_ttl_cache_db_keyed_invalidates_on_db_mtime_change(tmp_path):
    import os

    db_file = tmp_path / "live.db"
    db_file.write_text("v1")
    os.utime(db_file, (1000.0, 1000.0))

    calls = []

    @dash.ttl_cache(1800, stale_ok=True, db_keyed=True)
    def read_sig(db_path=None):
        calls.append(db_path)
        return len(calls)

    dash.cache_clear()
    assert read_sig(str(db_file)) == 1
    assert read_sig(str(db_file)) == 1
    assert len(calls) == 1

    db_file.write_text("v2")
    os.utime(db_file, (2000.0, 2000.0))
    assert read_sig(str(db_file)) == 2
    assert len(calls) == 2


def test_disk_cache_mtime_ignores_empty_wal_file(tmp_path):
    import os

    db = tmp_path / "m.db"
    db.write_bytes(b"sqlite")
    m0 = dash._disk_cache_mtime(db)

    wal = tmp_path / "m.db-wal"
    wal.write_bytes(b"")
    os.utime(wal, (m0 + 100.0, m0 + 100.0))
    assert dash._disk_cache_mtime(db) == m0

    wal.write_bytes(b"wal-data")
    os.utime(wal, (m0 + 200.0, m0 + 200.0))
    assert dash._disk_cache_mtime(db) > m0


def test_resolve_session_signal_keeps_sell_probability_below_half():
    dash.cache_clear()
    session_assets = {
        "AAA": {
            "market": "US",
            "today": [{"target": "day", "side": "SELL", "q": 0.08, "conf": 0.92, "strong": 1}],
        },
        "BBB": {
            "market": "US",
            "today": [{"target": "day", "side": "SELL", "q": 0.12, "conf": 0.88, "strong": 1}],
        },
    }
    res_sell = dash.resolve_session_signal("AAA", {}, session_assets)
    assert res_sell["primary_sig"] == "SELL"
    assert res_sell["prob"] == 0.08
    assert dash.expected_move(res_sell["prob"], 0.02) < 0.0

    session_timing = {
        "BBB": {"action": "ENTER:-1", "pos": -1, "held": 1, "hits": 1, "acc": 1.0},
    }
    res_enter_short = dash.resolve_session_signal("BBB", session_timing, session_assets)
    assert res_enter_short["primary_sig"] == "SELL"
    assert res_enter_short["prob"] == 0.12
    assert dash.expected_move(res_enter_short["prob"], 0.02) < 0.0


def test_confluence_storm_gate_timing_filter_and_rl_alignment(monkeypatch):
    from core import confluence_engine, hybrid_rank, vol_regime

    dash.cache_clear()
    monkeypatch.setattr(hybrid_rank, "latest", lambda db_path=None: {
        "US": [
            {"asset": "CALM_BUY", "rank": 1, "score": 0.9},
            {"asset": "OPP_TIME", "rank": 2, "score": 0.8},
            {"asset": "STORM_ASSET", "rank": 3, "score": 0.7},
            {"asset": "TAIL", "rank": 4, "score": 0.1},
        ],
    })
    monkeypatch.setattr(vol_regime, "latest", lambda db_path=None: {
        "counts": {"normal": 70, "calm": 15, "rough": 15},
    })
    monkeypatch.setattr(dash, "vol_storm_map", lambda db_path=None: {
        "CALM_BUY": 0.30,
        "OPP_TIME": 0.25,
        "STORM_ASSET": 0.82,
    })
    monkeypatch.setattr(dash, "rl_recommendations", lambda db_path=None: {
        "CALM_BUY": {
            "side": -1,
            "intraday": {"available": True, "decision": "EXECUTE NOW", "wait_adv_bp": -5.0},
        },
    })

    sessions_data = {
        "timing": {
            "assets": {
                "CALM_BUY": {"action": "FLAT", "pos": 0, "held": 0, "net_bp": None},
                "OPP_TIME": {"action": "HOLD", "pos": -1, "held": 3, "net_bp": 40.0},
                "STORM_ASSET": {"action": "FLAT", "pos": 0, "held": 0, "net_bp": None},
            },
        },
        "assets": {
            "CALM_BUY": {"market": "US", "today": [{"target": "day", "side": "BUY", "conf": 0.90, "strong": True}]},
            "OPP_TIME": {"market": "US", "today": [{"target": "day", "side": "BUY", "conf": 0.92, "strong": True}]},
            "STORM_ASSET": {"market": "US", "today": [{"target": "day", "side": "BUY", "conf": 0.95, "strong": True}]},
        },
    }

    res = confluence_engine.get_high_conviction_confluence(sessions_data=sessions_data)
    assert res["market_storm"] is False
    assets_out = [s["asset"] for s in res["signals"]]
    assert assets_out == ["CALM_BUY"]
    # RL side (-1) disagrees with BUY, so EXECUTE NOW must NOT be attached
    assert res["signals"][0]["exec_action"] == "FLAT"
    assert res["signals"][0]["wait_advantage_bp"] == 0.0
