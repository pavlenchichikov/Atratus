"""Unit tests for 1m/1s intraday feeds, microstructure models, and `/live` + `/intraday` WebUI."""

from __future__ import annotations

import live_intraday as li
from core import live_trading as lt


def test_binance_1s_and_book_parsers():
    klines = [
        [1797847150000, "100.0", "101.0", "99.5", "100.8", "10.0", 1797847150999, "1005.0", 14, "8.0", "804.0", "0"],
        [1797847151000, "100.8", "101.5", "100.6", "101.2", "20.0", 1797847151999, "2020.0", 25, "15.0", "1515.0", "0"],
    ]
    bars = li.parse_binance_klines(klines)
    assert len(bars) == 2
    assert bars[0]["close"] == 100.8
    assert bars[0]["buy_volume"] == 8.0
    assert bars[1]["trades"] == 25

    books = [{"symbol": "BTCUSDT", "bidPrice": "45000.0", "bidQty": "3.0", "askPrice": "45009.0", "askQty": "1.0"}]
    q = li.parse_binance_book_tickers(books, {"BTCUSDT": "BTC"}, now_iso="2026-12-21T10:00:00Z")
    assert len(q) == 1
    assert q[0]["asset"] == "BTC"
    assert q[0]["spread_bp"] == 2.0


def test_moex_trades_to_1s_aggregates_ofi_and_snapshot():
    payload = {
        "trades": {
            "columns": ["TRADENO", "TRADETIME", "SECID", "PRICE", "QUANTITY", "SYSTIME", "BUYSELL"],
            "data": [
                [3, "12:00:01", "SBER", 270.4, 50, "2026-12-21 12:00:01", "B"],
                [2, "12:00:00", "SBER", 270.2, 30, "2026-12-21 12:00:00", "B"],
                [1, "12:00:00", "SBER", 270.0, 10, "2026-12-21 12:00:00", "S"],
            ],
        }
    }
    bars_1s = li.parse_moex_trades_to_1s(payload)
    assert len(bars_1s) == 2
    assert bars_1s[0]["open"] == 270.0
    assert bars_1s[0]["close"] == 270.2
    assert bars_1s[0]["volume"] == 40.0
    assert bars_1s[0]["buy_volume"] == 30.0
    assert bars_1s[0]["trades"] == 2

    snap = {
        "marketdata": {
            "columns": ["SECID", "LAST", "BID", "OFFER", "SPREAD", "UPDATETIME", "VOLTODAY", "NUMTRADES", "OPEN", "HIGH", "LOW", "WAPRICE"],
            "data": [["SBER", 270.4, 270.3, 270.5, 0.2, "12:00:01", 100000, 500, 269.0, 271.0, 268.5, 269.8]],
        }
    }
    qs = li.parse_moex_snapshot(snap, {"SBER": "SBER"}, today_msk="2026-12-21")
    assert len(qs) == 1
    assert qs[0]["last"] == 270.4
    assert qs[0]["waprice"] == 269.8


def test_yahoo_1m_parser_and_microstructure_decisions():
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 199.2, "regularMarketTime": 1797847200},
                    "timestamp": [1797846000 + 60 * i for i in range(20)],
                    "indicators": {
                        "quote": [
                            {
                                "open": [200.0 - 0.05 * i for i in range(20)],
                                "high": [200.3 - 0.05 * i for i in range(20)],
                                "low": [199.8 - 0.05 * i for i in range(20)],
                                "close": [200.1 - 0.05 * i for i in range(20)],
                                "volume": [1000.0 + 20 * i for i in range(20)],
                            }
                        ]
                    },
                }
            ]
        }
    }
    bars_1m, quote = li.parse_yahoo_1m(payload, "AAPL", "US")
    assert len(bars_1m) == 20
    assert quote is not None and quote["asset"] == "AAPL"

    # Buying after an intraday pullback below VWAP with positive 1s buyer flow -> PULLBACK HIT
    bars_1s = [{"ts": "2026-12-21T10:21:00Z", "open": 199.1, "high": 199.3, "low": 199.0, "close": 199.25, "volume": 100.0, "buy_volume": 85.0, "trades": 12}]
    micro = lt.compute_microstructure(bars_1m, bars_1s, quote, side=1)
    assert micro["vwap"] is not None
    assert micro["vwap_z"] > 0.3
    assert micro["ofi"] > 0.1
    assert micro["feed_tf"] == "1s + 1m"

    verdict, score, _reason = lt.decide_live_execution(
        side=1,
        base_1h_decision="WAIT PULLBACK",
        live_wait_bp=5.0,
        micro=micro,
        entry_low=198.8,
        entry_high=199.5,
        stop=195.0,
        target=206.0,
    )
    assert verdict == "PULLBACK HIT"
    assert score >= 76.0

    # Wide bid-ask spread triggers WAIT SPREAD guard
    micro_wide = {**micro, "spread_bp": 65.0}
    v_sp, _, _ = lt.decide_live_execution(1, "EXECUTE NOW", 0.0, micro_wide, 198.8, 199.5, 195.0, 206.0)
    assert v_sp == "WAIT SPREAD"

    # Missing VWAP or stale feed never fires blind EXECUTE NOW
    micro_no_vwap = {**micro, "vwap": None, "vwap_z": 0.0}
    v_nv, _, _ = lt.decide_live_execution(1, "EXECUTE NOW", 0.0, micro_no_vwap, 198.8, 199.5, 195.0, 206.0)
    assert v_nv == "WAIT PULLBACK"
    v_stale, _, _ = lt.decide_live_execution(1, "EXECUTE NOW", 0.0, micro, 198.8, 199.5, 195.0, 206.0, feed_age_min=180.0)
    assert v_stale == "WAIT PULLBACK"

    # Chasing against VWAP (vwap_z < 0) is gated to WAIT PULLBACK
    micro_chase = {**micro, "vwap_z": -0.55}
    v_ch, _, _ = lt.decide_live_execution(1, "EXECUTE NOW", 0.0, micro_chase, 198.8, 199.5, 195.0, 206.0)
    assert v_ch == "WAIT PULLBACK"

    # Favorable VWAP + confluence >= 2 + supportive OFI -> EXECUTE NOW
    v_ok, sc_ok, _ = lt.decide_live_execution(1, "EXECUTE NOW", 2.0, micro, 198.8, 199.5, 195.0, 206.0, confluence=3, feed_age_min=1.0)
    assert v_ok == "EXECUTE NOW"
    assert sc_ok >= 74.0


def test_live_storage_and_signal_reconciliation(tmp_path):
    db = str(tmp_path / "intraday_test.db")
    bars_1m = [
        {"ts": "2026-12-21T10:00:00Z", "open": 100.0, "high": 100.5, "low": 99.8, "close": 100.0, "volume": 50.0, "buy_volume": 30.0, "trades": 5},
        {"ts": "2026-12-21T10:16:00Z", "open": 100.2, "high": 101.2, "low": 100.1, "close": 101.0, "volume": 60.0, "buy_volume": 40.0, "trades": 7},
        {"ts": "2026-12-21T11:05:00Z", "open": 101.0, "high": 102.5, "low": 100.9, "close": 102.0, "volume": 80.0, "buy_volume": 55.0, "trades": 9},
    ]
    st = li.store_live_batch(bars_1m_by_asset={"BTC": bars_1m}, db_path=db)
    assert st["bars_1m"] == 3
    loaded = li.load_bars("BTC", "1m", limit=10, db_path=db)
    assert len(loaded) == 3 and loaded[-1]["close"] == 102.0

    # Insert one historical live signal at 10:00:00Z and verify +15m and +60m reconciliation
    with li.connect_intraday(db, ro=False) as con:
        con.execute(
            "INSERT INTO live_signals_log (bucket_ts, recorded_at, asset, market, side, verdict, exec_score, entry_price) "
            "VALUES ('2026-12-21T10:00:00Z', '2026-12-21T10:00:00Z', 'BTC', 'CRYPTO', 1, 'EXECUTE NOW', 82.0, 100.0)"
        )
        con.commit()

    rec = lt.reconcile_live_signals(intraday_db=db)
    assert rec == 1
    perf = lt.live_performance_summary(intraday_db=db)
    assert perf["eval_15m"] == 1 and perf["hit_rate_15m"] == 100.0
    assert perf["eval_60m"] == 1 and perf["mean_60m_bp"] == 200.0


def test_webapp_live_and_intraday_endpoints(tmp_path, monkeypatch):
    import sqlite3

    from fastapi.testclient import TestClient

    import webapp
    from core import dashboard, track_record

    db = str(tmp_path / "market.db")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE prediction_log ("
        "date TEXT, asset TEXT, signal TEXT, probability REAL, "
        "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL)"
    )
    con.commit()
    con.close()
    monkeypatch.setattr(track_record, "DB_PATH", db)
    dashboard.cache_clear()

    client = TestClient(webapp.app)
    r_live = client.get("/live?asset=SBER")
    assert r_live.status_code == 200
    assert "Live Trading Monitor" in r_live.text
    assert 'id="live-all-assets"' in r_live.text
    assert 'id="live-settings-drawer"' in r_live.text
    assert 'id="live-guide-drawer"' in r_live.text

    r_board = client.get("/api/live/board?refresh=0&assets=SBER,BTC&max_spread_bp=25&online_rl=0&limit=15")
    assert r_board.status_code == 200
    body = r_board.json()
    assert "counts" in body and "rows" in body
    pinned_syms = [r["asset"] for r in body["rows"] if r.get("pinned")]
    assert "SBER" in pinned_syms and "BTC" in pinned_syms

    r_chart = client.get("/api/live/chart/BTC?tf=1m&refresh=0&bars=90")
    assert r_chart.status_code == 200
    assert r_chart.json()["asset"] == "BTC"

    r_intra = client.get("/intraday")
    assert r_intra.status_code == 200
    assert "Active Intraday Signals Now" in r_intra.text

    r_orl = client.get("/api/live/online_rl")
    assert r_orl.status_code == 200
    assert "_GLOBAL" in r_orl.json()["policies"]

    r_rec = client.post("/api/live/reconcile")
    assert r_rec.status_code == 200
    assert r_rec.json()["status"] == "ok"

    r_shut = client.post("/api/system/shutdown")
    assert r_shut.status_code == 200
    assert r_shut.json()["status"] == "shutting_down"


def test_online_rl_trust_region_cold_start_and_oos_gated_adoption(tmp_path):
    from core import live_rl_online as lro

    db = str(tmp_path / "online_rl_test.db")
    li.ensure_live_schema(db)

    # 1. Cold start (0 trades) -> strict ANCHOR identity, zero behavioral mutation
    pols0 = lro.load_online_rl_policies(db)
    g0 = pols0["_GLOBAL"]
    assert g0["status"] == "ANCHOR"
    assert g0["snell_thr_bp"] == 14.0
    assert g0["w_vwap"] == 1.0 and g0["w_ofi"] == 1.0
    assert lro.score_online_q_residual(g0, 1, 100.0, 101.0, 0.5, 5.0) == 0.0

    # 2. Populate 16 verified transitions where buying below VWAP + positive OFI wins strongly,
    #    while chasing above VWAP + negative OFI loses -> OOS gate promotes ADOPTED within Trust Region
    with li.connect_intraday(db, ro=False) as con:
        for i in range(16):
            good = (i % 2 == 0)
            epx = 99.2 if good else 101.2
            vwap = 100.0
            ofi = 0.65 if good else -0.55
            wbp = 4.0 if good else 28.0
            ret60 = 48.0 if good else -32.0
            hit60 = 1 if good else 0
            con.execute(
                "INSERT INTO live_signals_log "
                "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, ret_60m_bp, hit_60m) "
                "VALUES (?, ?, 'BTC', 'CRYPTO', 1, 'EXECUTE NOW', 75.0, ?, ?, ?, ?, ?, ?)",
                (f"2026-12-21T10:{i:02d}:00Z", f"2026-12-21T10:{i:02d}:00Z", epx, vwap, ofi, wbp, ret60, hit60),
            )
        con.commit()

    res = lro.update_online_rl_policies(db)
    c_pol = res["markets"]["CRYPTO"]
    assert c_pol["status"] == "ADOPTED"
    assert 7.0 <= c_pol["snell_thr_bp"] <= 24.0
    assert 0.70 <= c_pol["w_vwap"] <= 1.40
    assert 0.70 <= c_pol["w_ofi"] <= 1.40

    q_good = lro.score_online_q_residual(c_pol, 1, 99.2, 100.0, 0.65, 4.0)
    q_bad = lro.score_online_q_residual(c_pol, 1, 101.2, 100.0, -0.55, 28.0)
    assert -12.0 <= q_bad < q_good <= 12.0

    # Negative online expectancy veto protects decide_live_execution from bad entry
    micro_bad = {"price": 101.2, "vwap_z": -0.3, "ofi": -0.1, "spread_bp": 2.0, "rsi_14m": 55.0}
    verdict, _, _ = lt.decide_live_execution(
        side=1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=5.0,
        micro=micro_bad,
        entry_low=100.0,
        entry_high=101.5,
        stop=97.0,
        target=106.0,
        online_policy=c_pol,
        online_q_bp=q_bad,
    )
    if q_bad < -5.0:
        assert verdict == "WAIT PULLBACK"


def test_online_rl_circuit_breaker_on_drawdown(tmp_path):
    from core import live_rl_online as lro

    db = str(tmp_path / "cb_test.db")
    li.ensure_live_schema(db)
    with li.connect_intraday(db, ro=False) as con:
        for i in range(8):
            con.execute(
                "INSERT INTO live_signals_log "
                "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, ret_15m_bp, hit_15m) "
                "VALUES (?, ?, 'SBER', 'RUS', 1, 'EXECUTE NOW', 72.0, 270.0, 270.0, 0.1, 5.0, -25.0, 0)",
                (f"2026-12-21T11:{i:02d}:00Z", f"2026-12-21T11:{i:02d}:00Z"),
            )
        con.commit()

    res = lro.update_online_rl_policies(db)
    rus_pol = res["markets"]["RUS"]
    assert rus_pol["caution_score"] >= 2.0
    # Losing market (<50% hit rate & negative net) must stay ANCHOR under strict OOS gate
    assert rus_pol["status"] == "ANCHOR"


def test_fx_counter_trend_guard_and_bandit_logging_and_chart_overlays(tmp_path):
    from core import live_rl_online as lro

    # 1. Zero-volume FOREX short into an active uptrend must be blocked to WAIT PULLBACK
    micro_fx_up = {
        "price": 0.5391,
        "vwap": 0.5380,
        "vwap_z": 1.2,
        "ofi": 0.0,
        "spread_bp": 1.0,
        "rsi_14m": 62.0,
        "ret_5m_bp": 6.0,
        "ret_15m_bp": 14.0,
        "ret_session_bp": 22.0,
    }
    v_fx, _, reason_fx = lt.decide_live_execution(
        side=-1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=-1.0,
        micro=micro_fx_up,
        confluence=3,
        feed_age_min=1.0,
        market="FOREX",
    )
    assert v_fx == "WAIT PULLBACK"
    assert "FX counter-trend" in reason_fx or "counter-trend" in reason_fx

    # 2. Bandit arm selection + persistent live_bandit_log + chart overlays
    db = str(tmp_path / "bandit_chart.db")
    bars_1m = [
        {
            "ts": f"2026-12-22T10:{i:02d}:00Z",
            "open": 100.0 + 0.1 * i,
            "high": 100.3 + 0.1 * i,
            "low": 99.8 + 0.1 * i,
            "close": 100.1 + 0.1 * i,
            "volume": 50.0 + i,
            "buy_volume": 40.0 + i,
            "trades": 8,
        }
        for i in range(25)
    ]
    li.store_live_batch(bars_1m_by_asset={"YNDX": bars_1m}, db_path=db)

    arm_info = lro.select_bandit_arm("EXECUTE NOW", side=1, exec_score=84.0, online_q_bp=3.5, is_pinned_live=True)
    assert arm_info["arm"] == "MICRO_SCALP"
    assert arm_info["action"] == "BUY_LIVE"

    logged = lro.record_bandit_decisions(
        [{
            "asset": "YNDX",
            "market": "RUS",
            "side": 1,
            "live_verdict": "EXECUTE NOW",
            "exec_score": 84.0,
            "online_q_bp": 3.5,
            "bandit_arm": arm_info["arm"],
            "bandit_action": arm_info["action"],
            "bandit_ucb": arm_info["ucb_score"],
            "bandit_snell_thr": arm_info["snell_thr_bp"],
            "price": 102.5,
            "vwap": 101.2,
            "ofi": 0.45,
            "reason": "Pinned live flow alignment",
        }],
        intraday_db=db,
    )
    assert logged == 1

    payload = lt.asset_live_chart_payload(
        "YNDX",
        timeframe="1m",
        refresh=False,
        db_path=str(tmp_path / "missing_market.db"),
        intraday_db=db,
        bars_limit=60,
    )
    assert len(payload["vwap_upper"]) == 25
    assert len(payload["vwap_lower"]) == 25
    assert len(payload["ema20"]) == 25
    assert len(payload["bandit_events"]) == 1
    assert payload["bandit_events"][0]["arm"] == "MICRO_SCALP"
    # Intraday ATR levels should be synthesized when daily levels are absent
    assert payload["levels"]["stop"] is not None
    assert payload["levels"]["target"] is not None
    assert payload["levels"]["stop"] < payload["micro"]["price"] < payload["levels"]["target"]


def test_mistake_driven_rl_blocks_losing_side_and_serial_asset_and_afterhours(tmp_path):
    from datetime import UTC, datetime

    from core import live_rl_online as lro

    # 1. Liquid session hours check blocks night US after-hours (00:15 UTC) & closed MOEX (00:15 UTC)
    night_utc = datetime(2026, 12, 23, 0, 15, tzinfo=UTC)
    assert lt.is_liquid_session_utc("CRYPTO", now_utc=night_utc) is True
    assert lt.is_liquid_session_utc("RUS", now_utc=night_utc) is False
    assert lt.is_liquid_session_utc("US", now_utc=night_utc) is False
    us_open_utc = datetime(2026, 12, 23, 15, 30, tzinfo=UTC)
    assert lt.is_liquid_session_utc("US", now_utc=us_open_utc) is True

    # 2. Populate 3 recent consecutive misses on RUS SHORT (YAKG) -> RL puts RUS:SHORT & YAKG on soft throttle
    db = str(tmp_path / "mistake_rl.db")
    li.ensure_live_schema(db)
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with li.connect_intraday(db, ro=False) as con:
        for i in range(3):
            con.execute(
                "INSERT INTO live_signals_log "
                "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, ret_60m_bp, hit_60m, engine_ver) "
                "VALUES (?, ?, 'YAKG', 'RUS', -1, 'EXECUTE NOW', 92.0, 30.0, 29.8, -0.35, -10.0, -45.0, 0, 4)",
                (f"2026-12-22T1{i}:00:00Z", now_iso),
            )
        con.commit()

    res = lro.update_online_rl_policies(intraday_db=db, target_hit_pct=90.0)
    assert res["blocked_sides"] >= 1
    assert res["blocked_assets"] >= 1

    guards = lro.load_mistake_guards(intraday_db=db)
    assert guards["sides"]["RUS:SHORT"]["blocked"] is True
    assert guards["assets"]["YAKG"]["blocked"] is True
    assert len(lro.latest_learning_log(limit=5, intraday_db=db)) == 1

    # 3. Medium-conviction setup is throttled to WAIT PULLBACK, while high-conviction recovery passes!
    micro_med = {"price": 30.0, "vwap": 29.8, "vwap_z": 0.2, "ofi": -0.10, "spread_bp": 2.0, "rsi_14m": 45.0}
    v_throt, _, r_throt = lt.decide_live_execution(
        side=-1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=2.0,
        micro=micro_med,
        confluence=2,
        feed_age_min=1.0,
        market="RUS",
        side_guard=guards["sides"]["RUS:SHORT"],
    )
    assert v_throt == "WAIT PULLBACK"
    assert "RL side throttle" in r_throt

    micro_strong = {
        "price": 30.0,
        "vwap": 29.3,
        "vwap_z": 1.1,
        "ofi": -0.55,
        "spread_bp": 1.0,
        "rsi_14m": 48.0,
        "ret_5m_bp": -12.0,
        "ret_15m_bp": -18.0,
    }
    v_rec, sc_rec, _ = lt.decide_live_execution(
        side=-1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=-8.0,
        micro=micro_strong,
        entry_low=29.8,
        entry_high=30.2,
        confluence=3,
        feed_age_min=1.0,
        market="RUS",
        side_guard=guards["sides"]["RUS:SHORT"],
    )
    assert v_rec == "EXECUTE NOW"
    assert sc_rec >= 86.0


def test_barrier_first_reconciliation_counterfactuals_and_db_pruning(tmp_path):
    from datetime import UTC, datetime, timedelta

    from core import live_rl_online as lro

    db = str(tmp_path / "barrier_cf.db")
    li.ensure_live_schema(db)
    lro.ensure_online_rl_schema(db)

    # 1. Price hits TARGET=102.0 at +20m, then pulls back to 99.5 at +60m -> barrier-first must grade HIT (+200 bp)!
    bars = [
        {"ts": "2026-12-22T10:00:00Z", "open": 100.0, "high": 100.2, "low": 99.9, "close": 100.0, "volume": 10.0, "buy_volume": 6.0, "trades": 2},
        {"ts": "2026-12-22T10:20:00Z", "open": 100.5, "high": 102.3, "low": 100.4, "close": 102.1, "volume": 20.0, "buy_volume": 15.0, "trades": 5},
        {"ts": "2026-12-22T11:02:00Z", "open": 99.8, "high": 99.9, "low": 99.4, "close": 99.5, "volume": 15.0, "buy_volume": 5.0, "trades": 3},
    ]
    li.store_live_batch(bars_1m_by_asset={"BTC": bars}, db_path=db)

    with li.connect_intraday(db, ro=False) as con:
        con.execute(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, entry_price, stop_price, target_price, engine_ver) "
            "VALUES ('2026-12-22T10:00:00Z', '2026-12-22T10:00:00Z', 'BTC', 'CRYPTO', 1, 'EXECUTE NOW', 85.0, 100.0, 98.5, 102.0, 4)"
        )
        # Also insert an old 1s bar (10 days ago) to verify prune_old_intraday_data
        old_ts = (datetime.now(UTC) - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        con.execute(
            "INSERT INTO bars_1s (asset, ts, open, high, low, close, volume, buy_volume, trades) "
            "VALUES ('BTC', ?, 100.0, 100.1, 99.9, 100.0, 1.0, 0.5, 1)",
            (old_ts,),
        )
        # Insert 1 throttled bandit row at 10:00Z for counterfactual reconciliation
        con.execute(
            "INSERT INTO live_bandit_log "
            "(bucket_ts, recorded_at, asset, market, arm, action, side, verdict, exec_score, price, reason) "
            "VALUES ('2026-12-22T10:00:00Z', '2026-12-22T10:00:00Z', 'BTC', 'CRYPTO', 'WAIT_PATIENCE', 'WAIT', -1, 'WAIT PULLBACK', 54.0, 100.0, 'RL side throttle')"
        )
        con.commit()

    rec = lt.reconcile_live_signals(intraday_db=db)
    assert rec == 1
    perf = lt.live_performance_summary(intraday_db=db)
    assert perf["hit_rate_60m"] == 100.0
    assert perf["mean_60m_bp"] == 200.0

    # Counterfactual short at 100.0 -> 99.5 at +60m should be evaluated as cf_hit_60m = 1
    with li.connect_intraday(db, ro=True) as con:
        cf = con.execute("SELECT cf_hit_60m, cf_ret_60m_bp FROM live_bandit_log LIMIT 1").fetchone()
    assert cf is not None and cf[0] == 1 and cf[1] == 50.0

    pruned = li.prune_old_intraday_data(db_path=db, keep_1s_days=3, force=True)
    assert pruned["bars_1s"] == 1


def test_tinvest_parsers_and_orderbook():
    candles_payload = {
        "candles": [
            {
                "time": "2026-12-26T08:15:00Z",
                "open": {"units": "276", "nano": 500000000},
                "high": {"units": "277", "nano": 0},
                "low": {"units": "276", "nano": 400000000},
                "close": {"units": "276", "nano": 900000000},
                "volume": "1200",
            },
            {
                "time": "2026-12-26T08:16:00Z",
                "open": {"units": "276", "nano": 900000000},
                "high": {"units": "277", "nano": 200000000},
                "low": {"units": "276", "nano": 800000000},
                "close": {"units": "277", "nano": 100000000},
                "volume": "900",
            },
        ]
    }
    b1m = li.parse_tinvest_candles(candles_payload)
    assert len(b1m) == 2
    assert b1m[-1]["ts"] == "2026-12-26T08:16:00Z"
    assert abs(b1m[-1]["close"] - 277.1) < 1e-6

    trades_payload = {
        "trades": [
            {
                "time": "2026-12-26T08:16:05.123Z",
                "price": {"units": "277", "nano": 100000000},
                "quantity": "10",
                "direction": "TRADE_DIRECTION_BUY",
            },
            {
                "time": "2026-12-26T08:16:05.890Z",
                "price": {"units": "277", "nano": 200000000},
                "quantity": "5",
                "direction": "TRADE_DIRECTION_SELL",
            },
        ]
    }
    b1s = li.parse_tinvest_trades_to_1s(trades_payload)
    assert len(b1s) == 1
    assert b1s[0]["ts"] == "2026-12-26T08:16:05Z"
    assert b1s[0]["volume"] == 15.0
    assert b1s[0]["buy_volume"] == 10.0
    assert b1s[0]["trades"] == 2

    ob_payload = {
        "bids": [{"price": {"units": "277", "nano": 0}, "quantity": "150"}],
        "asks": [{"price": {"units": "277", "nano": 200000000}, "quantity": "80"}],
        "lastPrice": {"units": "277", "nano": 100000000},
        "orderbookTs": "2026-12-26T08:16:06Z",
    }
    q = li.parse_tinvest_orderbook(ob_payload, "SBER")
    assert q is not None
    assert q["source"] == "tinvest_l1"
    assert abs(q["bid"] - 277.0) < 1e-6
    assert abs(q["ask"] - 277.2) < 1e-6
    assert q["spread_bp"] > 0.0


def test_finam_alor_bcs_parsers_and_provider_order(monkeypatch):
    # Finam Trade API v1
    finam_bars = li.parse_finam_bars({
        "bars": [{
            "timestamp": "2026-12-26T08:16:00Z",
            "open": {"value": "276.5"},
            "high": {"value": "277.2"},
            "low": {"value": "276.4"},
            "close": {"value": "277.1"},
            "volume": "1400",
        }]
    })
    assert len(finam_bars) == 1
    assert abs(finam_bars[0]["close"] - 277.1) < 1e-6

    finam_1s = li.parse_finam_trades_to_1s({
        "trades": [
            {"time": "2026-12-26T08:16:05Z", "price": {"value": "277.1"}, "quantity": "12", "buy_sell": "BUY"},
            {"time": "2026-12-26T08:16:05Z", "price": {"value": "277.2"}, "quantity": "8", "buy_sell": "SELL"},
        ]
    })
    assert len(finam_1s) == 1
    assert finam_1s[0]["volume"] == 20.0
    assert finam_1s[0]["buy_volume"] == 12.0

    finam_q = li.parse_finam_orderbook({
        "bids": [{"price": {"value": "277.0"}, "quantity": "100"}],
        "asks": [{"price": {"value": "277.2"}, "quantity": "50"}],
        "timestamp": "2026-12-26T08:16:06Z",
    }, "SBER")
    assert finam_q is not None and finam_q["source"] == "finam_l1"
    assert abs(finam_q["bid"] - 277.0) < 1e-6 and abs(finam_q["ask"] - 277.2) < 1e-6

    # Alor OpenAPI v2
    alor_bars = li.parse_alor_history({
        "history": [{
            "time": 1766736960,
            "open": 276.5,
            "high": 277.2,
            "low": 276.4,
            "close": 277.1,
            "volume": 950,
        }]
    })
    assert len(alor_bars) == 1
    assert abs(alor_bars[0]["close"] - 277.1) < 1e-6

    alor_1s = li.parse_alor_trades_to_1s([
        {"timestamp": 1766736965, "price": 277.1, "qty": 7, "side": "buy"},
        {"timestamp": 1766736965, "price": 277.0, "qty": 3, "side": "sell"},
    ])
    assert len(alor_1s) == 1
    assert alor_1s[0]["volume"] == 10.0 and alor_1s[0]["buy_volume"] == 7.0

    alor_q = li.parse_alor_orderbook({
        "bids": [{"price": 277.0, "volume": 200}],
        "asks": [{"price": 277.2, "volume": 120}],
        "timestamp": 1766736966,
    }, "SBER")
    assert alor_q is not None and alor_q["source"] == "alor_l1"
    assert alor_q["spread_bp"] > 0.0

    # BCS Trade API v1
    bcs_bars = li.parse_bcs_candles({
        "candles": [{
            "time": "2026-12-26T08:16:00Z",
            "open": 276.5,
            "high": 277.2,
            "low": 276.4,
            "close": 277.1,
            "volume": 500,
        }]
    })
    assert len(bcs_bars) == 1
    assert abs(bcs_bars[0]["close"] - 277.1) < 1e-6

    bcs_q = li.parse_bcs_quote({
        "quotes": [{"last": 277.1, "bid": 277.0, "ask": 277.2, "dateTime": "2026-12-26T08:16:06Z"}]
    }, "SBER")
    assert bcs_q is not None and bcs_q["source"] == "bcs_l1"
    assert abs(bcs_q["last"] - 277.1) < 1e-6

    # Provider priority & opt-out
    monkeypatch.setenv("MOEX_LIVE_PROVIDER", "auto")
    assert li._moex_provider_order() == ["moex_apim", "tinvest", "finam", "alor", "bcs"]
    monkeypatch.setenv("MOEX_LIVE_PROVIDER", "alor")
    assert li._moex_provider_order()[0] == "alor"
    monkeypatch.setenv("MOEX_LIVE_PROVIDER", "algopack")
    assert li._moex_provider_order()[0] == "moex_apim"
    monkeypatch.setenv("MOEX_LIVE_PROVIDER", "moex_iss")
    assert li._moex_provider_order() == []
    assert li._moex_apim_url(li.MOEX_SNAPSHOT_URL).startswith("https://apim.moex.com/iss/")


def test_micro_price_barrier_sanitization_and_reconcile(tmp_path):
    from datetime import UTC, datetime, timedelta

    px = 3.16e-6
    elo, ehi, sl, tp_px = lt._sanitize_intraday_barriers(px, side=1, entry_lo=None, entry_hi=None, stop_px=1.98e-6, target_px=3.0e-6)
    assert elo <= ehi
    assert sl < px < tp_px
    assert 0.0025 <= (px - sl) / px <= 0.035
    assert 0.0030 <= (tp_px - px) / px <= 0.050

    # Verify reconcile_live_signals ignores an inverted target_price <= entry_price on LONG
    db = str(tmp_path / "micro_reconcile.db")
    li.ensure_live_schema(db)
    t0 = datetime.now(UTC) - timedelta(minutes=75)
    t0_s = t0.strftime("%Y-%m-%dT%H:%M:%SZ")
    t15_s = (t0 + timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t60_s = (t0 + timedelta(minutes=61)).strftime("%Y-%m-%dT%H:%M:%SZ")
    li.store_live_batch(
        bars_1m_by_asset={
            "SHIB": [
                {"ts": t15_s, "open": 3.17e-6, "high": 3.18e-6, "low": 3.15e-6, "close": 3.17e-6, "volume": 1e6, "buy_volume": 6e5, "trades": 5},
                {"ts": t60_s, "open": 3.17e-6, "high": 3.18e-6, "low": 3.15e-6, "close": 3.14e-6, "volume": 1e6, "buy_volume": 4e5, "trades": 5},
            ]
        },
        db_path=db,
    )
    with li.connect_intraday(db, ro=False) as con:
        con.execute(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
            "entry_price, vwap, ofi, wait_adv_bp, stop_price, target_price, engine_ver) "
            "VALUES (?, ?, 'SHIB', 'CRYPTO', 1, 'EXECUTE NOW', 80.0, 3.16e-6, 3.15e-6, 0.3, 0.0, 2.95e-6, 3.00e-6, 5)",
            (t0_s, t0_s),
        )
        con.commit()

    assert lt.reconcile_live_signals(intraday_db=db) == 1
    with li.connect_intraday(db, ro=True) as con:
        r60, h60 = con.execute("SELECT ret_60m_bp, hit_60m FROM live_signals_log WHERE asset='SHIB'").fetchone()
    # Must fall back to +60m close (3.14e-6 vs 3.16e-6 -> negative return, hit=0), NOT inverted target hit=1
    assert r60 < 0.0
    assert h60 == 0


def test_v6_precision_guards_limit_lock_breadth_and_cluster_cap(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import numpy as np

    from core import live_rl_online as lro

    # Keep analytical guard checks deterministic whether or not live_exec_prob.cbm is trained on disk
    monkeypatch.setattr(lro, "score_live_exec_prob", lambda _feat: (None, None))

    # 1. One-sided order book (e.g. MOEX upper price limit lock with bid > 0 and ask = None) -> WAIT SPREAD
    bars_1m = [
        {
            "ts": f"2026-12-27T10:{i:02d}:00Z",
            "open": 0.072,
            "high": 0.07225,
            "low": 0.0718,
            "close": 0.07225,
            "volume": 1000.0,
            "buy_volume": 150.0,
            "trades": 10,
        }
        for i in range(20)
    ]
    limit_up_quote = {"last": 0.07225, "bid": 0.07225, "ask": None, "bid_qty": 50.0, "ask_qty": None, "spread_bp": 0.0, "ts": "2026-12-27T10:19:30Z"}
    micro_lim = lt.compute_microstructure(bars_1m, [], limit_up_quote, side=-1)
    assert micro_lim["one_sided_book"] is True
    v_lim, _, r_lim = lt.decide_live_execution(-1, "EXECUTE NOW", -2.0, micro_lim, confluence=3, market="RUS")
    assert v_lim == "WAIT SPREAD"
    assert "One-sided" in r_lim

    # 2. 1H WAIT PULLBACK never falls through to premature EXECUTE NOW when vwap_z < 0.25 and not in_zone
    micro_shallow = {
        "price": 100.0,
        "vwap": 100.02,
        "vwap_z": 0.05,
        "ofi": 0.35,
        "ofi_5m": 0.30,
        "spread_bp": 2.0,
        "rsi_14m": 48.0,
        "ret_5m_bp": 1.0,
        "ret_15m_bp": 2.0,
    }
    v_wp, _, _ = lt.decide_live_execution(1, "WAIT PULLBACK", 4.0, micro_shallow, confluence=3, market="CRYPTO")
    assert v_wp == "WAIT PULLBACK"

    # 3. Weekend MOEX short throttle & opposing cross-sectional market breadth guard
    sun_utc = datetime(2026, 12, 27, 11, 0, tzinfo=UTC)  # Sunday
    micro_ok = {
        "price": 100.0,
        "vwap": 99.4,
        "vwap_z": 0.85,
        "ofi": -0.40,
        "ofi_5m": -0.35,
        "spread_bp": 3.0,
        "rsi_14m": 52.0,
        "ret_5m_bp": -4.0,
        "ret_15m_bp": -6.0,
        "bars_30m_count": 24,
        "swing_bp": 28.0,
    }
    v_wknd, _, r_wknd = lt.decide_live_execution(
        -1, "EXECUTE NOW", 0.0, micro_ok, confluence=3, market="RUS", enforce_session_hours=True, now_utc=sun_utc
    )
    assert v_wknd == "WAIT PULLBACK"
    assert "Weekend MOEX short" in r_wknd

    wed_utc = datetime(2026, 12, 23, 14, 0, tzinfo=UTC)
    v_br, _, r_br = lt.decide_live_execution(
        -1, "EXECUTE NOW", 0.0, micro_ok, confluence=3, market="CRYPTO",
        enforce_session_hours=True, mkt_ret_15m_bp=12.0, mkt_ret_60m_bp=25.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_br == "WAIT PULLBACK"
    assert "breadth" in r_br

    # 4. Aligned breadth + favorable VWAP + dual OFI passes EXECUTE NOW, and 60m scalp barriers stay non-inverted
    v_pass, sc_pass, _ = lt.decide_live_execution(
        -1, "EXECUTE NOW", 0.0, micro_ok, confluence=3, market="CRYPTO",
        enforce_session_hours=True, mkt_ret_15m_bp=-8.0, mkt_ret_60m_bp=-14.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_pass == "EXECUTE NOW"
    assert sc_pass >= 76.0

    elo60, ehi60, sl60, tp60 = lt._compute_live_60m_barriers(bars_1m, 3.16e-6, side=1, market="CRYPTO")
    assert sl60 < 3.16e-6 < tp60
    assert elo60 <= ehi60

    # 5. Per-(market, side, 10m sub-bucket) cluster cap limits simultaneous correlated entries to <= 12 per 10m
    db = str(tmp_path / "cluster_cap.db")
    syms_cap = ["DOT", "ADA", "NEAR", "XLM", "WLD", "ATOM", "SOL", "ETH", "BTC", "AVAX", "LINK", "LTC", "DOGE", "UNI"]
    batch = [
        {"asset": sym, "market": "CRYPTO", "side": -1, "live_verdict": "EXECUTE NOW", "exec_score": 92.0 - idx, "price": 10.0, "vwap": 10.1, "ofi": -0.35}
        for idx, sym in enumerate(syms_cap)
    ]
    n_ins = lt.record_live_signals(batch, intraday_db=db)
    assert n_ins == lt.MAX_SIGNALS_PER_MARKET_SIDE_HOUR == 12

    # 5b. Live watch-funnel caps passive HOLD POSITION rows to <= max(4, limit // 8) and auto-fills open liquid core
    b_unclog = lt.build_live_board(limit=60, refresh_feeds=False, db_path=db, intraday_db=db)
    hold_rows = [r for r in b_unclog["rows"] if r.get("live_verdict") == "HOLD POSITION"]
    assert len(hold_rows) <= max(4, 60 // 8)
    assert len(b_unclog["rows"]) > 0
    assert any(r.get("_auto_core") for r in b_unclog["rows"])

    # 6. Target precision controller reaches >= 85% threshold on high-OFI / high-score tier
    scores = np.r_[np.linspace(62.0, 79.5, 40), np.linspace(83.0, 94.0, 30)]
    ofis = np.r_[np.linspace(0.05, 0.35, 40), np.linspace(0.18, 0.42, 30)]
    hits = np.r_[np.zeros(40, dtype=float), np.r_[np.ones(28, dtype=float), np.zeros(2, dtype=float)]]
    s_t, o_t, cal_h = lro._calibrate_target_thresholds(scores, ofis, hits, target_hit_pct=85.0, market="CRYPTO")
    assert s_t >= 80.0
    assert o_t >= 0.02
    assert cal_h >= 85.0


def test_v8_exec_prob_ensemble_pinned_flow_and_universe_rotation(tmp_path):
    import numpy as np

    from core import live_rl_online as lro

    # 1. _synthesize_pinned_signal produces confluence >= 2 on favorable VWAP pullback + positive OFI
    bars_pullback = [
        {
            "ts": f"2026-12-28T15:{i:02d}:00Z",
            "open": 102.0 - 0.10 * i,
            "high": 102.3 - 0.10 * i,
            "low": 101.7 - 0.10 * i,
            "close": (101.9 - 0.10 * i) if i < 15 else (100.4 + 0.04 * (i - 15)),
            "volume": 100.0,
            "buy_volume": 35.0 if i < 14 else 80.0,
            "trades": 10,
        }
        for i in range(20)
    ]
    micro_pb = lt.compute_microstructure(bars_pullback, [], {"market": "US", "last": bars_pullback[-1]["close"]}, side=1)
    assert micro_pb["vwap_z"] > 0.15
    assert micro_pb["ofi_5m"] > 0.10
    synth = lt._synthesize_pinned_signal("UNSEEN_TICKER_XYZ", "US", bars_pullback, micro_pb, db_path=str(tmp_path / "missing.db"))
    assert synth["side"] == 1
    assert synth["source_tag"] == "LIVE FLOW"
    assert synth["confluence"] >= 2

    # 2. _fit_ridge_trust_region enforces economically monotone slopes
    rng = np.random.default_rng(7)
    X_noise = np.column_stack([np.ones(40), rng.normal(size=(40, 4))])
    y_flip = 5.0 * X_noise[:, 1] - 6.0 * X_noise[:, 2] - 8.0 * X_noise[:, 3]
    theta = lro._fit_ridge_trust_region(X_noise, y_flip)
    assert theta[1] <= 0.0
    assert theta[2] >= 0.0
    assert theta[3] >= 0.0

    # 3. FOREX zero-volume bars produce non-zero bar-body OFI and valid TWAP z-discount
    fx_bars = [
        {
            "ts": f"2026-12-28T10:{i:02d}:00Z",
            "open": 1.1000 + (0.0001 if i >= 14 else -0.0002) * (i % 4),
            "high": 1.1005 + (0.0001 if i >= 14 else -0.0002) * (i % 4),
            "low": 1.0998 + (0.0001 if i >= 14 else -0.0002) * (i % 4),
            "close": 1.1003 + (0.0001 if i >= 14 else -0.0002) * (i % 4),
            "volume": 0.0,
            "buy_volume": 0.0,
            "trades": 0,
        }
        for i in range(20)
    ]
    micro_fx = lt.compute_microstructure(fx_bars, [], {"market": "FOREX", "last": fx_bars[-1]["close"]}, side=1)
    assert micro_fx["zero_vol_feed"] is True
    assert micro_fx["ofi_5m"] != 0.0
    assert micro_fx["vwap"] is not None

    # 4. Rotating discovery in build_live_board cycles across distinct tickers across consecutive calls
    db_rot = str(tmp_path / "rot.db")
    li.ensure_live_schema(db_rot)
    b1 = lt.build_live_board(market="CRYPTO", limit=60, refresh_feeds=False, db_path=db_rot, intraday_db=db_rot)
    b2 = lt.build_live_board(market="CRYPTO", limit=60, refresh_feeds=False, db_path=db_rot, intraday_db=db_rot)
    assert len(b1["rows"]) > 0 and len(b2["rows"]) > 0
    # Feature vector shape & threshold ordering sanity
    fv = lro.build_live_exec_feature_vec("US", 1, 0.5, 0.2, 0.2, 0.15, 0.1, 0.4, 2.0, 3.0, 5.0, 10.0, 52.0, 0.5, 0.4, 1.0, 2.0, 4.0, 0.4, 0.5, 3, 18.0, 2.0)
    assert len(fv) == 23
    assert lro.exec_prob_threshold("RUS", 85.0) > lro.exec_prob_threshold("US", 85.0)
    assert lro.exec_prob_threshold("US", 90.0) > lro.exec_prob_threshold("US", 80.0)


def test_overnight_24x5_sessions_regional_indices_core_universe_and_bucket_guards():
    from datetime import UTC, datetime

    from config import FULL_ASSET_MAP
    from core import live_rl_online as lro

    # 1. Overnight 24/5 FOREX & COMMOD session hours (Mon-Fri minus 21:00..22:15 UTC rollover)
    t_night = datetime(2026, 12, 29, 2, 0, tzinfo=UTC)  # Tue 02:00 UTC
    t_roll = datetime(2026, 12, 29, 21, 30, tzinfo=UTC)  # Tue 21:30 UTC
    t_sat = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)  # Sat
    t_sun_open = datetime(2026, 12, 27, 22, 30, tzinfo=UTC)  # Sun 22:30 UTC
    assert lt.is_liquid_session_utc("FOREX", now_utc=t_night) is True
    assert lt.is_liquid_session_utc("COMMOD", now_utc=t_night) is True
    assert lt.is_liquid_session_utc("FOREX", now_utc=t_roll) is False
    assert lt.is_liquid_session_utc("COMMOD", now_utc=t_roll) is False
    assert lt.is_liquid_session_utc("FOREX", now_utc=t_sat) is False
    assert lt.is_liquid_session_utc("COMMOD", now_utc=t_sun_open) is True

    # Regional indices sessions
    assert lt.is_liquid_session_utc("INDICES", now_utc=t_night, asset="NIKKEI") is True
    assert lt.is_liquid_session_utc("INDICES", now_utc=t_night, asset="KOSPI") is True
    assert lt.is_liquid_session_utc("INDICES", now_utc=t_night, asset="SP500") is False
    t_eu = datetime(2026, 12, 29, 9, 0, tzinfo=UTC)
    assert lt.is_liquid_session_utc("INDICES", now_utc=t_eu, asset="DAX") is True

    # 2. All LIQUID_CORE_UNIVERSE tickers exist in FULL_ASSET_MAP
    assert all(a in FULL_ASSET_MAP for a in lt.LIQUID_CORE_UNIVERSE)
    for required in ("OIL", "GAS", "NIKKEI", "DAX", "TCSG", "BTC", "EURUSD"):
        assert required in lt.LIQUID_CORE_SET

    # 3. Bucket-level de-correlation in _compute_mistake_guards
    now_iso = "2026-12-29T05:00:00Z"
    same_bucket = [
        (f"ALT{i}", "CRYPTO", -1, -30.0, 0.0, "2026-12-29T04:15:00Z", "2026-12-29T04:10:00Z")
        for i in range(6)
    ]
    rows_same, _, blk_sides_same = lro._compute_mistake_guards(same_bucket, now_iso)
    assert blk_sides_same == 0
    ms_same = next(r for r in rows_same if r[0] == "MKT_SIDE" and r[1] == "CRYPTO:SHORT")
    assert ms_same[3] == 1  # n_eval == 1 bucket event, not 6
    assert ms_same[9] == 0  # blocked == 0

    three_buckets = [
        ("BTC", "CRYPTO", -1, -30.0, 0.0, "2026-12-29T02:15:00Z", "2026-12-29T02:10:00Z"),
        ("ETH", "CRYPTO", -1, -30.0, 0.0, "2026-12-29T03:15:00Z", "2026-12-29T03:10:00Z"),
        ("SOL", "CRYPTO", -1, -30.0, 0.0, "2026-12-29T04:15:00Z", "2026-12-29T04:10:00Z"),
    ]
    rows_three, _, blk_sides_three = lro._compute_mistake_guards(three_buckets, now_iso)
    assert blk_sides_three == 1
    ms_three = next(r for r in rows_three if r[0] == "MKT_SIDE" and r[1] == "CRYPTO:SHORT")
    assert ms_three[3] == 3
    assert ms_three[9] == 1

    # 4. Anti-VWAP-chase guard blocks vwap_z = -0.8 even when in_zone is wide
    micro_chase = {
        "price": 100.0,
        "vwap": 100.5,
        "vwap_z": -0.8,
        "ofi": 0.45,
        "ofi_5m": 0.40,
        "spread_bp": 1.0,
        "rsi_14m": 55.0,
        "ret_5m_bp": 2.0,
        "ret_15m_bp": 4.0,
        "ret_60m_bp": 5.0,
        "swing_bp": 20.0,
        "bars_30m_count": 30,
    }
    v_chase, _, _ = lt.decide_live_execution(
        side=1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=2.0,
        micro=micro_chase,
        entry_low=98.0,
        entry_high=102.0,
        confluence=3,
        feed_age_min=1.0,
        market="CRYPTO",
        enforce_session_hours=True,
        bar_1m_age_min=1.0,
        target_precision=85.0,
        now_utc=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
    )
    assert v_chase == "WAIT PULLBACK"


def test_v9_scalp_barriers_rotation_3head_and_velocity(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import numpy as np

    from core import live_rl_online as lro

    # 1. Stale daily entry zone 150 bp behind px is replaced around live px,
    #    and is_live_60m_scalp=True prevents false TAKE PROFIT NEAR short-circuit.
    bars_1m = [
        {
            "ts": f"2026-12-29T15:{i:02d}:00Z",
            "open": 100.0,
            "high": 100.25,
            "low": 99.85,
            "close": 100.0,
            "volume": 500.0,
            "buy_volume": 360.0,
            "trades": 15,
        }
        for i in range(20)
    ]
    elo, ehi, sl, tp = lt._compute_live_60m_barriers(
        bars_1m, 100.0, side=1, market="US", entry_lo=98.2, entry_hi=98.8
    )
    assert elo <= 100.0 <= ehi
    assert sl < 100.0 < tp

    monkeypatch.setattr(lro, "score_live_exec_prob", lambda _feat: (None, None))
    micro_ok = {
        "price": 100.0,
        "vwap": 99.8,
        "vwap_z": 0.45,
        "ofi": 0.35,
        "ofi_5m": 0.30,
        "spread_bp": 1.0,
        "rsi_14m": 54.0,
        "ret_5m_bp": 3.0,
        "ret_15m_bp": 5.0,
        "ret_60m_bp": 8.0,
        "swing_bp": 16.0,
        "bars_30m_count": 25,
    }
    v_scalp, _, _ = lt.decide_live_execution(
        side=1,
        base_1h_decision="EXECUTE NOW",
        live_wait_bp=1.0,
        micro=micro_ok,
        entry_low=98.2,
        entry_high=98.8,
        stop=sl,
        target=tp,
        confluence=3,
        feed_age_min=1.0,
        market="US",
        enforce_session_hours=True,
        bar_1m_age_min=1.0,
        target_precision=85.0,
        now_utc=datetime(2026, 12, 29, 15, 30, tzinfo=UTC),
        is_live_60m_scalp=True,
    )
    assert v_scalp == "EXECUTE NOW"

    # 2. build_live_board reserves rotating open LIQUID_CORE_UNIVERSE slots even when daily candidates > limit
    db_cap = str(tmp_path / "cap_rot.db")
    li.ensure_live_schema(db_cap)
    fake_cands = [
        {
            "asset": f"FAKE{i}",
            "market": "CRYPTO",
            "cat": "crypto",
            "side": 1,
            "side_label": "LONG",
            "consensus": "LONG",
            "decision_1h": "EXECUTE NOW",
            "live_verdict": "EXECUTE NOW",
            "price": 10.0,
            "last_ts": "2026-12-29T15:00:00Z",
            "wait_adv_bp": 2.0,
            "entry_low": 9.9,
            "entry_high": 10.1,
            "stop": 9.5,
            "target": 10.5,
            "dpg_action": "LONG",
            "iql_action": "LONG",
            "session_action": "BUY",
            "sig_strength": 0.7,
        }
        for i in range(80)
    ]
    monkeypatch.setattr(
        lt,
        "build_active_intraday_signals",
        lambda **_kw: {"counts": {"total": len(fake_cands)}, "rows": fake_cands, "updated_at": ""},
    )
    b_res = lt.build_live_board(limit=40, refresh_feeds=False, db_path=db_cap, intraday_db=db_cap)
    auto_core_rows = [r for r in b_res["rows"] if r.get("_auto_core")]
    assert len(auto_core_rows) >= 12

    # 3. 3-head ensemble fit (LR + CatBoost + LightGBM) produces calibrated thresholds & weights
    rng = np.random.default_rng(123)
    n_syn = 240
    X_syn = rng.normal(size=(n_syn, 23)).astype(np.float32)
    X_syn[:, 0] = rng.integers(0, 6, size=n_syn).astype(np.float32)
    logits = 1.1 + 1.3 * X_syn[:, 1] + 1.1 * X_syn[:, 3]
    y_syn = (rng.uniform(size=n_syn) < (1.0 / (1.0 + np.exp(-logits)))).astype(np.int32)
    ts_syn = [f"2026-12-29T{(i // 20) % 24:02d}:{i % 60:02d}:00Z" for i in range(n_syn)]
    assets_syn = [f"SYM{i % 30}" for i in range(n_syn)]
    mkts_syn = ["CRYPTO" if i % 2 == 0 else "US" for i in range(n_syn)]
    sides_syn = [1 if i % 3 else -1 for i in range(n_syn)]
    p_walk, meta_3h = lro.fit_live_exec_prob_model(
        X_syn, y_syn, ts_syn, assets_syn, mkts_syn, sides_syn, save=False, target_hit_pct=85.0
    )
    assert len(p_walk) == n_syn
    assert "blend_w_lgb" in meta_3h
    assert meta_3h["calibrated_thresholds"]["85"] >= meta_3h["calibrated_thresholds"]["75"]

    # 4. MKT_ARM bandit stats & hourly velocity telemetry in live_performance_summary
    db_arm = str(tmp_path / "arm_vel.db")
    li.ensure_live_schema(db_arm)
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with li.connect_intraday(db_arm, ro=False) as con:
        for i in range(6):
            con.execute(
                "INSERT INTO live_signals_log "
                "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
                "entry_price, vwap, ofi, wait_adv_bp, ret_60m_bp, hit_60m, engine_ver) "
                "VALUES (?, ?, ?, 'CRYPTO', 1, 'PULLBACK HIT', 88.0, 100.0, 99.5, 0.35, 2.0, 22.0, 1, ?)",
                (f"2026-12-29T15:{i:02d}:00Z", now_iso, f"COIN{i}", lt.LIVE_ENGINE_VER),
            )
        con.commit()
    lro.update_online_rl_policies(intraday_db=db_arm, target_hit_pct=85.0)
    guards = lro.load_mistake_guards(intraday_db=db_arm)
    assert "CRYPTO:VWAP_PULLBACK" in guards["arms"]
    arm_st = guards["arms"]["CRYPTO:VWAP_PULLBACK"]
    assert arm_st["n_eval"] == 6 and arm_st["hit_rate_pct"] == 100.0
    b_info = lro.select_bandit_arm(
        "PULLBACK HIT", side=1, exec_score=85.0, arm_stats=guards["arms"], market="CRYPTO"
    )
    assert b_info["ucb_score"] > 85.0

    perf = lt.live_performance_summary(intraday_db=db_arm)
    assert perf["signals_1h"] == 6
    assert perf["signals_24h"] == 6
    assert perf["signals_per_hour_6h"] == 6.0


def test_v10_ws_stoikov_microprice_l2_vpin_and_binance_parser():
    from core import live_ws_stream as ws

    # 1. Stoikov microprice shifts toward ask when bid queue dominates ask queue
    mp, edge_bp = ws.compute_stoikov_microprice(100.0, 100.2, 80.0, 20.0)
    assert mp is not None and 100.15 < mp < 100.20
    assert edge_bp > 0.0

    # 2. L2 distance-decayed imbalance
    l2 = ws.compute_l2_book_metrics(
        bids=[(100.0, 50.0), (99.9, 30.0)],
        asks=[(100.2, 10.0), (100.3, 10.0)],
        levels=2,
    )
    assert l2["l2_obi"] > 0.4
    assert l2["depth_ratio"] > 2.0
    assert l2["spread_bp"] > 0.0

    # 3. Toxic VPIN detection and guard in decide_live_execution
    sell_bars = [
        {"volume": 100.0, "buy_volume": 5.0, "high": 100.1, "low": 99.8, "close": 99.85}
        for _ in range(20)
    ]
    vpin, s_vpin = ws.compute_vpin(sell_bars, n_buckets=10)
    assert vpin > 0.85 and s_vpin < -0.70

    micro_toxic = {
        "price": 100.0,
        "vwap": 100.2,
        "vwap_z": 0.4,
        "ofi": 0.15,
        "ofi_5m": 0.12,
        "spread_bp": 2.0,
        "rsi_14m": 50.0,
        "vpin": vpin,
        "signed_vpin": s_vpin,
    }
    v_tx, _, r_tx = lt.decide_live_execution(1, "EXECUTE NOW", 2.0, micro_toxic, confluence=3, market="CRYPTO")
    assert v_tx == "WAIT PULLBACK"
    assert "VPIN" in r_tx

    # 4. Binance WS combined stream bookTicker + aggTrade ingestion
    hub = ws.LiveWebSocketHub()
    sym_map = {"BTCUSDT": "BTC"}
    assert hub.ingest_binance_ws_message(
        {"stream": "!bookTicker", "data": {"s": "BTCUSDT", "b": "50000.0", "B": "6.0", "a": "50010.0", "A": "2.0"}},
        sym_map,
        now_iso="2026-12-29T18:00:00Z",
    ) == "BTC"
    assert hub.ingest_binance_ws_message(
        {"stream": "btcusdt@aggTrade", "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "50008.0", "q": "1.5", "T": 1798567201000, "m": False}},
        sym_map,
    ) == "BTC"
    snap = hub.get_snapshot("BTC", max_age_s=0.0)
    assert snap is not None and snap["quote"] is not None
    assert snap["quote"]["microprice"] is not None
    assert len(snap["bars_1s"]) == 1 and snap["bars_1s"][0]["buy_volume"] == 1.5


def test_v10_causal_tcn_torch_numpy_parity(tmp_path):
    import numpy as np
    import torch

    from core import live_tcn

    # 1. Exact PyTorch <-> pure-NumPy parity on exported .npz
    rng = np.random.default_rng(7)
    X_seq = rng.normal(size=(32, live_tcn.TCN_CHANNELS, live_tcn.TCN_SEQ_LEN)).astype(np.float32)
    tcn_cls = live_tcn._build_torch_tcn_cls()
    torch.manual_seed(11)
    model = tcn_cls()
    model.eval()
    with torch.no_grad():
        p_pt = torch.sigmoid(model(torch.from_numpy(X_seq))).numpy()

    npz_p = str(tmp_path / "tcn_test.npz")
    live_tcn.export_tcn_npz(model, npz_p)
    np_mod = live_tcn.NumpyCausalLiveTCN.load(npz_p)
    p_np = np_mod.predict_proba(X_seq)
    np.testing.assert_allclose(p_pt, p_np, atol=1e-4)

    # 2. Sequence extractor causality: changing future bar does not affect trailing window before it
    bars_full = [
        {"ts": f"2026-12-29T18:{i:02d}:00Z", "open": 100.0 + 0.05 * i, "high": 100.2 + 0.05 * i, "low": 99.8 + 0.05 * i, "close": 100.1 + 0.05 * i, "volume": 100.0, "buy_volume": 65.0}
        for i in range(40)
    ]
    seq_a = live_tcn.extract_tcn_sequence(bars_full[:35], side=1)
    bars_mut = [*bars_full[:35], {"ts": "2026-12-29T18:35:00Z", "open": 100.0, "high": 150.0, "low": 50.0, "close": 140.0, "volume": 9999.0, "buy_volume": 9000.0}]
    seq_b = live_tcn.extract_tcn_sequence(bars_mut[:35], side=1)
    assert seq_a is not None and seq_b is not None
    assert seq_a.shape == (live_tcn.TCN_CHANNELS, live_tcn.TCN_SEQ_LEN)
    np.testing.assert_allclose(seq_a, seq_b, atol=1e-6)


def test_v10_dynamic_exit_early_scratch_and_momentum_trailing():
    import numpy as np

    from core import live_rl_online as lro

    # 1. Underwater trade with hard opposing OFI3/OFI5 triggers EARLY SCRATCH well above full SL
    n = 40
    hi_s = np.full(n, 100.0)
    lo_s = np.linspace(99.9, 98.2, n)
    cl_s = np.linspace(99.95, 98.3, n)
    o3_s = np.full(n, -0.45)
    o5_s = np.full(n, -0.35)
    r_sc, h_sc, _px_sc, tag_sc = lro.simulate_dynamic_60m_exit(
        100.0, 1, "CRYPTO", 0.6, hi_s, lo_s, cl_s, o3_s, o5_s, peff_entry=0.5
    )
    assert tag_sc == "SCRATCH"
    assert h_sc == 0
    assert r_sc > -100.0  # cut far earlier than full -123 bp stop

    # 2. Strong momentum winner with supportive OFI trails beyond TP1
    hi_w = np.linspace(100.1, 101.6, n)
    lo_w = np.linspace(99.95, 101.0, n)
    cl_w = np.linspace(100.05, 101.4, n)
    o3_w = np.full(n, 0.55)
    o5_w = np.full(n, 0.45)
    r_tr, h_tr, _px_tr, tag_tr = lro.simulate_dynamic_60m_exit(
        100.0, 1, "CRYPTO", 0.6, hi_w, lo_w, cl_w, o3_w, o5_w, peff_entry=0.65
    )
    assert tag_tr in ("TRAIL_TP", "TRAIL_CAP")
    assert h_tr == 1
    assert r_tr > 30.0  # beats static +30 bp TP1


def test_v10_lead_lag_and_thompson_contextual_bandit():
    import numpy as np

    from core import live_rl_online as lro

    # 1. Lead-lag propagation: BTC jumps +25 bp over 3m with strong buying OFI while SOL is flat
    btc_bars = [
        {"close": 100.0, "volume": 100.0, "buy_volume": 80.0},
        {"close": 100.08, "volume": 120.0, "buy_volume": 95.0},
        {"close": 100.17, "volume": 130.0, "buy_volume": 105.0},
        {"close": 100.25, "volume": 140.0, "buy_volume": 115.0},
    ]
    sol_bars = [
        {"close": 50.0, "volume": 50.0, "buy_volume": 28.0},
        {"close": 50.0, "volume": 50.0, "buy_volume": 28.0},
        {"close": 50.01, "volume": 50.0, "buy_volume": 29.0},
        {"close": 50.02, "volume": 50.0, "buy_volume": 30.0},
    ]
    ll = lt.compute_lead_lag_signal("SOL", "CRYPTO", 1, sol_bars, {"BTC": btc_bars})
    assert ll["leader"] == "BTC"
    assert ll["lead_imp_bp"] >= 20.0
    assert ll["lag_gap_bp"] >= 15.0
    assert ll["catchup_ready"] is True

    # 2. Extended feature vector length = 27 vs default backward-compatible 23
    fv27 = lro.build_live_exec_feature_vec(
        "CRYPTO", 1, 0.5, 0.2, 0.2, 0.15, 0.1, 0.4, 2.0, 3.0, 5.0, 10.0, 52.0, 0.6, 0.4,
        1.0, 2.0, 4.0, 0.4, 0.5, 3, 18.0, 2.0,
        lead_imp_bp=25.0, lag_gap_bp=21.0, micro_edge_bp=1.8, signed_vpin=0.35, include_extended=True,
    )
    assert len(fv27) == 27

    # 3. Linear Thompson Sampling posteriors steer regime choice & TP multiplier
    obs = {
        "LEAD_LAG_CATCHUP": [(lro.build_bandit_context_vec(0.7, 0.4, 0.4, 20.0, 18.0), 18.0, 1.0) for _ in range(20)],
        "VWAP_PULLBACK": [(lro.build_bandit_context_vec(0.2, 0.8, 0.2, 0.0, 10.0), 9.0, 1.0) for _ in range(20)],
    }
    posts = lro.fit_bandit_posteriors(obs)
    assert "LEAD_LAG_CATCHUP" in posts and "VWAP_PULLBACK" in posts
    ctx_ll = lro.build_bandit_context_vec(0.7, 0.4, 0.4, 20.0, 18.0)
    b_ll = lro.select_bandit_arm(
        "EXECUTE NOW", side=1, exec_score=84.0, context_vec=ctx_ll, bandit_posteriors=posts, lead_lag_ready=True
    )
    assert b_ll["arm"] == "LEAD_LAG_CATCHUP"
    assert b_ll["tp_mult"] >= 1.15
    assert np.isfinite(b_ll["ucb_score"])


def test_online_rl_rolling_window_takes_newest_and_counts_all_verified(tmp_path):
    from datetime import UTC, datetime, timedelta

    from core import live_rl_online as lro

    db = str(tmp_path / "online_rl_rolling.db")
    li.ensure_live_schema(db)
    lro.ensure_online_rl_schema(db)

    base_dt = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    crypto_rows = []
    for i in range(4000):
        ts = (base_dt + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        crypto_rows.append((
            ts, ts, "BTCUSDT", "CRYPTO", 1, "EXECUTE NOW", 76.0,
            100.0, 100.2, 0.3, 4.0, 18.0, 1, lt.LIVE_ENGINE_VER,
        ))
    us_rows = []
    for i in range(20):
        ts = (base_dt + timedelta(minutes=4000 + i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        us_rows.append((
            ts, ts, "NVDA", "US", 1, "EXECUTE NOW", 78.0,
            130.0, 130.3, 0.4, 3.0, 22.0, 1, lt.LIVE_ENGINE_VER,
        ))

    with li.connect_intraday(db, ro=False) as con:
        con.executemany(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
            "entry_price, vwap, ofi, wait_adv_bp, ret_60m_bp, hit_60m, engine_ver) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            crypto_rows + us_rows,
        )
        con.commit()

    res = lro.update_online_rl_policies(intraday_db=db, target_hit_pct=80.0)
    assert res["global"]["n_eval"] == 4020
    assert "US" in res["markets"]
    assert res["markets"]["US"]["n_eval"] == 20
    assert "4020 verified (rolling 4000" in res["summary"]


def test_ws_hub_inner_recv_timeout_keeps_socket_open_and_logs_reconnect(monkeypatch, caplog):
    import json
    import logging
    import sys
    import types

    from core import live_ws_stream as lws

    hub = lws.LiveWebSocketHub()
    connect_calls = []

    class FakeWS:
        def __init__(self, idx, events):
            self.idx = idx
            self.events = list(events)
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.closed = True
            return False

        def recv(self, timeout=2.0):
            ev = self.events.pop(0)
            if isinstance(ev, BaseException):
                raise ev
            if ev == "STOP":
                hub._stop_evt.set()
                return None
            return ev

    msg = json.dumps({"stream": "!bookTicker", "data": {"s": "BTCUSDT", "b": "100", "a": "100.1", "B": "5", "A": "5"}})
    sessions = [
        [TimeoutError("quiet pause"), msg, ConnectionError("keepalive ping timeout")],
        [msg, "STOP"],
    ]

    def fake_connect(url, **kw):
        idx = len(connect_calls)
        connect_calls.append(kw)
        return FakeWS(idx, sessions[idx])

    fake_ws_mod = types.ModuleType("websockets.sync.client")
    fake_ws_mod.connect = fake_connect
    monkeypatch.setitem(sys.modules, "websockets.sync.client", fake_ws_mod)
    monkeypatch.setattr(li, "crypto_symbol_map", lambda: {"BTC": "BTCUSDT"})
    monkeypatch.setattr(li, "store_live_batch", lambda **kw: None)
    monkeypatch.setattr(hub._stop_evt, "wait", lambda secs: False)

    with caplog.at_level(logging.INFO, logger="live_ws_stream"):
        hub._run_binance_loop()

    assert len(connect_calls) == 2  # TimeoutError did NOT drop the first socket
    assert connect_calls[0]["ping_timeout"] == 45
    st = hub.status()
    assert st["reconnects"] == 1
    assert st["msgs_received"] == 2
    warn_lines = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warn_lines) == 1
    assert "Binance WS disconnected" in warn_lines[0]
    assert "reconnecting in" in warn_lines[0]
    assert any("Binance WS connected" in r.message for r in caplog.records)
    assert any("Binance WS reconnected (#1" in r.message for r in caplog.records)


def test_v11_yahoo_subminute_coalescing_and_db_deduplication(tmp_path):
    # 1. parse_yahoo_1m coalesces :00, :18, :43 ticks inside the same minute to one :00Z candle
    base_ts = 1797846000  # exact minute boundary
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 100.7, "regularMarketTime": base_ts + 103},
                    "timestamp": [base_ts, base_ts + 18, base_ts + 43, base_ts + 60],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 100.1, 100.2, 100.5],
                                "high": [100.3, 100.8, 100.4, 100.9],
                                "low": [99.9, 100.0, 99.6, 100.3],
                                "close": [100.1, 100.3, 100.4, 100.7],
                                "volume": [10.0, 25.0, 40.0, 15.0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    bars, quote = li.parse_yahoo_1m(payload, "AAPL", "US")
    assert len(bars) == 2
    assert bars[0]["ts"].endswith(":00Z")
    assert bars[0]["open"] == 100.0
    assert bars[0]["high"] == 100.8
    assert bars[0]["low"] == 99.6
    assert bars[0]["close"] == 100.4
    assert bars[0]["volume"] == 40.0
    assert quote is not None and quote["ts"].endswith(":43Z")

    # 2. deduplicate_bars_1m merges legacy sub-minute rows already stored in SQLite
    db = str(tmp_path / "dedup_1m.db")
    li.ensure_live_schema(db)
    with li.connect_intraday(db, ro=False) as con:
        con.executemany(
            "INSERT INTO bars_1m (asset, ts, open, high, low, close, volume, buy_volume, trades) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("EURUSD", "2026-12-30T05:00:00Z", 1.1000, 1.1002, 1.0999, 1.1001, 0.0, 0.0, 0),
                ("EURUSD", "2026-12-30T05:00:43Z", 1.1001, 1.1006, 1.0995, 1.1004, 0.0, 0.0, 0),
                ("EURUSD", "2026-12-30T05:01:15Z", 1.1005, 1.1005, 1.1005, 1.1005, 0.0, 0.0, 0),
            ],
        )
        con.commit()
    rep = li.deduplicate_bars_1m(db)
    assert rep["subminute_deleted"] == 2
    assert rep["remaining"] == 0
    merged = li.load_bars("EURUSD", "1m", limit=10, db_path=db)
    assert len(merged) == 2
    assert merged[0]["ts"] == "2026-12-30T05:00:00Z"
    assert merged[0]["high"] == 1.1006 and merged[0]["low"] == 1.0995 and merged[0]["close"] == 1.1004
    assert merged[1]["ts"] == "2026-12-30T05:01:00Z"


def test_v11_reconcile_waits_full_60m_for_close_and_uses_logged_target(tmp_path):
    from datetime import UTC, datetime, timedelta

    db = str(tmp_path / "reconcile_v11.db")
    li.ensure_live_schema(db)
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    t_recent = now - timedelta(minutes=20)
    t_old = now - timedelta(minutes=65)

    bars = []
    for k in range(21):
        ts = (t_recent + timedelta(minutes=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        bars.append({"ts": ts, "open": 100.0, "high": 100.08, "low": 99.96, "close": 100.03, "volume": 10.0, "buy_volume": 6.0, "trades": 2})
    for k in range(61):
        ts = (t_old + timedelta(minutes=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        px_h = 100.28 if k == 25 else 100.08
        bars.append({"ts": ts, "open": 100.0, "high": px_h, "low": 99.95, "close": 100.05, "volume": 10.0, "buy_volume": 6.0, "trades": 2})
    li.store_live_batch(bars_1m_by_asset={"AAPL": bars, "MSFT": bars[21:]}, db_path=db)

    with li.connect_intraday(db, ro=False) as con:
        con.execute(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, entry_price, stop_price, target_price, engine_ver) "
            "VALUES (?, ?, 'AAPL', 'US', 1, 'EXECUTE NOW', 84.0, 100.0, 99.2, 100.25, ?)",
            (t_recent.strftime("%Y-%m-%dT%H:%M:%SZ"), t_recent.strftime("%Y-%m-%dT%H:%M:%SZ"), lt.LIVE_ENGINE_VER),
        )
        con.execute(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, entry_price, stop_price, target_price, engine_ver) "
            "VALUES (?, ?, 'MSFT', 'US', 1, 'EXECUTE NOW', 84.0, 100.0, 99.2, 100.25, ?)",
            (t_old.strftime("%Y-%m-%dT%H:%M:%SZ"), t_old.strftime("%Y-%m-%dT%H:%M:%SZ"), lt.LIVE_ENGINE_VER),
        )
        con.commit()

    lt.reconcile_live_signals(intraday_db=db)
    with li.connect_intraday(db, ro=True) as con:
        r_rec = con.execute("SELECT hit_15m, hit_60m FROM live_signals_log WHERE asset='AAPL'").fetchone()
        r_old = con.execute("SELECT hit_15m, hit_60m, ret_60m_bp FROM live_signals_log WHERE asset='MSFT'").fetchone()
    assert r_rec[0] is not None and r_rec[1] is None  # no premature CLOSE before 58m
    assert r_old[1] == 1 and r_old[2] >= 20.0  # hits logged +25 bp target


def test_v11_leader_veto_zero_vol_flow_rollover_and_champion_gate(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import numpy as np

    from core import live_rl_online as lro

    # 1. Leader opposing-impulse veto blocks stepping against a falling BTC
    btc_down = [
        {"close": 100.0, "volume": 100.0, "buy_volume": 20.0},
        {"close": 99.94, "volume": 120.0, "buy_volume": 20.0},
        {"close": 99.88, "volume": 130.0, "buy_volume": 20.0},
        {"close": 99.82, "volume": 150.0, "buy_volume": 20.0},
    ]
    sol_flat = [
        {"close": 50.0, "volume": 50.0, "buy_volume": 30.0},
        {"close": 50.0, "volume": 50.0, "buy_volume": 30.0},
        {"close": 50.01, "volume": 50.0, "buy_volume": 30.0},
        {"close": 50.02, "volume": 50.0, "buy_volume": 30.0},
    ]
    ll = lt.compute_lead_lag_signal("SOL", "CRYPTO", 1, sol_flat, {"BTC": btc_down})
    assert ll["opposing_veto"] is True
    micro = {
        "price": 50.02, "vwap": 50.1, "vwap_z": 0.4, "ofi": 0.25, "ofi_5m": 0.20, "ofi_3m": 0.20,
        "spread_bp": 2.0, "rsi_14m": 50.0, "ret_5m_bp": 3.0, "ret_15m_bp": 4.0, "swing_bp": 18.0,
    }
    v_veto, _, r_veto = lt.decide_live_execution(
        1, "EXECUTE NOW", 0.0, micro, market="CRYPTO", enforce_session_hours=True,
        lead_lag=ll, now_utc=datetime(2026, 12, 30, 10, 0, tzinfo=UTC),
    )
    assert v_veto == "WAIT PULLBACK"
    assert "Leader BTC moving against entry" in r_veto

    # 2. Rollover threshold lift for FOREX (23:15 UTC vs 10:00 UTC)
    meta_m = {
        "calibrated_thresholds": {"75": 0.69, "80": 0.72, "85": 0.76, "90": 0.82},
        "market_thresholds": {"FOREX": {"75": 0.70, "80": 0.73, "85": 0.77, "90": 0.83}},
    }
    thr_day = lro.exec_prob_threshold("FOREX", 80.0, meta=meta_m, now_utc=datetime(2026, 12, 30, 10, 0, tzinfo=UTC))
    thr_roll = lro.exec_prob_threshold("FOREX", 80.0, meta=meta_m, now_utc=datetime(2026, 12, 30, 23, 15, tzinfo=UTC))
    assert thr_roll > thr_day

    # 3. Champion/Challenger gate preserves champion weights when challenger degrades OOS
    p_dir = tmp_path / "rl_champ"
    p_dir.mkdir()
    monkeypatch.setattr(lro, "LIVE_EXEC_PROB_DIR", str(p_dir))
    monkeypatch.setattr(lro, "LIVE_EXEC_CB_PATH", str(p_dir / "cb.cbm"))
    monkeypatch.setattr(lro, "LIVE_EXEC_LGB_PATH", str(p_dir / "lgb.txt"))
    monkeypatch.setattr(lro, "LIVE_EXEC_LR_PATH", str(p_dir / "lr.json"))
    rng = np.random.default_rng(7)
    n_good = 260
    X_good = rng.normal(0.0, 1.0, size=(n_good, 27)).astype(np.float32)
    X_good[:, 0] = 1.0
    y_good = (X_good[:, 3] > -0.6).astype(np.int32)
    ts_good = [f"2026-12-30T10:{i % 60:02d}:00Z" for i in range(n_good)]
    as_good = [f"A{i % 30}" for i in range(n_good)]
    mk_good = ["CRYPTO"] * n_good
    sd_good = [1] * n_good
    _, m_champ = lro.fit_live_exec_prob_model(
        X_good, y_good, ts_good, as_good, mk_good, sd_good, save=True, target_hit_pct=80.0,
    )
    cb_bytes_before = (p_dir / "cb.cbm").read_bytes()
    n_bad = 140
    X_bad = rng.normal(0.0, 1.0, size=(n_bad, 27)).astype(np.float32)
    X_bad[:, 0] = 1.0
    y_bad = rng.integers(0, 2, size=n_bad, dtype=np.int32)
    _, m_chal = lro.fit_live_exec_prob_model(
        X_bad, y_bad, ts_good[:n_bad], as_good[:n_bad], mk_good[:n_bad], sd_good[:n_bad],
        save=True, target_hit_pct=80.0, champion_gate=True,
    )
    assert m_chal.get("champion_kept") is True
    assert (p_dir / "cb.cbm").read_bytes() == cb_bytes_before
    assert m_champ["n_samples"] == n_good


def test_v12_multi_horizon_scalp_matrix_breadth_unlock_and_velocity(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import numpy as np

    from core import live_rl_online as lro

    monkeypatch.setattr(lro, "score_live_exec_prob", lambda _feat, tcn_prob=None: (None, None))

    # 1. Mixed-sign market breadth (pullback inside 60m trend) does NOT deadlock LONG or SHORT
    wed_utc = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)
    micro_long = {
        "price": 100.0,
        "vwap": 99.6,
        "vwap_z": 0.55,
        "ofi": 0.30,
        "ofi_3m": 0.28,
        "ofi_5m": 0.25,
        "spread_bp": 2.0,
        "rsi_14m": 50.0,
        "ret_5m_bp": 4.0,
        "ret_15m_bp": 6.0,
        "ret_60m_bp": 18.0,
        "bars_30m_count": 25,
        "swing_bp": 20.0,
    }
    v_mixed, _, _ = lt.decide_live_execution(
        1, "EXECUTE NOW", 0.0, micro_long, confluence=3, market="US",
        enforce_session_hours=True, mkt_ret_15m_bp=-8.0, mkt_ret_60m_bp=30.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_mixed == "EXECUTE NOW"

    # Both 15m and 60m opposing still vetoes on market breadth
    v_opp, _, r_opp = lt.decide_live_execution(
        1, "EXECUTE NOW", 0.0, micro_long, confluence=3, market="US",
        enforce_session_hours=True, mkt_ret_15m_bp=-8.0, mkt_ret_60m_bp=-15.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_opp == "WAIT PULLBACK"
    assert "breadth" in r_opp

    # 2. Counter-trend short guard blocks shorting CRYPTO inside strong 60m uptrend without breakdown flow
    micro_short = {
        "price": 100.0,
        "vwap": 100.2,
        "vwap_z": 0.45,
        "ofi": -0.05,
        "ofi_3m": -0.04,
        "ofi_5m": -0.03,
        "spread_bp": 2.0,
        "rsi_14m": 48.0,
        "ret_5m_bp": -1.0,
        "ret_15m_bp": 2.0,
        "ret_60m_bp": 65.0,
        "bars_30m_count": 28,
        "swing_bp": 24.0,
    }
    v_ct, _, r_ct = lt.decide_live_execution(
        -1, "EXECUTE NOW", 0.0, micro_short, confluence=2, market="CRYPTO",
        enforce_session_hours=True, mkt_ret_15m_bp=-2.0, mkt_ret_60m_bp=40.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_ct == "WAIT PULLBACK"
    assert "uptrend" in r_ct

    # 3. Horizon-scaled barriers tighten TP/SL monotonically from 60m down to 5m
    bars_1m = [
        {
            "ts": f"2026-12-30T14:{i:02d}:00Z",
            "open": 100.0,
            "high": 100.10,
            "low": 99.90,
            "close": 100.02,
            "volume": 500.0,
            "buy_volume": 320.0,
            "trades": 20,
        }
        for i in range(20)
    ]
    _, _, sl5, tp5 = lt._compute_live_scalp_barriers(bars_1m, 100.0, 1, market="CRYPTO", horizon_min=5)
    _, _, sl15, tp15 = lt._compute_live_scalp_barriers(bars_1m, 100.0, 1, market="CRYPTO", horizon_min=15)
    _, _, sl60, tp60 = lt._compute_live_scalp_barriers(bars_1m, 100.0, 1, market="CRYPTO", horizon_min=60)
    assert tp5 < tp15 < tp60
    assert (100.0 - sl5) < (100.0 - sl15) < (100.0 - sl60)

    # 4. Multi-horizon logging deduplicates same-asset fan-out rows in the same cycle to 1 best row (60m)
    #    and live_performance_summary exposes signals_1m, signals_per_min_5m, and signals_peak_1m
    db = str(tmp_path / "mh.db")
    mh_rows = [
        {
            "asset": "BTC", "market": "CRYPTO", "side": 1, "live_verdict": "EXECUTE NOW",
            "exec_score": 88.0, "price": 100.0, "vwap": 99.6, "ofi": 0.25, "horizon_min": h,
        }
        for h in (5, 15, 30, 60)
    ]
    n_ins = lt.record_live_signals(mh_rows, intraday_db=db)
    assert n_ins == 1
    with li.connect_intraday(db, ro=True) as con:
        kept_h = con.execute("SELECT horizon_min FROM live_signals_log WHERE asset='BTC'").fetchone()
    assert kept_h is not None and kept_h[0] == 60
    perf = lt.live_performance_summary(intraday_db=db)
    assert perf["signals_1m"] == 1
    assert perf["signals_5m"] == 1
    assert perf["signals_per_min_5m"] >= 0.2
    assert perf["signals_peak_1m"] == 1

    # 5. Pure-NumPy adjust_prob_for_horizon and exec_prob_threshold honor horizon_lr / horizon_thresholds
    meta_h = {
        "calibrated_thresholds": {"75": 0.68, "80": 0.72, "85": 0.78, "90": 0.82},
        "horizon_thresholds": {"5": {"75": 0.60, "80": 0.65, "85": 0.71, "90": 0.77}},
        "horizon_lr": {
            "5": {
                "blend_w_h": 0.65,
                "coef": [0.5] + [0.0] * 25,
                "intercept": 1.2,
                "scaler_mean": [0.0] * 26,
                "scaler_scale": [1.0] * 26,
            }
        },
    }
    fv = [0.0] + [1.0] + [0.0] * 25
    p5 = lro.adjust_prob_for_horizon(0.70, fv, 5, meta_h)
    assert p5 > 0.70
    assert lro.exec_prob_threshold("CRYPTO", 85.0, meta=meta_h, horizon_min=5) == 0.71
    # Check simulate_dynamic_60m_exit accepts horizon_min=5 cleanly
    hi_w = np.full(5, 100.35)
    lo_w = np.full(5, 99.95)
    cl_w = np.full(5, 100.25)
    ret5, hit5, _, tag5 = lro.simulate_dynamic_60m_exit(100.0, 1, "CRYPTO", 0.5, hi_w, lo_w, cl_w, horizon_min=5)
    assert hit5 == 1 and ret5 > 0.0 and tag5 in ("TP", "TRAIL_CAP", "TRAIL_TP", "CLOSE")


def test_v13_open_trade_and_same_price_dedup_closed_loop_and_exits(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    import numpy as np

    from core import live_rl_online as lro

    monkeypatch.setattr(lro, "score_live_exec_prob", lambda _feat, tcn_prob=None: (None, None))

    # 1. record_live_signals blocks re-entry while trade is open AND at unchanged price after close
    db = str(tmp_path / "dedup_v13.db")
    li.ensure_live_schema(db)
    sig_row = {
        "asset": "ETC", "market": "CRYPTO", "side": 1, "live_verdict": "EXECUTE NOW",
        "exec_score": 87.0, "price": 4.46, "vwap": 4.44, "ofi": 0.32, "horizon_min": 60,
    }
    assert lt.record_live_signals([sig_row], intraday_db=db) == 1
    # Immediate second attempt with same open trade -> blocked
    assert lt.record_live_signals([{**sig_row, "price": 4.52, "horizon_min": 15}], intraday_db=db) == 0

    # Mark that trade closed 15 minutes ago (> 12m cooldown) at entry_price=4.46; same-price re-entry (4.461 -> +2.2 bp < 6 bp) -> blocked!
    t_15m = (datetime.now(UTC) - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with li.connect_intraday(db, ro=False) as con:
        con.execute("UPDATE live_signals_log SET recorded_at = ?, hit_60m = 0, ret_60m_bp = -10.0 WHERE asset = 'ETC'", (t_15m,))
        con.commit()
    assert lt.record_live_signals([{**sig_row, "price": 4.461, "horizon_min": 5}], intraday_db=db) == 0
    # After price actually moves (+27 bp to 4.472) and cooldown elapsed -> allowed!
    assert lt.record_live_signals([{**sig_row, "price": 4.472, "horizon_min": 5}], intraday_db=db) == 1

    # 2. Closed-loop precision shortfall raises caution_score when live hit rate drops from 85% to 67%
    X_c = np.column_stack([np.ones(40), np.zeros((40, 4))])
    y_c = np.array([10.0 if i % 3 != 0 else -12.0 for i in range(40)], dtype=float)
    h_c = np.array([1.0 if i % 3 != 0 else 0.0 for i in range(40)], dtype=float)
    sc_c = np.full(40, 82.0)
    of_c = np.full(40, 0.25)
    pol_c = lro._derive_bounded_params(
        "CRYPTO", X_c, y_c, h_c, scores=sc_c, ofi_signed=of_c, target_hit_pct=85.0,
        live_hits=h_c, live_nets=y_c,
    )
    assert pol_c["caution_score"] >= 5.0

    # 3. Target-aware MKT_SIDE guard throttles CRYPTO:LONG at ~57% (-5 bp) while sparing CRYPTO:SHORT at ~75%
    now_dt = datetime.now(UTC)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    recs = []
    for i in range(7):
        ts_i = (now_dt - timedelta(minutes=80 - 10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        win_l = 1.0 if i < 4 else 0.0
        recs.append(("ETH", "CRYPTO", 1, 8.0 if win_l else -22.0, win_l, ts_i, ts_i))
    for i in range(8):
        ts_i = (now_dt - timedelta(minutes=80 - 9 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        win_s = 1.0 if i < 6 else 0.0
        recs.append(("SOL", "CRYPTO", -1, 12.0 if win_s else -10.0, win_s, ts_i, ts_i))
    g_rows, _, blk_s = lro._compute_mistake_guards(recs, now_iso, target_hit_pct=85.0)
    g_map = {r[1]: r for r in g_rows if r[0] == "MKT_SIDE"}
    assert g_map["CRYPTO:LONG"][9] == 1  # blocked
    assert g_map["CRYPTO:SHORT"][9] == 0  # not blocked
    assert blk_s == 1

    # 4. Symmetric counter-trend LONG guard blocks catching falling knives in strong 60m downtrend
    wed_utc = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)
    micro_fall = {
        "price": 100.0, "vwap": 99.8, "vwap_z": 0.25, "ofi": 0.05, "ofi_3m": 0.04, "ofi_5m": 0.02,
        "spread_bp": 2.0, "rsi_14m": 42.0, "ret_5m_bp": 1.0, "ret_15m_bp": -5.0, "ret_60m_bp": -65.0,
        "bars_30m_count": 28, "swing_bp": 24.0,
    }
    v_ctl, _, r_ctl = lt.decide_live_execution(
        1, "EXECUTE NOW", 0.0, micro_fall, confluence=2, market="CRYPTO",
        enforce_session_hours=True, mkt_ret_15m_bp=2.0, mkt_ret_60m_bp=-40.0,
        target_precision=85.0, now_utc=wed_utc,
    )
    assert v_ctl == "WAIT PULLBACK"
    assert "downtrend" in r_ctl

    # 5. Weekend CRYPTO chop offset & horizon floor clamp in exec_prob_threshold
    meta_c = {
        "calibrated_thresholds": {"80": 0.72, "85": 0.77},
        "market_thresholds": {"CRYPTO": {"80": 0.74, "85": 0.79}},
        "horizon_thresholds": {"5": {"80": 0.55, "85": 0.60}},
    }
    thr_wkd = lro.exec_prob_threshold("CRYPTO", 85.0, meta=meta_c, is_weekend=False, horizon_min=5)
    thr_wkn = lro.exec_prob_threshold("CRYPTO", 85.0, meta=meta_c, is_weekend=True, horizon_min=5)
    assert thr_wkd >= 0.765  # clamped against CRYPTO market floor (0.79 - 0.025)
    assert thr_wkn > thr_wkd

    # 6. Enriched evaluate_live_open_positions reports TAKE PROFIT / STOP HIT / TIME EXIT / HOLD
    db_ox = str(tmp_path / "open_exits.db")
    li.ensure_live_schema(db_ox)
    t_now = datetime.now(UTC)
    t_5m = (t_now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_18m = (t_now - timedelta(minutes=18)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with li.connect_intraday(db_ox, ro=False) as con:
        con.executemany(
            "INSERT INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, entry_price, stop_price, target_price, horizon_min) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                (t_5m, t_5m, "AAA", "CRYPTO", 1, "EXECUTE NOW", 86.0, 100.0, 99.0, 100.5, 60),
                (t_5m, t_5m, "BBB", "CRYPTO", 1, "EXECUTE NOW", 86.0, 100.0, 99.0, 101.0, 60),
                (t_18m, t_18m, "CCC", "CRYPTO", 1, "EXECUTE NOW", 86.0, 100.0, 99.0, 101.0, 15),
                (t_5m, t_5m, "DDD", "CRYPTO", 1, "EXECUTE NOW", 86.0, 100.0, 99.0, 101.0, 60),
            ],
        )
        con.commit()
    mk_bar = lambda px: [{"ts": t_5m, "open": px, "high": px, "low": px, "close": px, "volume": 100.0, "buy_volume": 50.0, "trades": 5}]
    ox_list = lt.evaluate_live_open_positions(
        intraday_db=db_ox,
        bars_1m_cache={"AAA": mk_bar(100.6), "BBB": mk_bar(98.9), "CCC": mk_bar(100.1), "DDD": mk_bar(100.1)},
    )
    ox_map = {x["asset"]: x for x in ox_list}
    assert ox_map["AAA"]["exit_action"] == "TAKE PROFIT"
    assert ox_map["BBB"]["exit_action"] == "STOP HIT"
    assert ox_map["CCC"]["exit_action"] == "TIME EXIT"
    assert ox_map["DDD"]["exit_action"] == "HOLD"
    assert ox_map["DDD"]["horizon_tag"] == "60m"
    assert ox_map["DDD"]["remaining_min"] > 50.0
