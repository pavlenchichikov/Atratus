"""Offline unit tests for futures, bonds, StatArb, options pricing/GEX, and WebUI routes."""

from __future__ import annotations

import math
import sqlite3

import numpy as np
from fastapi.testclient import TestClient

import config
from core import derivatives_engine as de
from core import live_ws_stream as lws
from core import options_engine as oe


def test_bsm_and_black76_put_call_parity_and_iv_roundtrip():
    S, K, T, r, q, sigma = 100.0, 105.0, 30.0 / 365.0, 0.05, 0.015, 0.38
    c = oe.bsm_price_and_greeks(S, K, T, r, sigma, kind="call", q=q, is_futures=False)
    p = oe.bsm_price_and_greeks(S, K, T, r, sigma, kind="put", q=q, is_futures=False)
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((c["price"] - p["price"]) - rhs) < 1e-6
    assert abs((c["delta"] - p["delta"]) - math.exp(-q * T)) < 1e-6
    assert abs(c["gamma"] - p["gamma"]) < 1e-6

    iv_c = oe.solve_implied_vol(c["price"], S, K, T, r=r, kind="call", q=q, is_futures=False)
    assert abs(iv_c - sigma) < 1e-3

    # Black-76 futures option parity: C - P = (F - K) * exp(-rT)
    F, Kf, rf, sig_f = 92000.0, 95000.0, 0.18, 0.24
    cf = oe.bsm_price_and_greeks(F, Kf, T, rf, sig_f, kind="call", is_futures=True)
    pf = oe.bsm_price_and_greeks(F, Kf, T, rf, sig_f, kind="put", is_futures=True)
    assert abs((cf["price"] - pf["price"]) - (F - Kf) * math.exp(-rf * T)) < 1e-4
    iv_f = oe.solve_implied_vol(cf["price"], F, Kf, T, r=rf, kind="call", is_futures=True)
    assert abs(iv_f - sig_f) < 1e-3


def test_option_chain_surface_gex_max_pain_and_strategies():
    spot = 100.0
    T = 21.0 / 365.0
    contracts = []
    for k in range(80, 125, 5):
        iv_c = 0.28 + 0.002 * max(0, k - spot)
        iv_p = 0.30 + 0.005 * max(0, spot - k)
        pc = oe.bsm_price_and_greeks(spot, k, T, 0.04, iv_c, "call")["price"]
        pp = oe.bsm_price_and_greeks(spot, k, T, 0.04, iv_p, "put")["price"]
        contracts.append({
            "symbol": f"T-{k}-C", "strike": float(k), "kind": "call",
            "bid": pc * 0.98, "ask": pc * 1.02, "mid": pc, "iv_pct": iv_c * 100.0,
            "oi": 5000 if k == 110 else 600, "volume": 100,
        })
        contracts.append({
            "symbol": f"T-{k}-P", "strike": float(k), "kind": "put",
            "bid": pp * 0.98, "ask": pp * 1.02, "mid": pp, "iv_pct": iv_p * 100.0,
            "oi": 6000 if k == 90 else 500, "volume": 100,
        })
    chain = {
        "venue": "TEST", "underlying": "SPY", "currency": "USD",
        "contract_mult": 100.0, "rate": 0.04, "is_futures": False,
        "spot": spot, "expiry": "2027-01-20", "dte": 21.0, "contracts": contracts,
    }
    surf = oe.compute_chain_surface_and_gex(chain, hv_20d=22.0, hv_60d=24.0)
    m = surf["metrics"]
    assert m["call_wall_strike"] == 110.0
    assert m["put_wall_strike"] == 90.0
    assert 90.0 <= m["max_pain_strike"] <= 110.0
    assert m["skew_25d_pct"] > 0.0  # higher put wing IV -> positive put skew
    assert m["iv_hv_ratio"] > 1.1

    for bias, expected_sub in (
        ("BULLISH", "Spread"),
        ("BEARISH", "Spread"),
        ("NEUTRAL", "Iron Condor"),
        ("VOL_BREAKOUT", "Straddle"),
    ):
        strats = oe.construct_option_strategies(surf, bias=bias)
        assert len(strats) >= 1
        assert any(expected_sub in s["name"] for s in strats)
        for s in strats:
            assert s["max_loss"] > 0.0
            assert 0.0 < s["pop_pct"] < 100.0
            if len(s["breakevens"]) == 2:
                assert s["breakevens"][0] < s["breakevens"][1]


def test_moex_forts_binance_perps_bonds_and_liquidation_parsers():
    forts_payload = {
        "securities": {
            "columns": [
                "SECID", "SHORTNAME", "ASSETCODE", "PREVSETTLEPRICE", "LASTTRADEDATE",
                "INITIALMARGIN", "LOTVOLUME", "STEPPRICE", "MINSTEP", "PREVOPENPOSITION",
            ],
            "data": [
                ["USDRUBF", "USDRUBF", "USDRUBF", 82.0, "2099-12-31", 10000.0, 1000.0, 1.0, 0.001, 500000],
                ["SIH7", "Si-3.27", "Si", 85000.0, "2027-03-18", 12000.0, 1000.0, 1.0, 1.0, 800000],
                ["SIM7", "Si-6.27", "Si", 87000.0, "2027-06-17", 12000.0, 1000.0, 1.0, 1.0, 100000],
            ],
        },
        "marketdata": {
            "columns": [
                "SECID", "LAST", "BID", "OFFER", "OPENPOSITION", "OICHANGE",
                "VALTODAY", "LASTCHANGEPRCNT", "SWAPRATE", "SETTLEPRICE",
            ],
            "data": [
                ["USDRUBF", 82.2, 82.19, 82.21, 520000, 1500, 5e9, 0.25, -0.02, 82.2],
                ["SIH7", 85200.0, 85190.0, 85210.0, 850000, 4000, 9e9, 0.30, 0.0, 85200.0],
                ["SIM7", 87100.0, 87050.0, 87150.0, 120000, 200, 1e9, 0.10, 0.0, 87100.0],
            ],
        },
    }
    res_f = de.parse_moex_forts_board(forts_payload, spot_prices={"USDRUB": 82.0}, today_date="2026-12-30")
    assert len(res_f["perpetuals"]) == 1
    assert res_f["perpetuals"][0]["secid"] == "USDRUBF"
    assert res_f["perpetuals"][0]["basis_bp"] > 20.0
    assert len(res_f["front_month"]) == 1
    assert res_f["front_month"][0]["secid"] == "SIH7"  # highest OI front-month selected

    perps = de.parse_binance_perps_board(
        [{"symbol": "BTCUSDT", "markPrice": "50100", "indexPrice": "50000", "lastFundingRate": "-0.00035"}],
        tickers_24h=[{"symbol": "BTCUSDT", "quoteVolume": "2500000000", "priceChangePercent": "2.4"}],
        sym_to_asset={"BTCUSDT": "BTC"},
    )
    assert len(perps) == 1
    assert perps[0]["regime"] == "SHORT SQUEEZE RISK"
    assert perps[0]["basis_bp"] == 20.0

    bonds_payload = {
        "securities": {
            "columns": ["SECID", "SHORTNAME", "MATDATE", "PREVPRICE", "ACCRUEDINT", "COUPONPERCENT", "YIELDATPREVWAPRICE"],
            "data": [
                ["SU26207RMFS9", "OFZ 26207", "2028-02-03", 88.5, 12.0, 8.15, 16.5],
                ["SU26238RMFS4", "OFZ 26238", "2041-05-15", 52.0, 8.5, 7.10, 15.2],
            ],
        },
        "marketdata": {
            "columns": ["SECID", "LAST", "WAPRICE", "EFFECTIVEYIELD", "DURATION", "VALTODAY"],
            "data": [
                ["SU26207RMFS9", 88.6, 88.6, 16.4, 550.0, 1e8],
                ["SU26238RMFS4", 52.1, 52.1, 15.1, 2920.0, 8e8],
            ],
        },
    }
    res_b = de.parse_moex_bonds_board(bonds_payload)
    assert len(res_b["bonds"]) == 2
    assert res_b["curve"]["curve_regime"] == "INVERTED"
    assert res_b["curve"]["slope_2s10s_bp"] < -100.0

    hub = lws.LiveWebSocketHub()
    evt = hub.ingest_binance_liquidation(
        {"data": {"o": {"s": "BTCUSDT", "S": "SELL", "ap": "50000", "q": "2.5", "T": 1798620000000}}},
        {"BTCUSDT": "BTC"},
    )
    assert evt is not None and evt["liquidated"] == "LONG" and evt["usd_notional"] == 125000.0
    liq = hub.recent_liquidations()
    assert liq["long_liq_5m_usd"] == 125000.0
    assert liq["bias"] == "LONG FLUSH"


def test_statarb_cointegrated_pair_signal(tmp_path):
    db = str(tmp_path / "statarb.db")
    rng = np.random.default_rng(11)
    n = 120
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    noise = rng.normal(0.0, 0.003, size=n)
    noise[-1] = 0.04  # +4% divergence spike on last day
    sber = base * np.exp(noise)
    sberp = base * 0.99
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE "sber" (Date TEXT, Close REAL)')
        con.execute('CREATE TABLE "sberp" (Date TEXT, Close REAL)')
        for i in range(n):
            d = f"2026-{(i // 28) + 7:02d}-{(i % 28) + 1:02d}"
            con.execute('INSERT INTO "sber" VALUES (?, ?)', (d, float(sber[i])))
            con.execute('INSERT INTO "sberp" VALUES (?, ?)', (d, float(sberp[i])))
        con.commit()
    rows = de.compute_statarb_spreads(db_path=db)
    pair = next(r for r in rows if r["pair"] == "SBER / SBERP")
    assert pair["z_score"] >= 2.0
    assert pair["signal"] == "SHORT SBER / LONG SBERP"


def test_moex_iss_board_routing_and_webapp_derivatives_routes(monkeypatch):
    assert config.moex_iss_board("USDRUBF") == ("futures", "forts", "RFUD")
    assert config.moex_iss_board("SU26238RMFS4") == ("stock", "bonds", "TQOB")
    assert config.moex_iss_board("RGBI") == ("stock", "index", "SNDX")
    assert config.moex_iss_board("SBER") == ("stock", "shares", "TQBR")

    import webapp

    monkeypatch.setattr(
        de,
        "get_derivatives_overview",
        lambda **kw: {"updated_at": "test", "forts": {"perpetuals": [], "front_month": []}, "binance_perps": [], "liquidations": {}, "bonds": {"bonds": [], "curve": {}}, "statarb": []},
    )
    monkeypatch.setattr(
        oe,
        "get_option_analytics",
        lambda **kw: {"underlying": kw["underlying"], "venue": "DERIBIT", "spot": 50000.0, "metrics": {}, "strategies": [], "rows": []},
    )
    client = TestClient(webapp.app)
    assert client.get("/derivatives").status_code == 200
    assert client.get("/options").status_code == 200
    assert client.get("/api/derivatives/overview").json()["updated_at"] == "test"
    assert client.get("/api/options/chain/BTC?dte=21").json()["underlying"] == "BTC"


def test_derivatives_fact_reconciliation_options_and_statarb(tmp_path, monkeypatch):
    from core import derivatives_reconcile as dr
    from core import track_record

    db = str(tmp_path / "deriv_rec.db")
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE "spy" (Date TEXT, Close REAL)')
        con.execute('INSERT INTO "spy" VALUES ("2027-01-10", 100.0)')
        con.execute('INSERT INTO "spy" VALUES ("2027-01-20", 108.0)')
        con.execute('CREATE TABLE "sber" (Date TEXT, Close REAL)')
        con.execute('CREATE TABLE "sberp" (Date TEXT, Close REAL)')
        con.execute('INSERT INTO "sber" VALUES ("2027-01-10", 300.0)')
        con.execute('INSERT INTO "sberp" VALUES ("2027-01-10", 290.0)')
        con.commit()

    # 1. Option strategy logging (dedup) + expiry settlement
    analytics = {
        "underlying": "SPY",
        "venue": "YAHOO",
        "expiry": "2027-01-20",
        "dte": 10.0,
        "spot": 100.0,
        "active_bias": "BULLISH",
        "strategies": [
            {
                "name": "Bull Call Spread",
                "price_type": "DEBIT",
                "net_premium": 2.0,
                "max_profit": 3.0,
                "max_loss": 2.0,
                "pop_pct": 58.0,
                "legs": [
                    {"action": "BUY", "qty": 1, "kind": "CALL", "strike": 100.0},
                    {"action": "SELL", "qty": 1, "kind": "CALL", "strike": 105.0},
                ],
            }
        ],
    }
    assert dr.log_option_strategies(analytics, db_path=db) == 1
    assert dr.log_option_strategies(analytics, db_path=db) == 0  # deduplicated

    # Before expiry -> OPEN with live MTM
    res_open = dr.reconcile_option_strategies(
        db_path=db, spot_overrides={"SPY": 104.0}, today_override="2027-01-15"
    )
    assert res_open["updated"] == 1 and res_open["settled"] == 0

    # At expiry (SPY=108 >= 105) -> max payoff 5 - 2 debit = +3 (+150% ROI, HIT)
    res_exp = dr.reconcile_option_strategies(db_path=db, today_override="2027-01-20")
    assert res_exp["settled"] == 1

    # 2. StatArb pair logging + mean-reversion close
    spreads_open = [
        {
            "kind": "PAIR",
            "pair": "SBER / SBERP",
            "label": "MOEX Pref/Ord",
            "beta": 1.0,
            "z_score": 2.4,
            "spread_bp": 220.0,
            "half_life_d": 8.0,
            "signal": "SHORT SBER / LONG SBERP",
            "spot_a": 300.0,
            "spot_b": 290.0,
        }
    ]
    assert dr.log_statarb_signals(spreads_open, db_path=db) == 1
    assert dr.log_statarb_signals(spreads_open, db_path=db) == 0  # max 1 open per pair

    spreads_reverted = [
        {
            "pair": "SBER / SBERP",
            "z_score": 0.2,
            "spot_a": 294.0,  # -2% on short leg
            "spot_b": 295.8,  # +2% on long leg -> profitable reversion
        }
    ]
    res_sa = dr.reconcile_statarb_signals(
        db_path=db, current_spreads=spreads_reverted, today_override="2027-01-15"
    )
    assert res_sa["closed"] == 1

    summary = dr.get_derivatives_reconcile_summary(db_path=db)
    assert summary["options"]["closed"] == 1
    assert summary["options"]["hits"] == 1
    assert summary["options"]["win_rate_pct"] == 100.0
    assert summary["options"]["mean_roi_pct"] == 150.0
    assert summary["statarb"]["closed"] == 1
    assert summary["statarb"]["hits"] == 1
    assert summary["statarb"]["mean_pnl_bp"] > 100.0
    assert summary["combined"]["win_rate_pct"] == 100.0

    # 3. WebUI API GET / POST
    import webapp

    monkeypatch.setattr(track_record, "DB_PATH", db)
    monkeypatch.setattr(de, "compute_statarb_spreads", lambda **kw: [])
    client = TestClient(webapp.app)
    r_get = client.get("/api/derivatives/reconcile")
    assert r_get.status_code == 200
    assert r_get.json()["combined"]["closed"] == 2
    r_post = client.post("/api/derivatives/reconcile")
    assert r_post.status_code == 200
    assert "last_run" in r_post.json()
