"""Unit tests for FRED credit/liquidity, Deribit DVOL, Binance L/S, and MacroContextStore."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

import crypto_perp_fetch as cpf
import macro_stress_fetch as msf
from core.macro_context import CONTEXT_NAMES, MacroContextStore


def _seed_macro_and_perp(db_path: str) -> None:
    dates = pd.bdate_range("2026-01-01", periods=80)
    rows = []
    for i, ts in enumerate(dates):
        d = ts.strftime("%Y-%m-%d")
        rows.extend([
            (d, "VIX9D", 14.0 + 0.05 * i),
            (d, "VIX", 15.0 + 0.04 * i),
            (d, "VIX3M", 17.5 + 0.02 * i),
            (d, "VVIX", 90.0 + (i % 7)),
            (d, "HYG", 78.0 - 0.01 * i),
            (d, "IEF", 95.0 + 0.01 * i),
            (d, "TNX", 4.5 + 0.002 * i),
            (d, "IRX", 4.2),
            (d, "CRYPTO_FNG", 55.0 - 0.2 * i),
            (d, "STABLECOIN_MCAP", 200e9 * (1.0 + 0.001 * i)),
            (d, "FRED_HY_OAS", 3.2 + 0.01 * i),
            (d, "FRED_T10Y2Y", 0.25 + 0.002 * i),
            (d, "FRED_WALCL", 6800000.0 + 1000.0 * i),
            (d, "FRED_TGA", 800000.0),
            (d, "FRED_RRP", 50.0),
            (d, "DERIBIT_DVOL_BTC", 48.0 + 0.3 * i),
            (d, "DERIBIT_DVOL_ETH", 58.0 + 0.3 * i),
        ])

    perp_rows = []
    for i, ts in enumerate(dates):
        d = ts.strftime("%Y-%m-%d")
        perp_rows.append((
            d,
            "BTC",
            0.0001 + 0.000005 * i,
            0.0003 + 0.000015 * i,
            100000.0 + 200.0 * i,
            5e9,
            1.05,
            1.60 + 0.005 * i,
            1.25,
        ))

    with closing(sqlite3.connect(db_path)) as con:
        con.execute(msf.DDL)
        con.executemany(
            f"INSERT OR REPLACE INTO {msf.TABLE} (date, series, close) VALUES (?, ?, ?)",
            rows,
        )
        con.execute(cpf.DDL)
        con.executemany(
            f"INSERT OR REPLACE INTO {cpf.TABLE} "
            "(date, asset, funding_rate, funding_8h_sum, open_interest, oi_value_usd, "
            "taker_buy_ratio, top_ls_ratio, global_ls_ratio) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            perp_rows,
        )
        con.commit()


def test_macro_stress_fred_and_deribit_features(tmp_path):
    db = str(tmp_path / "m.db")
    _seed_macro_and_perp(db)

    df = msf.macro_stress_frame(db)
    assert not df.empty
    for col in ("fred_hy_oas_z60", "fred_t10y2y_d20", "fred_net_liq", "fred_net_liq_r20", "deribit_dvol_btc_z20"):
        assert col in df.columns
        assert pd.notna(df[col].iloc[-1]), col

    snap = msf.latest_macro_stress(db)
    assert snap["available"] is True
    assert snap["fred_hy_oas"] is not None
    assert snap["fred_t10y2y"] is not None
    assert snap["fred_net_liq_b"] is not None and snap["fred_net_liq_b"] > 5000.0
    assert snap["deribit_dvol_btc"] is not None and snap["deribit_dvol_btc"] > 40.0


def test_crypto_symbols_and_ls_divergence(tmp_path):
    syms = cpf.crypto_symbols()
    assert syms["GRT"] == "GRTUSDT"
    assert syms["IMX"] == "IMXUSDT"
    assert syms["STX"] == "STXUSDT"
    assert syms["JUP"] == "JUPUSDT"
    assert syms["INJ"] == "INJUSDT"

    db = str(tmp_path / "p.db")
    _seed_macro_and_perp(db)
    snap = cpf.latest_crypto_perp(db)
    assert "BTC" in snap
    btc = snap["BTC"]
    assert btc["top_ls_ratio"] is not None and btc["global_ls_ratio"] is not None
    assert btc["smart_retail_ls_div"] == round(btc["top_ls_ratio"] - btc["global_ls_ratio"], 3)


def test_macro_context_store_incorporates_fred_dvol_and_ls(tmp_path):
    db = str(tmp_path / "ctx.db")
    _seed_macro_and_perp(db)
    dates = pd.bdate_range("2026-03-01", periods=30)

    store = MacroContextStore(db)
    for asset, market in (("SP500", "US"), ("BTC", "CRYPTO")):
        feats = store.features_for_dates(asset, market, dates)
        assert tuple(feats.keys()) == CONTEXT_NAMES
        for k, arr in feats.items():
            assert len(arr) == len(dates)
            assert np.all(np.isfinite(arr))
            if k == "event_risk_f":
                assert np.all((arr >= 0.0) & (arr <= 1.0))
            else:
                assert np.all((arr >= -1.0) & (arr <= 1.0))


def test_macro_context_low_ram_lookback_and_dashboard_lru_eviction(tmp_path):
    from core import dashboard

    db = str(tmp_path / "ctx_lowram.db")
    _seed_macro_and_perp(db)
    dates = pd.bdate_range("2026-03-01", periods=10)

    # Full-store vs bounded lookback window produce identical shapes and finite bounded signals
    df_since = msf.macro_stress_frame(db, since_date="2026-01-01")
    assert not df_since.empty
    assert str(df_since.index.min().date()) >= "2026-01-01"

    store_lr = MacroContextStore(db, lookback_days=160)
    feats = store_lr.features_for_dates("BTC", "CRYPTO", dates)
    assert tuple(feats.keys()) == CONTEXT_NAMES
    for arr in feats.values():
        assert len(arr) == len(dates)
        assert np.all(np.isfinite(arr))
    assert len(store_lr._macro) <= 30

    # Low-RAM LRU eviction keeps pinned Tier-1 entries while trimming older non-pinned keys
    saved_cache = dict(dashboard._CACHE)
    try:
        dashboard._CACHE.clear()
        dashboard._CACHE[("latest_signals", (), (), None)] = (1.0, "pinned")
        for i in range(35):
            dashboard._CACHE[("correlation_heatmap", (i,), (), None)] = (float(10 + i), i)
        dashboard._evict_low_ram_cache(max_entries=28)
        assert ("latest_signals", (), (), None) in dashboard._CACHE
        assert len(dashboard._CACHE) == 28
        assert ("correlation_heatmap", (0,), (), None) not in dashboard._CACHE
        assert ("correlation_heatmap", (34,), (), None) in dashboard._CACHE
        dashboard.trim_process_memory(min_gap_s=0.0)
    finally:
        dashboard._CACHE.clear()
        dashboard._CACHE.update(saved_cache)
