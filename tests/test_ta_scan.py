"""ta_scan: one row per asset x test, BH over all of them, replaced atomically."""
import sqlite3

import numpy as np
import pandas as pd

import ta_scan


def _db(tmp_path, assets):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    for k, (name, vol) in enumerate(assets):
        rng = np.random.default_rng(k)
        n = 900
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
                      "open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                      "volume": vol}).to_sql(name.lower(), con, index=False)
    con.commit()
    con.close()
    return path


def test_scan_writes_rows_and_is_replaced_not_doubled(tmp_path):
    path = _db(tmp_path, [("AAA", 1000.0), ("FXX", 0.0)])
    r1 = ta_scan.scan(path, assets=["AAA", "FXX"], horizons=[5], holds={})
    r2 = ta_scan.scan(path, assets=["AAA", "FXX"], horizons=[5], holds={})
    assert r1 == r2 and r1["signals"] > 0 and r1["levels"] > 0
    con = sqlite3.connect(path)
    n = con.execute("SELECT count(*) FROM ta_signal_stats").fetchone()[0]
    assert n == r2["signals"]
    q = con.execute("SELECT min(q), max(q) FROM ta_signal_stats").fetchone()
    assert 0 <= q[0] <= q[1] <= 1
    con.close()


def test_forex_gets_no_volume_rows_and_short_history_no_crash(tmp_path):
    path = _db(tmp_path, [("FXX", 0.0)])
    ta_scan.scan(path, assets=["FXX", "MISSING"], horizons=[5], holds={})
    con = sqlite3.connect(path)
    fams = {r[0] for r in con.execute("SELECT DISTINCT family FROM ta_signal_stats")}
    sigs = {r[0] for r in con.execute("SELECT DISTINCT signal FROM ta_signal_stats")}
    kinds = {r[0] for r in con.execute("SELECT DISTINCT kind FROM ta_level_stats")}
    con.close()
    assert "volume" not in fams and not {"obv_div", "mfi_div"} & sigs
    assert not {"anchored_vwap", "volume_poc"} & kinds

def test_one_broken_asset_does_not_abort_the_scan(tmp_path, monkeypatch):
    path = _db(tmp_path, [("AAA", 1000.0), ("BBB", 1000.0)])
    real = ta_scan.signals_mod.prepare

    def flaky(df):
        if len(df) and float(df["close"].iloc[0]) == float(_first_close(path, "bbb")):
            raise KeyError("open")
        return real(df)
    monkeypatch.setattr(ta_scan.signals_mod, "prepare", flaky)
    r = ta_scan.scan(path, assets=["AAA", "BBB"], horizons=[5], holds={})
    con = sqlite3.connect(path)
    assets = {a for (a,) in con.execute("SELECT DISTINCT asset FROM ta_signal_stats")}
    con.close()
    assert assets == {"AAA"} and r["signals"] > 0


def _first_close(path, table):
    con = sqlite3.connect(path)
    v = con.execute(f'SELECT close FROM "{table}" ORDER BY Date LIMIT 1').fetchone()[0]
    con.close()
    return v


def test_load_with_bench_joins_the_index_close(tmp_path):
    path = _db(tmp_path, [("AAPL", 1000.0), ("SP500", 1000.0), ("EURUSD", 0.0)])
    with sqlite3.connect(path) as con:
        aapl = ta_scan._load_with_bench(con, "AAPL")
        fx = ta_scan._load_with_bench(con, "EURUSD")
    assert "bench" in aapl and aapl["bench"].notna().all()
    assert "bench" not in fx
