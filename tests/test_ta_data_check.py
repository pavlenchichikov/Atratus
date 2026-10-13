"""A daily table whose Monday close is the next Sunday's close leaks the future; the scan refuses it."""
import sqlite3

import numpy as np
import pandas as pd

import ta_scan
from core.ta import data_check


def _daily(n=900, leak=False, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-06", periods=n, freq="D")          # every day, like crypto
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    if leak:
        mon = c.index[c.index.dayofweek == 0]
        nxt = mon + pd.Timedelta(days=6)
        ok = nxt.isin(c.index)
        c.loc[mon[ok]] = c.loc[nxt[ok]].to_numpy()
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})


def test_the_monday_leak_share():
    assert data_check.monday_close_leak(_daily()) < 0.05
    assert data_check.monday_close_leak(_daily(leak=True)) > 0.9
    assert data_check.monday_close_leak(_daily(n=20)) == 0.0


def test_the_scan_refuses_a_leaking_asset(tmp_path):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    for name, leak in (("good", False), ("bad", True)):
        df = _daily(leak=leak).reset_index(names="Date")
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
        df.to_sql(name, con, index=False)
    con.commit()
    con.close()
    r = ta_scan.scan(path, assets=["GOOD", "BAD"], horizons=[5], holds={})
    con = sqlite3.connect(path)
    assets = {a for (a,) in con.execute("SELECT DISTINCT asset FROM ta_signal_stats")}
    con.close()
    assert assets == {"GOOD"} and r["corrupt"] == ["BAD"]


def _stock(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-06", periods=n)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, n))), index=idx)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})


def test_a_stock_monday_carrying_that_weeks_friday_close_is_a_leak():
    df = _stock()
    mon = df.index[df.index.dayofweek == 0]
    fri = mon + pd.Timedelta(days=4)
    ok = fri.isin(df.index)
    df.loc[mon[ok], "close"] = df.loc[fri[ok], "close"].to_numpy()
    assert data_check.monday_close_leak(_stock()) < 0.05
    assert data_check.monday_close_leak(df) > 0.9


def test_bars_that_revert_the_next_day_are_refused():
    df = _stock()
    c = df["close"].to_numpy().copy()
    c[::2] *= 1.04                       # every other bar jumps and comes back
    df["close"] = c
    assert data_check.reverting_bars(_stock()) > -0.1
    assert data_check.clean_history(df)[1] == "corrupt"


def test_history_before_a_threefold_jump_is_cut():
    df = _stock()
    df.iloc[:300, :4] *= 0.001            # a redenominated or broken start
    out, status = data_check.clean_history(df)
    assert status == "ok" and out.index[0] == df.index[300]


def test_a_close_only_start_is_cut_and_an_all_close_only_asset_is_rangeless():
    df = _stock()
    df.iloc[:400, df.columns.get_loc("high")] = df["close"].iloc[:400]
    df.iloc[:400, df.columns.get_loc("low")] = df["close"].iloc[:400]
    out, status = data_check.clean_history(df)
    assert status == "ok" and out.index[0] == df.index[400]
    flat = _stock()
    flat["high"] = flat["low"] = flat["close"]
    out, status = data_check.clean_history(flat)
    assert status == "rangeless" and len(out) == len(flat)


def test_the_scan_gives_a_close_only_asset_no_range_based_rows(tmp_path):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    flat = _stock()
    flat["high"] = flat["low"] = flat["close"]
    for name, df in (("good", _stock()), ("flat", flat)):
        df = df.reset_index(names="Date")
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
        df.to_sql(name, con, index=False)
    con.commit()
    con.close()
    ta_scan.scan(path, assets=["GOOD", "FLAT"], horizons=[5], holds={})
    con = sqlite3.connect(path)
    lv = {a for (a,) in con.execute("SELECT DISTINCT asset FROM ta_level_stats")}
    con.close()
    assert lv == {"GOOD"}
