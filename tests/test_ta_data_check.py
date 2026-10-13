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
