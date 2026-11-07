import sqlite3

import numpy as np
import pandas as pd

from core import vol_regime as vr


def _bars(n=400, calm_until=360, seed=1):
    """Daily bars: calm (0.5% a day) until `calm_until`, then wild (5% a day)."""
    rng = np.random.default_rng(seed)
    sd = np.where(np.arange(n) < calm_until, 0.005, 0.05)
    c = 100 * np.exp(np.cumsum(rng.normal(0, sd)))
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"open": c, "high": c * (1 + sd), "low": c * (1 - sd), "close": c, "volume": 1.0}, index=idx)


def test_the_label_flags_the_week_before_the_storm():
    f = vr.features(_bars(), "US")
    assert f.y.iloc[340] == 0.0                 # calm days ahead
    assert f.y.iloc[357] == 1.0                 # the storm starts inside the next 5 bars
    assert np.isnan(f.y.iloc[-1])               # no future bars, no label


def test_the_inputs_see_the_storm_against_the_yearly_median():
    f = vr.features(_bars(), "US")
    assert f.d5.iloc[370] > 2 and abs(f.d22.iloc[300]) < 1


def test_regime_bands():
    assert vr.regime(0.9) == "rough" and vr.regime(0.5) == "normal" and vr.regime(0.1) == "calm"


def test_scored_rows_and_summary(tmp_path, monkeypatch):
    path = str(tmp_path / "m.db")
    b = _bars()
    with sqlite3.connect(path) as con:
        con.execute('CREATE TABLE "a0" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
        con.executemany('INSERT INTO "a0" VALUES (?,?,?,?,?,?)',
                        [(str(d.date()), r.open, r.high, r.low, r.close, r.volume) for d, r in b.iterrows()])
        vr._ensure(con)
        d_calm, d_storm = str(b.index[340].date()), str(b.index[357].date())
        con.executemany(f"INSERT INTO {vr.TABLE} VALUES (?,?,?,?,?,?)",
                        [(d_calm, "A0", "US", 0.2, "calm", "x"), (d_storm, "A0", "US", 0.8, "rough", "x"),
                         (str(b.index[-1].date()), "A0", "US", 0.9, "rough", "x")])     # unscored yet
    s = vr.scored(path)
    assert len(s) == 2 and s.correct.sum() == 2
    rec = vr.record_summary(path)
    assert rec["total"]["correct"] == 2 and rec["total"]["missed"] == 0 and rec["total"]["auc"] == 1.0
    lat = vr.latest(path)
    assert lat["date"] == str(b.index[-1].date()) and lat["rows"][0]["regime"] == "rough"


def test_group_vol_context_attaches_same_day_cross_sectional_state():
    b1 = _bars(calm_until=360, seed=1)
    b2 = _bars(calm_until=350, seed=2)
    f1 = vr.features(b1, "US").iloc[[-2]].assign(date="2025-05-01", asset="A1", grp="US")
    f2 = vr.features(b2, "US").iloc[[-2]].assign(date="2025-05-01", asset="A2", grp="US")
    panel = vr._attach_group_vol(pd.concat([f1, f2], ignore_index=True))
    assert len(vr.FEATS) == 32
    assert panel["grp_d5"].notna().all() and panel["rel_d5"].notna().all()
    assert abs(panel["rel_d5"].sum()) < 1e-9

