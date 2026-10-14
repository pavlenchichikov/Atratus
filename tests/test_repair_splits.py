"""Splits the stored history never saw: found against the vendor's adjusted history and
rescaled in the daily, weekly and hourly tables."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import repair_splits as rs


def _days(n):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=n)]


def test_ratios_are_recognised_and_noise_is_not():
    assert rs.nice_ratio(2.0) == 2 and rs.nice_ratio(0.1) == pytest.approx(0.1)
    assert rs.nice_ratio(1.5 * 1.01) == pytest.approx(1.5) and rs.nice_ratio(1 / 1000) == pytest.approx(0.001)
    assert rs.nice_ratio(1.004) is None and rs.nice_ratio(1.27) is None and rs.nice_ratio(0) is None


def test_a_two_for_one_split_is_found_at_its_date():
    d = _days(300)
    v = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300)))
    s = v.copy()
    s[:200] *= 2                                    # stored in the old units before the split
    assert rs.split_plan(d, s, v) == [(d[199], 2.0)]


def test_two_splits_read_as_two_steps_newest_first():
    d = _days(300)
    v = np.full(300, 50.0)
    s = v.copy()
    s[:250] *= 10                                   # 1:10 later, so bars before it are 10x
    s[:100] *= 2                                    # and a 2:1 earlier: those are 20x
    assert rs.split_plan(d, s, v) == [(d[249], 10.0), (d[99], 2.0)]


def test_scattered_bad_bars_and_small_differences_are_not_splits():
    d = _days(300)
    v = np.full(300, 50.0)
    s = v * (1 + np.random.default_rng(1).normal(0, 0.003, 300))    # vendor revisions, rounding
    s[[30, 170]] *= 2                               # two broken bars are another repair's job
    assert rs.split_plan(d, s, v) == []


def test_a_reverse_split_is_found_too():
    d = _days(100)
    v = np.full(100, 400.0)
    s = v.copy()
    s[:60] /= 1000                                  # 1000:1 consolidation (Fix Price, 2026)
    assert rs.split_plan(d, s, v) == [(d[59], 0.001)]


def test_apply_rescales_daily_weekly_and_hourly_up_to_the_date(tmp_path, monkeypatch):
    m, h = str(tmp_path / "m.db"), str(tmp_path / "i.db")
    monkeypatch.setattr(rs, "_table", lambda a: a.lower())
    con = sqlite3.connect(m)
    for t in ("aph", "aph_weekly"):
        con.execute(f'CREATE TABLE "{t}" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
        con.executemany(f'INSERT INTO "{t}" VALUES (?,?,?,?,?,?)',
                        [("2025-12-30", 136, 137, 135, 136, 1000), ("2025-12-31", 136, 137, 134, 135, 1000),
                         ("2026-01-02", 69, 70, 68, 69.86, 2000)])
    con.commit()
    con.close()
    con = sqlite3.connect(h)
    con.execute("CREATE TABLE bars_1h (asset, ts, open, high, low, close, volume)")
    con.executemany("INSERT INTO bars_1h VALUES (?,?,?,?,?,?,?)", [
        ("APH", "2025-12-31T15:00:00+00:00", 136, 136, 134, 135, 10), ("APH", "2026-01-02T15:00:00+00:00", 70, 70, 69, 70, 20),
        ("XXX", "2025-12-31T15:00:00+00:00", 5, 5, 5, 5, 1)])
    con.commit()
    con.close()
    got = rs.apply_split("APH", "2025-12-31", 2.0, m, h)
    assert got == {"aph": 2, "aph_weekly": 2, "bars_1h": 1}
    con = sqlite3.connect(m)
    assert con.execute("SELECT close, volume FROM aph ORDER BY Date").fetchall() == [(68.0, 2000), (67.5, 2000), (69.86, 2000)]
    con = sqlite3.connect(h)
    assert con.execute("SELECT asset, close FROM bars_1h ORDER BY asset, ts").fetchall() == [
        ("APH", 67.5), ("APH", 70), ("XXX", 5)]


def test_scan_compares_with_the_vendor_and_skips_assets_it_cannot_read(tmp_path, monkeypatch):
    m = str(tmp_path / "m.db")
    monkeypatch.setattr(rs, "_table", lambda a: a.lower())
    d = _days(50)
    con = sqlite3.connect(m)
    con.execute('CREATE TABLE "aph" (Date TEXT, close REAL)')
    con.executemany('INSERT INTO "aph" VALUES (?,?)', [(x, 100.0 if i < 30 else 50.0) for i, x in enumerate(d)])
    con.commit()
    con.close()
    got = rs.scan(["APH", "NOPE"], m, fetch=lambda a: {x: 50.0 for x in d})
    assert got == {"APH": [(d[29], 2.0)]}


def _payload(dates, closes, splits=None):
    import datetime as dt
    ts = [int(dt.datetime.strptime(d, "%Y-%m-%d").timestamp()) + 14 * 3600 for d in dates]
    res = {"timestamp": ts, "indicators": {"quote": [{"open": closes, "close": closes, "high": closes,
                                                       "low": closes, "volume": [1.0] * len(ts)}]}}
    if splits:
        res["events"] = {"splits": {str(t): {"date": t, "numerator": n, "denominator": d}
                                    for t, n, d in splits}}
    return {"chart": {"result": [res]}}


class _Resp:
    status_code = 200

    def __init__(self, p):
        self._p = p

    def json(self):
        return self._p


def test_the_fetch_asks_for_split_events_and_records_a_new_one(monkeypatch):
    import datetime as dt

    import data_engine as de
    import net
    days = [(dt.date.today() - dt.timedelta(days=k)).isoformat() for k in (6, 5, 4)]
    t_split = int(dt.datetime.strptime(days[1], "%Y-%m-%d").timestamp()) + 14 * 3600
    urls = []

    def fake(url, **kw):
        urls.append(url)
        return _Resp(_payload(days, [70.0, 71.0, 72.0], [(t_split, 2.0, 1.0), (1000, 10.0, 1.0)]))
    monkeypatch.setattr(net, "http_get", fake)
    monkeypatch.setattr(de, "SPLITS_SEEN", {})
    de.fetch_yahoo_smart("APH", pd.Timestamp(dt.date.today() - dt.timedelta(days=8)))
    assert "events=split" in urls[0]
    assert de.SPLITS_SEEN == {"APH": [(days[1], 2.0)]}         # the 1970 one was before our last bar


def test_the_engine_rescales_a_reported_split_and_waits_for_training(monkeypatch):
    import data_engine as de
    monkeypatch.setattr(rs, "scan", lambda assets, db: {"APH": [("2025-12-31", 2.0)]})
    done = []
    lines = de.heal_splits({"APH": [("2026-01-02", 2.0)]}, apply=lambda *a: done.append(a), active=False)
    assert done == [("APH", "2025-12-31", 2.0)] and "bars up to 2025-12-31 / 2" in lines[0]
    done.clear()
    lines = de.heal_splits({"APH": [("2026-01-02", 2.0)]}, apply=lambda *a: done.append(a), active=True)
    assert not done and "repair_splits.py --assets APH --apply" in lines[0]
