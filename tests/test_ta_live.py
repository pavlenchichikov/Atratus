"""Live TA: today's events, a journal reconciled against fact, and suspension."""
import sqlite3

import pandas as pd
import pytest

import performance_tracker as pt
from core.ta import live
from tests.test_ta_signals import _ohlcv


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = str(tmp_path / "market.db")
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    return path


def test_today_events_match_the_full_history_on_the_last_bar():
    from core.ta import signals
    df = _ohlcv(n=1500)
    full = signals.signal_table(df, True).iloc[-1]
    got = {e["signal"]: e["side"] for e in live.today_events(df, True)}
    want = {k: int(v) for k, v in full.items() if v}
    assert got == want


def test_journal_reconciles_and_never_doubles(db):
    rows = [{"date": "2026-01-01", "asset": "XX", "signal": "rsi_14", "side": 1, "horizon": 2}]
    assert pt.log_ta_events(rows) == 1 and pt.log_ta_events(rows) == 0
    con = sqlite3.connect(db)
    pd.DataFrame({"Date": ["2026-01-01", "2026-01-02", "2026-01-05"], "Open": [1, 1, 1],
                  "High": [1, 1, 1], "Low": [1, 1, 1], "Close": [100, 101, 103]}).to_sql("xx", con, index=False)
    con.commit()
    con.close()
    assert pt.update_ta_outcomes() == 1
    assert pt.ta_live_record("XX", "rsi_14", 2) == [True]


def test_suspension_needs_thirty_events_below_drift():
    assert not live.suspended([False] * 29, 0.5)
    assert live.suspended([False] * 20 + [True] * 10, 0.5)
    assert not live.suspended([True] * 20 + [False] * 10, 0.5)


def test_pooled_suspension_suspends_bad_candles_but_never_trend_systems():
    bad = [False] * 22 + [True] * 10
    good = [True] * 20 + [False] * 12
    assert live.pooled_suspended(bad, "cdl_harami_trend_short")
    assert not live.pooled_suspended(good, "cdl_outside_bar_counter_long")
    assert not live.pooled_suspended(bad, "trend_donchian_55_20")


def test_proven_events_empty_before_any_scan(db):
    assert live.proven_events(db) == {}


def _stats_db(path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, "
                "n0, hits0, drift0, need0, lower0, pass0, n1, hits1, drift1, need1, lower1, pass1, "
                "proven, scanned_at)")
    for r in rows:
        con.execute("INSERT INTO ta_signal_stats (asset, signal, horizon, n, hits, bar, q, drift0, "
                    "drift1, lower1, proven) VALUES (?,?,?,?,?,?,?,?,?,?,?)", r)
    con.commit()
    con.close()


def test_proven_events_carry_their_date_and_counts_only_match_the_ticket_date(db):
    _stats_db(db, [("XX", "rsi_2", 5, 80, 50, 0.55, 0.01, 0.5, 0.5, 0.58, 1)])
    pt.log_ta_events([{"date": "2026-10-12", "asset": "XX", "signal": "rsi_2", "side": 1, "horizon": 5}])
    ev = live.proven_events(db)["XX"][0]
    assert ev["date"] == "2026-10-12"
    assert live.today_counts(db, dates={"XX": "2026-10-13"}) == {}
    assert live.today_counts(db, dates={"XX": "2026-10-12"})["XX"]["up"] == 1


def test_proven_map_is_not_cut_by_the_display_limit(db):
    rows = [("XX", f"s{i}", 5, 80, 60, 0.6, 0.5, 0.5, 0.5, 0.70, 0) for i in range(20)]
    rows.append(("XX", "rsi_2", 5, 80, 50, 0.55, 0.01, 0.5, 0.5, 0.58, 1))
    _stats_db(db, rows)
    with sqlite3.connect(db) as con:
        assert live.proven_map(con, "XX") == {("rsi_2", 5): 0.55}   # the proof bar, not the drift


def test_overlay_lists_only_proven_events():
    from core.ta import live as lv
    df = _ohlcv(n=600)
    ov = lv.overlay_for(df, has_volume=True, proven={"rsi_14"})
    assert all(e["label"].startswith("RSI(14)") for e in ov["events"])
    assert all(set(e) == {"date", "side", "label"} for e in ov["events"])


def test_universe_summary_before_and_after_a_scan(db):
    from core.ta import live as lv
    assert lv.universe_summary(db) == {"signals": [], "levels": [], "trend": [], "patterns": [],
                                       "scanned_at": None}


def test_ta_live_summary_groups_by_family(db):
    import sqlite3
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, n0, hits0, "
                "drift0, need0, lower0, pass0, n1, hits1, drift1, need1, lower1, pass1, proven, scanned_at)")
    con.execute("INSERT INTO ta_signal_stats (asset, signal, family, horizon, drift0, drift1, proven) "
                "VALUES ('XX','rsi_2','oscillator',5,0.5,0.5,1)")
    con.commit()
    con.close()
    pt.log_ta_events([{"date": "2026-01-01", "asset": "XX", "signal": "rsi_2", "side": 1, "horizon": 5}])
    con = sqlite3.connect(db)
    con.execute("UPDATE ta_signal_log SET actual_ret=0.01, correct=1")
    con.commit()
    con.close()
    s = pt.ta_live_summary()
    row = s["rows"][0]
    assert s["n"] == 1 and row["family"] == "oscillator" and row["hit"] == 1.0 and row["proven_n"] == 1


def test_ta_live_summary_without_tables(db):
    assert pt.ta_live_summary() == {"rows": [], "n": 0}


def test_the_card_builds_the_signal_table_once(db, monkeypatch):
    import ta_scan
    from core.ta import signals
    df = _ohlcv(n=700)
    monkeypatch.setattr(ta_scan, "_load_with_bench", lambda con, asset: df)
    monkeypatch.setattr(live, "trend_panel", lambda asset, db_path=None: [])
    calls = []
    real = signals.signal_table

    def spy(d, has_volume):
        calls.append(len(d))
        return real(d, has_volume)
    monkeypatch.setattr(signals, "signal_table", spy)
    panel = live.asset_panel("XX", db)
    assert calls == [live.TAIL]
    want = {e["signal"] for e in live.today_events(df, True)}
    assert {e["signal"] for e in panel["events"]} == want and "overlay" in panel


def test_counts_do_not_depend_on_an_index_and_read_only_the_dates_asked(db):
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_signal_log (date TEXT, asset TEXT, signal TEXT, side INTEGER, horizon INTEGER, "
                "actual_ret REAL, correct INTEGER)")
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, horizon, bar, proven)")
    con.executemany("INSERT INTO ta_signal_log VALUES (?,?,?,?,?,NULL,NULL)", [
        ("2026-10-12", "XX", "rsi_14", 1, 5), ("2026-10-13", "XX", "rsi_14", -1, 5),
        ("2026-10-13", "XX", "wedge_trend_long", 1, 5), ("2026-10-13", "YY", "rsi_14", 1, 5)])
    con.executemany("INSERT INTO ta_signal_stats VALUES (?,?,?,?,?)", [
        ("XX", "wedge_trend_long", 5, None, 1), ("XX", "rsi_14", 5, 0.5, 0), ("YY", "rsi_14", 5, 0.5, 0)])
    con.commit()
    con.close()
    got = live.today_counts(db, dates={"XX": "2026-10-13", "YY": "2026-10-12"})
    assert got == {"XX": {"up": 1, "down": 1, "proven": 1}}
    assert live.today_counts(db)["YY"] == {"up": 1, "down": 0, "proven": 0}      # each asset's latest day
