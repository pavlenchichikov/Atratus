"""recommendation_log: what was shown, and what the market then did."""
import sqlite3
from datetime import UTC

import pandas as pd
import pytest

import performance_tracker as pt


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = str(tmp_path / "market.db")
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    return path


def _bars(path, asset, rows):
    """rows: [(date, open, high, low, close)]"""
    con = sqlite3.connect(path)
    pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close"]).to_sql(
        asset.lower(), con, index=False, if_exists="replace")
    con.commit()
    con.close()


def _ticket(head="ENTER LONG", side=1, hold=2, raw_action="ENTER:+1"):
    return {"asset": "XX", "rule": "rec-v1", "headline": head, "reason": "r", "side": side,
            "raw": {"signal": "BUY", "probability": 0.6, "timing_action": raw_action},
            "hold": hold, "move": 0.02, "acc_needed": 0.56,
            "record": {"hit": 0.6, "n": 40, "pooled": False},
            "entry_low": 99.0, "entry_high": 100.0, "stop": 97.0, "target": 104.0,
            "close": 100.0}


def test_target_hit_first_is_recorded(db):
    _bars(db, "XX", [("2026-01-01", 100, 100, 100, 100), ("2026-01-02", 100, 105, 99.5, 103),
                     ("2026-01-05", 103, 104, 96, 101)])
    assert pt.log_recommendations({"XX": _ticket()}, date="2026-01-01") == 1
    assert pt.log_recommendations({"XX": _ticket()}, date="2026-01-01") == 0   # no duplicate
    assert pt.update_recommendation_outcomes() == 1
    r = pt.recommendation_rows("XX")[0]
    # the entry fills on 01-02, whose high also prints the target: on the fill bar only
    # the stop is credited; 01-05 then touches both, and the stop is assumed first
    assert r["entry_touched"] == 1 and r["target_hit"] == 1 and r["stop_hit"] == 1
    assert r["hit_first"] == "stop" and r["correct"] == 1 and r["bars_to_outcome"] == 2
    assert r["actual_ret"] == pytest.approx(0.01)


def test_immature_rows_stay_open(db):
    _bars(db, "XX", [("2026-01-01", 100, 100, 100, 100), ("2026-01-02", 100, 101, 99, 100.5)])
    pt.log_recommendations({"XX": _ticket(hold=2)}, date="2026-01-01")
    assert pt.update_recommendation_outcomes() == 0
    assert pt.recommendation_rows("XX")[0]["correct"] is None


def test_flat_over_a_raw_entry_is_right_when_the_entry_would_have_lost(db):
    _bars(db, "XX", [("2026-01-01", 100, 100, 100, 100), ("2026-01-02", 100, 100, 99, 99.6),
                     ("2026-01-05", 99.6, 100, 99, 99.8)])
    pt.log_recommendations({"XX": _ticket(head="FLAT", side=0)}, date="2026-01-01")
    pt.update_recommendation_outcomes()
    r = pt.recommendation_rows("XX")[0]
    assert r["raw_counterfactual_ret"] < 0 and r["correct"] == 1


def test_exit_is_right_when_the_exited_side_would_have_lost(db):
    _bars(db, "XX", [("2026-01-01", 100, 100, 100, 100), ("2026-01-02", 100, 100, 97, 98),
                     ("2026-01-05", 98, 98, 96, 97)])
    pt.log_recommendations({"XX": _ticket(head="EXIT", side=1, raw_action="EXIT")},
                           date="2026-01-01")
    pt.update_recommendation_outcomes()
    assert pt.recommendation_rows("XX")[0]["correct"] == 1


def test_intraday_state_is_journaled_once_per_bar_and_scored_at_the_close(db):
    _bars(db, "XX", [("2026-01-01", 100, 101, 98, 99.0)])
    st = {"state": "in_entry_zone", "price": 99.5, "ts": "2026-01-01 10:00:00",
          "side": 1, "plan_entry": 99.75, "stop": 97.0}
    assert pt.log_rec_intraday("XX", st, date="2026-01-01") is True
    assert pt.log_rec_intraday("XX", st, date="2026-01-01") is False
    assert pt.update_rec_intraday_outcomes() == 1
    con = sqlite3.connect(db)
    ret, held = con.execute("SELECT close_ret_vs_plan, stop_held FROM "
                            "recommendation_intraday_log").fetchone()
    con.close()
    assert ret == pytest.approx(99.0 / 99.75 - 1) and held == 1


def test_summary_splits_by_kind_and_compares_with_the_raw_call(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    pt._ensure_rec_table(cur)
    for i, (head, corr, raw_ret) in enumerate([("ENTER LONG", 1, 0.01), ("ENTER LONG", 0, -0.01),
                                               ("FLAT", 1, -0.02), ("EXIT", 1, None)]):
        cur.execute("INSERT INTO recommendation_log (date, asset, rule_version, headline, "
                    "timing_action, actual_ret, correct, raw_counterfactual_ret, stop_hit, "
                    "target_hit, side, target) VALUES (?,?,?,?,?,?,?,?,?,?,1,104)",
                    (f"2026-01-0{i + 1}", "XX", "rec-v1", head,
                     "ENTER:+1" if raw_ret is not None else "EXIT",
                     raw_ret if raw_ret is not None else 0.01, corr, raw_ret, 0, 1))
    con.commit()
    con.close()
    s = pt.recommendation_summary()
    by = {r["kind"]: r for r in s["rows"]}
    assert by["ENTER"]["n"] == 2 and by["ENTER"]["acc"] == 0.5
    assert by["FLAT"]["n"] == 1 and by["EXIT"]["n"] == 1 and by["HOLD"]["n"] == 0
    assert by["RAW ENTER"]["n"] == 3 and by["RAW ENTER"]["acc"] == pytest.approx(1 / 3)
    assert s["target_share"] == 1.0 and s["n"] == 4
    assert pt.recommendation_summary(days=1)["n"] == 0


def test_a_failing_recommendation_scorer_does_not_raise(monkeypatch):
    import predict

    def boom():
        raise RuntimeError("bad row")
    monkeypatch.setattr(pt, "update_recommendation_outcomes", boom)
    monkeypatch.setattr(pt, "update_rec_intraday_outcomes", boom)
    predict._score_recommendations()


def test_only_tickets_dated_on_this_runs_bars_are_journaled(monkeypatch):
    import predict
    from core import recommendation
    monkeypatch.setattr(recommendation, "build_tickets",
                        lambda **k: {"A": {"date": "2026-10-12"}, "B": {"date": "2026-10-09"},
                                     "C": {"date": "2026-10-12"}})
    seen = {}
    monkeypatch.setattr(pt, "log_recommendations", lambda t: seen.update(t))
    predict._journal_recommendations({"A": "2026-10-12", "B": "2026-10-12"})
    assert list(seen) == ["A"]


def test_an_intraday_row_of_an_unfinished_session_waits(db):
    from datetime import datetime
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    _bars(db, "XX", [(today, 100, 101, 98, 99.0)])
    st = {"state": "in_entry_zone", "price": 99.5, "ts": today + " 10:00:00",
          "side": 1, "plan_entry": 99.75, "stop": 97.0}
    pt.log_rec_intraday("XX", st, date=today)
    assert pt.update_rec_intraday_outcomes() == 0


def test_raw_entry_is_scored_on_direction_like_the_headline(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    pt._ensure_rec_table(cur)
    cur.execute("INSERT INTO recommendation_log (date, asset, rule_version, headline, "
                "timing_action, actual_ret, correct, raw_counterfactual_ret) "
                "VALUES ('2026-01-01','XX','rec-v1','FLAT','ENTER:+1',0.003,0,-0.002)")
    con.commit()
    con.close()
    by = {r["kind"]: r for r in pt.recommendation_summary()["rows"]}
    assert by["RAW ENTER"]["n"] == 1 and by["RAW ENTER"]["acc"] == 1.0


def test_last_bars_reads_every_assets_newest_hourly_bar_in_one_query(tmp_path):
    import intraday_fetch
    path = str(tmp_path / "intraday.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE bars_1h (asset TEXT, ts TEXT, open REAL, high REAL, low REAL, "
                "close REAL, volume REAL)")
    con.executemany("INSERT INTO bars_1h VALUES (?,?,1,1,1,?,0)",
                    [("A", "2026-10-12 09:00:00", 1.0), ("A", "2026-10-12 10:00:00", 2.0),
                     ("B", "2026-10-11 15:00:00", 3.0)])
    con.commit()
    con.close()
    got = intraday_fetch.last_bars(path)
    assert got == {"A": {"ts": "2026-10-12 10:00:00", "close": 2.0},
                   "B": {"ts": "2026-10-11 15:00:00", "close": 3.0}}
    assert intraday_fetch.last_bars(str(tmp_path / "missing.db")) == {}


def test_the_journal_records_the_same_ta_aware_headline_the_screen_shows(monkeypatch):
    import predict
    from core import recommendation
    from core.ta import live
    ev = {"signal": "rsi_2", "side": 1}
    monkeypatch.setattr(live, "proven_events", lambda db_path=None: {"A": [ev]})
    seen = {}

    def fake_build(**kw):
        seen.update(kw)
        return {}
    monkeypatch.setattr(recommendation, "build_tickets", fake_build)
    monkeypatch.setattr(pt, "log_recommendations", lambda t: None)
    predict._journal_recommendations({"A": "2026-10-12"})
    assert seen["ta_fn"]("A") == [ev] and seen["ta_fn"]("B") == []


def test_a_failing_ta_source_does_not_stop_the_recommendation_journal(monkeypatch):
    import predict
    from core import recommendation
    from core.ta import live

    def boom(db_path=None):
        raise RuntimeError("locked")
    monkeypatch.setattr(live, "proven_events", boom)
    monkeypatch.setattr(recommendation, "build_tickets", lambda **k: {"A": {"date": "2026-10-12"}})
    seen = {}
    monkeypatch.setattr(pt, "log_recommendations", lambda t: seen.update(t))
    predict._journal_recommendations({"A": "2026-10-12"})
    assert list(seen) == ["A"]
