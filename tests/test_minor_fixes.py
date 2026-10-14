"""Small defects found by the two whole-branch reviews (recommendations, TA wave 1)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import performance_tracker as pt
from core import recommendation as rec
from core.ta import evaluate as ev
from core.ta import live


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = str(tmp_path / "market.db")
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    return path


def _bars(path, asset, rows):
    con = sqlite3.connect(path)
    pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close"]).to_sql(
        asset.lower(), con, index=False, if_exists="replace")
    con.commit()
    con.close()


def _tables(path):
    con = sqlite3.connect(path)
    out = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    return out


# ---- recommendations (sub-project A) ----

def test_typical_move_skips_missing_closes_without_shifting_the_window():
    assert rec.typical_move([100, np.nan, 110, 100], 1) == pytest.approx(10 / 110)
    assert rec.typical_move([100, 0, 110, 100], 1) == pytest.approx(10 / 110)


def test_an_unparsable_bar_time_reads_as_stale():
    t = {"side": 1, "entry_low": 99.0, "entry_high": 100.0, "stop": 97.0, "target": 104.0}
    st = rec.intraday_state(t, [{"ts": None, "close": 99.5}])
    assert st["stale"] is True


def test_stop_and_target_count_only_after_the_entry_was_touched(db):
    _bars(db, "XX", [("2026-01-01", 102, 102, 102, 102), ("2026-01-02", 102, 105, 101, 104),
                     ("2026-01-05", 104, 104, 99.5, 100), ("2026-01-06", 100, 100.5, 96, 97)])
    t = {"asset": "XX", "rule": "rec-v2", "headline": "ENTER LONG", "reason": "r", "side": 1,
         "raw": {"timing_action": "ENTER:+1"}, "hold": 3, "move": 0.02, "acc_needed": 0.56,
         "record": {}, "entry_low": 99.0, "entry_high": 100.0, "stop": 97.0, "target": 104.0,
         "close": 102.0}
    pt.log_recommendations({"XX": t}, date="2026-01-01")
    pt.update_recommendation_outcomes()
    r = pt.recommendation_rows("XX")[0]
    assert r["target_hit"] == 0 and r["stop_hit"] == 1
    assert r["hit_first"] == "stop" and r["bars_to_outcome"] == 3


def test_stop_and_target_shares_count_only_rows_with_levels(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    pt._ensure_rec_table(cur)
    cur.execute("INSERT INTO recommendation_log (date, asset, rule_version, headline, side, stop, "
                "actual_ret, correct, stop_hit, target_hit) VALUES "
                "('2026-01-01','XX','rec-v2','ENTER LONG',1,97,0.01,1,1,0)")
    cur.execute("INSERT INTO recommendation_log (date, asset, rule_version, headline, side, stop, "
                "actual_ret, correct, stop_hit, target_hit) VALUES "
                "('2026-01-02','XX','rec-v2','FLAT',0,NULL,0.01,NULL,0,0)")
    con.commit()
    con.close()
    assert pt.recommendation_summary()["stop_share"] == 1.0


def test_a_ticket_date_that_is_not_a_bar_is_closed_once(db):
    _bars(db, "XX", [("2026-01-02", 100, 100, 100, 100), ("2026-01-05", 100, 101, 99, 101),
                     ("2026-01-06", 101, 102, 100, 102), ("2026-01-07", 102, 103, 101, 103)])
    t = {"asset": "XX", "rule": "rec-v2", "headline": "FLAT", "reason": "r", "side": 0,
         "raw": {}, "hold": 1, "record": {}, "close": 100.0}
    pt.log_recommendations({"XX": t}, date="2026-01-03")          # a Saturday
    pt.update_recommendation_outcomes()
    assert pt.recommendation_rows("XX")[0]["hit_first"] == "no_bar"


def test_readers_do_not_create_tables(db):
    assert pt.recommendation_rows("XX") == []
    assert pt.recommendation_summary()["n"] == 0
    assert pt.recommendation_record("XX") == []
    assert pt.ta_live_record("XX", "rsi_2", 5) == []
    assert not {"recommendation_log", "ta_signal_log"} & _tables(db)


def test_card_levels_replace_the_tickets_only_on_the_same_side():
    t = {"side": -1, "entry_low": 1.0, "entry_high": 2.0, "stop": 3.0}
    same = rec.merge_card_levels(dict(t), {"status": "ok", "side": -1, "entry_low": 5.0,
                                           "entry_high": 6.0, "stop": 7.0})
    assert (same["entry_low"], same["stop"]) == (5.0, 7.0)
    other = rec.merge_card_levels(dict(t), {"status": "ok", "side": 1, "entry_low": 5.0,
                                            "entry_high": 6.0, "stop": 7.0})
    assert (other["entry_low"], other["stop"]) == (1.0, 3.0)


# ---- TA wave 1 ----

def test_a_ta_ticket_states_the_ta_numbers():
    ev_ = {"signal": "rsi_2", "label": "Connors RSI(2)", "side": 1, "horizon": 2, "hit": 0.83,
           "n": 152, "bar": 0.57, "drift": 0.52, "q": 1e-8}
    t = rec.ta_ticket_numbers(ev_)
    assert t["acc_needed"] == 0.57
    assert t["record"] == {"hit": 0.83, "n": 152, "lower": None, "pooled": False, "source": "ta"}


def test_break_even_uses_the_whole_part_not_its_last_250_bars():
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(np.r_[rng.normal(0, 0.03, 3000), rng.normal(0, 0.005, 3000)]))
    side = np.zeros(6000, dtype=int)
    s = ev.signal_stats(c, side, h=5, cost=0.005)
    want = rec.acc_needed(0.005, rec.typical_move(list(c[:4200]), 5, window=4200))
    assert s["need0"] == pytest.approx(want)


def test_a_missing_close_is_not_scored_as_a_miss():
    c = 100 * np.exp(np.cumsum(np.full(400, 0.001)))
    c[105] = np.nan
    side = np.zeros(400, dtype=int)
    side[100] = 1
    s = ev.signal_stats(c, side, h=5, cost=0.0, min_n=1)
    assert s["n"] == 0


def test_suspension_uses_the_proof_bar_and_counts_exclude_suspended(db):
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, "
                "n0, hits0, drift0, need0, lower0, pass0, n1, hits1, drift1, need1, lower1, pass1, "
                "proven, scanned_at)")
    con.execute("INSERT INTO ta_signal_stats (asset, signal, horizon, n, hits, bar, q, drift0, drift1, "
                "lower1, proven) VALUES ('XX','rsi_2',5,100,70,0.60,0.01,0.5,0.5,0.62,1)")
    con.commit()
    con.close()
    days = pd.bdate_range("2025-01-01", periods=31).strftime("%Y-%m-%d")
    pt.log_ta_events([{"date": d, "asset": "XX", "signal": "rsi_2", "side": 1, "horizon": 5}
                      for d in days])
    con = sqlite3.connect(db)
    # 30 matured: 17 right (57%): above the 50% drift, below the 60% bar
    for i, d in enumerate(days[:30]):
        con.execute("UPDATE ta_signal_log SET actual_ret=0.01, correct=? WHERE date=?",
                    (1 if i < 17 else 0, d))
    con.commit()
    con.close()
    assert live.proven_events(db) == {}
    assert live.today_counts(db)["XX"]["proven"] == 0


def test_a_short_history_asset_is_reported(tmp_path):
    import ta_scan
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    c = np.linspace(100, 110, 100)
    pd.DataFrame({"Date": pd.bdate_range("2026-01-01", periods=100).strftime("%Y-%m-%d"),
                  "open": c, "high": c, "low": c, "close": c, "volume": 1.0}).to_sql("sss", con, index=False)
    con.commit()
    con.close()
    r = ta_scan.scan(path, assets=["SSS"], horizons=[5], holds={})
    assert r["skipped"] == 1


def test_today_events_agree_with_the_full_history_over_many_cutoffs():
    from core.ta import signals
    from tests.test_ta_signals import _ohlcv
    bad = 0
    for seed in (1, 2, 3):
        df = _ohlcv(n=2600, seed=seed)
        full = signals.signal_table(df, True)
        for t in range(1300, 2600, 13):
            got = {e["signal"]: e["side"] for e in live.today_events(df.iloc[:t + 1], True)}
            want = {k: int(v) for k, v in full.iloc[t].items() if v}
            bad += got != want
    assert bad == 0


def test_all_assets_records_in_one_read_match_the_per_asset_ones(tmp_path, monkeypatch):
    import sqlite3

    import performance_tracker as pt
    from core.recommendation import RULE_VERSION
    path = str(tmp_path / "m.db")
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    assert pt.recommendation_records() == {}
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE recommendation_log (date, asset, rule_version, timing_action, actual_ret)")
    con.executemany("INSERT INTO recommendation_log VALUES (?,?,?,?,?)", [
        ("2026-01-02", "AA", RULE_VERSION, "ENTER:+1", 0.02), ("2026-01-01", "AA", RULE_VERSION, "ENTER:-1", 0.01),
        ("2026-01-03", "AA", RULE_VERSION, "ENTER:+1", None), ("2026-01-03", "AA", "old", "ENTER:+1", 0.5),
        ("2026-01-01", "BB", RULE_VERSION, "ENTER:-1", -0.03), ("2026-01-02", "BB", RULE_VERSION, "HOLD", 0.03),
        ("2026-01-04", "BB", RULE_VERSION, "ENTER:+1", 0.0)])
    con.commit()
    con.close()
    got = pt.recommendation_records()
    assert got == {"AA": [False, True], "BB": [True]}
    assert all(got[a] == pt.recommendation_record(a) for a in got)
