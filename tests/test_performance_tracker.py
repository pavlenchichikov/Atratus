"""update_actuals must reconcile logged predictions against the next-day close.

Regression test for the silent KeyError('Close') bug: price tables store columns
lowercase (data_engine lowercases them), so df["Close"] raised and every row was
skipped, leaving accuracy "0 verified" forever.
"""
import sqlite3
from datetime import datetime

import pytest


def _seed(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    # real data_engine schema: capital "Date" index column, lowercase OHLC
    cur.execute("CREATE TABLE btc (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    cur.executemany("INSERT INTO btc VALUES (?,?,?,?,?,?)", [
        ("2026-06-12", 1, 1, 1, 100.0, 1),
        ("2026-06-13", 1, 1, 1, 110.0, 1),   # +10% next day
    ])
    cur.execute(
        "CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, probability REAL, "
        "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL)"
    )
    cur.execute("INSERT INTO prediction_log VALUES ('2026-06-12','BTC','BUY',0.7,NULL,NULL,NULL,NULL)")
    con.commit()
    con.close()


def test_update_actuals_reconciles_against_next_close(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "t.db")
    _seed(db)
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)  # rebuild engine against temp DB

    pt.update_actuals()

    con = sqlite3.connect(db)
    ret, correct = con.execute(
        "SELECT actual_next_ret, correct FROM prediction_log"
    ).fetchone()
    con.close()
    assert ret is not None and abs(ret - 0.10) < 1e-9   # 100 to 110
    assert correct == 1                                  # BUY and price rose


def test_log_prediction_tags_current_version(tmp_path, monkeypatch):
    import performance_tracker as pt
    from core.features import feature_version
    db = str(tmp_path / "m.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))   # real bar for today
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt.log_prediction("BTC", "BUY", 0.7)
    con = sqlite3.connect(db)
    mv = con.execute("SELECT model_version FROM prediction_log").fetchone()[0]
    con.close()
    assert mv == feature_version()


def test_log_prediction_skips_when_no_bar_for_that_day(tmp_path, monkeypatch):
    """No price bar for the prediction date (weekend/holiday/not-fetched yet) means the
    signal can never be reconciled, so the row must NOT be logged - otherwise it sits
    'awaiting check' forever and inflates the pending count."""
    import performance_tracker as pt
    db = str(tmp_path / "nb.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE aapl (Date TEXT, close REAL)")
    con.execute("INSERT INTO aapl VALUES ('2020-01-02', 100.0)")   # an old bar, not today
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("AAPL", "BUY", 0.7)                          # no bar for today -> skip
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0] == 0
    con.execute("INSERT INTO aapl VALUES (?, 101.0)", (today,))    # today's bar arrives
    con.commit()
    con.close()

    pt.log_prediction("AAPL", "BUY", 0.7)                          # now it logs
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0] == 1
    con.close()


def test_an_asset_whose_ticker_carries_a_dash_still_reaches_the_journal(tmp_path, monkeypatch):
    """data_engine stores BRK-B as "brkb": the key is lowercased AND stripped of
    ^ . and -. This module used a bare .lower(), asked for "brk-b", caught the
    OperationalError and returned False, so log_prediction stopped at its guard
    WITHOUT raising. BRK-B was scored on every run and never once appeared in
    the journal, the level log, or any accuracy figure - the radar filed it
    under "no bar today" while its bars were current."""
    import performance_tracker as pt
    db = str(tmp_path / "dash.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE brkb (Date TEXT, close REAL)")
    con.execute("INSERT INTO brkb VALUES ('2026-09-15', 100.0)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("BRK-B", "BUY", 0.71, date="2026-09-15")
    con = sqlite3.connect(db)
    rows = con.execute("SELECT asset, date FROM prediction_log").fetchall()
    con.close()
    assert rows == [("BRK-B", "2026-09-15")]


def test_a_missing_table_is_still_a_skip_not_a_crash(tmp_path, monkeypatch):
    """The guard must keep doing its job: an asset with no price table at all
    has nothing to reconcile against, and the fix must not turn that quiet skip
    into an exception or into a row that can never be scored."""
    import performance_tracker as pt
    db = str(tmp_path / "none.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE aapl (Date TEXT, close REAL)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("NOSUCH", "BUY", 0.7, date="2026-09-15")
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0] == 0
    con.close()


def test_the_reconcile_finds_the_bars_of_a_dashed_ticker(tmp_path, monkeypatch):
    """_load_bars carried the same bare .lower(), so even a row that somehow
    existed could never be scored: the reconcile read no bars and left it
    pending forever."""
    import performance_tracker as pt
    db = str(tmp_path / "dash2.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE brkb (Date TEXT, close REAL)")
    con.execute("INSERT INTO brkb VALUES ('2026-09-14', 100.0)")
    con.execute("INSERT INTO brkb VALUES ('2026-09-15', 110.0)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("BRK-B", "BUY", 0.71, date="2026-09-14")
    pt.update_actuals()
    con = sqlite3.connect(db)
    ret, correct = con.execute(
        "SELECT actual_next_ret, correct FROM prediction_log").fetchone()
    con.close()
    assert ret is not None and abs(ret - 0.10) < 1e-9
    assert correct == 1


def test_a_prediction_from_yesterdays_close_logs_under_that_bar(tmp_path, monkeypatch):
    """The morning case: the last bar is yesterday's, today's has not printed.
    Passing the scored bar's date logs it, once, and it reconciles against the
    next bar like any other row."""
    import performance_tracker as pt
    db = str(tmp_path / "am.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE googl (Date TEXT, close REAL)")
    con.execute("INSERT INTO googl VALUES ('2026-09-10', 100.0)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("GOOGL", "BUY", 0.7, date="2026-09-10")
    pt.log_prediction("GOOGL", "BUY", 0.7, date="2026-09-10")    # a second run: no dup
    con = sqlite3.connect(db)
    assert con.execute("SELECT date FROM prediction_log").fetchall() == [("2026-09-10",)]
    con.close()


def test_migrate_adds_column_and_keeps_old_rows_legacy(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "legacy.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, "
                "probability REAL, actual_next_ret REAL, correct INTEGER, "
                "cb_prob REAL, lstm_prob REAL)")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-01','BTC','BUY',0.7,0.01,1,0.7,NULL)")
    con.commit(); con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()
    con = sqlite3.connect(db)
    cols = [r[1] for r in con.execute("PRAGMA table_info(prediction_log)")]
    legacy = con.execute("SELECT model_version FROM prediction_log").fetchone()[0]
    con.close()
    assert "model_version" in cols
    assert legacy is None   # pre-migration row stays a distinct legacy generation


def test_get_accuracy_scopes_by_version(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "scoped.db")
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT INTO prediction_log (date,asset,signal,probability,actual_next_ret,"
        "correct,cb_prob,lstm_prob,model_version) VALUES (?,?,?,?,?,?,?,?,?)",
        [(today, "BTC", "BUY", 0.6, 0.01, 1, None, None, "oldv"),
         (today, "ETH", "BUY", 0.6, 0.01, 1, None, None, "oldv"),
         (today, "SOL", "BUY", 0.6, -0.01, 0, None, None, "newv")],
    )
    con.commit(); con.close()
    assert pt.get_accuracy(days=30)["accuracy"] == pytest.approx(2 / 3)   # all
    assert pt.get_accuracy(days=30, model_version="newv")["accuracy"] == 0.0
    assert pt.get_accuracy(days=30, model_version="oldv")["accuracy"] == 1.0


def test_update_actuals_returns_counts(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "m.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, Close REAL)")
    con.execute("INSERT INTO btc VALUES ('2026-06-10', 100.0)")
    con.execute("INSERT INTO btc VALUES ('2026-06-11', 110.0)")
    con.execute("""CREATE TABLE prediction_log (
        date TEXT, asset TEXT, signal TEXT, probability REAL,
        actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL,
        model_version TEXT)""")
    # 2026-06-10 has a next bar (reconcilable); 2026-06-11 does not (stays pending)
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-10','BTC','BUY',0.6,NULL,NULL,NULL,NULL,'v1')")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-11','BTC','BUY',0.6,NULL,NULL,NULL,NULL,'v1')")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)   # reset the cached engine
    res = pt.update_actuals()
    assert res == {"pending": 2, "reconciled": 1, "excluded": 0}


def test_update_actuals_excludes_prediction_on_closed_market_day(tmp_path, monkeypatch):
    """A prediction dated on a day the asset did not trade (no bar) while a later bar
    already exists is a stale duplicate of the prior close - it cannot be objectively
    verified, so it is dropped, not mapped onto a neighbouring day and counted."""
    import performance_tracker as pt
    db = str(tmp_path / "wk.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.executemany("INSERT INTO btc VALUES (?,?,?,?,?,?)", [
        ("2026-06-12", 1, 1, 1, 100.0, 1),   # Friday
        ("2026-06-15", 1, 1, 1, 110.0, 1),   # Monday; 06-13/06-14 are a closed market, no bars
    ])
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, probability REAL, "
                "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL, model_version TEXT)")
    con.execute("INSERT INTO prediction_log VALUES ('2026-06-13','BTC','BUY',0.7,NULL,NULL,NULL,NULL,'v1')")
    con.commit(); con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    res = pt.update_actuals()
    assert res == {"pending": 1, "reconciled": 0, "excluded": 1}
    con = sqlite3.connect(db)
    remaining = con.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
    con.close()
    assert remaining == 0   # the closed-market prediction is gone, not counted


def test_update_actuals_scores_real_weekend_bar_for_crypto(tmp_path, monkeypatch):
    """When the asset genuinely trades that day (crypto has a real Saturday bar) the
    prediction is a real trading day and must be scored, not dropped."""
    import performance_tracker as pt
    db = str(tmp_path / "cr.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.executemany("INSERT INTO btc VALUES (?,?,?,?,?,?)", [
        ("2026-06-13", 1, 1, 1, 100.0, 1),   # Saturday - a real crypto bar
        ("2026-06-14", 1, 1, 1, 110.0, 1),   # Sunday (+10%)
    ])
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, probability REAL, "
                "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL, model_version TEXT)")
    con.execute("INSERT INTO prediction_log VALUES ('2026-06-13','BTC','BUY',0.7,NULL,NULL,NULL,NULL,'v1')")
    con.commit(); con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    res = pt.update_actuals()
    assert res == {"pending": 1, "reconciled": 1, "excluded": 0}
    con = sqlite3.connect(db)
    ret, correct = con.execute("SELECT actual_next_ret, correct FROM prediction_log").fetchone()
    con.close()
    assert abs(ret - 0.10) < 1e-9 and correct == 1


def test_update_actuals_keeps_today_prediction_before_bar_lands(tmp_path, monkeypatch):
    """A prediction dated after the latest bar (today's, before its close is fetched)
    is a real trading day whose outcome has not formed - it must stay pending, never
    be deleted as a non-trading day."""
    import performance_tracker as pt
    db = str(tmp_path / "td.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.execute("INSERT INTO btc VALUES ('2026-06-12', 1, 1, 1, 100.0, 1)")   # only bar so far
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, probability REAL, "
                "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL, model_version TEXT)")
    con.execute("INSERT INTO prediction_log VALUES ('2026-06-15','BTC','BUY',0.7,NULL,NULL,NULL,NULL,'v1')")
    con.commit(); con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    res = pt.update_actuals()
    assert res == {"pending": 1, "reconciled": 0, "excluded": 0}
    con = sqlite3.connect(db)
    n = con.execute("SELECT COUNT(*) FROM prediction_log WHERE actual_next_ret IS NULL").fetchone()[0]
    con.close()
    assert n == 1   # still pending, not deleted


def test_log_prediction_stamps_bar_date(tmp_path, monkeypatch):
    """log_prediction dates the row by the passed market-bar date, not wall clock,
    so a weekend run for a closed market folds into the real trading-day row."""
    import performance_tracker as pt
    db = str(tmp_path / "bd.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES ('2026-06-12', 100.0)")   # real bar for that date
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt.log_prediction("BTC", "BUY", 0.7, date="2026-06-12")
    # a later same-asset call stamped with the same bar date must dedup, not add a row
    pt.log_prediction("BTC", "SELL", 0.3, date="2026-06-12")
    con = sqlite3.connect(db)
    rows = con.execute("SELECT date, signal FROM prediction_log").fetchall()
    con.close()
    assert rows == [("2026-06-12", "BUY")]


def test_meta_shadow_report_scores_the_gate(tmp_path, monkeypatch):
    """meta_shadow_report: over reconciled directional predictions that carry a
    meta_prob, keeping only meta_prob>=thr should surface the accuracy lift."""
    import performance_tracker as pt
    db = str(tmp_path / "shadow.db")
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT INTO prediction_log (date,asset,signal,probability,actual_next_ret,"
        "correct,cb_prob,lstm_prob,model_version,meta_prob) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(today, "AAA", "BUY", 0.6, 0.01, 1, None, None, "v1", 0.70),
         (today, "BBB", "BUY", 0.6, 0.01, 1, None, None, "v1", 0.60),
         (today, "CCC", "SELL", 0.4, 0.01, 0, None, None, "v1", 0.30),
         (today, "DDD", "SELL", 0.4, 0.01, 0, None, None, "v1", 0.40),
         # a WAIT and a not-yet-reconciled row must be ignored
         (today, "EEE", "WAIT", 0.5, 0.0, None, None, None, "v1", 0.9),
         (today, "FFF", "BUY", 0.6, None, None, None, None, "v1", 0.9)],
    )
    con.commit(); con.close()
    rep = pt.meta_shadow_report(days=30)
    assert rep["rows"] == 4
    assert rep["baseline_accuracy"] == 0.5
    at_50 = next(s for s in rep["sweep"] if s["thr"] == 0.50)
    assert at_50["kept"] == 2 and at_50["accuracy"] == 1.0 and at_50["coverage"] == 0.5
    assert rep["discrimination"]["high_meta_acc"] == 1.0
    assert rep["discrimination"]["low_meta_acc"] == 0.0


def test_meta_shadow_report_empty_when_no_shadow_data(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "empty.db")
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    assert pt.meta_shadow_report(days=30) == {"rows": 0}


def test_log_prediction_records_meta_prob(tmp_path, monkeypatch):
    import sqlite3

    import performance_tracker as pt
    db = str(tmp_path / "mp.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))   # real bar for today
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt.log_prediction("BTC", "BUY", 0.7, meta_prob=0.42)
    con = sqlite3.connect(db)
    val = con.execute("SELECT meta_prob FROM prediction_log").fetchone()[0]
    con.close()
    assert abs(val - 0.42) < 1e-9


def test_log_prediction_records_gated_display(tmp_path, monkeypatch):
    """signal stays the raw model output; sig_shown/gate_reason capture what the
    live gate actually displayed to the user."""
    import performance_tracker as pt
    db = str(tmp_path / "gate.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))   # real bar for today
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt.log_prediction("BTC", "BUY", 0.7, sig_shown="WAIT",
                      gate_reason="live-gate: anti-calibrated tail")
    con = sqlite3.connect(db)
    row = con.execute(
        "SELECT signal, sig_shown, gate_reason FROM prediction_log"
    ).fetchone()
    con.close()
    assert row == ("BUY", "WAIT", "live-gate: anti-calibrated tail")


def test_migration_adds_gate_columns(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "legacy_gate.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT,"
                " probability REAL, actual_next_ret REAL, correct INTEGER,"
                " cb_prob REAL, lstm_prob REAL)")   # pre-migration shape
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    con = sqlite3.connect(db)
    pt._ensure_table(con.cursor())
    cols = [r[1] for r in con.execute("PRAGMA table_info(prediction_log)").fetchall()]
    con.close()
    assert "sig_shown" in cols and "gate_reason" in cols


def test_calibration_buckets_predictions_by_confidence(tmp_path):
    import performance_tracker as pt
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "probability REAL, correct INTEGER)")
    con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?)", [
        ("2026-06-01", "BTC", 0.56, 1), ("2026-06-02", "BTC", 0.58, 0),
        ("2026-06-03", "ETH", 0.75, 0),
    ])
    con.commit()
    con.close()
    rows = {(r["lo"], r["hi"]): r for r in pt.calibration(db_path=path)}
    assert rows[(0.55, 0.60)]["n"] == 2
    assert rows[(0.55, 0.60)]["accuracy"] == pytest.approx(0.5)
    assert rows[(0.70, 1.01)]["n"] == 1
    assert rows[(0.70, 1.01)]["accuracy"] == pytest.approx(0.0)


def test_calibration_reads_a_sell_by_its_own_confidence_not_raw_probability(tmp_path):
    """probability is P(up); a SELL's confidence is 1 - probability. A SELL
    logged at probability 0.10 is a confident SELL (confidence 0.90) and must
    land in the top bucket, not be excluded for sitting under 0.55 raw."""
    import performance_tracker as pt
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "probability REAL, correct INTEGER)")
    con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?)", [
        ("2026-06-01", "BTC", 0.10, 1),   # confident SELL, confidence 0.90
        ("2026-06-02", "ETH", 0.90, 1),   # confident BUY, confidence 0.90
    ])
    con.commit()
    con.close()
    rows = {(r["lo"], r["hi"]): r for r in pt.calibration(db_path=path)}
    assert rows[(0.70, 1.01)]["n"] == 2
    assert rows[(0.70, 1.01)]["accuracy"] == pytest.approx(1.0)


def test_calibration_is_empty_without_a_database(tmp_path):
    import performance_tracker as pt
    assert pt.calibration(db_path=str(tmp_path / "none.db")) == []


def test_accuracy_by_asset_orders_worst_first(tmp_path):
    import performance_tracker as pt
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "probability REAL, correct INTEGER)")
    con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?)", [
        ("2026-06-01", "BTC", 0.56, 1), ("2026-06-02", "BTC", 0.58, 1),
        ("2026-06-03", "ETH", 0.60, 0), ("2026-06-04", "ETH", 0.60, 0),
    ])
    con.commit()
    con.close()
    rows = pt.accuracy_by_asset(db_path=path)
    assert [r["asset"] for r in rows] == ["ETH", "BTC"]
    assert rows[0]["n"] == 2
    assert rows[0]["accuracy"] == pytest.approx(0.0)
    assert rows[1]["accuracy"] == pytest.approx(1.0)


def test_accuracy_by_asset_is_empty_without_a_database(tmp_path):
    import performance_tracker as pt
    assert pt.accuracy_by_asset(db_path=str(tmp_path / "none.db")) == []


def test_level_outcomes_summarises_resolved_rows(tmp_path):
    import performance_tracker as pt
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE level_log (
            date TEXT, asset TEXT, signal TEXT, close REAL, atr REAL,
            entry_low REAL, entry_high REAL, stop REAL, trailing INTEGER,
            entered INTEGER, entry_date TEXT, entry_price REAL,
            exit_date TEXT, exit_price REAL, exit_reason TEXT,
            bars_held INTEGER, ret_net REAL
        )
    """)
    con.executemany(
        "INSERT INTO level_log (date, asset, signal, entered, exit_reason, "
        "bars_held, ret_net) VALUES (?,?,?,?,?,?,?)", [
            ("2026-06-01", "BTC", "BUY", 1, "stop", 3, -0.02),
            ("2026-06-02", "ETH", "SELL", 1, "signal", 5, 0.04),
            ("2026-06-03", "SOL", "BUY", 0, "no_entry", None, None),
        ])
    con.commit()
    con.close()
    out = pt.level_outcomes(db_path=path)
    assert [r["asset"] for r in out["rows"]] == ["ETH", "BTC"]
    assert out["rows"][0]["ret_net"] == pytest.approx(0.04)


def test_level_outcomes_is_empty_without_a_database(tmp_path):
    import performance_tracker as pt
    assert pt.level_outcomes(db_path=str(tmp_path / "none.db")) == {"rows": []}


def test_log_prediction_records_all_four_members(tmp_path, monkeypatch):
    """core/scoring.py has always returned four member probabilities and only
    two were stored, so the asset card drew two of the four models the ensemble
    consults and nothing could measure whether their agreement means anything.

    The legacy half is the point of the second assertion: a row written by the
    old code keeps NULL rather than a zero, because a zero would read as a
    member that voted strongly SELL."""
    import sqlite3

    import performance_tracker as pt
    db = str(tmp_path / "members.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))
    con.execute("CREATE TABLE eth (Date TEXT, close REAL)")
    con.execute("INSERT INTO eth VALUES (?, 100.0)", (today,))
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    # two ASSETS, not two calls on one: the log keeps one row per asset per
    # day, so a second call for BTC would replace the first, not add to it.
    pt.log_prediction("BTC", "BUY", 0.7, cb_prob=0.71, lstm_prob=0.60,
                      tf_prob=0.55, tcn_prob=0.62)
    pt.log_prediction("ETH", "SELL", 0.3, cb_prob=0.29, lstm_prob=0.40)

    con = sqlite3.connect(db)
    rows = con.execute("SELECT signal, cb_prob, lstm_prob, tf_prob, tcn_prob "
                       "FROM prediction_log ORDER BY signal").fetchall()
    con.close()
    assert len(rows) == 2, rows
    buy = next(r for r in rows if r[0] == "BUY")
    assert abs(buy[3] - 0.55) < 1e-9 and abs(buy[4] - 0.62) < 1e-9
    sell = next(r for r in rows if r[0] == "SELL")
    assert sell[3] is None and sell[4] is None, "an unknown member became a vote"


def test_an_old_prediction_log_gains_the_member_columns(tmp_path, monkeypatch):
    """The live database has 7929 rows written before the columns existed and
    must not need a hand-run ALTER while the radar holds it."""
    import sqlite3

    import performance_tracker as pt
    db = str(tmp_path / "legacy.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "signal TEXT, probability REAL, actual_next_ret REAL, "
                "correct INTEGER, cb_prob REAL, lstm_prob REAL)")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-01-01','BTC','BUY',0.6,NULL,NULL,0.6,0.6)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("BTC", "BUY", 0.7, tf_prob=0.55, tcn_prob=0.62)
    con = sqlite3.connect(db)
    cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}
    legacy = con.execute("SELECT tf_prob FROM prediction_log "
                         "WHERE date='2026-01-01'").fetchone()[0]
    con.close()
    assert {"tf_prob", "tcn_prob"} <= cols
    assert legacy is None, "the migration invented a value for an old row"


def test_log_prediction_records_the_uncalibrated_model_prob(tmp_path, monkeypatch):
    """The thresholds are tuned on the ensemble output BEFORE calibration, and
    the isotonic map's plateaus make it unrecoverable from `probability`, so it
    has to be stored on the bar itself. An old journal gains the column with
    NULL on its old rows rather than a made-up value."""
    import sqlite3

    import performance_tracker as pt
    db = str(tmp_path / "legacy.db")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES (?, 100.0)", (today,))
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "signal TEXT, probability REAL, actual_next_ret REAL, "
                "correct INTEGER, cb_prob REAL, lstm_prob REAL)")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-01-01','BTC','BUY',0.6,NULL,NULL,0.6,0.6)")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)

    pt.log_prediction("BTC", "BUY", 0.4423, model_prob=0.4981)
    con = sqlite3.connect(db)
    rows = dict(con.execute("SELECT date, model_prob FROM prediction_log"))
    con.close()
    assert rows["2026-01-01"] is None, "the migration invented a value for an old row"
    assert abs(rows[today] - 0.4981) < 1e-9


def test_reconcile_records_next_bar_range_and_moex_skips_weekend(tmp_path, monkeypatch):
    # The logged HAR forecast is checked against the true range of the next bar
    # (share of the signal close). MOEX forecasts skip weekend bars, so must this.
    import performance_tracker as pt
    db = str(tmp_path / "r.db")
    _seed(db)   # legacy prediction_log: the new columns arrive by migration
    con = sqlite3.connect(db)
    con.execute("UPDATE btc SET high=112, low=104 WHERE Date='2026-06-13'")
    con.execute("CREATE TABLE sber (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.executemany("INSERT INTO sber VALUES (?,?,?,?,?,?)", [
        ("2026-09-25", 1, 101, 99, 100.0, 1),    # Friday, the signal bar
        ("2026-09-26", 1, 100.1, 99.9, 100.0, 1),  # thin Saturday session
        ("2026-09-28", 1, 103, 98, 101.0, 1),    # Monday
    ])
    con.execute("INSERT INTO prediction_log VALUES ('2026-09-25','SBER','BUY',0.7,NULL,NULL,NULL,NULL)")
    con.commit(); con.close()
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()
    pt.update_actuals()
    con = sqlite3.connect(db)
    got = dict(con.execute("SELECT asset, actual_range FROM prediction_log").fetchall())
    con.close()
    assert got["BTC"] == pytest.approx((112 - 100) / 100)   # prev close 100 below the low
    assert got["SBER"] == pytest.approx((103 - 98) / 100)   # Monday, not the 0.2% Saturday


def test_range_summary_splits_call_accuracy_by_forecast_regime(tmp_path, monkeypatch):
    import performance_tracker as pt
    db = str(tmp_path / "h.db")
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()
    con = sqlite3.connect(db)
    rows = [("BUY", 1, 1.5), ("SELL", 1, 1.3), ("BUY", 0, 1.0), ("WAIT", None, 1.6),
            ("BUY", 0, 0.7)]
    for i, (sig, ok, ratio) in enumerate(rows):
        con.execute("INSERT INTO prediction_log (date, asset, signal, correct, har_ratio, "
                    "har_typical, har_q90, actual_range) VALUES (?,?,?,?,?,?,?,?)",
                    ("2026-10-%02d" % (i + 1), "BTC", sig, ok, ratio, 0.02, 0.04, 0.03))
    con.commit(); con.close()
    s = pt.range_summary()
    by = {r["label"]: r for r in s["by_regime"]}
    assert (by["wide"]["n"], by["wide"]["acc"]) == (2, 1.0)    # WAIT is not a call
    assert (by["normal"]["n"], by["calm"]["n"]) == (1, 1)
    assert s["n"] == 5 and s["over_typical"] == 1.0 and s["over_q90"] == 0.0


def test_update_actuals_scores_session_v4_strictly_close_to_close(tmp_path, monkeypatch):
    """A BUY that closes red must never be marked correct=1 even if intraday High spiked."""
    import performance_tracker as pt

    db = str(tmp_path / "strict.db")
    monkeypatch.setattr(pt, "DB_PATH", db)
    monkeypatch.setattr(pt, "_ENGINE", None)
    pt._prepare()

    con = sqlite3.connect(db)
    con.execute("CREATE TABLE rosn (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.executemany(
        "INSERT INTO rosn VALUES (?,?,?,?,?,?)",
        [
            ("2026-12-28", 100.0, 101.0, 99.0, 100.0, 1000),
            # High spikes +2% intraday, but closes red (-0.5%)
            ("2026-12-29", 100.0, 102.0, 99.2, 99.5, 1000),
            # Low drops -2% intraday, but closes green (+0.6%)
            ("2026-12-30", 99.5, 100.5, 97.5, 100.1, 1000),
        ],
    )
    con.execute(
        "INSERT INTO prediction_log (date, asset, signal, probability, model_version, timing_action) "
        "VALUES ('2026-12-28', 'ROSN', 'BUY', 0.62, 'session_v4', 'ENTER LONG')"
    )
    con.execute(
        "INSERT INTO prediction_log (date, asset, signal, probability, model_version, timing_action) "
        "VALUES ('2026-12-29', 'ROSN', 'SELL', 0.38, 'session_v4', 'ENTER SHORT')"
    )
    con.commit()
    con.close()

    pt.update_actuals()
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT date, signal, actual_next_ret, correct FROM prediction_log ORDER BY date"
    ).fetchall()
    con.close()
    assert rows[0][1] == "BUY" and rows[0][2] < 0 and rows[0][3] == 0
    assert rows[1][1] == "SELL" and rows[1][2] > 0 and rows[1][3] == 0
