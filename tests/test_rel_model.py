import sqlite3

import pandas as pd
from sqlalchemy import create_engine

from core import rel_model as rm
from core.features import add_relmodel_features


def _db(tmp_path, winners_prob, h=20):
    """Six assets; A0-A2 gain 1% a day from 2026-01-12, A3-A5 stay flat. One logged
    ranking on 2026-01-09 gives the winners `winners_prob` and the others its mirror."""
    path = str(tmp_path / "m.db")
    days = pd.bdate_range("2025-01-01", "2026-03-31")
    with sqlite3.connect(path) as con:
        for k in range(6):
            closes = [100.0 * (1.01 ** max(0, (d - pd.Timestamp("2026-01-12")).days) if k < 3 else 1)
                      for d in days]
            con.execute(f'CREATE TABLE "a{k}" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
            con.executemany(f'INSERT INTO "a{k}" VALUES (?,?,?,?,?,?)',
                            [(str(d.date()), c, c, c, c, 1.0) for d, c in zip(days, closes)])
        rm._ensure(con)
        con.executemany(f"INSERT INTO {rm.TABLE} VALUES (?,?,?,?,?,?,?,?,?)",
                        [("2026-01-09", f"A{k}", "ETFS", h, winners_prob if k < 3 else 1 - winners_prob,
                          1, 6, ("top" if winners_prob > 0.5 else "bottom") if k < 3
                          else ("bottom" if winners_prob > 0.5 else "top"), "x") for k in range(6)])
        # a row whose h bars have not passed yet is not scored
        con.execute(f"INSERT INTO {rm.TABLE} VALUES ('2026-03-30', 'A0', 'ETFS', {h}, 0.9, 1, 6, 'top', 'x')")
    return path


def test_a_right_model_scores_every_call_correct(tmp_path):
    path = _db(tmp_path, 0.6)
    s = rm.scored(path)
    assert len(s) == 6 and s.correct.mean() == 1.0
    rec = rm.record_summary(path)
    assert rec[20]["total"]["acc"] == 1.0 and rec[20]["total"]["spread"] > 0.1


def test_a_wrong_model_scores_zero(tmp_path):
    # positive control for the scorer: the same moves with the probabilities flipped
    rec = rm.record_summary(_db(tmp_path, 0.4, h=5))
    assert rec[5]["total"]["acc"] == 0.0 and rec[5]["total"]["spread"] < -0.01


def test_the_first_20_day_log_moves_into_the_horizon_table(tmp_path):
    path = str(tmp_path / "v1.db")
    with sqlite3.connect(path) as con:
        con.execute(f"CREATE TABLE {rm.TABLE} (date TEXT, asset TEXT, grp TEXT, prob REAL, rank INTEGER, "
                    "n INTEGER, third TEXT, written_at TEXT, PRIMARY KEY (date, asset))")
        con.execute(f"INSERT INTO {rm.TABLE} VALUES ('2026-10-20', 'NOKIA', 'EU STOCKS', 0.56, 1, 123, 'top', 'x')")
        rm._ensure(con)
        assert con.execute(f"SELECT h, prob FROM {rm.TABLE}").fetchall() == [(20, 0.56)]


def test_the_input_reads_only_the_past_and_goes_stale(tmp_path):
    path = str(tmp_path / "f.db")
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE rel_model_hist (date TEXT, asset TEXT, h INTEGER, prob REAL)")
        con.execute("CREATE TABLE rel_model_log (date TEXT, asset TEXT, grp TEXT, h INTEGER, prob REAL, "
                    "rank INTEGER, n INTEGER, third TEXT, written_at TEXT)")
        con.executemany("INSERT INTO rel_model_hist VALUES (?,?,?,?)",
                        [("2026-01-05", "SBER", 20, 0.7), ("2026-01-12", "SBER", 20, 0.4)])
    df = pd.DataFrame({"Date": pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-09", "2026-01-12",
                                               "2026-01-30"])})
    out = add_relmodel_features(df, "sber", create_engine("sqlite:///" + path))
    # before the first value: none; on and after it: that value; a later value replaces it;
    # more than ten days after the last value: none again
    assert [round(x, 2) for x in out.relm_p20] == [0.0, 0.2, 0.2, -0.1, 0.0]
    assert list(out.relm_has) == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert (out.relm_p5 == 0).all()
    other = add_relmodel_features(df.copy(), "gazp", create_engine("sqlite:///" + path))
    assert (other.relm_has == 0).all()


def test_synergy_splits_timing_positions_by_rank_third(tmp_path, monkeypatch):
    path = str(tmp_path / "s.db")
    monkeypatch.setattr(rm, "_members", lambda: {f"A{k}": "ETFS" for k in range(6)})
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE rel_model_hist (date TEXT, asset TEXT, h INTEGER, prob REAL)")
        con.executemany("INSERT INTO rel_model_hist VALUES (?,?,?,?)",
                        [("2026-01-05", f"A{k}", 20, 0.9 - 0.1 * k) for k in range(6)])
        con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, timing_action TEXT, "
                    "actual_next_ret REAL)")
        # A0 is top third, A5 bottom; both held LONG: the top one paid, the bottom one lost
        con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?,?)",
                        [("2026-01-06", "A0", "BUY", "ENTER:+1", 0.01), ("2026-01-07", "A0", "BUY", "HOLD", 0.01),
                         ("2026-01-06", "A5", "BUY", "ENTER:+1", -0.01), ("2026-01-07", "A5", "BUY", "HOLD", -0.01),
                         ("2026-01-30", "A2", "BUY", "ENTER:+1", 0.05)])   # rank too old: left out
    s = rm.synergy(path)
    by = {(r["side"], r["tag"]): r for r in s["rows"]}
    assert by[("LONG", "with")]["ret"] == 0.01 and by[("LONG", "against")]["ret"] == -0.01
    assert by[("LONG", "all")]["bars"] == 4
    assert s["current"]["A0"]["tag"] == "with" and s["current"]["A5"]["tag"] == "against"
    assert "A2" not in s["current"]
