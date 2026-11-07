import sqlite3
import warnings

import numpy as np
import pandas as pd

from core import hybrid_rank as hr


def _db(tmp_path, winners_score):
    """Six assets; A0-A2 gain 1% a day from 2026-01-12, A3-A5 stay flat. One logged ranking on
    2026-01-09 gives the winners `winners_score` and the others 1 - it."""
    path = str(tmp_path / "m.db")
    days = pd.bdate_range("2025-01-01", "2026-03-31")
    with sqlite3.connect(path) as con:
        for k in range(6):
            closes = [100.0 * (1.01 ** max(0, (d - pd.Timestamp("2026-01-12")).days) if k < 3 else 1) for d in days]
            con.execute(f'CREATE TABLE "a{k}" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
            con.executemany(f'INSERT INTO "a{k}" VALUES (?,?,?,?,?,?)',
                            [(str(d.date()), c, c, c, c, 1.0) for d, c in zip(days, closes)])
        hr._ensure(con)
        win_third = "top" if winners_score > 0.5 else "bottom"
        lose_third = "bottom" if winners_score > 0.5 else "top"
        con.executemany(f"INSERT INTO {hr.TABLE} VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [("2026-01-09", f"A{k}", "ETFS", winners_score if k < 3 else 1 - winners_score, 1, 6,
                          win_third if k < 3 else lose_third, int(k == 0), "low", "x") for k in range(6)])
        # a row whose 5 bars have not passed yet is not scored
        con.execute(f"INSERT INTO {hr.TABLE} VALUES ('2026-03-30', 'A0', 'ETFS', 0.9, 1, 6, 'top', 1, 'low', 'x')")
    return path


def test_a_right_ranking_scores_every_row_correct(tmp_path):
    path = _db(tmp_path, 0.9)
    s = hr.scored(path)
    assert len(s) == 6 and s.correct.mean() == 1.0
    rec = hr.record_summary(path)
    assert rec["total"]["acc"] == 1.0 and rec["total"]["correct"] == 6 and rec["total"]["missed"] == 0
    assert rec["total"]["spread"] > 0.03 and rec["total"]["pick_hit"] == 1.0


def test_a_wrong_ranking_scores_zero(tmp_path):
    path = _db(tmp_path, 0.1)
    rec = hr.record_summary(path)
    assert rec["total"]["acc"] == 0.0 and rec["total"]["missed"] == 6 and rec["total"]["spread"] < -0.03


def test_entry_is_the_next_close_not_the_logged_one():
    c = pd.Series([100.0, 110.0, 110.0, 110.0, 110.0, 110.0, 121.0],
                  index=pd.bdate_range("2026-01-05", periods=7))
    log = pd.DataFrame({"date": ["2026-01-05", "2026-01-05"], "asset": ["X", "Y"], "grp": ["G", "G"],
                        "score": [1.0, 0.0], "third": ["top", "bottom"], "pick": [1, 0], "liq_half": ["low", "low"]})
    flat = pd.Series(100.0, index=c.index)
    s = hr.score_rows(log, {"X": c, "Y": flat})
    # bought at 110 (the close after the logged day), sold 5 bars later at 121: +10%, not +21%
    assert abs(s.set_index("asset").fwd["X"] - 0.10) < 1e-9


def test_combine_ranks_inside_each_group_and_day():
    f = pd.DataFrame({"date": ["d"] * 4, "grp": ["A", "A", "B", "B"], "near52": [0.5, 0.9, 0.5, 0.9]})
    s = hr.combine(f, np.array([0.1, 0.2, 0.9, 0.8]), np.array([0.1, 0.2, 0.9, 0.8]), np.array([0.1, 0.2, 0.9, 0.8]))
    # the second member of A wins on every input; in B the factor (weight 2) exactly offsets the
    # trees and the nets, which favour the other member
    assert s.iloc[1] > s.iloc[0] and s.iloc[3] == s.iloc[2]
    assert s.iloc[1] == hr.W_NEAR + 2.0


def test_combine_v2_applies_group_specific_near52_and_four_tree_heads():
    assert hr.VERSION == 2
    # In FOREX (W_NEAR_BY_GROUP == 0.0), a higher near52 must NOT override unanimous ML agreement on asset 0
    f = pd.DataFrame({"date": ["d", "d", "d", "d"], "grp": ["FOREX", "FOREX", "CRYPTO", "CRYPTO"],
                      "near52": [0.5, 0.99, 0.5, 0.99], "r5": [0.01, 0.01, 0.01, 0.01]})
    p = np.array([0.9, 0.1, 0.9, 0.1])
    s = hr.combine(f, p, p, p, p_hub=p, p_cb=p)
    assert s.iloc[0] > s.iloc[1]     # FOREX: ML wins without the hardcoded 2 * near52 override
    assert s.iloc[2] > s.iloc[3]     # CRYPTO: ML weight (2.0) slightly beats near52 (1.8) when unanimous


def test_scalars_clips_extreme_drop_without_log1p_warning():
    X = np.zeros((2, hr.WIN, 6), dtype=np.float32)
    X[0, :, 3] = -1.0                # clipped extreme bar that used to emit RuntimeWarning in log1p
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        S, _ = hr.scalars(X)
    assert S.shape == (2, 8) and np.isfinite(S).all()
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_record_logs_once_per_group_and_latest_lists_picks(tmp_path, monkeypatch):
    path = str(tmp_path / "m.db")
    today = pd.DataFrame({"date": [pd.Timestamp("2026-10-23")] * 8, "asset": [f"S{k}" for k in range(8)],
                          "grp": ["US"] * 8, "score": np.arange(8, dtype=float), "near52": 0.9,
                          "liq": np.arange(8, dtype=float)})
    monkeypatch.setattr(hr, "_meta", lambda: {"trained": "2026-10-20"})
    monkeypatch.setattr(hr, "stale", lambda meta=None: False)
    monkeypatch.setattr(hr, "score_today", lambda db_path=None: today)
    day, n = hr.record(path, log=None)
    assert day == "2026-10-23" and n == 8
    assert hr.record(path, log=None)[1] == 0                      # the same day is not logged twice
    rows = hr.latest(path)["US"]
    assert rows[0]["asset"] == "S7" and rows[0]["pick"] == 1 and rows[-1]["third"] == "bottom"
    assert sum(r["pick"] for r in rows) == 2                      # top 20% of 8, rounded


def test_groups_cover_the_universe_classes():
    assert hr._group("RUS BLUE CHIPS") == "RUS" and hr._group("US TECH") == "US"
    assert hr._group("FOREX MAJORS") == "FOREX" and hr._group("COMMODITIES EXTRA") == "COMMOD"
    assert hr._group("BOND ETFS") == "ETFS" and hr._group("EU INDICES") == "INDICES"
    assert hr._group("VOLATILITY") is None


def test_bars_memo_reads_each_table_once_and_hands_out_copies(tmp_path, monkeypatch):
    path = _db(tmp_path, 0.9)
    reads = []
    real = hr._read_bars
    monkeypatch.setattr(hr, "_read_bars", lambda con, a: reads.append(a) or real(con, a))
    with hr.bars_memo(), sqlite3.connect(path) as con:
        d = hr._bars(con, "A0")
        d["x"] = 1.0                                   # a caller adding a column must not leak
        with hr.bars_memo():                           # a nested accessor reuses the outer memo
            again = hr._bars(sqlite3.connect(path), "A0")
    assert reads == ["A0"]
    assert "x" not in again and again.equals(real(sqlite3.connect(path), "A0"))
    with sqlite3.connect(path) as con:                 # outside the block every call reads
        hr._bars(con, "A0")
    assert reads == ["A0", "A0"]
