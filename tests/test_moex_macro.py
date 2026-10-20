import sqlite3

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

import moex_macro_fetch as M
from core import features as F


def _page(rows, start, total):
    cols = ["BOARDID", "SECID", "TRADEDATE", "CLOSE", "OPEN", "HIGH", "LOW"]
    return {"history": {"columns": cols, "data": rows},
            "history.cursor": {"columns": ["INDEX", "TOTAL", "PAGESIZE"], "data": [[start, total, 100]]}}


def test_fetch_follows_pages_skips_null_closes_and_keeps_one_row_a_day():
    a = [["RTSI", "RVI", "2026-10-%02d" % d, 30.0 + d, 30, 31, 29] for d in (1, 2)]
    b = [["SNDX", "RVI", "2026-10-02", 99.0, 1, 1, 1],          # a second board, same day
         ["RTSI", "RVI", "2026-10-05", None, None, None, None]]  # a holiday with nulls
    pages = {0: _page(a, 0, 4), 2: _page(b, 2, 4), 4: _page([], 4, 4)}
    seen = []

    def get(url):
        seen.append(url)
        return pages[int(url.rsplit("start=", 1)[1])]

    rows = M.fetch_series("RVI", "2026-10-01", get=get)
    assert rows == [("2026-10-01", "RVI", 30.0, 31.0, 29.0, 31.0),
                    ("2026-10-02", "RVI", 30.0, 31.0, 29.0, 32.0)]
    assert len(seen) == 2 and "from=2026-10-01" in seen[0]


def _engine(tmp_path, rows):
    path = str(tmp_path / "m.db")
    con = sqlite3.connect(path)
    con.execute(M.DDL)
    con.executemany("INSERT INTO moex_macro VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return create_engine("sqlite:///" + path)


def _frame(n=60):
    d = pd.date_range("2026-01-05", periods=n, freq="B")
    return pd.DataFrame({"Date": d, "close": np.linspace(100, 110, n)})


def _rows(days, rvi=None):
    out = []
    for i, d in enumerate(days):
        day = d.strftime("%Y-%m-%d")
        out += [(day, "RVI", None, None, None, (rvi or {}).get(i, 20.0 + i)),
                (day, "RGBI", None, None, None, 110.0 + 0.1 * i),
                (day, "CNYRUB", None, None, None, 11.0 + 0.01 * i)]
    return out


def test_moex_names_get_the_gauges_as_of_their_date_and_nothing_from_later(tmp_path):
    df = _frame()
    days = list(df["Date"])
    out = F.add_moex_macro_features(df.copy(), "sber", _engine(tmp_path, _rows(days[:50])))
    cols = F._MOEX_MACRO_FEATURES
    assert not out[cols].isna().any().any()
    assert out["ru_rvi"].iloc[10] == 30.0 and out["ru_has"].iloc[10] == 1.0
    assert np.isclose(out["ru_rvi_chg5"].iloc[10], np.log(30.0 / 25.0))
    assert out["ru_rgbi_chg20"].iloc[5] == 0.0 and out["ru_rgbi_chg20"].iloc[30] != 0.0
    # a gap of more than a week is not bridged: stale gauges read as missing
    assert out["ru_has"].iloc[49] == 1.0 and out["ru_has"].iloc[59] == 0.0
    assert out["ru_rvi"].iloc[59] == 0.0
    # a LATER value must not move an earlier row (no look-ahead)
    (tmp_path / "b").mkdir()
    out2 = F.add_moex_macro_features(df.copy(), "sber",
                                     _engine(tmp_path / "b", _rows(days[:50], {40: 90.0})))
    assert np.allclose(out[cols].iloc[:40], out2[cols].iloc[:40])


def test_other_assets_and_an_empty_table_get_zeros(tmp_path):
    days = list(_frame()["Date"])
    for table, rows in (("aapl", _rows(days)), ("sber", [])):
        (tmp_path / table).mkdir()
        out = F.add_moex_macro_features(_frame(), table, _engine(tmp_path / table, rows))
        assert (out[F._MOEX_MACRO_FEATURES] == 0).all().all(), table


def test_the_gauges_are_not_in_the_production_feature_list():
    assert not set(F._MOEX_MACRO_FEATURES) & set(F.CANDIDATE_FEATURES_EXT)
