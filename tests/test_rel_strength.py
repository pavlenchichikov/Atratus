import sqlite3

import pandas as pd
import pytest

from core import rel_strength as rs
from core import ru_value


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(ru_value, "fetch", lambda con, assets, **kw: 0)


def _db(tmp_path, n=9, after=None):
    """n assets, asset k gaining k% a month for 13 months to 2026-09; in 2026-10 each
    moves by after(k) (default flat)."""
    path = str(tmp_path / "m.db")
    days = pd.bdate_range("2025-08-01", "2026-10-30")
    with sqlite3.connect(path) as con:
        for k in range(n):
            closes = []
            for d in days:
                months = (d.year - 2025) * 12 + d.month - 8
                c = 100 * (1 + k / 100) ** min(months, 14)
                if d >= pd.Timestamp("2026-10-01") and after:
                    c *= 1 + after(k)
                closes.append((str(d.date()), c))
            con.execute(f'CREATE TABLE "a{k}" (Date TEXT, close REAL)')
            con.executemany(f'INSERT INTO "a{k}" VALUES (?, ?)', closes)
    return path, {f"A{k}": "RUS" for k in range(n)}


def test_ranks_by_the_year_skipping_the_last_month(tmp_path, monkeypatch):
    path, members = _db(tmp_path)
    monkeypatch.setattr(rs, "groups", lambda: members)
    with sqlite3.connect(path) as con:
        snap = {r["asset"]: r for r in rs.snapshot("2026-09", con)}
    assert snap["A8"]["rank"] == 1 and snap["A0"]["rank"] == 9
    assert sorted(a for a, r in snap.items() if r["third"] == "top") == ["A6", "A7", "A8"]
    assert sorted(a for a, r in snap.items() if r["third"] == "bottom") == ["A0", "A1", "A2"]
    # 2025-09 .. 2026-08 is 11 monthly steps of 8%
    assert abs(snap["A8"]["score"] - (1.08 ** 11 - 1)) < 1e-9


def test_record_once_and_paper_scores_the_top_third(tmp_path, monkeypatch):
    path, members = _db(tmp_path, after=lambda k: 0.10 if k >= 6 else 0.0)
    monkeypatch.setattr(rs, "groups", lambda: members)
    assert rs.record(path, today="2026-10-21") == ("2026-09", 9)
    assert rs.record(path, today="2026-10-21") == ("2026-09", 0)
    assert rs.latest(path)["A8"]["third"] == "top"
    rec = rs.paper(path, today="2026-11-02")
    (m,) = rec["months"]
    assert m["month"] == "2026-10" and not m["running"]
    # the top third gained ~10% on top of its own October trend, the group a third of that
    assert m["excess"] > 0.05
    assert rec["total"]["months"] == 1 and rec["total"]["wins"] == 1


def test_paper_sees_a_losing_top_third(tmp_path, monkeypatch):
    # positive control: the same record turns negative when the top third falls
    path, members = _db(tmp_path, after=lambda k: -0.10 if k >= 6 else 0.0)
    monkeypatch.setattr(rs, "groups", lambda: members)
    rs.record(path, today="2026-10-21")
    assert rs.paper(path, today="2026-11-02")["months"][0]["excess"] < 0


def test_a_small_group_is_not_ranked(tmp_path, monkeypatch):
    path, members = _db(tmp_path, n=rs.MIN_GROUP - 1)
    monkeypatch.setattr(rs, "groups", lambda: members)
    with sqlite3.connect(path) as con:
        assert rs.snapshot("2026-09", con) == []


def test_cheapness_lifts_a_cheap_laggard_in_rus(tmp_path, monkeypatch):
    path, members = _db(tmp_path)
    monkeypatch.setattr(rs, "groups", lambda: members)
    with sqlite3.connect(path) as con:
        ru_value._ensure(con)
        # A0 has the weakest year but is by far the cheapest; A1 is the dearest
        con.executemany("INSERT INTO sl_annual VALUES (?,?,?,?,?,?,?,?)",
                        [("A%d" % k, "2026-03-01", 0, None, 100.0, 0.1 if k == 0 else 10.0 - k, None,
                          "2026-10-21") for k in range(9)])
        # a report published after the ranking month must not count
        con.execute("INSERT INTO sl_annual VALUES ('A1', '2026-10-05', 1, NULL, 100, 0.01, NULL, '2026-10-21')")
        snap = {r["asset"]: r for r in rs.snapshot("2026-09", con)}
    assert snap["A0"]["value"] == 1.0
    assert snap["A0"]["third"] != "bottom"
    assert snap["A1"]["third"] == "bottom"
    assert snap["A8"]["third"] == "top"


def test_value_is_ignored_outside_rus(tmp_path, monkeypatch):
    path, members = _db(tmp_path)
    members = {a: "US STOCKS" for a in members}
    monkeypatch.setattr(rs, "groups", lambda: members)
    with sqlite3.connect(path) as con:
        snap = {r["asset"]: r for r in rs.snapshot("2026-09", con)}
    assert snap["A0"]["value"] is None and snap["A0"]["rank"] == 9


def test_parse_reads_report_dates_and_ltm():
    head = "".join("<td>%s</td>" % x for x in ("", "", "", "2021", "2022", "2023", "2024", "2025", "", "LTM"))

    def row(name, vals):
        return "<tr><td>%s</td><td></td><td></td>%s</tr>" % (name, "".join("<td>%s</td>" % v for v in vals))
    html = "<table><tr>%s</tr>%s%s%s</table>" % (
        head,
        row("Дата отчета", ["02.03.2022", "09.03.2023", "28.02.2024", "27.02.2025", "26.02.2026", "", "29.07.2026"]),
        row("Капитализация, млрд руб", ["6 606", "3 189", "6 132", "6 305", "6 782", "", "6 577"]),
        row("P/BV", ["1.17", "0.55", "0.93", "0.88", "0.81", "", "0.77"]))
    recs = ru_value.parse(html)
    assert recs[0]["rdate"] == "2022-03-02"
    assert recs[-1]["ltm"] == 1 and recs[0]["ltm"] == 0
    assert recs[0]["cap"] == 6606 and recs[-1]["pb"] == 0.77


def test_book_size_halves_when_ranges_double(tmp_path):
    path = str(tmp_path / "s.db")
    days = pd.bdate_range("2024-01-01", "2026-09-30")
    with sqlite3.connect(path) as con:
        for k in range(3):
            wide = [2.0 if d >= pd.Timestamp("2026-08-01") else 1.0 for d in days]
            con.execute(f'CREATE TABLE "u{k}" (Date TEXT, high REAL, low REAL, close REAL)')
            con.executemany(f'INSERT INTO "u{k}" VALUES (?,?,?,?)',
                            [(str(d.date()), 100 + w, 100 - w, 100.0) for d, w in zip(days, wide)])
        got = rs.book_size(con, {f"U{k}": "US STOCKS" for k in range(3)})
    # HAR's weights sum to 0.94, so a doubled range forecasts 2 ** 0.94 times wider
    from core.levels import HAR_WEIGHTS
    assert abs(got["US STOCKS"]["scale"] - 2 ** -sum(HAR_WEIGHTS)) < 0.005
