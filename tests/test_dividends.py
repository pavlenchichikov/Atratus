"""Dividend calendar (div_calendar.py) and its radar use (core/dividends.py):
the ex-day must be called SELL, and a RU BUY held for a few sessions after it."""

import sqlite3

import div_calendar
from core import dividends


def _db(rows):
    con = sqlite3.connect(":memory:")
    con.execute(div_calendar.DDL)
    con.executemany("INSERT INTO dividends VALUES (?,?,?,?,?,?)", rows)
    return con


DOHOD = """<table><tr><th>a</th><th>b</th><th>c</th><th>d</th></tr>
<tr><td></td><td>20.07.2099 (forecast)</td><td></td><td>44.5</td></tr>
<tr><td>01.06.2099</td><td>10.07.2099</td><td>2099</td><td>40.0</td></tr>
<tr><td>22.04.2025</td><td>18.07.2025</td><td>2025</td><td>34.84</td></tr>
<tr><td>16.04.2019</td><td>13.06.2019</td><td>2019</td><td>16.00</td></tr>
</table>"""


def test_parse_dohod_maps_registry_to_ex_date():
    rows = div_calendar.parse_dohod(DOHOD, "SBER", today="2026-10-20")
    got = {r[1]: (r[2], r[4]) for r in rows}
    assert "2099-07-20" not in got and len(rows) == 3          # forecast skipped
    assert got["2099-07-10"] == (40.0, "announced")
    assert got["2025-07-18"] == (34.84, "paid")                # T+1: the registry date
    assert got["2019-06-12"] == (16.0, "paid")                 # T+2: the day before


def test_ex_day_is_sell():
    con = _db([("SBER", "2025-07-18", 34.84, None, "paid", "t")])
    sig, why = dividends.override("SBER", "2025-07-17", 327.0, "BUY", con, session="2025-07-18")
    assert sig == "SELL" and "2025-07-18" in why and "-10.7%" in why


def test_small_dividend_and_switch_leave_the_call(monkeypatch):
    con = _db([("KO", "2026-12-01", 0.10, None, "expected", "t")])
    assert dividends.override("KO", "2026-11-30", 70.0, "BUY", con, session="2026-12-01") is None
    con = _db([("KO", "2026-12-01", 0.53, None, "expected", "t")])
    assert dividends.override("KO", "2026-11-30", 70.0, "BUY", con, session="2026-12-01")[0] == "SELL"
    monkeypatch.setenv("GTRADE_DIV_EXDAY_SELL", "0")
    assert dividends.override("KO", "2026-11-30", 70.0, "BUY", con, session="2026-12-01") is None


def test_buy_held_after_a_big_ru_ex_day_only():
    con = _db([("SBER", "2025-07-18", 34.84, None, "paid", "t"),
               ("KO", "2025-07-18", 3.0, None, "paid", "t")])
    for ses, held in (("2025-07-21", True), ("2025-07-24", True), ("2025-07-25", False)):
        got = dividends.override("SBER", "2025-07-20", 309.0, "BUY", con, session=ses)
        assert (got is not None and got[0] == "WAIT") == held, ses
    assert dividends.override("SBER", "2025-07-20", 309.0, "SELL", con, session="2025-07-21") is None
    assert dividends.override("KO", "2025-07-20", 60.0, "BUY", con, session="2025-07-21") is None
