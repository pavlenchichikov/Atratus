import datetime
import json

from core.analyst import agent, hunt, tools

TODAY = datetime.date(2026, 9, 29)


def _csv(last="2026-09-28"):
    return "date,close\n2026-09-26,10.5\n2026-09-27,10.7\n%s,10.9\n" % last


def test_parse_rows_reads_csv_json_and_moex_iss_but_not_html():
    assert len(hunt.parse_rows(_csv())) == 3
    assert hunt.parse_rows(json.dumps([{"date": "2026-09-28", "v": 1}]))[0]["v"] == 1
    iss = {"history": {"columns": ["TRADEDATE", "CLOSE"],
                       "data": [["2026-09-28", 300.1]]}}
    assert hunt.parse_rows(json.dumps(iss)) == [{"TRADEDATE": "2026-09-28", "CLOSE": 300.1}]
    assert hunt.parse_rows("<html><body>Not found, sorry</body></html>") == []


def _cand(url="https://iss.moex.com/x/{secid}.csv", freq="daily"):
    return {"name": "moex_hist", "url_template": url, "format": "csv",
            "fields": "date,close", "frequency": freq, "symbol_kind": "secid"}


def test_verify_accepts_fresh_rows_and_rejects_the_rest():
    ok, why, sample = hunt.verify(_cand(), lambda url: _csv(), asset="SBER", today=TODAY)
    assert ok, why
    assert sample
    cases = [
        (lambda url: "date,close\n2026-07-29,1\n2026-07-30,1\n2026-08-01,2\n", _cand(), "stale"),
        (lambda url: "a,b\nx,1\nz,2\nq,3\n", _cand(), "date"),
        (lambda url: "<html>error page</html>", _cand(), "rows"),
        (lambda url: _csv(), _cand("https://www.tipranks.com/{ticker}"), "opinion"),
        (lambda url: 1 / 0, _cand(), "fetch"),
    ]
    for fetch, cand, word in cases:
        ok, why, _ = hunt.verify(cand, fetch, asset="SBER", today=TODAY)
        assert not ok and word in why, (word, why)
    ok, _, _ = hunt.verify(_cand(freq="monthly"),
                           lambda url: "date,close\n2026-07-01,1\n2026-08-01,1\n2026-09-01,2\n",
                           asset="SBER", today=TODAY)
    assert ok


def test_symbols_follow_the_template_kind():
    assert hunt.symbol("AAPL", "ticker") == "AAPL"
    assert hunt.symbol("BTC", "pair") == "BTCUSDT"
    assert hunt.symbol("SBER", "secid") == "SBER"
    assert hunt.market_of("EURUSD") == "fx"
    assert hunt.market_of("AAPL") == "us"


def test_registry_round_trip(tmp_path):
    db = str(tmp_path / "m.db")
    hunt.save({**_cand(), "market": "ru"}, "claude-code:opus", "sample", db_path=db)
    rows = hunt.listing(db_path=db)
    assert rows[0]["name"] == "moex_hist" and rows[0]["status"] == "verified"
    hunt.set_status("moex_hist", "off", db_path=db)
    assert hunt.listing(market="ru", status="verified", db_path=db) == []


def test_raw_source_lists_then_reads_with_the_asset_symbol(tmp_path, monkeypatch):
    db = str(tmp_path / "m.db")
    monkeypatch.setattr(hunt, "DB_PATH", db)
    hunt.save({**_cand(), "market": "ru"}, "ollama", "s", db_path=db)
    seen = []
    monkeypatch.setattr(tools, "_get", lambda url, headers=None: seen.append(url) or _csv())
    listed = tools.call({"tool": "raw_source", "args": {}}, asset="SBER")["result"]
    assert [s["name"] for s in listed] == ["moex_hist"]
    rows = tools.call({"tool": "raw_source", "args": {"name": "moex_hist"}},
                      asset="SBER")["result"]
    assert seen == ["https://iss.moex.com/x/SBER.csv"] and rows[-1]["close"] == "10.9"


def test_ask_json_runs_a_tool_round_then_validates(monkeypatch):
    monkeypatch.setattr(tools, "_get", lambda url, headers=None: _csv())
    replies = [json.dumps({"tools": [{"tool": "web_fetch",
                                      "args": {"url": "https://x.org/a.csv"}}]}),
               "not json", json.dumps({"sources": [1]})]
    prompts = []

    def call(p):
        prompts.append(p)
        return replies.pop(0)

    log = []
    out = agent.ask_json("find", call, lambda o: o.get("sources") if isinstance(o, dict)
                         else None, tool_calls=log)
    assert out == [1] and log[0]["tool"] == "web_fetch"
    assert "2026-09-28,10.9" in prompts[1]


def test_hunt_saves_only_the_verified(tmp_path):
    db = str(tmp_path / "m.db")
    reply = json.dumps({"sources": [_cand(), {**_cand(), "name": "bad",
                                              "url_template": "https://zacks.com/{ticker}"}]})
    report = hunt.run("ru", lambda p: reply, fetch=lambda url: _csv(), brain="test",
                      db_path=db, today=TODAY, log=lambda s: None)
    assert [r["name"] for r in hunt.listing(db_path=db)] == ["moex_hist"]
    assert any("bad" in line for line in report)


def test_world_bank_shape_reads_the_rows_not_the_metadata():
    wb = [{"page": 1, "lastupdated": "2026-07-13"},
          [{"date": "2025", "value": 2.1}, {"date": "2024", "value": 2.8}]]
    assert hunt.parse_rows(json.dumps(wb)) == wb[1]


def test_a_single_row_reply_is_too_few_to_trust():
    ok, why, _ = hunt.verify(_cand(), lambda url: "date,close\n2026-09-28,1\n",
                             asset="SBER", today=TODAY)
    assert not ok and "few" in why


def test_raw_source_returns_the_newest_rows_even_when_the_feed_is_newest_first(
        tmp_path, monkeypatch):
    db = str(tmp_path / "m.db")
    monkeypatch.setattr(hunt, "DB_PATH", db)
    hunt.save({**_cand(), "market": "ru"}, "x", "s", db_path=db)
    desc = "date,close\n" + "\n".join("2026-09-%02d,%d" % (d, d) for d in range(28, 0, -1))
    monkeypatch.setattr(tools, "_get", lambda url, headers=None: desc)
    rows = tools.call({"tool": "raw_source", "args": {"name": "moex_hist"}},
                      asset="SBER")["result"]
    assert rows[-1]["date"] == "2026-09-28" and rows[0]["date"] == "2026-09-01"


def _ms(day):
    return int(datetime.datetime(day.year, day.month, day.day,
                                 tzinfo=datetime.timezone.utc).timestamp() * 1000)  # noqa: UP017


def test_a_long_number_is_not_read_as_a_date():
    # CFTC's id 260804043602F was year 2608, Binance's 7690878701.5 year 7690: both "fresh"
    rows = [{"id": "260804043602F", "report_date": "2026-09-%02d" % d, "oi": "7690878701.5"}
            for d in (22, 25, 28)]
    assert hunt._date_key(rows) == "report_date"
    ok, why, _ = hunt.verify(_cand(), lambda url: json.dumps([{k: r[k] for k in ("id", "oi")}
                                                              for r in rows]),
                             asset="SBER", today=TODAY)
    assert not ok and "date" in why


def test_epoch_timestamps_are_dates():
    # blockchain.com's 1791072000 (seconds) read as 1791-07-20 and failed as stale
    days = [TODAY - datetime.timedelta(days=d) for d in (3, 2, 1)]
    ms = [{"timestamp": _ms(d), "sumOpenInterest": "94276.1"} for d in days]
    ok, why, _ = hunt.verify(_cand(), lambda url: json.dumps(ms), asset="SBER", today=TODAY)
    assert ok, why
    sec = {"values": [{"x": _ms(d) // 1000, "y": 7.1e8} for d in days]}
    ok, why, _ = hunt.verify(_cand(), lambda url: json.dumps(sec), asset="SBER", today=TODAY)
    assert ok, why
    old = [{"timestamp": _ms(datetime.date(2026, 7, 1)), "v": 1}] * 3
    ok, why, _ = hunt.verify(_cand(), lambda url: json.dumps(old), asset="SBER", today=TODAY)
    assert not ok and "stale" in why


def test_rows_of_arrays_are_rows():
    # Binance klines: [[open time ms, open, high, low, close, ...], ...]
    days = [TODAY - datetime.timedelta(days=d) for d in (3, 2, 1)]
    kl = [[_ms(d), "100.0", "110.0", "95.0", "105.0", "12.5"] for d in days]
    rows = hunt.parse_rows(json.dumps(kl))
    assert len(rows) == 3 and rows[0]["4"] == "105.0"
    ok, why, _ = hunt.verify(_cand(), lambda url: json.dumps(kl), asset="SBER", today=TODAY)
    assert ok, why


def test_a_csv_without_a_header_row_is_refused():
    # CFTC f_disagg.txt: the first data row (wheat) became the column names
    text = ('"WHEAT - CBT",261013,2026-10-13,001602,506774\n'
            '"GOLD - COMEX",261013,2026-10-13,088691,412000\n'
            '"SILVER - COMEX",261013,2026-10-13,084691,150000\n'
            '"COPPER - COMEX",261013,2026-10-13,085692,210000\n')
    assert hunt.parse_rows(text) == []
    ok, why, _ = hunt.verify(_cand(), lambda url: text, asset="SBER", today=TODAY)
    assert not ok and "header" in why


CBR_XML = ('<?xml version="1.0" encoding="windows-1251"?><ValCurs ID="R01235" '
           'DateRange1="25.09.2026" DateRange2="28.09.2026" name="Foreign Currency Market Dynamic">'
           + "".join('<Record Date="%02d.09.2026" Id="R01235"><Nominal>1</Nominal>'
                     '<Value>83,%04d</Value></Record>' % (d, d) for d in (25, 26, 27, 28))
           + "</ValCurs>")
SDMX_XML = ('<message:GenericData xmlns:message="m" xmlns:generic="g"><message:DataSet>'
            '<generic:Series>'
            + "".join('<generic:Obs><generic:ObsDimension value="2026-09-%02d"/>'
                      '<generic:ObsValue value="1.16%02d"/></generic:Obs>' % (d, d)
                      for d in (25, 26, 28))
            + "</generic:Series></message:DataSet></message:GenericData>")


def test_xml_records_are_rows():
    rows = hunt.parse_rows(CBR_XML)
    assert len(rows) == 4 and rows[-1] == {"Date": "28.09.2026", "Id": "R01235",
                                           "Nominal": "1", "Value": "83,0028"}
    assert hunt._as_date("28.09.2026") == datetime.date(2026, 9, 28)
    ok, why, _ = hunt.verify(_cand(), lambda url: CBR_XML, asset="SBER", today=TODAY)
    assert ok, why
    # SDMX (ECB, Bundesbank): the value sits in an attribute of an empty element
    rows = hunt.parse_rows(SDMX_XML)
    assert rows[0] == {"ObsDimension": "2026-09-25", "ObsValue": "1.1625"}
    ok, why, _ = hunt.verify(_cand(), lambda url: SDMX_XML, asset="SBER", today=TODAY)
    assert ok, why


def test_html_and_entity_tricks_are_not_xml_rows():
    assert hunt.parse_rows("<!DOCTYPE html><html><body><p>1</p><p>2</p><p>3</p></body></html>") == []
    bomb = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa">]><r><x>&a;</x><x>1</x><x>2</x></r>'
    assert hunt.parse_rows(bomb) == []
    assert hunt.parse_rows("<r><broken></r>") == []


def test_date_range_placeholders():
    url = hunt.fill("https://x/?a={from_dmy}&b={date_dmy}&c={from}&d={date}", None, "none", TODAY)
    assert url == "https://x/?a=01/07/2026&b=29/09/2026&c=2026-07-01&d=2026-09-29"


def test_a_failed_fetch_names_its_http_status():
    class Resp:
        status_code = 404

    def fetch(url):
        exc = OSError("404 Client Error")
        exc.response = Resp()
        raise exc

    ok, why, _ = hunt.verify(_cand(), fetch, asset="SBER", today=TODAY)
    assert not ok and "HTTP 404" in why


def test_failed_candidates_go_back_to_the_brain_for_replacements(tmp_path):
    db = str(tmp_path / "m.db")
    bad = {**_cand("https://made.up/{secid}.csv"), "name": "guess"}
    good = {**_cand(), "name": "fixed"}
    replies = [json.dumps({"sources": [bad]}), json.dumps({"sources": [good]})]
    prompts = []

    def call(p):
        prompts.append(p)
        return replies.pop(0) if replies else json.dumps({"sources": [good]})

    def fetch(url):
        if "made.up" in url:
            raise OSError("no route")
        return _csv()

    report = hunt.run("ru", call, fetch=fetch, brain="t", db_path=db, today=TODAY, log=lambda s: None)
    assert [r["name"] for r in hunt.listing(db_path=db)] == ["fixed"]
    retry = next(p for p in prompts if "made.up" in p)
    assert "fetch failed" in retry and "web_fetch" in retry
    assert any(line.startswith("KEPT fixed") for line in report)
    assert len([p for p in prompts if "failed the automatic check" in p]) == 1   # nothing left to fix
