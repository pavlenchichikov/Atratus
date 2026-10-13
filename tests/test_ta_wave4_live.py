"""Wave 4 on screen: the card's trend systems, the TA tab's pooled tables, the ticket's evidence."""
import sqlite3

import pytest

import performance_tracker as pt
import ta_scan
from core import recommendation
from core.ta import live
from tests.test_ta_wave4 import CRYPTO6, _trending_db


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = str(tmp_path / "market.db")
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    return path


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    path = _trending_db(tmp_path_factory.mktemp("w4"), CRYPTO6)
    ta_scan.scan(path, assets=CRYPTO6, horizons=[5], holds={})
    return path


def test_the_card_lists_every_trend_system_with_its_state_and_class_verdict(scanned):
    rows = live.trend_panel("ETH", scanned)
    names = {r["system"] for r in rows}
    assert {"donchian_55_20", "filter_sma200", "tsmom_12m"} <= names
    d = next(r for r in rows if r["system"] == "donchian_55_20")
    assert d["scope"] == "CRYPTO" and d["proven"] and d["side"] in (-1, 0, 1)
    assert d["sharpe"] is not None and d["bench"] is not None
    if d["side"]:
        assert d["since"] and d["exit"] is not None


def test_the_ta_summary_carries_the_trend_and_pattern_tables(scanned):
    s = live.universe_summary(scanned)
    assert any(r["scope"] == "CRYPTO" and r["system"] == "donchian_55_20" for r in s["trend"])
    assert "patterns" in s


def test_a_pooled_row_with_a_bad_live_record_is_not_suspended(db):
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, "
                "n0, hits0, drift0, need0, lower0, pass0, n1, hits1, drift1, need1, lower1, pass1, "
                "proven, scope, evidence, scanned_at)")
    con.execute("INSERT INTO ta_signal_stats (asset, signal, family, horizon, n, hits, bar, q, "
                "drift0, drift1, proven, scope, evidence) VALUES "
                "('XX', 'trend_donchian_55_20', 'system', 20, 40, 15, NULL, 0.01, 0.5, 0.5, 1, "
                "'CRYPTO', 'CRYPTO Sharpe 0.83 against buy and hold 0.70')")
    con.commit()
    con.close()
    rows = [{"date": "2026-01-%02d" % (k + 1), "asset": "XX", "signal": "trend_donchian_55_20",
             "side": 1, "horizon": 20} for k in range(31)]
    pt.log_ta_events(rows)
    with sqlite3.connect(db) as c:
        c.execute("UPDATE ta_signal_log SET actual_ret = -0.01, correct = 0")
    ev = live.proven_events(db)["XX"][0]
    assert ev["evidence"].startswith("CRYPTO Sharpe")


def test_the_ticket_quotes_the_pooled_evidence():
    head, reason, _side, hold = recommendation.ta_headline([{
        "signal": "trend_donchian_55_20", "label": "Donchian 55/20 breakout", "side": 1,
        "horizon": 20, "hit": 0.38, "n": 40, "bar": None, "drift": 0.5, "q": 0.01,
        "evidence": "CRYPTO Sharpe 0.83 against buy and hold 0.70"}])
    assert head == "ENTER LONG" and hold == 20
    assert "Donchian 55/20 breakout" in reason and "Sharpe 0.83" in reason and "needs" not in reason
    assert recommendation.RULE_VERSION == "rec-v3"

