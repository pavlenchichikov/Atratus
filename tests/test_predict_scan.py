"""The radar scores assets in several processes and journals in one: results come back in
the order asked, TA events ride along with each result, and a network is run by a direct
call."""
import numpy as np
import pytest


def test_a_network_is_run_by_a_direct_call_not_predict():
    from core import scoring

    class Net:
        def __call__(self, x, training=None):
            assert training is False and x.dtype == np.float32 and x.shape == (1, 4, 3)
            return np.array([[0.7]], dtype="float32")

        def predict(self, *a, **k):
            raise AssertionError("predict builds a tf.data pipeline for every loaded model")
    assert scoring._forward(Net(), np.zeros((1, 4, 3))) == pytest.approx(0.7)


def test_ta_rows_cover_each_event_once_per_scanned_horizon():
    predict = pytest.importorskip("predict")
    rows = predict._ta_rows({"BTC": [("rsi_14", 1), ("wedge_trend_long", 1)], "SBER": [("rsi_14", -1)],
                             "GONE": [("rsi_14", 1)]},
                            {"BTC": "2026-10-13", "SBER": "2026-10-13"}, {"BTC": {5, 1}})
    assert len(rows) == 2 * 2 + 3 and {r["asset"] for r in rows} == {"BTC", "SBER"}
    assert [r["horizon"] for r in rows if r["asset"] == "BTC" and r["signal"] == "rsi_14"] == [1, 5]
    assert {r["horizon"] for r in rows if r["asset"] == "SBER"} == {1, 5, 20}
    assert all(r["date"] == "2026-10-13" for r in rows)


def test_the_scan_keeps_the_order_and_attaches_ta_events(monkeypatch):
    predict = pytest.importorskip("predict")
    monkeypatch.setattr(predict, "_SCAN_STATE", {"registry": {}, "thresholds": {}})
    monkeypatch.setattr(predict, "_predict_asset",
                        lambda name, reg, thr: None if name == "BAD" else {"sig": "WAIT", "bar_date": "2026-10-13"})
    monkeypatch.setattr(predict, "_ta_events", lambda name, day: [(name.lower(), 1)])
    got = list(predict._scan(["B", "BAD", "A"], jobs=1))
    assert [n for n, _ in got] == ["B", "BAD", "A"] and got[1][1] is None
    assert got[0][1]["ta_events"] == [("b", 1)]
    # too few assets to be worth starting processes: the same in-process path
    assert [n for n, _ in predict._scan(["B", "A"], jobs=4)] == ["B", "A"]


def test_shared_tables_are_read_once_per_run_when_asked(monkeypatch):
    import pandas as pd

    from core import features
    calls = []

    def fake(sql, engine, **kw):
        calls.append(sql)
        return pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
    monkeypatch.setattr(features.pd, "read_sql", fake)
    monkeypatch.setattr(features, "_SHARED", None)
    features._read_shared("SELECT Date, Close FROM vix", None)
    features._read_shared("SELECT Date, Close FROM vix", None)
    assert len(calls) == 2                              # off by default: training reads as it did
    features.cache_shared_reads()
    a = features._read_shared("SELECT Date, Close FROM vix", None)
    a.iloc[0, 0] = 99.0                                 # a caller's change must not reach the next
    b = features._read_shared("SELECT Date, Close FROM vix", None)
    assert len(calls) == 3 and b.iloc[0, 0] == 1.0
