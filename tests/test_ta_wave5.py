"""Wave 5: patterns with the trend confirmed by volume and height, and family verdicts."""
import numpy as np
import pandas as pd

import ta_scan
from core.ta import evaluate as ev
from core.ta import signals
from tests.test_ta_wave4 import _frame, _legs


def test_volume_confirmed_variants_are_registered_and_need_volume():
    s = signals.SIGNALS["double_top_bottom_trend_long_vol"]
    assert s.family == "pattern" and s.needs_volume
    assert "double_top_bottom_trend_long_vol" in ta_scan.POOLED


def test_a_breakout_is_confirmed_by_volume_and_height():
    vol = np.r_[np.full(40, 100.0), 160.0]
    g = {"bar": 40, "target": 112.0, "level": 100.0}
    assert ev.confirmed(g, vol, atr=3.0)                        # 1.6x volume, 4 ATR tall
    assert not ev.confirmed(g, np.r_[np.full(40, 100.0), 140.0], atr=3.0)   # 1.4x volume
    assert not ev.confirmed(g, vol, atr=5.0)                    # 2.4 ATR tall
    assert not ev.confirmed(g, np.zeros(41), atr=3.0)           # no volume data


def _breakout_frame():
    path = [130] * 40 + list(np.linspace(130, 160, 220)) + _legs([160, 140, 152, 140.3, 165])
    d = _frame(path, wick=1.5)
    d["volume"] = 100.0
    return d


def test_the_volume_signal_fires_only_on_a_confirmed_breakout():
    fn = signals.SIGNALS["double_top_bottom_trend_long_vol"].fn
    plain = signals.SIGNALS["double_top_bottom_trend_long"].fn
    d_flat = _breakout_frame()
    hits = np.flatnonzero(plain(d_flat).to_numpy())
    assert len(hits) == 1 and (fn(d_flat) != 0).sum() == 0
    d_spike = _breakout_frame()
    d_spike.iloc[hits[0], d_spike.columns.get_loc("volume")] = 400.0
    assert np.flatnonzero(fn(d_spike).to_numpy()).tolist() == hits.tolist()


def _recs(key, mean, n, seed, start="2015-01-01", freq="D"):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n, freq=freq)
    side = -1 if "short" in key else 1
    return [(key, side, float(r), 0.0, False, 0.0, day) for r, day in zip(rng.normal(mean, 1.0, n), days)]


def test_family_rows_and_a_rare_member_proven_through_its_family():
    recs = []
    for k, name in enumerate(["double_top_bottom", "wedge", "triangle_symmetric", "head_shoulders"]):
        recs += _recs(f"{name}_trend_short", 0.15, 3000, k)
    # rare, spread over all dates, positive in both halves, own t 1.5: too thin alone
    recs += _recs("triple_top_bottom_trend_short", 0.15, 100, 9, freq="30D")
    stats = ev.pooled_patterns(recs)
    assert stats["family_trend_short"]["kind"] == "family"
    rows = [{"signal": k, **v} for k, v in stats.items()]
    ta_scan._prove_patterns(rows, 0.05)
    by = {r["signal"]: r for r in rows}
    assert by["family_trend_short"]["proven"]
    assert by["triple_top_bottom_trend_short"]["proven"] and by["triple_top_bottom_trend_short"]["proven_by"] == "family"
    assert by["wedge_trend_short"]["proven_by"] == "own"


def test_a_member_that_contradicts_its_family_is_not_carried():
    recs = []
    for k, name in enumerate(["double_top_bottom", "wedge", "triangle_symmetric", "head_shoulders"]):
        recs += _recs(f"{name}_trend_short", 0.15, 3000, k)
    recs += _recs("rectangle_trend_short", -0.10, 2000, 11)
    rows = [{"signal": k, **v} for k, v in ev.pooled_patterns(recs).items()]
    ta_scan._prove_patterns(rows, 0.05)
    assert not {r["signal"]: r for r in rows}["rectangle_trend_short"]["proven"]


def test_the_ta_tab_says_how_a_pattern_was_proven(monkeypatch):
    from fastapi.testclient import TestClient

    import webapp
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {
        "signals": [], "levels": [], "scanned_at": "x", "trend": [],
        "patterns": [{"signal": "triple_top_bottom_trend_short_vol", "label": "Triple top / bottom, short with the trend, volume-confirmed",
                      "kind": "pattern", "n": 300, "edge": 0.2, "edge0": 0.2, "edge1": 0.2, "hit": 0.3,
                      "placebo_hit": 0.25, "q": 0.2, "proven": 1, "proven_by": "family", "shrunk": 0.18}]})
    r = TestClient(webapp.app).get("/ta")
    assert "volume-confirmed" in r.text and "via family" in r.text


def test_a_noisy_member_with_a_negative_holdout_is_not_proven_via_its_family():
    recs = []
    for k, name in enumerate(["double_top_bottom", "wedge", "triangle_symmetric", "head_shoulders"]):
        recs += _recs(f"{name}_trend_short", 0.15, 3000, k)
    rng = np.random.default_rng(5)
    days = pd.date_range("2015-01-01", periods=100, freq="5D")
    vals = np.r_[rng.normal(0.6, 1.0, 70), rng.normal(-0.3, 1.0, 30)]     # good early, bad late
    recs += [("cup_handle_trend_short", -1, float(v), 0.0, False, 0.0, d) for v, d in zip(vals, days)]
    stats = ev.pooled_patterns(recs)
    rows = [{"signal": k, **v} for k, v in stats.items()]
    ta_scan._prove_patterns(rows, 0.05)
    assert not {r["signal"]: r for r in rows}["cup_handle_trend_short"]["proven"]


def test_volume_rows_are_judged_on_the_period_after_the_filter_was_chosen():
    early = pd.date_range("2015-01-01", periods=2000, freq="D")
    late = pd.date_range(ev.VOL_CHOSEN_BEFORE, periods=1000, freq="D")
    rng = np.random.default_rng(1)
    recs = [("wedge_trend_short_vol", -1, float(v), 0.0, False, 0.0, d) for v, d in zip(rng.normal(0.4, 1, 2000), early)]
    recs += [("wedge_trend_short_vol", -1, float(v), 0.0, False, 0.0, d) for v, d in zip(rng.normal(0.0, 1, 1000), late)]
    st = ev.pooled_patterns(recs)["wedge_trend_short_vol"]
    assert st["p"] > 0.05 and st["n"] == 1000


def test_a_family_counts_one_breakout_once_when_several_shapes_share_it():
    day = pd.Timestamp("2020-01-01")
    recs = [(f"{n}_trend_long", 1, 0.5, 0.0, False, 0.0, day + pd.Timedelta(days=j), "AAA")
            for j in range(40) for n in ("double_top_bottom", "triangle_symmetric")]
    st = ev.pooled_patterns(recs)
    assert st["family_trend_long"]["n"] == 40 and st["double_top_bottom_trend_long"]["n"] == 40


def test_a_volume_row_is_proven_on_its_holdout_alone():
    late = pd.date_range(ev.VOL_CHOSEN_BEFORE, periods=1500, freq="D")
    rng = np.random.default_rng(2)
    recs = [("double_top_bottom_trend_long_vol", 1, float(v), 0.0, False, 0.0, d)
            for v, d in zip(rng.normal(0.25, 1, 1500), late)]
    recs += _recs("double_top_bottom_trend_long", 0.0, 3000, 3)
    rows = [{"signal": k, **v} for k, v in ev.pooled_patterns(recs).items()]
    ta_scan._prove_patterns(rows, 0.05)
    r = {x["signal"]: x for x in rows}["double_top_bottom_trend_long_vol"]
    assert r["proven"] and r["proven_by"] == "own"
