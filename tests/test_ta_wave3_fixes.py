"""Findings of the wave-3 review: async closes, stale breaks, harmonics, TD, /ta counts."""
import sqlite3
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from core.ta import live, patterns, signals
from core.ta.bench import benchmark_of
from tests.test_ta_signals import _ohlcv


def _frame(path, wick=0.2):
    c = pd.Series(path, dtype=float, index=pd.bdate_range("2019-01-01", periods=len(path)))
    return signals.prepare(pd.DataFrame({"open": c, "high": c + wick, "low": c - wick,
                                         "close": c, "volume": 1.0}))


def _legs(points, step=1.0):
    out = []
    for a, b in pairwise(points):
        n = max(2, int(abs(b - a) / step))
        out.extend(np.linspace(a, b, n, endpoint=False))
    out.append(points[-1])
    return out


@pytest.mark.parametrize("asset", ["NIKKEI", "HANGSENG", "KOSPI", "ASX200", "NIFTY", "SHANGHAI"])
def test_markets_closing_before_the_benchmark_get_none(asset):
    assert benchmark_of(asset) is None


def test_a_break_already_done_at_confirmation_does_not_fire():
    # the last shoulder collapses in one bar straight through the neckline (108)
    path = [100] * 40 + _legs([100, 120, 108, 130, 108, 120]) + [96.0] * 6
    out = patterns.swing_shapes(_frame(path))["head_shoulders"]
    assert not out.any()


def test_a_bullish_gartley_fires_long_at_the_d_confirmation():
    path = [130] * 40 + _legs([130, 100, 130, 111.46, 120, 106.42, 125])
    out = patterns.swing_shapes(_frame(path))["harmonic_gartley"]
    assert (out == 1).sum() == 1 and (out == -1).sum() == 0


def test_td_countdown_fires_only_after_the_cancelling_setup():
    from core.ta.signals_structure import td_counts
    down = 100 - np.arange(14)
    up = down[-1] + np.arange(1, 14)
    down2 = up[-1] - np.arange(1, 30)
    c = np.r_[np.full(5, 100.0), down, up, down2].astype(float)
    _, cd = td_counts(c, c - 0.5, c + 0.5)
    assert np.flatnonzero(cd).tolist() == [55]


def test_universe_summary_counts_assets_not_rows(tmp_path):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ta_signal_stats (asset, signal, family, horizon, n, hits, bar, p, q, n0, "
                "hits0, drift0, need0, lower0, pass0, n1, hits1, drift1, need1, lower1, pass1, proven, scanned_at)")
    con.execute("CREATE TABLE ta_level_stats (asset, kind, horizon, n, held, placebo, p, q, n0, held0, "
                "placebo0, lower0, pass0, n1, held1, placebo1, lower1, pass1, proven, scanned_at)")
    for h, lo in ((1, 0.60), (5, 0.70)):
        con.execute("INSERT INTO ta_signal_stats (asset, signal, family, horizon, n, hits, bar, lower1, "
                    "proven, scanned_at) VALUES ('COIN','rsi_2','oscillator',?,100,80,0.55,?,1,'t')", (h, lo))
    con.commit()
    con.close()
    row = live.universe_summary(path)["signals"][0]
    assert row["proven"] == 1 and row["best"][0] == "COIN:5"


def test_overlay_draws_recent_events_of_a_proven_signal():
    ov = live.overlay_for(_ohlcv(n=600), has_volume=True, proven={"rsi_14"})
    assert ov["events"] and all(e["label"].startswith("RSI(14)") for e in ov["events"])
