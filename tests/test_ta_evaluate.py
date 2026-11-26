"""Signal proof: a real edge is proven; chance, drift and many random tries are not."""
import numpy as np
import pandas as pd

from core.ta import evaluate as ev
from tests.test_ta_signals import _ohlcv


def _walk(n=6000, drift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))


def test_thin_keeps_one_event_per_horizon():
    assert ev.thin([0, 1, 2, 5, 6, 12], 5) == [0, 5, 12]


def test_a_planted_edge_is_proven():
    c = _walk()
    nxt = np.sign(np.r_[c[5:] - c[:-5], np.zeros(5)])
    rng = np.random.default_rng(1)
    side = np.where(rng.random(len(c)) < 0.05, np.where(rng.random(len(c)) < 0.8, nxt, -nxt), 0)
    s = ev.signal_stats(c, side.astype(int), h=5, cost=0.0)
    assert s["pass0"] and s["pass1"] and s["p"] < 1e-6


def test_a_random_signal_is_not_proven():
    c = _walk(seed=2)
    rng = np.random.default_rng(3)
    side = np.where(rng.random(len(c)) < 0.05, rng.choice([-1, 1], len(c)), 0)
    s = ev.signal_stats(c, side, h=5, cost=0.0)
    assert not (s["pass0"] and s["pass1"])


def test_riding_the_drift_is_not_proven():
    c = _walk(drift=0.002, seed=4)                  # rises most of the time
    rng = np.random.default_rng(5)
    side = np.where(rng.random(len(c)) < 0.05, 1, 0)  # always long, no skill
    s = ev.signal_stats(c, side, h=5, cost=0.0)
    assert s["hits"] / s["n"] > 0.6 and not (s["pass0"] and s["pass1"])


def test_too_few_events_fail():
    c = _walk()
    side = np.zeros(len(c), dtype=int)
    side[[100, 4000]] = 1
    s = ev.signal_stats(c, side, h=5, cost=0.0)
    assert s["n0"] < 30 and not s["pass0"]


def test_bh_removes_chance_winners_among_many_random_signals():
    rng = np.random.default_rng(6)
    p = list(rng.random(1000)) + [1e-9]
    q = ev.bh(p, 0.05)
    assert sum(x <= 0.05 for x in q) == 1 and q[-1] <= 0.05

def test_level_outcome_held_broken_and_untouched():
    H = np.array([101, 100.2, 101.5, 102.0])
    L = np.array([99, 99.8, 99.9, 101.0])
    C = np.array([100, 100.0, 101.2, 101.8])
    assert ev.level_outcome(1, 99.9, 1.0, H, L, C, 0, 3) == (True, True)
    C2 = np.array([100, 99.0, 98.5, 98.0])
    L2 = np.array([99, 98.9, 98.0, 97.5])
    assert ev.level_outcome(1, 99.9, 1.0, H, L2, C2, 0, 3) == (True, False)
    assert ev.level_outcome(1, 90.0, 1.0, H, L, C, 0, 3) == (False, None)


def test_a_meaningless_level_is_not_proven():
    df = _ohlcv(n=3000, seed=7)
    c = df["close"].to_numpy()
    fake = [[float(x) * 0.99, float(x) * 1.01] for x in c]       # close +/- 1%, no meaning
    s = ev.level_stats(df, fake, h=5)
    assert not (s["pass0"] and s["pass1"])


def test_a_planted_level_is_proven():
    rng = np.random.default_rng(8)
    n = 3000
    c = np.empty(n)
    c[0] = 100.0
    for i in range(1, n):                          # 95 is a floor; the price hovers near 97
        step = rng.normal(0, 0.8) - 0.08 * (c[i - 1] - 96.5)
        c[i] = c[i - 1] + step if c[i - 1] + step > 95.2 else 95.2 + abs(step)
    df = pd.DataFrame({"open": c, "high": c + 0.4, "low": np.maximum(c - 1.0, 95.0),
                       "close": c, "volume": 1.0}, index=pd.bdate_range("2010-01-01", periods=n))
    s = ev.level_stats(df, [[95.0]] * n, h=5)
    assert s["n"] > 60 and s["held"] / s["n"] > s["placebo"]
    assert s["pass0"] and s["pass1"] and s["p"] < 0.01


def test_the_placebo_is_matched_to_the_level_distance():
    df = _ohlcv(n=6000, seed=11)
    from core.ta.indicators import atr
    a = atr(df["high"], df["low"], df["close"]).to_numpy()
    c = df["close"].to_numpy()
    lv = [[] if np.isnan(a[i]) else [float(c[i] - 0.30 * a[i])] for i in range(len(c))]
    s = ev.level_stats(df, lv, h=5)
    assert s["n"] > 300 and abs(s["held"] / s["n"] - s["placebo"]) < 0.04


def test_vectorized_placebo_matches_scalar_level_outcome():
    df = _ohlcv(n=400, seed=19)
    H, L, C, A = ev.level_arrays(df)
    for h in (1, 5, 20):
        vec = ev.placebo_rates(H, L, C, A, h, 0, len(C))
        held, touched = {}, {}
        for t in ev._samples(0, len(C), h):
            if np.isnan(A[t]):
                continue
            for b in range(1, ev.N_BUCKETS + 1):
                for side in (1, -1):
                    lvl = C[t] - side * (b - 0.5) * ev.BUCKET * A[t]
                    tch, hld = ev.level_outcome(side, lvl, A[t], H, L, C, t, h)
                    if tch:
                        touched[(side, b)] = touched.get((side, b), 0) + 1
                        held[(side, b)] = held.get((side, b), 0) + int(bool(hld))
        ref = {k: held.get(k, 0) / v for k, v in touched.items() if v}
        assert vec == ref
