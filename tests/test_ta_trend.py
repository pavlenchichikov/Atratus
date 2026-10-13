"""Trend systems judged by money: positions, entries, pnl without look-ahead, pooled verdicts."""
import numpy as np
import pandas as pd

from core.ta import trend


def _close(values):
    return pd.Series(values, dtype=float, index=pd.bdate_range("2015-01-01", periods=len(values)))


def _walk(n=1500, mu=0.0, seed=0, vol=0.01):
    rng = np.random.default_rng(seed)
    return _close(100 * np.exp(np.cumsum(rng.normal(mu, vol, n))))


def test_donchian_enters_on_the_55_bar_high_and_exits_on_the_20_bar_low():
    c = _close(np.r_[np.full(60, 100.0), 101.0, np.full(30, 101.5), 100.5, np.full(10, 100.5)])
    pos = trend.positions(c, "donchian_55_20")
    assert pos.iloc[59] == 0 and pos.iloc[60] == 1
    assert pos.iloc[91] == 0          # below the 20-bar low (101.5), above the 55-bar low (100)
    assert (pos.iloc[91:] == 0).all()


def test_a_long_run_is_one_entry_event():
    c = _close(np.linspace(100, 200, 400))
    ev = trend.entries(trend.positions(c, "sma_50_200"))
    assert (ev != 0).sum() == 1 and ev[ev != 0].iloc[0] == 1


def test_tsmom_follows_the_sign_of_the_year():
    up = _close(np.linspace(100, 150, 300))
    down = _close(np.linspace(150, 100, 300))
    assert trend.positions(up, "tsmom_12m").iloc[-1] == 1
    assert trend.positions(down, "tsmom_12m").iloc[-1] == -1


def test_pnl_has_no_look_ahead():
    c = _walk()
    pos = trend.positions(c, "donchian_20_10")
    a = trend.pnl(c, pos, 0.002)
    c2 = c.copy()
    c2.iloc[-1] *= 1.5
    b = trend.pnl(c2, trend.positions(c2, "donchian_20_10"), 0.002)
    assert np.allclose(a.iloc[:-1].to_numpy(), b.iloc[:-1].to_numpy(), equal_nan=True)


def test_cost_is_charged_only_when_the_position_changes():
    c = _walk(seed=3)
    pos = trend.positions(c, "sma_50_200")
    gross, net = trend.pnl(c, pos, 0.0), trend.pnl(c, pos, 0.01)
    charged = (gross - net).abs() > 1e-12
    changed = pos.ne(pos.shift()).shift(fill_value=False)
    assert charged.sum() > 0 and not (charged & ~changed).any()


def test_a_trending_universe_gets_an_edge_and_a_random_walk_does_not():
    def universe(regime):
        out_p, out_b = {}, {}
        for k in range(12):
            rng = np.random.default_rng(100 + k)
            n = 2500
            if regime:
                # persistent drift regimes of ~150 bars: what trend systems feed on
                mu = np.repeat(rng.choice([-0.003, 0.003], n // 150 + 1), 150)[:n]
            else:
                mu = np.zeros(n)
            c = _close(100 * np.exp(np.cumsum(rng.normal(mu, 0.01))))
            out_p[k] = trend.pnl(c, trend.positions(c, "donchian_55_20"), 0.001)
            out_b[k] = trend.bench(c)
        return trend.pooled(out_p, out_b)
    assert trend.verdict(universe(True), "edge")
    assert not trend.verdict(universe(False), "edge")


def test_a_long_only_filter_cuts_the_drawdown_of_a_crash():
    c = _close(np.r_[np.linspace(100, 200, 800), np.linspace(200, 90, 300), np.linspace(90, 160, 600)])
    rng = np.random.default_rng(5)
    c = c * np.exp(rng.normal(0, 0.005, len(c)))
    st = trend.pooled({0: trend.pnl(c, trend.positions(c, "filter_sma200"), 0.001)},
                      {0: trend.bench(c)})
    assert st["maxdd"] > st["bench_maxdd"] * 0.7      # drawdowns are negative numbers


def test_state_names_the_side_since_and_exit():
    c = _close(np.r_[np.full(60, 100.0), np.linspace(101, 130, 40)])
    st = trend.state(c, "donchian_55_20")
    assert st["side"] == 1 and st["since"] == str(c.index[60].date())
    assert st["exit"] == c.iloc[-20:].min()      # tomorrow's channel includes today


def test_a_calmer_system_with_a_better_sharpe_is_compared_at_the_same_risk():
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2010-01-01", periods=3000)
    b = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    p = 0.5 * b + 0.0002 + pd.Series(rng.normal(0, 0.001, len(idx)), index=idx)   # half the risk, more per unit
    st = trend.pooled({0: p}, {0: b})
    assert st["sharpe"] > st["bench"] and st["t"] > 2
