"""Indicators: known answers on short series, and no inf on flat prices."""
import numpy as np
import pandas as pd
import pytest

from core.ta import indicators as ind


def _s(xs):
    return pd.Series([float(x) for x in xs], index=pd.RangeIndex(len(xs)))


def test_sma_ema_and_wma_known_values():
    s = _s([1, 2, 3, 4, 5])
    assert ind.sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert np.isnan(ind.sma(s, 3).iloc[1])
    assert ind.ema(_s([2, 2, 2, 2]), 3).iloc[-1] == pytest.approx(2.0)
    assert ind.wma(s, 3).iloc[-1] == pytest.approx((3 * 1 + 4 * 2 + 5 * 3) / 6)


def test_rsi_is_100_on_a_rising_series_and_0_on_a_falling_one():
    assert ind.rsi(_s(range(1, 40))).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(_s(range(40, 1, -1))).iloc[-1] == pytest.approx(0.0)


def test_linreg_slope_of_a_line_is_its_slope():
    s = _s([3 + 2 * i for i in range(30)])
    assert ind.linreg_slope(s, 20).iloc[-1] == pytest.approx(2.0)


def test_dmi_and_aroon_on_a_steady_rise():
    n = 80
    c = _s([100 + i for i in range(n)])
    pdi, mdi, adx = ind.dmi(c + 0.5, c - 0.5, c)
    assert pdi.iloc[-1] > mdi.iloc[-1] and adx.iloc[-1] > 25
    up, down = ind.aroon(c + 0.5, c - 0.5, 25)
    assert up.iloc[-1] == pytest.approx(100.0) and down.iloc[-1] == pytest.approx(0.0)


def test_supertrend_and_psar_flip_when_the_trend_turns():
    path = [100 + i for i in range(40)] + [139 - 2 * i for i in range(40)]
    c = _s(path)
    st = ind.supertrend(c + 0.5, c - 0.5, c)
    assert st.iloc[35] == 1 and st.iloc[-1] == -1
    ps = ind.psar(c + 0.5, c - 0.5)
    assert ps.iloc[35] == 1 and ps.iloc[-1] == -1


def test_macd_of_a_constant_is_zero_and_ichimoku_spans_are_shifted():
    c = _s([50] * 120)
    line, sig = ind.macd(c)
    assert line.iloc[-1] == pytest.approx(0.0) and sig.iloc[-1] == pytest.approx(0.0)
    _tenkan, _kijun, a, _b = ind.ichimoku(c, c, c)
    assert np.isnan(a.iloc[26 + 24]) and a.iloc[-1] == pytest.approx(50.0)


def test_flat_prices_give_no_infinities():
    c = _s([10] * 120)
    for out in (ind.stoch(c, c, c), ind.williams_r(c, c, c), ind.cci(c, c, c),
                ind.dmi(c, c, c), ind.fisher(c, c), ind.ultimate(c, c, c)):
        for s in (out if isinstance(out, tuple) else (out,)):
            assert not np.isinf(s.to_numpy(dtype=float)).any()


def test_bollinger_and_keltner_bands_bracket_the_middle():
    c = _s([100 + (i % 5) for i in range(80)])
    mid, up, lo, width = ind.bollinger(c)
    assert (up.dropna() >= mid.dropna()).all() and (lo.dropna() <= mid.dropna()).all()
    assert width.dropna().gt(0).all()
    kmid, kup, klo = ind.keltner(c + 0.5, c - 0.5, c)
    assert kup.iloc[-1] > kmid.iloc[-1] > klo.iloc[-1]


def test_obv_adds_volume_on_up_closes_and_subtracts_on_down():
    c = _s([1, 2, 1, 1, 3])
    v = _s([10, 10, 10, 10, 10])
    assert ind.obv(c, v).tolist() == [0.0, 10.0, 0.0, 0.0, 10.0]


def test_volume_indicators_survive_zero_volume_and_zero_range():
    c = _s([10] * 60)
    v = _s([0] * 60)
    for out in (ind.mfi(c, c, c, v), ind.cmf(c, c, c, v), ind.eom(c, c, v), ind.vwap(c, c, c, v),
                ind.chaikin_osc(c, c, c, v), ind.force_index(c, v), ind.klinger(c, c, c, v)):
        for s in (out if isinstance(out, tuple) else (out,)):
            assert not np.isinf(s.to_numpy(dtype=float)).any()


def test_mfi_is_100_when_every_bar_rises():
    c = _s(range(1, 40))
    assert ind.mfi(c + 0.5, c - 0.5, c, _s([100] * 39)).iloc[-1] == pytest.approx(100.0)


def test_chandelier_flips_when_the_trend_turns():
    path = [100 + i for i in range(60)] + [159 - 2 * i for i in range(40)]
    c = _s(path)
    d = ind.chandelier(c + 0.5, c - 0.5, c)
    assert d.iloc[55] == 1 and d.iloc[-1] == -1
