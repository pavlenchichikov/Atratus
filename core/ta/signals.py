"""The registry of TA signals: one causal event rule per name, +1 / -1 / 0 per bar."""
from dataclasses import dataclass

import pandas as pd

from core.ta import indicators as ind
from core.ta.events import cross_down, cross_up, first, sides


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    label: str
    fn: object
    needs_volume: bool = False


SIGNALS = {}


def register(name, family, label, needs_volume=False):
    def deco(fn):
        SIGNALS[name] = Signal(name, family, label, fn, needs_volume)
        return fn
    return deco


def prepare(df):
    """Lower-case float OHLCV columns, the shape every rule expects."""
    d = df.rename(columns=str.lower)
    out = d[["open", "high", "low", "close"]].astype(float)
    out["volume"] = d["volume"].astype(float) if "volume" in d else 0.0
    if "bench" in d:
        out["bench"] = d["bench"].astype(float)
    return out


def _cross(a, b):
    return sides(cross_up(a, b), cross_down(a, b))


def signal_table(df, has_volume):
    """{name: events} for every signal that applies to this asset."""
    d = prepare(df)
    cols = {n: s.fn(d) for n, s in SIGNALS.items() if has_volume or not s.needs_volume}
    return pd.DataFrame(cols, index=d.index).fillna(0).astype("int8")


# ---- trend ----
@register("sma_20_50", "trend", "SMA 20/50 cross")
def _sma_20_50(d):
    return _cross(ind.sma(d.close, 20), ind.sma(d.close, 50))


@register("sma_50_200", "trend", "SMA 50/200 cross")
def _sma_50_200(d):
    return _cross(ind.sma(d.close, 50), ind.sma(d.close, 200))


@register("ema_12_26", "trend", "EMA 12/26 cross")
def _ema_12_26(d):
    return _cross(ind.ema(d.close, 12), ind.ema(d.close, 26))


@register("ema_9_21", "trend", "EMA 9/21 cross")
def _ema_9_21(d):
    return _cross(ind.ema(d.close, 9), ind.ema(d.close, 21))


@register("close_sma200", "trend", "Close crosses SMA 200")
def _close_sma200(d):
    return _cross(d.close, ind.sma(d.close, 200))


@register("sma_alignment", "trend", "SMA 20 > 50 > 200 alignment")
def _sma_alignment(d):
    a, b, c = ind.sma(d.close, 20), ind.sma(d.close, 50), ind.sma(d.close, 200)
    return sides(first((a > b) & (b > c)), first((a < b) & (b < c)))


@register("adx_25", "trend", "ADX(14) rises through 25")
def _adx_25(d):
    pdi, mdi, adx = ind.dmi(d.high, d.low, d.close)
    up = cross_up(adx, 25)
    return sides(up & (pdi > mdi), up & (mdi > pdi))


@register("di_cross", "trend", "+DI / -DI cross")
def _di_cross(d):
    pdi, mdi, _ = ind.dmi(d.high, d.low, d.close)
    return _cross(pdi, mdi)


def _donchian(d, n):
    hh = d.high.rolling(n, min_periods=n).max().shift(1)
    ll = d.low.rolling(n, min_periods=n).min().shift(1)
    return sides(first(d.close > hh), first(d.close < ll))


@register("donchian_20", "trend", "Donchian 20 breakout")
def _donchian_20(d):
    return _donchian(d, 20)


@register("donchian_55", "trend", "Donchian 55 breakout")
def _donchian_55(d):
    return _donchian(d, 55)


def _flip(direction):
    return sides(cross_up(direction, 0), cross_down(direction, 0))


@register("supertrend", "trend", "Supertrend(10,3) flip")
def _supertrend(d):
    return _flip(ind.supertrend(d.high, d.low, d.close))


@register("psar", "trend", "Parabolic SAR flip")
def _psar(d):
    return _flip(ind.psar(d.high, d.low))


@register("aroon", "trend", "Aroon(25) cross")
def _aroon(d):
    up, dn = ind.aroon(d.high, d.low)
    return _cross(up, dn)


@register("vortex", "trend", "Vortex(14) cross")
def _vortex(d):
    vip, vim = ind.vortex(d.high, d.low, d.close)
    return _cross(vip, vim)


@register("trix", "trend", "TRIX(15) vs its signal")
def _trix(d):
    t = ind.trix(d.close)
    return _cross(t, ind.ema(t, 9))


@register("kst", "trend", "KST vs its signal")
def _kst(d):
    k = ind.kst(d.close)
    return _cross(k, ind.sma(k, 9))


@register("hma_slope", "trend", "Hull MA(20) turns")
def _hma_slope(d):
    return _cross(ind.hma(d.close).diff(), 0)


@register("linreg_slope", "trend", "Regression(20) slope turns")
def _linreg_slope(d):
    return _cross(ind.linreg_slope(d.close), 0)


@register("heikin_ashi", "trend", "Heikin-Ashi turns after 3 bars")
def _heikin_ashi(d):
    ho, hc = ind.heikin_ashi(d.open, d.high, d.low, d.close)
    bull, bear = hc > ho, hc < ho
    run_bear = bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False) & bear.shift(3, fill_value=False)
    run_bull = bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False) & bull.shift(3, fill_value=False)
    return sides(bull & run_bear, bear & run_bull)


@register("alligator", "trend", "Alligator opens")
def _alligator(d):
    jaw, teeth, lips = ind.alligator(d.high, d.low)
    return sides(first((lips > teeth) & (teeth > jaw)), first((lips < teeth) & (teeth < jaw)))


@register("ichimoku_tk", "trend", "Ichimoku Tenkan/Kijun cross")
def _ichimoku_tk(d):
    tenkan, kijun, _, _ = ind.ichimoku(d.high, d.low, d.close)
    return _cross(tenkan, kijun)


@register("ichimoku_cloud", "trend", "Ichimoku: close leaves the cloud")
def _ichimoku_cloud(d):
    _, _, a, b = ind.ichimoku(d.high, d.low, d.close)
    top, bottom = pd.concat([a, b], axis=1).max(axis=1), pd.concat([a, b], axis=1).min(axis=1)
    return sides(first(d.close > top), first(d.close < bottom))


@register("ichimoku_chikou", "trend", "Ichimoku Chikou vs price 26 bars ago")
def _ichimoku_chikou(d):
    return _cross(d.close, d.close.shift(26))


# ---- oscillators ----
@register("rsi_14", "oscillator", "RSI(14) back out of 30 / 70")
def _rsi_14(d):
    r = ind.rsi(d.close)
    return sides(cross_up(r, 30), cross_down(r, 70))


@register("rsi_2", "oscillator", "Connors RSI(2) below 10 / above 90")
def _rsi_2(d):
    r = ind.rsi(d.close, 2)
    return sides(first(r < 10), first(r > 90))


def _zone_cross(k, dline):
    return sides(cross_up(k, dline) & (k < 20), cross_down(k, dline) & (k > 80))


@register("stoch", "oscillator", "Stochastic(14,3) cross in 20 / 80")
def _stoch(d):
    return _zone_cross(*ind.stoch(d.high, d.low, d.close))


@register("stoch_rsi", "oscillator", "Stoch RSI cross in 20 / 80")
def _stoch_rsi(d):
    return _zone_cross(*ind.stoch_rsi(d.close))


@register("macd_signal", "oscillator", "MACD crosses its signal")
def _macd_signal(d):
    return _cross(*ind.macd(d.close))


@register("macd_zero", "oscillator", "MACD crosses zero")
def _macd_zero(d):
    return _cross(ind.macd(d.close)[0], 0)


@register("ppo_signal", "oscillator", "PPO crosses its signal")
def _ppo_signal(d):
    return _cross(*ind.ppo(d.close))


@register("cci_100", "oscillator", "CCI(20) through +100 / -100")
def _cci_100(d):
    c = ind.cci(d.high, d.low, d.close)
    return sides(cross_up(c, 100), cross_down(c, -100))


@register("williams_r", "oscillator", "Williams %R back out of -80 / -20")
def _williams_r(d):
    w = ind.williams_r(d.high, d.low, d.close)
    return sides(cross_up(w, -80), cross_down(w, -20))


@register("roc_zero", "oscillator", "ROC(12) crosses zero")
def _roc_zero(d):
    return _cross(ind.roc(d.close, 12), 0)


@register("momentum_zero", "oscillator", "Momentum(10) crosses zero")
def _momentum_zero(d):
    return _cross(ind.momentum(d.close), 0)


@register("ao_zero", "oscillator", "Awesome Oscillator crosses zero")
def _ao_zero(d):
    return _cross(ind.awesome(d.high, d.low), 0)


@register("ao_saucer", "oscillator", "Awesome Oscillator saucer")
def _ao_saucer(d):
    ao = ind.awesome(d.high, d.low)
    dip = (ao.shift(2) > ao.shift(1)) & (ao > ao.shift(1))
    peak = (ao.shift(2) < ao.shift(1)) & (ao < ao.shift(1))
    return sides(first(dip & (ao > 0)), first(peak & (ao < 0)))


@register("ultimate", "oscillator", "Ultimate Oscillator back out of 30 / 70")
def _ultimate(d):
    u = ind.ultimate(d.high, d.low, d.close)
    return sides(cross_up(u, 30), cross_down(u, 70))


@register("dpo_zero", "oscillator", "DPO(20) crosses zero")
def _dpo_zero(d):
    return _cross(ind.dpo(d.close), 0)


@register("fisher", "oscillator", "Fisher Transform(10) crosses its signal")
def _fisher(d):
    f = ind.fisher(d.high, d.low)
    return _cross(f, f.shift(1))


@register("elder_ray", "oscillator", "Elder Ray power turns with the trend")
def _elder_ray(d):
    e, bull, bear = ind.elder(d.high, d.low, d.close)
    up, down = e.diff() > 0, e.diff() < 0
    return sides(first(up & (bear < 0) & (bear.diff() > 0)),
                 first(down & (bull > 0) & (bull.diff() < 0)))


# Wave 2 families register themselves on import; SIGNALS stays the one registry.
from core.ta import (  # noqa: F401
    signals_bars,
    signals_candles,
    signals_divergence,
    signals_patterns,
    signals_stats,
    signals_structure,
    signals_trend,
    signals_volatility,
    signals_volume,
)
