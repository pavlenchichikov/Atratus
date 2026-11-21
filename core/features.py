"""OHLCV features: indicators, weekly, and cross-asset."""

import hashlib
import os

import numpy as np
import pandas as pd

from core.feature_dsl import add_dsl_features, load_dsl_specs
from core.logger import get_logger

_logger = get_logger(__name__)


def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        _logger.warning("invalid %s=%r, using %d", name, os.getenv(name), default)
        return default


def _env_float(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        _logger.warning("invalid %s=%r, using %s", name, os.getenv(name), default)
        return default


def label_footprint():
    """Forward reach in bars of the active label mode. triple_barrier reaches its
    horizon; direction and rel_median look one bar ahead (rel_median's window sizes
    a TRAILING baseline, not a forward hold). Used to size the walk-forward embargo
    so a train row's label cannot resolve inside the validation window."""
    mode = (os.getenv("GTRADE_LABEL_MODE", "direction") or "").strip()
    if mode not in ("triple_barrier", "direction_h"):
        return 1
    # The same default the label itself uses, or the embargo is shorter than the
    # label's reach and a train row resolves inside validation.
    return max(1, _env_int("GTRADE_LABEL_HORIZON", 5 if mode == "direction_h" else 1))


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """14-period RSI (simple rolling mean of gains/losses, Wilder-style)."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def make_target(close: pd.Series, mode: str = "direction", window: int = 30,
                high: pd.Series = None, low: pd.Series = None,
                horizon: int = 1, barrier_k: float = 1.0,
                vol_window: int = 20, with_span: bool = False) -> pd.Series:
    """Binary label. `direction` and `rel_median` are unchanged (see history).

    `triple_barrier`: 1 if the price hits the upper barrier close_t*(1+k*sigma_t)
    before the lower barrier close_t*(1-k*sigma_t) within `horizon` bars, else 0.
    Touch is checked intrabar via high/low; sigma_t is the EWM std of close-to-close
    returns up to t (no look-ahead). No touch within the (fully available) horizon -
    sign of the horizon return. Warm-up rows and the final horizon-incomplete rows
    are NaN and dropped downstream. high/low None falls back to close for touch.

    with_span=True additionally returns the per-sample label lifetime in bars, which
    is what LdP uniqueness weighting needs. direction and rel_median look one bar
    forward, so their span is a constant 1.0."""
    if mode == "direction":
        target = (close.shift(-1) > close).astype(int)
        return (target, _unit_span(target)) if with_span else target
    if mode == "rel_median":
        ret = close.pct_change()
        baseline = ret.rolling(window).median()
        next_ret = ret.shift(-1)
        target = (next_ret > baseline).astype(float)
        target[baseline.isna() | next_ret.isna()] = np.nan
        return (target, _unit_span(target)) if with_span else target
    if mode == "triple_barrier":
        target, span = _triple_barrier(close, high, low, horizon, barrier_k,
                                       vol_window)
        return (target, span) if with_span else target
    if mode == "direction_h":
        # Up or down over `horizon` bars: the week-ahead question instead of the
        # next day's. The last `horizon` rows have no answer yet and are NaN.
        h = max(1, int(horizon))
        future = close.shift(-h)
        target = (future > close).astype(float)
        target[future.isna()] = np.nan
        span = pd.Series(np.where(target.isna(), np.nan, float(h)), index=target.index)
        return (target, span) if with_span else target
    if mode == "big_move":
        # Will tomorrow's range be wider than this asset's usual day? Usual =
        # median true range / close over the 60 bars up to today (past only).
        hi = high if high is not None else close
        lo = low if low is not None else close
        prev = close.shift(1)
        tr = pd.concat([hi - lo, (hi - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
        rel = tr / close
        usual = rel.rolling(60).median()
        nxt = rel.shift(-1)
        target = (nxt > usual).astype(float)
        target[usual.isna() | nxt.isna()] = np.nan
        return (target, _unit_span(target)) if with_span else target
    raise ValueError(f"unknown GTRADE_LABEL_MODE: {mode!r}")


def _unit_span(target):
    """Span series for a one-bar-forward label: 1.0 where the label exists, NaN
    where it does not, so the two series drop the same rows downstream."""
    return pd.Series(np.where(target.isna(), np.nan, 1.0), index=target.index)


def _triple_barrier(close, high, low, horizon, barrier_k, vol_window):
    """See make_target. Returns (labels, spans): a {0.0, 1.0, NaN} Series and the
    matching per-sample lifetime in bars (NaN where the label is NaN). The span is
    what the LdP uniqueness weights need - a barrier touch usually resolves well
    before the vertical barrier, so the spans are variable, not a constant horizon."""
    c = close.to_numpy(dtype="float64")
    n = len(c)
    hi = c if high is None else high.to_numpy(dtype="float64")
    lo = c if low is None else low.to_numpy(dtype="float64")
    sigma = close.pct_change().ewm(span=vol_window,
                                   min_periods=vol_window).std().to_numpy()
    out = np.full(n, np.nan)
    span = np.full(n, np.nan)
    for t in range(n - 1):
        s = sigma[t]
        if not np.isfinite(s) or s <= 0.0:
            continue
        upper = c[t] * (1.0 + barrier_k * s)
        lower = c[t] * (1.0 - barrier_k * s)
        end = min(t + horizon, n - 1)
        label = None
        life = None
        for j in range(t + 1, end + 1):
            up = hi[j] >= upper
            dn = lo[j] <= lower
            if up and dn:
                label = 1 if c[j] >= c[t] else 0   # same-bar path unknown: sign
                life = j - t
                break
            if up:
                label = 1
                life = j - t
                break
            if dn:
                label = 0
                life = j - t
                break
        if label is None and t + horizon <= n - 1:
            label = 1 if c[t + horizon] > c[t] else 0   # vertical barrier
            life = horizon
        if label is not None:
            out[t] = float(label)
            span[t] = float(life)
    return (pd.Series(out, index=close.index),
            pd.Series(span, index=close.index))


def compute_taleb_risk(close: pd.Series, window: int = 60, min_periods: int = 30) -> pd.Series:
    """Taleb tail-risk index: rolling kurtosis (4th moment) of log-returns.

    A 60-bar window on log-returns - see engineer_features for the rationale
    (kurtosis is unstable on short windows and symmetric, hence the companion
    skew/var_5 features). Returns the raw rolling series; warm-up rows are NaN.
    """
    ratio = close / close.shift(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        log_ret = np.log(ratio.where(ratio > 0))
    return log_ret.rolling(window=window, min_periods=min_periods).kurt()


def latest_taleb_risk(closes) -> float | None:
    """Latest Taleb tail-risk value from a close-price sequence (for display).

    Returns None when there aren't enough closes to form a single estimate
    (need >= min_periods + 1). Warm-up NaNs are filled with the series median,
    matching how engineer_features fills them, so a short history still yields a
    number rather than NaN.
    """
    s = pd.Series(list(closes), dtype="float64")
    if len(s) < 31:
        return None
    risk = compute_taleb_risk(s)
    risk = risk.fillna(risk.median())
    val = risk.iloc[-1]
    return float(val) if pd.notna(val) else None


TAIL_WINDOW = 60
TAIL_SCALE_WINDOW = 250
TAIL_MIN_HISTORY = 120
TAIL_EWMA_HALFLIFE = 15


def _ewma_range_vol(log_ret: pd.Series, high: pd.Series | None = None,
                    low: pd.Series | None = None,
                    window: int = TAIL_WINDOW,
                    ewma_halflife: int = TAIL_EWMA_HALFLIFE) -> pd.Series:
    """Blended EWMA + rolling volatility with optional Parkinson high-low range.

    Combines fast EWMA response (eliminates the 60-bar cliff effect) with
    medium-window stability and intraday range capture when OHLC is present.
    """
    ewm_vol = log_ret.ewm(halflife=ewma_halflife, min_periods=max(10, ewma_halflife)).std()
    roll_vol = log_ret.rolling(window, min_periods=max(10, window // 2)).std()
    vol = 0.5 * ewm_vol + 0.5 * roll_vol
    if high is not None and low is not None:
        h = pd.to_numeric(high, errors="coerce")
        lo = pd.to_numeric(low, errors="coerce")
        valid = (h > 0) & (lo > 0) & (h >= lo)
        with np.errstate(invalid="ignore", divide="ignore"):
            hl = np.log((h / lo).where(valid))
        park_var = (hl ** 2) / (4.0 * np.log(2.0))
        park_vol = np.sqrt(park_var.ewm(halflife=ewma_halflife, min_periods=max(10, ewma_halflife)).mean())
        vol = np.where(park_vol.notna(), 0.65 * vol + 0.35 * park_vol, vol)
        vol = pd.Series(vol, index=log_ret.index, dtype="float64")
    return vol


def tail_rank_series(close: pd.Series, window: int = TAIL_WINDOW,
                     scale_window: int = TAIL_SCALE_WINDOW,
                     min_history: int = TAIL_MIN_HISTORY,
                     ewma_halflife: int = TAIL_EWMA_HALFLIFE,
                     high: pd.Series | None = None,
                     low: pd.Series | None = None) -> pd.Series:
    """Causal historical percentile rank (0..1) of EWMA+range tail volatility.

    For each bar t, computes current volatility divided by the asset's robust
    one-year MAD scale (1.4826 * rolling median |log_ret|) and ranks it strictly
    against earlier bars [0..t] (zero look-ahead). Returns NaN during warm-up.
    """
    s = pd.Series(close, dtype="float64")
    ratio = s / s.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_ret = np.log(ratio.where(ratio > 0))
    vol = _ewma_range_vol(log_ret, high=high, low=low, window=window, ewma_halflife=ewma_halflife)
    scale = 1.4826 * log_ret.abs().rolling(
        scale_window, min_periods=max(20, int(scale_window * 0.8))).median()
    rel = (vol / scale).replace([np.inf, -np.inf], np.nan)
    return rel.expanding(min_periods=min_history).rank(pct=True)


def directional_tail_ranks(closes, high=None, low=None,
                           window: int = TAIL_WINDOW,
                           scale_window: int = TAIL_SCALE_WINDOW,
                           min_history: int = TAIL_MIN_HISTORY,
                           ewma_halflife: int = TAIL_EWMA_HALFLIFE) -> dict:
    """Overall, downside (left-tail), and upside (right-tail) ranks in [0, 1].

    Separating downside semi-volatility from upside semi-volatility prevents
    bullish breakouts from being misclassified as crash risk for BUY signals,
    while preserving short-squeeze protection for SELL signals.
    """
    empty = {"tail_rank": None, "downside_rank": None, "upside_rank": None}
    s = pd.Series(list(closes), dtype="float64")
    if len(s) < scale_window + min_history:
        return empty
    h_s = pd.Series(list(high), dtype="float64") if high is not None and len(high) == len(s) else None
    l_s = pd.Series(list(low), dtype="float64") if low is not None and len(low) == len(s) else None

    ratio = s / s.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_ret = np.log(ratio.where(ratio > 0))
    scale = 1.4826 * log_ret.abs().rolling(
        scale_window, min_periods=max(20, int(scale_window * 0.8))).median()

    # 1. Overall EWMA + range tail rank
    vol = _ewma_range_vol(log_ret, high=h_s, low=l_s, window=window, ewma_halflife=ewma_halflife)
    rel = (vol / scale).replace([np.inf, -np.inf], np.nan).dropna()
    if len(rel) < min_history:
        return empty
    overall = float((rel <= rel.iloc[-1]).mean())

    # 2. Downside semi-deviation (left tail)
    neg = log_ret.clip(upper=0.0)
    down_vol = np.sqrt((neg ** 2).ewm(halflife=ewma_halflife, min_periods=max(10, ewma_halflife)).mean())
    down_rel = (down_vol / scale).replace([np.inf, -np.inf], np.nan).dropna()
    down_rank = float((down_rel <= down_rel.iloc[-1]).mean()) if len(down_rel) >= min_history else overall

    # 3. Upside semi-deviation (right tail / short squeeze)
    pos = log_ret.clip(lower=0.0)
    up_vol = np.sqrt((pos ** 2).ewm(halflife=ewma_halflife, min_periods=max(10, ewma_halflife)).mean())
    up_rel = (up_vol / scale).replace([np.inf, -np.inf], np.nan).dropna()
    up_rank = float((up_rel <= up_rel.iloc[-1]).mean()) if len(up_rel) >= min_history else overall

    return {
        "tail_rank": overall,
        "downside_rank": down_rank,
        "upside_rank": up_rank,
    }


def composite_tail_risk(tail_rank_val: float | None,
                        storm_prob: float | None = None,
                        side: str | None = None,
                        downside_rank: float | None = None,
                        upside_rank: float | None = None) -> float | None:
    """Combine directional tail rank with forward vol_regime storm probability.

    - BUY blends overall tail_rank with downside_rank (left-tail focus).
    - SELL blends overall tail_rank with upside_rank (short-squeeze focus).
    - Forward `storm_prob` (P(next 5d rougher than usual)) provides early
      warning before realized volatility spikes while never diluting an active
      tail-risk reading.
    """
    base = tail_rank_val
    s = (side or "").upper()
    if base is not None:
        if s == "BUY" and downside_rank is not None:
            base = 0.5 * base + 0.5 * float(downside_rank)
        elif s == "SELL" and upside_rank is not None:
            base = 0.5 * base + 0.5 * float(upside_rank)
    if storm_prob is None:
        return base
    sp = max(0.0, min(1.0, float(storm_prob)))
    if base is None:
        return sp
    return max(base, 0.5 * base + 0.5 * sp)


def tail_rank(closes, high=None, low=None) -> float | None:
    """Where today's volatility sits in this asset's own history, from 0 to 1.

    Uses blended EWMA + 60-bar volatility (plus Parkinson high-low range when
    available) over a robust one-year MAD scale (1.4826 x median |log_ret|),
    ranked against this asset's own history. None when history is too short.
    """
    s = pd.Series(list(closes), dtype="float64")
    if len(s) < TAIL_SCALE_WINDOW + TAIL_MIN_HISTORY:
        return None
    h_s = pd.Series(list(high), dtype="float64") if high is not None and len(high) == len(s) else None
    l_s = pd.Series(list(low), dtype="float64") if low is not None and len(low) == len(s) else None
    ratio = s / s.shift(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        log_ret = np.log(ratio.where(ratio > 0))
    scale = 1.4826 * log_ret.abs().rolling(
        TAIL_SCALE_WINDOW, min_periods=max(20, int(TAIL_SCALE_WINDOW * 0.8))).median()
    vol = _ewma_range_vol(log_ret, high=h_s, low=l_s)
    rel = (vol / scale).replace([np.inf, -np.inf], np.nan).dropna()
    if len(rel) < TAIL_MIN_HISTORY:
        return None
    return float((rel <= rel.iloc[-1]).mean())


def engineer_features(df: pd.DataFrame, keep_last: bool = False) -> pd.DataFrame:
    """Compute technical indicators from OHLCV data.

    Input: DataFrame with columns [Date, Open, High, Low, Close, Volume]
    Output: DataFrame with 15+ features + target + next_ret, NaN rows dropped.
    """
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    returns = df['close'].pct_change()

    # Returns multi-timeframe
    df['ret_1'] = returns
    df['ret_5'] = df['close'].pct_change(5)
    df['ret_10'] = df['close'].pct_change(10)
    df['ret_20'] = df['close'].pct_change(20)

    # Volatility & tail risk (Taleb)
    # Kurtosis is a 4th moment: a 30-bar window is too small to estimate it
    # stably - one outlier dominates, then mechanically drops out 30 bars later,
    # making the index spike and cliff for no real reason. Use 60 bars on
    # log-returns. Kurtosis is also symmetric, so on its own it cannot tell an
    # upside spike from a crash; for a long-biased model the left tail is what
    # hurts, so we add skew (asymmetry) and var_5 (5% left-tail return, VaR).
    _ratio = df['close'] / df['close'].shift(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        log_ret = np.log(_ratio.where(_ratio > 0))
    tail = log_ret.rolling(window=60, min_periods=30)
    df['taleb_risk'] = compute_taleb_risk(df['close'])
    df['ret_skew'] = tail.skew()
    df['var_5'] = tail.quantile(0.05)
    # Warm-up rows: fill with the column median, NOT 0. A zero kurtosis/skew/VaR
    # reads as "perfectly calm" (the safest value), which would feed the model
    # fake calm at the start of every short-history asset.
    for _c in ('taleb_risk', 'ret_skew', 'var_5'):
        df[_c] = df[_c].fillna(df[_c].median())
    vol = (df['high'] - df['low']) / (df['close'] + 1e-9)
    df['vol_z'] = (vol - vol.rolling(30).mean()) / (vol.rolling(30).std() + 1e-9)

    # ATR normalized
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs(),
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean() / (df['close'] + 1e-9)

    # Trend
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['sma_200'] = df['close'].rolling(200).mean()
    df['trend_strength'] = (df['close'] / (df['sma_50'] + 1e-9) - 1.0).abs()

    # RSI
    df['rsi'] = compute_rsi(df['close'])

    # MACD histogram
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    macd = ema12 - ema26
    df['macd_hist'] = macd - macd.ewm(span=9).mean()

    # Bollinger Bands position (-1..+1)
    std20 = df['close'].rolling(20).std()
    df['bb_pos'] = (df['close'] - df['sma_20']) / (2 * std20 + 1e-9)

    # Volume ratio
    df['vol_ratio'] = df['volume'] / (df['volume'].rolling(20).mean() + 1)

    # Volatility-normalized returns (stationary scale across regimes)
    df['ret_1_vn'] = (df['ret_1'] / (df['ret_1'].rolling(20).std() + 1e-9)).fillna(0.0)
    df['ret_5_vn'] = (df['ret_5'] / (df['ret_5'].rolling(20).std() + 1e-9)).fillna(0.0)

    # Calendar encodings (weekday, position in month). Prefer a 'date' column;
    # fall back to a DatetimeIndex when there is no 'date' column (the common
    # case here, since the index still carries the dates at this point).
    if 'date' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        _idx = pd.to_datetime(df.index)
        df['cal_dow'] = (_idx.dayofweek / 6.0)
        df['cal_mpos'] = (_idx.day / _idx.days_in_month)
    elif 'date' in df.columns:
        _d = pd.to_datetime(df['date'])
        df['cal_dow'] = (_d.dt.dayofweek / 6.0).values
        df['cal_mpos'] = (_d.dt.day / _d.dt.days_in_month).values
    else:
        df['cal_dow'] = 0.0
        df['cal_mpos'] = 0.0

    # Target: configurable labeling mode (default reproduces next-bar direction
    # exactly; see make_target). Read here, not at import, so an A/B run that
    # flips GTRADE_LABEL_MODE per subprocess is honored on every call.
    _label_mode = os.getenv("GTRADE_LABEL_MODE", "direction")
    try:
        _label_window = int(os.getenv("GTRADE_LABEL_WINDOW", "30"))
    except ValueError:
        _raw_window = os.getenv("GTRADE_LABEL_WINDOW")
        _logger.warning(
            "invalid GTRADE_LABEL_WINDOW=%r, falling back to 30", _raw_window,
        )
        _label_window = 30
    if _label_mode == "direction_h":
        df['target'], df['label_span'] = make_target(
            df['close'], _label_mode, horizon=_env_int("GTRADE_LABEL_HORIZON", 5),
            with_span=True)
    elif _label_mode == "triple_barrier":
        # Default 1 (a degenerate 1-bar barrier), NOT a private default of the mode:
        # GTRADE_LABEL_HORIZON is the single source of truth shared with the LdP
        # uniqueness weights (train_hybrid reads it with default 1). A private default
        # here would silently desync the label footprint from the uniqueness weights.
        # The triple-barrier recipe (ab_labeling.variant_env) sets it explicitly.
        _horizon = _env_int("GTRADE_LABEL_HORIZON", 1)
        _barrier_k = _env_float("GTRADE_LABEL_BARRIER_K", 1.0)
        _vol_window = _env_int("GTRADE_LABEL_VOL_WINDOW", 20)
        _hi = df['high'] if 'high' in df.columns else None
        _lo = df['low'] if 'low' in df.columns else None
        df['target'], df['label_span'] = make_target(
            df['close'], _label_mode, _label_window, high=_hi, low=_lo,
            horizon=_horizon, barrier_k=_barrier_k, vol_window=_vol_window,
            with_span=True)
    elif _label_mode == "big_move":
        df['target'], df['label_span'] = make_target(
            df['close'], _label_mode, high=df.get('high'), low=df.get('low'),
            with_span=True)
    else:
        df['target'], df['label_span'] = make_target(
            df['close'], _label_mode, _label_window, with_span=True)
    df['next_ret'] = df['close'].pct_change().shift(-1)

    # Non-positive or near-zero prices (e.g. SHIB) make ratio/log features blow
    # up to +/-inf, which dropna does NOT remove - they would reach the model as
    # "Input X contains infinity" and kill the whole asset. Coerce infinities to
    # NaN first so the dropna below drops exactly those rows.
    df = df.replace([np.inf, -np.inf], np.nan)
    if keep_last:
        # Serve: the newest bars have no label only because their future has not
        # happened yet. A plain dropna removed them, so every live signal was
        # scored from the PREVIOUS bar and logged against the next move (live
        # 0.508 vs 0.532 on the right bar, 2026-10-08). Keep that trailing run;
        # its label is meaningless (-1 where it was NaN) and never read at serve.
        labels = [c for c in ('target', 'label_span', 'next_ret') if c in df.columns]
        unlabeled = df[labels].isna().any(axis=1)
        trailing = unlabeled[::-1].cummin()[::-1]
        df = df[df.drop(columns=labels).notna().all(axis=1) & (~unlabeled | trailing)]
        df['target'] = df['target'].fillna(-1)
    else:
        df = df.dropna()
    df['target'] = df['target'].astype(int)

    # Preserve Date as column for downstream joins
    return df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df.reset_index(drop=True)


def add_weekly_features(df: pd.DataFrame, table: str, engine) -> pd.DataFrame:
    """Merge weekly RSI/trend indicators into daily dataframe (forward-fill)."""
    weekly_table = table + "_weekly"
    try:
        df_w = pd.read_sql(
            f"SELECT * FROM {weekly_table}", engine,
            index_col="Date", parse_dates=["Date"],
        )
        df_w = df_w[~df_w.index.duplicated(keep='last')].sort_index()
        if df_w.empty or len(df_w) < 10:
            return df
        df_w.columns = [c.lower() for c in df_w.columns]
        df_w['w_ret'] = df_w['close'].pct_change()
        df_w['w_rsi'] = compute_rsi(df_w['close'])
        w_sma4 = df_w['close'].rolling(4).mean()
        df_w['w_trend'] = df_w['close'] / (w_sma4 + 1e-9) - 1.0
        weekly_cols = ['w_ret', 'w_rsi', 'w_trend']
        df_w = df_w[weekly_cols].dropna()

        # THE LEAK. Yahoo stamps a weekly bar on the week's FIRST day, and its
        # close is the week's LAST close. Joined as-is, the Monday row carries
        # the coming Friday, and the target on that Monday is Tuesday. Proven on
        # AAPL 2024-03-04: the feature row holds w_ret -0.049705, which is
        # exactly Friday 03-08 over Friday 03-01, four days ahead of itself.
        #
        # Measured 2026-09-08 on a 21-asset panel, dropping these three columns:
        # pooled out-of-sample AUC 0.7075 -> 0.5245, the same CatBoost fitted per
        # asset 0.6754 -> 0.5340, IC +0.397 -> +0.046. That 0.18 of AUC was the
        # gap between an offline CB_Acc of 0.60-0.78 and 48.3% live.
        #
        # Shifting the index by a week makes each day read the last COMPLETED
        # week. It costs two days of freshness (a week ending Friday only
        # becomes visible the following Monday), which is the price of a feature
        # that means the same thing in training and at serve.
        df_w.index = df_w.index + pd.Timedelta(days=7)

        # Find date column for join
        date_col = None
        if isinstance(df.index, pd.DatetimeIndex):
            date_col = '_index_'
        elif 'Date' in df.columns:
            date_col = 'Date'
        elif 'date' in df.columns:
            date_col = 'date'
        if date_col is None:
            return df

        if date_col != '_index_':
            df = df.set_index(date_col)
            df.index = pd.to_datetime(df.index)
        df = df.join(df_w, how='left')
        for col in weekly_cols:
            if col in df.columns:
                df[col] = df[col].ffill().fillna(0)
        df = df.reset_index()
        if date_col == '_index_' and df.columns[0] not in weekly_cols:
            df = df.rename(columns={df.columns[0]: 'Date'})
    except Exception:
        pass
    return df


# Reference tables are named after the ASSET KEY (config.py), e.g. SP500 - "sp500",
# not after the Yahoo ticker. Using ticker-derived names here (btcusd/gspc/dxynyd)
# meant every read missed its table and corr_* silently fell back to 0.0.
_CROSS_REFS = [
    ('btc', 'corr_btc'),
    ('sp500', 'corr_sp500'),
    ('dxy', 'corr_dxy'),
]
_CROSS_SKIP = {'btc', 'sp500', 'dxy', 'vix'}


_SHARED = None       # {sql: frame} once cache_shared_reads() is called; None = read every time


def cache_shared_reads():
    """Keep the tables every asset reads (BTC, SP500, VIX, DXY, TNX closes, breadth) for the
    rest of this process. For the radar: 850 assets read the same nine tables, about a tenth
    of its time. Training does not call it and reads as it always did."""
    global _SHARED
    if _SHARED is None:
        _SHARED = {}


def _read_shared(sql, engine, **kw):
    if _SHARED is None:
        return pd.read_sql(sql, engine, **kw)
    if sql not in _SHARED:
        _SHARED[sql] = pd.read_sql(sql, engine, **kw)
    return _SHARED[sql].copy()


def add_crossasset_features(df: pd.DataFrame, table: str, engine) -> pd.DataFrame:
    """Add 20-day rolling correlation with BTC, SP500, DXY as features."""
    if table in _CROSS_SKIP:
        return df
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    if date_col is None:
        return df
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    asset_ret = df['close'].pct_change()
    for ref_table, feat_name in _CROSS_REFS:
        if ref_table == table:
            continue
        try:
            ref = _read_shared(
                f"SELECT Date, Close FROM {ref_table}", engine,
                index_col="Date", parse_dates=["Date"],
            )
            ref.index = pd.to_datetime(ref.index).normalize()
            ref.columns = [c.lower() for c in ref.columns]
            ref = ref[~ref.index.duplicated(keep='last')].sort_index()
            ref_ret = ref['close'].pct_change()
            combined = pd.concat([asset_ret.rename('a'), ref_ret.rename('r')], axis=1)
            corr = combined['a'].rolling(20).corr(combined['r'])
            df[feat_name] = corr.reindex(df.index).ffill().fillna(0)
        except Exception:
            df[feat_name] = 0.0
    return df.reset_index()


# Macro regime features sourced from the tnx/vix/dxy price tables (already
# fetched via Yahoo): 10y Treasury yield (rates), VIX (volatility), the dollar
# index (DXY). These are the dominant market-wide regime signals and they come
# from the same reliable route as the rest of the data - no FRED dependency
# (FRED's CSV host is unreachable from this project's VPN exits). Same value
# across all assets on a date; aligned by as-of forward-fill, no look-ahead
# beyond the same-day close the asset's own features already use.
_MACRO_SOURCE_TABLES = ('tnx', 'vix', 'dxy')
_MACRO_FEATURES = [
    'macro_tnx', 'macro_tnx_chg20', 'macro_vix', 'macro_vix_chg5',
    'macro_dxy_chg20',
]


def add_macro_features(df: pd.DataFrame, engine) -> pd.DataFrame:
    """Merge macro regime features (10y yield, VIX, dollar) into a daily frame.

    Reads the close series from the tnx/vix/dxy tables, derives level + momentum
    features, and aligns them to the asset's dates with an as-of forward-fill
    (last value known on or before each bar). A missing source table leaves its
    features at 0.0 so the feature vector keeps a stable shape and
    `feature_version()` stays consistent.
    """
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    if date_col is None:
        for c in _MACRO_FEATURES:
            df[c] = 0.0
        return df
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    def _close(table):
        try:
            ref = _read_shared(f"SELECT Date, Close FROM {table}", engine,
                               index_col="Date", parse_dates=["Date"])
            ref.index = pd.to_datetime(ref.index).normalize()
            ref.columns = [c.lower() for c in ref.columns]
            ref = ref[~ref.index.duplicated(keep='last')].sort_index()
            return ref['close']
        except Exception:
            return None

    cols = {}
    tnx = _close('tnx')
    if tnx is not None:
        cols['macro_tnx'] = tnx
        cols['macro_tnx_chg20'] = tnx.diff(20)
    vix = _close('vix')
    if vix is not None:
        cols['macro_vix'] = vix
        cols['macro_vix_chg5'] = vix.diff(5)
    dxy = _close('dxy')
    if dxy is not None:
        cols['macro_dxy_chg20'] = dxy.pct_change(20)

    feats = pd.concat(cols, axis=1).sort_index() if cols else pd.DataFrame()
    for c in _MACRO_FEATURES:
        if not feats.empty and c in feats.columns:
            df[c] = feats[c].reindex(df.index, method='ffill').fillna(0.0).values
        else:
            df[c] = 0.0
    return df.reset_index()


_BREADTH_FEATURES = ['breadth_above_sma50', 'breadth_positive_20d',
                     'breadth_above_chg20']


def add_breadth_features(df: pd.DataFrame, engine) -> pd.DataFrame:
    """Merge market breadth (how much of the BOOK is advancing) into a frame.

    The first non-price input this project has used. Breadth is the same value
    for every asset on a date, so it cannot say which name to hold, only what
    regime the market is in - which is exactly the information a per-asset
    price history cannot contain.

    Causal by construction on the producing side: build_breadth measures each
    asset on its own calendar with rolling(50) and pct_change(20), both strictly
    backward, then aligns by forward fill with a 5-day limit. A row dated D is
    built from bars up to and including D, the same contract macro_* already
    carries, so the as-of join below needs no extra shift.

    The head of the series is BACK-filled rather than zero-filled. market_breadth
    starts 2001-10-02 and 94 assets have bars before it; zero would mean "none of
    the book is above its SMA50", which is a crash, not a missing reading. That
    is 5239 bars of 3140727 (0.2%), IMOEX carrying 1007 of them.
    """
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    if date_col is None:
        for c in _BREADTH_FEATURES:
            df[c] = 0.0
        return df
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    try:
        b = _read_shared("SELECT Date, above_sma50_pct, positive_20d_pct "
                         "FROM market_breadth", engine,
                         index_col="Date", parse_dates=["Date"])
        b.index = pd.to_datetime(b.index).normalize()
        b = b[~b.index.duplicated(keep='last')].sort_index()
    except Exception:
        for c in _BREADTH_FEATURES:
            df[c] = 0.0
        # reset_index, because Date became the index four lines up. Returning
        # without it leaves a DatetimeIndex, and make_walk_forward_splits hands
        # back slice(0, tr_end), an INTEGER slice: "cannot do slice indexing on
        # DatetimeIndex with these indexers [0] of type int", which killed 9 of
        # 12 chunks on 2026-09-14.
        return df.reset_index()

    cols = {
        'breadth_above_sma50': b['above_sma50_pct'],
        'breadth_positive_20d': b['positive_20d_pct'],
        'breadth_above_chg20': b['above_sma50_pct'].diff(20),
    }
    feats = pd.concat(cols, axis=1).sort_index()
    for c in _BREADTH_FEATURES:
        s = feats[c].reindex(df.index, method='ffill')
        # bfill only reaches rows OLDER than the series, never newer ones, so it
        # cannot import a future reading; a change column still gets 0.0, where
        # "no change known" is the honest neutral.
        if c.endswith('_chg20'):
            df[c] = s.fillna(0.0).values
        else:
            df[c] = s.bfill().fillna(0.0).values
    return df.reset_index()


# Speculative positioning from the CFTC Commitments of Traders. 27 of the 847
# assets have it; the rest keep the columns at 0.0 so the vector shape is stable.
# 0.0 on a NET ratio reads as "balanced", which conflates flat with unknown - a
# presence flag would separate them and is deliberately not added, because the
# models are per-asset and such a flag is constant inside every one of them.
_COT_FEATURES = ['cot_net_pct', 'cot_net_chg4']
# The report is weekly and reaches the public three days later (measured: a lag
# of exactly 3 days on all 40982 rows). Ten trading days of carry covers the
# week plus slack; past that a series has stopped, as NZDUSD did in 2022-02 and
# USDRUB in 2022-03, and it must decay rather than persist for ever.
_COT_FFILL_LIMIT = 10


def add_cot_features(df: pd.DataFrame, asset: str, engine) -> pd.DataFrame:
    """Merge net speculative positioning for the assets the CFTC covers.

    Joined on available_date, never report_date. The report describes the
    Tuesday but is published the Friday after, so joining on the date it
    DESCRIBES would hand every row three days it could not have known - the same
    shape as the weekly leak that cost this project its offline numbers.
    """
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    if date_col is None:
        for c in _COT_FEATURES:
            df[c] = 0.0
        return df
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    try:
        c = pd.read_sql(
            "SELECT available_date, open_interest, noncomm_long, noncomm_short "
            "FROM cot WHERE asset = '%s'" % asset.replace("'", "''"), engine,
            index_col="available_date", parse_dates=["available_date"])
        c.index = pd.to_datetime(c.index).normalize()
        c = c[~c.index.duplicated(keep='last')].sort_index()
    except Exception:
        c = pd.DataFrame()

    if c.empty or 'open_interest' not in c:
        for name in _COT_FEATURES:
            df[name] = 0.0
        # The path 820 of 847 assets take, and the one that broke the retrain:
        # Date was made the index above, so it has to be given back as a column
        # here exactly as the normal path does at the end of this function.
        return df.reset_index()

    oi = c['open_interest'].replace(0.0, np.nan)
    net = (c['noncomm_long'] - c['noncomm_short']) / oi
    cols = {'cot_net_pct': net, 'cot_net_chg4': net.diff(4)}
    feats = pd.concat(cols, axis=1).sort_index()
    for name in _COT_FEATURES:
        s = feats[name].reindex(df.index, method='ffill', limit=_COT_FFILL_LIMIT)
        df[name] = s.fillna(0.0).values
    return df.reset_index()


_FINRA_FEATURES = ['short_ratio_z', 'short_ratio_has']


def add_finra_features(df: pd.DataFrame, table: str, engine) -> pd.DataFrame:
    """FINRA short-volume ratio for US names (finra_fetch.py), 0 elsewhere.

    short_ratio_z is the 60-day z of short/total volume, computed only from the
    rows up to each date (FINRA posts day d after its close, so the row for d is
    known before d+1). short_ratio_has marks the rows that carry real data, so a
    model can tell "no FINRA day" from "an ordinary one". Zeros, never NaN: a
    NaN here would shorten the frame and move the fold grid. Only a model input
    when named in GTRADE_EXTRA_FEATURES (the search, or an A/B, decides).
    """
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    for c in _FINRA_FEATURES:
        df[c] = 0.0
    if date_col is None:
        return df
    try:
        f = pd.read_sql("SELECT date, short, total FROM finra_shvol WHERE asset = '%s'"
                        % table.replace("'", "''"), engine)
    except Exception:
        return df
    if f.empty:
        return df
    f = f[f["total"] > 0].drop_duplicates("date").sort_values("date")
    ratio = (f["short"] / f["total"]).to_numpy()
    s = pd.Series(ratio, index=pd.to_datetime(f["date"]).dt.normalize())
    mean = s.rolling(60, min_periods=30).mean()
    sd = s.rolling(60, min_periods=30).std()
    z = ((s - mean) / sd).replace([np.inf, -np.inf], np.nan)
    idx = pd.to_datetime(df[date_col]).dt.normalize()
    zz = z.reindex(idx.values)
    df['short_ratio_z'] = np.nan_to_num(zz.to_numpy(dtype=float), nan=0.0)
    df['short_ratio_has'] = (~zz.isna()).astype(float).to_numpy()
    return df


_MOEX_MACRO_FEATURES = ['ru_rvi', 'ru_rvi_chg5', 'ru_rgbi_chg20', 'ru_cny_chg5', 'ru_has']
_MOEX_MACRO_STALE = pd.Timedelta(days=7)     # older than a week reads as missing


def add_moex_macro_features(df: pd.DataFrame, table: str, engine) -> pd.DataFrame:
    """Russian market gauges for MOEX names (moex_macro_fetch.py), 0 elsewhere.

    ru_rvi is the RVI level (the MOEX volatility index), ru_rvi_chg5 its 5-day log
    change, ru_rgbi_chg20 the 20-day return of the government bond index (falls
    when rates rise), ru_cny_chg5 the yuan's 5-day return, ru_has marks rows with
    real data. Each is computed on its own series and taken as of the bar's date:
    the gauges close with the MOEX session, so a MOEX bar of day d may see them.
    Other assets get zeros: a Tokyo bar of day d closes before Moscow does. Zeros,
    never NaN (the fold grid). Only a model input when named in GTRADE_EXTRA_FEATURES.
    """
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    for c in _MOEX_MACRO_FEATURES:
        df[c] = 0.0
    from config import MOEX_ASSETS
    if date_col is None or str(table).upper() not in MOEX_ASSETS:
        return df
    try:
        m = pd.read_sql("SELECT date, series, close FROM moex_macro "
                        "WHERE series IN ('RVI', 'RGBI', 'CNYRUB')", engine)
    except Exception:
        return df
    if m.empty:
        return df
    idx = pd.to_datetime(df[date_col]).dt.normalize().to_numpy()

    def asof(s):
        """s (indexed by its own dates) as of each bar; NaN when older than a week."""
        s = s.dropna()
        if s.empty:
            return np.full(len(idx), np.nan)
        pos = s.index.values.searchsorted(idx, side='right') - 1
        ok = pos >= 0
        out = np.full(len(idx), np.nan)
        took = s.index.values[pos[ok]]
        fresh = (idx[ok] - took) <= _MOEX_MACRO_STALE.to_timedelta64()
        out[np.flatnonzero(ok)[fresh]] = s.to_numpy(dtype=float)[pos[ok]][fresh]
        return out

    def close(name):
        s = m[m['series'] == name].drop_duplicates('date').sort_values('date')
        return pd.Series(s['close'].to_numpy(dtype=float),
                         index=pd.to_datetime(s['date']).dt.normalize())

    rvi, rgbi, cny = close('RVI'), close('RGBI'), close('CNYRUB')
    with np.errstate(divide='ignore', invalid='ignore'):
        vals = {'ru_rvi': asof(rvi),
                'ru_rvi_chg5': asof(np.log(rvi / rvi.shift(5))),
                'ru_rgbi_chg20': asof(rgbi.pct_change(20)),
                'ru_cny_chg5': asof(cny.pct_change(5))}
    for c, v in vals.items():
        df[c] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    df['ru_has'] = (~np.isnan(vals['ru_rvi'])).astype(float)
    return df


_RELMODEL_HORIZONS = (5, 10, 20, 60, 120, 250)
_RELMODEL_FEATURES = ['relm_p%d' % h for h in _RELMODEL_HORIZONS] + ['relm_has']
_RELMODEL_STALE = pd.Timedelta(days=10)


def add_relmodel_features(df: pd.DataFrame, table: str, engine) -> pd.DataFrame:
    """core.rel_model's probability that this asset beats its group over 5 to 250
    days (relm_p5 ... relm_p250), minus 0.5, as of the bar's date. Past bars read the OUT-OF-SAMPLE
    history (rel_model_hist, walk forward) and recent ones the live log, so no bar
    sees a model fitted on its own future. 0 for other groups and older than ten
    days; relm_has marks real values. Zeros, never NaN (the fold grid). Only a model
    input when named in GTRADE_EXTRA_FEATURES."""
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    for c in _RELMODEL_FEATURES:
        df[c] = 0.0
    if date_col is None:
        return df
    from core.track_record import _table_name
    try:
        names = pd.read_sql("SELECT DISTINCT asset FROM rel_model_hist", engine).asset
    except Exception:
        return df
    mine = [a for a in names if _table_name(a) == str(table).lower()]
    if not mine:
        return df
    try:
        p = pd.concat([pd.read_sql("SELECT date, h, prob FROM rel_model_hist WHERE asset = '%s'"
                                   % mine[0].replace("'", "''"), engine),
                       pd.read_sql("SELECT date, h, prob FROM rel_model_log WHERE asset = '%s'"
                                   % mine[0].replace("'", "''"), engine)])
    except Exception:
        return df
    idx = pd.to_datetime(df[date_col]).dt.normalize().to_numpy()
    has = np.zeros(len(idx), dtype=bool)
    for h in _RELMODEL_HORIZONS:
        s = p[p.h == h].drop_duplicates('date', keep='last').sort_values('date')
        if s.empty:
            continue
        when = pd.to_datetime(s['date']).dt.normalize().to_numpy()
        pos = when.searchsorted(idx, side='right') - 1
        ok = pos >= 0
        ok[ok] = (idx[ok] - when[pos[ok]]) <= _RELMODEL_STALE.to_timedelta64()
        vals = np.zeros(len(idx))
        vals[ok] = s['prob'].to_numpy(dtype=float)[pos[ok]] - 0.5
        df['relm_p%d' % h] = vals
        has |= ok
    df['relm_has'] = has.astype(float)
    return df


def add_har_features(df: pd.DataFrame) -> pd.DataFrame:
    """har_range: the HAR forecast of the next bar's true range as a share of the
    close (core.levels HAR coefficients, fitted on 830 assets: IC 0.41 against
    ATR14's 0.36). The one quantity this data measurably predicts; 0 during the
    22-bar warm-up. Only a model input when named in GTRADE_EXTRA_FEATURES."""
    from core.levels import HAR_INTERCEPT, HAR_WEIGHTS

    close = df['close'].astype(float)
    high = df['high'].astype(float) if 'high' in df.columns else close
    low = df['low'].astype(float) if 'low' in df.columns else close
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    rel = tr / close
    means = [rel, rel.rolling(5).mean(), rel.rolling(22).mean()]
    with np.errstate(divide='ignore', invalid='ignore'):
        mu = HAR_INTERCEPT + sum(w * np.log(m.where(m > 0)) for w, m in zip(HAR_WEIGHTS, means))
    df['har_range'] = np.nan_to_num(np.exp(mu).to_numpy(dtype=float), nan=0.0,
                                    posinf=0.0, neginf=0.0)
    # The asset's usual day, the denominator of "expected bigger than usual"
    # (Dir_Edge_Vol, big_move). Past bars only.
    df['tr_rel_med60'] = rel.rolling(60).median().fillna(0.0).to_numpy(dtype=float)
    return df


_CROSS_LAG_FEATURES = ['lead_sp500_ret', 'lead_vix_ret', 'lead_btc_ret']


def add_planted_leak(df: pd.DataFrame, flip: float, seed: int) -> pd.DataFrame:
    """planted_leak: the run's own label with `flip` of the rows inverted, for the
    RS positive control ONLY (a leak by construction). build_features adds it
    only while GTRADE_PLANTED_LEAK is set, which only the control's env does."""
    rng = np.random.default_rng(seed)
    t = df["target"].to_numpy(dtype=float)
    flips = rng.random(len(t)) < float(flip)
    leak = np.where(flips, 1.0 - t, t)
    df["planted_leak"] = np.nan_to_num(leak, nan=0.5)
    return df


def add_cross_lag_features(df: pd.DataFrame, engine) -> pd.DataFrame:
    """Merge leader (SP500, VIX, BTC) recent moves as features, aligned with an
    as-of forward-fill (last value known on or before each bar, so no leakage).
    A missing leader table leaves its feature at 0.0 to keep a stable shape."""
    date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else None)
    if date_col is None:
        for c in _CROSS_LAG_FEATURES:
            df[c] = 0.0
        return df
    df = df.set_index(date_col)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    def _close(table):
        try:
            ref = _read_shared(f"SELECT Date, Close FROM {table}", engine,
                               index_col="Date", parse_dates=["Date"])
            ref.index = pd.to_datetime(ref.index).normalize()
            ref.columns = [c.lower() for c in ref.columns]
            ref = ref[~ref.index.duplicated(keep='last')].sort_index()
            return ref['close']
        except Exception:
            return None

    cols = {}
    sp = _close('sp500')
    if sp is not None:
        cols['lead_sp500_ret'] = sp.pct_change(1)
    vx = _close('vix')
    if vx is not None:
        cols['lead_vix_ret'] = vx.diff(1)
    bt = _close('btc')
    if bt is not None:
        cols['lead_btc_ret'] = bt.pct_change(1)

    feats = pd.concat(cols, axis=1).sort_index() if cols else pd.DataFrame()
    for c in _CROSS_LAG_FEATURES:
        if not feats.empty and c in feats.columns:
            df[c] = feats[c].reindex(df.index, method='ffill').fillna(0.0).values
        else:
            df[c] = 0.0
    return df.reset_index()


def build_features(df_raw, table, engine, keep_last=False):
    """The canonical feature chain, in the one place its order is defined.

    Returns (df, skipped) where skipped names any DSL spec that could not be
    computed. Every caller uses this, so a step added for training cannot be
    forgotten at serve - which is exactly how the DSL step came to exist in the
    trainer and in none of the six other callers.

    With nothing adopted this is byte-identical to the old five-step chain:
    add_dsl_features with no specs does nothing.

    keep_last=True is for SERVE callers: the newest bar, which has no label yet,
    stays in the frame so the signal is scored from it.
    """
    df = engineer_features(df_raw, keep_last=keep_last)
    df = add_weekly_features(df, table, engine)
    df = add_crossasset_features(df, table, engine)
    df = add_macro_features(df, engine)
    df = add_cross_lag_features(df, engine)
    # Non-price inputs, added 2026-09-14. Both fill rather than drop, like every
    # step after engineer_features: a NaN here would shorten the frame and move
    # the walk-forward grid, which is a silent change to fold geometry.
    df = add_breadth_features(df, engine)
    df = add_cot_features(df, table.upper(), engine)
    # 2026-09-29, both computed for every asset and zero-filled; neither is a
    # model input unless GTRADE_EXTRA_FEATURES names it.
    df = add_finra_features(df, table, engine)
    df = add_har_features(df)
    # 2026-10-19, the same terms: zero for all but MOEX names, input only by name
    df = add_moex_macro_features(df, table, engine)
    # 2026-10-21: core.rel_model probabilities, same terms (A/B: ab_inputs --inputs relm)
    df = add_relmodel_features(df, table, engine)
    _leak = os.getenv("GTRADE_PLANTED_LEAK")
    if _leak:
        import zlib
        df = add_planted_leak(df, float(_leak), seed=zlib.crc32(str(table).encode()))
    return add_dsl_features(df, engine, load_dsl_specs())


# Feature columns used for training (order matters for model compatibility)
# Base candidate features = the real training list (single source of truth).
# Kept in sync with train_hybrid, which imports active_candidate_features().
CANDIDATE_FEATURES = [
    'close', 'volume', 'vol_z', 'taleb_risk', 'ret_skew', 'var_5',
    'ret_1', 'ret_5', 'ret_10', 'ret_20', 'trend_strength', 'rsi',
    'sma_20', 'sma_50', 'macd_hist', 'bb_pos', 'atr', 'vol_ratio',
    'w_ret', 'w_rsi', 'w_trend', 'corr_btc', 'corr_sp500', 'corr_dxy',
]

# Extended experiment set: base minus the raw non-stationary levels close/volume,
# plus the macro regime features (computed but never wired in before), volatility-
# normalized returns, cross-asset lead-lag returns, and calendar encodings.
CANDIDATE_FEATURES_EXT = [
    'vol_z', 'taleb_risk', 'ret_skew', 'var_5',
    'ret_1', 'ret_5', 'ret_10', 'ret_20', 'trend_strength', 'rsi',
    'sma_20', 'sma_50', 'macd_hist', 'bb_pos', 'atr', 'vol_ratio',
    'w_ret', 'w_rsi', 'w_trend', 'corr_btc', 'corr_sp500', 'corr_dxy',
    'macro_tnx', 'macro_tnx_chg20', 'macro_vix', 'macro_vix_chg5', 'macro_dxy_chg20',
    'ret_1_vn', 'ret_5_vn',
    'lead_sp500_ret', 'lead_vix_ret', 'lead_btc_ret',
    'cal_dow', 'cal_mpos',
    # Non-price, 2026-09-14. Breadth is book-wide and available to every asset;
    # COT covers 27 of them and sits at 0.0 for the rest. Adding these changes
    # feature_version(), which is correct: a new input space is a new model
    # generation and the live journal must not blend it with the old one.
    'breadth_above_sma50', 'breadth_positive_20d', 'breadth_above_chg20',
    'cot_net_pct', 'cot_net_chg4',
]


def active_candidate_features():
    """Extended list by default (the adopted set); the base list only when
    GTRADE_FEATURE_SET=base; plus any GTRADE_EXTRA_FEATURES (the auto-research
    agent's variant runs append proposed feature names here); minus any
    GTRADE_DROP_FEATURES (the auto-research pruning axis removes names here).
    GTRADE_DROP_FEATURES defaults to empty, so the list and feature_version are
    unchanged for production."""
    if (os.getenv("GTRADE_FEATURE_SET") or "ext").strip().lower() == "base":
        base = CANDIDATE_FEATURES
    else:
        base = CANDIDATE_FEATURES_EXT
    extra = [f.strip() for f in (os.getenv("GTRADE_EXTRA_FEATURES") or "").split(",") if f.strip()]
    feats = base + [f for f in extra if f not in base]
    drop = {f.strip() for f in (os.getenv("GTRADE_DROP_FEATURES") or "").split(",") if f.strip()}
    return [f for f in feats if f not in drop]


def feature_version() -> str:
    """Short stable id of the current feature space.

    Changes whenever CANDIDATE_FEATURES changes (e.g. the 21 to 23 jump when
    skew/var_5 were added), so prediction_log can tag each forward prediction
    with the model generation that made it and never blend the live track record
    of an old feature set with a new one.
    """
    digest = hashlib.sha1(",".join(active_candidate_features()).encode()).hexdigest()
    return digest[:8]
