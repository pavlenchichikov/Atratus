"""The read-only dossier the analyst reasons over.

Assembled from modules that already exist. No new data source and no new
fetcher: every field here is something the project already computes for some
other panel.

What is NOT here is the design. The ensemble probability, the emitted signal,
the timing action and the sizing decision are excluded, because a second
opinion built on the first one's output is not a second opinion. FORBIDDEN_KEYS
and the test over it are what keep that true after this file stops being read.
"""

import datetime
import hashlib
import json

from core.analyst.store import bars as ohlc_series
from core.analyst.store import volumes as volume_series
from core.levels import ATR_PERIOD, atr_abs

FORBIDDEN_KEYS = frozenset({
    "probability", "cb_prob", "lstm_prob", "meta_prob", "signal",
    "sig_shown", "timing_action", "timing_reason", "timing_stage",
    "shadow_action", "gate_reason", "model_version", "correct",
    # actual_next_ret is not an ensemble channel, it is the realized outcome.
    # A dossier carrying it would be look-ahead, which is worse than the
    # failure this set was written to catch.
    "actual_next_ret",
    # The guru council is a value-investing OPINION however well scored, and
    # the judgment stands on raw data (2026-09-24). News stays, but only
    # as a spread of publishers: see diverse_headlines.
    "guru_verdict", "guru_pct",
})

# News is material, not a foundation. SBER on 2026-09-24 was handed six stories,
# four of them about its own India expansion and one from 2022, so one angle
# and one publicity push was the whole news block. These bound it.
NEWS_LIMIT = 8
NEWS_PER_PUBLISHER = 2
NEWS_MAX_AGE_DAYS = 90
NEWS_MIN_PUBLISHERS = 3

HISTORY_BARS = 120
RECENT_BARS = 20


def _pct(a, b):
    if not a or not b:
        return None
    return (b - a) / a


def _safe(fn, default=None):
    """A dossier field is worth less than the run that produces it."""
    try:
        return fn()
    except Exception:
        return default


def _context(asset):
    """The non-price half of the dossier: fundamentals, events, macro.

    Each source reaches a database or the network on its own, so each call is
    wrapped in `_safe`: one dead source must not stop the day's run, and it
    must not stop `build()` from returning a fixed-shape dossier either.
    """
    from config import FULL_ASSET_MAP
    from core import events  # imported here, not at module level: it reaches the network

    earnings = _safe(
        lambda: events.earnings_for({asset: FULL_ASSET_MAP[asset]})) or {}
    return {
        "next_earnings": earnings.get(asset),
        "macro_events": _safe(lambda: _macro_for(asset), default=[]),
    }


# The Fed sets the price of risk everywhere, so its meetings reach every asset.
# The Bank of Russia sets the rouble's, so its meetings reach Moscow names only.
# Without this SBER carried the FOMC calendar and NVDA carried the CBR's.
_GLOBAL_REGIONS = frozenset({"US", "GLOBAL", ""})


_RATE_BLANK = {"policy_rate": None, "policy_rate_prev": None,
               "policy_rate_direction": None,
               "policy_rate_days_since_change": None, "policy_rate_bank": None}

# Which central bank actually discounts this asset's cash flows. Not the same
# question as which macro EVENTS reach it: the Fed's meeting moves everything,
# but a Moscow bank is priced against the key rate and nothing else.
_RATE_REGION = {"ru": "ru"}


def _policy_rate(asset, today=None):
    """The rate this asset is priced against, and which way it is moving.

    The single macro number that matters for the Moscow half. SBER at a P/E of
    3.7 with a 13.6 percent yield is a bet on the key rate, and until now the
    dossier could see the MEETING and not the RATE - which is like being told
    there is a vote on Tuesday without being told what is being voted on.

    Level, previous level, direction and how long since it moved. Not a series:
    a chart nobody asked for is the prompt weight that made 33 of 60 fields go
    unread.
    """
    from config import radar_category
    from core.macro import policy_rate

    klass = (radar_category(asset) or "").lower()
    got = policy_rate(_RATE_REGION.get(klass, "us"), today=today)
    if not got:
        return dict(_RATE_BLANK)
    return {"policy_rate": got["rate"],
            "policy_rate_prev": got["previous"],
            "policy_rate_direction": got["direction"],
            "policy_rate_days_since_change": got["days_since_change"],
            "policy_rate_bank": got["bank"]}


def _macro_for(asset, today=None, horizon_days=None):
    """Calendar entries that are NEAR and that APPLY, with how near.

    Every part of this was missing until the calendar file first existed, and
    nothing showed it: the field read the whole file, so the day it was filled
    a dossier gained 134 events reaching back to 2019, with the Fed's schedule
    on a Moscow bank. A blank source hides its consumer's bugs.

    Carries the date and the distance rather than the bare name, because an
    event in two days and one in thirteen are different facts and the model was
    given no way to tell them apart.
    """
    from config import radar_category
    from core.events import HORIZON_DAYS, days_until, load_macro, month_turn

    today = _date(today) or datetime.date.today()
    horizon = HORIZON_DAYS if horizon_days is None else horizon_days
    klass = (radar_category(asset) or "").lower()
    out = []
    for entry in load_macro() + month_turn(today):
        region = str(entry.get("region") or "").upper()
        if region not in _GLOBAL_REGIONS and region.lower() != klass:
            continue
        away = days_until(entry.get("date"), today)
        if away is None or not 0 <= away <= horizon:
            continue
        out.append({"name": entry.get("name"), "date": str(entry.get("date"))[:10],
                    "days_away": away,
                    "importance": entry.get("importance") or "unknown"})
    return sorted(out, key=lambda e: e["days_away"])


def _date(value):
    if isinstance(value, datetime.date):
        return value
    try:
        return datetime.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _atr_distance(price, level, atr):
    """How far a level sits from the price, in ATR. None when either is absent.

    A percentage says nothing without knowing how much this asset normally
    moves; two ATR is a long way for a bond ETF and an ordinary Tuesday for a
    small-cap. The model needs the distance in the asset's own units.
    """
    if price is None or level is None or not atr:
        return None
    return (level - price) / atr


def _realized_vol(closes, window):
    """Standard deviation of daily returns over `window` bars, as a fraction."""
    if len(closes) < window + 1:
        return None
    rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(len(closes) - window, len(closes)) if closes[i - 1]]
    if len(rets) < 2:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return var ** 0.5


def _streak(closes):
    """Consecutive closes in one direction, signed. Positive is up."""
    if len(closes) < 2:
        return None
    step = 1 if closes[-1] >= closes[-2] else -1
    n = 0
    for i in range(len(closes) - 1, 0, -1):
        up = 1 if closes[i] >= closes[i - 1] else -1
        if up != step:
            break
        n += 1
    return step * n


def _self_calibration(all_rows, before=None):
    """Analyst's own historical hit rate by conviction and direction (strictly before `before`)."""
    from core.analyst.project_tools import _resolved_before

    by_conv, by_dir = {}, {}
    n_dir = 0
    for r in all_rows:
        d = r.get("direction")
        ret = r.get("realized_ret")
        if d not in ("up", "down") or ret is None:
            continue
        if before is not None:
            if (r.get("date") or "") >= before:
                continue
            if not _resolved_before(r["asset"], r["date"], r.get("horizon") or 1, before):
                continue
        hit = int((d == "up") == (ret > 0))
        n_dir += 1
        c = r.get("conviction")
        if c is not None:
            slot = by_conv.setdefault(int(c), [0, 0])
            slot[0] += hit
            slot[1] += 1
        dslot = by_dir.setdefault(d, [0, 0])
        dslot[0] += hit
        dslot[1] += 1
    if n_dir < 5:
        return None
    return {
        "n": n_dir,
        "by_direction": {k: {"hit": round(v[0] / v[1], 3), "n": v[1]} for k, v in sorted(by_dir.items())},
        "by_conviction": {str(k): {"hit": round(v[0] / v[1], 3), "n": v[1]} for k, v in sorted(by_conv.items())},
    }


def _own_record(asset, before=None):
    """What this analyst has already said about this asset, and how it went.

    `before` clips it to judgments made strictly BEFORE that date, which is
    what makes the block safe to put in a historical dossier: unclipped, a
    judgment dated in May would be told how its May calls turned out.

    The design named the agent's own track record as a dossier input and it was
    never wired in. Without it the analyst repeats a call it has already been
    wrong about and has no way to know. Scored rows only: an unresolved
    judgment is an opinion, not evidence.
    """
    try:
        from core.analyst import store
        from core.analyst.project_tools import _resolved_before

        all_scored = store.scored_rows()
        cal = _self_calibration(all_scored, before=before)
        # Dated before AND resolved before: a 20-day call made the day before
        # the rewind date had its outcome filled weeks later.
        rows = [r for r in all_scored if r.get("asset") == asset
                and (before is None or ((r.get("date") or "") < before
                                        and _resolved_before(asset, r["date"],
                                                             r.get("horizon") or 1,
                                                             before)))]
    except Exception:
        return {"past_calls": 0, "past_hit_rate": None, "past_last_call": None,
                "past_last_outcome": None, "self_calibration": None}
    if not rows:
        return {"past_calls": 0, "past_hit_rate": None, "past_last_call": None,
                "past_last_outcome": None, "self_calibration": cal}
    hits = 0
    for r in rows:
        realized = r.get("realized_ret")
        if realized is None:
            continue
        want_up = r.get("direction") == "up"
        want_down = r.get("direction") == "down"
        if (want_up and realized > 0) or (want_down and realized < 0):
            hits += 1
    last = rows[-1]
    return {
        "past_calls": len(rows),
        "past_hit_rate": round(hits / len(rows), 3) if rows else None,
        "past_last_call": last.get("direction"),
        "past_last_outcome": (round(last["realized_ret"], 5)
                              if last.get("realized_ret") is not None else None),
        "self_calibration": cal,
    }


# Which index an asset is naturally read against. Without this the analyst can
# see that a name fell six percent and has no way to tell whether the whole
# market fell with it, which is the first thing a person would ask.
BENCHMARK_BY_CLASS = {
    "ru": "IMOEX",
    "us": "SP500",
    "eu": "STOXX600",
    "crypto": "BTC",
    "commodity": "DBC",
}
FEAR_GAUGE = "VIX"


def _median(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def _series_ret(asset, span, db_path, today):
    """Return of one asset over `span` bars, from the same local database."""
    bars = ohlc_series(asset, days=span + 5, db_path=db_path)
    if today is not None:
        bars = [b for b in bars if b["date"] <= today]
    closes = [b["close"] for b in bars]
    if len(closes) < span + 1 or not closes[-(span + 1)]:
        return None
    return (closes[-1] - closes[-(span + 1)]) / closes[-(span + 1)]


def _correlation(a_closes, b_closes):
    """Pearson correlation of daily returns over the overlapping tail."""
    n = min(len(a_closes), len(b_closes))
    if n < 21:
        return None
    a, b = a_closes[-n:], b_closes[-n:]
    ra = [(a[i] - a[i - 1]) / a[i - 1] for i in range(1, n) if a[i - 1]]
    rb = [(b[i] - b[i - 1]) / b[i - 1] for i in range(1, n) if b[i - 1]]
    m = min(len(ra), len(rb))
    if m < 20:
        return None
    ra, rb = ra[-m:], rb[-m:]
    ma, mb = sum(ra) / m, sum(rb) / m
    cov = sum((ra[i] - ma) * (rb[i] - mb) for i in range(m))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((x - mb) ** 2 for x in rb) ** 0.5
    if not va or not vb:
        return None
    return cov / (va * vb)


def _market_context(asset, bars, db_path, today):
    """Where the market stood while this asset did whatever it did.

    Local only: every one of these is already an asset in the map with its own
    table, so this costs a few sqlite reads and no network at all.
    """
    from config import radar_category

    bench = BENCHMARK_BY_CLASS.get(radar_category(asset))
    out = {"benchmark": bench, "benchmark_ret_1": None, "benchmark_ret_20": None,
           "corr_to_benchmark_60": None, "vix_level": None, "vix_chg_20": None}
    if bench and bench != asset:
        out["benchmark_ret_1"] = _series_ret(bench, 1, db_path, today)
        out["benchmark_ret_20"] = _series_ret(bench, 20, db_path, today)
        bb = ohlc_series(bench, days=70, db_path=db_path)
        if today is not None:
            bb = [b for b in bb if b["date"] <= today]
        out["corr_to_benchmark_60"] = _correlation(
            [b["close"] for b in bars], [b["close"] for b in bb])
    if asset != FEAR_GAUGE:
        vix = ohlc_series(FEAR_GAUGE, days=30, db_path=db_path)
        if today is not None:
            vix = [b for b in vix if b["date"] <= today]
        if vix:
            out["vix_level"] = vix[-1]["close"]
            out["vix_chg_20"] = _series_ret(FEAR_GAUGE, 20, db_path, today)
    return out


def _flow(asset, bars, atr, db_path, today):
    """Volume against its own norm, the opening gap, and today's range.

    A move on triple the usual volume and the same move on a third of it are
    different events, and the dossier could not tell them apart before.
    """
    out = {"volume_vs_20": None, "turnover": None,
           "gap_open": None, "range_atr": None}
    vols = volume_series(asset, days=60, db_path=db_path)
    if today is not None:
        vols = [v for v in vols if v["date"] <= today]
    if vols:
        today_vol = vols[-1]["volume"]
        norm = _median([v["volume"] for v in vols[-21:-1]])
        if today_vol and norm:
            out["volume_vs_20"] = today_vol / norm
        out["turnover"] = vols[-1].get("value")
    if len(bars) >= 2 and bars[-2]["close"]:
        out["gap_open"] = (bars[-1]["open"] - bars[-2]["close"]) / bars[-2]["close"]
    if bars and atr:
        b = bars[-1]
        # A bar whose four prices are equal recorded NO range: either the vendor
        # sent a close alone and data_engine.scrub_ohlc filled the rest from it,
        # or a sub-cent price collapsed at the vendor's rounding. 7 assets are
        # above 60% such bars (ARKVX 100%, ALUMINIUM 93%, PEPE 82%, measured
        # 2026-09-21). Reported as 0.0 it reads as the calmest day on record,
        # which is a measurement nobody made; None says so.
        flat = b["open"] == b["high"] == b["low"] == b["close"]
        out["range_atr"] = None if flat else (b["high"] - b["low"]) / atr
    return out


# The two sources use different units for the same quantity: Smart-Lab writes
# a margin as "30%" and Yahoo as 0.30. One rule, applied at both boundaries, or
# the model reads GAZP as a hundred times more profitable than NVDA:
#
#   returns and margins (roe, roa, ebitda_margin, nim)  ->  FRACTIONS
#   yields (div_yield, div_yield_pref)                  ->  PERCENT
#
# Yields are the odd one out because div_yield already shipped as a percent on
# both paths and changing it would silently restate every dividend on the card.
def _pct_to_frac(value):
    return None if value is None else value / 100.0


_FUNDAMENTALS_BLANK = {"pe": None, "roe": None, "debt_ebitda": None,
                       "div_yield": None, "ps": None, "pb": None,
                       "ev_ebitda": None, "ebitda_margin": None, "roa": None,
                       "nim": None, "div_yield_pref": None,
                       "fundamentals_asof": None}

# The profile block's shape, in one place. It is a module constant so the test
# suite's no-network stub can BE this shape instead of restating it: a stub that
# restates a shape is a stub that silently lags the real one, and four new
# fields reached the dossier while every dossier test kept seeing seven.
PROFILE_BLANK = {"sector": None, "industry": None, "market_cap": None,
                 "float_shares": None, "short_ratio": None, "beta": None,
                 "ex_dividend_date": None, **_FUNDAMENTALS_BLANK}

# Smart-Lab publishes one table for the whole market, so this is a single
# request for every Russian name in a sweep, not one per asset. Cached for the
# life of the process; the numbers are quarterly, so a stale value inside one
# run is still a true value.
_SMARTLAB_CACHE = {}


def _smartlab_map():
    if "map" not in _SMARTLAB_CACHE:
        try:
            from guru_report import fetch_smartlab_data

            _SMARTLAB_CACHE["map"] = fetch_smartlab_data() or {}
        except Exception:
            _SMARTLAB_CACHE["map"] = {}
    return _SMARTLAB_CACHE["map"]


def _smartlab_fundamentals(asset):
    """P/E, ROE, debt/EBITDA and dividend yield for a Moscow-listed name.

    The key comes from guru_report.smartlab_ticker, which derives it from
    FULL_ASSET_MAP rather than from a hand-written remap: this function used to
    carry its own copy of that remap with two entries in it, so HH.ru, X5, Fix
    Price and MOEX itself silently had no fundamentals here either.
    """
    from guru_report import smartlab_ticker

    key = smartlab_ticker(asset)
    row = _smartlab_map().get(key) if key else None
    if not row:
        return dict(_FUNDAMENTALS_BLANK)
    # 99.0 is fetch_smartlab_data's "not reported" filler, not a P/E of 99,
    # and 0.0 is its filler for the other three. The columns added later use
    # None directly and are passed through as they come.
    pe = row.get("pe")
    return {"pe": None if pe in (None, 99.0) else pe,
            "roe": row.get("roe") or None,
            "debt_ebitda": row.get("debt") or None,
            "div_yield": row.get("div") or None,
            "ps": row.get("ps"),
            "pb": row.get("pb"),
            "ev_ebitda": row.get("ev_ebitda"),
            "ebitda_margin": _pct_to_frac(row.get("ebitda_margin")),
            "roa": _pct_to_frac(row.get("roa")),
            "nim": _pct_to_frac(row.get("nim")),
            "div_yield_pref": row.get("div_pref"),
            "fundamentals_asof": row.get("report"),
            # Transport only: _profile pops this and rescales it into
            # market_cap, so it never appears in a dossier under this name.
            "cap": row.get("cap")}


def _asof(info):
    """The quarter Yahoo's fundamentals close on, as an ISO date.

    Smart-Lab states this as "2025-MSFO" and Yahoo as a unix timestamp. Both
    answer the same question - how old is this P/E - and neither is worth a
    parser on the reading side, so both arrive as a string.
    """
    stamp = info.get("mostRecentQuarter") or info.get("lastFiscalYearEnd")
    if not stamp:
        return None
    try:
        import datetime as _dt

        return _dt.datetime.fromtimestamp(
            int(stamp), _dt.UTC).date().isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _profile(asset):
    """Slow-moving facts about the instrument itself, not an opinion about it.

    Sector, size, float, short interest and beta describe what the thing IS.
    They change over months, so a stale value is still a true value, and the
    call is skipped entirely for symbols this source cannot resolve, which is
    the same guard the earnings scan uses and the reason Moscow-listed names
    stopped producing a 404 each.

    The ex-dividend date earns its place on its own: a dividend gap looks
    exactly like a fall and is not one, and an analyst that cannot see the date
    will read the drop as weakness every single time.
    """
    blank = dict(PROFILE_BLANK)
    try:
        from config import FULL_ASSET_MAP
        from core.events import can_have_earnings

        symbol = FULL_ASSET_MAP.get(asset)
        if not can_have_earnings(symbol, asset):
            # Yahoo cannot resolve a bare Moscow ticker, which is why the call
            # is skipped - but the project already fetches those fundamentals
            # from Smart-Lab for the guru report, so the whole block used to be
            # blank for every Russian name for want of a lookup. SBER read as
            # an instrument with no sector, no size and no dividend at all.
            fund = _smartlab_fundamentals(asset)
            # Smart-Lab publishes capitalisation in billions of roubles; Yahoo
            # publishes it absolute. The field means the same thing either way
            # only if the scale does, so it is converted here rather than left
            # for a reader to notice that SBER is worth six thousand.
            cap = fund.pop("cap", None)
            return {**blank, **fund,
                    "market_cap": None if cap is None else cap * 1e9}
        import yfinance as yf

        info = yf.Ticker(symbol).info or {}
    except Exception:
        return blank
    ex = info.get("exDividendDate")
    if ex:
        try:
            import datetime as _dt

            ex = _dt.datetime.fromtimestamp(int(ex), _dt.UTC).date().isoformat()
        except Exception:
            ex = None
    # Spread over `blank` rather than listed alone: the Smart-Lab columns below
    # exist for Moscow names and not here, and a branch that returns its own
    # literal dict drops them from the shape instead of carrying them as None.
    # The RATIO is not in Yahoo's payload but both of its parts are. Guarded on
    # a non-positive EBITDA, where the quotient is not a leverage measure at
    # all: a loss-making company would come out with a negative debt load.
    debt, ebitda = info.get("totalDebt"), info.get("ebitda")
    debt_ebitda = (debt / ebitda
                   if debt is not None and ebitda not in (None, 0)
                   and ebitda > 0 else None)
    return {
        **blank,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "float_shares": info.get("floatShares"),
        "short_ratio": info.get("shortRatio"),
        "beta": info.get("beta"),
        "ex_dividend_date": ex,
        "pe": info.get("trailingPE"),
        "roe": info.get("returnOnEquity"),
        "debt_ebitda": debt_ebitda,
        "div_yield": info.get("dividendYield"),
        "ps": info.get("priceToSalesTrailing12Months"),
        "pb": info.get("priceToBook"),
        "ev_ebitda": info.get("enterpriseToEbitda"),
        # already fractions here, unlike Smart-Lab's percents
        "ebitda_margin": info.get("ebitdaMargins"),
        "roa": info.get("returnOnAssets"),
        # nim is a bank measure the Moscow table publishes and Yahoo does not,
        # and div_yield_pref needs a preferred line most of these do not have.
        "fundamentals_asof": _asof(info),
    }


_PERF_BLANK = {"ret_1y": None, "ret_ytd": None, "vol_1y": None,
               "max_dd_1y": None, "excess_vs_benchmark_1y": None,
               "beta_1y": None, "off_52w_high": None}


def _performance(asset, today=None):
    """The year, which the dossier otherwise stops sixty days short of.

    ret_60 and drawdown_60 say what the quarter did. A person reading a
    research note asks what the YEAR did and whether the index did better,
    and until this block existed the analyst had no way to answer either.
    Local: core/performance.py reads market.db and nothing else.
    """
    try:
        from config import radar_category
        from core.performance import summary

        bmk = BENCHMARK_BY_CLASS.get(radar_category(asset))
        year = summary(asset, "1Y", benchmark=bmk, today=today)
        ytd = summary(asset, "YTD", today=today)
    except Exception:
        return dict(_PERF_BLANK)
    if year.get("error"):
        return dict(_PERF_BLANK)
    cross = year.get("benchmark") or {}
    return {"ret_1y": _round(year.get("total_return")),
            "ret_ytd": None if ytd.get("error") else _round(ytd.get("total_return")),
            "vol_1y": _round(year.get("volatility")),
            "max_dd_1y": _round(year.get("max_drawdown")),
            "excess_vs_benchmark_1y": _round(cross.get("excess")),
            "beta_1y": _round(cross.get("beta")),
            "off_52w_high": _round(year.get("off_high"))}


def _round(value, places=4):
    return None if value is None else round(value, places)


_REGIME_BLANK = {"regime_trend": None, "regime_vol": None,
                 "regime_momentum": None, "rsi_14": None, "atr_vs_90d": None}
_MARKET_BLANK = {"breadth_above_sma50_pct": None,
                 "breadth_positive_20d_pct": None,
                 "cross_asset_corr": None, "cross_asset_corr_label": None}
_SECTOR_BLANK = {"sector_group": None, "sector_momentum": None,
                 "sector_trend": None}

# get_market_breadth reads every asset table in the database: 12.7s measured on
# 844 of them, against 0.1s for the per-asset regime. Market-wide answers are
# the same for every asset in a run, so they are computed once and held for the
# life of the process, the way _SMARTLAB_CACHE is. Inside the sweep loop this
# would have been 12.7s per asset instead of 12.7s per run.
_MARKET_CACHE = {}


def _regime(asset):
    """This asset's own regime: trend, volatility band, momentum, RSI.

    From regime_detector, which classifies off SMA, ATR and RSI over the price
    table and reaches no model, so nothing here is a channel of the ensemble's
    opinion. RSI is new to the dossier outright; atr_vs_90d measures today's
    ATR against a 90-bar norm, a much longer memory than vol_20_vs_60's.
    """
    try:
        import regime_detector

        r = regime_detector.get_asset_regime(asset) or {}
    except Exception:
        return dict(_REGIME_BLANK)
    if not r:
        return dict(_REGIME_BLANK)
    return {"regime_trend": r.get("trend"), "regime_vol": r.get("volatility"),
            "regime_momentum": r.get("momentum"), "rsi_14": r.get("rsi"),
            "atr_vs_90d": r.get("atr_ratio")}


def _market_state():
    """Breadth and cross-asset correlation, the same for every asset today.

    Breadth answers whether a fall was this name's or everyone's, one level
    above the single benchmark the dossier already carries. Average pairwise
    correlation is the other half: a market where everything moves together is
    a different place to be short than one where it does not.
    """
    if "state" not in _MARKET_CACHE:
        out = dict(_MARKET_BLANK)
        try:
            import regime_detector

            b = regime_detector.get_market_breadth() or {}
            out["breadth_above_sma50_pct"] = b.get("above_sma50_pct")
            out["breadth_positive_20d_pct"] = b.get("positive_20d_pct")
        except Exception:
            pass
        try:
            import correlation_alert

            c = correlation_alert.get_stress_indicator() or {}
            if c.get("label") != "N/A":
                out["cross_asset_corr"] = c.get("avg_corr")
                out["cross_asset_corr_label"] = c.get("label")
        except Exception:
            pass
        _MARKET_CACHE["state"] = out
    return dict(_MARKET_CACHE["state"])


def _sector_momentum_table():
    """{sector: (momentum_score, trend)}, computed once per process."""
    if "sectors" not in _MARKET_CACHE:
        table = {}
        try:
            import sector_rotation

            df = sector_rotation.get_sector_momentum()
            for _i, row in df.iterrows():
                table[row["Sector"]] = (float(row["Momentum_Score"]),
                                        row["Trend"])
        except Exception:
            table = {}
        _MARKET_CACHE["sectors"] = table
    return _MARKET_CACHE["sectors"]


def _sector_state(asset):
    """Whether this asset's sector is being bought or sold.

    The group comes from config.SECTOR_MAP, the project's canonical asset-to-
    sector map, NOT from the Yahoo `sector` field - so Moscow-listed names get
    a group (Russia) where their Yahoo sector is blank. SECTOR_MAP is curated
    rather than exhaustive, so an asset outside it keeps the blank shape: no
    sector is a true answer, not a missing one.
    """
    try:
        from config import SECTOR_MAP
    except Exception:
        return dict(_SECTOR_BLANK)
    group = next((g for g, names in SECTOR_MAP.items() if asset in names), None)
    if group is None:
        return dict(_SECTOR_BLANK)
    score, trend = _sector_momentum_table().get(group, (None, None))
    return {"sector_group": group, "sector_momentum": score,
            "sector_trend": trend}


def _headline_age(published, today=None):
    """Whole days from a feed's timestamp to today, or None if unparseable.

    A three-week-old headline and this morning's are different evidence and
    were indistinguishable while the block carried bare strings.
    """
    if not published:
        return None
    text = str(published)
    for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z",
                "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            when = datetime.datetime.strptime(text[:len(text)], fmt)
        except (ValueError, TypeError):
            continue
        base = today or datetime.date.today()
        return max(0, (base - when.date()).days)
    try:
        return max(0, ((today or datetime.date.today())
                       - datetime.date.fromisoformat(text[:10])).days)
    except (ValueError, TypeError):
        return None


def _names(asset):
    try:
        import news_analyzer

        return [news_analyzer.SEARCH_NAMES.get(asset, asset),
                news_analyzer.SEARCH_NAMES_RU.get(asset, "")]
    except Exception:
        return [asset]


def _words(text, min_len):
    return {w for w in str(text).lower().replace(",", " ").replace(".", " ").split()
            if len(w) >= min_len and not w.isdigit()}


def _company_words(asset):
    """Lower-case words that name the company, for spotting its own channels."""
    words = set().union(*(_words(n, 4) for n in _names(asset)))
    return words | {asset.lower()} if len(asset) >= 3 else words


def _stems(words):
    """Four-letter stems, so Sber, Sberbank and Сбер all meet one key."""
    return {w[:4] for w in words if len(w) >= 3}


def _relevant(title, asset, query=None):
    """Whether a title is about what was asked. Google News answered "Sberbank
    crypto trading" with Kalshi and an Ethereum explainer, and "Sberbank
    dividend" with an Indian company's payout (2026-09-24), and the model then
    cited "seven publishers" for news that was not about Sber at all.

    A title must name the company. A search that does not name it (a macro
    topic) must instead share half of its own significant words."""
    low = str(title).lower()
    company = _stems(_company_words(asset))
    q_words = _words(query or "", 4)
    if query is None or _stems(q_words) & company:
        return any(s in low for s in company)
    q = _stems(q_words)
    return not q or sum(s in low for s in q) * 2 >= len(q)


def diverse_headlines(items, asset, limit=NEWS_LIMIT, today=None, query=None):
    """Headlines spread across publishers, and how wide the spread is.

    At most NEWS_PER_PUBLISHER per publisher, taken newest first, so no single
    outlet can fill the block; nothing older than NEWS_MAX_AGE_DAYS; and a
    story from the company's own channel (the publisher's name contains the
    company's) is marked `company_own`, because that is the company describing
    itself. `news_publishers` counts the independent outlets actually shown,
    so a block carried by one voice says so instead of looking like a consensus.
    """
    own_words = _company_words(asset)
    rows = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        title = (it.get("title") or "").strip()
        if not title or not _relevant(title, asset, query):
            continue
        age = _headline_age(it.get("published"), today=today)
        if age is not None and age > NEWS_MAX_AGE_DAYS:
            continue
        source = (it.get("source") or "unknown")[:40]
        rows.append({"title": title[:180], "source": source, "age_days": age,
                     "company_own": any(w in source.lower() for w in own_words)})
    # unknown age last rather than first: a headline that would not say when
    # it was written does not get to lead.
    rows.sort(key=lambda h: (h["age_days"] is None, h["age_days"] or 0))
    per, out = {}, []
    for h in rows:
        key = h["source"].lower()
        if per.get(key, 0) >= NEWS_PER_PUBLISHER:
            continue
        per[key] = per.get(key, 0) + 1
        out.append(h)
        if len(out) >= limit:
            break
    publishers = len({h["source"].lower() for h in out if not h["company_own"]})
    return {"headlines": out, "news_publishers": publishers}


def _headlines(asset, today=None):
    """Raw titles from many publishers, no sentiment score. Google News is
    asked in English and, for Moscow names, in Russian, so it is two wires
    over dozens of outlets rather than one feed."""
    try:
        import news_analyzer

        items = news_analyzer.fetch_news(asset, max_articles=NEWS_LIMIT * 5) or []
    except Exception:
        items = []
    return diverse_headlines(items, asset, today=today)


# Which dossier blocks come off the network rather than out of market.db.
# Ordered, because they are printed as a run summary. macro is NOT here: it is
# read from a local calendar file, so an empty one says nothing about the
# connection and gets its own line.
NETWORK_BLOCKS = ("headlines", "fundamentals", "earnings")

# What kind of evidence each field is. Used to report, per run, which KINDS of
# evidence a judgment drew on: a count of cited fields hides the case that
# matters, which is a model reading nine returns and no news at all. Metadata
# (asset, date, bars_available) belongs to no block on purpose.
BLOCKS = {
    "price": ("close", "atr", "atr_pct"),
    "movement": ("ret_1", "ret_5", "ret_20", "ret_60", "streak_days"),
    "position": ("high_20", "low_20", "atr_to_high_20", "atr_to_low_20",
                 "drawdown_60"),
    "year": ("ret_1y", "ret_ytd", "vol_1y", "max_dd_1y",
             "excess_vs_benchmark_1y", "beta_1y", "off_52w_high"),
    "volatility": ("vol_20", "vol_20_vs_60", "rsi_14", "atr_vs_90d",
                   "regime_trend", "regime_vol", "regime_momentum"),
    "flow": ("volume_vs_20", "turnover", "gap_open", "range_atr"),
    "market": ("benchmark", "benchmark_ret_1", "benchmark_ret_20",
               "corr_to_benchmark_60", "vix_level", "vix_chg_20",
               "breadth_above_sma50_pct", "breadth_positive_20d_pct",
               "cross_asset_corr", "cross_asset_corr_label"),
    "sector": ("sector", "industry", "sector_group", "sector_momentum",
               "sector_trend"),
    "fundamentals": ("pe", "roe", "debt_ebitda", "div_yield", "market_cap",
                     "float_shares", "short_ratio", "beta", "ps", "pb",
                     "ev_ebitda", "ebitda_margin", "roa", "nim",
                     "div_yield_pref", "fundamentals_asof"),
    # The bank's calendar and the bank's rate are one subject: when it
    # decides, and what it decided last time.
    "news": ("headlines", "news_publishers"),
    "calendar": ("next_earnings", "macro_events", "ex_dividend_date",
                 "policy_rate", "policy_rate_prev", "policy_rate_direction",
                 "policy_rate_days_since_change", "policy_rate_bank"),
    "own_record": ("past_calls", "past_hit_rate", "past_last_call",
                   "past_last_outcome"),
    "macro_view": ("macro_view",),
}


def blocks_of(fields):
    """The set of block names the given field names touch."""
    wanted = set(fields)
    return {name for name, keys in BLOCKS.items() if wanted & set(keys)}


def available_blocks(dossier):
    """Blocks this dossier could actually be read from: at least one field in
    the block carried a value. A block that arrived blank is not an unread
    block, it is an absent one, and calling those the same thing is how a
    coverage line starts crying wolf on assets Yahoo cannot resolve."""
    return {name for name, keys in BLOCKS.items()
            if any(dossier.get(k) not in (None, [], "") for k in keys)}


def _applicable(asset):
    """(fundamentals_possible, earnings_possible) for this asset.

    The two are not the same question, which is why the first version of this
    summary told a person to check the network because SBER had no earnings
    date. can_have_earnings documents both of its reasons: called WITHOUT the
    asset it answers "is this a company at all", which is what decides whether
    fundamentals can exist; called WITH it, it also excludes Moscow-listed
    names, whose earnings this source genuinely cannot serve while their
    fundamentals come from Smart-Lab and are unaffected.
    """
    try:
        from config import FULL_ASSET_MAP
        from core.events import can_have_earnings

        symbol = FULL_ASSET_MAP.get(asset)
        return bool(can_have_earnings(symbol)), bool(
            can_have_earnings(symbol, asset))
    except Exception:
        return True, True


def filled_blocks(dossier):
    """Which network blocks arrived: 1 yes, 0 expected but empty, None n/a here.

    Per-block, not per-field: `sector` is legitimately absent for a Moscow name,
    so a field-level count would cry wolf on every sweep. A block counts as
    arrived when ANY of its fields did. None is the third state the first
    version lacked: an index has no earnings and gold has no P/E, and counting
    those as misses is what turned a correct run into a connection warning.
    """
    funda_ok, earn_ok = _applicable(dossier.get("asset"))
    return {
        "headlines": int(bool(dossier.get("headlines"))),
        "fundamentals": int(any(dossier.get(k) is not None for k in
                                ("sector", "market_cap", "beta", "pe", "roe",
                                 "div_yield"))) if funda_ok else None,
        "earnings": (int(dossier.get("next_earnings") is not None)
                     if earn_ok else None),
    }


def macro_status():
    """Why macro_events is empty, in the words of the actual cause.

    Returns None when there is nothing to report. The calendar is a local file
    that ships only as an example, so the honest message names the file rather
    than blaming the network for it.
    """
    import os

    from core import events

    if not os.path.exists(events.MACRO_PATH):
        return ("%s does not exist (only the .example), so no macro event "
                "reached any judgment" % os.path.basename(events.MACRO_PATH))
    if not events.load_macro():
        return "%s carries no usable events" % os.path.basename(events.MACRO_PATH)
    return None


def _as_of(asset, today):
    """The blocks whose value depends on WHEN you ask, resolved for `today`.

    today=None is the live path: everything is fetched exactly as before.

    today set means a historical judgment, and then most of this cannot be had
    honestly. Yahoo will not tell you last month's P/E, the news feeds will not
    give you last month's front page, and regime_detector, correlation_alert
    and sector_rotation all classify off the WHOLE price table with no date
    argument, so on a past date they answer using bars from AFTER it. Feeding
    any of that to a backfilled judgment is look-ahead, and look-ahead does not
    produce a weak measurement, it produces a flattering one - which is worse,
    because it reads as success.

    The agent's own record is the one block here that genuinely rewinds, and it
    is also the most dangerous one left unrewound: unfiltered it would tell a
    judgment dated in May how its May calls turned out.

    So a historical dossier keeps what is truly rewound - every price field,
    flow, market context, and the own record as of that date - and blanks the
    rest. It is thinner than a live one and must be read as such. The
    alternative was a backfill whose numbers could not be trusted at all.
    """
    if today is None:
        return {**_profile(asset), **_regime(asset), **_market_state(),
                **_sector_state(asset), **_headlines(asset), **_context(asset),
                **_performance(asset), **_policy_rate(asset),
                **_own_record(asset)}
    # The year block is on the rewinding side with the own record: it is
    # computed from market.db prices, which are dated, and core/performance.py
    # bounds the window at both ends for exactly this call.
    return {**PROFILE_BLANK, **_REGIME_BLANK, **_MARKET_BLANK, **_SECTOR_BLANK,
            "headlines": [], "news_publishers": None,
            "next_earnings": None, "macro_events": [],
            **_performance(asset, today=today),
            **_policy_rate(asset, today=today),
            **_own_record(asset, before=today)}


def build(asset, db_path=None, today=None):
    """One asset's dossier. Missing pieces are None, never absent, so that the
    prompt and the hash have a fixed shape regardless of what was available.

    `today` rewinds it: see _as_of for what can be rewound and what is blanked
    rather than faked.
    """
    bars = ohlc_series(asset, days=HISTORY_BARS, db_path=db_path)
    if today is not None:
        bars = [b for b in bars if b["date"] <= today]

    close = bars[-1]["close"] if bars else None
    atr = atr_abs(bars) if len(bars) >= ATR_PERIOD else None
    closes = [b["close"] for b in bars]

    high_20 = max(closes[-RECENT_BARS:]) if closes else None
    low_20 = min(closes[-RECENT_BARS:]) if closes else None
    high_60 = max(closes[-60:]) if closes else None
    vol_now = _realized_vol(closes, 20)
    vol_ref = _realized_vol(closes, 60)
    clv_1 = None
    if bars:
        b_last = bars[-1]
        hi_b, lo_b, cl_b = b_last.get("high"), b_last.get("low"), b_last.get("close")
        if hi_b is not None and lo_b is not None and cl_b is not None and hi_b > lo_b:
            clv_1 = round((cl_b - lo_b) / (hi_b - lo_b), 3)

    return {
        "asset": asset,
        "date": bars[-1]["date"] if bars else None,
        "close": close,
        "atr": atr,
        "atr_pct": (atr / close) if (atr and close) else None,
        "clv_1": clv_1,
        "ret_1": _pct(closes[-2], closes[-1]) if len(closes) >= 2 else None,
        "ret_5": _pct(closes[-6], closes[-1]) if len(closes) >= 6 else None,
        "ret_20": _pct(closes[-21], closes[-1]) if len(closes) >= 21 else None,
        "ret_60": _pct(closes[-61], closes[-1]) if len(closes) >= 61 else None,
        "high_20": high_20,
        "low_20": low_20,
        # The same two levels in the asset's own units of movement, which is
        # what makes "close to the low" mean something comparable across a
        # bond ETF and a small-cap.
        "atr_to_high_20": _atr_distance(close, high_20, atr),
        "atr_to_low_20": _atr_distance(close, low_20, atr),
        "drawdown_60": _pct(high_60, close) if high_60 else None,
        # Volatility measured against this asset's own recent norm rather than
        # an absolute threshold: 2 percent daily is calm for one name and a
        # crisis for another.
        "vol_20": vol_now,
        "vol_20_vs_60": (vol_now / vol_ref) if (vol_now and vol_ref) else None,
        "streak_days": _streak(closes),
        "bars_available": len(bars),
        **_flow(asset, bars, atr, db_path, today),
        **_market_context(asset, bars, db_path, today),
        **_as_of(asset, today),
        "lessons": _lessons(asset, today, db_path=db_path),
        # The day's top-down view (core/analyst/macro.py): regime, drivers and
        # the line for this asset's market. None when no recent view exists.
        "macro_view": _macro_view(asset, today),
    }


def _macro_view(asset, today):
    try:
        from core.analyst import hunt, macro

        day = str(today or datetime.date.today().isoformat())[:10]
        return macro.for_date(day, hunt.market_of(asset))
    except Exception:
        return None


def _lessons(asset, today, db_path=None):
    """The analyst's own lessons from resolved calls; [] on any failure."""
    try:
        from config import radar_category
        from core.analyst.lessons import lessons_for
        return lessons_for(asset, radar_category(asset), today=today, db_path=db_path)
    except Exception:
        return []


def dossier_hash(dossier):
    """A stable 16-hex digest, used as the LLM cache key.

    Rounded before hashing: an unchanged dossier must hash the same across
    runs, and raw floats out of sqlite do not reliably do that.
    """
    # lessons grow whenever `learn` runs; counting them would re-judge (and
    # re-pay for) every asset in the class after each run.
    rounded = {k: (round(v, 8) if isinstance(v, float) else v)
               for k, v in sorted(dossier.items()) if k != "lessons"}
    blob = json.dumps(rounded, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
