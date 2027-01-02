"""Sub-Hourly (`1m` & `1s`) Model Adaptation, Microstructure Scoring, and Live Signal Engine.

Bridges Atratus's calibrated daily/hourly signal architecture (`Session Split v4`,
`Session Timing Policy`, `Universal 1H RL`, `Sniper80` ATR levels, and Taleb tail gate)
onto continuous 1-minute (`1m`) and 1-second (`1s`) market streams:

1. Continuous-Time Sub-Hourly Snell Stopping Adaptation (`adapt_snell_subhourly`):
   Projects rolling `1m` / `1s` price-volume trajectories into the 24-dimensional
   `EXEC_FEATURE_NAMES` state space (scaled by `sqrt(60)` to hourly volatility units)
   and evaluates the trained `IntradayStoppingPolicy` (`intraday_universal*.cbm`) at
   second/minute resolution instead of waiting 60 minutes for an hourly bar close.
2. Live Microstructure Alpha (`compute_microstructure`):
   Computes intraday `VWAP`, signed `VWAP` z-discount, true/CLV Order Flow Imbalance
   (`OFI_1m` & `OFI_1s`), Level-1 Order Book Imbalance (`OBI`), Bid-Ask spread
   friction (`spread_bp`), 5-minute micro-momentum, and 14-minute `RSI`.
3. Unified Active Intraday Signals & Live Journal (`build_active_intraday_signals`,
   `build_live_board`, `reconcile_live_signals`):
   Powers both the instant `/intraday` Active Signals Hub and the streaming `/live`
   Live Trading Monitor, logging actionable entries into `live_signals_log` inside
   `intraday.db` and reconciling realized 15m and 60m outcomes in basis points.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta

import numpy as np

import live_intraday as li
from core import intraday_exec_rl as ier

_LIVE_BOARD_CACHE: dict[str, object] = {
    "ts": 0.0,
    "reconcile_ts": 0.0,
    "market": None,
    "board": None,
}
_CACHE_LOCK = threading.Lock()

# Typical session lengths in minutes by market for continuous session progress `f_pos`
SESSION_MINUTES = {
    "CRYPTO": 1440.0,
    "FOREX": 1440.0,
    "COMMOD": 1380.0,
    "RUS": 530.0,
    "EU": 510.0,
    "US": 390.0,
    "ETFS": 390.0,
    "INDICES": 390.0,
}

LIVE_ENGINE_VER = 11
LIVE_BUCKET_MINUTES = 1
MAX_SIGNALS_PER_MARKET_SIDE_HOUR = 12
MARKET_BUCKET_SIGNAL_CAP: dict[str, int] = {}
SCALP_HORIZONS: tuple[int, ...] = (5, 15, 30, 60)
HORIZON_COOLDOWN_MINUTES: dict[int, int] = {5: 1, 15: 2, 30: 3, 60: 4}
_EXEC_PROB_ROW_CACHE: dict[tuple, tuple[float, float | None, dict | None]] = {}
_EXEC_PROB_ROW_CACHE_TS = 0.0

CORE_LEADER_SET: frozenset[str] = frozenset({
    "BTC", "ETH", "SOL",
    "SBER", "LKOH", "OIL", "BRENT",
    "NVDA", "QQQ", "SPY", "ES_F", "NQ_F",
    "DAX", "ASML", "SAP",
    "EURUSD", "USDJPY", "GBPUSD",
    "GOLD",
})

MARKET_LEADERS: dict[str, tuple[str, ...]] = {
    "CRYPTO": ("BTC", "ETH"),
    "RUS": ("SBER", "LKOH", "BRENT"),
    "US": ("ES_F", "NQ_F", "QQQ", "SPY", "NVDA"),
    "ETFS": ("SPY", "QQQ"),
    "EU": ("DAX", "ASML", "SAP"),
    "FOREX": ("EURUSD", "USDJPY", "GBPUSD"),
    "COMMOD": ("GOLD", "BRENT", "OIL"),
    "INDICES": ("ES_F", "NQ_F", "SPY", "QQQ", "DAX"),
}


def resolve_asset_leaders(asset: str, market: str) -> tuple[str, ...]:
    """Return ordered cross-asset lead-lag drivers for `asset` excluding itself."""
    a_up = str(asset or "").upper()
    m_up = str(market or "US").upper()
    cands = MARKET_LEADERS.get(m_up, ("SPY", "QQQ"))
    return tuple(ld for ld in cands if ld != a_up)


def compute_lead_lag_signal(
    asset: str,
    market: str,
    side: int,
    b1m: list[dict],
    bars_1m_cache: dict[str, list[dict]],
) -> dict:
    """Compute causal 3m leader-follower catch-up gap (`lead_imp_bp`, `lag_gap_bp`, `catchup_ready`)."""
    zero = {
        "leader": "",
        "lead_imp_bp": 0.0,
        "lag_gap_bp": 0.0,
        "lead_ofi_3m": 0.0,
        "catchup_ready": False,
        "opposing_veto": False,
    }
    if len(b1m) < 4:
        return zero
    c0 = float(b1m[-1]["close"] or 0.0)
    c3 = float(b1m[-4]["close"] or 0.0)
    if c0 <= 0.0 or c3 <= 0.0:
        return zero
    own_r3 = (c0 / c3 - 1.0) * 10000.0
    leaders = resolve_asset_leaders(asset, market)
    q = 1.0 if int(side) >= 0 else -1.0

    best_ld = ""
    lead_imp = 0.0
    lead_ofi = 0.0
    for ld in leaders:
        lb = bars_1m_cache.get(ld)
        if not lb or len(lb) < 4:
            continue
        lc0 = float(lb[-1]["close"] or 0.0)
        lc3 = float(lb[-4]["close"] or 0.0)
        if lc0 <= 0.0 or lc3 <= 0.0:
            continue
        r3_ld = float(np.clip((lc0 / lc3 - 1.0) * 10000.0, -150.0, 150.0))
        if abs(r3_ld) > abs(lead_imp):
            lead_imp = r3_ld
            best_ld = ld
            w3 = lb[-3:]
            vs = sum(max(0.0, float(x.get("volume") or 0.0)) for x in w3)
            bvs = sum(max(0.0, float(x.get("buy_volume") or 0.0)) for x in w3)
            if vs > 0.0:
                lead_ofi = float(np.clip((2.0 * bvs - vs) / vs, -1.0, 1.0))
            else:
                path_abs = sum(abs(float(lb[k]["close"]) - float(lb[k - 1]["close"])) for k in range(len(lb) - 3, len(lb)))
                lead_ofi = float(np.clip((lc0 - lc3) / max(path_abs, 1e-9), -1.0, 1.0))

    if not best_ld:
        return zero
    lag_gap = float(np.clip(lead_imp - own_r3, -150.0, 150.0))
    catchup = bool(q * lead_imp >= 10.0 and q * lag_gap >= 7.0 and q * lead_ofi >= 0.08)
    opposing_veto = bool(q * lead_imp <= -11.0 and q * lead_ofi <= -0.15)
    return {
        "leader": best_ld,
        "lead_imp_bp": round(lead_imp, 1),
        "lag_gap_bp": round(lag_gap, 1),
        "lead_ofi_3m": round(lead_ofi, 3),
        "catchup_ready": catchup,
        "opposing_veto": opposing_veto,
    }


_CORE_ROTATION_CURSOR: dict[str, int] = {}
_ROTATION_CURSOR: dict[str, int] = {}

# Regional index exchange sessions for accurate 24h liquid-window gating
ASIAN_INDICES: frozenset[str] = frozenset({
    "NIKKEI", "KOSPI", "HANGSENG", "SHANGHAI", "TAIEX",
    "ASX200", "NZ50", "STI", "NIFTY", "SENSEX", "KLCI", "JAKARTA",
})
EU_INDICES: frozenset[str] = frozenset({
    "DAX", "CAC40", "ESTOXX50", "STOXX600", "FTSE100", "SMI",
    "IBEX35", "FTSEMIB", "AEX", "BEL20", "ATX", "PSI20",
    "OMXS30", "EURONEXT100", "WIG20",
})

# High-liquidity Tier-1/2 leaders scanned automatically across all 8 markets
_RAW_LIQUID_CORE: tuple[str, ...] = (
    # CRYPTO (all 53 assets in FULL_ASSET_MAP)
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT",
    "NEAR", "LTC", "BCH", "UNI", "APT", "SUI", "ARB", "OP", "FET", "RENDER",
    "INJ", "WLD", "PEPE", "TRX", "TON", "ATOM", "FIL", "XLM", "AAVE", "ETC",
    "HBAR", "ICP", "IMX", "LDO", "POL", "ONDO", "PENDLE", "RUNE", "SEI", "SHIB",
    "STX", "TAO", "VET", "ALGO", "GRT", "CRV", "JUP", "ENA", "CAKE", "CFX",
    "ENS", "PAXG", "SNX",
    # FOREX (all 34 pairs in FULL_ASSET_MAP)
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
    "EURGBP", "EURJPY", "GBPJPY", "AUDJPY", "EURCHF", "EURAUD", "EURCAD",
    "GBPAUD", "GBPCAD", "CHFJPY", "CADJPY", "USDMXN", "USDZAR",
    "AUDCAD", "AUDCHF", "AUDNZD", "EURNZD", "GBPCHF", "GBPNZD", "NZDJPY",
    "USDCNH", "USDNOK", "USDPLN", "USDRUB", "USDSEK", "USDSGD", "USDTRY",
    # COMMOD (core CME/ICE liquid futures)
    "GOLD", "MICROGOLD", "SILVER", "PLATINUM", "PALLADIUM", "OIL", "BRENT",
    "GAS", "GASOLINE", "HEATOIL", "COPPER", "ALUMINIUM", "WHEAT", "KCWHEAT",
    "CORN", "SOYBEAN", "SOYMEAL", "SOYOIL", "COFFEE", "SUGAR", "COTTON", "COCOA",
    # INDICES (regional US / EU / Asia)
    "SP500", "NASDAQ", "NASDAQ100", "DOW", "RUSSELL",
    "DAX", "CAC40", "ESTOXX50", "STOXX600", "FTSE100", "SMI", "IBEX35", "FTSEMIB", "AEX",
    "NIKKEI", "KOSPI", "HANGSENG", "SHANGHAI", "TAIEX", "ASX200", "NZ50", "STI", "NIFTY", "SENSEX",
    # RUS (MOEX liquid Tier-1/2 — exact FULL_ASSET_MAP keys)
    "SBER", "SBERP", "GAZP", "LKOH", "YNDX", "ROSN", "NVTK", "TATN", "TATNP",
    "PLZL", "CHMF", "NLMK", "SNGS", "SNGSP", "ALRS", "MOEX_EX", "OZON", "VTBR",
    "AFLT", "MTSS", "MGNT", "IRAO", "PHOR", "RUAL", "MAGN", "PIKK", "VKCO", "POSI",
    "ASTR", "SOFL", "HHRU", "TCSG", "TRNFP", "BSPB", "FLOT", "SVCB", "AFKS", "FEES",
    "HYDR", "TRMK", "SMLT", "WUSH", "RNFT", "SIBN",
    "CBOM", "RTKM", "MTLR", "RASP", "MSNG", "NMTP", "FIVE", "FIXP", "LENT", "MVID",
    "LSRG", "SGZH", "AKRN", "AQUA", "BANE", "BANEP", "BELU", "BSPBP", "MTLRP", "OGKB",
    # US (exact FULL_ASSET_MAP keys)
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AMD", "NFLX", "AVGO",
    "JPM", "V", "MA", "XOM", "CVX", "LLY", "UNH", "JNJ", "WMT", "COST",
    "HD", "PG", "BAC", "WFC", "GS", "MS", "CITI", "COIN", "MSTR", "PLTR",
    "UBER", "ABNB", "CRM", "ORCL", "ADBE", "NOW", "INTU", "PANW", "CRWD", "ZS",
    "SNOW", "DDOG", "NET", "MU", "QCOM", "INTC", "AMAT", "LRCX", "KLAC", "MRVL",
    "ARM", "SMCI", "DELL", "ANET", "GEV", "VST", "CEG", "CAT", "DE", "GE",
    "BA", "RTX", "LMT", "DIS", "NKE", "SBUX", "MCD", "KO", "PEP", "PFE",
    "MRK", "ABBV", "AMGN", "GILD", "TMO", "ISRG", "VRT", "ENPH", "FSLR", "BE",
    "NBIS", "CRWV", "GFS", "ADI", "GLW",
    # ETFS
    "SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "TLT", "IEF", "HYG", "LQD",
    "XLF", "XLK", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB", "SMH",
    "SOXX", "ARKK", "EEM", "FXI", "GDX", "USO", "UPRO",
    "TQQQ", "SQQQ", "SOXL", "SOXS", "SPXL", "SPXS", "SVIX", "UVXY", "TMF",
    # CME 23/5 Futures & MOEX FORTS Perpetuals
    "ES_F", "NQ_F", "YM_F", "RTY_F", "ZN_F", "ZB_F", "EUR_F", "JPY_F",
    "USDRUBF", "EURRUBF", "CNYRUBF", "IMOEXF", "GLDRUBF", "SBERF", "GAZPF",
    # EU (exact FULL_ASSET_MAP keys)
    "SAP", "ASML", "LVMH", "SIEMENS", "ALLIANZ", "TOTAL", "SANOFI",
    "AIRBUS", "BNP", "SCHNEIDER", "AIRLIQUIDE", "MERCEDES", "BMW", "VW",
    "ADIDAS", "DTELEKOM", "BAYER", "INFINEON", "ADYEN", "ING", "SHELL",
    "AZN", "HSBC", "BP", "UNILEVER", "RIO", "GSK", "ZURICH", "UBS", "NOVO",
    "NESTLE", "LOREAL", "HERMES", "SANTANDER", "ENEL", "IBERDROLA", "PORSCHE", "KERING",
    "RICHEMONT", "DIAGEO", "ABINBEV", "ABB", "AENA", "AHOLD", "ANGLO", "ASSAABLOY",
    "ATLASCOPCO", "BARCLAYS", "BASF", "BAT", "BBVA",
)
try:
    from config import ASSET_TYPES as _AT
    from config import FULL_ASSET_MAP as _FAM
    from config import MOEX_FORTS_ASSETS as _MFA

    LIQUID_CORE_UNIVERSE: tuple[str, ...] = tuple(dict.fromkeys(a for a in _RAW_LIQUID_CORE if a in _FAM))
    CME_24X5_FUTURES: frozenset[str] = frozenset(_AT.get("CME FUTURES", ()))
    MOEX_EVENING_FUTURES: frozenset[str] = frozenset(_MFA)
except Exception:
    LIQUID_CORE_UNIVERSE = tuple(dict.fromkeys(_RAW_LIQUID_CORE))
    CME_24X5_FUTURES = frozenset({"ES_F", "NQ_F", "YM_F", "RTY_F", "ZN_F", "ZB_F", "ZF_F", "ZT_F", "EUR_F", "JPY_F", "GBP_F", "AUD_F"})
    MOEX_EVENING_FUTURES = frozenset({"USDRUBF", "EURRUBF", "CNYRUBF", "IMOEXF", "GLDRUBF", "SBERF", "GAZPF"})
LIQUID_CORE_SET = frozenset(LIQUID_CORE_UNIVERSE)

_LIVE_MARKET_FRICTION_BP = {
    "CRYPTO": 4.0,
    "RUS": 4.5,
    "US": 2.0,
    "ETFS": 1.5,
    "FOREX": 1.5,
    "COMMOD": 3.0,
    "EU": 3.0,
    "INDICES": 2.0,
}


def is_liquid_session_utc(
    market: str,
    now_utc: datetime | None = None,
    asset: str | None = None,
) -> bool:
    """Return True only during liquid regular/active intraday hours (blocks dead after-hours/closed feeds)."""
    now = now_utc or datetime.now(UTC)
    m = str(market or "US").upper()
    a_up = str(asset or "").upper()
    if m == "CRYPTO":
        return True
    wd = now.weekday()  # 0=Mon .. 6=Sun
    hhmm = now.hour * 60 + now.minute
    if a_up in CME_24X5_FUTURES:
        # CME Globex 23/5: Sun 22:15 UTC .. Fri 21:00 UTC excluding daily 21:00..22:15 UTC maintenance
        if wd == 5:
            return False
        if wd == 6:
            return hhmm >= 22 * 60 + 15
        if wd == 4:
            return hhmm < 21 * 60
        return not (21 * 60 <= hhmm < 22 * 60 + 15)
    if a_up in MOEX_EVENING_FUTURES:
        if wd >= 5:
            return False
        if 11 * 60 <= hhmm < 11 * 60 + 5 or 15 * 60 + 45 <= hhmm < 16 * 60 + 5:
            return False  # MOEX FORTS clearing pauses
        return 6 * 60 <= hhmm <= 20 * 60 + 45
    if m in ("FOREX", "COMMOD"):
        # True 24/5 markets: pause only for the thin daily rollover/maintenance window (21:00..22:15 UTC)
        # and weekend close (Fri 21:00 UTC .. Sun 22:15 UTC).
        if wd == 5:
            return False
        if wd == 6:
            return hhmm >= 22 * 60 + 15
        if wd == 4:
            return hhmm < 21 * 60
        return not (21 * 60 <= hhmm < 22 * 60 + 15)
    if m == "INDICES" and a_up in ASIAN_INDICES:
        if wd == 5:
            return False
        if wd == 6:
            return hhmm >= 23 * 60 + 15
        if wd == 4:
            return hhmm <= 8 * 60 + 30
        return hhmm >= 23 * 60 + 15 or hhmm <= 8 * 60 + 30
    if m == "INDICES" and a_up in EU_INDICES:
        if wd >= 5:
            return False
        return 7 * 60 + 5 <= hhmm <= 16 * 60 + 30
    if wd >= 5:
        # MOEX weekend trading session: 10:00..18:50 MSK (07:00..15:50 UTC);
        # non-trading holiday weekends are still gated by the 35m feed freshness check.
        if m == "RUS":
            return 7 * 60 <= hhmm <= 15 * 60 + 50
        return False
    if m == "RUS":
        # MOEX main + active evening session: 07:00..20:45 UTC (10:00..23:45 MSK)
        return 7 * 60 <= hhmm <= 20 * 60 + 45
    if m == "EU":
        return 7 * 60 <= hhmm <= 16 * 60 + 30
    # US / ETFS / US INDICES: regular liquid session 14:35..20:55 UTC (avoids pre-market open gap)
    return 14 * 60 + 35 <= hhmm <= 20 * 60 + 55


def is_market_open_utc(
    market: str,
    now_utc: datetime | None = None,
    asset: str | None = None,
) -> bool:
    """Return True if `market` is in active regular or extended intraday trading hours (UTC)."""
    now = now_utc or datetime.now(UTC)
    m = str(market or "US").upper()
    a_up = str(asset or "").upper()
    if m == "CRYPTO":
        return True
    wd = now.weekday()  # 0=Mon .. 6=Sun
    hhmm = now.hour * 60 + now.minute
    if m == "INDICES" and a_up in ASIAN_INDICES:
        if wd == 5:
            return False
        if wd == 6:
            return hhmm >= 23 * 60
        if wd == 4:
            return hhmm <= 9 * 60
        return hhmm >= 23 * 60 or hhmm <= 9 * 60
    if m == "INDICES" and a_up in EU_INDICES:
        return wd < 5 and (7 * 60 <= hhmm <= 17 * 60)
    if wd >= 5:
        # MOEX weekend trading session: 09:45..19:00 MSK (06:45..16:00 UTC)
        if m == "RUS" and 6 * 60 + 45 <= hhmm <= 16 * 60:
            return True
        # Sunday evening futures/FX reopen after 21:00 UTC
        return bool(wd == 6 and m in ("FOREX", "COMMOD") and hhmm >= 21 * 60)
    if a_up in CME_24X5_FUTURES:
        # CME Globex 23/5: Sun 22:15 UTC .. Fri 21:00 UTC excluding daily 21:00..22:15 UTC maintenance
        if wd == 5:
            return False
        if wd == 6:
            return hhmm >= 22 * 60 + 15
        if wd == 4:
            return hhmm < 21 * 60
        return not (21 * 60 <= hhmm < 22 * 60 + 15)
    if a_up in MOEX_EVENING_FUTURES:
        if wd >= 5:
            return False
        if 11 * 60 <= hhmm < 11 * 60 + 5 or 15 * 60 + 45 <= hhmm < 16 * 60 + 5:
            return False  # MOEX FORTS clearing pauses
        return 6 * 60 <= hhmm <= 20 * 60 + 45
    if m in ("FOREX", "COMMOD"):
        return True
    if m == "RUS":
        # MOEX main + evening session: 06:50..20:55 UTC (09:50..23:55 MSK)
        return 6 * 60 + 45 <= hhmm <= 21 * 60
    if m == "EU":
        # European equities: 07:00..17:00 UTC
        return 7 * 60 <= hhmm <= 17 * 60
    # US / ETFS / INDICES including pre-market & after-hours: 08:00..23:59 UTC
    return 8 * 60 <= hhmm <= 23 * 60 + 59


def _feed_age_minutes(ts_str: str | None, now_utc: datetime | None = None) -> float | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_str))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        now = now_utc or datetime.now(UTC)
        return max(0.0, (now - dt).total_seconds() / 60.0)
    except Exception:
        return None


def compute_microstructure(
    bars_1m: list[dict],
    bars_1s: list[dict] | None = None,
    quote: dict | None = None,
    side: int = 1,
) -> dict:
    """Compute causal `1m` / `1s` microstructure features (`VWAP`, `OFI`, `OBI`, `RSI`, `sigma_h`)."""
    q_dir = 1.0 if side >= 0 else -1.0
    bars_1s = bars_1s or []

    # Current price: prefer freshest 1s close or live quote
    last_1m_px = float(bars_1m[-1]["close"]) if bars_1m else 0.0
    last_1s_px = float(bars_1s[-1]["close"]) if bars_1s else 0.0
    q_px = float(quote["last"]) if (quote and quote.get("last")) else 0.0

    ts_1m = bars_1m[-1]["ts"] if bars_1m else ""
    ts_1s = bars_1s[-1]["ts"] if bars_1s else ""
    ts_q = str(quote.get("ts") or "") if quote else ""

    # Guard against stale/corrupt quote timestamps jumping far ahead of the 1m candle tape
    use_quote_ts = bool(ts_q)
    if ts_q and ts_1m and ts_q > ts_1m:
        try:
            dt_q = datetime.fromisoformat(ts_q)
            dt_1m = datetime.fromisoformat(ts_1m)
            if dt_q.tzinfo is None:
                dt_q = dt_q.replace(tzinfo=UTC)
            if dt_1m.tzinfo is None:
                dt_1m = dt_1m.replace(tzinfo=UTC)
            if (dt_q - dt_1m).total_seconds() > 1800.0:
                use_quote_ts = False
        except Exception:
            pass

    best_ts = max(ts_1m, ts_1s, ts_q if use_quote_ts else "")
    if ts_1s and ts_1s >= ts_1m and last_1s_px > 0:
        price = last_1s_px
    elif use_quote_ts and ts_q >= ts_1m and q_px > 0:
        price = q_px
    else:
        price = last_1m_px or q_px or last_1s_px

    if not bars_1m and price <= 0:
        return {
            "price": 0.0,
            "ts": "",
            "vwap": None,
            "vwap_z": 0.0,
            "ofi_1m": 0.0,
            "ofi_3m": 0.0,
            "ofi_5m": 0.0,
            "ofi_30m": 0.0,
            "ofi_1s": None,
            "ofi": 0.0,
            "obi": None,
            "microprice": None,
            "micro_edge_bp": 0.0,
            "l2_obi": None,
            "vpin": 0.0,
            "signed_vpin": 0.0,
            "ws_live": False,
            "zero_vol_feed": False,
            "bar_clv": 0.0,
            "med_1m_turnover": 0.0,
            "flat_1m_share": 0.0,
            "spread_bp": float(quote.get("spread_bp") or 0.0) if quote else 0.0,
            "bid": quote.get("bid") if quote else None,
            "ask": quote.get("ask") if quote else None,
            "rsi_14m": 50.0,
            "ret_2m_bp": 0.0,
            "ret_5m_bp": 0.0,
            "ret_15m_bp": 0.0,
            "ret_60m_bp": 0.0,
            "ret_180m_bp": 0.0,
            "ret_session_bp": 0.0,
            "sigma_h": 0.008,
            "session_pos": 0.5,
            "loc_in_day": 0.5,
            "feed_tf": "1H",
        }

    # Filter bars belonging to current UTC calendar session (or trailing 390 bars if <15 bars today)
    if bars_1m:
        latest_day = bars_1m[-1]["ts"][:10]
        sess_bars = [b for b in bars_1m if b["ts"][:10] == latest_day]
        if len(sess_bars) < 12:
            sess_bars = bars_1m[-min(len(bars_1m), 240):]
    else:
        sess_bars = []

    closes = np.array([float(b["close"]) for b in bars_1m], dtype=float) if bars_1m else np.array([price])
    if price > 0 and len(closes):
        closes[-1] = price

    # 1. Intraday Session VWAP and signed VWAP Z-discount
    vwap = None
    vwap_z = 0.0
    tot_v = 0.0
    med_1m_turnover = 0.0
    sess_open = price
    sess_hi = price
    sess_lo = price
    is_fx_mkt = bool(quote and str(quote.get("market") or "").upper() == "FOREX")
    min_std_frac = 0.0006 if is_fx_mkt else 0.0015
    if sess_bars:
        sess_open = float(sess_bars[0]["open"] or sess_bars[0]["close"])
        tp_arr = np.array([(b["high"] + b["low"] + b["close"]) / 3.0 for b in sess_bars], dtype=float)
        vol_arr = np.array([max(0.0, float(b.get("volume") or 0.0)) for b in sess_bars], dtype=float)
        sess_hi = max(float(max(b["high"] for b in sess_bars)), price)
        sess_lo = min(float(min(b["low"] for b in sess_bars)), price)
        tot_v = float(np.sum(vol_arr))
        if tot_v > 0:
            vwap = float(np.sum(tp_arr * vol_arr) / tot_v)
            var_vwap = float(np.sum(vol_arr * (tp_arr - vwap) ** 2) / tot_v)
            std_vwap = max(math.sqrt(max(var_vwap, 0.0)), price * min_std_frac)
            turn_arr = tp_arr * vol_arr
            med_1m_turnover = float(max(np.median(turn_arr), 0.45 * np.mean(turn_arr)))
        else:
            vwap = float(np.mean(tp_arr))
            std_vwap = max(float(np.std(tp_arr)), price * min_std_frac)
        # Positive `vwap_z` means favorable discount (buying below VWAP or shorting above VWAP)
        vwap_z = float(np.clip(-q_dir * (price - vwap) / std_vwap, -4.0, 4.0))
    elif quote and quote.get("waprice"):
        vwap = float(quote["waprice"])

    # 2. Order Flow Imbalance (OFI) over trailing 3m, 5m, 15m (`ofi_1m`), 30m, and 60s (`ofi_1s`)
    def _window_ofi(win_bars: list[dict]) -> float:
        if not win_bars:
            return 0.0
        vs = sum(max(0.0, float(b.get("volume") or 0.0)) for b in win_bars)
        bvs = sum(max(0.0, float(b.get("buy_volume") or 0.0)) for b in win_bars)
        if vs > 0:
            return float(np.clip((2.0 * bvs - vs) / vs, -1.0, 1.0))
        num = sum((float(b["close"]) - float(b["open"])) for b in win_bars)
        den = sum(max(float(b["high"]) - float(b["low"]), 1e-12) for b in win_bars)
        return float(np.clip(num / max(den, 1e-12), -1.0, 1.0))

    ofi_1m = 0.0
    ofi_3m = 0.0
    ofi_5m = 0.0
    ofi_30m = 0.0
    bar_clv = 0.0
    flat_1m_share = 0.0
    swing_bp = None
    bars_30m_count = None
    if bars_1m:
        win1m = bars_1m[-15:]
        ofi_3m = _window_ofi(bars_1m[-3:])
        ofi_5m = _window_ofi(bars_1m[-5:])
        ofi_1m = _window_ofi(win1m)
        ofi_30m = _window_ofi(bars_1m[-30:])

        lb = bars_1m[-1]
        lb_rng = max(float(lb["high"]) - float(lb["low"]), 1e-12)
        bar_clv = float(np.clip((2.0 * float(lb["close"]) - float(lb["high"]) - float(lb["low"])) / lb_rng, -1.0, 1.0))
        w30 = bars_1m[-30:]
        flat_1m_share = float(np.mean([1.0 if float(b["high"]) == float(b["low"]) else 0.0 for b in w30]))

        if price > 0 and len(win1m) >= 5:
            atr_1m = float(np.mean([max(float(b["high"]) - float(b["low"]), 0.0) for b in win1m]))
            swing_bp = round(max(atr_1m * 3.87 / price * 10000.0, 4.0 if is_fx_mkt else 8.0), 1)

        try:
            dt_last_1m = datetime.fromisoformat(str(bars_1m[-1]["ts"]))
            if dt_last_1m.tzinfo is None:
                dt_last_1m = dt_last_1m.replace(tzinfo=UTC)
            cut_30m = (dt_last_1m - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
            bars_30m_count = sum(1 for b in bars_1m[-40:] if str(b["ts"]) >= cut_30m)
        except Exception:
            bars_30m_count = len(bars_1m[-30:])

    ofi_1s = None
    if bars_1s:
        win1s = bars_1s[-60:]
        vs_sum = sum(max(0.0, float(b.get("volume") or 0.0)) for b in win1s)
        bvs_sum = sum(max(0.0, float(b.get("buy_volume") or 0.0)) for b in win1s)
        if vs_sum > 0:
            ofi_1s = float(np.clip((2.0 * bvs_sum - vs_sum) / vs_sum, -1.0, 1.0))

    ofi_blend = float(0.55 * ofi_1s + 0.45 * ofi_1m) if ofi_1s is not None else ofi_1m

    # 3. Level-1 Order Book Imbalance (OBI) & One-Sided Limit-Lock Detection
    obi = None
    one_sided_book = False
    if quote:
        b_px = quote.get("bid")
        a_px = quote.get("ask")
        has_bid = b_px is not None and not math.isnan(float(b_px)) and float(b_px) > 0
        has_ask = a_px is not None and not math.isnan(float(a_px)) and float(a_px) > 0
        if (has_bid and not has_ask) or (has_ask and not has_bid):
            one_sided_book = True
        if quote.get("bid_qty") is not None and quote.get("ask_qty") is not None:
            bq = float(quote["bid_qty"] or 0.0)
            aq = float(quote["ask_qty"] or 0.0)
            if not math.isnan(bq) and not math.isnan(aq) and (bq + aq > 0):
                obi = float(np.clip((bq - aq) / (bq + aq), -1.0, 1.0))

    # 4. Realized minute volatility scaled to hourly sigma_h (`sqrt(60) * std(r_1m)`)
    if len(closes) >= 10:
        rets_1m = np.diff(np.log(np.maximum(closes[-120:], 1e-12)))
        sig_1m = float(np.std(rets_1m)) if len(rets_1m) > 1 else 0.001
        sigma_h = float(np.clip(sig_1m * math.sqrt(60.0), 0.0015, 0.12))
    else:
        sigma_h = 0.008

    # 5. Short-horizon returns & 14-bar 1m RSI
    def _ret_bp(lag: int) -> float:
        if len(closes) > lag and closes[-1 - lag] > 0:
            return float((price / closes[-1 - lag] - 1.0) * 10000.0)
        return 0.0

    ret_2m_bp = _ret_bp(2)
    ret_5m_bp = _ret_bp(5)
    ret_15m_bp = _ret_bp(15)
    ret_60m_bp = _ret_bp(min(60, max(1, len(closes) - 1)))
    ret_180m_bp = _ret_bp(min(180, max(1, len(closes) - 1)))
    ret_session_bp = float((price / sess_open - 1.0) * 10000.0) if sess_open > 0 else 0.0

    rsi_14m = 50.0
    if len(closes) >= 15:
        diffs = np.diff(closes[-15:])
        gains = float(np.mean(np.maximum(diffs, 0.0)))
        losses = float(np.mean(np.maximum(-diffs, 0.0)))
        if gains + losses > 1e-12:
            rsi_14m = round(100.0 * gains / (gains + losses), 1)

    loc_in_day = float(np.clip((price - sess_lo) / max(sess_hi - sess_lo, 1e-12), 0.0, 1.0)) if sess_hi > sess_lo else 0.5

    # Path efficiency over trailing 30 minutes
    if len(closes) >= 12:
        w_cl = closes[-min(30, len(closes)):]
        net_move = abs(float(w_cl[-1] - w_cl[0]))
        tot_path = float(np.sum(np.abs(np.diff(w_cl))))
        path_eff = float(np.clip(net_move / max(tot_path, 1e-12), 0.0, 1.0))
    else:
        path_eff = 0.5

    feed_tf = "1s + 1m" if bars_1s else ("1m + L1" if (quote and quote.get("bid")) else ("1m" if bars_1m else "L1"))

    from core import live_ws_stream

    mp, micro_edge_bp = live_ws_stream.compute_stoikov_microprice(
        quote.get("bid") if quote else None,
        quote.get("ask") if quote else None,
        quote.get("bid_qty") if quote else None,
        quote.get("ask_qty") if quote else None,
    )
    if quote and quote.get("microprice") is not None:
        mp = float(quote["microprice"])
        micro_edge_bp = float(quote.get("micro_edge_bp") or micro_edge_bp)
    l2_obi = float(quote["l2_obi"]) if (quote and quote.get("l2_obi") is not None) else None
    vpin_val, signed_vpin = live_ws_stream.compute_vpin(bars_1s if len(bars_1s) >= 12 else bars_1m[-30:])
    ws_live = bool(quote and str(quote.get("source") or "").startswith("binance_ws"))

    return {
        "price": price,
        "ts": best_ts,
        "bar_1m_ts": ts_1m,
        "vwap": vwap,
        "vwap_z": round(vwap_z, 2),
        "ofi_1m": round(ofi_1m, 3),
        "ofi_3m": round(ofi_3m, 3),
        "ofi_5m": round(ofi_5m, 3),
        "ofi_30m": round(ofi_30m, 3),
        "ofi_1s": round(ofi_1s, 3) if ofi_1s is not None else None,
        "ofi": round(ofi_blend, 3),
        "obi": round(obi, 3) if obi is not None else None,
        "microprice": round(mp, 8) if mp is not None else None,
        "micro_edge_bp": round(float(micro_edge_bp), 2),
        "l2_obi": round(l2_obi, 3) if l2_obi is not None else None,
        "vpin": vpin_val,
        "signed_vpin": signed_vpin,
        "ws_live": ws_live,
        "zero_vol_feed": bool(tot_v <= 0.0),
        "bar_clv": round(bar_clv, 3),
        "med_1m_turnover": round(med_1m_turnover, 1),
        "flat_1m_share": round(flat_1m_share, 3),
        "one_sided_book": one_sided_book,
        "spread_bp": float(quote.get("spread_bp") or 0.0) if quote else 0.0,
        "bid": quote.get("bid") if quote else None,
        "ask": quote.get("ask") if quote else None,
        "rsi_14m": rsi_14m,
        "ret_2m_bp": round(ret_2m_bp, 1),
        "ret_5m_bp": round(ret_5m_bp, 1),
        "ret_15m_bp": round(ret_15m_bp, 1),
        "ret_60m_bp": round(ret_60m_bp, 1),
        "ret_180m_bp": round(ret_180m_bp, 1),
        "ret_session_bp": round(ret_session_bp, 1),
        "sigma_h": sigma_h,
        "swing_bp": swing_bp,
        "bars_30m_count": bars_30m_count,
        "sess_bars_count": len(sess_bars),
        "loc_in_day": round(loc_in_day, 3),
        "path_eff": round(path_eff, 3),
        "feed_tf": feed_tf,
    }


_INTRADAY_POLICY_CACHE: dict[str, object] = {"mtime": None, "policy": None}
_MACRO_TODAY_CACHE: dict[tuple[str, str, str], tuple[float, float, float, float]] = {}
_MACRO_TODAY_DATE: str = ""
_ACTIVE_SIGNALS_CACHE: dict[tuple[str, str, int], tuple[float, dict]] = {}


def _load_intraday_policy_fast():
    """Load only the IntradayStoppingPolicy (CatBoost DoubleQ) without importing torch/DPG/IQL."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mdir = os.path.join(base_dir, "models", "rl")
    p_a = os.path.join(mdir, "intraday_universal.cbm")
    p_b = os.path.join(mdir, "intraday_universal_b.cbm")
    if not (os.path.exists(p_a) and os.path.exists(p_b)):
        p_a = os.path.join(mdir, "intraday_fqi_a.cbm")
        p_b = os.path.join(mdir, "intraday_fqi_b.cbm")
    p_meta = os.path.join(mdir, "intraday_universal_meta.json")
    if not (os.path.exists(p_a) and os.path.exists(p_b)):
        return None
    sig = (os.path.getmtime(p_a), os.path.getmtime(p_b), os.path.getmtime(p_meta) if os.path.exists(p_meta) else 0.0)
    if _INTRADAY_POLICY_CACHE["mtime"] == sig and _INTRADAY_POLICY_CACHE["policy"] is not None:
        return _INTRADAY_POLICY_CACHE["policy"]
    try:
        import json as _json

        from catboost import CatBoostRegressor

        from core import intraday_exec_rl as ier
        from core import timing_fqi as fq

        intra_meta = {}
        if os.path.exists(p_meta):
            with open(p_meta, encoding="utf-8") as fh:
                intra_meta = _json.load(fh)
        f_a, f_b = CatBoostRegressor(), CatBoostRegressor()
        f_a.load_model(p_a)
        f_b.load_model(p_b)
        pol = ier.IntradayStoppingPolicy(
            fq.DoubleQ(f_a, f_b),
            wait_threshold=float(intra_meta.get("wait_threshold", 0.02)),
        )
        _INTRADAY_POLICY_CACHE["mtime"] = sig
        _INTRADAY_POLICY_CACHE["policy"] = pol
        return pol
    except Exception:
        return None


def _macro_today_features(asset: str, market: str, today_s: str) -> tuple[float, float, float, float]:
    """Cached per-day 4-channel macro context lookup (avoids repeated DataFrame scans per poll)."""
    global _MACRO_TODAY_DATE
    if _MACRO_TODAY_DATE != today_s:
        _MACRO_TODAY_CACHE.clear()
        _MACRO_TODAY_DATE = today_s
    key = (today_s, asset, market or "US")
    cached = _MACRO_TODAY_CACHE.get(key)
    if cached is not None:
        return cached
    ms_v = lq_v = fl_v = ev_v = 0.0
    try:
        from core import macro_context as mc

        ctx = mc.get_store().features_for_dates(asset, market or "US", [today_s])
        ms_v = float(np.clip(ctx["macro_stress_c"][0], -1.0, 1.0))
        lq_v = float(np.clip(ctx["liq_credit_c"][0], -1.0, 1.0))
        fl_v = float(np.clip(ctx["flow_crowd_c"][0], -1.0, 1.0))
        ev_v = float(np.clip(ctx["event_risk_f"][0], 0.0, 1.0))
    except Exception:
        pass
    val = (ms_v, lq_v, fl_v, ev_v)
    _MACRO_TODAY_CACHE[key] = val
    return val


def adapt_snell_subhourly(
    asset: str,
    market: str,
    side: int,
    sig_strength: float,
    micro: dict,
    fallback_wait_bp: float = 0.0,
) -> float:
    """Evaluate trained `IntradayStoppingPolicy` on continuous sub-hourly (`1m`/`1s`) state."""
    if not micro or micro.get("price", 0.0) <= 0:
        return float(fallback_wait_bp)

    policy = _load_intraday_policy_fast()
    if policy is None:
        return float(fallback_wait_bp)

    model = getattr(policy, "model", None)
    if model is None:
        return float(fallback_wait_bp)

    q = 1.0 if side >= 0 else -1.0
    sig_h = max(float(micro.get("sigma_h") or 0.008), 1e-4)
    sess_total_min = SESSION_MINUTES.get(market, 390.0)
    elapsed_min = float(max(1, int(micro.get("sess_bars_count") or 60)))
    f_pos = float(np.clip(elapsed_min / sess_total_min, 0.0, 1.0))
    rem_frac = float(np.clip(1.0 - f_pos, 0.0, 1.0))
    bars_left_est = float(np.clip((sess_total_min - elapsed_min) / 60.0, 0.0, 24.0))

    r1h = (micro.get("ret_60m_bp") or 0.0) / 10000.0 / sig_h
    r3h = (micro.get("ret_180m_bp") or 0.0) / 10000.0 / sig_h
    r_open = (micro.get("ret_session_bp") or 0.0) / 10000.0 / sig_h
    loc = float(micro.get("loc_in_day") or 0.5)
    q_loc = loc if q > 0 else (1.0 - loc)
    dow = float(min(4, datetime.now(UTC).weekday())) / 4.0

    # Macro 4-channel universal context (cached per asset per UTC day)
    today_s = datetime.now(UTC).strftime("%Y-%m-%d")
    ms_v, lq_v, fl_v, ev_v = _macro_today_features(asset, market or "US", today_s)

    X = np.array([[
        1.0 if elapsed_min <= 45.0 else 0.0,           # bar_is_zero
        f_pos,                                         # f_pos
        rem_frac,                                      # rem_frac
        bars_left_est / 10.0,                          # bars_left_est
        float(np.clip(q * r1h, -6.0, 6.0)),            # q_r1
        float(np.clip(q * r3h, -8.0, 8.0)),            # q_r3
        float(np.clip(q * r3h * 1.2, -10.0, 10.0)),    # q_r6
        float(np.clip(q * r_open, -10.0, 10.0)),       # q_r_open
        0.0,                                           # q_gap
        q_loc,                                         # q_loc
        float(np.clip(q * r1h, -6.0, 6.0)),            # q_prev_ret
        float(np.clip(q * r3h * 0.5, -6.0, 6.0)),      # q_trend5
        float(np.clip(-q * r_open, -10.0, 10.0)),      # q_d_prev_ext
        1.0,                                           # f_rv6
        1.0,                                           # f_bar_range
        float(micro.get("path_eff") or 0.5),           # f_path_eff
        1.0,                                           # f_vol_rel
        dow,                                           # f_dow
        float(sig_strength),                           # sig_strength
        q,                                             # q_sign
        ms_v,                                          # macro_stress_c
        lq_v,                                          # liq_credit_c
        fl_v,                                          # flow_crowd_c
        ev_v,                                          # event_risk_f
    ]], dtype=np.float32)

    try:
        X_in = ier._slice_exec_X(model, X)
        w_sigma = float(np.asarray(model.predict(X_in)).ravel()[0])
        return round(float(w_sigma * sig_h * 10000.0), 1)
    except Exception:
        return float(fallback_wait_bp)


def decide_live_execution(
    side: int,
    base_1h_decision: str,
    live_wait_bp: float,
    micro: dict,
    entry_low: float | None = None,
    entry_high: float | None = None,
    stop: float | None = None,
    target: float | None = None,
    online_policy: dict | None = None,
    online_q_bp: float = 0.0,
    max_spread_bp: float = 45.0,
    confluence: int = 2,
    feed_age_min: float | None = None,
    market: str | None = None,
    asset_guard: dict | None = None,
    side_guard: dict | None = None,
    enforce_session_hours: bool = False,
    bar_1m_age_min: float | None = None,
    mkt_ret_15m_bp: float | None = None,
    mkt_ret_60m_bp: float | None = None,
    target_precision: float = 80.0,
    now_utc: datetime | None = None,
    pure_intraday_flow: bool = False,
    mkt_ret_5m_bp: float | None = None,
    mkt_breadth_15m: float | None = None,
    mkt_breadth_60m: float | None = None,
    conviction_votes: int = 0,
    asset: str | None = None,
    is_live_60m_scalp: bool = False,
    lead_lag: dict | None = None,
    tcn_prob: float | None = None,
    horizon_min: int = 60,
) -> tuple[str, float, str]:
    """Synthesize sub-hourly Snell `live_wait_bp`, `VWAP`, `OFI`, `Sniper80` levels, and Online RL.

    Returns `(live_verdict, exec_score_0_100, human_reason)`.
    """
    q = 1.0 if side >= 0 else -1.0
    px = float(micro.get("price") or 0.0)
    vwap = micro.get("vwap")
    vwap_z = float(micro.get("vwap_z") or 0.0)
    ofi_raw = float(micro.get("ofi") or 0.0)
    ofi_signed = q * ofi_raw
    ofi_5m_raw = micro.get("ofi_5m")
    ofi_5m_signed = q * float(ofi_5m_raw) if ofi_5m_raw is not None else ofi_signed
    spread_bp = float(micro.get("spread_bp") or 0.0)
    rsi = float(micro.get("rsi_14m") or 50.0)
    ret_5m_signed = q * float(micro.get("ret_5m_bp") or 0.0)
    ret_15m_signed = q * float(micro.get("ret_15m_bp") or 0.0)
    ret_sess_signed = q * float(micro.get("ret_session_bp") or 0.0)
    mkt_up = str(market or "").upper()
    zero_vol_feed = bool(micro.get("zero_vol_feed")) if "zero_vol_feed" in micro else (abs(ofi_raw) < 1e-4)

    # Trust-Region Online RL parameters (identity defaults when ANCHOR / cold-start)
    snell_thr = float((online_policy or {}).get("snell_thr_bp") or 14.0)
    w_vwap = float((online_policy or {}).get("w_vwap") or 1.0)
    w_ofi = float((online_policy or {}).get("w_ofi") or 1.0)
    caution_score = float((online_policy or {}).get("caution_score") or 0.0)
    rl_adopted = bool(online_policy and online_policy.get("status") == "ADOPTED")

    # Check stop / target proximity first (skip when barriers are freshly anchored for 60m scalp entry)
    if not is_live_60m_scalp:
        if px > 0 and stop and stop > 0 and ((side > 0 and px <= stop) or (side < 0 and px >= stop)):
            return "STOP BREACHED", 10.0, "Price crossed protective stop level"
        if px > 0 and target and target > 0 and entry_high and entry_low:
            mid_e = 0.5 * (entry_low + entry_high)
            denom = abs(target - mid_e)
            if denom > 1e-9:
                prog = q * (px - mid_e) / denom
                if prog >= 0.88:
                    return "TAKE PROFIT NEAR", 88.0, "Target almost reached (>= 88% of move)"

    in_zone = False
    favorable_to_zone = False
    if px > 0 and entry_low and entry_high and entry_high >= entry_low > 0:
        in_zone = (entry_low * 0.998 <= px <= entry_high * 1.002)
        favorable_to_zone = (px <= entry_high) if side > 0 else (px >= entry_low)

    # Composite execution readiness score [0..100] with bounded Trust-Region Online RL adjustment
    score = 54.0 - caution_score + min(max(confluence - 1, 0) * 4.5, 13.5)
    score += float(np.clip(-live_wait_bp * 0.45, -18.0, 16.0))
    # Reward sweet-spot VWAP discount [0.20..2.0z]; penalize extreme >2.2z climax exhaustion
    vz_eff = min(vwap_z, 1.85) if vwap_z <= 2.20 else (1.85 - (vwap_z - 2.20) * 2.5)
    score += float(np.clip(vz_eff * 7.0 * w_vwap, -16.0, 13.5))
    score += float(np.clip(ofi_signed * 22.0 * w_ofi, -18.0, 18.0))
    if ofi_5m_raw is not None:
        if ofi_5m_signed >= 0.15:
            score += 3.5
        elif ofi_5m_signed < 0.0:
            score -= 8.0
    obi_val = micro.get("obi")
    if obi_val is not None:
        obi_signed = q * float(obi_val)
        score += float(np.clip(obi_signed * 6.0, -6.0, 6.0))
        if obi_signed < -0.55:
            score -= 8.0
    score += float(np.clip(ret_5m_signed * 0.18, -8.0, 5.0))
    score += float(np.clip(ret_15m_signed * 0.10, -8.0, 5.0))
    if mkt_ret_15m_bp is not None:
        score += float(np.clip(q * float(mkt_ret_15m_bp) * 0.45, -6.0, 6.0))
    if rl_adopted:
        score += float(np.clip(online_q_bp * 0.5, -6.0, 6.0))
    if in_zone:
        score += 10.0
    elif favorable_to_zone:
        score += 5.0
    if spread_bp > 35.0:
        score -= 15.0
    if (side > 0 and rsi > 75.0) or (side < 0 and rsi < 25.0):
        score -= 12.0
    if ret_5m_signed > 25.0 and vwap_z < 0.25:
        score -= 10.0
    if ret_15m_signed < -12.0 and ofi_signed < 0.12:
        score -= 14.0
    score = round(float(np.clip(score, 5.0, 96.0)), 1)

    # One-sided order book guard (catches exchange price-limit locks / auctions like MOEX limit-up)
    if micro.get("one_sided_book"):
        return "WAIT SPREAD", min(score, 38.0), "One-sided order book (price limit / auction lock)"
    if spread_bp > float(max_spread_bp):
        return "WAIT SPREAD", score, f"Wide order-book spread ({spread_bp:.0f} bp > {max_spread_bp:.0f} bp)"

    # Freshness, liquid session hours, & live VWAP presence guard: never fire blind/after-hours entries
    cur_dt = now_utc or datetime.now(UTC)
    if enforce_session_hours and mkt_up and not is_liquid_session_utc(mkt_up, now_utc=cur_dt, asset=asset):
        return "WAIT PULLBACK", min(score, 45.0), f"Outside liquid {mkt_up} session hours (after-hours / closed)"
    if enforce_session_hours and mkt_up == "RUS" and side < 0 and cur_dt.weekday() >= 5:
        return "WAIT PULLBACK", min(score, 48.0), "Weekend MOEX short throttle (thin weekend liquidity)"
    if vwap is None or float(vwap) <= 0:
        return "WAIT PULLBACK", min(score, 52.0), "Awaiting live 1m VWAP bars"
    if feed_age_min is not None and feed_age_min > 35.0:
        return "WAIT PULLBACK", min(score, 48.0), f"Market closed or stale feed ({feed_age_min:.0f}m old)"
    if enforce_session_hours:
        if bar_1m_age_min is not None and bar_1m_age_min > 16.0:
            return "WAIT PULLBACK", min(score, 50.0), f"Illiquid or stale 1m trade tape ({bar_1m_age_min:.0f}m since last trade)"
        nb30 = micro.get("bars_30m_count")
        min_b30 = 4 if mkt_up == "RUS" else (6 if mkt_up in ("EU", "COMMOD") else 10)
        if nb30 is not None and int(nb30) < min_b30 and mkt_up not in ("FOREX", "INDICES"):
            return "WAIT PULLBACK", min(score, 52.0), f"Thin 1m liquidity ({int(nb30)}/30m active bars)"
        if mkt_up == "RUS" and asset and asset.upper() not in LIQUID_CORE_SET:
            med_turn = float(micro.get("med_1m_turnover") or 0.0)
            flat_sh = float(micro.get("flat_1m_share") or 0.0)
            if (med_turn > 0.0 and med_turn < 15000.0) or flat_sh > 0.68:
                return "WAIT PULLBACK", min(score, 51.0), f"Thin MOEX 1m turnover ({med_turn:.0f} RUB/m, flat {flat_sh*100:.0f}%)"
        sw_bp_val = micro.get("swing_bp")
        if mkt_up == "FOREX":
            min_sw_bp = 4.0 if target_precision >= 89.0 else 3.5
        elif mkt_up in ("ETFS", "INDICES"):
            min_sw_bp = 7.5 if target_precision >= 89.0 else 6.5
        elif mkt_up in ("US", "EU"):
            min_sw_bp = 9.5 if target_precision >= 89.0 else 8.0
        else:
            min_sw_bp = 12.5 if target_precision >= 89.0 else 10.5
        if sw_bp_val is not None and float(sw_bp_val) < min_sw_bp:
            return "WAIT PULLBACK", min(score, 56.0), f"Low intraday volatility ({float(sw_bp_val):.0f} bp < {min_sw_bp:.0f} bp)"

    # Mistake-Driven Online RL Soft Throttle Guards (never hard-ban a side/asset permanently;
    # high-conviction setups with strong aligned OFI + momentum still pass so RL can self-heal)
    high_conviction_recovery = (
        score >= 86.0
        and ofi_signed >= 0.28
        and ofi_5m_signed >= 0.15
        and (in_zone or (ret_5m_signed > 0.0 and ret_15m_signed >= 0.0))
    ) or (
        enforce_session_hours
        and score >= 82.0
        and vwap_z >= 0.35
        and ofi_signed >= 0.26
        and ofi_5m_signed >= 0.15
        and ret_5m_signed > 0.0
        and ret_15m_signed >= -4.0
    )
    asset_consec = int((asset_guard or {}).get("consec_losses") or 0)
    asset_bypass = (
        (score >= 90.0 and ofi_signed >= 0.35 and ofi_5m_signed >= 0.18)
        if asset_consec >= 3
        else (score >= 84.0 and ofi_signed >= 0.25 and ofi_5m_signed >= 0.12 and (in_zone or ret_5m_signed > 0.0))
    )
    if side_guard and side_guard.get("blocked") and not high_conviction_recovery:
        return "WAIT PULLBACK", min(score, 54.0), f"RL side throttle (needs score>=86 & OFI>=0.28): {side_guard.get('reason') or 'recent misses'}"
    if asset_guard and asset_guard.get("blocked") and not asset_bypass:
        req_lbl = "score>=90 & OFI>=0.35" if asset_consec >= 3 else "score>=84 & OFI>=0.25"
        return "WAIT PULLBACK", min(score, 54.0), f"RL asset cooldown (needs {req_lbl}): {asset_guard.get('reason') or 'recent misses'}"
    guard_pen = float((asset_guard or {}).get("penalty_score") or 0.0) + float((side_guard or {}).get("penalty_score") or 0.0)
    if guard_pen > 0 and not high_conviction_recovery:
        score = round(float(np.clip(score - min(guard_pen, 10.0), 5.0, 96.0)), 1)

    # Online RL negative-expectancy veto (active when OOS-gated ADOPTED and delta_q < -4.5 bp)
    if rl_adopted and online_q_bp < -4.5:
        return "WAIT PULLBACK", min(score, 62.0), f"Online RL filter: unfavorable microstructure ({online_q_bp:+.1f} bp)"

    # Opposing cross-sectional market breadth guard: only block when stepping against
    # BOTH the 15m wave and the 60m trend simultaneously (or during a violent 15m flush)
    if enforce_session_hours and mkt_ret_15m_bp is not None and mkt_ret_60m_bp is not None:
        mk15_s = q * float(mkt_ret_15m_bp)
        mk60_s = q * float(mkt_ret_60m_bp)
        opp_15 = -2.5
        opp_60 = -4.0
        if (mk15_s < opp_15 and mk60_s < opp_60) or (mk15_s < -45.0 and mk60_s < 4.0):
            return (
                "WAIT PULLBACK",
                min(score, 63.0),
                f"Awaiting {mkt_up} market breadth alignment (15m {mk15_s:+.1f} bp, 60m {mk60_s:+.1f} bp)",
            )

    # Counter-trend short guard in strong 60m uptrends (prevents CRYPTO/US short squeeze misses)
    if enforce_session_hours and side < 0 and mkt_up in ("CRYPTO", "US"):
        asset_r60 = float(micro.get("ret_60m_bp") or 0.0)
        mkt_r60 = float(mkt_ret_60m_bp or 0.0)
        o3_chk = q * float(micro.get("ofi_3m") if micro.get("ofi_3m") is not None else ofi_5m_raw or ofi_raw)
        if asset_r60 > 35.0 and mkt_r60 > 25.0 and not (o3_chk >= 0.14 and ofi_5m_signed >= 0.10):
            return (
                "WAIT PULLBACK",
                min(score, 62.0),
                f"Counter-trend short guard in strong 60m uptrend (60m {asset_r60:+.0f} bp, mkt {mkt_r60:+.0f} bp)",
            )

    # Counter-trend long guard in strong 60m downtrends (prevents catching falling knives)
    if enforce_session_hours and side > 0 and mkt_up in ("CRYPTO", "US", "RUS", "EU"):
        asset_r60 = float(micro.get("ret_60m_bp") or 0.0)
        mkt_r60 = float(mkt_ret_60m_bp or 0.0)
        o3_chk = q * float(micro.get("ofi_3m") if micro.get("ofi_3m") is not None else ofi_5m_raw or ofi_raw)
        if asset_r60 < -35.0 and mkt_r60 < -22.0 and not (vwap_z >= 0.55 and o3_chk >= 0.16 and ofi_5m_signed >= 0.12):
            return (
                "WAIT PULLBACK",
                min(score, 62.0),
                f"Counter-trend long guard in 60m downtrend (60m {asset_r60:+.0f} bp, mkt {mkt_r60:+.0f} bp)",
            )

    # Counter-trend fade & exhaustion climax guards (allow VWAP pullbacks once 3m flow turns)
    o3_signed = q * float(micro.get("ofi_3m") if micro.get("ofi_3m") is not None else ofi_5m_raw or ofi_raw)
    counter_trend_15m = (
        ret_15m_signed < -10.0
        and ret_5m_signed < -3.0
        and ofi_signed < 0.12
        and not (vwap_z >= 0.40 and o3_signed >= 0.06 and ofi_5m_signed >= 0.02)
    )
    fx_fade_risk = (
        mkt_up == "FOREX"
        and (
            (
                zero_vol_feed
                and ret_15m_signed < -6.0
                and ret_5m_signed < -2.5
                and not (vwap_z >= 0.30 and o3_signed >= 0.0)
            )
            or (side < 0 and ret_sess_signed < -12.0 and ofi_signed < 0.08)
        )
    )
    if counter_trend_15m or fx_fade_risk:
        why = (
            f"FX counter-trend fade blocked (5m {ret_5m_signed:+.0f} bp, 15m {ret_15m_signed:+.0f} bp)"
            if fx_fade_risk
            else f"counter-trend intraday momentum (15m {ret_15m_signed:+.0f} bp)"
        )
        return "WAIT PULLBACK", min(score, 62.0), why
    if vwap_z > 2.35:
        return "WAIT PULLBACK", min(score, 61.0), f"Overextended vs VWAP ({vwap_z:+.1f}z climax exhaustion guard)"

    # Cross-asset leader opposing-impulse veto (avoid stepping against a breaking market driver)
    if enforce_session_hours and bool((lead_lag or {}).get("opposing_veto")):
        ld_name = str((lead_lag or {}).get("leader") or "leader")
        ld_signed = q * float((lead_lag or {}).get("lead_imp_bp") or 0.0)
        return "WAIT PULLBACK", min(score, 60.0), f"Leader {ld_name} moving against entry ({ld_signed:+.0f} bp 3m)"

    # Toxic informed-flow VPIN guard (blocks stepping directly into heavy opposing aggressor flow)
    vpin_val = float(micro.get("vpin") or 0.0)
    svpin_val = float(micro.get("signed_vpin") or 0.0)
    if vpin_val >= 0.68 and q * svpin_val <= -0.52 and not zero_vol_feed:
        return "WAIT PULLBACK", min(score, 58.0), f"Toxic VPIN opposing flow guard (VPIN {vpin_val:.2f}, signed {q*svpin_val:+.2f})"

    # Calibrated v11 4-head LR+CatBoost+LightGBM+TCN execution probability frontier
    if enforce_session_hours:
        try:
            from core import live_rl_online as lro

            rsi_s = rsi if side > 0 else (100.0 - rsi)
            o3_val = float(micro.get("ofi_3m") if micro.get("ofi_3m") is not None else ofi_5m_raw or ofi_raw)
            o5_val = float(ofi_5m_raw if ofi_5m_raw is not None else ofi_raw)
            o15_val = float(micro.get("ofi_1m") if micro.get("ofi_1m") is not None else ofi_raw)
            o30_val = float(micro.get("ofi_30m") if micro.get("ofi_30m") is not None else o15_val)
            raw_sw_v = float(micro.get("swing_bp") or (6.0 if mkt_up == "FOREX" else 14.0))
            ll_imp = float((lead_lag or {}).get("lead_imp_bp") or 0.0)
            ll_gap = float((lead_lag or {}).get("lag_gap_bp") or 0.0)
            feat_v = lro.build_live_exec_feature_vec(
                market=mkt_up or "US",
                side=side,
                vz=vwap_z,
                o3=o3_val,
                o5=o5_val,
                o15=o15_val,
                o30=o30_val,
                bar_clv=float(micro.get("bar_clv") or 0.0),
                r2_bp=float(micro.get("ret_2m_bp") or micro.get("ret_5m_bp") or 0.0),
                r5_bp=float(micro.get("ret_5m_bp") or 0.0),
                r15_bp=float(micro.get("ret_15m_bp") or 0.0),
                r60_bp=float(micro.get("ret_60m_bp") or micro.get("ret_15m_bp") or 0.0),
                rsi_14m=rsi,
                path_eff=float(micro.get("path_eff") or 0.5),
                loc_in_day=float(micro.get("loc_in_day") or 0.5),
                mk5_bp=float(mkt_ret_5m_bp if mkt_ret_5m_bp is not None else (mkt_ret_15m_bp or 0.0) * 0.4),
                mk15_bp=float(mkt_ret_15m_bp or 0.0),
                mk60_bp=float(mkt_ret_60m_bp or 0.0),
                br15=float(mkt_breadth_15m if mkt_breadth_15m is not None else 0.0),
                br60=float(mkt_breadth_60m if mkt_breadth_60m is not None else 0.0),
                conv=int(conviction_votes),
                raw_sw_bp=raw_sw_v,
                wait_bp=float(live_wait_bp),
                lead_imp_bp=ll_imp,
                lag_gap_bp=ll_gap,
                micro_edge_bp=float(micro.get("micro_edge_bp") or 0.0),
                signed_vpin=svpin_val,
                include_extended=True,
            )
            p_exec, p_meta = lro.score_live_exec_prob(feat_v, tcn_prob=tcn_prob)
            h_eff = int(horizon_min or 60)
            p_exec_h = lro.adjust_prob_for_horizon(p_exec, feat_v, h_eff, p_meta) if p_exec is not None else None
        except Exception:
            p_exec, p_meta, p_exec_h = None, None, None
            h_eff = int(horizon_min or 60)
        if p_exec_h is not None:
            m_thr = lro.exec_prob_threshold(
                mkt_up or "US",
                target_precision=target_precision,
                meta=p_meta,
                is_weekend=(cur_dt.weekday() >= 5),
                now_utc=cur_dt,
                horizon_min=h_eff,
            )
            m_thr_eff = min(0.94, m_thr + 0.0055 * caution_score + 0.0025 * min(guard_pen, 12.0))
            o3_signed = q * o3_val
            bar_clv_signed = q * float(micro.get("bar_clv") or 0.0)
            micro_edge_signed = q * float(micro.get("micro_edge_bp") or 0.0)
            caut_flow_ok = True
            caut_vz_ok = True
            if caution_score >= 2.0 and not zero_vol_feed:
                caut_min_ofi = min(0.16, 0.02 + 0.012 * caution_score)
                caut_min_vz = -0.12 + min(0.20, 0.020 * caution_score)
                caut_flow_ok = max(o3_signed, ofi_5m_signed) >= caut_min_ofi
                caut_vz_ok = vwap_z >= caut_min_vz
            min_vz_p = 0.12 if base_1h_decision == "WAIT PULLBACK" else (-0.16 if in_zone else -0.08)
            pullback_arm_ok = (vwap_z >= min_vz_p) and (
                (ofi_signed >= 0.0 and ofi_5m_signed >= 0.01)
                or (vwap_z >= 0.16 and (o3_signed >= 0.02 or ofi_5m_signed >= 0.01))
                or (zero_vol_feed and (o3_signed >= 0.01 or ofi_5m_signed >= 0.01) and ret_5m_signed >= -3.0)
            )
            surge_arm_ok = (
                (base_1h_decision != "WAIT PULLBACK")
                and (-0.25 <= vwap_z <= 2.05)
                and (p_exec_h >= m_thr_eff + 0.004)
                and ((o3_signed >= 0.04 and ofi_5m_signed >= 0.03) or (micro_edge_signed >= 0.25 and o3_signed >= 0.01))
            )
            inflection_arm_ok = (
                (vwap_z >= 0.18)
                and (bar_clv_signed >= 0.15 or o3_signed >= 0.03)
                and (ofi_signed >= -0.14)
            )
            lead_lag_arm_ok = (
                bool((lead_lag or {}).get("catchup_ready"))
                and vwap_z >= -0.18
                and o3_signed >= 0.01
            )
            sanity_ok = (
                (pullback_arm_ok or surge_arm_ok or inflection_arm_ok or lead_lag_arm_ok)
                and caut_flow_ok
                and caut_vz_ok
                and (vwap_z >= -0.25)
                and (-20.0 <= ret_5m_signed <= (24.0 if in_zone else 19.0))
                and (rsi_s <= 72.0)
            )
            if p_exec_h >= m_thr_eff and sanity_ok:
                h_tp_scale = {5: 0.48, 15: 0.68, 30: 0.84, 60: 1.0}.get(h_eff, 1.0)
                tp_bp = (
                    abs(float(target) - px) / px * 10000.0
                    if (px > 0.0 and target and float(target) > 0.0)
                    else max(2.8 if mkt_up == "FOREX" else 4.5, 0.50 * raw_sw_v * h_tp_scale)
                )
                sl_bp = (
                    abs(px - float(stop)) / px * 10000.0
                    if (px > 0.0 and stop and float(stop) > 0.0)
                    else max(14.0 if mkt_up == "FOREX" else 26.0, 2.05 * raw_sw_v)
                )
                fric_bp = _LIVE_MARKET_FRICTION_BP.get(mkt_up, 3.0)
                est_loss_bp = max(4.0 if mkt_up == "FOREX" else 6.0, 0.34 * min(sl_bp, 35.0))
                eff_cost_bp = max(spread_bp, fric_bp * 0.55)
                micro_bonus_bp = 0.35 * micro_edge_signed
                exp_net_bp = float(p_exec_h) * tp_bp - (1.0 - float(p_exec_h)) * est_loss_bp - eff_cost_bp + micro_bonus_bp
                min_hurdle_bp = 0.20 if mkt_up == "FOREX" else (0.35 if h_eff <= 15 else 0.50)
                if exp_net_bp < min_hurdle_bp:
                    return (
                        "WAIT PULLBACK",
                        min(score, 66.0),
                        f"Net expectancy {exp_net_bp:+.1f} bp below spread/risk hurdle (p={p_exec_h*100:.1f}%, {h_eff}m)",
                    )
                ml_score = round(
                    float(np.clip(79.5 + (p_exec_h - m_thr_eff) * 90.0 + np.clip(exp_net_bp * 0.35, 0.0, 4.5), 79.0, 97.0)),
                    1,
                )
                verdict_v11 = "PULLBACK HIT" if (base_1h_decision == "WAIT PULLBACK" or vwap_z >= 0.45) else "EXECUTE NOW"
                ll_tag = f", lag {q*ll_gap:+.0f}bp" if abs(ll_gap) >= 5.0 else ""
                return (
                    verdict_v11,
                    max(score, ml_score),
                    f"Calibrated {h_eff}m exec prob {p_exec_h*100:.1f}% >= {m_thr_eff*100:.1f}% (E {exp_net_bp:+.1f}bp, VWAP {vwap_z:+.2f}z, OFI5 {ofi_5m_signed:+.2f}{ll_tag})",
                )
            if p_exec_h >= m_thr_eff:
                return (
                    "WAIT PULLBACK",
                    min(score, 66.0),
                    f"Microstructure gate awaiting pullback/flow ({mkt_up} {h_eff}m VWAP {vwap_z:+.2f}z, OFI3 {o3_signed:+.2f}, OFI5 {ofi_5m_signed:+.2f}, RSI {rsi_s:.0f})",
                )
            return (
                "WAIT PULLBACK",
                min(score, 66.0),
                f"Exec prob {p_exec_h*100:.1f}% < {m_thr_eff*100:.1f}% target ({mkt_up} {h_eff}m VWAP {vwap_z:+.2f}z, OFI5 {ofi_5m_signed:+.2f})",
            )

    # Adaptive Target Precision Controller thresholds from Online RL
    rl_min_score = float((online_policy or {}).get("min_score_thr") or 60.0) if (online_policy and online_policy.get("n_eval", 0) >= 6) else 60.0
    if online_policy and float(online_policy.get("oos_hit_pct") or 0.0) >= float(target_precision):
        rl_min_score = min(rl_min_score, 78.0)
    rl_min_ofi = float((online_policy or {}).get("min_ofi_thr") or 0.02) if (online_policy and online_policy.get("n_eval", 0) >= 6) else 0.02
    base_ofi_floor = (
        (0.15 if pure_intraday_flow else 0.12)
        if (enforce_session_hours and target_precision >= 84.0 and not zero_vol_feed)
        else (0.09 if (enforce_session_hours and target_precision >= 80.0 and not zero_vol_feed) else 0.02)
    )
    eff_min_score = max(60.0 + caution_score, rl_min_score)
    eff_min_ofi = max(base_ofi_floor, rl_min_ofi)

    # Case 1: 1H said WAIT PULLBACK — never bypass into premature EXECUTE NOW; wait until VWAP pullback arrives!
    if base_1h_decision == "WAIT PULLBACK":
        if (
            (in_zone or vwap_z >= 0.18)
            and -0.05 <= vwap_z <= 2.20
            and ofi_signed >= max(0.02, 0.65 * eff_min_ofi)
            and (ofi_5m_raw is None or zero_vol_feed or ofi_5m_signed >= 0.05)
            and live_wait_bp <= max(14.0, snell_thr + 2.0)
            and not ((side > 0 and rsi > 72.0) or (side < 0 and rsi < 28.0))
        ):
            return "PULLBACK HIT", max(score, 78.0), "Pullback to VWAP/entry zone confirmed with supportive OFI"
        return (
            "WAIT PULLBACK",
            min(score, 65.0),
            f"1H Snell awaiting VWAP pullback & 5m flow turn (VWAP {vwap_z:+.2f}z, OFI5 {ofi_5m_signed:+.2f})",
        )

    # Case 2: High-precision immediate execution (fallback when v8 prob model is unavailable):
    min_vz_exec = 0.14 if (enforce_session_hours and target_precision >= 84.0) else (0.10 if (enforce_session_hours and target_precision >= 80.0) else 0.0)
    vwap_ok = (
        (vwap_z >= min_vz_exec)
        or (in_zone and vwap_z >= (-0.15 if min_vz_exec == 0.0 else 0.10) and ofi_signed >= max(0.08, eff_min_ofi))
        or (min_vz_exec == 0.0 and vwap_z >= -0.25 and ofi_signed >= max(0.18, eff_min_ofi) and ret_5m_signed > 0.0 and ret_15m_signed > 0.0)
    )
    flow_5m_ok = (
        ofi_5m_raw is None
        or zero_vol_feed
        or ofi_5m_signed >= (
            max(0.14 if pure_intraday_flow else 0.12, 0.85 * eff_min_ofi)
            if (enforce_session_hours and target_precision >= 84.0)
            else (0.10 if enforce_session_hours else 0.02)
        )
    )
    flow_ok = (
        ((ofi_signed >= eff_min_ofi) and flow_5m_ok)
        or (zero_vol_feed and ret_5m_signed > 0.0 and ret_15m_signed >= 0.0)
        or (not enforce_session_hours and in_zone and vwap_z >= 0.20 and ofi_signed >= -0.02 and live_wait_bp <= snell_thr)
    )
    confluence_ok = (confluence >= 2) or (in_zone and vwap_z >= 0.35 and ofi_signed >= max(0.05, eff_min_ofi))
    max_chase_5m = (18.0 if in_zone else 12.0) if (enforce_session_hours and target_precision >= 82.0) else 40.0
    no_chase_ok = (-15.0 <= ret_5m_signed <= max_chase_5m) if (enforce_session_hours and target_precision >= 82.0) else not (ret_5m_signed > 40.0 and vwap_z < 0.25)
    rsi_cap = 67.0 if (enforce_session_hours and target_precision >= 84.0) else (69.0 if enforce_session_hours else 75.0)
    eff_snell_cap = min(snell_thr, 10.5 if target_precision >= 85.0 else 13.0) if (enforce_session_hours and target_precision >= 82.0) else snell_thr
    if (
        vwap_ok
        and flow_ok
        and confluence_ok
        and no_chase_ok
        and live_wait_bp <= eff_snell_cap
        and score >= eff_min_score
        and not ((side > 0 and rsi > rsi_cap) or (side < 0 and rsi < (100.0 - rsi_cap)))
    ):
        reason = "Sniper80 zone + favorable VWAP & OFI" if in_zone else "Aligned 5m/15m OFI + VWAP discount + market breadth"
        if rl_adopted and abs(online_q_bp) >= 0.5:
            reason += f" (Online RL {online_q_bp:+.1f} bp)"
        return "EXECUTE NOW", max(score, 74.0), reason

    # Otherwise wait for pullback
    reasons = []
    if not vwap_ok:
        reasons.append(f"awaiting VWAP discount ({vwap_z:+.2f}z < {min_vz_exec:+.2f}z)")
    if not flow_ok:
        reasons.append(f"order flow below RL target (OFI15 {ofi_signed:+.2f}, OFI5 {ofi_5m_signed:+.2f}, min {eff_min_ofi:.2f})")
    if score < eff_min_score:
        reasons.append(f"score {score:.0f} < RL target thr {eff_min_score:.0f}")
    if not confluence_ok:
        reasons.append(f"single-engine setup (confluence {confluence}/5)")
    if live_wait_bp > eff_snell_cap:
        reasons.append(f"Snell pullback edge +{live_wait_bp:.0f} bp (thr {eff_snell_cap:.0f})")
    if not no_chase_ok:
        reasons.append(f"5m impulse guard ({ret_5m_signed:+.0f} bp)")
    if caution_score > 0:
        reasons.append(f"market caution guard +{caution_score:.0f}")
    if (side > 0 and rsi > rsi_cap) or (side < 0 and rsi < (100.0 - rsi_cap)):
        reasons.append(f"local RSI-1m extreme ({rsi:.0f})")
    return "WAIT PULLBACK", min(score, 66.0), "; ".join(reasons) or "Waiting for a better intraday fill"


# ---------------------------------------------------------------------------
# Unified Active Intraday Signals (powers `/intraday` AND `/live`)
# ---------------------------------------------------------------------------


def _resolve_intraday_db(db_path: str | None = None, intraday_db: str | None = None) -> str:
    if intraday_db:
        return intraday_db
    if db_path and os.path.abspath(db_path) != os.path.abspath(li.MARKET_DB):
        return os.path.join(os.path.dirname(os.path.abspath(db_path)), "intraday.db")
    return li.INTRADAY_DB


def build_active_intraday_signals(db_path: str | None = None, limit: int = 220, intraday_db: str | None = None) -> dict:
    """Collect all CURRENT actionable intraday setups across RL, Session Timing, and Levels.

    Solves the "where do I see active intraday signals?" gap by unifying:
      - `dashboard.rl_recommendations()` (1H Snell `EXECUTE NOW` / `WAIT PULLBACK`, DPG, IQL)
      - `dashboard.session_split()` (active `ENTER` / `HOLD` session timing & strong session calls)
      - `dashboard.levels_by_asset()` (`Sniper80` entry zone, stop-loss, take-profit)
      - cached `live_quotes` / `1m` / `1s` microstructure from `intraday.db` when present.
    """
    from core import dashboard

    mkt_db = db_path or li.MARKET_DB
    intra_key = _resolve_intraday_db(db_path, intraday_db)
    sig_cache_key = (str(mkt_db), str(intra_key), int(limit))
    if not os.getenv("PYTEST_CURRENT_TEST"):
        hit = _ACTIVE_SIGNALS_CACHE.get(sig_cache_key)
        if hit is not None and (time.time() - hit[0]) < 30.0:
            return hit[1]
    try:
        rl_map = dashboard.rl_recommendations(mkt_db) or {}
    except Exception:
        rl_map = {}
    try:
        sess_data = dashboard.session_split(mkt_db) or {}
    except Exception:
        sess_data = {}
    try:
        levels_map = dashboard.levels_by_asset(db_path=mkt_db) or {}
    except Exception:
        levels_map = {}
    try:
        radar_map = {
            str(s["asset"]): s
            for s in (dashboard.resolved_signals(mkt_db) or [])
            if s.get("signal") in ("BUY", "SELL")
        }
    except Exception:
        radar_map = {}

    sess_assets = sess_data.get("assets") or {}
    timing_assets = (sess_data.get("timing") or {}).get("assets") or {}
    quotes_cache = li.load_live_quotes(db_path=_resolve_intraday_db(mkt_db, intraday_db))

    items = []
    counts = {"execute_now": 0, "pullback_hit": 0, "wait_pullback": 0, "hold": 0, "total": 0}

    all_candidate_assets = list(rl_map.keys())
    seen_rl = set(all_candidate_assets)
    for ra in radar_map:
        if ra not in seen_rl:
            all_candidate_assets.append(ra)

    for asset in all_candidate_assets:
        r = rl_map.get(asset) or {}
        side = int(r.get("side") or 0)
        consensus = str(r.get("consensus") or "FLAT")
        intra = r.get("intraday") or {}
        dec_1h = str(intra.get("decision") or "FLAT")

        tm = timing_assets.get(asset) or {}
        tm_act = str(tm.get("action") or "")
        sa = sess_assets.get(asset) or {}
        rad = radar_map.get(asset) or {}

        # Determine if asset has an active intraday, session, or fresh daily radar setup
        is_rl_exec = dec_1h in ("EXECUTE NOW", "WAIT PULLBACK") and side != 0
        tm_is_enter = tm_act.startswith("ENTER")
        is_tm_active = (tm_is_enter or tm_act == "HOLD") and int(tm.get("pos") or 0) != 0

        today_parts = sa.get("today") or []
        ss_side = str(sa.get("side") or "").upper()
        is_strong_sess = bool(sa.get("strong")) and ss_side in ("BUY", "SELL")
        is_ord_sess = False
        if not is_strong_sess and today_parts:
            for tp_c in today_parts:
                sd_c = str(tp_c.get("side") or "").upper()
                if sd_c in ("BUY", "SELL"):
                    if int(tp_c.get("strong") or 0) == 1:
                        is_strong_sess = True
                        ss_side = sd_c
                        break
                    elif not is_ord_sess:
                        is_ord_sess = True
                        ss_side = sd_c
        is_radar_active = rad.get("signal") in ("BUY", "SELL")

        if not (is_rl_exec or is_tm_active or is_strong_sess or is_ord_sess or is_radar_active):
            continue

        if side == 0:
            if is_tm_active:
                side = 1 if int(tm.get("pos") or 0) > 0 else -1
            elif is_strong_sess or is_ord_sess:
                side = 1 if ss_side == "BUY" else -1
            elif is_radar_active:
                side = 1 if rad.get("signal") == "BUY" else -1
        if side == 0:
            continue

        _, _, mkt = li.classify_feed(asset)
        lv = levels_map.get(asset) or {}
        entry_lo = lv.get("entry_low")
        entry_hi = lv.get("entry_high")
        stop_px = lv.get("stop")
        target_px = lv.get("target")

        q_live = quotes_cache.get(asset)
        base_px = (
            float(q_live["last"])
            if (q_live and q_live.get("last"))
            else float(intra.get("last_price") or r.get("close") or sa.get("close") or 0.0)
        )
        if base_px <= 0:
            continue

        # Validate and clamp intraday 60m barriers (prevent micro-price rounding inversions and 15-40% daily stops)
        entry_lo, entry_hi, stop_px, target_px = _sanitize_intraday_barriers(
            base_px, side, entry_lo, entry_hi, stop_px, target_px
        )

        # Multi-engine directional confluence score (0..5 independent agreeing engines)
        dpg_act = str((r.get("dpg") or {}).get("action") or "")
        iql_act = str((r.get("iql") or {}).get("action") or "")
        conf = 0
        if (side > 0 and "LONG" in dpg_act) or (side < 0 and "SHORT" in dpg_act):
            conf += 1
        if (side > 0 and "LONG" in iql_act) or (side < 0 and "SHORT" in iql_act):
            conf += 1
        if is_tm_active and int(tm.get("pos") or 0) * side > 0:
            conf += 1
        if (is_strong_sess or is_ord_sess) and ((side > 0 and ss_side == "BUY") or (side < 0 and ss_side == "SELL")):
            conf += 1
        if lv and ((side > 0 and lv.get("side") == "BUY") or (side < 0 and lv.get("side") == "SELL")):
            conf += 1

        wait_bp = float(intra.get("wait_adv_bp") or 0.0)
        if dec_1h == "EXECUTE NOW":
            verdict = "EXECUTE NOW"
        elif dec_1h == "WAIT PULLBACK":
            verdict = "WAIT PULLBACK"
        elif tm_is_enter or is_strong_sess:
            verdict = "EXECUTE NOW" if wait_bp <= 15.0 else "WAIT PULLBACK"
        elif is_ord_sess:
            verdict = "EXECUTE NOW" if wait_bp <= 10.0 else "WAIT PULLBACK"
        elif conf >= 2 and (is_tm_active or "LONG" in dpg_act or "SHORT" in dpg_act or "LONG" in iql_act or "SHORT" in iql_act):
            verdict = "WAIT PULLBACK"
        else:
            verdict = "HOLD POSITION"

        if verdict == "EXECUTE NOW":
            counts["execute_now"] += 1
        elif verdict == "WAIT PULLBACK":
            counts["wait_pullback"] += 1
        else:
            counts["hold"] += 1

        mkt_open = is_market_open_utc(mkt, asset=asset)
        liq_open = is_liquid_session_utc(mkt, asset=asset)

        # Priority rank: liquid leaders first; demote wide-spread / one-sided illiquid quotes
        q_age = _feed_age_minutes(q_live.get("ts") if q_live else None)
        q_sp = float(q_live.get("spread_bp") or 0.0) if q_live else 0.0
        wide_sp = (q_sp > 50.0) or bool(q_live and q_live.get("bid") and not q_live.get("ask"))
        if wide_sp:
            liq_rank = 2
        elif asset in LIQUID_CORE_SET or (mkt != "RUS" and q_age is not None and q_age <= 30.0):
            liq_rank = 0
        else:
            liq_rank = 1
        prio = 0 if verdict == "EXECUTE NOW" else (1 if verdict == "WAIT PULLBACK" else 2)
        sig_strength = abs(float(r.get("prob") or 0.5) - 0.5) * 2.0
        if is_strong_sess:
            sig_strength = max(sig_strength, 0.75)

        items.append({
            "asset": asset,
            "market": mkt,
            "market_open": mkt_open,
            "liquid_open": liq_open,
            "confluence": conf,
            "cat": str(r.get("cat") or mkt).lower(),
            "side": side,
            "side_label": "LONG" if side > 0 else "SHORT",
            "consensus": consensus if consensus not in ("FLAT", "CONFLICT") else ("STRONG " + ("LONG" if side > 0 else "SHORT") if is_strong_sess else ("LONG" if side > 0 else "SHORT")),
            "decision_1h": dec_1h if dec_1h in ("EXECUTE NOW", "WAIT PULLBACK") else (tm_act or "ACTIVE"),
            "live_verdict": verdict,
            "price": base_px,
            "last_ts": (q_live.get("ts") if q_live else intra.get("last_ts")) or "",
            "wait_adv_bp": round(wait_bp, 1),
            "entry_low": entry_lo,
            "entry_high": entry_hi,
            "stop": stop_px,
            "target": target_px,
            "dpg_action": dpg_act or "-",
            "iql_action": iql_act or "-",
            "session_action": tm_act or (ss_side or "-"),
            "sig_strength": round(sig_strength, 3),
            "_prio": prio,
            "_liq": liq_rank,
        })

    items.sort(
        key=lambda x: (
            0 if x["liquid_open"] else 1,
            0 if x["market_open"] else 1,
            0 if x["_prio"] < 2 else 1,
            x["_liq"],
            x["_prio"],
            -x["confluence"],
            -x["sig_strength"],
            x["asset"],
        )
    )
    counts["total"] = len(items)
    trimmed = items[:limit]
    for it in trimmed:
        it.pop("_prio", None)
        it.pop("_liq", None)
    result = {
        "counts": counts,
        "rows": trimmed,
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not os.getenv("PYTEST_CURRENT_TEST"):
        _ACTIVE_SIGNALS_CACHE[sig_cache_key] = (time.time(), result)
    return result


def record_live_signals(rows: list[dict], intraday_db: str | None = None) -> int:
    """Journal actionable `EXECUTE NOW` / `PULLBACK HIT` live signals into 1m sub-buckets.

    Supports multi-horizon scalp rows (`horizon_min` in `{5, 15, 30, 60}`) with per-horizon
    anti-duplicate cooldowns while preserving legacy `MAX_SIGNALS_PER_MARKET_SIDE_HOUR` (12)
    single-bucket capping for callers that do not pass `horizon_min`.
    """
    li.ensure_live_schema(intraday_db)
    b_step = max(1, int(LIVE_BUCKET_MINUTES))
    now = datetime.now(UTC)
    b_min = (now.minute // b_step) * b_step
    bucket_ts = now.replace(minute=b_min, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    actionable = [
        r for r in rows
        if r.get("live_verdict") in ("EXECUTE NOW", "PULLBACK HIT")
        and float(r.get("price") or 0.0) > 0
        and r.get("vwap")
        and float(r.get("vwap") or 0.0) > 0
    ]
    if not actionable:
        return 0

    # One best actionable signal per asset per cycle (prefer highest horizon, then exec_score)
    actionable.sort(
        key=lambda x: (
            -float(x.get("exec_score") or 0.0),
            -int(x.get("horizon_min") or 60),
            str(x.get("asset") or ""),
        )
    )
    best_by_asset: dict[str, dict] = {}
    for r in actionable:
        a_up = str(r["asset"]).upper()
        prev = best_by_asset.get(a_up)
        if prev is None:
            best_by_asset[a_up] = r
        else:
            prev_h = int(prev.get("horizon_min") or 60)
            cur_h = int(r.get("horizon_min") or 60)
            prev_sc = float(prev.get("exec_score") or 0.0)
            cur_sc = float(r.get("exec_score") or 0.0)
            if cur_h > prev_h and cur_sc >= prev_sc - 4.0:
                best_by_asset[a_up] = r
    actionable = sorted(
        best_by_asset.values(),
        key=lambda x: (-float(x.get("exec_score") or 0.0), str(x.get("asset") or "")),
    )

    existing_ms: dict[tuple, int] = {}
    existing_bkeys: set[tuple[str, str]] = set()
    open_assets: set[str] = set()
    recent_asset_info: dict[str, tuple[str, int, float, int]] = {}
    open_cutoff = (now - timedelta(minutes=65)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_cutoff = (now - timedelta(minutes=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(li.connect_intraday(intraday_db, ro=True)) as con_r:
        try:
            cols_r = {r[1] for r in con_r.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            has_h = "horizon_min" in cols_r
            h_sel = "COALESCE(horizon_min, 60)" if has_h else "60"
            for a_ex, m_ex, s_ex, b_ex, h_ex in con_r.execute(
                f"SELECT asset, market, side, bucket_ts, {h_sel} FROM live_signals_log WHERE bucket_ts LIKE ?",
                (f"{bucket_ts}%",),
            ):
                h_i = int(h_ex or 60)
                a_s = str(a_ex or "").upper()
                existing_bkeys.add((a_s, str(b_ex or bucket_ts)))
                mk_k = (str(m_ex or "US").upper(), int(s_ex or 1), h_i)
                existing_ms[mk_k] = existing_ms.get(mk_k, 0) + 1
            for a_op, b_op, ts_op, h_op in con_r.execute(
                f"SELECT UPPER(asset), bucket_ts, recorded_at, {h_sel} FROM live_signals_log "
                "WHERE hit_60m IS NULL AND recorded_at >= ?",
                (open_cutoff,),
            ):
                if not a_op or not ts_op:
                    continue
                h_open = int(h_op or 60)
                if h_open == 60 and "#" in str(b_op or ""):
                    try:
                        h_open = int(str(b_op).split("#", 1)[1].rstrip("m"))
                    except ValueError:
                        h_open = 60
                try:
                    t_op = datetime.fromisoformat(str(ts_op))
                    if t_op.tzinfo is None:
                        t_op = t_op.replace(tzinfo=UTC)
                    age_m = (now - t_op).total_seconds() / 60.0
                except ValueError:
                    continue
                if age_m < float(h_open):
                    open_assets.add(str(a_op))
            for a_rc, ts_rc, s_rc, px_rc, h_rc, b_rc in con_r.execute(
                f"SELECT UPPER(asset), recorded_at, side, entry_price, {h_sel}, bucket_ts "
                "FROM live_signals_log WHERE recorded_at >= ? ORDER BY id DESC",
                (recent_cutoff,),
            ):
                a_k = str(a_rc or "")
                if not a_k or a_k in recent_asset_info:
                    continue
                h_i = int(h_rc or 60)
                if h_i == 60 and "#" in str(b_rc or ""):
                    try:
                        h_i = int(str(b_rc).split("#", 1)[1].rstrip("m"))
                    except ValueError:
                        h_i = 60
                recent_asset_info[a_k] = (
                    str(ts_rc or ""),
                    int(s_rc or 1),
                    float(px_rc or 0.0),
                    h_i,
                )
        except sqlite3.Error:
            has_h = False

    to_insert = []
    for r in actionable:
        a_up = str(r["asset"]).upper()
        if a_up in open_assets:
            continue
        has_explicit_h = "horizon_min" in r and r.get("horizon_min") is not None
        h_m = int(r.get("horizon_min") or 60) if has_explicit_h else 60
        b_ts_row = bucket_ts if h_m == 60 else f"{bucket_ts}#{h_m}m"
        if (a_up, b_ts_row) in existing_bkeys:
            continue
        mkt_k = str(r.get("market") or "US").upper()
        side_i = int(r["side"])
        cur_px = float(r["price"])
        prev_info = recent_asset_info.get(a_up)
        if prev_info:
            prev_ts, prev_side, prev_epx, prev_h = prev_info
            cool_m = (
                max(HORIZON_COOLDOWN_MINUTES.get(h_m, 2), min(12, max(3, prev_h // 4)))
                if has_explicit_h
                else 2
            )
            cut_h = (now - timedelta(minutes=cool_m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if prev_ts >= cut_h:
                continue
            if prev_side == side_i and prev_epx > 0.0:
                try:
                    p_dt = datetime.fromisoformat(prev_ts)
                    if p_dt.tzinfo is None:
                        p_dt = p_dt.replace(tzinfo=UTC)
                    prev_age_m = (now - p_dt).total_seconds() / 60.0
                except ValueError:
                    prev_age_m = 999.0
                min_move_bp = 2.5 if mkt_k == "FOREX" else 6.0
                move_bp = abs(cur_px / prev_epx - 1.0) * 10000.0
                if prev_age_m <= 35.0 and move_bp < min_move_bp:
                    continue
        ms_key = (mkt_k, side_i, h_m)
        mkt_cap = MARKET_BUCKET_SIGNAL_CAP.get(mkt_k, MAX_SIGNALS_PER_MARKET_SIDE_HOUR)
        if existing_ms.get(ms_key, 0) >= mkt_cap:
            continue
        existing_bkeys.add((a_up, b_ts_row))
        open_assets.add(a_up)
        recent_asset_info[a_up] = (now_iso, side_i, cur_px, h_m)
        existing_ms[ms_key] = existing_ms.get(ms_key, 0) + 1
        to_insert.append((
            b_ts_row,
            now_iso,
            r["asset"],
            mkt_k,
            side_i,
            r["live_verdict"],
            float(r.get("exec_score") or 70.0),
            cur_px,
            float(r["vwap"]),
            r.get("ofi"),
            r.get("wait_adv_bp"),
            r.get("stop"),
            r.get("target"),
            LIVE_ENGINE_VER,
            h_m,
        ))

    if not to_insert:
        return 0

    with li._WRITE_LOCK, closing(li.connect_intraday(intraday_db, ro=False)) as con:
        cur = con.executemany(
            "INSERT OR IGNORE INTO live_signals_log "
            "(bucket_ts, recorded_at, asset, market, side, verdict, exec_score, "
            "entry_price, vwap, ofi, wait_adv_bp, stop_price, target_price, engine_ver, horizon_min) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            to_insert,
        )
        con.commit()
        return cur.rowcount


def reconcile_live_signals(
    intraday_db: str | None = None,
    target_hit_pct: float = 80.0,
) -> int:
    """Evaluate logged live signals at `+15m` and `+60m` horizons against `bars_1m`."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return 0
    with closing(li.connect_intraday(target, ro=True)) as con:
        try:
            exists = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_signals_log'"
            ).fetchone()
            if not exists:
                return 0
            pending_cols = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            ev_col = "engine_ver" if "engine_ver" in pending_cols else "1"
            h_col = "COALESCE(horizon_min, 60)" if "horizon_min" in pending_cols else "60"
            pending = con.execute(
                f"SELECT id, recorded_at, asset, side, entry_price, hit_15m, hit_60m, stop_price, target_price, market, {ev_col}, {h_col}, bucket_ts "
                "FROM live_signals_log WHERE hit_15m IS NULL OR hit_60m IS NULL "
                "ORDER BY id ASC LIMIT 1500"
            ).fetchall()
        except sqlite3.Error:
            return 0

    if not pending:
        return 0

    from core import live_rl_online as lro

    updates = []
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(li.connect_intraday(target, ro=True)) as con:
        for sid, rec_at, asset, side, entry_px, h15_old, h60_old, stop_px, target_px, mkt_row, eng_ver, h_min_raw, b_ts_raw in pending:
            try:
                t0 = datetime.fromisoformat(rec_at)
            except ValueError:
                continue
            h_min = int(h_min_raw or 60)
            if h_min == 60 and "#" in str(b_ts_raw or ""):
                try:
                    h_min = int(str(b_ts_raw).split("#", 1)[1].rstrip("m"))
                except ValueError:
                    h_min = 60
            h_min = h_min if h_min in SCALP_HORIZONS else 60
            t0_utc = t0 if t0.tzinfo is not None else t0.replace(tzinfo=UTC)
            elapsed_min = (datetime.now(UTC) - t0_utc).total_seconds() / 60.0
            t0_iso = t0_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            t15 = (t0_utc + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t15_max = (t0_utc + timedelta(minutes=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t60 = (t0_utc + timedelta(minutes=h_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t60_max = (t0_utc + timedelta(minutes=max(h_min * 2, h_min + 20))).strftime("%Y-%m-%dT%H:%M:%SZ")

            p15 = r15 = h15 = None
            if h15_old is None:
                row15 = con.execute(
                    "SELECT close FROM bars_1m WHERE asset = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC LIMIT 1",
                    (asset, t15, t15_max),
                ).fetchone()
                if row15 and row15[0] and entry_px > 0:
                    p15 = float(row15[0])
                    r15 = round(float(side) * (p15 / float(entry_px) - 1.0) * 10000.0, 2)
                    h15 = 1 if r15 > 0 else 0

            p60 = r60 = h60 = None
            if h60_old is None and entry_px > 0:
                if int(eng_ver or 1) >= 10:
                    raw_dyn = con.execute(
                        "SELECT ts, open, high, low, close, volume, buy_volume FROM bars_1m "
                        "WHERE asset = ? AND ts > ? AND ts <= ? ORDER BY ts ASC",
                        (asset, t0_iso, t60),
                    ).fetchall()
                    by_min_d: dict[str, list[float]] = {}
                    for ts_b, op_b, hi_b, lo_b, cl_b, vl_b, bv_b in raw_dyn:
                        mk_b = str(ts_b)[:16]
                        cl_v = float(cl_b)
                        op_v = float(op_b or cl_v)
                        hi_v = float(hi_b or cl_v)
                        lo_v = float(lo_b or cl_v)
                        vl_v = max(0.0, float(vl_b or 0.0))
                        bv_v = float(bv_b) if bv_b is not None else -1.0
                        cur_b = by_min_d.get(mk_b)
                        if cur_b is None:
                            by_min_d[mk_b] = [op_v, hi_v, lo_v, cl_v, vl_v, bv_v]
                        else:
                            cur_b[1] = max(cur_b[1], hi_v)
                            cur_b[2] = min(cur_b[2], lo_v)
                            cur_b[3] = cl_v
                            if vl_v >= cur_b[4]:
                                cur_b[4] = vl_v
                                if bv_v >= 0.0:
                                    cur_b[5] = bv_v
                    dyn_bars = [by_min_d[k] for k in sorted(by_min_d.keys())]
                    min_dyn_bars = 6 if h_min >= 60 else max(2, h_min // 2)
                    close_wait = 58.0 if h_min >= 60 else max(float(h_min) - 0.4, float(h_min) * 0.90)
                    if len(dyn_bars) >= min_dyn_bars:
                        op_d = np.array([x[0] for x in dyn_bars], dtype=float)
                        hi_d = np.array([x[1] for x in dyn_bars], dtype=float)
                        lo_d = np.array([x[2] for x in dyn_bars], dtype=float)
                        cl_d = np.array([x[3] for x in dyn_bars], dtype=float)
                        vl_d = np.array([x[4] for x in dyn_bars], dtype=float)
                        bv_d = np.array([x[5] for x in dyn_bars], dtype=float)
                        rng_d = np.maximum(hi_d - lo_d, 1e-12)
                        pa_d = np.clip((cl_d - op_d) / rng_d, -1.0, 1.0)
                        sv_d = np.where((vl_d > 0.0) & (bv_d >= 0.0), 2.0 * bv_d - vl_d, pa_d * np.maximum(vl_d, 1.0))
                        dv_d = np.where(vl_d > 0.0, vl_d, 1.0)
                        cs_sv_d = np.r_[0.0, np.cumsum(sv_d)]
                        cs_dv_d = np.r_[0.0, np.cumsum(dv_d)]
                        ofi3_d = np.zeros(len(cl_d), dtype=np.float32)
                        ofi5_d = np.zeros(len(cl_d), dtype=np.float32)
                        for kk in range(len(cl_d)):
                            s3 = max(0, kk - 2)
                            s5 = max(0, kk - 4)
                            ofi3_d[kk] = float(np.clip((cs_sv_d[kk + 1] - cs_sv_d[s3]) / max(cs_dv_d[kk + 1] - cs_dv_d[s3], 1e-9), -1.0, 1.0))
                            ofi5_d[kk] = float(np.clip((cs_sv_d[kk + 1] - cs_sv_d[s5]) / max(cs_dv_d[kk + 1] - cs_dv_d[s5], 1e-9), -1.0, 1.0))
                        tp_dist = (
                            float(side) * (float(target_px) - float(entry_px))
                            if (target_px and float(target_px) > 0.0)
                            else 0.0
                        )
                        if tp_dist > float(entry_px) * 0.00025:
                            sw_d = tp_dist * 2.0
                        else:
                            n_tr = min(15, len(cl_d))
                            trs_d = [
                                max(hi_d[kk] - lo_d[kk], abs(cl_d[kk] - (cl_d[kk - 1] if kk > 0 else op_d[kk])))
                                for kk in range(n_tr)
                            ]
                            atr_d = float(np.mean(trs_d))
                            sw_d = max(atr_d * 3.87, float(entry_px) * (0.0007 if str(mkt_row or "").upper() == "FOREX" else 0.0015))
                        r_dyn, h_dyn, px_dyn, tag_dyn = lro.simulate_dynamic_60m_exit(
                            float(entry_px), int(side), str(mkt_row or "US"), sw_d, hi_d, lo_d, cl_d, ofi3_d, ofi5_d,
                            horizon_min=h_min,
                        )
                        if tag_dyn != "CLOSE" or elapsed_min >= close_wait:
                            p60 = _round_live_px(px_dyn)
                            r60 = r_dyn
                            h60 = h_dyn
                            if h_min < 60 and h15_old is None and h15 is None:
                                p15, r15, h15 = p60, r60, h60

                if h60 is None:
                    # Legacy barrier-first check inside [t0 .. t0+60m]
                    tp_v = float(target_px) if target_px and float(target_px) > 0 else None
                    sl_v = float(stop_px) if stop_px and float(stop_px) > 0 else None
                    if int(side) > 0:
                        if tp_v is not None and tp_v <= float(entry_px) * 1.0005:
                            tp_v = None
                        if sl_v is not None and sl_v >= float(entry_px) * 0.9995:
                            sl_v = None
                    else:
                        if tp_v is not None and tp_v >= float(entry_px) * 0.9995:
                            tp_v = None
                        if sl_v is not None and sl_v <= float(entry_px) * 1.0005:
                            sl_v = None
                    if tp_v is not None or sl_v is not None:
                        path_bars = con.execute(
                            "SELECT high, low FROM bars_1m WHERE asset = ? AND ts > ? AND ts <= ? ORDER BY ts ASC",
                            (asset, t0_iso, t60),
                        ).fetchall()
                        for bh, bl in path_bars:
                            hi_v = float(bh or 0.0)
                            lo_v = float(bl or 0.0)
                            if int(side) > 0:
                                hit_sl = sl_v is not None and lo_v > 0 and lo_v <= sl_v
                                hit_tp = tp_v is not None and hi_v >= tp_v
                            else:
                                hit_sl = sl_v is not None and hi_v >= sl_v
                                hit_tp = tp_v is not None and lo_v > 0 and lo_v <= tp_v
                            if hit_sl and not hit_tp:
                                p60 = sl_v
                                r60 = round(float(side) * (p60 / float(entry_px) - 1.0) * 10000.0, 2)
                                h60 = 0
                                break
                            if hit_tp:
                                p60 = tp_v
                                r60 = round(float(side) * (p60 / float(entry_px) - 1.0) * 10000.0, 2)
                                h60 = 1
                                break

                # Fallback when neither barrier was touched within 60m: grade at +60m close
                # (if exact 0.0 bp tie at +60m, scan forward up to +120m for first non-flat tick/barrier)
                if h60 is None:
                    ext_rows = con.execute(
                        "SELECT high, low, close FROM bars_1m WHERE asset = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC",
                        (asset, t60, t60_max),
                    ).fetchall()
                    if ext_rows:
                        for bh_e, bl_e, bc_e in ext_rows:
                            if not bc_e:
                                continue
                            hi_e = float(bh_e or bc_e)
                            lo_e = float(bl_e or bc_e)
                            cl_e = float(bc_e)
                            if int(side) > 0:
                                hsl_e = sl_v is not None and lo_e > 0 and lo_e <= sl_v
                                htp_e = tp_v is not None and hi_e >= tp_v
                            else:
                                hsl_e = sl_v is not None and hi_e >= sl_v
                                htp_e = tp_v is not None and lo_e > 0 and lo_e <= tp_v
                            if hsl_e and not htp_e:
                                p60 = sl_v
                                r60 = round(float(side) * (p60 / float(entry_px) - 1.0) * 10000.0, 2)
                                h60 = 0
                                break
                            if htp_e:
                                p60 = tp_v
                                r60 = round(float(side) * (p60 / float(entry_px) - 1.0) * 10000.0, 2)
                                h60 = 1
                                break
                            cand_r = round(float(side) * (cl_e / float(entry_px) - 1.0) * 10000.0, 2)
                            if abs(cand_r) >= 0.5:
                                p60 = cl_e
                                r60 = cand_r
                                h60 = 1 if r60 > 0 else 0
                                break

            if h15 is not None or h60 is not None:
                updates.append((p15, r15, h15, p60, r60, h60, now_iso, sid))

    if not updates:
        return 0

    with li._WRITE_LOCK, closing(li.connect_intraday(target, ro=False)) as con:
        for p15, r15, h15, p60, r60, h60, ev_ts, sid in updates:
            if h15 is not None:
                con.execute(
                    "UPDATE live_signals_log SET price_15m=?, ret_15m_bp=?, hit_15m=?, evaluated_at=? WHERE id=?",
                    (p15, r15, h15, ev_ts, sid),
                )
            if h60 is not None:
                con.execute(
                    "UPDATE live_signals_log SET price_60m=?, ret_60m_bp=?, hit_60m=?, evaluated_at=? WHERE id=?",
                    (p60, r60, h60, ev_ts, sid),
                )
        con.commit()

    # Automatically reconcile throttled bandit counterfactuals & step Online RL whenever outcomes close
    try:
        from core import live_rl_online as lro

        lro.reconcile_bandit_counterfactuals(intraday_db=target)
        lro.update_online_rl_policies(intraday_db=target, target_hit_pct=target_hit_pct)
    except Exception:
        pass
    return len(updates)


def live_performance_summary(intraday_db: str | None = None) -> dict:
    """Return realized accuracy summary and signal velocity of `live_signals_log` (read-only safe)."""
    zero = {
        "total": 0,
        "eval_15m": 0,
        "hit_rate_15m": 0.0,
        "mean_15m_bp": 0.0,
        "eval_60m": 0,
        "hit_rate_60m": 0.0,
        "mean_60m_bp": 0.0,
        "signals_1m": 0,
        "signals_5m": 0,
        "signals_per_min_5m": 0.0,
        "signals_peak_1m": 0,
        "signals_1h": 0,
        "signals_24h": 0,
        "signals_per_hour_6h": 0.0,
    }
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return zero
    with closing(li.connect_intraday(target, ro=True)) as con:
        try:
            if not con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_signals_log'"
            ).fetchone():
                return zero
            cols = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            where_v2 = ""
            if "engine_ver" in cols:
                v_cur = con.execute(
                    "SELECT count(*) FROM live_signals_log WHERE engine_ver >= ? AND (hit_15m IS NOT NULL OR hit_60m IS NOT NULL)",
                    (LIVE_ENGINE_VER,),
                ).fetchone()
                if v_cur and int(v_cur[0] or 0) >= 1:
                    where_v2 = f" WHERE engine_ver >= {LIVE_ENGINE_VER}"
                else:
                    v3_eval = con.execute(
                        "SELECT count(*) FROM live_signals_log WHERE engine_ver >= 3 AND (hit_15m IS NOT NULL OR hit_60m IS NOT NULL)"
                    ).fetchone()
                    if v3_eval and int(v3_eval[0] or 0) > 0:
                        where_v2 = " WHERE engine_ver >= 3"
            row = con.execute(
                "SELECT count(*), "
                "sum(CASE WHEN hit_15m IS NOT NULL THEN 1 ELSE 0 END), "
                "avg(CASE WHEN hit_15m IS NOT NULL THEN hit_15m * 100.0 END), "
                "avg(ret_15m_bp), "
                "sum(CASE WHEN hit_60m IS NOT NULL THEN 1 ELSE 0 END), "
                "avg(CASE WHEN hit_60m IS NOT NULL THEN hit_60m * 100.0 END), "
                "avg(ret_60m_bp) "
                f"FROM live_signals_log{where_v2}"
            ).fetchone()
            if not row or not row[0]:
                return zero
            now_dt = datetime.now(UTC)
            cut_1m = (now_dt - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cut_5m = (now_dt - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cut_15m = (now_dt - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cut_1h = (now_dt - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cut_6h = (now_dt - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cut_24h = (now_dt - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
            vel_row = con.execute(
                "SELECT "
                "sum(CASE WHEN recorded_at >= ? THEN 1 ELSE 0 END), "
                "sum(CASE WHEN recorded_at >= ? THEN 1 ELSE 0 END), "
                "sum(CASE WHEN recorded_at >= ? THEN 1 ELSE 0 END), "
                "sum(CASE WHEN recorded_at >= ? THEN 1 ELSE 0 END), "
                "sum(CASE WHEN recorded_at >= ? THEN 1 ELSE 0 END), "
                "count(DISTINCT CASE WHEN recorded_at >= ? THEN substr(recorded_at, 1, 13) END) "
                "FROM live_signals_log",
                (cut_1m, cut_5m, cut_1h, cut_6h, cut_24h, cut_6h),
            ).fetchone()
            peak_row = con.execute(
                "SELECT MAX(c) FROM ("
                "SELECT COUNT(*) AS c FROM live_signals_log "
                "WHERE recorded_at >= ? GROUP BY substr(recorded_at, 1, 16))",
                (cut_15m,),
            ).fetchone()
            sig_1m = int((vel_row[0] if vel_row else 0) or 0)
            sig_5m = int((vel_row[1] if vel_row else 0) or 0)
            sig_1h = int((vel_row[2] if vel_row else 0) or 0)
            sig_6h = int((vel_row[3] if vel_row else 0) or 0)
            sig_24h = int((vel_row[4] if vel_row else 0) or 0)
            hrs_6h = max(1, int((vel_row[5] if vel_row else 0) or 0))
            sig_peak_1m = int((peak_row[0] if peak_row else 0) or 0)
            return {
                "total": int(row[0] or 0),
                "eval_15m": int(row[1] or 0),
                "hit_rate_15m": round(float(row[2] or 0.0), 1),
                "mean_15m_bp": round(float(row[3] or 0.0), 1),
                "eval_60m": int(row[4] or 0),
                "hit_rate_60m": round(float(row[5] or 0.0), 1),
                "mean_60m_bp": round(float(row[6] or 0.0), 1),
                "signals_1m": sig_1m,
                "signals_5m": sig_5m,
                "signals_per_min_5m": round(sig_5m / 5.0, 1) if sig_5m > 0 else 0.0,
                "signals_peak_1m": sig_peak_1m,
                "signals_1h": sig_1h,
                "signals_24h": sig_24h,
                "signals_per_hour_6h": round(sig_6h / hrs_6h, 1) if sig_6h > 0 else 0.0,
            }
        except sqlite3.Error:
            return zero


def _compute_live_scalp_barriers(
    bars_1m: list[dict],
    price: float,
    side: int,
    market: str = "US",
    entry_lo=None,
    entry_hi=None,
    horizon_min: int = 60,
) -> tuple[float, float, float, float]:
    """Compute causal horizon-scaled intraday scalp barriers aligned with Online RL replay."""
    px = float(price or 0.0)
    if px <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    s_dir = 1 if int(side) >= 0 else -1
    mkt_up = str(market or "US").upper()
    is_fx = mkt_up == "FOREX"
    h_m = int(horizon_min or 60)
    if len(bars_1m) >= 5:
        win = bars_1m[-15:]
        trs = []
        for idx_w, b in enumerate(win):
            hi_b, lo_b, cl_b = float(b["high"]), float(b["low"]), float(b["close"])
            prev_c = float(win[idx_w - 1]["close"]) if idx_w > 0 else float(b.get("open") or cl_b)
            trs.append(max(hi_b - lo_b, abs(cl_b - prev_c), 0.0))
        atr_1m = float(np.mean(trs))
    else:
        atr_1m = px * (0.00025 if is_fx else 0.0005)
    min_sw_fl = 0.0007 if is_fx else 0.0015
    swing = max(atr_1m * 3.87, px * min_sw_fl)
    fric_bp = _LIVE_MARKET_FRICTION_BP.get(mkt_up, 3.0)
    if h_m <= 5:
        tp_mult_h, sl_mult_h = 0.48, 0.72
        fric_mult, floor_tp, floor_sl = 1.15, (2.8 if is_fx else 4.5), (0.0014 if is_fx else 0.0026)
    elif h_m <= 15:
        tp_mult_h, sl_mult_h = 0.68, 0.84
        fric_mult, floor_tp, floor_sl = 1.35, (3.3 if is_fx else 5.5), (0.0016 if is_fx else 0.0030)
    elif h_m <= 30:
        tp_mult_h, sl_mult_h = 0.84, 0.93
        fric_mult, floor_tp, floor_sl = 1.50, (3.8 if is_fx else 6.0), (0.0017 if is_fx else 0.0033)
    else:
        tp_mult_h, sl_mult_h = 1.0, 1.0
        fric_mult, floor_tp, floor_sl = 1.60, (4.0 if is_fx else 6.5), (0.0018 if is_fx else 0.0035)
    min_tp_d = max(fric_bp * fric_mult, floor_tp) / 10000.0
    tp_d = float(np.clip(0.50 * tp_mult_h * swing / px, min_tp_d, 0.014))
    sl_d = float(np.clip(2.05 * sl_mult_h * swing / px, floor_sl, 0.035))

    sl = _round_live_px(px * (1.0 - s_dir * sl_d))
    tp = _round_live_px(px * (1.0 + s_dir * tp_d))
    if s_dir > 0 and tp <= px * (1.0 + min_tp_d * 0.85):
        tp = float(f"{px * (1.0 + max(tp_d, min_tp_d)):.10g}")
    elif s_dir < 0 and tp >= px * (1.0 - min_tp_d * 0.85):
        tp = float(f"{px * (1.0 - max(tp_d, min_tp_d)):.10g}")
    if s_dir > 0 and sl >= px * 0.9994:
        sl = float(f"{px * (1.0 - max(sl_d, floor_sl)):.10g}")
    elif s_dir < 0 and sl <= px * 1.0006:
        sl = float(f"{px * (1.0 + max(sl_d, floor_sl)):.10g}")

    elo = float(entry_lo) if entry_lo else 0.0
    ehi = float(entry_hi) if entry_hi else 0.0
    e_ok = (
        elo > 0.0
        and ehi >= elo
        and (ehi - elo) <= 1.25 * swing
        and (elo - 0.45 * swing) <= px <= (ehi + 0.45 * swing)
    )
    if not e_ok:
        elo = px - (0.30 * swing if s_dir > 0 else 0.22 * swing)
        ehi = px + (0.22 * swing if s_dir > 0 else 0.30 * swing)
    return _round_live_px(elo), _round_live_px(ehi), sl, tp


def _compute_live_60m_barriers(
    bars_1m: list[dict],
    price: float,
    side: int,
    market: str = "US",
    entry_lo=None,
    entry_hi=None,
) -> tuple[float, float, float, float]:
    """Compute causal 60-minute intraday scalp barriers aligned with Online RL replay (`0.50x / 2.05x` swing)."""
    return _compute_live_scalp_barriers(
        bars_1m, price, side, market=market, entry_lo=entry_lo, entry_hi=entry_hi, horizon_min=60
    )


def _round_live_px(val: float) -> float:
    """Scale-aware rounding that preserves precision on micro-priced assets (e.g. SHIB, PEPE)."""
    v = float(val or 0.0)
    if v <= 0.0:
        return 0.0
    av = abs(v)
    if av < 1e-4:
        return round(v, 10)
    if av < 0.01:
        return round(v, 8)
    if av < 1.0:
        return round(v, 6)
    return round(v, 4)


def _sanitize_intraday_barriers(
    price: float,
    side: int,
    entry_lo,
    entry_hi,
    stop_px,
    target_px,
    swing: float | None = None,
) -> tuple[float, float, float, float]:
    """Validate direction and clamp intraday 60m entry/stop/target barriers around `price`."""
    px = float(price or 0.0)
    if px <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    s_dir = 1 if int(side) >= 0 else -1
    def_stop_d = (1.50 * swing / px) if (swing and swing > 0) else 0.014
    def_targ_d = (2.40 * swing / px) if (swing and swing > 0) else 0.022
    def_stop_d = float(np.clip(def_stop_d, 0.0025, 0.035))
    def_targ_d = float(np.clip(def_targ_d, 0.0030, 0.050))

    sl = float(stop_px) if stop_px else 0.0
    sl_ok = (
        sl > 0.0
        and ((s_dir > 0 and sl < px) or (s_dir < 0 and sl > px))
        and 0.0025 <= abs(px - sl) / px <= 0.035
    )
    if not sl_ok:
        sl = px * (1.0 - s_dir * def_stop_d)

    tp = float(target_px) if target_px else 0.0
    tp_ok = (
        tp > 0.0
        and ((s_dir > 0 and tp > px) or (s_dir < 0 and tp < px))
        and 0.0030 <= abs(tp - px) / px <= 0.050
    )
    if not tp_ok:
        tp = px * (1.0 + s_dir * def_targ_d)

    elo = float(entry_lo) if entry_lo else 0.0
    ehi = float(entry_hi) if entry_hi else 0.0
    e_ok = (
        elo > 0.0
        and ehi >= elo
        and abs(elo - px) / px <= 0.035
        and abs(ehi - px) / px <= 0.035
    )
    if not e_ok:
        elo = px * 0.997
        ehi = px * 1.003

    return _round_live_px(elo), _round_live_px(ehi), _round_live_px(sl), _round_live_px(tp)


def _synthesize_intraday_levels(bars_1m: list[dict], price: float, side: int) -> dict:
    """Compute causal intraday ATR-based Entry Zone, Stop, and Target when daily levels are absent."""
    if price <= 0 or len(bars_1m) < 5:
        return {"entry_low": None, "entry_high": None, "stop": None, "target": None}
    trs = []
    for i in range(max(1, len(bars_1m) - 20), len(bars_1m)):
        h = float(bars_1m[i]["high"])
        lo = float(bars_1m[i]["low"])
        pc = float(bars_1m[i - 1]["close"])
        trs.append(max(h - lo, abs(h - pc), abs(lo - pc)))
    atr_1m = float(np.mean(trs)) if trs else price * 0.001
    # Scale 1m ATR to ~15m intraday swing unit (sqrt(15) ~= 3.87), floor at 15 bp
    swing = max(atr_1m * 3.87, price * 0.0015)
    if side >= 0:
        e_lo = price - 0.35 * swing
        e_hi = price + 0.25 * swing
        stop = price - 1.50 * swing
        target = price + 2.40 * swing
    else:
        e_lo = price - 0.25 * swing
        e_hi = price + 0.35 * swing
        stop = price + 1.50 * swing
        target = price - 2.40 * swing
    e_lo, e_hi, stop, target = _sanitize_intraday_barriers(price, side, e_lo, e_hi, stop, target, swing=swing)
    return {"entry_low": e_lo, "entry_high": e_hi, "stop": stop, "target": target}


_DAILY_PIN_BIAS_CACHE: dict[str, object] = {"sig": None, "map": {}}


def _load_daily_pin_bias_map(db_path: str | None = None) -> dict[str, tuple[int, int, float, str]]:
    """Bulk-load latest daily `(side, confluence, sig_strength, source_tag)` per asset once per market.db mtime."""
    mdb = db_path or li.MARKET_DB
    if not mdb or not os.path.exists(mdb):
        return {}
    try:
        sig = (os.path.abspath(mdb), os.path.getmtime(mdb))
    except OSError:
        return {}
    if _DAILY_PIN_BIAS_CACHE["sig"] == sig:
        return _DAILY_PIN_BIAS_CACHE["map"]  # type: ignore[return-value]
    out: dict[str, tuple[int, int, float, str]] = {}
    try:
        from pathlib import Path

        uri = Path(mdb).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as con:
            tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "session_timing_log" in tbls:
                for a, pos_v, act_v in con.execute(
                    "SELECT t.asset, t.pos, t.action FROM session_timing_log t "
                    "JOIN (SELECT asset, MAX(date) AS md FROM session_timing_log GROUP BY asset) m "
                    "ON t.asset = m.asset AND t.date = m.md "
                    "WHERE t.pos != 0 AND (t.action LIKE 'ENTER%' OR t.action = 'HOLD')"
                ):
                    s_i = 1 if int(pos_v) > 0 else -1
                    is_ent = str(act_v or "").startswith("ENTER")
                    out[str(a)] = (s_i, 3 if is_ent else 2, 0.72 if is_ent else 0.60, "SESSIONS")
            if "session_split_all" in tbls:
                for a, sd_v, st_v in con.execute(
                    "SELECT s.asset, s.side, s.strong FROM session_split_all s "
                    "JOIN (SELECT asset, MAX(date) AS md FROM session_split_all WHERE target = 'day' GROUP BY asset) m "
                    "ON s.asset = m.asset AND s.date = m.md "
                    "WHERE s.target = 'day' AND s.side IN ('BUY', 'SELL')"
                ):
                    a_s = str(a)
                    if a_s in out:
                        continue
                    s_i = 1 if str(sd_v).upper() == "BUY" else -1
                    is_st = int(st_v or 0) == 1
                    out[a_s] = (s_i, 3 if is_st else 2, 0.75 if is_st else 0.58, "SESSIONS")
            if "prediction_log" in tbls:
                for a, sig_v, prob_v in con.execute(
                    "SELECT p.asset, p.signal, p.probability FROM prediction_log p "
                    "JOIN (SELECT asset, MAX(date) AS md FROM prediction_log GROUP BY asset) m "
                    "ON p.asset = m.asset AND p.date = m.md"
                ):
                    a_s = str(a)
                    if a_s in out:
                        continue
                    sig_s, prob = str(sig_v or ""), float(prob_v or 0.5)
                    if sig_s == "BUY":
                        out[a_s] = (1, 2, max(0.55, prob), "DAILY")
                    elif sig_s == "SELL":
                        out[a_s] = (-1, 2, max(0.55, 1.0 - prob), "DAILY")
                    elif prob >= 0.54:
                        out[a_s] = (1, 1, prob, "PROB+")
                    elif prob <= 0.46:
                        out[a_s] = (-1, 1, 1.0 - prob, "PROB-")
    except Exception:
        pass
    _DAILY_PIN_BIAS_CACHE["sig"] = sig
    _DAILY_PIN_BIAS_CACHE["map"] = out
    return out


def _synthesize_pinned_signal(
    asset: str,
    market: str,
    b1m: list[dict],
    micro: dict,
    db_path: str | None = None,
) -> dict:
    """Derive a real intraday directional signal + levels for a user-pinned asset lacking a daily ticket."""
    from core import dashboard

    px = float(micro.get("price") or 0.0)
    side = 0
    side_label = "WATCH"
    sig_strength = 0.0
    confluence = 1
    source_tag = "LIVE 1m"
    lv = {}
    try:
        lv = (dashboard.levels_by_asset(db_path=db_path or li.MARKET_DB) or {}).get(asset) or {}
    except Exception:
        lv = {}

    # 1. Check latest calibrated Sessions signal (timing + session_split) from bulk mtime-cached map
    if lv.get("side") in ("BUY", "SELL"):
        side = 1 if lv["side"] == "BUY" else -1
        confluence = 2
        sig_strength = 0.55
        source_tag = "LEVELS"
    else:
        bias_row = _load_daily_pin_bias_map(db_path).get(asset)
        if bias_row is not None:
            side, confluence, sig_strength, source_tag = bias_row

    # 2. Intraday live microstructure bias (VWAP pullback discount + aligned 3m/5m/15m flow)
    ofi_1m = float(micro.get("ofi_1m") if micro.get("ofi_1m") is not None else (micro.get("ofi") or 0.0))
    ofi_3m = float(micro.get("ofi_3m") if micro.get("ofi_3m") is not None else ofi_1m)
    ofi_5m = float(micro.get("ofi_5m") if micro.get("ofi_5m") is not None else ofi_1m)
    r5 = float(micro.get("ret_5m_bp") or 0.0)
    r15 = float(micro.get("ret_15m_bp") or 0.0)
    vwap = micro.get("vwap")
    vw_z_long = float(micro.get("vwap_z") or 0.0)

    if side == 0 and px > 0 and len(b1m) >= 5:
        best_flow = None
        if len(b1m) >= 10:
            for cand_s in (1, -1):
                qc = float(cand_s)
                vz_c = qc * vw_z_long if vwap else 0.0
                o5_s = qc * ofi_5m
                o15_s = qc * ofi_1m
                o3_s = qc * ofi_3m
                r5_s = qc * r5
                if -0.05 <= vz_c <= 2.25 and o5_s >= 0.07 and o15_s >= 0.04 and -16.0 <= r5_s <= 15.0:
                    qual = o5_s + 0.6 * o15_s + 0.25 * max(0.0, vz_c)
                    if best_flow is None or qual > best_flow[0]:
                        is_strong_flow = (vz_c >= 0.12) or (o5_s >= 0.14) or (o3_s >= 0.15)
                        best_flow = (qual, cand_s, 2 if is_strong_flow else 1, min(0.80, 0.52 + 0.4 * o5_s + 0.10 * max(0.0, vz_c)))
        if best_flow is None and bool(micro.get("zero_vol_feed")):
            for cand_s in (1, -1):
                qc = float(cand_s)
                vz_c = qc * vw_z_long if vwap else 0.0
                o3_s = qc * ofi_3m
                o5_s = qc * ofi_5m
                o15_s = qc * ofi_1m
                r5_s = qc * r5
                pullback_ok = (0.20 <= vz_c <= 2.20 and o3_s >= 0.02 and -6.0 <= r5_s <= 16.0 and qc * r15 >= -6.0)
                cont_ok = (0.06 <= vz_c <= 2.20 and o5_s >= 0.03 and o15_s >= 0.02 and 0.5 <= r5_s <= 16.0 and qc * r15 >= -3.0)
                if pullback_ok or cont_ok:
                    qual = o5_s + 0.5 * o15_s + 0.25 * max(0.0, vz_c) + 0.25 * max(0.0, o3_s)
                    if best_flow is None or qual > best_flow[0]:
                        best_flow = (qual, cand_s, 2, min(0.78, 0.52 + 0.35 * o5_s + 0.10 * vz_c))
        if best_flow is None:
            for cand_s in (1, -1):
                qc = float(cand_s)
                o5_s = qc * ofi_5m
                o15_s = qc * ofi_1m
                r5_s = qc * r5
                if o5_s >= 0.05 and o15_s >= 0.04 and r5_s >= 1.5 and qc * r15 >= -2.0:
                    qual = o5_s + 0.5 * o15_s + 0.02 * min(30.0, r5_s)
                    if best_flow is None or qual > best_flow[0]:
                        best_flow = (qual, cand_s, 1, min(0.75, 0.50 + 0.30 * o5_s))
        if best_flow is not None:
            _, side, confluence, sig_strength = best_flow
            source_tag = "LIVE FLOW"
    elif side != 0:
        qc = float(side)
        if qc * ofi_5m >= 0.06 and qc * r15 >= -5.0:
            confluence = max(confluence, 2)

    if side > 0:
        side_label = "LONG"
    elif side < 0:
        side_label = "SHORT"

    e_lo = lv.get("entry_low")
    e_hi = lv.get("entry_high")
    stop = lv.get("stop")
    target = lv.get("target")
    if side != 0 and px > 0:
        if not e_lo or not stop or not target:
            synth = _synthesize_intraday_levels(b1m, px, side)
            e_lo = e_lo or synth["entry_low"]
            e_hi = e_hi or synth["entry_high"]
            stop = stop or synth["stop"]
            target = target or synth["target"]
        e_lo, e_hi, stop, target = _sanitize_intraday_barriers(px, side, e_lo, e_hi, stop, target)

    return {
        "side": side,
        "side_label": side_label,
        "sig_strength": round(sig_strength, 3),
        "confluence": confluence,
        "entry_low": e_lo,
        "entry_high": e_hi,
        "stop": stop,
        "target": target,
        "source_tag": source_tag,
    }


def _live_board_disk_path(db_path: str | None = None) -> str:
    base_dir = os.path.dirname(os.path.abspath(db_path or li.MARKET_DB))
    return os.path.join(base_dir, "_live_board_cache.json")


def _load_live_board_disk(
    db_path: str | None = None,
    max_age_s: float = 1800.0,
) -> dict | None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    path = _live_board_disk_path(db_path)
    try:
        if not os.path.exists(path):
            return None
        if (time.time() - os.path.getmtime(path)) > max_age_s:
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            return data
    except Exception:
        return None
    return None


def _save_live_board_disk(board: dict, db_path: str | None = None) -> None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    path = _live_board_disk_path(db_path)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(board, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def evaluate_live_open_positions(
    intraday_db: str | None = None,
    bars_1m_cache: dict[str, list[dict]] | None = None,
    quotes_map: dict[str, dict] | None = None,
    limit: int = 24,
) -> list[dict]:
    """Evaluate active open live signals for TP, SL, Time Exit, Early Scratch, or Trailing exits."""
    target = intraday_db or li.INTRADAY_DB
    if not os.path.exists(target):
        return []
    cutoff = (datetime.now(UTC) - timedelta(minutes=65)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(li.connect_intraday(target, ro=True)) as con:
        try:
            if not con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_signals_log'"
            ).fetchone():
                return []
            cols_o = {r[1] for r in con.execute("PRAGMA table_info(live_signals_log)").fetchall()}
            h_sel = "COALESCE(horizon_min, 60)" if "horizon_min" in cols_o else "60"
            v_sel = "verdict" if "verdict" in cols_o else "'EXECUTE NOW'"
            open_rows = con.execute(
                f"SELECT id, bucket_ts, recorded_at, asset, market, side, entry_price, target_price, stop_price, {h_sel}, {v_sel} "
                "FROM live_signals_log WHERE hit_60m IS NULL AND recorded_at >= ? "
                "ORDER BY id DESC LIMIT ?",
                (cutoff, int(limit) * 3),
            ).fetchall()
        except sqlite3.Error:
            return []

    if not open_rows:
        return []
    now_dt = datetime.now(UTC)
    seen_assets: set[str] = set()
    out: list[dict] = []
    for sid, b_ts, rec_at, asset, mkt, side, epx, tp_px, sl_px, h_raw, verdict_raw in open_rows:
        a_up = str(asset or "").upper()
        if not a_up or a_up in seen_assets:
            continue
        epx_f = float(epx or 0.0)
        if epx_f <= 0.0:
            continue
        h_min = int(h_raw or 60)
        if h_min == 60 and "#" in str(b_ts or ""):
            try:
                h_min = int(str(b_ts).split("#", 1)[1].rstrip("m"))
            except ValueError:
                h_min = 60
        try:
            t_rec = datetime.fromisoformat(str(rec_at))
            if t_rec.tzinfo is None:
                t_rec = t_rec.replace(tzinfo=UTC)
            age_m = max(0.0, (now_dt - t_rec).total_seconds() / 60.0)
        except ValueError:
            age_m = 0.0
        if age_m > float(h_min) + 5.0:
            continue
        seen_assets.add(a_up)
        b1m = (bars_1m_cache or {}).get(a_up) or li.load_bars(a_up, timeframe="1m", limit=40, db_path=target)
        q_row = (quotes_map or {}).get(a_up)
        micro = compute_microstructure(b1m, [], q_row, side=int(side or 1))
        cur_px = float(micro.get("price") or epx_f)
        q = 1.0 if int(side or 1) >= 0 else -1.0
        unr_bp = round(q * (cur_px / epx_f - 1.0) * 10000.0, 1)
        o3_s = q * float(micro.get("ofi_3m") or 0.0)
        o5_s = q * float(micro.get("ofi_5m") or 0.0)

        tp_f = float(tp_px) if (tp_px and float(tp_px) > 0) else None
        sl_f = float(sl_px) if (sl_px and float(sl_px) > 0) else None
        tp_bp = abs(tp_f / epx_f - 1.0) * 10000.0 if tp_f else 15.0
        sl_bp = abs(epx_f / sl_f - 1.0) * 10000.0 if sl_f else 45.0
        rem_m = round(max(0.0, float(h_min) - age_m), 1)

        action = "HOLD"
        reason = f"{rem_m:.0f}m left | OFI3 {o3_s:+.2f}"
        if (tp_f is not None and ((q > 0 and cur_px >= tp_f) or (q < 0 and cur_px <= tp_f))) or unr_bp >= tp_bp:
            action = "TAKE PROFIT"
            reason = f"Target reached ({unr_bp:+.1f} bp >= {tp_bp:.1f} bp) — close position"
        elif (sl_f is not None and ((q > 0 and cur_px <= sl_f) or (q < 0 and cur_px >= sl_f))) or unr_bp <= -sl_bp:
            action = "STOP HIT"
            reason = f"Stop-loss breached ({unr_bp:+.1f} bp <= -{sl_bp:.1f} bp) — exit immediately"
        elif age_m >= float(h_min):
            action = "TIME EXIT"
            reason = f"Horizon {h_min}m expired ({unr_bp:+.1f} bp) — close at market"
        elif age_m >= max(2.0, 0.12 * float(h_min)) and unr_bp <= -0.18 * sl_bp and o3_s <= -0.18 and o5_s <= -0.12:
            action = "EARLY SCRATCH"
            reason = f"Flow broke against trade (OFI3 {o3_s:+.2f}, OFI5 {o5_s:+.2f}) — cut before SL"
        elif unr_bp >= 0.75 * tp_bp and o3_s >= 0.14 and o5_s >= 0.08:
            action = "TRAIL PROFIT"
            reason = f"Strong momentum pressing TP ({unr_bp:+.1f} bp, OFI3 {o3_s:+.2f}) — trail stop"
        elif (age_m >= 0.55 * float(h_min) and 0.0 <= unr_bp <= 0.35 * tp_bp) or unr_bp >= 0.50 * tp_bp:
            action = "BREAKEVEN STOP"
            reason = f"Move stop to entry ({epx_f:.5g}) to protect capital ({rem_m:.0f}m left)"

        out.append({
            "id": sid,
            "asset": a_up,
            "market": mkt or "US",
            "side": int(side or 1),
            "side_label": "LONG" if int(side or 1) > 0 else "SHORT",
            "verdict": str(verdict_raw or "EXECUTE NOW"),
            "horizon_min": h_min,
            "horizon_tag": f"{h_min}m",
            "entry_price": epx_f,
            "stop_price": sl_f,
            "target_price": tp_f,
            "price": cur_px,
            "unrealized_bp": unr_bp,
            "age_min": round(age_m, 1),
            "remaining_min": rem_m,
            "ofi_3m": round(o3_s, 2),
            "recorded_at": str(rec_at or ""),
            "exit_action": action,
            "reason": reason,
        })
        if len(out) >= int(limit):
            break
    prio = {
        "STOP HIT": 0,
        "TAKE PROFIT": 1,
        "TIME EXIT": 2,
        "EARLY SCRATCH": 3,
        "TRAIL PROFIT": 4,
        "BREAKEVEN STOP": 5,
        "HOLD": 6,
    }
    out.sort(key=lambda x: (prio.get(x["exit_action"], 9), -abs(x["unrealized_bp"])))
    return out


def _best_intraday_flow_side(
    asset: str,
    market: str,
    b1m: list[dict],
    b1s: list[dict],
    q_row: dict | None,
    *,
    mkt_ret_5m_bp: float | None = None,
    mkt_ret_15m_bp: float | None = None,
    mkt_ret_60m_bp: float | None = None,
    mkt_breadth_15m: float | None = None,
    mkt_breadth_60m: float | None = None,
    conviction_votes: int = 0,
    target_precision: float = 80.0,
    now_utc: datetime | None = None,
    bars_1m_cache: dict[str, list[dict]] | None = None,
) -> tuple[int, float, dict] | None:
    """Evaluate both `+1` and `-1` intraday sides with the 4-head ensemble + lead-lag + TCN."""
    if len(b1m) < 15:
        return None
    from core import live_rl_online as lro
    from core import live_tcn

    cur_dt = now_utc or datetime.now(UTC)
    mkt_u = str(market or "US").upper()
    best: tuple[float, int, dict] | None = None
    for cand_s in (1, -1):
        micro_c = compute_microstructure(b1m, b1s, q_row, side=cand_s)
        vw = micro_c.get("vwap")
        if micro_c["price"] <= 0 or not vw or float(vw) <= 0:
            continue
        o3 = float(micro_c.get("ofi_3m") if micro_c.get("ofi_3m") is not None else micro_c.get("ofi") or 0.0)
        o5 = float(micro_c.get("ofi_5m") if micro_c.get("ofi_5m") is not None else micro_c.get("ofi") or 0.0)
        o15 = float(micro_c.get("ofi_1m") if micro_c.get("ofi_1m") is not None else micro_c.get("ofi") or 0.0)
        o30 = float(micro_c.get("ofi_30m") if micro_c.get("ofi_30m") is not None else o15)
        raw_sw = float(micro_c.get("swing_bp") or (6.0 if mkt_u == "FOREX" else 14.0))
        wait_bp = adapt_snell_subhourly(
            asset=asset,
            market=mkt_u,
            side=cand_s,
            sig_strength=0.55,
            micro=micro_c,
            fallback_wait_bp=0.0,
        )
        ll_c = compute_lead_lag_signal(asset, mkt_u, cand_s, b1m, bars_1m_cache or {}) if bars_1m_cache else {}
        fv = lro.build_live_exec_feature_vec(
            market=mkt_u,
            side=cand_s,
            vz=float(micro_c.get("vwap_z") or 0.0),
            o3=o3,
            o5=o5,
            o15=o15,
            o30=o30,
            bar_clv=float(micro_c.get("bar_clv") or 0.0),
            r2_bp=float(micro_c.get("ret_2m_bp") or micro_c.get("ret_5m_bp") or 0.0),
            r5_bp=float(micro_c.get("ret_5m_bp") or 0.0),
            r15_bp=float(micro_c.get("ret_15m_bp") or 0.0),
            r60_bp=float(micro_c.get("ret_60m_bp") or micro_c.get("ret_15m_bp") or 0.0),
            rsi_14m=float(micro_c.get("rsi_14m") or 50.0),
            path_eff=float(micro_c.get("path_eff") or 0.5),
            loc_in_day=float(micro_c.get("loc_in_day") or 0.5),
            mk5_bp=float(mkt_ret_5m_bp or 0.0),
            mk15_bp=float(mkt_ret_15m_bp or 0.0),
            mk60_bp=float(mkt_ret_60m_bp or 0.0),
            br15=float(mkt_breadth_15m or 0.0),
            br60=float(mkt_breadth_60m or 0.0),
            conv=int(conviction_votes),
            raw_sw_bp=raw_sw,
            wait_bp=float(wait_bp),
            lead_imp_bp=float(ll_c.get("lead_imp_bp") or 0.0),
            lag_gap_bp=float(ll_c.get("lag_gap_bp") or 0.0),
            micro_edge_bp=float(micro_c.get("micro_edge_bp") or 0.0),
            signed_vpin=float(micro_c.get("signed_vpin") or 0.0),
            include_extended=True,
        )
        tcn_p = live_tcn.score_tcn_bars(b1m, cand_s)
        p_c, p_meta = lro.score_live_exec_prob(fv, tcn_prob=tcn_p)
        if p_c is None:
            continue
        p_c_h = lro.adjust_prob_for_horizon(p_c, fv, 15, p_meta)
        m_thr = lro.exec_prob_threshold(
            mkt_u,
            target_precision=target_precision,
            meta=p_meta,
            is_weekend=(cur_dt.weekday() >= 5),
            now_utc=cur_dt,
            horizon_min=15,
        )
        if p_c_h >= m_thr and (best is None or p_c_h > best[0]):
            best = (float(p_c_h), cand_s, micro_c)
    if best is None:
        return None
    return best[1], best[0], best[2]


def build_live_board(
    market: str | None = None,
    limit: int = 220,
    refresh_feeds: bool = True,
    min_refresh_gap_s: float = 2.5,
    db_path: str | None = None,
    intraday_db: str | None = None,
    http=None,
    pinned_assets: list[str] | None = None,
    max_spread_bp: float = 45.0,
    use_online_rl: bool = True,
    target_precision: float = 80.0,
    workers: int = 24,
    fast_snapshot: bool = False,
    include_1s: bool = True,
    multi_horizon: bool = True,
) -> dict:
    """Build real-time `1m` / `1s` Live Trading Monitor state for the active watch-universe."""
    limit = max(1, min(600, int(limit)))
    workers = max(2, min(32, int(workers)))
    pinned_clean = [a.strip().upper() for a in (pinned_assets or []) if a and a.strip()]
    cache_key = (
        market,
        tuple(pinned_clean),
        limit,
        round(float(max_spread_bp), 1),
        bool(use_online_rl),
        round(float(target_precision), 0),
        workers,
        bool(multi_horizon),
    )
    with _CACHE_LOCK:
        now_t = time.time()
        if (
            not refresh_feeds
            and _LIVE_BOARD_CACHE["board"] is not None
            and _LIVE_BOARD_CACHE["market"] == cache_key
            and (now_t - float(_LIVE_BOARD_CACHE["ts"])) < 60.0
        ):
            return _LIVE_BOARD_CACHE["board"]  # type: ignore[return-value]
        if (
            refresh_feeds
            and _LIVE_BOARD_CACHE["board"] is not None
            and _LIVE_BOARD_CACHE["market"] == cache_key
            and (now_t - float(_LIVE_BOARD_CACHE["ts"])) < min_refresh_gap_s
        ):
            return _LIVE_BOARD_CACHE["board"]  # type: ignore[return-value]

    if not refresh_feeds and fast_snapshot and not market and not pinned_clean:
        disk_board = _load_live_board_disk(db_path=db_path)
        if disk_board is not None:
            with _CACHE_LOCK:
                _LIVE_BOARD_CACHE["ts"] = time.time()
                _LIVE_BOARD_CACHE["market"] = cache_key
                _LIVE_BOARD_CACHE["board"] = disk_board
            return disk_board

    target_intra = _resolve_intraday_db(db_path, intraday_db)
    base = build_active_intraday_signals(db_path=db_path, limit=max(320, limit + 60), intraday_db=target_intra)
    candidates = base["rows"]
    if market and market.upper() != "ALL":
        m_up = market.upper()
        candidates = [c for c in candidates if c["market"].upper() == m_up]

    # Inject user-pinned assets so any ticker from the 846-asset universe can be monitored live
    by_asset = {c["asset"]: {**c, "pinned": c["asset"] in pinned_clean} for c in candidates}
    watch_rows = []
    seen = set()
    for pa in pinned_clean:
        if pa in seen:
            continue
        seen.add(pa)
        if pa in by_asset:
            watch_rows.append(by_asset[pa])
        else:
            _, _, pmkt = li.classify_feed(pa)
            watch_rows.append({
                "asset": pa,
                "market": pmkt,
                "cat": pmkt.lower(),
                "side": 1,
                "side_label": "WATCH",
                "consensus": "WATCH",
                "decision_1h": "WATCH",
                "live_verdict": "WATCH",
                "price": 0.0,
                "last_ts": "",
                "wait_adv_bp": 0.0,
                "entry_low": None,
                "entry_high": None,
                "stop": None,
                "target": None,
                "dpg_action": "-",
                "iql_action": "-",
                "session_action": "-",
                "sig_strength": 0.0,
                "pinned": True,
            })

    # Cap passive multi-day HOLD POSITION rows and reserve ~48% of slots for rotating open liquid core
    max_holds = max(2, limit // 12)
    daily_cap = max(12, int(limit * 0.52))
    hold_cnt = 0

    def _can_take_cand(cand: dict) -> bool:
        nonlocal hold_cnt
        if cand.get("live_verdict") == "HOLD POSITION":
            if hold_cnt >= max_holds:
                return False
            hold_cnt += 1
        return True

    liq_candidates = [c for c in candidates if is_liquid_session_utc(c["market"], asset=c.get("asset"))]
    cand_pool = liq_candidates if liq_candidates else candidates

    # Balanced round-robin across open markets when market == ALL so active sessions
    # (CRYPTO, MOEX, FOREX, EU, US, COMMOD, regional INDICES) are never crowded out
    if not market or market.upper() == "ALL":
        by_mkt: dict[str, list[dict]] = {}
        for c in cand_pool:
            if c["asset"] not in seen:
                by_mkt.setdefault(c["market"], []).append(c)
        open_mkts = [
            m for m, lst in by_mkt.items()
            if any(is_liquid_session_utc(m, asset=x.get("asset")) for x in lst)
        ]
        closed_mkts = [m for m in by_mkt if m not in open_mkts]
        for group in (open_mkts, closed_mkts):
            idx = 0
            while len(watch_rows) < min(limit, daily_cap + len(pinned_clean)) and group:
                progressed = False
                for m in group:
                    if len(watch_rows) >= min(limit, daily_cap + len(pinned_clean)):
                        break
                    lst = by_mkt[m]
                    if idx < len(lst):
                        cand = lst[idx]
                        if cand["asset"] not in seen and _can_take_cand(cand):
                            seen.add(cand["asset"])
                            watch_rows.append(by_asset[cand["asset"]])
                            progressed = True
                if not progressed:
                    break
                idx += 1
    else:
        for c in cand_pool:
            if len(watch_rows) >= min(limit, daily_cap + len(pinned_clean)):
                break
            if c["asset"] not in seen and _can_take_cand(c):
                seen.add(c["asset"])
                watch_rows.append(by_asset[c["asset"]])

    # Rotating fill across open-market Tier-1/2 liquid leaders so all 53 CRYPTO, 34 FOREX,
    # 22 COMMOD, 45 RUS, 85 US, 30 EU, 27 ETFS, and 24 INDICES get polled every 1-2 waves
    if len(watch_rows) < limit:
        from config import FULL_ASSET_MAP

        m_filter = market.upper() if (market and market.upper() != "ALL") else None
        core_by_mkt: dict[str, list[str]] = {}
        for ca in LIQUID_CORE_UNIVERSE:
            if ca in seen or ca not in FULL_ASSET_MAP:
                continue
            _, _, cmkt = li.classify_feed(ca)
            if m_filter and cmkt.upper() != m_filter:
                continue
            if not m_filter and not is_liquid_session_utc(cmkt, asset=ca):
                continue
            core_by_mkt.setdefault(cmkt, []).append(ca)
        core_flat: list[tuple[str, str]] = []
        cm_keys = sorted(core_by_mkt.keys())
        c_idx = 0
        while cm_keys:
            added_wave = False
            for mk in cm_keys:
                lst = core_by_mkt[mk]
                if c_idx < len(lst):
                    core_flat.append((lst[c_idx], mk))
                    added_wave = True
            if not added_wave:
                break
            c_idx += 1
        if core_flat:
            ck_key = m_filter or "ALL"
            with _CACHE_LOCK:
                c_start = _CORE_ROTATION_CURSOR.get(ck_key, 0) % len(core_flat)
                c_take = min(len(core_flat), limit - len(watch_rows))
                _CORE_ROTATION_CURSOR[ck_key] = (c_start + c_take) % len(core_flat)
            for off in range(c_take):
                ca, cmkt = core_flat[(c_start + off) % len(core_flat)]
                if ca in seen:
                    continue
                seen.add(ca)
                watch_rows.append({
                    "asset": ca,
                    "market": cmkt,
                    "cat": cmkt.lower(),
                    "side": 1,
                    "side_label": "WATCH",
                    "consensus": "WATCH",
                    "decision_1h": "WATCH",
                    "live_verdict": "WATCH",
                    "price": 0.0,
                    "last_ts": "",
                    "wait_adv_bp": 0.0,
                    "entry_low": None,
                    "entry_high": None,
                    "stop": None,
                    "target": None,
                    "dpg_action": "-",
                    "iql_action": "-",
                    "session_action": "-",
                    "sig_strength": 0.0,
                    "pinned": False,
                    "_auto_core": True,
                })

    # Rotating discovery across remaining open-market liquid assets in the full universe
    if len(watch_rows) < limit:
        from config import FULL_ASSET_MAP

        m_filter = market.upper() if (market and market.upper() != "ALL") else None
        quotes_rot = li.load_live_quotes(db_path=target_intra)
        rot_pool = []
        for ua in sorted(FULL_ASSET_MAP.keys()):
            if ua in seen:
                continue
            _, _, umkt = li.classify_feed(ua)
            if m_filter and umkt.upper() != m_filter:
                continue
            if not m_filter and not is_liquid_session_utc(umkt, asset=ua):
                continue
            q_u = quotes_rot.get(ua)
            if q_u and float(q_u.get("spread_bp") or 0.0) > float(max_spread_bp):
                continue
            if umkt == "RUS" and ua not in LIQUID_CORE_SET and q_u and float(q_u.get("last") or 0.0) <= 0.0:
                continue
            rot_pool.append((ua, umkt))
        if rot_pool:
            cur_key = m_filter or "ALL"
            with _CACHE_LOCK:
                start_idx = _ROTATION_CURSOR.get(cur_key, 0) % len(rot_pool)
                take_n = min(len(rot_pool), limit - len(watch_rows))
                _ROTATION_CURSOR[cur_key] = (start_idx + take_n) % len(rot_pool)
            for off in range(take_n):
                ua, umkt = rot_pool[(start_idx + off) % len(rot_pool)]
                seen.add(ua)
                watch_rows.append({
                    "asset": ua,
                    "market": umkt,
                    "cat": umkt.lower(),
                    "side": 1,
                    "side_label": "WATCH",
                    "consensus": "WATCH",
                    "decision_1h": "WATCH",
                    "live_verdict": "WATCH",
                    "price": 0.0,
                    "last_ts": "",
                    "wait_adv_bp": 0.0,
                    "entry_low": None,
                    "entry_high": None,
                    "stop": None,
                    "target": None,
                    "dpg_action": "-",
                    "iql_action": "-",
                    "session_action": "-",
                    "sig_strength": 0.0,
                    "pinned": False,
                    "_auto_core": True,
                })

    watch_assets = [r["asset"] for r in watch_rows]

    feed_stats = {"bars_1m": 0, "bars_1s": 0, "quotes": 0}
    if refresh_feeds and watch_assets:
        feed_stats = li.refresh_live_universe(
            watch_assets,
            include_1s=bool(include_1s),
            workers=min(workers, max(2, len(watch_assets))),
            db_path=target_intra,
            http=http,
        )
        # Throttled auto-reconciliation (every 30s) so Online RL learns continuously during live streaming
        if (time.time() - float(_LIVE_BOARD_CACHE.get("reconcile_ts") or 0.0)) >= 30.0:
            _LIVE_BOARD_CACHE["reconcile_ts"] = time.time()
            try:
                reconcile_live_signals(intraday_db=target_intra, target_hit_pct=target_precision)
            except Exception:
                pass

    from core import live_rl_online as lro
    from core import live_tcn, live_ws_stream

    online_policies = lro.load_online_rl_policies(intraday_db=target_intra)
    mistake_guards = lro.load_mistake_guards(intraday_db=target_intra) if use_online_rl else {"assets": {}, "sides": {}, "arms": {}, "blocked_list": []}
    bandit_posteriors = lro.load_bandit_posteriors(intraday_db=target_intra) if use_online_rl else {}
    quotes_map = li.load_live_quotes(db_path=target_intra)
    conv_map_live = lro._load_conviction_map(target_intra)
    conv_idx_live = lro._build_causal_bias_index(conv_map_live)

    # Preload 1m/1s bars once (enriching from live WebSocket hub when fresher) & compute breadth
    bars_1m_cache: dict[str, list[dict]] = {}
    bars_1s_cache: dict[str, list[dict]] = {}
    mkt_peers_5m: dict[str, list[float]] = {}
    mkt_peers_15m: dict[str, list[float]] = {}
    mkt_peers_60m: dict[str, list[float]] = {}
    now_board_utc = datetime.now(UTC)
    bulk_1m: dict[str, list[dict]] = {}
    if not os.getenv("PYTEST_CURRENT_TEST") and os.path.exists(target_intra):
        cut_pre = (now_board_utc - timedelta(minutes=190)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(li.connect_intraday(target_intra, ro=True)) as con_pre:
            try:
                if con_pre.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars_1m'"
                ).fetchone():
                    for a_p, ts_p, op_p, hi_p, lo_p, cl_p, vl_p, bv_p, tr_p in con_pre.execute(
                        "SELECT asset, ts, open, high, low, close, volume, buy_volume, trades "
                        "FROM bars_1m WHERE ts >= ? ORDER BY asset, ts ASC",
                        (cut_pre,),
                    ):
                        bulk_1m.setdefault(str(a_p), []).append({
                            "ts": ts_p,
                            "open": op_p,
                            "high": hi_p,
                            "low": lo_p,
                            "close": cl_p,
                            "volume": vl_p,
                            "buy_volume": bv_p,
                            "trades": tr_p,
                        })
            except sqlite3.Error:
                bulk_1m = {}
        # Expand watch_rows with ALL other open-session fresh assets already in intraday.db (up to 680),
        # interleaved round-robin by market so US tickers never starve RUS/EU/FOREX/COMMOD.
        if bulk_1m and len(watch_rows) < 680:
            m_filter_pre = market.upper() if (market and market.upper() != "ALL") else None
            open_by_mkt: dict[str, list[tuple[str, str, list[dict]]]] = {}
            for ua in sorted(bulk_1m.keys()):
                if ua in seen:
                    continue
                b_pre = bulk_1m[ua]
                if len(b_pre) < 15:
                    continue
                age_pre = _feed_age_minutes(b_pre[-1]["ts"], now_utc=now_board_utc)
                if age_pre is None or age_pre > 18.0:
                    continue
                _, _, umkt = li.classify_feed(ua)
                if m_filter_pre and umkt.upper() != m_filter_pre:
                    continue
                if not is_liquid_session_utc(umkt, now_utc=now_board_utc, asset=ua):
                    continue
                open_by_mkt.setdefault(umkt, []).append((ua, umkt, b_pre))
            rr_keys = sorted(open_by_mkt.keys())
            rr_idx = 0
            while rr_keys and len(watch_rows) < 680:
                added_rr = False
                for mk_k in rr_keys:
                    lst_k = open_by_mkt[mk_k]
                    if rr_idx < len(lst_k):
                        ua, umkt, b_pre = lst_k[rr_idx]
                        seen.add(ua)
                        watch_rows.append({
                            "asset": ua,
                            "market": umkt,
                            "cat": umkt.lower(),
                            "side": 1,
                            "side_label": "WATCH",
                            "consensus": "WATCH",
                            "decision_1h": "WATCH",
                            "live_verdict": "WATCH",
                            "price": float(b_pre[-1]["close"] or 0.0),
                            "last_ts": b_pre[-1]["ts"],
                            "wait_adv_bp": 0.0,
                            "entry_low": None,
                            "entry_high": None,
                            "stop": None,
                            "target": None,
                            "dpg_action": "-",
                            "iql_action": "-",
                            "session_action": "-",
                            "sig_strength": 0.0,
                            "pinned": False,
                            "_auto_core": True,
                        })
                        added_rr = True
                        if len(watch_rows) >= 680:
                            break
                if not added_rr:
                    break
                rr_idx += 1

    for wr in watch_rows:
        wa = wr["asset"]
        wm = str(wr.get("market") or "US").upper()
        fx_sign_w = -1.0 if (wm == "FOREX" and not wa.upper().startswith("USD")) else 1.0
        b1m_w = bulk_1m.get(wa) or li.load_bars(wa, timeframe="1m", limit=220, db_path=target_intra)
        b1s_w = li.load_bars(wa, timeframe="1s", limit=120, db_path=target_intra) if (include_1s or wr.get("pinned")) else []
        ws_snap = live_ws_stream.get_ws_snapshot(wa, max_age_s=25.0)
        if ws_snap:
            wq = ws_snap.get("quote")
            if wq and (wa not in quotes_map or str(wq.get("ts") or "") >= str(quotes_map[wa].get("ts") or "")):
                quotes_map[wa] = wq
            wb1s = ws_snap.get("bars_1s") or []
            if wb1s and (not b1s_w or str(wb1s[-1]["ts"]) >= str(b1s_w[-1]["ts"])):
                b1s_w = wb1s
        bars_1m_cache[wa] = b1m_w
        bars_1s_cache[wa] = b1s_w
        if len(b1m_w) >= 61:
            age_1m_w = _feed_age_minutes(b1m_w[-1]["ts"], now_utc=now_board_utc)
            if age_1m_w is not None and age_1m_w <= 20.0:
                c_now = float(b1m_w[-1]["close"])
                c_5 = float(b1m_w[-6]["close"])
                c_15 = float(b1m_w[-16]["close"])
                c_60 = float(b1m_w[-61]["close"])
                if c_now > 0 and c_5 > 0 and c_15 > 0 and c_60 > 0:
                    mkt_peers_5m.setdefault(wm, []).append(fx_sign_w * (c_now / c_5 - 1.0) * 10000.0)
                    mkt_peers_15m.setdefault(wm, []).append(fx_sign_w * (c_now / c_15 - 1.0) * 10000.0)
                    mkt_peers_60m.setdefault(wm, []).append(fx_sign_w * (c_now / c_60 - 1.0) * 10000.0)

    # Ensure core lead-lag drivers are cached even when not in the current rotation slice
    for ld in CORE_LEADER_SET:
        if ld not in bars_1m_cache:
            lb_d = li.load_bars(ld, timeframe="1m", limit=30, db_path=target_intra)
            if lb_d:
                bars_1m_cache[ld] = lb_d

    mkt_med_5m = {m: float(np.median(v)) for m, v in mkt_peers_5m.items() if len(v) >= 3}
    mkt_med_15m = {m: float(np.median(v)) for m, v in mkt_peers_15m.items() if len(v) >= 3}
    mkt_med_60m = {m: float(np.median(v)) for m, v in mkt_peers_60m.items() if len(v) >= 3}
    mkt_br_15m = {
        m: float(np.mean([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in v]))
        for m, v in mkt_peers_15m.items() if len(v) >= 3
    }
    mkt_br_60m = {
        m: float(np.mean([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in v]))
        for m, v in mkt_peers_60m.items() if len(v) >= 3
    }

    enriched = []
    counts = {"execute_now": 0, "pullback_hit": 0, "wait_pullback": 0, "hold": 0, "alerts": 0}

    for r in watch_rows:
        asset = r["asset"]
        b1m = bars_1m_cache.get(asset) or []
        b1s = bars_1s_cache.get(asset) or []
        q_row = quotes_map.get(asset)

        is_pinned_live = (r.get("side_label") == "WATCH")
        is_auto_core = bool(r.get("_auto_core"))
        mkt_u = str(r["market"]).upper()
        fx_sign_r = -1.0 if (mkt_u == "FOREX" and not asset.upper().startswith("USD")) else 1.0
        conv_v = lro._lookup_causal_conviction(conv_idx_live, asset.upper(), now_board_utc.strftime("%Y-%m-%d"))
        mk5_r = (fx_sign_r * mkt_med_5m[mkt_u]) if mkt_u in mkt_med_5m else None
        mk15_r = (fx_sign_r * mkt_med_15m[mkt_u]) if mkt_u in mkt_med_15m else None
        mk60_r = (fx_sign_r * mkt_med_60m[mkt_u]) if mkt_u in mkt_med_60m else None
        br15_r = (fx_sign_r * mkt_br_15m[mkt_u]) if mkt_u in mkt_br_15m else None
        br60_r = (fx_sign_r * mkt_br_60m[mkt_u]) if mkt_u in mkt_br_60m else None

        if is_pinned_live:
            pre_micro = compute_microstructure(b1m, b1s, q_row, side=1)
            synth = _synthesize_pinned_signal(asset, r["market"], b1m, pre_micro, db_path=db_path)
            best_flow_pair = None
            if is_auto_core and len(b1m) >= 15:
                best_flow_pair = _best_intraday_flow_side(
                    asset,
                    mkt_u,
                    b1m,
                    b1s,
                    q_row,
                    mkt_ret_5m_bp=mk5_r,
                    mkt_ret_15m_bp=mk15_r,
                    mkt_ret_60m_bp=mk60_r,
                    mkt_breadth_15m=br15_r,
                    mkt_breadth_60m=br60_r,
                    conviction_votes=conv_v,
                    target_precision=float(target_precision),
                    now_utc=now_board_utc,
                    bars_1m_cache=bars_1m_cache,
                )
            if best_flow_pair is not None:
                bf_side, bf_prob, bf_micro = best_flow_pair
                synth_lv = _synthesize_intraday_levels(b1m, bf_micro["price"], bf_side)
                r = {
                    **r,
                    "side": bf_side,
                    "side_label": "LONG" if bf_side > 0 else "SHORT",
                    "consensus": "LIVE FLOW",
                    "decision_1h": "EXECUTE NOW",
                    "sig_strength": round(float(bf_prob), 3),
                    "confluence": 2,
                    "entry_low": synth_lv["entry_low"],
                    "entry_high": synth_lv["entry_high"],
                    "stop": synth_lv["stop"],
                    "target": synth_lv["target"],
                }
            elif synth["side"] != 0 and (
                not is_auto_core
                or synth.get("source_tag") != "LIVE FLOW"
                or int(synth.get("confluence") or 0) >= 1
            ):
                r = {
                    **r,
                    "side": synth["side"],
                    "side_label": synth["side_label"],
                    "consensus": synth["source_tag"],
                    "decision_1h": "EXECUTE NOW",
                    "sig_strength": synth["sig_strength"],
                    "confluence": synth["confluence"],
                    "entry_low": synth["entry_low"],
                    "entry_high": synth["entry_high"],
                    "stop": synth["stop"],
                    "target": synth["target"],
                }

        micro = compute_microstructure(b1m, b1s, q_row, side=r["side"] or 1)
        if micro["price"] <= 0:
            micro["price"] = r["price"]

        # Synchronize 60m live execution barriers with Online RL scalp geometry when 1m bars are present
        is_scalp_row = False
        if r.get("side_label") != "WATCH" and micro["price"] > 0 and len(b1m) >= 5:
            elo_60, ehi_60, sl_60, tp_60 = _compute_live_60m_barriers(
                b1m,
                micro["price"],
                int(r["side"] or 1),
                market=r["market"],
                entry_lo=r.get("entry_low"),
                entry_hi=r.get("entry_high"),
            )
            r = {**r, "entry_low": elo_60, "entry_high": ehi_60, "stop": sl_60, "target": tp_60}
            is_scalp_row = (r.get("live_verdict") != "HOLD POSITION")

        live_wait_bp = adapt_snell_subhourly(
            asset=asset,
            market=r["market"],
            side=r["side"] or 1,
            sig_strength=r.get("sig_strength", 0.5),
            micro=micro,
            fallback_wait_bp=r.get("wait_adv_bp", 0.0),
        )

        mkt_pol = lro.policy_for_market(online_policies, r["market"]) if use_online_rl else None
        online_q_bp = (
            lro.score_online_q_residual(
                mkt_pol,
                side=r["side"] or 1,
                price=micro["price"],
                vwap=micro.get("vwap"),
                ofi=micro.get("ofi"),
                wait_adv_bp=live_wait_bp,
            )
            if use_online_rl and mkt_pol is not None
            else 0.0
        )

        ll_info = compute_lead_lag_signal(asset, mkt_u, int(r["side"] or 1), b1m, bars_1m_cache)
        tcn_p_main = live_tcn.score_tcn_bars(b1m, int(r["side"] or 1)) if r.get("side_label") != "WATCH" else None

        if r.get("side_label") == "WATCH":
            verdict, exec_score, reason = "WATCH", 50.0, "Pinned ticker awaiting live directional flow or 1m bars"
        else:
            s_lbl_g = "LONG" if int(r["side"]) > 0 else "SHORT"
            a_guard = (mistake_guards.get("assets") or {}).get(asset) if use_online_rl else None
            s_guard = (mistake_guards.get("sides") or {}).get(f"{mkt_u}:{s_lbl_g}") if use_online_rl else None
            verdict, exec_score, reason = decide_live_execution(
                side=r["side"],
                base_1h_decision=r["decision_1h"],
                live_wait_bp=live_wait_bp,
                micro=micro,
                entry_low=r.get("entry_low"),
                entry_high=r.get("entry_high"),
                stop=r.get("stop"),
                target=r.get("target"),
                online_policy=mkt_pol,
                online_q_bp=online_q_bp,
                max_spread_bp=max_spread_bp,
                confluence=int(r.get("confluence") or 2),
                feed_age_min=_feed_age_minutes(micro.get("ts"), now_utc=now_board_utc),
                market=r["market"],
                asset_guard=a_guard,
                side_guard=s_guard,
                enforce_session_hours=True,
                bar_1m_age_min=_feed_age_minutes(micro.get("bar_1m_ts"), now_utc=now_board_utc) if b1m else None,
                mkt_ret_15m_bp=mk15_r,
                mkt_ret_60m_bp=mk60_r,
                target_precision=float(target_precision),
                now_utc=now_board_utc,
                pure_intraday_flow=(r.get("consensus") == "LIVE FLOW"),
                mkt_ret_5m_bp=mk5_r,
                mkt_breadth_15m=br15_r,
                mkt_breadth_60m=br60_r,
                conviction_votes=conv_v,
                asset=asset,
                is_live_60m_scalp=is_scalp_row,
                lead_lag=ll_info,
                tcn_prob=tcn_p_main,
            )

            # Bidirectional intraday flip check across all markets when primary side is idle
            if (
                verdict == "WAIT PULLBACK"
                and r.get("live_verdict") != "HOLD POSITION"
                and abs(conv_v) <= 5
                and len(b1m) >= 15
            ):
                opp_side = -int(r["side"])
                opp_micro = compute_microstructure(b1m, b1s, q_row, side=opp_side)
                if opp_micro["price"] > 0 and opp_micro.get("vwap"):
                    opp_wait = adapt_snell_subhourly(
                        asset=asset,
                        market=r["market"],
                        side=opp_side,
                        sig_strength=0.55,
                        micro=opp_micro,
                        fallback_wait_bp=0.0,
                    )
                    opp_elo, opp_ehi, opp_sl, opp_tp = _compute_live_60m_barriers(
                        b1m, opp_micro["price"], opp_side, market=r["market"]
                    )
                    opp_s_lbl = "LONG" if opp_side > 0 else "SHORT"
                    opp_s_guard = (mistake_guards.get("sides") or {}).get(f"{mkt_u}:{opp_s_lbl}") if use_online_rl else None
                    opp_q = (
                        lro.score_online_q_residual(
                            mkt_pol,
                            side=opp_side,
                            price=opp_micro["price"],
                            vwap=opp_micro.get("vwap"),
                            ofi=opp_micro.get("ofi"),
                            wait_adv_bp=opp_wait,
                        )
                        if use_online_rl and mkt_pol is not None
                        else 0.0
                    )
                    opp_v, opp_sc, opp_rsn = decide_live_execution(
                        side=opp_side,
                        base_1h_decision="EXECUTE NOW",
                        live_wait_bp=opp_wait,
                        micro=opp_micro,
                        entry_low=opp_elo,
                        entry_high=opp_ehi,
                        stop=opp_sl,
                        target=opp_tp,
                        online_policy=mkt_pol,
                        online_q_bp=opp_q,
                        max_spread_bp=max_spread_bp,
                        confluence=2,
                        feed_age_min=_feed_age_minutes(opp_micro.get("ts"), now_utc=now_board_utc),
                        market=r["market"],
                        asset_guard=a_guard,
                        side_guard=opp_s_guard,
                        enforce_session_hours=True,
                        bar_1m_age_min=_feed_age_minutes(opp_micro.get("bar_1m_ts"), now_utc=now_board_utc) if b1m else None,
                        mkt_ret_15m_bp=mk15_r,
                        mkt_ret_60m_bp=mk60_r,
                        target_precision=float(target_precision),
                        now_utc=now_board_utc,
                        pure_intraday_flow=True,
                        mkt_ret_5m_bp=mk5_r,
                        mkt_breadth_15m=br15_r,
                        mkt_breadth_60m=br60_r,
                        conviction_votes=conv_v,
                        asset=asset,
                        is_live_60m_scalp=True,
                    )
                    if opp_v in ("EXECUTE NOW", "PULLBACK HIT"):
                        r = {
                            **r,
                            "side": opp_side,
                            "side_label": opp_s_lbl,
                            "consensus": "LIVE FLOW",
                            "entry_low": opp_elo,
                            "entry_high": opp_ehi,
                            "stop": opp_sl,
                            "target": opp_tp,
                        }
                        micro = opp_micro
                        live_wait_bp = opp_wait
                        online_q_bp = opp_q
                        verdict, exec_score, reason = opp_v, opp_sc, opp_rsn

        if r["live_verdict"] == "HOLD POSITION" and verdict == "WAIT PULLBACK":
            verdict = "HOLD POSITION"

        q_cur = 1.0 if int(r["side"] or 1) >= 0 else -1.0
        ctx_vec = lro.build_bandit_context_vec(
            path_eff=float(micro.get("path_eff") or 0.5),
            vwap_z=float(micro.get("vwap_z") or 0.0),
            ofi_5m_signed=q_cur * float(micro.get("ofi_5m") or micro.get("ofi") or 0.0),
            lag_gap_signed_bp=q_cur * float(ll_info.get("lag_gap_bp") or 0.0),
            swing_bp=float(micro.get("swing_bp") or 12.0),
        )
        bandit = lro.select_bandit_arm(
            verdict=verdict,
            side=r["side"] if r.get("side_label") != "WATCH" else 0,
            exec_score=exec_score,
            online_q_bp=online_q_bp,
            online_policy=mkt_pol,
            is_pinned_live=is_pinned_live and r.get("side_label") != "WATCH",
            arm_stats=(mistake_guards.get("arms") or {}) if use_online_rl else None,
            market=r["market"],
            context_vec=ctx_vec,
            bandit_posteriors=bandit_posteriors,
            lead_lag_ready=bool(ll_info.get("catchup_ready")),
        )
        # Scale dynamic 60m TP by contextual bandit regime multiplier (choppy mean-rev vs trend runner)
        tp_mult = float(bandit.get("tp_mult") or 1.0)
        if r.get("target") and micro["price"] > 0 and abs(tp_mult - 1.0) >= 0.05 and verdict in ("EXECUTE NOW", "PULLBACK HIT"):
            base_tp_dist = abs(float(r["target"]) - micro["price"])
            r = {**r, "target": _round_live_px(micro["price"] + q_cur * base_tp_dist * tp_mult)}

        if verdict == "EXECUTE NOW":
            counts["execute_now"] += 1
        elif verdict == "PULLBACK HIT":
            counts["pullback_hit"] += 1
        elif verdict in ("TAKE PROFIT NEAR", "STOP BREACHED"):
            counts["alerts"] += 1
        elif verdict == "HOLD POSITION":
            counts["hold"] += 1
        else:
            counts["wait_pullback"] += 1

        px = micro["price"]
        stop_px = r.get("stop") or 0.0
        target_px = r.get("target") or 0.0
        rr = None
        dist_entry_bp = 0.0
        if r.get("entry_low") and r.get("entry_high"):
            mid_e = 0.5 * (r["entry_low"] + r["entry_high"])
            if px > 0:
                dist_entry_bp = round((px / mid_e - 1.0) * 10000.0, 1)
        if px > 0 and stop_px > 0 and target_px > 0:
            risk = abs(px - stop_px)
            rew = abs(target_px - px)
            if risk > 1e-9:
                rr = round(rew / risk, 2)

        enriched.append({
            **r,
            "horizon_min": 60,
            "horizon_tag": "60m",
            "price": px,
            "bid": micro.get("bid"),
            "ask": micro.get("ask"),
            "spread_bp": micro.get("spread_bp", 0.0),
            "vwap": micro.get("vwap"),
            "vwap_z": micro.get("vwap_z", 0.0),
            "ofi": micro.get("ofi", 0.0),
            "ofi_1m": micro.get("ofi_1m", 0.0),
            "ofi_1s": micro.get("ofi_1s"),
            "obi": micro.get("obi"),
            "micro_edge_bp": micro.get("micro_edge_bp", 0.0),
            "vpin": micro.get("vpin", 0.0),
            "ws_live": bool(micro.get("ws_live")),
            "lead_lag_bp": ll_info.get("lag_gap_bp", 0.0),
            "lead_driver": ll_info.get("leader", ""),
            "rsi_14m": micro.get("rsi_14m", 50.0),
            "ret_5m_bp": micro.get("ret_5m_bp", 0.0),
            "ret_15m_bp": micro.get("ret_15m_bp", 0.0),
            "ret_session_bp": micro.get("ret_session_bp", 0.0),
            "wait_adv_bp": live_wait_bp,
            "online_q_bp": online_q_bp,
            "online_status": (mkt_pol or {}).get("status", "ANCHOR"),
            "bandit_arm": bandit["arm"],
            "bandit_action": bandit["action"],
            "bandit_ucb": bandit["ucb_score"],
            "bandit_snell_thr": bandit["snell_thr_bp"],
            "bandit_tp_mult": bandit.get("tp_mult", 1.0),
            "pinned": bool(r.get("pinned")),
            "live_verdict": verdict,
            "exec_score": exec_score,
            "reason": reason,
            "rr": rr,
            "dist_entry_bp": dist_entry_bp,
            "feed_tf": micro.get("feed_tf", "1m"),
            "last_ts": micro.get("ts") or r.get("last_ts") or "",
        })

        # Multi-horizon scalp fallback (30m -> 15m -> 5m): emit AT MOST ONE row per asset.
        # Keep the higher-accuracy 60m row whenever 60m is already actionable; otherwise pick
        # the single highest-scoring actionable sub-horizon and replace the waiting 60m row.
        if (
            multi_horizon
            and not os.getenv("PYTEST_CURRENT_TEST")
            and verdict not in ("EXECUTE NOW", "PULLBACK HIT", "TAKE PROFIT NEAR", "STOP BREACHED", "HOLD POSITION")
            and len(b1m) >= 15
            and r.get("side_label") != "WATCH"
            and px > 0
            and micro.get("vwap")
        ):
            s_cur_h = int(r["side"] or 1)
            side_cands_h = (s_cur_h, -s_cur_h)
            best_sub: dict | None = None
            best_sub_key: tuple[float, int] | None = None
            for h_m in (30, 15, 5):
                for s_h in side_cands_h:
                    mc_h = micro if s_h == s_cur_h else compute_microstructure(b1m, b1s, q_row, side=s_h)
                    if mc_h["price"] <= 0 or not mc_h.get("vwap"):
                        continue
                    elo_h, ehi_h, sl_h, tp_h = _compute_live_scalp_barriers(
                        b1m, mc_h["price"], s_h, market=r["market"], horizon_min=h_m
                    )
                    s_lbl_h = "LONG" if s_h > 0 else "SHORT"
                    a_g_h = (mistake_guards.get("assets") or {}).get(asset) if use_online_rl else None
                    s_g_h = (mistake_guards.get("sides") or {}).get(f"{mkt_u}:{s_lbl_h}") if use_online_rl else None
                    ll_h = ll_info if s_h == s_cur_h else compute_lead_lag_signal(asset, mkt_u, s_h, b1m, bars_1m_cache)
                    tcn_h = tcn_p_main if s_h == s_cur_h else live_tcn.score_tcn_bars(b1m, s_h)
                    v_h, sc_h, rsn_h = decide_live_execution(
                        side=s_h,
                        base_1h_decision="EXECUTE NOW",
                        live_wait_bp=live_wait_bp if s_h == s_cur_h else 0.0,
                        micro=mc_h,
                        entry_low=elo_h,
                        entry_high=ehi_h,
                        stop=sl_h,
                        target=tp_h,
                        online_policy=mkt_pol,
                        online_q_bp=online_q_bp if s_h == s_cur_h else 0.0,
                        max_spread_bp=max_spread_bp,
                        confluence=int(r.get("confluence") or 2),
                        feed_age_min=_feed_age_minutes(mc_h.get("ts"), now_utc=now_board_utc),
                        market=r["market"],
                        asset_guard=a_g_h,
                        side_guard=s_g_h,
                        enforce_session_hours=True,
                        bar_1m_age_min=_feed_age_minutes(mc_h.get("bar_1m_ts"), now_utc=now_board_utc),
                        mkt_ret_15m_bp=mk15_r,
                        mkt_ret_60m_bp=mk60_r,
                        target_precision=float(target_precision),
                        now_utc=now_board_utc,
                        pure_intraday_flow=True,
                        mkt_ret_5m_bp=mk5_r,
                        mkt_breadth_15m=br15_r,
                        mkt_breadth_60m=br60_r,
                        conviction_votes=conv_v,
                        asset=asset,
                        is_live_60m_scalp=True,
                        lead_lag=ll_h,
                        tcn_prob=tcn_h,
                        horizon_min=h_m,
                    )
                    if v_h in ("EXECUTE NOW", "PULLBACK HIT"):
                        cand_key = (round(float(sc_h), 1), h_m)
                        if best_sub_key is None or cand_key > best_sub_key:
                            best_sub_key = cand_key
                            rr_h = None
                            risk_h = abs(mc_h["price"] - sl_h)
                            rew_h = abs(tp_h - mc_h["price"])
                            if risk_h > 1e-9:
                                rr_h = round(rew_h / risk_h, 2)
                            best_sub = {
                                **r,
                                "side": s_h,
                                "side_label": s_lbl_h,
                                "consensus": f"SCALP {h_m}m",
                                "horizon_min": h_m,
                                "horizon_tag": f"{h_m}m",
                                "entry_low": elo_h,
                                "entry_high": ehi_h,
                                "stop": sl_h,
                                "target": tp_h,
                                "price": mc_h["price"],
                                "bid": mc_h.get("bid"),
                                "ask": mc_h.get("ask"),
                                "spread_bp": mc_h.get("spread_bp", 0.0),
                                "vwap": mc_h.get("vwap"),
                                "vwap_z": mc_h.get("vwap_z", 0.0),
                                "ofi": mc_h.get("ofi", 0.0),
                                "ofi_1m": mc_h.get("ofi_1m", 0.0),
                                "ofi_1s": mc_h.get("ofi_1s"),
                                "obi": mc_h.get("obi"),
                                "micro_edge_bp": mc_h.get("micro_edge_bp", 0.0),
                                "vpin": mc_h.get("vpin", 0.0),
                                "ws_live": bool(mc_h.get("ws_live")),
                                "lead_lag_bp": ll_h.get("lag_gap_bp", 0.0),
                                "lead_driver": ll_h.get("leader", ""),
                                "rsi_14m": mc_h.get("rsi_14m", 50.0),
                                "ret_5m_bp": mc_h.get("ret_5m_bp", 0.0),
                                "ret_15m_bp": mc_h.get("ret_15m_bp", 0.0),
                                "ret_session_bp": mc_h.get("ret_session_bp", 0.0),
                                "wait_adv_bp": live_wait_bp if s_h == s_cur_h else 0.0,
                                "online_q_bp": online_q_bp if s_h == s_cur_h else 0.0,
                                "online_status": (mkt_pol or {}).get("status", "ANCHOR"),
                                "bandit_arm": f"SCALP_{h_m}M",
                                "bandit_action": f"{'BUY' if s_h > 0 else 'SELL'}_{h_m}M",
                                "bandit_ucb": round(sc_h, 1),
                                "bandit_snell_thr": bandit["snell_thr_bp"],
                                "bandit_tp_mult": 1.0,
                                "pinned": bool(r.get("pinned")),
                                "live_verdict": v_h,
                                "exec_score": sc_h,
                                "reason": rsn_h,
                                "rr": rr_h,
                                "dist_entry_bp": dist_entry_bp,
                                "feed_tf": mc_h.get("feed_tf", "1m"),
                                "last_ts": mc_h.get("ts") or r.get("last_ts") or "",
                            }
            if best_sub is not None:
                if counts["wait_pullback"] > 0:
                    counts["wait_pullback"] -= 1
                if best_sub["live_verdict"] == "EXECUTE NOW":
                    counts["execute_now"] += 1
                else:
                    counts["pullback_hit"] += 1
                enriched[-1] = best_sub

    # Sort: PULLBACK HIT & EXECUTE NOW at the very top by exec_score!
    v_order = {
        "PULLBACK HIT": 0,
        "EXECUTE NOW": 1,
        "TAKE PROFIT NEAR": 2,
        "STOP BREACHED": 3,
        "WAIT PULLBACK": 4,
        "WAIT SPREAD": 5,
        "HOLD POSITION": 6,
        "WATCH": 7,
    }
    enriched.sort(key=lambda x: (0 if x.get("pinned") else 1, v_order.get(x["live_verdict"], 9), -x["exec_score"], x["asset"]))

    if refresh_feeds and enriched:
        try:
            record_live_signals(enriched, intraday_db=target_intra)
        except Exception:
            pass
        try:
            lro.record_bandit_decisions([x for x in enriched if int(x.get("horizon_min") or 60) == 60], intraday_db=target_intra)
        except Exception:
            pass

    display_rows = enriched[:limit] if not os.getenv("PYTEST_CURRENT_TEST") else enriched
    open_exits = evaluate_live_open_positions(
        intraday_db=target_intra,
        bars_1m_cache=bars_1m_cache,
        quotes_map=quotes_map,
    )
    board = {
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market or "ALL",
        "counts": counts,
        "feed_stats": feed_stats,
        "perf": live_performance_summary(intraday_db=target_intra),
        "online_rl": online_policies,
        "mistake_guards": mistake_guards,
        "bandit_posteriors": bandit_posteriors,
        "open_exits": open_exits,
        "ws_status": live_ws_stream.ws_status(),
        "learning_log": lro.latest_learning_log(limit=12, intraday_db=target_intra),
        "journal": lro.latest_live_signals_journal(limit=60, intraday_db=target_intra),
        "bandit_journal": lro.latest_bandit_journal(limit=80, intraday_db=target_intra),
        "rows": display_rows,
    }
    with _CACHE_LOCK:
        _LIVE_BOARD_CACHE["ts"] = time.time()
        _LIVE_BOARD_CACHE["market"] = cache_key
        _LIVE_BOARD_CACHE["board"] = board
    if not market and not pinned_clean and limit <= 260:
        _save_live_board_disk(board, db_path=db_path)
    return board


LIVE_TG_VERDICTS = frozenset({"EXECUTE NOW", "PULLBACK HIT", "TAKE PROFIT NEAR", "STOP BREACHED"})
_LIVE_TG_SENT_TS: dict[tuple[str, int, str], float] = {}
_LIVE_TG_LOCK = threading.Lock()


def _fmt_px_tg(val: float | None) -> str:
    if val is None or val <= 0:
        return "-"
    a = abs(float(val))
    if a >= 1000:
        return f"{val:.1f}"
    if a >= 10:
        return f"{val:.2f}"
    if a >= 1:
        return f"{val:.3f}"
    return f"{val:.5f}"


def format_live_signals_telegram(
    rows: list[dict],
    market: str = "ALL",
    updated_at: str | None = None,
    max_items: int = 15,
) -> str:
    """Format actionable Live RL signals into a clean Telegram plain-text alert."""
    actionable = [r for r in (rows or []) if r.get("live_verdict") in LIVE_TG_VERDICTS]
    ts = updated_at or datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    mkt = (market or "ALL").upper()
    if not actionable:
        return f"ATRATUS LIVE ({mkt}) | {ts} UTC\nNo active EXECUTE NOW / PULLBACK HIT / TP-SL signals right now."

    v_tag = {
        "EXECUTE NOW": "[EXEC]",
        "PULLBACK HIT": "[PULLBACK]",
        "TAKE PROFIT NEAR": "[TP NEAR]",
        "STOP BREACHED": "[STOP]",
    }
    lines = [f"ATRATUS LIVE SIGNALS ({mkt}) | {ts} UTC", ""]
    for r in actionable[:max_items]:
        verdict = str(r.get("live_verdict") or "")
        tag = v_tag.get(verdict, "[LIVE]")
        score = round(float(r.get("exec_score") or 0.0))
        px = _fmt_px_tg(r.get("price"))
        elo = _fmt_px_tg(r.get("entry_low"))
        ehi = _fmt_px_tg(r.get("entry_high"))
        sl = _fmt_px_tg(r.get("stop"))
        tp = _fmt_px_tg(r.get("target"))
        rr = f" ({float(r['rr']):.1f}R)" if r.get("rr") else ""
        ofi = float(r.get("ofi") or 0.0)
        bandit = str(r.get("bandit_action") or r.get("bandit_arm") or "-")
        lines.append(
            f"{tag} {r.get('asset')} [{r.get('market')}] {r.get('side_label')} - {verdict} (Score {score})"
        )
        lines.append(
            f"   Px: {px} | Entry: {elo}-{ehi} | SL: {sl} | TP: {tp}{rr}"
        )
        lines.append(
            f"   OFI: {ofi:+.2f} | Bandit: {bandit} | {r.get('reason') or ''}"
        )
    if len(actionable) > max_items:
        lines.append(f"... +{len(actionable) - max_items} more active signals")
    return "\n".join(lines)


def send_live_signals_telegram(
    rows: list[dict],
    market: str = "ALL",
    updated_at: str | None = None,
    min_score: float = 60.0,
    cooldown_s: float = 1800.0,
    force: bool = False,
    use_proxy: bool | None = None,
) -> dict:
    """Send actionable Live RL signals to Telegram with per-(asset, side, verdict) cooldown."""
    from config import SOCKS5_PROXY, TELEGRAM_TOKEN, TELEGRAM_USER_ID

    token = os.getenv("TELEGRAM_TOKEN") or TELEGRAM_TOKEN
    chat_id = os.getenv("TELEGRAM_USER_ID") or TELEGRAM_USER_ID
    if not token or not chat_id:
        return {
            "ok": False,
            "sent": 0,
            "skipped": 0,
            "assets": [],
            "error": "TELEGRAM_TOKEN / TELEGRAM_USER_ID not configured in .env",
        }

    now_t = time.time()
    to_send: list[dict] = []
    skipped = 0
    with _LIVE_TG_LOCK:
        for r in (rows or []):
            verdict = str(r.get("live_verdict") or "")
            if verdict not in LIVE_TG_VERDICTS:
                continue
            score = float(r.get("exec_score") or 0.0)
            if verdict in ("EXECUTE NOW", "PULLBACK HIT") and score < float(min_score):
                skipped += 1
                continue
            key = (str(r.get("asset") or ""), int(r.get("side") or 0), verdict)
            last_t = _LIVE_TG_SENT_TS.get(key, 0.0)
            if not force and (now_t - last_t) < float(cooldown_s):
                skipped += 1
                continue
            to_send.append(r)

    if not to_send:
        return {
            "ok": True,
            "sent": 0,
            "skipped": skipped,
            "assets": [],
            "error": None,
        }

    text = format_live_signals_telegram(to_send, market=market, updated_at=updated_at)
    try:
        from telebot import TeleBot, apihelper

        if use_proxy is None:
            try:
                import alert_bot as _ab

                use_proxy = _ab.detect_telegram_proxy()
            except Exception:
                use_proxy = False
        apihelper.proxy = {"https": SOCKS5_PROXY} if use_proxy else None
        bot = TeleBot(token)
        for chunk in [text[i:i + 4000] for i in range(0, len(text), 4000)]:
            bot.send_message(chat_id, chunk)
    except Exception as exc:
        return {
            "ok": False,
            "sent": 0,
            "skipped": skipped,
            "assets": [],
            "error": str(exc),
        }

    with _LIVE_TG_LOCK:
        for r in to_send:
            key = (str(r.get("asset") or ""), int(r.get("side") or 0), str(r.get("live_verdict") or ""))
            _LIVE_TG_SENT_TS[key] = now_t

    return {
        "ok": True,
        "sent": len(to_send),
        "skipped": skipped,
        "assets": [str(r.get("asset")) for r in to_send],
        "error": None,
    }


def asset_live_chart_payload(
    asset: str,
    timeframe: str = "1m",
    refresh: bool = True,
    db_path: str | None = None,
    intraday_db: str | None = None,
    http=None,
    bars_limit: int = 180,
) -> dict:
    """Return `1m` or `1s` OHLCV + running `VWAP` + `Sniper80` levels for the Live Monitor chart."""
    from core import dashboard

    asset = asset.upper()
    blim = max(30, min(500, int(bars_limit)))
    if refresh:
        try:
            b1m, b1s, q = li.fetch_live_asset(
                asset,
                include_1s=(timeframe == "1s" or li.classify_feed(asset)[0] in ("binance", "moex")),
                limit_1m=blim,
                limit_1s=blim,
                http=http,
            )
            li.store_live_batch(
                bars_1m_by_asset={asset: b1m} if b1m else None,
                bars_1s_by_asset={asset: b1s} if b1s else None,
                quotes=[q] if q else None,
                db_path=intraday_db,
            )
        except Exception:
            pass

    target_intra = _resolve_intraday_db(db_path, intraday_db)
    bars = li.load_bars(asset, timeframe=timeframe, limit=blim, db_path=target_intra)
    actual_tf = timeframe
    if not bars and timeframe == "1s":
        bars = li.load_bars(asset, timeframe="1m", limit=blim, db_path=target_intra)
        actual_tf = "1m"

    # Compute running session VWAP, ±1σ VWAP bands, and EMA-20 curve for ECharts overlay
    vwap_line = []
    vwap_upper = []
    vwap_lower = []
    ema20_line = []
    cum_pv = 0.0
    cum_p2v = 0.0
    cum_v = 0.0
    cur_day = ""
    ema_val = None
    alpha20 = 2.0 / (20.0 + 1.0)
    for b in bars:
        day = b["ts"][:10]
        if day != cur_day:
            cur_day = day
            cum_pv = 0.0
            cum_p2v = 0.0
            cum_v = 0.0
        tp = (b["high"] + b["low"] + b["close"]) / 3.0
        v = max(0.0, float(b.get("volume") or 0.0))
        if v > 0:
            cum_pv += tp * v
            cum_p2v += (tp * tp) * v
            cum_v += v
            vw = cum_pv / cum_v
            var = max(0.0, (cum_p2v / cum_v) - (vw * vw))
            sd = math.sqrt(var)
        else:
            vw = tp
            sd = 0.0
        vwap_line.append(round(vw, 6))
        vwap_upper.append(round(vw + sd, 6))
        vwap_lower.append(round(vw - sd, 6))
        c_px = float(b["close"])
        ema_val = c_px if ema_val is None else (alpha20 * c_px + (1.0 - alpha20) * ema_val)
        ema20_line.append(round(ema_val, 6))

    try:
        lv = (dashboard.levels_by_asset(db_path=db_path or li.MARKET_DB) or {}).get(asset) or {}
    except Exception:
        lv = {}

    src, sym, mkt = li.classify_feed(asset)
    q_map = li.load_live_quotes(db_path=target_intra)
    bars_1m = li.load_bars(asset, timeframe="1m", limit=180, db_path=target_intra)
    bars_1s = li.load_bars(asset, timeframe="1s", limit=120, db_path=target_intra)
    side_init = 1 if str(lv.get("side") or "BUY") == "BUY" else -1
    micro = compute_microstructure(bars_1m, bars_1s, q_map.get(asset), side=side_init)

    # Synthesize intraday ATR levels if daily levels are missing
    if not lv.get("entry_low") or not lv.get("stop") or not lv.get("target"):
        synth = _synthesize_pinned_signal(asset, mkt, bars_1m, micro, db_path=db_path)
        if synth["side"] != 0:
            lv = {
                "side": "BUY" if synth["side"] > 0 else "SELL",
                "entry_low": synth["entry_low"],
                "entry_high": synth["entry_high"],
                "stop": synth["stop"],
                "target": synth["target"],
            }

    # Fetch persisted Bandit decisions & logged Live Signals for chart markers
    from core import live_rl_online as lro

    bandit_events = lro.asset_bandit_history(asset, limit=120, intraday_db=target_intra)
    signal_events = []
    if os.path.exists(target_intra):
        with closing(li.connect_intraday(target_intra, ro=True)) as con:
            try:
                if con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_signals_log'"
                ).fetchone():
                    s_rows = con.execute(
                        "SELECT recorded_at, side, verdict, exec_score, entry_price, ret_15m_bp, hit_15m, ret_60m_bp, hit_60m "
                        "FROM live_signals_log WHERE asset = ? ORDER BY id DESC LIMIT 40",
                        (asset,),
                    ).fetchall()
                    for sr in reversed(s_rows):
                        h_eff = sr[8] if sr[8] is not None else sr[6]
                        signal_events.append({
                            "ts": sr[0],
                            "side": int(sr[1] or 1),
                            "verdict": sr[2],
                            "exec_score": round(float(sr[3] or 0.0), 1),
                            "price": float(sr[4] or 0.0),
                            "ret_15m_bp": round(float(sr[5]), 1) if sr[5] is not None else None,
                            "ret_60m_bp": round(float(sr[7]), 1) if sr[7] is not None else None,
                            "outcome": "HIT" if h_eff == 1 else ("MISS" if h_eff == 0 else "LIVE"),
                        })
            except sqlite3.Error:
                pass

    return {
        "asset": asset,
        "symbol": sym,
        "market": mkt,
        "source": src,
        "timeframe": actual_tf,
        "bars": bars,
        "vwap": vwap_line,
        "vwap_upper": vwap_upper,
        "vwap_lower": vwap_lower,
        "ema20": ema20_line,
        "micro": micro,
        "bandit_events": bandit_events,
        "signal_events": signal_events,
        "levels": {
            "side": lv.get("side"),
            "entry_low": lv.get("entry_low"),
            "entry_high": lv.get("entry_high"),
            "stop": lv.get("stop"),
            "target": lv.get("target"),
        },
    }
