"""Options pricing, IV surface, dealer GEX, and multi-leg strategy engine (`core/options_engine.py`).

Pure NumPy/math implementation supporting:
- Analytical **Black-Scholes-Merton** (equities/crypto) and **Black-76** (futures)
  pricing, Greeks (`delta`, `gamma`, `theta_day`, `vega_pct`, `prob_itm`), and hybrid
  Newton-Raphson / bisection implied volatility solver;
- Live option chain ingestion from:
  - **Deribit** (`BTC`, `ETH`, `SOL`)
  - **Yahoo Finance US Options** (with cached cookie + crumb session)
  - **MOEX FORTS Options `ROPD`** (`Si`, `RI`, `BR`, `SBER`, `GAZP`, `LKOH`, `YDEX`);
- Volatility & positioning diagnostics: `ATM IV`, `HV20/HV60`, `VRP`, `IV/HV`,
  `25d Skew`, `PCR (OI)`, `Max Pain`, `Call/Put Walls`, `Net Dealer GEX`, `Gamma Flip`;
- Signal-driven **multi-leg option strategy constructor** (`Bull/Bear Debit Vertical`,
  `Credit Vertical`, `Long Call/Put`, `Iron Condor`, `Long Straddle`).
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from contextlib import closing
from datetime import UTC, datetime

import numpy as np

import live_intraday as li
import net

DERIBIT_OPT_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={cur}&kind=option"
MOEX_OPT_BOARD_URL = (
    "https://iss.moex.com/iss/engines/futures/markets/options/boards/ROPD/securities.json"
    "?iss.meta=off&iss.only=securities,marketdata&assets={code}"
)
YAHOO_OPT_URL = "https://query2.finance.yahoo.com/v7/finance/options/{sym}"
YAHOO_CRUMB_URL = "https://query2.finance.yahoo.com/v1/test/getcrumb"

DERIBIT_CURRENCIES = frozenset({"BTC", "ETH", "SOL"})
MOEX_OPT_CODES: dict[str, str] = {
    "SI": "Si",
    "RI": "RI",
    "BR": "BR",
    "CR": "CR",
    "GD": "GD",
    "SV": "SV",
    "SBER": "SBER",
    "SBER_OPT": "SBER",
    "GAZP": "GAZP",
    "GAZP_OPT": "GAZP",
    "LKOH": "LKOH",
    "LKOH_OPT": "LKOH",
    "YDEX": "YDEX",
}
MOEX_OPT_TO_SPOT: dict[str, str] = {
    "Si": "USDRUB",
    "RI": "IMOEX",
    "BR": "BRENT",
    "CR": "CNYRUBF",
    "GD": "GOLD",
    "SV": "SILVER",
    "SBER": "SBER",
    "GAZP": "GAZP",
    "LKOH": "LKOH",
    "YDEX": "YNDX",
}

_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

_LOCK = threading.Lock()
_CHAIN_CACHE: dict[tuple[str, str, int], tuple[float, dict]] = {}
_YF_AUTH: dict[str, object] = {"session": None, "crumb": "", "ts": 0.0}

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _to_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def bsm_price_and_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    kind: str = "call",
    q: float = 0.0,
    is_futures: bool = False,
) -> dict[str, float]:
    """Analytical BSM (spot/equity/crypto) or Black-76 (`is_futures=True`) price and Greeks."""
    is_call = str(kind or "call").lower().startswith("c")
    s_v = max(1e-9, float(S))
    k_v = max(1e-9, float(K))
    t_v = max(1e-6, float(T))
    sig = float(np.clip(sigma, 0.005, 5.0))
    df_r = math.exp(-r * t_v)
    df_q = df_r if is_futures else math.exp(-q * t_v)
    rt = sig * math.sqrt(t_v)

    d1 = (math.log(s_v / k_v) + (0.0 if is_futures else (r - q)) * t_v + 0.5 * sig * sig * t_v) / rt
    d2 = d1 - rt
    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    nmd1 = 1.0 - nd1
    nmd2 = 1.0 - nd2
    pdf1 = _norm_pdf(d1)

    if is_call:
        price = s_v * df_q * nd1 - k_v * df_r * nd2
        delta = df_q * nd1
        prob_itm = nd2
        theta_yr = (
            -(s_v * df_q * pdf1 * sig) / (2.0 * math.sqrt(t_v))
            - r * k_v * df_r * nd2
            + (r if is_futures else q) * s_v * df_q * nd1
        )
    else:
        price = k_v * df_r * nmd2 - s_v * df_q * nmd1
        delta = -df_q * nmd1
        prob_itm = nmd2
        theta_yr = (
            -(s_v * df_q * pdf1 * sig) / (2.0 * math.sqrt(t_v))
            + r * k_v * df_r * nmd2
            - (r if is_futures else q) * s_v * df_q * nmd1
        )

    gamma = (df_q * pdf1) / max(s_v * rt, 1e-12)
    vega_1 = s_v * df_q * pdf1 * math.sqrt(t_v)
    return {
        "price": max(0.0, price),
        "delta": delta,
        "gamma": gamma,
        "theta_day": theta_yr / 365.0,
        "vega_pct": vega_1 / 100.0,
        "prob_itm": prob_itm,
    }


def solve_implied_vol(
    mkt_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.045,
    kind: str = "call",
    q: float = 0.0,
    is_futures: bool = False,
) -> float:
    """Solve Black-Scholes / Black-76 implied volatility via hybrid Newton-Raphson + bisection."""
    px = float(mkt_price or 0.0)
    if px <= 0.0 or S <= 0.0 or K <= 0.0 or T <= 1e-6:
        return 0.0
    is_call = str(kind or "call").lower().startswith("c")
    df_r = math.exp(-r * T)
    df_q = df_r if is_futures else math.exp(-q * T)
    intrinsic = max(0.0, (S * df_q - K * df_r) if is_call else (K * df_r - S * df_q))
    if px <= intrinsic + 1e-9:
        return 0.0

    lo, hi = 0.005, 5.00
    sig = 0.35
    for _ in range(36):
        g = bsm_price_and_greeks(S, K, T, r, sig, kind=kind, q=q, is_futures=is_futures)
        diff = g["price"] - px
        if abs(diff) < max(1e-6, px * 1e-4):
            return round(sig, 5)
        if diff > 0.0:
            hi = min(hi, sig)
        else:
            lo = max(lo, sig)
        vega = g["vega_pct"] * 100.0
        if vega > 1e-8:
            cand = sig - diff / vega
            if lo < cand < hi:
                sig = cand
                continue
        sig = 0.5 * (lo + hi)
    return round(0.5 * (lo + hi), 5)


def _parse_deribit_expiry(inst_name: str) -> tuple[str, float, str, float] | None:
    """Parse `BTC-29JAN27-50000-C` -> `(expiry_iso, strike, 'call'|'put', dte)`."""
    parts = str(inst_name or "").split("-")
    if len(parts) < 4:
        return None
    d_str = parts[1].upper()
    kind_ch = parts[3].upper()
    if kind_ch not in ("C", "P"):
        return None
    try:
        strike = float(parts[2])
        if len(d_str) == 7:
            day = int(d_str[:2])
            mon = _MONTH_MAP[d_str[2:5]]
            yr = 2000 + int(d_str[5:7])
        elif len(d_str) == 6:
            day = int(d_str[:1])
            mon = _MONTH_MAP[d_str[1:4]]
            yr = 2000 + int(d_str[4:6])
        else:
            return None
        exp_dt = datetime(yr, mon, day, 8, 0, tzinfo=UTC)
        dte = max(0.0, (exp_dt - datetime.now(UTC)).total_seconds() / 86400.0)
        return exp_dt.strftime("%Y-%m-%d"), strike, ("call" if kind_ch == "C" else "put"), dte
    except Exception:
        return None


def fetch_deribit_option_chain(currency: str, dte_target: int = 21) -> dict:
    cur = str(currency or "BTC").upper()
    r = net.http_get(DERIBIT_OPT_URL.format(cur=cur), timeout=(6, 15))
    if getattr(r, "status_code", 0) != 200:
        return {"error": f"Deribit HTTP {getattr(r, 'status_code', 0)}"}
    items = (r.json() or {}).get("result") or []
    by_exp: dict[str, list[dict]] = {}
    exp_dte: dict[str, float] = {}
    spots = []
    for it in items:
        parsed = _parse_deribit_expiry(it.get("instrument_name"))
        if not parsed:
            continue
        exp_iso, strike, kind, dte = parsed
        if dte < 1.0:
            continue
        und_px = _to_float(it.get("underlying_price"))
        if und_px <= 0.0:
            continue
        spots.append(und_px)
        bid_c = _to_float(it.get("bid_price"))
        ask_c = _to_float(it.get("ask_price"))
        mark_c = _to_float(it.get("mark_price"))
        mid_c = 0.5 * (bid_c + ask_c) if (bid_c > 0.0 and ask_c >= bid_c) else (mark_c or ask_c or bid_c)
        iv_pct = _to_float(it.get("mark_iv"))
        if iv_pct <= 0.0 and mid_c > 0.0:
            iv_pct = solve_implied_vol(mid_c * und_px, und_px, strike, dte / 365.0, 0.04, kind=kind) * 100.0
        by_exp.setdefault(exp_iso, []).append({
            "symbol": it.get("instrument_name"),
            "strike": strike,
            "kind": kind,
            "bid": round(bid_c * und_px, 2) if bid_c > 0.0 else 0.0,
            "ask": round(ask_c * und_px, 2) if ask_c > 0.0 else 0.0,
            "mid": round(mid_c * und_px, 2),
            "iv_pct": round(iv_pct, 2),
            "oi": round(_to_float(it.get("open_interest")), 2),
            "volume": round(_to_float(it.get("volume")), 2),
            "spot_ref": und_px,
        })
        exp_dte[exp_iso] = dte

    if not by_exp:
        return {"error": f"No active Deribit options for {cur}"}
    all_exps = sorted(exp_dte.keys())
    valid_exps = [e for e in all_exps if exp_dte[e] >= 2.0 and len(by_exp[e]) >= 8] or all_exps
    chosen = min(valid_exps, key=lambda e: abs(exp_dte[e] - float(dte_target)))
    dte_v = max(0.5, exp_dte[chosen])
    spot = float(np.median([x["spot_ref"] for x in by_exp[chosen]]))
    return {
        "venue": "DERIBIT",
        "underlying": cur,
        "currency": "USD",
        "contract_mult": 1.0,
        "rate": 0.04,
        "is_futures": False,
        "spot": round(spot, 2),
        "expiry": chosen,
        "dte": round(dte_v, 1),
        "expiries": all_exps[:10],
        "contracts": by_exp[chosen],
    }


def _get_yahoo_crumb_session():
    import requests
    import urllib3

    now_s = time.time()
    with _LOCK:
        sess = _YF_AUTH.get("session")
        crumb = str(_YF_AUTH.get("crumb") or "")
        ts = float(_YF_AUTH.get("ts") or 0.0)
        if sess is not None and crumb and (now_s - ts) < 1800.0:
            return sess, crumb

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    proxies = net.proxies_for("auto")
    if proxies:
        sess.proxies.update(proxies)
    verify = net.ssl_verify()
    sess.get("https://fc.yahoo.com", timeout=6, verify=verify)
    cr = sess.get(YAHOO_CRUMB_URL, timeout=6, verify=verify)
    crumb = cr.text.strip() if getattr(cr, "status_code", 0) == 200 else ""
    if crumb:
        with _LOCK:
            _YF_AUTH["session"] = sess
            _YF_AUTH["crumb"] = crumb
            _YF_AUTH["ts"] = now_s
    return sess, crumb


def fetch_yahoo_option_chain(symbol: str, dte_target: int = 21) -> dict:
    sym = str(symbol or "SPY").upper()
    sess, crumb = _get_yahoo_crumb_session()
    if not crumb:
        return {"error": "Yahoo options crumb unavailable"}
    verify = net.ssl_verify()
    r0 = sess.get(YAHOO_OPT_URL.format(sym=sym), params={"crumb": crumb}, timeout=10, verify=verify)
    if getattr(r0, "status_code", 0) != 200:
        return {"error": f"Yahoo options HTTP {getattr(r0, 'status_code', 0)}"}
    res0 = ((r0.json() or {}).get("optionChain") or {}).get("result") or []
    if not res0:
        return {"error": f"No Yahoo options for {sym}"}
    exp_ts_list = res0[0].get("expirationDates") or []
    now_ts = time.time()
    exp_pairs = [(int(e), (int(e) - now_ts) / 86400.0) for e in exp_ts_list if (int(e) - now_ts) / 86400.0 >= 1.5]
    if not exp_pairs:
        return {"error": f"No active Yahoo expirations for {sym}"}
    chosen_ts, dte_v = min(exp_pairs, key=lambda p: abs(p[1] - float(dte_target)))

    r1 = sess.get(
        YAHOO_OPT_URL.format(sym=sym),
        params={"crumb": crumb, "date": chosen_ts},
        timeout=10,
        verify=verify,
    )
    res1 = ((r1.json() or {}).get("optionChain") or {}).get("result") or res0
    quote = res1[0].get("quote") or {}
    spot = _to_float(quote.get("regularMarketPrice")) or _to_float(quote.get("postMarketPrice"))
    if spot <= 0.0:
        return {"error": f"Missing spot price for {sym}"}
    opt_block = (res1[0].get("options") or [{}])[0]
    contracts: list[dict] = []
    for kind, key in (("call", "calls"), ("put", "puts")):
        for c in (opt_block.get(key) or []):
            strike = _to_float(c.get("strike"))
            if strike <= 0.0:
                continue
            bid = _to_float(c.get("bid"))
            ask = _to_float(c.get("ask"))
            last = _to_float(c.get("lastPrice"))
            mid = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else (last or ask or bid)
            iv_pct = _to_float(c.get("impliedVolatility")) * 100.0
            if iv_pct <= 0.5 and mid > 0.0:
                iv_pct = solve_implied_vol(mid, spot, strike, dte_v / 365.0, 0.043, kind=kind) * 100.0
            contracts.append({
                "symbol": c.get("contractSymbol"),
                "strike": strike,
                "kind": kind,
                "bid": round(bid, 2),
                "ask": round(ask, 2),
                "mid": round(mid, 2),
                "iv_pct": round(iv_pct, 2),
                "oi": int(_to_float(c.get("openInterest"))),
                "volume": int(_to_float(c.get("volume"))),
                "spot_ref": spot,
            })

    exp_iso = datetime.fromtimestamp(chosen_ts, tz=UTC).strftime("%Y-%m-%d")
    all_exps = [datetime.fromtimestamp(int(e), tz=UTC).strftime("%Y-%m-%d") for e in exp_ts_list[:10]]
    return {
        "venue": "YAHOO_US",
        "underlying": sym,
        "currency": "USD",
        "contract_mult": 100.0,
        "rate": 0.043,
        "is_futures": False,
        "spot": round(spot, 2),
        "expiry": exp_iso,
        "dte": round(max(1.0, dte_v), 1),
        "expiries": all_exps,
        "contracts": contracts,
    }


def fetch_moex_option_chain(asset_code: str, dte_target: int = 21) -> dict:
    code = MOEX_OPT_CODES.get(str(asset_code or "Si").upper(), str(asset_code or "Si"))
    r = net.http_get(MOEX_OPT_BOARD_URL.format(code=code), timeout=(6, 15))
    if getattr(r, "status_code", 0) != 200:
        return {"error": f"MOEX ROPD HTTP {getattr(r, 'status_code', 0)}"}
    js = r.json() or {}
    secs_blk = js.get("securities") or {}
    md_blk = js.get("marketdata") or {}
    s_cols = secs_blk.get("columns") or []
    m_cols = md_blk.get("columns") or []
    if "SECID" not in s_cols:
        return {"error": f"No MOEX ROPD options for {code}"}
    s_idx = {c: i for i, c in enumerate(s_cols)}
    m_idx = {c: i for i, c in enumerate(m_cols)}
    md_map = {
        str(row[m_idx["SECID"]]): row
        for row in (md_blk.get("data") or [])
        if "SECID" in m_idx and len(row) > m_idx["SECID"]
    }
    now_dt = datetime.now(UTC)
    today_s = now_dt.strftime("%Y-%m-%d")
    by_exp: dict[str, list[dict]] = {}
    exp_dte: dict[str, float] = {}
    exp_spot: dict[str, list[float]] = {}

    for row in (secs_blk.get("data") or []):
        secid = str(row[s_idx["SECID"]])
        ltd = str(row[s_idx["LASTTRADEDATE"]] or "")[:10] if "LASTTRADEDATE" in s_idx else ""
        if not ltd or ltd < today_s:
            continue
        strike = _to_float(row[s_idx["STRIKE"]]) if "STRIKE" in s_idx else 0.0
        und_px = _to_float(row[s_idx["UNDERLYINGSETTLEPRICE"]]) if "UNDERLYINGSETTLEPRICE" in s_idx else 0.0
        ot = str(row[s_idx["OPTIONTYPE"]] or "").upper() if "OPTIONTYPE" in s_idx else ""
        if strike <= 0.0 or und_px <= 0.0 or ot not in ("C", "P"):
            continue
        md_r = md_map.get(secid)
        bid = _to_float(md_r[m_idx["BID"]]) if (md_r is not None and "BID" in m_idx) else 0.0
        ask = _to_float(md_r[m_idx["OFFER"]]) if (md_r is not None and "OFFER" in m_idx) else 0.0
        last = _to_float(md_r[m_idx["LAST"]]) if (md_r is not None and "LAST" in m_idx) else 0.0
        settle = _to_float(md_r[m_idx["SETTLEPRICE"]]) if (md_r is not None and "SETTLEPRICE" in m_idx) else 0.0
        prev_settle = _to_float(row[s_idx["PREVSETTLEPRICE"]]) if "PREVSETTLEPRICE" in s_idx else 0.0
        mid = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else (settle or last or prev_settle or ask or bid)
        oi = int(_to_float(md_r[m_idx["OPENPOSITION"]]) if (md_r is not None and "OPENPOSITION" in m_idx) else 0)
        vol = int(_to_float(md_r[m_idx["VOLTODAY"]]) if (md_r is not None and "VOLTODAY" in m_idx) else 0)
        try:
            exp_dt = datetime.strptime(ltd, "%Y-%m-%d").replace(tzinfo=UTC)
            dte = max(1.0, (exp_dt - now_dt).total_seconds() / 86400.0)
        except ValueError:
            continue
        kind = "call" if ot == "C" else "put"
        iv = solve_implied_vol(mid, und_px, strike, dte / 365.0, r=0.18, kind=kind, is_futures=True) * 100.0 if mid > 0.0 else 0.0
        by_exp.setdefault(ltd, []).append({
            "symbol": secid,
            "strike": strike,
            "kind": kind,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "mid": round(mid, 2),
            "iv_pct": round(iv, 2),
            "oi": oi,
            "volume": vol,
            "spot_ref": und_px,
        })
        exp_dte[ltd] = dte
        exp_spot.setdefault(ltd, []).append(und_px)

    if not by_exp:
        return {"error": f"No active MOEX options for {code}"}
    all_exps = sorted(exp_dte.keys())
    # Prefer expiries with meaningful OI & strike count near dte_target
    ranked = sorted(
        all_exps,
        key=lambda e: (
            0 if sum(x["oi"] for x in by_exp[e]) >= 100 else 1,
            abs(exp_dte[e] - float(dte_target)),
        ),
    )
    chosen = ranked[0]
    spot = float(np.median(exp_spot[chosen]))
    return {
        "venue": "MOEX_ROPD",
        "underlying": code,
        "currency": "RUB",
        "contract_mult": 1.0,
        "rate": 0.18,
        "is_futures": True,
        "spot": round(spot, 2),
        "expiry": chosen,
        "dte": round(exp_dte[chosen], 1),
        "expiries": all_exps[:10],
        "contracts": by_exp[chosen],
    }


def _load_hv_pct(asset: str, db_path: str | None = None) -> tuple[float, float]:
    """Return `(hv_20d_pct, hv_60d_pct)` annualized realized volatility from `market.db`."""
    target = db_path or li.MARKET_DB
    tbl = str(asset or "").lower().replace("^", "").replace(".", "").replace("-", "")
    try:
        with closing(sqlite3.connect(target, timeout=10.0)) as con:
            rows = con.execute(
                f'SELECT Close FROM "{tbl}" WHERE Close > 0 ORDER BY Date DESC LIMIT 75'
            ).fetchall()
    except sqlite3.Error:
        return 0.0, 0.0
    if len(rows) < 22:
        return 0.0, 0.0
    cl = np.array([float(r[0]) for r in reversed(rows)], dtype=float)
    lr = np.diff(np.log(np.maximum(cl, 1e-12)))
    ann = math.sqrt(365.0 if asset.upper() in DERIBIT_CURRENCIES else 252.0) * 100.0
    hv20 = float(np.std(lr[-20:]) * ann) if len(lr) >= 20 else 0.0
    hv60 = float(np.std(lr[-60:]) * ann) if len(lr) >= 40 else hv20
    return round(hv20, 2), round(hv60, 2)


def _lookup_model_bias(underlying: str, db_path: str | None = None) -> dict:
    """Resolve current directional bias from `live_signals_log` or `prediction_log`."""
    key = MOEX_OPT_TO_SPOT.get(underlying, underlying.upper())
    try:
        with closing(li.connect_intraday(ro=True)) as con:
            row = con.execute(
                "SELECT side, verdict, exec_score FROM live_signals_log "
                "WHERE UPPER(asset) = ? ORDER BY id DESC LIMIT 1",
                (key.upper(),),
            ).fetchone()
            if row:
                s = int(row[0] or 0)
                return {
                    "bias": "BULLISH" if s > 0 else ("BEARISH" if s < 0 else "NEUTRAL"),
                    "source": "Live-RL",
                    "signal": str(row[1] or ""),
                    "confidence_pct": round(float(row[2] or 50.0), 1),
                }
    except Exception:
        pass
    try:
        target = db_path or li.MARKET_DB
        with closing(sqlite3.connect(target, timeout=10.0)) as con:
            row = con.execute(
                "SELECT sig_shown, prob FROM prediction_log "
                "WHERE UPPER(asset) = ? ORDER BY date DESC LIMIT 1",
                (key.upper(),),
            ).fetchone()
            if row:
                sig = str(row[0] or "WAIT").upper()
                bias = "BULLISH" if "BUY" in sig else ("BEARISH" if "SELL" in sig else "NEUTRAL")
                return {
                    "bias": bias,
                    "source": "Daily Model",
                    "signal": sig,
                    "confidence_pct": round(float(row[1] or 0.5) * 100.0, 1),
                }
    except Exception:
        pass
    return {"bias": "NEUTRAL", "source": "Default", "signal": "WAIT", "confidence_pct": 50.0}


def compute_chain_surface_and_gex(chain: dict, hv_20d: float = 0.0, hv_60d: float = 0.0) -> dict:
    """Enrich option chain with BSM/Black-76 Greeks, IV/HV, 25d Skew, Max Pain, Walls & Dealer GEX."""
    spot = _to_float(chain.get("spot"))
    dte = max(0.5, _to_float(chain.get("dte"), 21.0))
    T = dte / 365.0
    r = _to_float(chain.get("rate"), 0.045)
    is_fut = bool(chain.get("is_futures"))
    mult = _to_float(chain.get("contract_mult"), 1.0)
    contracts = chain.get("contracts") or []
    if spot <= 0.0 or not contracts:
        return {**chain, "rows": [], "metrics": {}}

    by_strike: dict[float, dict] = {}
    for c in contracts:
        k = float(c["strike"])
        iv_pct = _to_float(c.get("iv_pct"))
        sig = iv_pct / 100.0 if iv_pct > 0.5 else 0.0
        if sig > 0.0:
            g = bsm_price_and_greeks(spot, k, T, r, sig, kind=c["kind"], is_futures=is_fut)
            c_enr = {
                **c,
                "delta": round(g["delta"], 3),
                "gamma": round(g["gamma"], 6),
                "theta_day": round(g["theta_day"], 4),
                "vega_pct": round(g["vega_pct"], 4),
                "prob_itm": round(g["prob_itm"], 3),
            }
        else:
            c_enr = {**c, "delta": 0.0, "gamma": 0.0, "theta_day": 0.0, "vega_pct": 0.0, "prob_itm": 0.0}
        slot = by_strike.setdefault(k, {"strike": k, "call": None, "put": None})
        slot[c["kind"]] = c_enr

    strikes_sorted = sorted(by_strike.keys())
    atm_strike = min(strikes_sorted, key=lambda k: abs(k - spot))

    rows: list[dict] = []
    tot_c_oi = 0.0
    tot_p_oi = 0.0
    tot_gex = 0.0
    cum_gex = 0.0
    prev_cum_gex = None
    prev_k = None
    gamma_flip = None
    best_c_wall = (0.0, atm_strike)
    best_p_wall = (0.0, atm_strike)
    call_25d: list[tuple[float, float]] = []
    put_25d: list[tuple[float, float]] = []

    for k in strikes_sorted:
        c = by_strike[k]["call"]
        p = by_strike[k]["put"]
        c_oi = _to_float(c["oi"]) if c else 0.0
        p_oi = _to_float(p["oi"]) if p else 0.0
        c_gam = _to_float(c["gamma"]) if c else 0.0
        p_gam = _to_float(p["gamma"]) if p else 0.0
        strike_gex = (c_oi * c_gam - p_oi * p_gam) * mult * spot * spot * 0.01

        tot_c_oi += c_oi
        tot_p_oi += p_oi
        tot_gex += strike_gex
        cum_gex += strike_gex
        if (
            prev_cum_gex is not None
            and prev_k is not None
            and abs(k - spot) / spot <= 0.35
            and ((prev_cum_gex <= 0.0 < cum_gex) or (prev_cum_gex >= 0.0 > cum_gex))
        ):
            gamma_flip = k
        prev_cum_gex = cum_gex
        prev_k = k

        if c_oi > best_c_wall[0]:
            best_c_wall = (c_oi, k)
        if p_oi > best_p_wall[0]:
            best_p_wall = (p_oi, k)
        if c and c["iv_pct"] > 1.0 and 0.12 <= c["delta"] <= 0.38:
            call_25d.append((abs(c["delta"] - 0.25), c["iv_pct"]))
        if p and p["iv_pct"] > 1.0 and -0.38 <= p["delta"] <= -0.12:
            put_25d.append((abs(abs(p["delta"]) - 0.25), p["iv_pct"]))

        rows.append({
            "strike": k,
            "is_atm": k == atm_strike,
            "call": c,
            "put": p,
            "net_gex": round(strike_gex, 0),
        })

    # Max Pain: strike that minimizes total intrinsic payout to option buyers
    pain_cands = [r["strike"] for r in rows if abs(r["strike"] - spot) / spot <= 0.45] or strikes_sorted
    best_pain = (float("inf"), atm_strike)
    for k_settle in pain_cands:
        payout = 0.0
        for r_row in rows:
            kk = r_row["strike"]
            if r_row["call"] and k_settle > kk:
                payout += (k_settle - kk) * _to_float(r_row["call"]["oi"])
            if r_row["put"] and kk > k_settle:
                payout += (kk - k_settle) * _to_float(r_row["put"]["oi"])
        if payout < best_pain[0]:
            best_pain = (payout, k_settle)

    atm_row = by_strike[atm_strike]
    atm_ivs = [x["iv_pct"] for x in (atm_row["call"], atm_row["put"]) if x and x["iv_pct"] > 1.0]
    atm_iv = float(np.mean(atm_ivs)) if atm_ivs else 0.0
    hv_ref = hv_20d if hv_20d > 0.0 else (hv_60d if hv_60d > 0.0 else atm_iv)
    iv_hv_ratio = round(atm_iv / hv_ref, 2) if (atm_iv > 0.0 and hv_ref > 0.0) else 1.0
    vrp_pct = round(atm_iv - hv_ref, 2) if (atm_iv > 0.0 and hv_ref > 0.0) else 0.0
    iv_c25 = min(call_25d)[1] if call_25d else atm_iv
    iv_p25 = min(put_25d)[1] if put_25d else atm_iv
    skew_25d = round(iv_p25 - iv_c25, 2)
    pcr_oi = round(tot_p_oi / max(tot_c_oi, 1.0), 2)
    gex_regime = "POSITIVE GAMMA (PINNING)" if tot_gex >= 0.0 else "NEGATIVE GAMMA (VOL ACCEL)"

    # Filter displayed chain table around ATM (±12 strikes)
    atm_pos = strikes_sorted.index(atm_strike)
    lo_i = max(0, atm_pos - 12)
    hi_i = min(len(rows), atm_pos + 13)

    return {
        **chain,
        "all_rows": rows,
        "rows": rows[lo_i:hi_i],
        "metrics": {
            "atm_strike": atm_strike,
            "atm_iv_pct": round(atm_iv, 2),
            "hv_20d_pct": round(hv_20d, 2),
            "hv_60d_pct": round(hv_60d, 2),
            "iv_hv_ratio": iv_hv_ratio,
            "vrp_pct": vrp_pct,
            "skew_25d_pct": skew_25d,
            "pcr_oi": pcr_oi,
            "total_call_oi": round(tot_c_oi, 1),
            "total_put_oi": round(tot_p_oi, 1),
            "max_pain_strike": best_pain[1],
            "call_wall_strike": best_c_wall[1],
            "put_wall_strike": best_p_wall[1],
            "net_gex": round(tot_gex, 0),
            "gamma_flip_strike": gamma_flip,
            "gex_regime": gex_regime,
        },
    }


def _pick_leg(rows: list[dict], kind: str, target_abs_delta: float, min_mid: float = 0.0) -> dict | None:
    cands = []
    for r in rows:
        opt = r.get(kind)
        if not opt or _to_float(opt.get("mid")) <= min_mid or _to_float(opt.get("iv_pct")) <= 0.5:
            continue
        d_abs = abs(_to_float(opt.get("delta")))
        if d_abs < 0.03 or d_abs > 0.97:
            continue
        cands.append((abs(d_abs - target_abs_delta), opt))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def _eval_strategy(
    name: str,
    legs: list[tuple[int, dict]],
    spot: float,
    dte: float,
    sigma_real: float,
    rationale: str,
    mult: float = 1.0,
) -> dict | None:
    """Compute exact terminal payoff grid, POP, expected PnL, breakevens, and net Greeks."""
    if not legs or spot <= 0.0:
        return None
    T = max(1.0, dte) / 365.0
    sig = max(0.05, sigma_real)
    # Net debit (+) / credit (-) per 1 underlying unit
    net_debit = sum(qty * _to_float(opt["mid"]) for qty, opt in legs)
    net_delta = sum(qty * _to_float(opt["delta"]) for qty, opt in legs)
    net_gamma = sum(qty * _to_float(opt["gamma"]) for qty, opt in legs)
    net_theta = sum(qty * _to_float(opt["theta_day"]) for qty, opt in legs)
    net_vega = sum(qty * _to_float(opt["vega_pct"]) for qty, opt in legs)

    # Lognormal terminal price grid spanning ±4.5 sigma
    z_grid = np.linspace(-4.5, 4.5, 361)
    s_grid = spot * np.exp(-0.5 * sig * sig * T + sig * math.sqrt(T) * z_grid)
    w_grid = np.exp(-0.5 * z_grid * z_grid)
    w_grid = w_grid / np.sum(w_grid)

    pnl = np.full_like(s_grid, -net_debit, dtype=float)
    for qty, opt in legs:
        k = float(opt["strike"])
        if opt["kind"] == "call":
            pnl += qty * np.maximum(s_grid - k, 0.0)
        else:
            pnl += qty * np.maximum(k - s_grid, 0.0)

    pnl_c = pnl * mult
    pop_pct = float(np.sum(w_grid[pnl_c > 0.0]) * 100.0)
    exp_pnl = float(np.sum(w_grid * pnl_c))
    max_profit = float(np.max(pnl_c))
    max_loss = float(abs(np.min(pnl_c)))
    unbounded_up = sum(qty for qty, opt in legs if opt["kind"] == "call") > 0

    bes: list[float] = []
    for idx in range(len(s_grid) - 1):
        p0, p1 = pnl_c[idx], pnl_c[idx + 1]
        if (p0 <= 0.0 < p1) or (p0 >= 0.0 > p1):
            frac = abs(p0) / max(abs(p1 - p0), 1e-12)
            bes.append(round(float(s_grid[idx] + frac * (s_grid[idx + 1] - s_grid[idx])), 2))

    return {
        "name": name,
        "legs": [
            {
                "action": "BUY" if qty > 0 else "SELL",
                "qty": abs(qty),
                "kind": opt["kind"].upper(),
                "strike": opt["strike"],
                "mid": opt["mid"],
                "delta": opt["delta"],
                "iv_pct": opt["iv_pct"],
            }
            for qty, opt in legs
        ],
        "price_type": "DEBIT" if net_debit >= 0.0 else "CREDIT",
        "net_premium": round(abs(net_debit) * mult, 2),
        "max_profit": None if unbounded_up else round(max_profit, 2),
        "max_loss": round(max_loss, 2),
        "breakevens": bes[:2],
        "pop_pct": round(pop_pct, 1),
        "expected_pnl": round(exp_pnl, 2),
        "net_delta": round(net_delta, 3),
        "net_gamma": round(net_gamma, 6),
        "net_theta_day": round(net_theta * mult, 2),
        "net_vega": round(net_vega * mult, 2),
        "rationale": rationale,
    }


def construct_option_strategies(surface: dict, bias: str = "NEUTRAL") -> list[dict]:
    """Build 3 concrete multi-leg option strategies matched to directional bias and IV/HV regime."""
    rows = surface.get("all_rows") or surface.get("rows") or []
    metrics = surface.get("metrics") or {}
    spot = _to_float(surface.get("spot"))
    dte = _to_float(surface.get("dte"), 21.0)
    mult = _to_float(surface.get("contract_mult"), 1.0)
    atm_iv = _to_float(metrics.get("atm_iv_pct"), 30.0) / 100.0
    hv20 = _to_float(metrics.get("hv_20d_pct"), 0.0) / 100.0
    iv_hv = _to_float(metrics.get("iv_hv_ratio"), 1.0)
    sig_real = (0.5 * atm_iv + 0.5 * hv20) if hv20 > 0.0 else atm_iv

    b_up = str(bias or "NEUTRAL").upper()
    out: list[dict] = []

    if b_up == "BULLISH":
        c55 = _pick_leg(rows, "call", 0.55)
        c25 = _pick_leg(rows, "call", 0.25)
        p30 = _pick_leg(rows, "put", 0.30)
        p12 = _pick_leg(rows, "put", 0.12)
        if c55 and c25 and c25["strike"] > c55["strike"]:
            st = _eval_strategy(
                "Bull Call Debit Spread",
                [(1, c55), (-1, c25)],
                spot, dte, sig_real,
                "Defined-risk bullish directional spread; short 0.25Δ leg cuts Theta decay & IV crush risk.",
                mult=mult,
            )
            if st:
                out.append(st)
        if p30 and p12 and p12["strike"] < p30["strike"]:
            st = _eval_strategy(
                "Bull Put Credit Spread",
                [(-1, p30), (1, p12)],
                spot, dte, sig_real,
                f"Bullish income structure (IV/HV {iv_hv:.2f}x): monetizes Theta & Put Skew below support.",
                mult=mult,
            )
            if st:
                out.append(st)
        if c55:
            st = _eval_strategy(
                "Long Call (Directional)",
                [(1, c55)],
                spot, dte, sig_real,
                "Uncapped upside convexity when IV is cheap relative to realized volatility.",
                mult=mult,
            )
            if st:
                out.append(st)
        if iv_hv > 1.15 and len(out) >= 2:
            out[0], out[1] = out[1], out[0]

    elif b_up == "BEARISH":
        p55 = _pick_leg(rows, "put", 0.55)
        p25 = _pick_leg(rows, "put", 0.25)
        c30 = _pick_leg(rows, "call", 0.30)
        c12 = _pick_leg(rows, "call", 0.12)
        if p55 and p25 and p25["strike"] < p55["strike"]:
            st = _eval_strategy(
                "Bear Put Debit Spread",
                [(1, p55), (-1, p25)],
                spot, dte, sig_real,
                "Defined-risk bearish vertical; caps premium outlay and offsets elevated Put Skew.",
                mult=mult,
            )
            if st:
                out.append(st)
        if c30 and c12 and c12["strike"] > c30["strike"]:
            st = _eval_strategy(
                "Bear Call Credit Spread",
                [(-1, c30), (1, c12)],
                spot, dte, sig_real,
                f"Bearish credit structure (IV/HV {iv_hv:.2f}x): collects Theta above resistance.",
                mult=mult,
            )
            if st:
                out.append(st)
        if p55:
            st = _eval_strategy(
                "Long Put (Directional)",
                [(1, p55)],
                spot, dte, sig_real,
                "Pure downside convexity for rapid selloffs / negative-gamma breaks.",
                mult=mult,
            )
            if st:
                out.append(st)
        if iv_hv > 1.15 and len(out) >= 2:
            out[0], out[1] = out[1], out[0]

    elif b_up == "VOL_BREAKOUT":
        c50 = _pick_leg(rows, "call", 0.50)
        p50 = _pick_leg(rows, "put", 0.50)
        c30 = _pick_leg(rows, "call", 0.30)
        p30 = _pick_leg(rows, "put", 0.30)
        if c50 and p50:
            st = _eval_strategy(
                "Long Straddle",
                [(1, c50), (1, p50)],
                spot, dte, sig_real,
                "Delta-neutral volatility expansion bet ahead of breakout / catalyst.",
                mult=mult,
            )
            if st:
                out.append(st)
        if c30 and p30:
            st = _eval_strategy(
                "Long Strangle",
                [(1, c30), (1, p30)],
                spot, dte, sig_real,
                "Lower-cost gamma breakout play requiring a wider move beyond either wing.",
                mult=mult,
            )
            if st:
                out.append(st)

    else:  # NEUTRAL
        p20 = _pick_leg(rows, "put", 0.20)
        p08 = _pick_leg(rows, "put", 0.08)
        c20 = _pick_leg(rows, "call", 0.20)
        c08 = _pick_leg(rows, "call", 0.08)
        if p20 and p08 and c20 and c08 and p08["strike"] < p20["strike"] < c20["strike"] < c08["strike"]:
            st = _eval_strategy(
                "Iron Condor",
                [(1, p08), (-1, p20), (-1, c20), (1, c08)],
                spot, dte, sig_real,
                f"Neutral range-bound harvest (IV/HV {iv_hv:.2f}x): defined risk on both wings.",
                mult=mult,
            )
            if st:
                out.append(st)
        c50 = _pick_leg(rows, "call", 0.50)
        p50 = _pick_leg(rows, "put", 0.50)
        if c50 and p50 and iv_hv < 0.95:
            st = _eval_strategy(
                "Long Straddle (Cheap IV)",
                [(1, c50), (1, p50)],
                spot, dte, sig_real,
                f"Implied vol trades below realized (IV/HV {iv_hv:.2f}x); long gamma favored.",
                mult=mult,
            )
            if st:
                out.append(st)
        if p20 and p08 and p08["strike"] < p20["strike"]:
            st = _eval_strategy(
                "Bull Put Credit Spread",
                [(-1, p20), (1, p08)],
                spot, dte, sig_real,
                "Conservative single-wing Theta trade below the put wall.",
                mult=mult,
            )
            if st:
                out.append(st)

    return out[:3]


def get_option_analytics(
    underlying: str = "BTC",
    dte_target: int = 21,
    venue: str = "auto",
    bias: str = "AUTO",
    db_path: str | None = None,
    cache_ttl_s: float = 60.0,
) -> dict:
    """Unified multi-venue option chain, IV/GEX surface, and strategy constructor."""
    u_raw = str(underlying or "BTC").strip()
    u_up = u_raw.upper()
    v_low = str(venue or "auto").lower()
    dte_i = max(3, min(180, int(dte_target or 21)))

    if v_low == "auto":
        if u_up in DERIBIT_CURRENCIES:
            v_low = "deribit"
        elif u_up in MOEX_OPT_CODES:
            v_low = "moex"
        else:
            v_low = "yahoo"

    cache_key = (v_low, u_up, dte_i)
    now_s = time.time()
    chain = None
    with _LOCK:
        hit = _CHAIN_CACHE.get(cache_key)
        if hit and (now_s - hit[0]) < cache_ttl_s:
            chain = hit[1]

    if chain is None:
        if v_low == "deribit":
            chain = fetch_deribit_option_chain(u_up, dte_target=dte_i)
        elif v_low == "moex":
            chain = fetch_moex_option_chain(u_raw, dte_target=dte_i)
        else:
            chain = fetch_yahoo_option_chain(u_up, dte_target=dte_i)
        if not chain.get("error"):
            with _LOCK:
                _CHAIN_CACHE[cache_key] = (now_s, chain)

    if chain.get("error"):
        return {"underlying": u_up, "venue": v_low.upper(), "error": chain["error"], "rows": [], "strategies": []}

    hv_asset = MOEX_OPT_TO_SPOT.get(chain.get("underlying", u_up), u_up)
    hv20, hv60 = _load_hv_pct(hv_asset, db_path=db_path)
    surface = compute_chain_surface_and_gex(chain, hv_20d=hv20, hv_60d=hv60)
    model_sig = _lookup_model_bias(chain.get("underlying", u_up), db_path=db_path)
    eff_bias = model_sig["bias"] if str(bias or "AUTO").upper() == "AUTO" else str(bias).upper()
    strategies = construct_option_strategies(surface, bias=eff_bias)
    surface.pop("all_rows", None)
    return {
        **surface,
        "model_signal": model_sig,
        "active_bias": eff_bias,
        "strategies": strategies,
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
