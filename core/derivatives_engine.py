"""Futures, Fixed Income (OFZ), and StatArb/Basis engine (`core/derivatives_engine.py`).

Unifies:
- **MOEX FORTS** perpetual futures (`USDRUBF`, `EURRUBF`, `CNYRUBF`, `IMOEXF`,
  `GLDRUBF`, `SBERF`, `GAZPF`, `BTCUSDF`) and active front-month contracts (`Si`,
  `RI`, `MX`, `BR`, `NG`, `GD`, `SV`, `CR`, `SR`, `GZ`, `LK`, `YD`, `EU`);
- **Binance USDT-M Perpetuals** (`markPrice`, `indexPrice`, basis bp, funding rate,
  24h notional volume, crowding/squeeze regime);
- **MOEX Fixed Income (`TQOB` OFZs + `RGBI`)** yield curve, Macaulay/modified
  duration, DV01 per 100k RUB, and 2s10s slope;
- **StatArb & Cash-and-Carry Basis Spreads** (120d log-OLS hedge ratio, 60d z-score,
  AR(1) Ornstein-Uhlenbeck half-life, and live futures-spot basis).
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from contextlib import closing
from datetime import UTC, datetime

import numpy as np

import config
import live_intraday as li
import net

MOEX_FORTS_URL = (
    "https://iss.moex.com/iss/engines/futures/markets/forts/securities.json"
    "?iss.meta=off&iss.only=securities,marketdata"
)
MOEX_TQOB_URL = (
    "https://iss.moex.com/iss/engines/stock/markets/bonds/boards/TQOB/securities.json"
    "?iss.meta=off&iss.only=securities,marketdata"
)
BINANCE_FAPI_PREMIUM_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
BINANCE_FAPI_24H_URL = "https://fapi.binance.com/fapi/v1/ticker/24hr"

FORTS_PERP_SPOT_MAP: dict[str, str] = {
    "USDRUBF": "USDRUB",
    "EURRUBF": "EURRUB",
    "CNYRUBF": "CNYRUB",
    "IMOEXF": "IMOEX",
    "GLDRUBF": "GOLD",
    "SBERF": "SBER",
    "GAZPF": "GAZP",
    "BTCUSDF": "BTC",
    "ETHUSDF": "ETH",
    "SOLUSDF": "SOL",
    "XRPUSDF": "XRP",
    "TRXUSDF": "TRX",
    "SLVRUBF": "SILVER",
    "RGBIF": "RGBI",
    "TSLAF": "TSLA",
    "COINF": "COIN",
    "MSTRF": "MSTR",
    "AMZNF": "AMZN",
    "NFLXF": "NFLX",
    "HOODF": "HOOD",
    "SMCIF": "SMCI",
    "UBERF": "UBER",
    "AMDF": "AMD",
    "ADBEF": "ADBE",
    "ABNBF": "ABNB",
    "ARMF": "ARM",
    "CRWDF": "CRWD",
    "CRWVF": "CRWV",
    "DASHF": "DASH",
    "DDOGF": "DDOG",
    "INTCF": "INTC",
    "LULUF": "LULU",
    "MRNAF": "MRNA",
    "NBISF": "NBIS",
    "NOWF": "NOW",
    "PANWF": "PANW",
    "QQQF": "QQQ",
    "SHOPF": "SHOP",
    "SNOWF": "SNOW",
    "SPOTF": "SPOTIFY",
    "TEAMF": "TEAM",
    "TTWOF": "TTWO",
}

FORTS_ACTIVE_ROOTS: dict[str, str] = {
    "Si": "USD/RUB",
    "CNY": "CNY/RUB",
    "Eu": "EUR/RUB",
    "RTS": "RTS Index",
    "RI": "RTS Index",
    "MIX": "IMOEX",
    "MX": "IMOEX",
    "BR": "Brent",
    "NG": "NatGas",
    "GOLD": "Gold",
    "GD": "Gold",
    "SILV": "Silver",
    "SV": "Silver",
    "RGBI": "RGBI Bonds",
    "SBRF": "SBER",
    "GAZR": "GAZP",
    "LKOH": "LKOH",
    "YDEX": "YDEX",
    "BTC": "BTC (MOEX)",
}

_ROOT_TO_PERP: dict[str, str] = {
    "SI": "USDRUBF",
    "CNY": "CNYRUBF",
    "EU": "EURRUBF",
    "MIX": "IMOEXF",
    "MX": "IMOEXF",
    "SBRF": "SBERF",
    "GAZR": "GAZPF",
    "BTC": "BTCUSDF",
}

STATARB_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("SBER", "SBERP", "RU Banks Pref/Ord"),
    ("TATN", "TATNP", "RU Oil Pref/Ord"),
    ("SNGS", "SNGSP", "RU Energy Pref/Ord"),
    ("BRENT", "OIL", "Brent / WTI Crude"),
    ("GOLD", "SILVER", "Gold / Silver Ratio"),
    ("QQQ", "SPY", "Nasdaq / S&P 500"),
    ("SPY", "IWM", "Large / Small Cap US"),
    ("TLT", "IEF", "20Y / 10Y Treasuries"),
    ("HYG", "LQD", "High Yield / IG Credit"),
    ("BTC", "ETH", "BTC / ETH Crypto"),
    ("NVDA", "SMH", "NVDA / Semis Basket"),
)

_CACHE_LOCK = threading.Lock()
_OVERVIEW_CACHE: dict[str, tuple[float, dict]] = {}


def _to_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _rows_by_key(block: dict, key_col: str = "SECID") -> dict[str, dict]:
    if not isinstance(block, dict):
        return {}
    cols = block.get("columns") or []
    data = block.get("data") or []
    if key_col not in cols:
        return {}
    idx = {c: i for i, c in enumerate(cols)}
    k_i = idx[key_col]
    out: dict[str, dict] = {}
    for row in data:
        if k_i >= len(row) or not row[k_i]:
            continue
        k = str(row[k_i]).strip().upper()
        out[k] = {c: row[i] for c, i in idx.items() if i < len(row)}
    return out


def parse_moex_forts_board(
    payload: dict,
    spot_prices: dict[str, float] | None = None,
    today_date: str | None = None,
) -> dict:
    """Parse MOEX ISS FORTS `securities` + `marketdata` into perpetuals and active front-month contracts."""
    if not isinstance(payload, dict):
        return {"perpetuals": [], "front_month": [], "total_contracts": 0}
    secs = _rows_by_key(payload.get("securities") or {})
    mds = _rows_by_key(payload.get("marketdata") or {})
    spots = {str(k).upper(): _to_float(v) for k, v in (spot_prices or {}).items()}
    today_s = today_date or datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        today_dt = datetime.strptime(today_s[:10], "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        today_dt = datetime.now(UTC)

    perpetuals: list[dict] = []
    by_root: dict[str, list[dict]] = {}

    for secid, sec in secs.items():
        md = mds.get(secid) or {}
        last = _to_float(md.get("LAST")) or _to_float(md.get("SETTLEPRICE")) or _to_float(sec.get("PREVSETTLEPRICE"))
        if last <= 0.0:
            continue
        bid = _to_float(md.get("BID"))
        ask = _to_float(md.get("OFFER"))
        mid = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else last
        spread_bp = ((ask - bid) / mid * 10000.0) if (bid > 0.0 and ask >= bid and mid > 0.0) else 0.0
        oi = int(_to_float(md.get("OPENPOSITION")) or _to_float(sec.get("PREVOPENPOSITION")))
        oi_chg = int(_to_float(md.get("OICHANGE")))
        val_rub = _to_float(md.get("VALTODAY"))
        im = _to_float(sec.get("INITIALMARGIN"))
        lot_v = _to_float(sec.get("LOTVOLUME"), 1.0) or 1.0
        step_p = _to_float(sec.get("STEPPRICE"))
        min_step = _to_float(sec.get("MINSTEP"))
        notional_rub = (last * (step_p / min_step)) if (step_p > 0.0 and min_step > 0.0) else (last * lot_v)
        lev = round(notional_rub / im, 1) if (im > 0.0 and notional_rub > 0.0) else 0.0
        chg_pct = _to_float(md.get("LASTCHANGEPRCNT")) or _to_float(md.get("SETTLETOPREVSETTLEPRC"))
        swap_rate = _to_float(md.get("SWAPRATE"))
        ltd = str(sec.get("LASTTRADEDATE") or "")[:10]
        asset_code = str(sec.get("ASSETCODE") or "").strip()

        spot_key = FORTS_PERP_SPOT_MAP.get(secid)
        spot_px = spots.get(spot_key, 0.0) if spot_key else 0.0
        if secid == "GLDRUBF":
            usd_rub = spots.get("USDRUB", 0.0)
            gold_usd = spots.get("GOLD", 0.0)
            if usd_rub > 0.0 and gold_usd > 0.0:
                spot_px = gold_usd * usd_rub / 31.1034768
                spot_key = "GOLD_RUB/g"
            else:
                spot_px = 0.0
        basis_bp = None
        if spot_px > 0.0:
            # Normalize per-lot quoted futures (e.g., SBERF/GAZPF 100 sh, Si/Eu 1000 fx) to 1-unit spot
            norm_fut = last / lot_v if (lot_v > 1.0 and last > spot_px * lot_v * 0.5) else last
            if 0.5 * spot_px <= norm_fut <= 1.8 * spot_px:
                basis_bp = round((norm_fut / spot_px - 1.0) * 10000.0, 1)
            else:
                spot_px = 0.0

        rec = {
            "secid": secid,
            "asset_code": asset_code,
            "name": str(sec.get("SHORTNAME") or secid),
            "last": round(last, 5),
            "bid": round(bid, 5) if bid > 0.0 else None,
            "ask": round(ask, 5) if ask > 0.0 else None,
            "spread_bp": round(spread_bp, 1),
            "change_pct": round(chg_pct, 2),
            "open_interest": oi,
            "oi_change": oi_chg,
            "valtoday_rub": round(val_rub, 0),
            "initial_margin": round(im, 1),
            "lot_volume": lot_v,
            "leverage_x": lev,
            "swap_rate": round(swap_rate, 4),
            "expiry": ltd or "PERP",
            "spot_key": spot_key or "",
            "spot_price": round(spot_px, 5) if spot_px > 0.0 else None,
            "basis_bp": basis_bp,
        }

        if secid in FORTS_PERP_SPOT_MAP:
            rec["kind"] = "PERPETUAL"
            perpetuals.append(rec)
            continue

        root_match = None
        for rt in FORTS_ACTIVE_ROOTS:
            if asset_code.upper() == rt.upper():
                root_match = rt
                break
        if root_match and ltd and ltd >= today_s[:10]:
            try:
                exp_dt = datetime.strptime(ltd, "%Y-%m-%d").replace(tzinfo=UTC)
                dte = max(0, (exp_dt - today_dt).days)
            except ValueError:
                dte = 0
            rec["kind"] = "DATED"
            rec["root"] = root_match
            rec["label"] = FORTS_ACTIVE_ROOTS[root_match]
            rec["dte"] = dte
            by_root.setdefault(root_match, []).append(rec)

    front_month: list[dict] = []
    for rt, cands in by_root.items():
        # Pick highest-liquidity contract by Open Interest + turnover score
        cands.sort(key=lambda x: (x["open_interest"] + x["valtoday_rub"] * 1e-4, x["valtoday_rub"]), reverse=True)
        best = cands[0]
        # Compute implied annualized rate vs perpetual or spot when available
        perp_secid = _ROOT_TO_PERP.get(rt.upper())
        perp_match = next((p for p in perpetuals if p["secid"] == perp_secid), None) if perp_secid else None
        if best["basis_bp"] is None and perp_match and perp_match["last"] > 0.0:
            p_lot = max(1.0, float(best.get("lot_volume") or 1.0))
            norm_fm = best["last"] / p_lot if (p_lot > 1.0 and best["last"] > perp_match["last"] * p_lot * 0.5) else best["last"]
            if 0.7 * perp_match["last"] <= norm_fm <= 1.4 * perp_match["last"]:
                best["basis_bp"] = round((norm_fm / perp_match["last"] - 1.0) * 10000.0, 1)
        if best["basis_bp"] is not None and best["dte"] > 0 and abs(best["basis_bp"]) < 2500.0:
            best["implied_rate_ann_pct"] = round((best["basis_bp"] / 100.0) * (365.0 / best["dte"]), 2)
        else:
            best["implied_rate_ann_pct"] = None
        front_month.append(best)

    perpetuals.sort(key=lambda x: (0 if x["secid"] in config.MOEX_FORTS_ASSETS else 1, -x["valtoday_rub"]))
    front_month.sort(key=lambda x: -x["valtoday_rub"])
    return {
        "perpetuals": perpetuals,
        "front_month": front_month,
        "total_contracts": len(secs),
    }


def fetch_moex_forts_board(spot_prices: dict[str, float] | None = None) -> dict:
    try:
        r = net.http_get(MOEX_FORTS_URL, timeout=(6, 15))
        if getattr(r, "status_code", 0) != 200:
            return {"perpetuals": [], "front_month": [], "total_contracts": 0, "error": f"HTTP {getattr(r, 'status_code', 0)}"}
        return parse_moex_forts_board(r.json(), spot_prices=spot_prices)
    except Exception as exc:
        return {"perpetuals": [], "front_month": [], "total_contracts": 0, "error": str(exc)[:120]}


def parse_binance_perps_board(
    prem_list: list,
    tickers_24h: list | None = None,
    sym_to_asset: dict[str, str] | None = None,
) -> list[dict]:
    """Parse Binance USDT-M `premiumIndex` (+ optional `ticker/24hr`) into perp carry/squeeze rows."""
    if not isinstance(prem_list, list):
        return []
    if sym_to_asset is None:
        sym_to_asset = {v.upper(): k.upper() for k, v in li.crypto_symbol_map().items()}
    vol_map: dict[str, tuple[float, float]] = {}
    if isinstance(tickers_24h, list):
        for t in tickers_24h:
            if not isinstance(t, dict):
                continue
            s = str(t.get("symbol") or "").upper()
            if s:
                vol_map[s] = (_to_float(t.get("quoteVolume")), _to_float(t.get("priceChangePercent")))

    out: list[dict] = []
    for row in prem_list:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or "").upper()
        if sym not in sym_to_asset:
            continue
        mark = _to_float(row.get("markPrice"))
        index_px = _to_float(row.get("indexPrice"))
        if mark <= 0.0 or index_px <= 0.0:
            continue
        basis_bp = (mark / index_px - 1.0) * 10000.0
        fund_8h_pct = _to_float(row.get("lastFundingRate")) * 100.0
        fund_ann_pct = fund_8h_pct * 3.0 * 365.0
        vol_usd, chg_24h = vol_map.get(sym, (0.0, 0.0))

        if fund_8h_pct <= -0.025:
            regime = "SHORT SQUEEZE RISK"
        elif fund_8h_pct >= 0.035 and basis_bp >= 8.0:
            regime = "CROWDED LONG CARRY"
        elif basis_bp <= -10.0:
            regime = "DISCOUNT BACKWARDATION"
        else:
            regime = "BALANCED"

        out.append({
            "asset": sym_to_asset[sym],
            "symbol": sym,
            "mark_price": mark,
            "index_price": index_px,
            "basis_bp": round(basis_bp, 2),
            "funding_8h_pct": round(fund_8h_pct, 4),
            "funding_ann_pct": round(fund_ann_pct, 2),
            "vol_usd_24h": round(vol_usd, 0),
            "change_24h_pct": round(chg_24h, 2),
            "regime": regime,
        })

    out.sort(key=lambda x: (-x["vol_usd_24h"], -abs(x["funding_8h_pct"])))
    return out


def fetch_binance_perps_board(limit: int = 35) -> list[dict]:
    try:
        rp = net.http_get(BINANCE_FAPI_PREMIUM_URL, timeout=(5, 10))
        if getattr(rp, "status_code", 0) != 200:
            return []
        prem = rp.json()
        t24 = None
        try:
            rt = net.http_get(BINANCE_FAPI_24H_URL, timeout=(5, 10))
            if getattr(rt, "status_code", 0) == 200:
                t24 = rt.json()
        except Exception:
            pass
        return parse_binance_perps_board(prem, tickers_24h=t24)[:max(1, int(limit))]
    except Exception:
        return []


def parse_moex_bonds_board(payload: dict) -> dict:
    """Parse MOEX ISS `TQOB` bonds board into benchmark OFZ yield/duration curve & 2s10s slope."""
    if not isinstance(payload, dict):
        return {"bonds": [], "curve": {}}
    secs = _rows_by_key(payload.get("securities") or {})
    mds = _rows_by_key(payload.get("marketdata") or {})
    bonds: list[dict] = []

    for secid, sec in secs.items():
        if not secid.startswith("SU262"):
            continue
        md = mds.get(secid) or {}
        clean_px = (
            _to_float(md.get("LAST"))
            or _to_float(md.get("WAPRICE"))
            or _to_float(sec.get("PREVPRICE"))
            or _to_float(sec.get("PREVLEGALCLOSEPRICE"))
        )
        if clean_px <= 0.0:
            continue
        ytm = (
            _to_float(md.get("EFFECTIVEYIELD"))
            or _to_float(md.get("YIELDATWAPRICE"))
            or _to_float(md.get("YIELD"))
            or _to_float(sec.get("YIELDATPREVWAPRICE"))
        )
        if ytm <= 0.0:
            continue
        dur_days = _to_float(md.get("DURATION"))
        dur_yrs = dur_days / 365.0 if dur_days > 0.0 else 0.0
        mod_dur = dur_yrs / (1.0 + ytm / 100.0) if dur_yrs > 0.0 else 0.0
        dv01_100k = 100000.0 * mod_dur * 0.0001
        bonds.append({
            "secid": secid,
            "name": str(sec.get("SHORTNAME") or secid),
            "maturity_date": str(sec.get("MATDATE") or "")[:10],
            "clean_price_pct": round(clean_px, 2),
            "accrued_int": round(_to_float(sec.get("ACCRUEDINT")), 2),
            "coupon_pct": round(_to_float(sec.get("COUPONPERCENT")), 2),
            "ytm_pct": round(ytm, 2),
            "duration_years": round(dur_yrs, 2),
            "mod_duration": round(mod_dur, 2),
            "dv01_per_100k_rub": round(dv01_100k, 1),
            "valtoday_rub": round(_to_float(md.get("VALTODAY")), 0),
        })

    bonds.sort(key=lambda x: (x["duration_years"], x["maturity_date"]))

    def _bucket_ytm(lo: float, hi: float) -> float | None:
        vals = [b["ytm_pct"] for b in bonds if lo <= b["duration_years"] <= hi]
        return round(float(np.mean(vals)), 2) if vals else None

    y2 = _bucket_ytm(1.0, 2.8)
    y5 = _bucket_ytm(3.5, 5.8)
    y10 = _bucket_ytm(6.0, 12.0)
    slope_bp = round((y10 - y2) * 100.0, 1) if (y2 is not None and y10 is not None) else None
    if slope_bp is None:
        regime = "N/A"
    elif slope_bp <= -25.0:
        regime = "INVERTED"
    elif slope_bp >= 35.0:
        regime = "STEEP"
    else:
        regime = "FLAT"

    return {
        "bonds": bonds,
        "curve": {
            "short_2y_ytm": y2,
            "belly_5y_ytm": y5,
            "long_10y_ytm": y10,
            "slope_2s10s_bp": slope_bp,
            "curve_regime": regime,
        },
    }


def fetch_moex_bonds_board() -> dict:
    try:
        r = net.http_get(MOEX_TQOB_URL, timeout=(6, 12))
        if getattr(r, "status_code", 0) != 200:
            return {"bonds": [], "curve": {}, "error": f"HTTP {getattr(r, 'status_code', 0)}"}
        return parse_moex_bonds_board(r.json())
    except Exception as exc:
        return {"bonds": [], "curve": {}, "error": str(exc)[:120]}


def _load_daily_closes(con: sqlite3.Connection, asset: str, limit: int = 160) -> dict[str, float]:
    tbl = asset.lower().replace("^", "").replace(".", "").replace("-", "")
    try:
        rows = con.execute(
            f'SELECT Date, Close FROM "{tbl}" WHERE Close > 0 ORDER BY Date DESC LIMIT ?',
            (int(limit),),
        ).fetchall()
    except sqlite3.Error:
        return {}
    return {str(r[0])[:10]: float(r[1]) for r in rows if r[1] and float(r[1]) > 0.0}


def compute_statarb_spreads(
    db_path: str | None = None,
    spot_overrides: dict[str, float] | None = None,
    forts_perps: list[dict] | None = None,
    binance_perps: list[dict] | None = None,
) -> list[dict]:
    """Compute cointegrated StatArb pair z-scores/half-lives plus live Futures-Spot basis rows."""
    target_db = db_path or li.MARKET_DB
    out: list[dict] = []

    try:
        with closing(sqlite3.connect(target_db, timeout=15.0)) as con:
            for a, b, label in STATARB_PAIRS:
                ca = _load_daily_closes(con, a, limit=180)
                cb = _load_daily_closes(con, b, limit=180)
                common = sorted(set(ca.keys()) & set(cb.keys()))
                if len(common) < 60:
                    continue
                common = common[-120:]
                la = np.log(np.array([ca[d] for d in common], dtype=float))
                lb = np.log(np.array([cb[d] for d in common], dtype=float))
                # 120d OLS hedge ratio beta: la ~ alpha + beta * lb
                x_mat = np.column_stack([np.ones_like(lb), lb])
                coef, _, _, _ = np.linalg.lstsq(x_mat, la, rcond=None)
                alpha, beta = float(coef[0]), float(coef[1])
                spread = la - (alpha + beta * lb)
                win = spread[-60:]
                mu = float(np.mean(win))
                sd = float(np.std(win))
                if sd <= 1e-12:
                    continue
                z = float((spread[-1] - mu) / sd)
                # Ornstein-Uhlenbeck AR(1) half-life
                ds = np.diff(spread)
                s_lag = spread[:-1] - float(np.mean(spread[:-1]))
                denom = float(np.dot(s_lag, s_lag))
                b_ar = float(np.dot(s_lag, ds) / denom) if denom > 1e-12 else 0.0
                phi = 1.0 + b_ar
                if 0.01 < phi < 0.999:
                    half_life = min(120.0, -math.log(2.0) / math.log(phi))
                else:
                    half_life = 999.0
                corr = float(np.corrcoef(la, lb)[0, 1]) if len(la) >= 10 else 0.0

                if z <= -1.85 and half_life <= 35.0:
                    sig = f"LONG {a} / SHORT {b}"
                elif z >= 1.85 and half_life <= 35.0:
                    sig = f"SHORT {a} / LONG {b}"
                elif abs(z) <= 0.35:
                    sig = "MEAN REVERTED"
                else:
                    sig = "NEUTRAL"

                out.append({
                    "kind": "PAIR",
                    "pair": f"{a} / {b}",
                    "label": label,
                    "beta": round(beta, 3),
                    "corr": round(corr, 3),
                    "z_score": round(z, 2),
                    "half_life_d": round(half_life, 1) if half_life < 500.0 else None,
                    "spread_bp": round((spread[-1] - mu) * 10000.0, 1),
                    "signal": sig,
                    "spot_a": round(float(spot_overrides.get(a, ca[common[-1]])) if spot_overrides else ca[common[-1]], 4),
                    "spot_b": round(float(spot_overrides.get(b, cb[common[-1]])) if spot_overrides else cb[common[-1]], 4),
                })
    except sqlite3.Error:
        pass

    # Add live Cash-and-Carry Basis Arbitrage opportunities
    for p in (forts_perps or []):
        if p.get("basis_bp") is None:
            continue
        bbp = float(p["basis_bp"])
        if bbp >= 25.0:
            sig = f"SHORT {p['secid']} / LONG {p['spot_key']}"
        elif bbp <= -25.0:
            sig = f"LONG {p['secid']} / SHORT {p['spot_key']}"
        else:
            sig = "NEUTRAL"
        out.append({
            "kind": "BASIS",
            "pair": f"{p['secid']} - {p['spot_key']}",
            "label": "MOEX Perp/Spot Basis",
            "beta": 1.0,
            "corr": 0.999,
            "z_score": round(bbp / 15.0, 2),
            "half_life_d": 3.0,
            "spread_bp": round(bbp, 1),
            "signal": sig,
            "spot_a": p["last"],
            "spot_b": p.get("spot_price"),
        })

    for bp in (binance_perps or [])[:6]:
        if abs(float(bp.get("basis_bp") or 0.0)) < 5.0 and abs(float(bp.get("funding_8h_pct") or 0.0)) < 0.02:
            continue
        bbp = float(bp["basis_bp"])
        f_ann = float(bp["funding_ann_pct"])
        if bbp >= 8.0 and f_ann >= 18.0:
            sig = f"CASH & CARRY ({f_ann:+.1f}%/y)"
        elif bbp <= -8.0 and f_ann <= -10.0:
            sig = f"REV CARRY ({f_ann:+.1f}%/y)"
        else:
            sig = "NEUTRAL"
        out.append({
            "kind": "BASIS",
            "pair": f"{bp['asset']}-PERP - SPOT",
            "label": "Binance Funding Basis",
            "beta": 1.0,
            "corr": 0.999,
            "z_score": round(bbp / 8.0, 2),
            "half_life_d": 1.0,
            "spread_bp": round(bbp, 1),
            "signal": sig,
            "spot_a": bp["mark_price"],
            "spot_b": bp["index_price"],
        })

    out.sort(key=lambda x: (0 if x["signal"] not in ("NEUTRAL", "MEAN REVERTED") else 1, -abs(x["z_score"])))
    return out


def get_derivatives_overview(cache_ttl_s: float = 45.0, force_refresh: bool = False) -> dict:
    """Return cached live snapshot of MOEX FORTS, Binance Perps, liquidations, OFZ bonds, and StatArb."""
    from core import live_ws_stream

    now_s = time.time()
    with _CACHE_LOCK:
        hit = _OVERVIEW_CACHE.get("overview")
        if hit and not force_refresh and (now_s - hit[0]) < cache_ttl_s:
            return {**hit[1], "liquidations": live_ws_stream.recent_liquidations(limit=25)}

    # Load latest spot references from intraday.db & market.db
    spot_prices: dict[str, float] = {}
    try:
        with closing(li.connect_intraday(ro=True)) as con:
            for a, px in con.execute("SELECT asset, last FROM live_quotes WHERE last > 0").fetchall():
                spot_prices[str(a).upper()] = float(px)
    except sqlite3.Error:
        pass
    try:
        with closing(sqlite3.connect(li.MARKET_DB, timeout=10.0)) as con:
            for a in ("USDRUB", "IMOEX", "SBER", "GAZP", "GOLD", "BTC"):
                if a not in spot_prices:
                    m = _load_daily_closes(con, a, limit=2)
                    if m:
                        spot_prices[a] = m[max(m.keys())]
    except sqlite3.Error:
        pass

    forts = fetch_moex_forts_board(spot_prices=spot_prices)
    binance_perps = fetch_binance_perps_board(limit=30)
    bonds = fetch_moex_bonds_board()
    statarb = compute_statarb_spreads(
        spot_overrides=spot_prices,
        forts_perps=forts.get("perpetuals"),
        binance_perps=binance_perps,
    )
    payload = {
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "forts": forts,
        "binance_perps": binance_perps,
        "liquidations": live_ws_stream.recent_liquidations(limit=25),
        "bonds": bonds,
        "statarb": statarb,
    }
    with _CACHE_LOCK:
        _OVERVIEW_CACHE["overview"] = (now_s, payload)
    return payload
