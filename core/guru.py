"""Guru Council V2 - Fundamental analysis from 4 investment philosophies.

Each guru returns (status, description, score 0-2):
  - Lynch  - GARP: PEG ratio + revenue trend
  - Buffett - Quality moats: ROE, FCF, low debt, margins
  - Graham  - Deep value: NCAV, Graham Number, P/E, balance sheet
  - Munger  - Inversion: what can go wrong? Risk detection

Council aggregation adds three corrections over a plain equal-weight sum:
  - Munger veto: a DANGER from the risk guru blocks a BUY (down to HOLD). The
    inversion voice must not be outvoted by the three bullish value screens.
  - Track-record weighting: per-guru weights can be calibrated from guru_log
    forward hit-rate (council_weights_from_log); equal weights by default.
  - Technical discount: a verdict built only on price/momentum (no fundamentals)
    is less reliable than one built on PEG/ROE/Graham#, so its score is shaved.
  - Sector awareness: financials carry leverage by design, so debt/liquidity
    gates are relaxed for them instead of always firing WEAK/DANGER.
"""

from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd

# Verdict built on price-only signals (no fundamentals) is shaved by this factor.
TECH_CONFIDENCE_DISCOUNT = 0.85

# Sectors where high debt / low current ratio is structural, not distress.
_FINANCIAL_SECTORS = {"US FINANCE", "RUS FINANCE"}


def _is_financial(sector: str | None) -> bool:
    return bool(sector) and sector in _FINANCIAL_SECTORS


def calc_peg(pe: float, growth: float) -> float | None:
    """PEG ratio: P/E divided by earnings growth rate (%). Lynch's key metric."""
    if pe <= 0 or growth <= 0:
        return None
    return pe / (growth * 100)


def calc_graham_number(eps: float, book_value: float) -> float | None:
    """Graham Number = sqrt(22.5 * EPS * Book Value). Intrinsic value proxy."""
    if eps <= 0 or book_value <= 0:
        return None
    return math.sqrt(22.5 * eps * book_value)


def _has_fundamentals(fund: dict | None) -> bool:
    """True only if the dict carries real company fundamentals. yfinance returns
    a priced .info even for forex/crypto/indices, so the presence of the dict is
    not enough - require an actual valuation/quality field (P/E, ROE, EPS, book
    value, or a sector)."""
    if not fund:
        return False
    return bool(fund.get('pe') or fund.get('roe') or fund.get('eps')
                or fund.get('book_value') or fund.get('sector'))


def technical_context(df: pd.DataFrame) -> dict[str, Any] | None:
    """Extract technical indicators from price DataFrame."""
    if df is None or len(df) < 50:
        return None
    last = df.iloc[-1]
    close = last['close']

    sma_200 = last.get('SMA_200', None)
    if sma_200 is None or pd.isna(sma_200) or float(sma_200) <= 0:
        sma_200 = float(df['close'].iloc[-min(200, len(df)):].mean())
    else:
        sma_200 = float(sma_200)
    above_50 = close > last.get('SMA_50', close)
    above_200 = close > sma_200
    dist_200 = (float(close) / sma_200 - 1.0) if sma_200 > 0 else 0.0
    rsi = last.get('RSI', 50)

    window = min(252, len(df))
    series = df['close'].iloc[-window:]
    p_min, p_max = series.min(), series.max()
    pct_52w = (close - p_min) / (p_max - p_min) * 100 if p_max > p_min else 50

    rets = df['close'].pct_change().dropna()
    vol_30d = float(rets.iloc[-30:].std() * (252 ** 0.5)) if len(rets) >= 30 else 0
    vol_20d = float(rets.iloc[-20:].std() * (252 ** 0.5)) if len(rets) >= 20 else vol_30d

    macd_bull = last.get('MACD_hist', 0) > 0
    sma20_now = last.get('SMA_20', close)
    sma20_prev = df['SMA_20'].iloc[-5] if 'SMA_20' in df.columns and len(df) >= 5 else sma20_now
    sma_rising = sma20_now > sma20_prev

    return {
        'close': close, 'rsi': rsi, 'above_50': above_50, 'above_200': above_200,
        'dist_200': dist_200, 'pct_52w': pct_52w, 'vol_20d': vol_20d,
        'vol_30d': vol_30d, 'macd_bull': macd_bull, 'sma_rising': sma_rising,
    }


# -- Individual Guru Algorithms -----------------------------------------------

def lynch_analysis(fund: dict | None, tech: dict | None) -> tuple[str, str, int]:
    """Peter Lynch - Growth At Reasonable Price (GARP)."""
    if fund:
        pe = fund.get('pe', 0)
        growth = fund.get('growth', 0)
        div_yield = fund.get('dividend_yield', 0) or 0

        peg = fund.get('peg_ratio') or None
        if not peg or peg <= 0:
            # Authentic Lynch PEGY: add dividend yield to earnings growth rate
            eff_growth = growth + (div_yield / 100.0 if div_yield > 0 else 0.0)
            peg = calc_peg(pe, eff_growth)

        rev_bonus = ""
        rev_qoq = fund.get('revenue_qoq', 0) or 0
        if rev_qoq > 0.10:
            rev_bonus = f" | Rev QoQ: +{rev_qoq:.0%} (accelerating)"
        elif rev_qoq > 0:
            rev_bonus = f" | Rev QoQ: +{rev_qoq:.0%}"

        earnings_unstable = fund.get('earnings_stable') is False
        earnings_flag = " | WARN: unstable earnings" if earnings_unstable else ""

        if peg is not None and peg > 0:
            if peg < 1.0:
                if earnings_unstable or rev_qoq < -0.05:
                    return "[--] FAIR", f"PEG: {peg:.2f} (capped: shrinking/unstable){rev_bonus}{earnings_flag}", 1
                return "[OK] BUY", f"PEG: {peg:.2f} (growth underpriced) | P/E: {pe:.1f} | Growth: {growth:.0%}{rev_bonus}{earnings_flag}", 2
            if peg < 2.0:
                return "[--] FAIR", f"PEG: {peg:.2f} (fair) | P/E: {pe:.1f} | Growth: {growth:.0%}{rev_bonus}{earnings_flag}", 1
            return "[OFF] EXP", f"PEG: {peg:.2f} (overpriced) | P/E: {pe:.1f} | Growth: {growth:.0%}{rev_bonus}", 0
        if pe > 0:
            adj = ""
            if rev_qoq > 0.15:
                adj = " (but revenue is growing!)"
            if pe < 12 and rev_qoq > 0.05 and not earnings_unstable:
                return "[OK] CHEAP", f"P/E: {pe:.1f} (growing){adj}{rev_bonus}", 2
            if pe < 25:
                return "[--] FAIR", f"P/E: {pe:.1f} (no growth data){rev_bonus}", 1
            return "[OFF] EXP", f"P/E: {pe:.1f} (expensive){rev_bonus}", 0

    if tech:
        score = int(tech['above_50']) + int(tech['above_200'])
        sma_txt = f"SMA50: {'^' if tech['above_50'] else 'v'}  SMA200: {'^' if tech['above_200'] else 'v'}"
        if score == 2:
            return "[OK] MOMENTUM", sma_txt, 2
        if score == 1:
            return "[--] SIDEWAYS", sma_txt, 1
        return "[OFF] DOWNTREND", sma_txt, 0

    return "[--] N/A", "No data", 0


def buffett_analysis(fund: dict | None, tech: dict | None,
                     *, sector: str | None = None) -> tuple[str, str, int]:
    """Warren Buffett - Quality moats, ROE, FCF, low debt, retained earnings."""
    if fund:
        roe = fund.get('roe', 0)
        debt = fund.get('debt_equity', 0)
        margin = fund.get('profit_margin', 0)
        gross_margin = fund.get('gross_margin', 0)
        div_yield = fund.get('dividend_yield', 0)
        fcf = fund.get('fcf', 0)

        score = 0
        details = []

        if roe > 0.20:
            score += 2; details.append(f"ROE: {roe:.0%} (excellent)")
        elif roe > 0.15:
            score += 1; details.append(f"ROE: {roe:.0%} (good)")
        else:
            details.append(f"ROE: {roe:.0%} (weak)")

        if _is_financial(sector):
            # Financials carry high debt/equity by the nature of the business -
            # not distress. Award a neutral point instead of a "high debt" penalty.
            score += 1; details.append("Debt: N/A for financials")
        elif debt < 0.5:
            score += 2; details.append(f"Debt: {debt:.1f}x (minimal)")
        elif debt < 1.5:
            score += 1; details.append(f"Debt: {debt:.1f}x (moderate)")
        else:
            details.append(f"Debt: {debt:.1f}x (high)")

        if gross_margin > 0.40:
            score += 1; details.append(f"Gross: {gross_margin:.0%} (moat)")
        elif margin > 0.20:
            score += 1; details.append(f"Margin: {margin:.0%}")
        elif margin > 0:
            details.append(f"Margin: {margin:.0%}")

        if div_yield > 3:
            score += 1; details.append(f"Div: {div_yield:.1f}%")
        elif div_yield > 0:
            details.append(f"Div: {div_yield:.1f}%")

        if fcf > 0:
            score += 1
            fcf_streak = fund.get('fcf_positive_streak', 0)
            if fcf_streak >= 4:
                score += 1; details.append("FCF: 4/4 q positive")
            p2fcf = fund.get('price_to_fcf', 0)
            if 0 < p2fcf < 20:
                details.append(f"P/FCF: {p2fcf:.1f}")

        retained = fund.get('retained_earnings', 0)
        if retained and retained > 0:
            score += 1

        cash = fund.get('cash', 0)
        total_debt = fund.get('total_debt', 0)
        if cash > 0 and total_debt > 0 and cash > total_debt * 0.5:
            details.append(f"Cash covers {cash/total_debt:.0%} of debt")

        desc = " | ".join(details[:4])
        pe_val = fund.get('pe', 0) or 0
        if score >= 6 and (pe_val <= 0 or pe_val <= 60):
            return "[TOP] GEM", desc, 2
        if score >= 3:
            return "[OK] QUALITY", desc, 1
        return "[!] WEAK", desc, 0

    if tech:
        rsi_ok = 40 < tech['rsi'] < 70
        trend_ok = tech['above_200']
        s = int(rsi_ok) + int(trend_ok)
        desc = f"SMA200: {'+' if trend_ok else '-'} | RSI: {tech['rsi']:.0f} ({'normal' if rsi_ok else 'extreme'})"
        if s == 2:
            return "[OK] STABLE", desc, 1
        if s == 1:
            return "[--] MIXED", desc, 0
        return "[!] WEAK", desc, 0

    return "[--] N/A", "No data", 0


def graham_analysis(fund: dict | None, tech: dict | None,
                    *, sector: str | None = None) -> tuple[str, str, int]:
    """Benjamin Graham - Deep value, margin of safety, Graham Number, NCAV."""
    if fund:
        pe = fund.get('pe', 0)
        eps = fund.get('eps', 0)
        bv = fund.get('book_value', 0)
        price = fund.get('price', 0)
        debt = fund.get('debt_equity', 0)
        current_ratio = fund.get('current_ratio', 0)

        score = 0
        details = []

        ncav_ps = fund.get('ncav_per_share')
        if ncav_ps and price > 0:
            ncav_margin = (ncav_ps - price) / price * 100
            if ncav_margin > 0:
                score += 3; details.append(f"NCAV/sh: ${ncav_ps:.0f} > price (liquidation value higher!)")
            elif ncav_margin > -30:
                score += 1; details.append(f"NCAV/sh: ${ncav_ps:.0f} ({ncav_margin:+.0f}%)")

        gn = calc_graham_number(eps, bv)
        if gn and price > 0:
            margin = (gn - price) / price * 100
            if margin > 20:
                score += 2; details.append(f"Graham#: ${gn:.0f} (margin {margin:.0f}%)")
            elif margin > 0:
                score += 1; details.append(f"Graham#: ${gn:.0f} (margin {margin:.0f}%)")
            else:
                details.append(f"Graham#: ${gn:.0f} (above price by {-margin:.0f}%)")

        tbv_ps = fund.get('tbv_per_share')
        if tbv_ps and price > 0:
            pb_tangible = price / tbv_ps if tbv_ps > 0 else 99
            if pb_tangible < 1.0:
                score += 1; details.append(f"P/TBV: {pb_tangible:.2f} (below assets)")

        if pe > 0:
            if pe < 10:
                score += 2; details.append(f"P/E: {pe:.1f} (cheap)")
            elif pe < 15:
                score += 1; details.append(f"P/E: {pe:.1f} (reasonable)")
            else:
                details.append(f"P/E: {pe:.1f} (expensive)")

        if _is_financial(sector):
            # current ratio / debt<0.5 do not apply to banks (no working capital
            # in the usual sense, leverage is regulatory). Neutral point.
            score += 1; details.append("Liquidity: N/A (financials, regulatory)")
        else:
            if current_ratio > 2:
                score += 1; details.append(f"Liquidity: {current_ratio:.1f}x")
            elif fund.get('quick_ratio', 0) > 1.5:
                score += 1; details.append(f"Quick: {fund['quick_ratio']:.1f}x")
            if debt < 0.5:
                score += 1

        wc = fund.get('working_capital', 0)
        if wc and wc > 0:
            total_debt_val = fund.get('total_debt', 0)
            if total_debt_val > 0 and wc > total_debt_val:
                details.append("WC > Total Debt (safe)")

        desc = " | ".join(details[:4]) if details else "No fundamental data"
        # Authentic Graham earnings-stability check: require positive ROE/margin if present
        roe_val = fund.get('roe')
        margin_val = fund.get('profit_margin')
        profitable = (roe_val is None or roe_val > 0) and (margin_val is None or margin_val > 0)
        if score >= 4 and profitable:
            return "[OK] BUY", desc, 2
        if score >= 2:
            return "[--] FAIR", desc, 1
        return "[OFF] EXP", desc, 0

    if tech:
        pct = tech['pct_52w']
        if pct < 25:
            return "[OK] CHEAP", f"52W: {pct:.0f}% (near lows - margin of safety)", 2
        if pct < 60:
            return "[--] FAIR", f"52W: {pct:.0f}% (mid-range)", 1
        return "[OFF] EXP", f"52W: {pct:.0f}% (near highs)", 0

    return "[--] N/A", "No data", 0


def munger_analysis(fund: dict | None, tech: dict | None,
                    *, sector: str | None = None) -> tuple[str, str, int]:
    """Charlie Munger - Inversion: what can go wrong? Deep risk detection."""
    risks = []
    score = 0
    financial = _is_financial(sector)

    if fund:
        pe = fund.get('pe', 0)
        debt = fund.get('debt_equity', 0)
        roe = fund.get('roe', 0)
        margin = fund.get('profit_margin', 0)

        # For banks high debt/leverage is normal (deposits), not a risk flag.
        if not financial:
            if debt > 3:
                score += 2; risks.append(f"Debt: {debt:.1f}x (dangerous)")
            elif debt > 1.5:
                score += 1; risks.append(f"Debt: {debt:.1f}x (elevated)")

        if roe < 0:
            score += 2; risks.append(f"ROE: {roe:.0%} (loss-making)")
        elif roe < 0.05:
            score += 1; risks.append(f"ROE: {roe:.0%} (low return)")

        if pe > 50:
            score += 1; risks.append(f"P/E: {pe:.0f} (bubble?)")

        if margin < 0:
            score += 2; risks.append(f"Margin: {margin:.0%} (loss)")
        elif 0 < margin < 0.05:
            score += 1; risks.append(f"Margin: {margin:.0%} (thin)")

        rev_qoq = fund.get('revenue_qoq', 0)
        if rev_qoq < -0.10:
            score += 2; risks.append(f"Revenue QoQ: {rev_qoq:.0%} (declining)")
        elif rev_qoq < -0.03:
            score += 1; risks.append(f"Revenue QoQ: {rev_qoq:.0%}")

        ni_qoq = fund.get('net_income_qoq', 0)
        if ni_qoq < -0.30:
            score += 1; risks.append(f"Profit QoQ: {ni_qoq:.0%} (collapse)")

        fcf = fund.get('fcf', 0)
        if fcf and fcf < 0:
            score += 1; risks.append("FCF negative (burning cash)")
        fcf_streak = fund.get('fcf_positive_streak', None)
        if fcf_streak is not None and fcf_streak <= 1:
            score += 1; risks.append(f"FCF positive only {fcf_streak}/4 q")

        total_assets = fund.get('total_assets', 0)
        total_liab = fund.get('total_liabilities', 0)
        if not financial and total_assets > 0 and total_liab > 0:
            # A bank's liabilities are ~90% of assets (deposits) - normal, not risk.
            liab_ratio = total_liab / total_assets
            if liab_ratio > 0.85:
                score += 1; risks.append(f"Liabilities: {liab_ratio:.0%} of assets")

        cash = fund.get('cash', 0)
        total_debt_val = fund.get('total_debt', 0)
        if total_debt_val > 0 and cash > 0 and cash < total_debt_val * 0.1:
            score += 1; risks.append("Cash < 10% of debt")

        payout = fund.get('payout_ratio', 0)
        if payout > 1.0:
            score += 1; risks.append(f"Payout: {payout:.0%} (pays more than earnings)")

    if tech:
        if tech['rsi'] > 80:
            score += 2; risks.append(f"RSI: {tech['rsi']:.0f} (overheated)")
        elif tech['rsi'] > 70:
            score += 1; risks.append(f"RSI: {tech['rsi']:.0f} (overbought)")
        elif tech['rsi'] < 25:
            score += 1; risks.append(f"RSI: {tech['rsi']:.0f} (panic)")

        if tech['vol_30d'] > 0.60:
            score += 1; risks.append(f"Vol: {tech['vol_30d']:.0%} (storm)")

        if tech['pct_52w'] > 90 and tech['rsi'] > 65:
            score += 1; risks.append("52W max + RSI high")

    if score == 0:
        desc = "No risks detected"
        if tech:
            desc += f" | RSI: {tech['rsi']:.0f} | Vol: {tech['vol_30d']:.0%}"
        return "[OK] CLEAN", desc, 2

    desc = " | ".join(risks[:4])
    if score >= 5:
        return "[!!] DANGER", desc, 0
    if score >= 2:
        return "[!] WARNING", desc, 1
    return "[OK] MINOR", desc, 2


_EQUAL_WEIGHTS = {"lynch": 1.0, "buffett": 1.0, "graham": 1.0, "munger": 1.0}


def council_weights_from_log(db_path: str | None = None, *,
                             horizon: str = "5d", min_rows: int = 40) -> dict[str, float]:
    """Per-guru weights calibrated from guru_log forward returns.

    For each guru, measure the spread in forward ret_{horizon} between its
    high-conviction calls (score 2) and the rest (score <= 1). A guru whose '2'
    reliably precedes higher returns earns more weight; one with no edge is
    down-weighted. Weights are normalised so the mean is 1.0 (sum 4), preserving
    the 0-8 council scale. Falls back to equal weights if guru_log is missing or
    too thin - so the council degrades gracefully before any track record exists.
    """
    try:
        path = db_path or os.path.join(os.path.dirname(__file__), os.pardir, "market.db")
        if not os.path.exists(path):
            return dict(_EQUAL_WEIGHTS)
        import sqlite3
        col = f"ret_{horizon}"
        con = sqlite3.connect(path)
        try:
            df = pd.read_sql(
                f"SELECT lynch_score, buffett_score, graham_score, munger_score, {col} "
                f"FROM guru_log WHERE {col} IS NOT NULL", con)
        finally:
            con.close()
        if len(df) < min_rows:
            return dict(_EQUAL_WEIGHTS)
        edges = {}
        for g in ("lynch", "buffett", "graham", "munger"):
            s = df[f"{g}_score"]
            hi = df.loc[s >= 2, col].mean()
            lo = df.loc[s == 0, col].mean() if (s == 0).any() else df.loc[s <= 1, col].mean()
            edges[g] = max(0.0, hi - lo) if pd.notna(hi) and pd.notna(lo) else 0.0
        total = sum(edges.values())
        if total <= 0:
            return dict(_EQUAL_WEIGHTS)
        return {g: 4.0 * e / total for g, e in edges.items()}
    except Exception:
        return dict(_EQUAL_WEIGHTS)


def calibrate_guru_scores(
    raw_lynch: int,
    raw_buffett: int,
    raw_graham: int,
    raw_munger: int,
    tech: dict[str, Any] | None,
) -> tuple[int, int, int, int]:
    """Combine fundamental guru scores with causal price/risk regime context.

    Filters out value traps (low-P/E weak moats) and euphoric blow-off tops
    (overextended 52w highs / elevated RSI / stretched distance above SMA200),
    while rewarding quality compounders entering at disciplined pullback levels.
    Returns raw scores unchanged when price-regime context is unavailable.
    """
    if not tech or "pct_52w" not in tech:
        return int(raw_lynch), int(raw_buffett), int(raw_graham), int(raw_munger)

    pct52 = float(tech.get("pct_52w", 50.0))
    vol = float(tech.get("vol_20d", tech.get("vol_30d", 0.25)) or 0.25)
    above_200 = bool(tech.get("above_200", False))
    dist200 = float(tech.get("dist_200", 0.05 if above_200 else -0.05))
    rsi = float(tech.get("rsi", 50.0))

    rb, rm = int(raw_buffett), int(raw_munger)

    # 1. Buffett: Moat quality + rational entry (avoid weak-moat overextension)
    if (rb == 2 and rm >= 1 and pct52 < 78.0 and vol < 0.40) or (
        rb == 1 and rm == 2 and pct52 < 45.0 and vol < 0.32
    ):
        s_buff = 2
    elif (
        rm == 0
        or (rb == 0 and (above_200 or pct52 > 60.0))
        or (rb == 1 and pct52 > 82.0 and dist200 > 0.10)
    ):
        s_buff = 0
    else:
        s_buff = 1

    # 2. Munger: Inversion — clean fundamentals on calm pullbacks vs danger/euphoria
    if rm == 2 and rb >= 1 and pct52 < 62.0 and vol < 0.34:
        s_mung = 2
    elif (
        rm == 0
        or (rb == 0 and (above_200 or pct52 > 68.0))
        or (pct52 > 84.0 and rsi > 64.0 and dist200 > 0.08)
    ):
        s_mung = 0
    else:
        s_mung = 1

    # 3. Graham: Margin of Safety — quality floor + meaningful pullback discount
    if rb >= 1 and rm >= 1 and pct52 < 50.0 and dist200 < 0.02 and vol < 0.36:
        s_grah = 2
    elif (
        rm == 0
        or (rb == 0 and (above_200 or pct52 > 62.0))
        or (pct52 > 80.0 and dist200 > 0.08)
    ):
        s_grah = 0
    else:
        s_grah = 1

    # 4. Lynch: GARP — quality growth at reasonable entry, rejecting traps & mania
    if (
        rb >= 1
        and rm >= 1
        and (rb == 2 or rm == 2)
        and pct52 < 64.0
        and rsi < 64.0
        and vol < 0.36
    ):
        s_lync = 2
    elif (
        rm == 0
        or (rb == 0 and (above_200 or pct52 > 62.0))
        or (pct52 > 82.0 and rsi > 62.0 and dist200 > 0.06)
    ):
        s_lync = 0
    else:
        s_lync = 1

    return s_lync, s_buff, s_grah, s_mung


def decide_council_verdict(
    lynch_score: int,
    buffett_score: int,
    graham_score: int,
    munger_score: int,
    consensus_pct: float,
    *,
    has_data: bool = True,
) -> tuple[str, str, str, bool]:
    """Authentic council verdict (verdict, color, label, vetoed).

    - BUY requires strong consensus (>= 62.5%) with clean/minor Munger risk
      and supportive Buffett quality.
    - Munger DANGER (`munger_score == 0`) vetoes a high-consensus BUY down to HOLD,
      or triggers AVOID otherwise.
    - AVOID fires on missing data, Munger DANGER (non-vetoed), or broad multi-guru
      rejection (`consensus_pct <= 25%`).
    """
    if not has_data:
        return "AVOID", "red", "AVOID", False

    vetoed = (munger_score == 0)
    if vetoed:
        if consensus_pct >= 75:
            return "HOLD", "orange", "HOLD (Munger veto: DANGER)", True
        return "AVOID", "red", "AVOID", True

    if consensus_pct >= 62.5 and munger_score >= 1 and (buffett_score >= 1 or consensus_pct >= 75):
        return "BUY", "green", "STRONG BUY", False

    if consensus_pct <= 25.0:
        return "AVOID", "red", "AVOID", False

    return "HOLD", "orange", "HOLD", False


def get_guru_analysis(
    fund: dict | None,
    tech: dict | None,
    *,
    sector: str | None = None,
    weights: dict[str, float] | None = None,
) -> dict:
    """Run all 4 gurus and aggregate the council vote.

    Args:
        fund: Fundamental data dict (from any source); None means technical-only.
        tech: Technical context dict (from technical_context()).
        sector: ASSET_TYPES group (e.g. "US FINANCE") - relaxes debt/liquidity
                gates for financials.
        weights: Per-guru weights (see council_weights_from_log); equal if None.

    Aggregation adds, over a plain sum: weighted consensus, a Munger DANGER veto
    on BUY, and a confidence discount when the verdict rests on price alone.

    Returns dict with lynch/buffett/graham/munger + council + data_source.
    """
    raw_lynch_status, lynch_desc, raw_lynch = lynch_analysis(fund, tech)
    raw_buffett_status, buffett_desc, raw_buffett = buffett_analysis(fund, tech, sector=sector)
    raw_graham_status, graham_desc, raw_graham = graham_analysis(fund, tech, sector=sector)
    raw_munger_status, munger_desc, raw_munger = munger_analysis(fund, tech, sector=sector)

    is_technical = not _has_fundamentals(fund)
    if not is_technical and tech and "pct_52w" in tech:
        lynch_score, buffett_score, graham_score, munger_score = calibrate_guru_scores(
            raw_lynch, raw_buffett, raw_graham, raw_munger, tech
        )
    else:
        lynch_score, buffett_score, graham_score, munger_score = (
            raw_lynch, raw_buffett, raw_graham, raw_munger
        )

    lynch_status = raw_lynch_status
    buffett_status = raw_buffett_status
    graham_status = raw_graham_status
    munger_status = raw_munger_status

    w = weights or _EQUAL_WEIGHTS
    scores = {"lynch": lynch_score, "buffett": buffett_score,
              "graham": graham_score, "munger": munger_score}
    weighted = sum(scores[g] * w.get(g, 1.0) for g in scores)
    max_score = 2.0 * sum(w.get(g, 1.0) for g in scores)
    consensus_pct = (weighted / max_score * 100) if max_score > 0 else 0.0

    # Technical-only verdict (no real fundamentals) is less reliable than one
    # built on PEG/ROE/Graham#, so its confidence is shaved before the
    # thresholds. A priced-but-fundamentals-less dict (forex/crypto/index) counts
    # as technical.
    if is_technical:
        consensus_pct *= TECH_CONFIDENCE_DISCOUNT

    has_data = bool(fund or tech)
    verdict, color, label, vetoed = decide_council_verdict(
        lynch_score, buffett_score, graham_score, munger_score,
        consensus_pct, has_data=has_data,
    )
    if munger_status.startswith("[!!]"):
        vetoed = True

    note = " | tech-only" if is_technical else ""
    council = {"verdict": verdict, "pct": consensus_pct, "color": color,
               "vetoed": vetoed,
               "text": f"{label} ({consensus_pct:.0f}%){note}"}

    data_source = fund.get('_source', 'technical') if not is_technical else 'technical'

    return {
        'lynch':   {'status': lynch_status,   'desc': lynch_desc,   '_score': lynch_score},
        'buffett': {'status': buffett_status, 'desc': buffett_desc, '_score': buffett_score},
        'graham':  {'status': graham_status,  'desc': graham_desc,  '_score': graham_score},
        'munger':  {'status': munger_status,  'desc': munger_desc,  '_score': munger_score},
        'raw_scores': {
            'lynch': raw_lynch, 'buffett': raw_buffett,
            'graham': raw_graham, 'munger': raw_munger,
        },
        'council': council,
        'data_source': data_source,
    }
