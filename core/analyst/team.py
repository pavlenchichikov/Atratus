"""A team of specialists behind the analyst's verdict.

Each specialist reads only its slice of the dossier, may ask only for its own
tools, and returns a LEAN, not a verdict: {"lean", "strength", "findings",
"evidence"}. The lead then judges with the whole dossier plus the reports,
through agent.judge, so parsing, tools, critic and storage are the solo path's.
Every lean is logged (analyst_team_log) so each role's hit rate is measured on
its own: a role that carries nothing shows up as a coin flip beside the others.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from core.analyst import tools
from core.analyst.agent import _first_json_object, plain

SPECIALISTS = ("macro", "fundamental", "technical", "news")
LEANS = ("up", "down", "flat")
COMMON = ("asset", "date", "close", "atr", "ret_1", "ret_5", "ret_20")
ROLE_FIELDS = {
    "macro": ("policy_rate", "policy_rate_bank", "policy_rate_direction",
              "policy_rate_prev", "policy_rate_days_since_change", "vix_level",
              "vix_chg_20", "benchmark", "benchmark_ret_1", "benchmark_ret_20",
              "breadth_above_sma50_pct", "breadth_positive_20d_pct",
              "cross_asset_corr", "cross_asset_corr_label", "macro_events",
              "beta", "beta_1y", "corr_to_benchmark_60", "regime_trend",
              "regime_vol", "regime_momentum"),
    "fundamental": ("pe", "pb", "ps", "ev_ebitda", "ebitda_margin", "debt_ebitda",
                    "roe", "roa", "nim", "div_yield", "div_yield_pref",
                    "ex_dividend_date", "market_cap", "float_shares", "short_ratio",
                    "next_earnings", "fundamentals_asof", "industry", "sector"),
    "technical": ("atr_pct", "atr_vs_90d", "atr_to_high_20", "atr_to_low_20",
                  "clv_1", "high_20", "low_20", "drawdown_60", "vol_20", "vol_20_vs_60",
                  "vol_1y", "streak_days", "rsi_14", "range_atr", "gap_open",
                  "volume_vs_20", "turnover", "off_52w_high", "max_dd_1y",
                  "ret_60", "ret_1y", "ret_ytd", "sector_momentum", "sector_trend",
                  "regime_trend", "regime_vol", "regime_momentum"),
    "news": ("headlines", "news_publishers", "next_earnings", "sector", "industry"),
}
ROLE_TOOLS = {
    "macro": ("macro_series", "compare"),
    "fundamental": ("company_financials", "insider_filings"),
    "technical": ("price_history", "sector_peers"),
    "news": ("news_search", "attention"),
}
ROLE_BRIEF = {
    "macro": "rates, volatility, the benchmark and the market around this asset",
    "fundamental": "the company's valuation, profitability, balance sheet and calendar",
    "technical": "price action, trend, volatility and volume of this asset itself",
    "news": "what is being reported about this asset, across publishers",
}


def slice_dossier(dossier, role):
    keep = COMMON + ROLE_FIELDS[role]
    return {k: dossier.get(k) for k in keep if k in dossier}


def _filled(v):
    return v not in (None, [], "", {}, 0)


def has_material(dossier, role, today=None):
    """False when the role has nothing to read and no tool that applies."""
    if any(_filled(dossier.get(k)) for k in ROLE_FIELDS[role]):
        return True
    return bool(tools.available(today, dossier.get("asset"), only=ROLE_TOOLS[role]))


def parse_report(text, allowed):
    """A validated report, or None. Unknown evidence names are dropped; a report
    left with no evidence is rejected, as a judgment is."""
    data = _first_json_object(text or "")
    if not isinstance(data, dict) or data.get("lean") not in LEANS:
        return None
    if data.get("strength") not in (1, 2, 3, 4, 5):
        return None
    evidence = [e for e in (data.get("evidence") or [])
                if isinstance(e, str) and e in allowed]
    if not evidence:
        return None
    findings = [plain(str(f))[:300] for f in (data.get("findings") or [])][:5]
    return {"lean": data["lean"], "strength": int(data["strength"]),
            "findings": findings, "evidence": evidence}


SPECIALIST_PROMPT = (
    "You are the %(role)s specialist on an analysis team, looking at %(brief)s. "
    "Other specialists cover everything else; stay in your lane. Below is what "
    "you have. Say which way it leans over %(span)s.\n\n%(facts)s\n\n"
    "Return STRICT JSON: {\"lean\": \"up|down|flat\", \"strength\": 1-5, "
    "\"findings\": [\"up to five short facts that drive the lean\"], "
    "\"evidence\": [\"names of the fields above you used\"]}\n"
    "No price targets, no percentages, nobody else's opinion.%(menu)s\n")

MAX_TRIES = 2


def consult(role, dossier, call, today=None, tool_calls=None, horizon=1, on_reject=None):
    """One specialist's report, or None after MAX_TRIES unusable answers.
    TerminalCallError / ProviderUnavailable propagate: the run must stop."""
    from core.analyst.agent import _span
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    facts = slice_dossier(dossier, role)
    own = ROLE_TOOLS[role]
    menu = (tools.spec_lines(today, dossier.get("asset"), only=own)
            if tool_calls is not None and tools.max_calls() else "")
    prompt = SPECIALIST_PROMPT % {
        "role": role, "brief": ROLE_BRIEF[role],
        "span": _span(horizon, dossier.get("asset")),
        "facts": json.dumps(facts, indent=2, ensure_ascii=True), "menu": menu}
    extra, rounds, tries = "", (tools.max_rounds() if menu else 0), 0
    allowed = set(facts)
    while tries < MAX_TRIES:
        try:
            answer = call(prompt + extra)
        except (TerminalCallError, ProviderUnavailable):
            raise
        except Exception as exc:
            tries += 1
            if on_reject is not None:
                on_reject("%s: call failed: %s" % (role, exc))
            continue
        if rounds > 0:
            reqs = [r for r in tools.parse_requests(_first_json_object(answer or ""))
                    if r["tool"] in own][:tools.max_calls()]
            if reqs:
                rounds -= 1
                for req in reqs:
                    entry = tools.call(req, asset=dossier.get("asset"), today=today)
                    entry["role"] = role
                    tool_calls.append(entry)
                    # A finding from a tool result has no dossier field name, so
                    # the tool's own name counts as evidence.
                    allowed.add(req["tool"])
                    extra += "\n\nYou asked for %s and received:\n%s\n" % (
                        req["tool"], json.dumps(entry.get("result", entry.get("error")),
                                                ensure_ascii=True)[:1800])
                extra += "Now return the report JSON.\n"
                continue
        report = parse_report(answer, allowed)
        if report is not None:
            return report
        tries += 1
        if on_reject is not None:
            on_reject("%s: unusable report" % role)
    return None


def _role_track_record(today=None):
    """Historical hit rate per specialist role strictly resolved before `today`."""
    try:
        from core.analyst import score, store
        from core.analyst.project_tools import _resolved_before

        trows = store.team_scored_rows()
        if today:
            trows = [
                r for r in trows
                if (r.get("date") or "") < str(today)[:10]
                and _resolved_before(r["asset"], r["date"], r.get("horizon") or 1, str(today)[:10])
            ]
        return score.by_role(trows)
    except Exception:
        return {}


def _reports_text(reports, role_stats=None):
    stats = role_stats or {}
    lines = ["", "", "Your specialists reported (a skipped role had nothing usable):"]
    tally = {"up": 0, "down": 0, "flat": 0}
    for r in reports:
        if r.get("skipped"):
            lines.append("  %s: skipped (%s)" % (r["role"], r["skipped"]))
        else:
            lean = r.get("lean", "flat")
            if lean in tally:
                tally[lean] += 1
            st = stats.get(r["role"]) or {}
            hist = (" [historical hit %.0f%% on n=%d]" % (st["hit"] * 100, st["n"])
                    if st.get("hit") is not None and (st.get("n") or 0) >= 3 else "")
            lines.append("  %s%s: %s" % (r["role"], hist, json.dumps(
                {k: r[k] for k in ("lean", "strength", "findings")}, ensure_ascii=True)))
    lines.append("Team tally: %d up, %d down, %d flat. Weight roles with stronger historical hit rates "
                 "more heavily; when roles conflict, default to flat or low conviction (1-2)."
                 % (tally["up"], tally["down"], tally["flat"]))
    return "\n".join(lines) + "\n"


def _apply_team_conviction_guardrail(judgment, reports):
    """Prevent unsupported high conviction when specialists conflict or do not confirm."""
    if not judgment or judgment.get("direction") not in ("up", "down"):
        return judgment
    active = [r for r in reports if not r.get("skipped") and r.get("lean") in ("up", "down")]
    if not active:
        return judgment
    direction = judgment["direction"]
    agree = sum(1 for r in active if r["lean"] == direction)
    oppose = sum(1 for r in active if r["lean"] != direction)
    conv = int(judgment.get("conviction") or 1)
    if conv >= 4 and (agree < 2 or oppose > 0):
        conv = 3
    if oppose >= agree and oppose > 0 and conv > 2:
        conv = 2
    if conv != judgment.get("conviction"):
        judgment = dict(judgment)
        judgment["conviction"] = conv
    return judgment


def run_team(dossier, lead_call, call_for, horizon=1, depth="full", today=None,
             on_reject=None, tool_calls=None, notes=None, skills=None):
    """(the lead's judgment or None, one report per specialist)."""
    from core.analyst import agent, brains

    def _run_role(role):
        base = {"role": role, "brain": brains.label(role)}
        if not has_material(dossier, role, today):
            return {**base, "skipped": "nothing to read"}, []
        local_tc = [] if tool_calls is not None else None
        rep = consult(role, dossier, call_for(role), today=today,
                      tool_calls=local_tc, horizon=horizon, on_reject=on_reject)
        return ({**base, **rep} if rep else {**base, "skipped": "no usable report"}), (local_tc or [])

    if len(SPECIALISTS) > 1:
        with ThreadPoolExecutor(max_workers=len(SPECIALISTS), thread_name_prefix="analyst-team") as pool:
            results = list(pool.map(_run_role, SPECIALISTS))
    else:
        results = [_run_role(r) for r in SPECIALISTS]

    reports = []
    for rep, local_tc in results:
        reports.append(rep)
        if tool_calls is not None and local_tc:
            tool_calls.extend(local_tc)

    role_stats = _role_track_record(today=today)
    j = agent.judge(dossier, call=lead_call, depth=depth, horizon=horizon,
                    on_reject=on_reject, today=today, tool_calls=tool_calls,
                    notes=notes, reports_text=_reports_text(reports, role_stats=role_stats),
                    skills=skills)
    j = _apply_team_conviction_guardrail(j, reports)
    return j, reports
