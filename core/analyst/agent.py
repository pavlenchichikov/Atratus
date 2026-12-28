"""The LLM half of the analyst: dossier in, discrete judgment out.

The model never returns a percentage. It returns a cell of a small grid, and
core/analyst/calibrate.py turns that cell into a number using what the cell has
historically been worth. That is the only arrangement in which the analyst can
be corrected rather than merely scored: a free-form percentage is a different
answer every time and no bucket ever accumulates enough history to recalibrate.

Provider handling is deliberately absent. The caller injects `call`, exactly as
core/llm_proposer.py keeps its SDK imports inside its call functions, so this
module imports cleanly with no SDK present and every test runs offline.
"""

import json
import re

DIRECTIONS = ("up", "down", "flat")
CONVICTIONS = (1, 2, 3, 4, 5)
VOL_REGIMES = ("calm", "normal", "elevated")

MAX_ATTEMPTS = 2


def _first_json_object(text):
    """The first complete JSON object in a reply, or None.

    Not a regex. A greedy `\\{.*\\}` spans from the first brace to the last,
    so a model that appends an aside containing a brace, or returns two
    objects, produces one unparseable blob and its judgment is thrown away.
    raw_decode stops at the end of the first object and does not care what
    follows it.
    """
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


BRIEF_TAIL = (
    "Do NOT return a price, a target, or a percentage. Conviction 1 means "
    "barely a lean; 5 means you would stake the account on it. In the thesis, "
    "quote the numbers you actually used and say what would change your mind."
)


def _span(horizon, asset=None):
    """The window in words. A horizon counts exchange trading days (5 a week,
    20 a month) and crypto is asked about the same calendar span, so the model
    is told both the count and the calendar length it means."""
    from core.analyst.store import horizon_bars

    h = int(horizon)
    if h == 1:
        return "the next trading day"
    days = round(h * 7 / 5)
    if horizon_bars(asset, h) != h:
        return "the next %d days (crypto trades every day)" % days
    return ("the next %d trading days, about %d calendar days; weekend "
            "sessions do not count as trading days" % (h, days))


SESSION_SPAN = "the next trading session, from its open to its close"

# The intraday question (core/analyst/intraday.py). One call answers four
# things, each scored against its own baseline, because four calls would cost
# four times the wait on a local model for the same dossier.
SESSION_TAIL = (
    "\n\nThis is an INTRADAY question about the next session only.\n"
    "- direction is the move from the session's OPEN to its CLOSE. The overnight "
    "gap before it opens is NOT part of it.\n"
    "- gap is up|down|flat: where the session OPENS against the last close. It "
    "is recorded for the reader, not scored: nobody can trade at the last close "
    "once the gap has happened. us_last_session_ret is SP500's close-to-close "
    "move on the same date as this dossier.\n"
    "- vol_regime here is the session's high-low range, classed by "
    "session_range: calm below calm_below_pct, elevated above "
    "elevated_above_pct, normal between. har_class and har_typical_pct are what "
    "a volatility model (HAR) expects from the bars alone, and your call is "
    "scored AGAINST it. Differ from har_class only for a reason the bars do not "
    "carry (an event, news, a regime change) and name that reason in the thesis.\n"
    "- stand_aside is true|false: true when the session should not be traded at "
    "all, for example an event inside it (macro_events, next_earnings) or news "
    "that makes the range unpredictable. stand_aside_reason is one sentence.\n"
    "- session_plan is one or two sentences for someone trading this session: "
    "what to wait for, what to avoid, when to step aside. No prices.\n"
    'Add these keys to the JSON: "gap": "up|down|flat", "stand_aside": '
    'true|false, "stand_aside_reason": "one sentence", "session_plan": '
    '"one or two sentences".'
)


def prompt_for(dossier, depth="full", horizon=1, tool_menu="", session=False):
    """The judgment prompt. Carries the dossier and nothing else.

    `depth` buys substance with time, and on a local model the exchange rate is
    steep: measured on gemma4:12b over one asset, the brief form answered in
    637s with a 383-character thesis and the full form in 2189s with a
    1044-character one. That is 3.4 times the wall clock for 2.7 times the
    reasoning, which is worth it for one asset a person asked about and not
    worth it for a sweep of the whole watchlist.

    The numbered checklist is not decoration, it is what the model actually
    reads. Over the first 35 judgments, 16 of the 21 fields the checklist NAMES
    were cited as evidence, against 9 of the other 39 - and those nine mostly
    once each. The dossier grew by news, breadth, cross-asset correlation,
    regime, RSI, sector and the whole flow block in the 2026-08-31 session and
    this checklist did not, so 33 fields were being fetched over the network,
    rendered into the prompt and never read. A field nobody is told to use is a
    field nobody uses.

    Note what is absent: the ensemble's probability, signal, timing/shadow
    action - no channel of the model's own opinion reaches this prompt (see
    core/analyst/dossier.py's FORBIDDEN_KEYS, which is what actually
    enforces that). Nor does anyone else's verdict: no ratings, no guru
    council (2026-09-24). News does, spread across publishers.
    """
    return (
        "You are an independent market analyst. Below is everything known "
        "about one asset. Form your own view of "
        + (SESSION_SPAN if session else _span(horizon, dossier.get("asset"))) + ".\n\n"
        + json.dumps(dossier, indent=2, ensure_ascii=True)
        + "\n\nReturn STRICT JSON, no prose, with exactly these keys:\n"
          '{"direction": "up|down|flat", "conviction": 1-5, '
          '"vol_regime": "calm|normal|elevated", '
          '"key_risk": "the one thing most likely to make this wrong", '
          '"thesis": "six to ten sentences", '
          '"evidence": ["names of the fields above you actually used"]}\n'
        + "An evidence entry may also be the name of a tool you called, or an "
          'outside item you read: {"source": "<url or tool name>", "kind": '
          '"data|filing|statistic|price|news", "value": "<the number or fact>", '
          '"asof": "YYYY-MM-DD"}. Ratings, price targets, forecasts and '
          "consensus are refused by code, as are more than two stories from one "
          "publisher.\n"
        + (BRIEF_TAIL if depth == "brief" else
          "Do NOT return a price, a target, or a percentage. Conviction 1 "
          "means barely a lean; 5 means you would stake the account on it.\n"
          "The thesis is the part a person can argue with, so make it worth "
          "arguing with. Work through these in order, in prose rather than as "
          "a list:\n"
          "1. Where the price sits. Use atr_to_high_20 and atr_to_low_20, "
          "which are distances in this asset's own units of movement, and "
          "drawdown_60. Say whether the price is stretched or mid-range.\n"
          "2. What the move has been. Compare ret_5, ret_20 and ret_60 and say "
          "whether they agree. A short-term bounce inside a long decline is a "
          "different situation from a steady trend, and streak_days tells you "
          "which.\n"
          "3. What the volatility says. vol_20_vs_60 is current volatility "
          "against this asset's own recent norm, so a value near 1 means "
          "ordinary conditions for THIS asset regardless of the absolute "
          "number.\n"
          + ("4. What the fundamentals and the calendar add. pe, roe, "
             "div_yield, debt_ebitda, market_cap, beta and short_ratio are slow facts. "
             "Over %s they are part of the case rather than decoration, so "
             "weigh them instead of waving them off. ex_dividend_date, "
             "next_earnings and macro_events matter if they fall inside the "
             "window.\n" % _span(horizon, dossier.get("asset"))
             if int(horizon) > 1 else
             "4. What the fundamentals and the calendar add, if anything. "
             "pe, roe, div_yield, debt_ebitda, market_cap, beta and short_ratio are "
             "slow facts; say plainly when they are irrelevant to a one-day "
             "view rather than citing them for the sake of it. Two are NOT "
             "slow: ex_dividend_date, because a dividend gap looks exactly "
             "like a fall and is not one, and next_earnings. macro_events "
             "matters only if it is close.\n") +
          "4b. The rate everything is discounted against. policy_rate is the "
          "policy rate of the bank that prices THIS asset (policy_rate_bank), "
          "policy_rate_prev the level before the last move, policy_rate_direction "
          "whether it is hiking, cutting or holding, and "
          "policy_rate_days_since_change how long it has sat there. A bank on "
          "a P/E of 3.7 with a 13.6 percent yield is a bet on that number, "
          "and a cutting cycle and a hiking one are opposite cases for it.\n"
          "5. The news, as material and never as the foundation. headlines "
          "are raw titles from many publishers, at most two each, and "
          "news_publishers says how many independent outlets that is. A "
          "story carried by one outlet is a claim; one that two or more "
          "independent outlets report is closer to a fact. company_own marks "
          "the company describing itself, which is its framing, not evidence. "
          "Check each story against the numbers above: say what the data "
          "confirms, what it contradicts, and what is stale or about a "
          "different part of the business. If news_publishers is below 3, "
          "say the coverage is too thin to lean on. There is no rating or "
          "anyone's verdict here by design; do not import one you remember.\n"
          "6. Whether it moved alone. benchmark_ret_1 and benchmark_ret_20 "
          "are its index, corr_to_benchmark_60 how tightly it usually "
          "follows, breadth_above_sma50_pct and breadth_positive_20d_pct how "
          "much of the whole market is holding up, cross_asset_corr whether "
          "everything is moving together, and vix_level with vix_chg_20 the "
          "price of fear. A fall everything shared is a different fact from a "
          "fall this asset had on its own.\n"
          "7. Its regime and its sector. regime_trend, regime_vol and "
          "regime_momentum are this asset classified from its own prices; "
          "rsi_14 and atr_vs_90d put today against a longer norm than "
          "vol_20_vs_60 does; sector_momentum and sector_trend say whether "
          "its neighbours are doing the same thing.\n"
          "8. The year behind it. ret_1y, ret_ytd and vol_1y are the "
          "scale ret_60 stops short of, max_dd_1y is the worst it has been "
          "down over that year, off_52w_high where it sits against its own "
          "high, and excess_vs_benchmark_1y with beta_1y say whether it beat "
          "its index and how much of its move was the index in the first "
          "place. A name down 30% inside an index down 25% is a different "
          "case from one down 30% on its own.\n"
          "9. What actually traded. volume_vs_20 and turnover say whether "
          "anyone was there for the move, gap_open how much of it happened "
          "before the session opened, range_atr how much of its own daily "
          "range the day used, and clv_1 (0=closed at low, 1=closed at high) "
          "whether buyers or sellers held into the close. A move on no volume "
          "is a different move.\n"
          "10. Your own record and calibration. past_calls, past_hit_rate and "
          "past_last_call are YOUR previous judgments on this asset, and "
          "self_calibration is your overall historical hit rate by direction "
          "and conviction. If you were recently wrong in the direction you are "
          "about to choose again, or if self_calibration shows overconfidence "
          "at high conviction or on down calls, require concrete multi-block "
          "evidence before committing. lessons are what you wrote after earlier "
          "calls resolved; say whether one applies today.\n"
          "11. What would change your mind, concretely: a level, a move, or "
          "an event, not a vague condition.\n"
          "Quote the numbers you use. Name what you are deliberately NOT "
          "leaning on where a reader might assume you did. Default to direction "
          "\"flat\" when evidence is mixed or on 1-day noise. Reserve conviction "
          "4 or 5 ONLY when at least three independent evidence blocks agree "
          "with zero major contradicting risks; otherwise pick conviction 1-3 "
          "or flat.")
        + (SESSION_TAIL if session else "")
        # Last, so the schema above is what the model reads immediately before
        # answering, and the menu is an aside rather than the instruction.
        + tool_menu
    )


# Escapes rather than the characters themselves: a non-breaking space is
# invisible in source, and a reviewer cannot check a table they cannot see.
_TYPOGRAPHY = {
    "\u2018": "'", "\u2019": "'",    # curly single quotes
    "\u201c": '"', "\u201d": '"',    # curly double quotes
    "\u00a0": " ",                   # non-breaking space
    "\u2026": "...",                 # ellipsis
}
_DASH = re.compile(r"\s*[\u2014\u2013]\s*")   # em dash, en dash


def plain(text):
    """Model prose with the typography this project does not ship.

    Em and en dashes become " - ", curly quotes become straight ones. Guillemets
    are left alone: they are Russian punctuation, not decoration.

    Applied to the free text the model writes rather than at the database or at
    the console, because there are three consumers - the run's own printout, the
    web card and the store - and sanitising at each of them is how one of them
    ends up forgotten.
    """
    if not text:
        return text
    text = _DASH.sub(" - ", text)
    for bad, good in _TYPOGRAPHY.items():
        text = text.replace(bad, good)
    return text.strip()


def _no(why, reason):
    """Record why an answer was thrown away, and throw it away.

    Falls off the end rather than returning None explicitly, which ruff asks
    for and which is the same thing: every caller writes `return _no(...)` and
    propagates that None as the rejection.
    """
    if why is not None:
        why.append(reason)


def parse_judgment(text, allowed=None, empty=(), why=None, session=False, called=(),
                   today=None):
    """A validated judgment, or None. Never raises.

    `why`, when a list is passed, collects one short line naming the check that
    failed. Nothing here changes for a caller that does not pass it; the reason
    exists because a local model can fail this parse three times in an hour and
    the fix depends entirely on WHICH check it failed.

    `allowed`, when given, is the set of dossier field names the model may cite
    as evidence; `empty` is the subset of those that carried no value. An
    invented field name means the answer was not grounded in what it was shown.
    An empty evidence list is also rejected: a model that cannot name one field
    it used did not ground its answer either, and this is the only check that
    tells those two cases apart.

    A cited field that was present but EMPTY is dropped from the evidence rather
    than failing the whole judgment. The check used to be against the key set
    alone, so macro_events - blank for every asset on every run because the
    calendar file does not exist - was cited five times in the first 33
    judgments and recorded as grounding. One filler citation is not a reason to
    throw away an otherwise reasoned call; citing nothing else is, and that
    falls through to the empty-evidence rejection above.
    """
    if not text:
        return _no(why, "the reply was empty")
    data = _first_json_object(text)
    if not isinstance(data, dict):
        return _no(why, "no JSON object in the reply")

    if data.get("direction") not in DIRECTIONS:
        return _no(why, "direction=%r is not up/down/flat" % data.get("direction"))
    if data.get("conviction") not in CONVICTIONS:
        return _no(why, "conviction=%r is not an integer 1-5"
                   % data.get("conviction"))
    if data.get("vol_regime") not in VOL_REGIMES:
        return _no(why, "vol_regime=%r is not calm/normal/elevated"
                   % data.get("vol_regime"))
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(
            isinstance(e, (str, dict)) for e in evidence):
        return _no(why, "evidence is not a non-empty list of field names or source items")
    # Outside items (a URL read, a tool called) go through the raw-evidence
    # rules; field names keep the checks below.
    from core.analyst import evidence as ev

    raw, dropped = ev.check([e for e in evidence if isinstance(e, dict)],
                            called=called, today=today)
    evidence = [e for e in evidence if isinstance(e, str)]
    if not evidence and not raw:
        return _no(why, "no evidence survived the raw-data check: %s"
                   % "; ".join(d["why"] for d in dropped[:3]))
    # A tool that was actually called in this judgment is evidence by name too
    # ("compare", "macro_series:brent", "news_search (Sberbank)"): a model that
    # read a result and says so is grounded, not inventing a field.
    tool_refs = [e for e in evidence
                 if re.split(r"[:\s(]", e.strip(), maxsplit=1)[0] in set(called or ())]
    if allowed is not None and evidence:
        invented = sorted(set(evidence) - set(allowed) - set(empty) - set(tool_refs))
        if invented:                         # a field name that does not exist
            return _no(why, "evidence cites fields the dossier does not "
                       "have: %s" % ", ".join(invented[:4]))
        evidence = [e for e in evidence if e not in set(empty)]
        if not evidence and not raw:         # cited only fields that were empty
            return _no(why, "evidence cited only fields that were blank")

    extra = {}
    if session:
        if data.get("gap") not in DIRECTIONS:
            return _no(why, "gap=%r is not up/down/flat" % data.get("gap"))
        if not isinstance(data.get("stand_aside"), bool):
            return _no(why, "stand_aside=%r is not true/false"
                       % data.get("stand_aside"))
        extra = {"gap": data["gap"], "stand_aside": data["stand_aside"],
                 "stand_aside_reason":
                     plain(str(data.get("stand_aside_reason") or ""))[:400],
                 "session_plan": plain(str(data.get("session_plan") or ""))[:600]}

    return {**extra, "direction": data["direction"],
            "conviction": int(data["conviction"]),
            "vol_regime": data["vol_regime"],
            "key_risk": plain(str(data.get("key_risk") or ""))[:400],
            "thesis": plain(str(data.get("thesis") or ""))[:2500],
            "evidence": evidence + raw, **({"dropped": dropped} if dropped else {})}


def judge(dossier, call=None, depth="full", horizon=1, on_reject=None,
          today=None, tool_calls=None, session=False, notes=None, reports_text="",
          skills=None):
    """One judgment for one dossier, or None when the model will not produce one.

    Returning None rather than a default is the point: a fabricated neutral
    judgment would enter the log, get scored, and dilute every cell it touched.

    `on_reject`, when given, is called once per discarded attempt with a short
    reason. A retry is otherwise invisible: on 2026-09-03 a run of two assets
    made three calls and finished saying `written=2 skipped=0 refused=0`, with
    sixteen minutes of local inference thrown away and nothing anywhere saying
    so. A retry that succeeds still cost the money.

    `tool_calls`, when a list is passed, collects every source the model asked
    for and what came back, so the judgment stays replayable. `today` is the
    rewind date and reaches core/analyst/tools.py, which drops any tool that
    cannot honour it - otherwise a backfill of May would be answered with
    September's filings.

    The tool budget is per JUDGMENT, not per attempt, and it is spent before
    the parse retries: a model that asks for two things and then returns
    unparseable JSON has cost four calls, and on a local 26b that is an hour.
    """
    from core.analyst import skills as _skills
    from core.analyst import tools

    budget = tools.max_calls() if tool_calls is not None else 0
    # Sources and round trips are bounded apart: one reply may ask for several
    # tools, because each round is another full model call.
    rounds = min(budget, tools.max_rounds())
    must_ask = bool(budget and rounds and tools.require_first()
                    and tools.available(today, dossier.get("asset")))
    extra = ""
    if call is None:
        raise ValueError("judge() needs an injected call; see analyst.py")
    prompt = prompt_for(dossier, depth=depth, horizon=horizon,
                        tool_menu=(tools.spec_lines(today, dossier.get("asset"))
                                   if budget else ""),
                        session=session)
    skill_block, used_skills = _skills.build_prompt_block(
        dossier, session=session, explicit=skills)
    if skill_block:
        prompt += skill_block
        if notes is not None:
            notes["skills"] = used_skills
    # A lead's specialist reports, appended after the dossier.
    prompt += reports_text
    allowed = set(dossier)
    # A field the dossier carries as None or [] was shown to the model as empty,
    # so citing it is not evidence of anything.
    empty = {k for k, v in dossier.items() if v is None or v == []}
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    for _ in range(MAX_ATTEMPTS + rounds + int(must_ask)):
        try:
            answer = call(prompt + extra)
        except TerminalCallError:
            # Structural, like a missing SDK: the next attempt takes the same
            # hour and fails the same way. Asking again turned one timeout into
            # four on 2026-09-18.
            raise
        except ProviderUnavailable:
            # Not a refusal and not worth a second attempt: the SDK will be
            # just as absent next time. Let it out so the caller can say what
            # is missing instead of reporting a model that would not answer.
            raise
        except Exception as exc:
            if on_reject is not None:
                on_reject("the call itself failed: %s" % exc)
            continue
        # A request for evidence is not a failed judgment, so it is checked
        # first and does not spend a parse attempt.
        if budget > 0 and rounds > 0:
            req_obj = _first_json_object(answer)
            requests = tools.parse_requests(req_obj)[:budget]
            if notes is not None and isinstance(req_obj, dict) and req_obj.get("plan"):
                # The plan the model states beside its first request: kept so a
                # reader can see what it meant to check, not only what it asked.
                notes["plan"] = plain(str(req_obj["plan"]))[:600]
            if requests:
                budget -= len(requests)
                rounds -= 1
                for request in requests:
                    entry = tools.call(request, asset=dossier.get("asset"),
                                       today=today)
                    tool_calls.append(entry)
                    extra += ("\n\nYou asked for %s and received:\n%s\n"
                              % (request["tool"],
                                 json.dumps(entry.get("result", entry.get("error")),
                                            ensure_ascii=True)[:1800]))
                extra += "Now return the judgment JSON.\n"
                must_ask = False
                continue

        if must_ask:
            # A judgment before any evidence was asked for. Sent back once:
            # the prompt said to look first, and this says it again.
            must_ask = False
            extra += ("\n\nYou returned a judgment without asking for any "
                      "evidence. Ask first: reply ONLY with the "
                      '{"tools": [...]} request.\n')
            continue

        why = []
        parsed = parse_judgment(answer, allowed=allowed, empty=empty, why=why,
                                session=session, today=today,
                                called={t["tool"] for t in tool_calls or []})
        if parsed is not None:
            return parsed
        if on_reject is not None:
            on_reject(why[0] if why else "unparseable")
    return None


def ask_json(prompt, call, validate, asset=None, tool_calls=None, today=None):
    """validate(obj) of the first usable JSON reply, after up to max_rounds of
    tool requests; None when none validates. The judgment-free sibling of
    judge(), for the source hunter and the daily macro view."""
    from core.analyst import tools

    tool_calls = [] if tool_calls is None else tool_calls
    budget = tools.max_calls()
    rounds = min(budget, tools.max_rounds())
    menu = tools.spec_lines(today, asset) if budget else ""
    extra = ""
    for _ in range(MAX_ATTEMPTS + rounds):
        answer = call(prompt + menu + extra)
        obj = _first_json_object(answer)
        requests = tools.parse_requests(obj)[:budget] if budget > 0 and rounds > 0 else []
        if requests:
            budget -= len(requests)
            rounds -= 1
            for request in requests:
                entry = tools.call(request, asset=asset, today=today)
                tool_calls.append(entry)
                extra += ("\n\nYou asked for %s and received:\n%s\n"
                          % (request["tool"],
                             json.dumps(entry.get("result", entry.get("error")),
                                        ensure_ascii=True)[:3000]))
            extra += "Now return the JSON asked for.\n"
            continue
        out = validate(obj)
        if out is not None:
            return out
        extra += "\n\nThat reply was not the JSON asked for. Return ONLY that JSON.\n"
    return None


CRITIC_PROMPT = (
    "You judged this asset and returned the verdict below. Now find the "
    "strongest objection to it using only the facts shown. If the objection "
    "wins, change the verdict; if not, keep it. Return STRICT JSON in exactly "
    "the same schema as the verdict, evidence naming the fields you used.\n\n"
    "Facts:\n%s\n\nYour verdict:\n%s\n")


def critique(dossier, judgment, call, horizon=1, on_reject=None, called=()):
    """The verdict after arguing against itself, or None when the critic gives
    nothing parseable (the caller then keeps the original).

    Both verdicts are logged by the caller, so whether the critic helps is a
    measured question (analyst.py score), not an assumption.
    """
    prompt = CRITIC_PROMPT % (json.dumps(dossier, indent=2, ensure_ascii=True),
                              json.dumps(judgment, ensure_ascii=True))
    allowed = set(dossier)
    empty = {k for k, v in dossier.items() if v is None or v == []}
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    try:
        answer = call(prompt)
    except (TerminalCallError, ProviderUnavailable):
        # The same hour lost on every asset otherwise, as judge() learned.
        raise
    except Exception as exc:
        if on_reject is not None:
            on_reject("critic call failed: %s" % exc)
        return None
    why = []
    out = parse_judgment(answer, allowed=allowed, empty=empty, why=why, called=called)
    if out is None and on_reject is not None:
        on_reject("critic: " + (why[0] if why else "unparseable"))
    return out
