"""Analyst agent CLI: run / score / backfill.

run      one judgment per eligible asset, written to analyst_log
score    the current standing against the baselines
backfill fill outcomes for judgments whose horizon has elapsed

Eligibility is the throttle. 208 assets times a daily LLM call with a full
dossier is a bill every day, so the agent runs the watchlist plus anything with
an event dated today, and skips any asset whose dossier is byte-identical to
the one already judged.
"""

import argparse
import copy
import datetime as _dt
import json
import os
import sqlite3
import sys

import train_payoff
from config import radar_category
from core.analyst import agent, calibrate, dossier, evidence, payoff, store
from core.llm_proposer import ProviderUnavailable, TerminalCallError


def _load_table():
    """payoff_stats.json, or None if train_payoff.py has never been run.

    A separate function so a test can monkeypatch it instead of reaching the
    real fitted artifact at the worktree root.
    """
    if not os.path.exists(train_payoff.STATS_PATH):
        return None
    with open(train_payoff.STATS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _apply_llm_flag(llm, model, team=False):
    """--llm/--model for this run. The providers _backend knows keep the old
    route (GTRADE_AR_LLM*, already set above, so the .env model and base URL
    survive); only ollama-cloud needs a solo brain, with the configured model."""
    os.environ.pop("GTRADE_ANALYST_BRAIN_SOLO", None)
    if llm == "claude-code":
        # Its own model names (sonnet, opus); the Ollama model in .env is not one.
        os.environ["GTRADE_ANALYST_BRAIN" if team else "GTRADE_ANALYST_BRAIN_SOLO"] = (
            "claude-code:%s" % (model or ""))
        return
    if team:
        # Every team role, for this process only; a role set in .env still wins.
        os.environ["GTRADE_ANALYST_BRAIN"] = "%s:%s" % (
            llm, model or os.getenv("GTRADE_AR_LLM_MODEL") or "auto")
        return
    if llm == "ollama-cloud":
        os.environ["GTRADE_ANALYST_BRAIN_SOLO"] = "ollama-cloud:%s" % (
            model or os.getenv("GTRADE_AR_LLM_MODEL") or "auto")
    elif os.getenv("GTRADE_ANALYST_BRAIN"):
        # A global brain would otherwise override the flag the user just typed.
        os.environ["GTRADE_ANALYST_BRAIN_SOLO"] = "%s:%s" % (
            llm, model or os.getenv("GTRADE_AR_LLM_MODEL") or "auto")


def _active_gate(asset, horizon, bar_date, revise=None):
    """(skip, revision_of) for one asset on one horizon.

    Accuracy first (2026-09-29): by default a run re-judges a call that
    is still in force and records it as a revision of that call, so revisions
    and the calls they replaced are scored against each other
    (score.revision_scores). GTRADE_ANALYST_HOLD_CALLS=1 holds such calls
    instead, and then only --revise replaces one.
    """
    act = store.active_call(asset, horizon, bar_date)
    if act is None:
        return False, None
    hold = (os.getenv("GTRADE_ANALYST_HOLD_CALLS") or "0").strip() == "1"
    if not hold or revise:
        return False, act["date"]
    return True, None


def _mark_rewind(as_of):
    """GTRADE_ANALYST_REWIND=1 while a run judges a past date, so a brain with
    its own web access (claude-code) runs without it; cleared otherwise."""
    if as_of:
        os.environ["GTRADE_ANALYST_REWIND"] = "1"
    else:
        os.environ.pop("GTRADE_ANALYST_REWIND", None)


def _provider_call():
    """An f(prompt) -> str bound to the configured provider.

    core/llm_proposer.py:332 _backend() already is exactly this: it resolves
    GTRADE_AR_LLM to anthropic, openai or ollama at call time so tests can
    monkeypatch, and wraps the result in a console trace. Writing a second
    provider layer beside it would be a second thing to keep in sync with the
    env flags.
    """
    # Now through core/analyst/brains.py, which falls back to exactly this
    # _backend("analyst") when no GTRADE_ANALYST_BRAIN* is set.
    from core.analyst import brains
    return brains.call_for("solo")


# A small, FIXED set judged every day. _eligible below is a moving target (the
# watchlist plus whoever reports today), and 32 judgments spread over 31 assets
# is what that produces: no per-asset statistic can ever accumulate, and the
# field and conviction panels stay "thin" forever. Deliberately mixed by class,
# and deliberately small, because the point is depth per name rather than
# coverage. Override with GTRADE_ANALYST_PANEL.
PANEL = ("SP500", "NASDAQ", "GOLD", "OIL", "BTC", "ETH", "EURUSD", "USDJPY",
         "NVDA", "AAPL", "JPM", "SBER", "IMOEX", "TLT", "VIX")


def panel_assets():
    raw = (os.getenv("GTRADE_ANALYST_PANEL") or "").strip()
    return [a.strip().upper() for a in raw.split(",") if a.strip()] or list(PANEL)


def _eligible(today=None):
    """Assets worth paying for a judgment on today.

    The watchlist, because that is what the user is actually watching, plus
    anything reporting earnings today, because that is when an independent
    read is worth most.

    The earnings half costs one uncached network fetch per ticker across the
    whole asset map, which is slow but free; the calls this throttle exists to
    bound are the paid LLM ones further down. If that scan fails for any
    reason the watchlist still stands on its own, because a degraded
    eligibility list is a smaller loss than a run that produces nothing.

    watchlist._load() is the only reader of watchlist.json and it carries the
    fallback to DEFAULT_LISTS. Reaching past it to json.load would duplicate
    that fallback and drift from it.
    """
    import watchlist
    from config import FULL_ASSET_MAP
    from core import events

    lists = watchlist._load()
    chosen = {a for assets in lists.values() for a in assets}

    day = today or _dt.date.today().isoformat()
    try:
        due = events.earnings_for(dict(FULL_ASSET_MAP))
        chosen |= {a for a, e in due.items() if e.get("date") == day}
    except Exception:
        pass
    return sorted(chosen)


def _judge_one(d, asset, h, horizon, call, depth, cells, table,
               written, refused, rejects=None, cited=None, as_of=None,
               asked=None, mode="solo", mode_label=None, revision_of=None,
               skills=None):
    """One judgment, for one asset over one horizon. Returns the two counters.

    Split out of cmd_run when the horizon became a loop: the same dossier over
    one day and over five is two questions, so it is two model calls and two
    rows, which the log's (date, asset, horizon) primary key has always allowed.

    `rejects` collects one line per discarded attempt so the run can report the
    calls it paid for and threw away, not only the ones it kept; `cited` collects
    the dossier fields the judgments actually named; `asked` collects the extra
    sources the model requested, which are stored on the row so the judgment can
    be replayed.

    `as_of` is the rewind date and reaches core/analyst/tools.py, which then
    refuses any tool that cannot honour it.
    """
    on_reject = None if rejects is None else (
        lambda reason: rejects.append("%s %dd: %s" % (asset, horizon, reason)))
    from core.analyst import brains

    brain_label = brains.label("solo")
    fallbacks_before = brains.fallback_count()
    tool_calls, notes = [], {}
    reports = None
    if mode == "team":
        from core.analyst import team
        j, reports = team.run_team(d, call, brains.call_for, horizon=horizon,
                                   depth=depth, today=as_of, on_reject=on_reject,
                                   tool_calls=tool_calls, notes=notes,
                                   skills=skills)
        brain_label = brains.label("lead")
    else:
        j = agent.judge(d, call=call, depth=depth, horizon=horizon,
                        on_reject=on_reject, today=as_of, tool_calls=tool_calls,
                        notes=notes, skills=skills)
        # The brain that actually answered: claude-code may have handed the
        # call to its fallback (core/analyst/brains.call_for).
        brain_label = getattr(call, "last_label", None) or brain_label
    if asked is not None:
        asked.extend((asset, horizon, t) for t in tool_calls)
    if j is None:
        return written, refused + 1
    pre = None
    if depth == "deep":
        revised = agent.critique(d, j, brains.call_for("critic"), horizon=horizon,
                                 called={t["tool"] for t in tool_calls},
                                 on_reject=on_reject)
        if revised is not None:
            pre, j = j, revised

    # Any call of this judgment answered by the fallback (a specialist, the
    # lead, the critic) is named on the row, so two brains never mix unseen.
    n_fallback = brains.fallback_count() - fallbacks_before
    if n_fallback and "(fallback)" not in brain_label:
        brain_label = "%s +%d fallback" % (brain_label, n_fallback)
    fc = calibrate.forecast(j, cells, asset, radar_category(asset),
                            d["atr"], d["close"], table)
    store.write_judgment({
        "date": d["date"], "asset": asset, "horizon": horizon,
        "direction": j["direction"], "conviction": j["conviction"],
        "vol_regime": j["vol_regime"], "key_risk": j["key_risk"],
        "thesis": j["thesis"],
        "evidence_json": json.dumps(j["evidence"]),
        # What the raw-data check refused, and why (core/analyst/evidence.py).
        "dropped_json": json.dumps(j.get("dropped") or [], ensure_ascii=False),
        "dossier_hash": h, "llm_model": brain_label,
        "mode": mode_label or mode, "brain": brain_label, "revision_of": revision_of, "plan": notes.get("plan"),
        "pre_critic_json": json.dumps(pre, ensure_ascii=False) if pre else None,
        # The sources the model asked for, beside the judgment they produced.
        "tool_calls_json": json.dumps(tool_calls, ensure_ascii=False) or None,
        "forecast_pct": fc["pct"], "lo_pct": fc["lo"], "hi_pct": fc["hi"],
        "atr_at_signal": d["atr"], "close_at_signal": d["close"],
    })
    if reports:
        store.write_team_reports(d["date"], asset, horizon, reports)
    _print_judgment(asset, j, fc, horizon=horizon)
    if cited is not None:
        cited.update(evidence.label(e) for e in j["evidence"])
    return written + 1, refused


def cmd_run(args):
    back = int(getattr(args, "back", 0) or 0)
    if back:
        # One ordinary pass per date, oldest first, so each judgment sees the
        # own-record its predecessors left and none sees a successor's outcome.
        dates = _recent_dates(back)
        if not dates:
            print("[analyst] no bar dates to judge; run data_engine.py first.")
            return 1
        print("[analyst] backfilling %d dates: %s .. %s"
              % (len(dates), dates[0], dates[-1]))
        for day in dates:
            # copy.copy, not Namespace(**vars(args)): vars() on anything that
            # is not an argparse Namespace (a plain object in a test, say)
            # carries descriptors that Namespace refuses to take.
            one = copy.copy(args)
            one.back, one.as_of = 0, day
            rc = cmd_run(one)
            if rc:
                print("[analyst] stopped at %s" % day)
                return rc
        return 0

    if (os.getenv("GTRADE_ANALYST") or "1").strip() == "0":
        print("[analyst] GTRADE_ANALYST=0, nothing to do.")
        return 0

    table = _load_table()
    if table is None:
        print("[analyst] no payoff_stats.json - run train_payoff.py first.")
        return 1

    # An explicit --llm/--model wins over .env for this run only, so trying a
    # different model never edits the file the next run reads.
    if getattr(args, "llm", None) and args.llm not in ("ollama-cloud", "claude-code"):
        os.environ["GTRADE_AR_LLM"] = args.llm
    if getattr(args, "model", None) and getattr(args, "llm", None) != "claude-code":
        os.environ["GTRADE_AR_LLM_MODEL"] = args.model
    elif os.getenv("GTRADE_ANALYST_MODEL"):
        # The analyst's own model, apart from the one the research loop's
        # director uses: a bigger model is worth its time here and not there.
        os.environ["GTRADE_AR_LLM_MODEL"] = os.environ["GTRADE_ANALYST_MODEL"]

    from core.analyst import brains
    mode = getattr(args, "mode", None) or os.getenv("GTRADE_ANALYST_MODE") or "solo"
    if getattr(args, "llm", None):
        _apply_llm_flag(args.llm, getattr(args, "model", None), team=(mode == "team"))
    # In a team the lead writes the verdict; specialists get their own brains.
    call = brains.call_for("lead") if mode == "team" else _provider_call()
    store.ensure_table()
    cells = calibrate.fit(store.scored_rows(), table, radar_category)

    # An explicit list is judged as given: no watchlist, no earnings scan, and
    # no dossier-hash skip, because asking for one asset by name means asking
    # for it now rather than being told it was already judged today.
    named = _named_assets(getattr(args, "assets", None))
    if getattr(args, "panel", False):
        from config import FULL_ASSET_MAP

        targets = [a for a in panel_assets() if a in FULL_ASSET_MAP]
        missing = [a for a in panel_assets() if a not in FULL_ASSET_MAP]
        if missing:
            print("[analyst] not in the asset map, skipped: %s"
                  % ", ".join(missing))
    else:
        targets = named or _eligible()

    # Naming an asset means a person wants to read the reasoning, so it gets
    # the full structured prompt. A sweep wants throughput and gets the brief
    # one. Measured on the local model: 2189s per asset full against 637s
    # brief, which turns a 28-asset watchlist pass from five hours into
    # seventeen. --depth overrides when the default guesses wrong.
    depth = getattr(args, "depth", None) or ("full" if named else "brief")
    # The brain that will answer, not GTRADE_AR_LLM: with a claude-code or
    # cloud brain that variable still names the legacy provider.
    print("[analyst] %d asset(s) via %s, depth %s%s" % (
        len(targets), brains.label("lead" if mode == "team" else "solo"), depth,
        " (named)" if named else ""))

    try:
        horizons = [int(h) for h in
                    (getattr(args, "horizons", "1") or "1").split(",") if h.strip()]
    except ValueError:
        print("[analyst] --horizons takes whole numbers of trading days.")
        return 1
    as_of = getattr(args, "as_of", None)
    _mark_rewind(as_of)
    if as_of:
        print("[analyst] as-of %s: the dossier is rewound, so fundamentals "
              "and the market classifiers are "
              "blank. They cannot be fetched for a past date and faking them "
              "would be look-ahead." % as_of)

    try:
        max_calls = int(getattr(args, "max_calls", 0) or 0)
    except ValueError:
        print("[analyst] --max-calls takes a whole number.")
        return 1
    planned = len(targets) * len(horizons)
    from core.analyst import tools as _tools
    per = 1 + _tools.max_rounds()
    if mode == "team":
        from core.analyst import team as _team
        calls = {r: planned * per for r in ("lead",) + _team.SPECIALISTS}
    else:
        calls = {"solo": planned * per}
    if depth == "deep":
        calls["critic"] = planned
    hours = brains.estimate_hours(calls)
    try:
        limit = float(os.getenv("GTRADE_ANALYST_MAX_HOURS") or 8)
    except ValueError:
        limit = 8.0
    if hours is not None and hours > limit:
        print("[analyst] WARNING: about %.1f h at %s (limit %.0f h). Use --depth brief, "
              "fewer assets, or a faster brain." % (hours, brains.label("solo"), limit))
    if max_calls and planned > max_calls:
        print("[analyst] %d asset(s) x %d horizon(s) = %d calls, over the "
              "--max-calls ceiling of %d. Nothing was asked."
              % (len(targets), len(horizons), planned, max_calls))
        return 1

    written = skipped = refused = 0
    rejects = []
    cited, offered, asked = set(), set(), []
    # Every network field in the dossier is wrapped in _safe, so a dead source
    # reads as None and the run continues on a quietly thinner dossier. Counting
    # them turns "no internet" from something you notice weeks later in the
    # judgments into one line at the end of the run.
    seen = {k: [0, 0] for k in dossier.NETWORK_BLOCKS}   # [arrived, applicable]
    for asset in targets:
        d = dossier.build(asset, today=as_of)
        for name, filled in dossier.filled_blocks(d).items():
            if filled is None:       # not applicable to this asset, not a miss
                continue
            seen[name][0] += filled
            seen[name][1] += 1
        offered |= dossier.available_blocks(d)
        if d["close"] is None or d["atr"] is None:
            skipped += 1
            continue
        h = dossier.dossier_hash(d)
        for horizon in horizons:
            if not named and store.judged_with_hash(
                    asset, h, horizon=horizon,
                    mode=getattr(args, "mode_label", None) or mode):
                skipped += 1
                continue
            if getattr(args, "skip_judged", False) and store.has_row(
                    d["date"], asset, horizon):
                # auto: a bar some run already judged is left as it is.
                skipped += 1
                continue
            skip, revision_of = _active_gate(asset, horizon, d["date"],
                                             getattr(args, "revise", None))
            if skip:
                act = store.active_call(asset, horizon, d["date"])
                print("[analyst] %s %dd: the call of %s (%s) is still in force; "
                      "--revise to replace it" % (asset, horizon, act["date"],
                                                   act["direction"]))
                skipped += 1
                continue
            try:
                written, refused = _judge_one(d, asset, h, horizon, call, depth,
                                              cells, table, written, refused,
                                              rejects, cited, as_of, asked,
                                              mode=mode,
                                              mode_label=getattr(args, "mode_label", None),
                                              revision_of=revision_of,
                                              skills=getattr(args, "skills", None))
            except TerminalCallError as exc:
                # Stop the sweep: every remaining asset would spend the same
                # hour to fail the same way.
                print("[analyst] %s" % exc)
                print("[analyst] stopped after the first timeout; the line "
                      "above says why.")
                return 1
            except ProviderUnavailable as exc:
                # One line, then stop. A sweep of 28 assets would otherwise
                # print the same missing-package error 28 times and finish
                # claiming 28 refusals.
                print("[analyst] %s" % exc)
                print("[analyst] stopped at %s. Judgments written before it are "
                      "kept; the same command continues from here." % asset)
                return 1
    print(f"[analyst] written={written} skipped={skipped} refused={refused} "
          f"retried={len(rejects)}")
    for asset_name, horizon, entry in asked:
        # Each of these was an extra round trip, which on a local model is
        # another nine to twenty-five minutes. Printing them is how a budget
        # that quietly doubled the run time becomes visible on the day.
        outcome = entry.get("error") or "ok"
        print("[analyst] %s %dd asked %s(%s): %s"
              % (asset_name, horizon, entry.get("tool"),
                 ", ".join("%s=%s" % kv for kv in (entry.get("args") or {}).items()),
                 outcome))
    if written:
        # A field costs a network call and prompt tokens whether or not it is
        # read, and for the first 35 judgments 33 of the 60 were fetched,
        # rendered into the prompt and never cited - the headlines among them.
        # Printing it per run makes that visible the moment it happens instead
        # of months later when somebody queries the log.
        unread = offered - dossier.blocks_of(cited)
        print("[analyst] dossier coverage: %d fields cited%s"
              % (len(cited), "" if not unread else
                 "; nothing read from " + ", ".join(sorted(unread))))
    # Every reject is a paid call whose answer was discarded, and the reason is
    # the whole value of the line: "conviction=2.5 is not an integer 1-5" is a
    # prompt fix, "the call itself failed" is a dead provider, and the two look
    # identical from a count.
    for line in rejects:
        print("[analyst] discarded: %s" % line)
    print("[analyst] sources: " + ", ".join(
        "%s %d/%d" % (k, got, n) if n else "%s n/a" % k
        for k, (got, n) in ((k, seen[k]) for k in dossier.NETWORK_BLOCKS)))
    # Only a source that COULD have answered and did not: an index has no
    # earnings and gold no P/E, and calling those a dead connection is how this
    # line first cried wolf on a run where nothing was wrong.
    dead = [k for k in dossier.NETWORK_BLOCKS if seen[k][1] and not seen[k][0]]
    if dead:
        print("[analyst] NOTHING came back from: %s, though every asset judged "
              "could have had it. Check the connection and the VPN route "
              "before trusting these calls." % ", ".join(dead))
    macro = dossier.macro_status()
    if macro:
        print("[analyst] %s" % macro)
    return 0


def cmd_intraday(args):
    """One session judgment per asset: the intraday question (see
    core/analyst/intraday.py). The same provider, model, rewind and stop rules
    as cmd_run, and its own table."""
    from core.analyst import intraday

    back = int(getattr(args, "back", 0) or 0)
    floor = intraday.rewind_from()
    if back:
        dates = _recent_dates(back)
        early = [d for d in dates if d < floor]
        dates = [d for d in dates if d >= floor]
        if early:
            print("[intraday] skipping %d date(s) before %s: the model may have read "
                  "what happened then (GTRADE_ANALYST_REWIND_FROM)" % (len(early), floor))
        if not dates:
            print("[intraday] no bar dates to judge; run data_engine.py first.")
            return 1
        print("[intraday] backfilling %d dates: %s .. %s"
              % (len(dates), dates[0], dates[-1]))
        for day in dates:
            one = copy.copy(args)
            one.back, one.as_of = 0, day
            rc = cmd_intraday(one)
            if rc:
                print("[intraday] stopped at %s" % day)
                return rc
        return 0

    if (os.getenv("GTRADE_ANALYST") or "1").strip() == "0":
        print("[intraday] GTRADE_ANALYST=0, nothing to do.")
        return 0
    if getattr(args, "llm", None) and args.llm not in ("ollama-cloud", "claude-code"):
        os.environ["GTRADE_AR_LLM"] = args.llm
    if getattr(args, "model", None) and getattr(args, "llm", None) != "claude-code":
        os.environ["GTRADE_AR_LLM_MODEL"] = args.model
    elif os.getenv("GTRADE_ANALYST_MODEL"):
        # The analyst's own model, apart from the one the research loop's
        # director uses: a bigger model is worth its time here and not there.
        os.environ["GTRADE_AR_LLM_MODEL"] = os.environ["GTRADE_ANALYST_MODEL"]

    if getattr(args, "llm", None):
        _apply_llm_flag(args.llm, getattr(args, "model", None))
    call = _provider_call()
    named = _named_assets(getattr(args, "assets", None))
    targets = named or intraday.panel_assets()
    depth = getattr(args, "depth", None) or ("full" if named else "brief")
    as_of = getattr(args, "as_of", None)
    if as_of and as_of < floor:
        print("[intraday] %s is before %s: the model may have read what happened "
              "that day. Lower GTRADE_ANALYST_REWIND_FROM to judge it anyway."
              % (as_of, floor))
        return 1
    print("[intraday] %d asset(s) via %s, depth %s%s" % (
        len(targets), os.getenv("GTRADE_AR_LLM", "anthropic"), depth,
        " as of %s (news, fundamentals and the calendar are blank)" % as_of
        if as_of else ""))

    written = skipped = refused = 0
    rejects = []
    for asset in targets:
        d = intraday.build(asset, today=as_of)
        if d["close"] is None or d["atr"] is None:
            skipped += 1
            continue
        h = dossier.dossier_hash(d)
        if not named and intraday.judged_with_hash(asset, h):
            skipped += 1
            continue
        try:
            j = agent.judge(d, call=call, depth=depth, today=as_of, session=True,
                            on_reject=lambda why, a=asset: rejects.append(
                                "%s: %s" % (a, why)))
        except TerminalCallError as exc:
            print("[intraday] %s" % exc)
            print("[intraday] stopped: every remaining asset would wait the same "
                  "way. Try a smaller model or GTRADE_ANALYST_THINK=0.")
            return 1
        except ProviderUnavailable as exc:
            print("[intraday] %s" % exc)
            return 1
        if j is None:
            refused += 1
            continue
        intraday.write(intraday.row_for(d, j, h, os.getenv("GTRADE_AR_LLM", "default")))
        written += 1
        _print_session(asset, d, j)
    print("[intraday] written=%d skipped=%d refused=%d retried=%d"
          % (written, skipped, refused, len(rejects)))
    for line in rejects:
        print("[intraday] discarded: %s" % line)
    return 0


def _print_session(asset, d, j):
    arrow = {"up": "LONG", "down": "SHORT", "flat": "FLAT"}
    word = {"calm": "narrow", "normal": "normal", "elevated": "wide"}
    pad = " " * 13
    close = d.get("close")
    sr = d.get("session_range") or {}
    print()
    print("  %-10s session after %s   conviction %d/5" % (asset, d["date"],
                                                          j["conviction"]))
    # What the session starts from: the numbers, before the opinion.
    if close:
        line = "last close %s" % _num(close)
        if sr.get("last_session_pct") is not None:
            line += "   last session range %.2f%% (usual %.2f%%)" % (
                sr["last_session_pct"], sr["usual_pct"])
        if d.get("gap_open") is not None:
            line += "   last gap %+.2f%%" % (100 * d["gap_open"])
        print(pad + line)
    if sr and close:
        typ, wide = sr["har_typical_pct"], sr["har_wide_pct"]
        print(pad + "range: typical %.2f%% (~%s), 1 day in 10 wider than %.2f%% (~%s)"
              % (typ, _num(close * typ / 100, close), wide, _num(close * wide / 100, close)))
        mark = "" if j["vol_regime"] == sr["har_class"] else "   <- the analyst differs"
        print(pad + "range call: analyst %s, HAR %s%s"
              % (word[j["vol_regime"]], word[sr["har_class"]], mark))
    else:
        print(pad + "range call: %s" % word[j["vol_regime"]])
    print(pad + "open->close %-5s   gap %s (information only)"
          % (arrow[j["direction"]], j["gap"]))
    if j["stand_aside"]:
        print(pad + "STAND ASIDE: %s" % (j.get("stand_aside_reason") or "-"))
    if j.get("session_plan"):
        for k, line in enumerate(_wrap(j["session_plan"], 62)):
            print(pad + ("plan:  " if k == 0 else "       ") + line)
    if j.get("key_risk"):
        for k, line in enumerate(_wrap(j["key_risk"], 62)):
            print(pad + ("risk:  " if k == 0 else "       ") + line)
    for line in _wrap(j.get("thesis") or "", 68):
        print(pad + line)
    used = [e if isinstance(e, str) else e.get("source", "?") for e in j.get("evidence") or []]
    if used:
        for k, line in enumerate(_wrap(", ".join(used), 58)):
            print(pad + ("based on: " if k == 0 else "          ") + line)


def _num(x, ref=None):
    """A price, or a move in the units of price `ref`, at a precision that
    reads: 2 decimals for prices from 10 up, more below."""
    ref = abs(x if ref is None else ref)
    return "%.2f" % x if ref >= 10 else "%.4f" % x if ref >= 0.01 else "%.6g" % x


def cmd_intraday_score(args):
    """Backfill the finished sessions, then each question against its baseline."""
    from core.analyst import intraday

    filled = intraday.backfill()
    s = intraday.score()
    v = intraday.verdicts(s)
    print("[intraday] filled %d sessions, %d still pending, %d scored"
          % (filled, intraday.pending_count(), s["n"]))

    def pct(x):
        return "-" if x is None else "%.1f%%" % (x * 100)

    d, g, r, a = s["direction"], s["gap"], s["range"], s["stand_aside"]
    print()
    print("  D direction   open->close hit %s on %d calls (coin 50.0%%, p %s)"
          % (pct(d["hit_rate"]), d["n"], d["p_vs_coin"]))
    conv = d["conviction"]["by_conviction"]
    if conv:
        print("                by conviction: " + ", ".join(
            "%d/5 %s of %d" % (k, pct(e["rate"]), e["n"]) for k, e in conv.items()))
    print("  C range       hit %s vs HAR %s on %d sessions (won %d, lost %d, p %s);"
          " always-normal %s" % (pct(r["hit_rate"]), pct(r["har_hit_rate"]), r["n"],
                                 r["wins"], r["losses"], r["p"],
                                 pct(r["always_normal_hit_rate"])))
    print("  B gap         hit %s, US-close rule %s on %d sessions (information "
          "only, not scored)" % (pct(g["hit_rate"]), pct(g["rule_hit_rate"]), g["n"]))
    c = a["calendar"]
    print("  A stand aside range vs usual: %s on %d stand-aside, %s on %d traded "
          "(p %s)" % (a["surprise_on"], a["n_on"], a["surprise_off"], a["n_off"],
                      a["p"]))
    print("                calendar rule: %s on %d event days, %s on %d others (p %s)"
          % (c["surprise_on"], c["n_on"], c["surprise_off"], c["n_off"], c["p"]))
    print()
    for name, e in v.items():
        print("  %-12s %s" % (name, e["verdict"]))
        for want in e["missing"]:
            print("               missing: %s" % want)
    return 0


def _named_assets(raw):
    """Assets named on the command line, validated against the map."""
    if not raw:
        return []
    from config import FULL_ASSET_MAP
    out, unknown = [], []
    for a in (x.strip().upper() for x in raw.replace(";", ",").split(",")):
        if not a:
            continue
        (out if a in FULL_ASSET_MAP else unknown).append(a)
    if unknown:
        print("[analyst] not in the asset map, ignored: " + ", ".join(unknown))
    return out


def _print_judgment(asset, j, fc, horizon=1):
    """The whole opinion, not just a counter.

    A run that prints three totals gives no way to see WHY the analyst said
    what it said, which is the only part of a judgment a person can argue
    with. The number is the cheap half; the reasoning is the half worth
    reading.
    """
    arrow = {"up": "LONG", "down": "SHORT", "flat": "FLAT"}[j["direction"]]
    pct = fc.get("pct")
    lo, hi = fc.get("lo"), fc.get("hi")
    print()
    print("  %-10s %-5s %dd   conviction %d/5   vol %s" % (
        asset, arrow, horizon, j["conviction"], j["vol_regime"]))
    if pct is not None:
        band = ""
        if lo is not None and hi is not None:
            band = "   80%% band %+.2f%% .. %+.2f%%" % (lo * 100, hi * 100)
        # The direction is the model's, the payoff is the empirical table's for
        # that side. They disagreed on 10 of the first 33 judgments and the card
        # printed "LONG ... expected payoff -0.32%" with nothing marking it. On
        # the log so far the agreeing half scores MAE 0.416 against 0.517.
        flag = "" if pct > 0 else "   [the payoff table disagrees]"
        print("             expected payoff %+.2f%%%s%s"
              % (pct * 100, band, flag))
        print("             basis: %s, %d observation(s)" % (
            fc.get("source", "?"), fc.get("n", 0)))
    if j.get("key_risk"):
        print("             risk:  %s" % j["key_risk"])
    for line in _wrap(j.get("thesis") or "", 68):
        print("             %s" % line)
    if j.get("evidence"):
        print("             read:  %s" % ", ".join(evidence.label(e) for e in j["evidence"]))


def _wrap(text, width):
    import textwrap
    return textwrap.wrap(" ".join(text.split()), width) or []


def cmd_backfill(args):
    print(f"[analyst] filled {store.backfill_outcomes()} outcomes, "
          f"{store.pending_count()} still pending")
    return 0


def _ensemble_signal(con, asset, date):
    """The prediction_log signal for this asset and date, or None.

    None means no matching row - the ensemble baseline has nothing to say
    for this judgment, so the caller excludes the row rather than guessing.
    """
    try:
        row = con.execute(
            "SELECT signal FROM prediction_log WHERE asset=? AND date=? "
            "AND signal IN ('BUY','SELL') LIMIT 1", (asset, date)).fetchone()
    except sqlite3.OperationalError:
        row = None
    return row[0] if row else None


def _score_baselines(table):
    """rows and the three aligned baseline lists (in ATR units), plus the two
    skip counters.

    A row with no forecast is skipped entirely - there is nothing to score.
    A row with a forecast but no matching prediction_log signal still counts
    toward the agent, the zero baseline, the empirical baseline and coverage:
    it carries a None in `ensemble` instead, and mae_atr's own "not None"
    filter is what drops it from that one baseline. Dropping the row itself
    would have shrunk len(rows) and skewed coverage - both of which gate the
    verdict - over nothing but a same-day ensemble gap.
    """
    con = sqlite3.connect(store.DB_PATH)
    rows, zero, empirical, ensemble = [], [], [], []
    no_forecast = no_ensemble_match = 0
    for r in store.scored_rows():
        if r.get("forecast_pct") is None:
            no_forecast += 1
            continue
        r = dict(r)
        atr_sig, close_sig = r["atr_at_signal"], r["close_at_signal"]
        r["forecast_atr"] = payoff.ret_atr(r["forecast_pct"], atr_sig, close_sig)

        r["agent_direction"] = r["direction"]
        asset_class = radar_category(r["asset"])
        judgment = {"direction": r["direction"], "conviction": r["conviction"],
                    "vol_regime": r["vol_regime"]}
        emp = calibrate.forecast(judgment, {}, r["asset"], asset_class,
                                 atr_sig, close_sig, table)

        signal = _ensemble_signal(con, r["asset"], r["date"])
        if signal is None:
            no_ensemble_match += 1
            ens_atr = None
        else:
            ens_direction = "up" if signal == "BUY" else "down"
            r["ensemble_direction"] = ens_direction
            ens_judgment = {**judgment, "direction": ens_direction}
            ens = calibrate.forecast(ens_judgment, {}, r["asset"], asset_class,
                                     atr_sig, close_sig, table)
            ens_atr = payoff.ret_atr(ens["pct"], atr_sig, close_sig)

        rows.append(r)
        zero.append(0.0)
        empirical.append(payoff.ret_atr(emp["pct"], atr_sig, close_sig))
        ensemble.append(ens_atr)
    con.close()
    return (rows, {"zero": zero, "empirical": empirical, "ensemble": ensemble},
            no_forecast, no_ensemble_match)


def cmd_score(args):
    from core.analyst.score import field_usage, standings
    from core.analyst.score import verdict as analyst_verdict

    if not os.path.exists(store.DB_PATH):
        print("[analyst] no market.db - run the data pipeline "
              "(data_engine.py / predict.py) first.")
        return 1

    table = _load_table() or {"asset": {}, "class": {}}
    rows, baselines, no_forecast, no_ensemble_match = _score_baselines(table)

    s = standings(rows, baselines)
    print(f"[analyst] scored rows: {len(rows)} "
          f"({no_forecast} skipped without a forecast; "
          f"{no_ensemble_match} of the {len(rows)} counted still lack a "
          f"matching prediction_log signal and are absent only from the "
          f"ensemble comparison)")
    print(f"[analyst] standings: {s}")

    v = analyst_verdict(s, len(rows))
    print(f"[analyst] verdict: {v['verdict']} on {len(rows)} scored judgments")
    for c in v["checks"]:
        if not c["ok"]:
            print("            missing: %-16s %s" % (c["name"], c["want"]))

    from core.analyst import score as _score
    for key in ("mode", "brain"):
        for name, g in sorted(_score.by_group(rows, key).items()):
            hit = "-" if g["hit"] is None else "%.3f" % g["hit"]
            print("[analyst] %-5s %-34s n=%-4d hit %s" % (key, name, g["n"], hit))
    rv = _score.revision_scores(rows)
    if rv["n"]:
        print("[analyst] revisions vs the calls they replaced: n=%d, revised hit %.3f, "
              "original hit %.3f" % (rv["n"], rv["revised_hit"], rv["original_hit"]))
    fr = _score.flip_rate(store.all_rows())
    if fr["rejudged"]:
        print("[analyst] long-horizon calls re-judged before they resolved: %d, "
              "reversed %d (%.0f%%)" % (fr["rejudged"], fr["flipped"], 100 * fr["rate"]))
    for role, g in sorted(_score.by_role(store.team_scored_rows()).items()):
        print("[analyst] role  %-34s n=%-4d hit %s" % (
            role, g["n"], "-" if g["hit"] is None else "%.3f" % g["hit"]))
    # Does the critic help? The same rows scored on the verdict BEFORE it.
    criticised = [r for r in rows if r.get("pre_critic_json")]
    if criticised:
        pre = [dict(r, direction=json.loads(r["pre_critic_json"]).get("direction"))
               for r in criticised]
        after, before = _score.by_group(criticised, "mode"), _score.by_group(pre, "mode")
        for name in sorted(after):
            print("[analyst] critic %-5s hit before %s after %s (n=%d)" % (
                name, before[name]["hit"], after[name]["hit"], after[name]["n"]))
    c = _score.clean_hit(rows)
    print("[analyst] without noise: n=%d hit %s (noise share %s)" % (
        c["n"], "-" if c["hit"] is None else "%.3f" % c["hit"],
        "-" if c["noise_share"] is None else "%.0f%%" % (100 * c["noise_share"])))

    if getattr(args, "fields", False):
        fu = field_usage(rows)
        print(f"[analyst] fields: {len(fu['fields'])} ever cited over "
              f"{fu['n']} directional judgments, {fu['measurable']} with "
              f"enough of both sides to test")
        for name, e in sorted(fu["fields"].items(),
                              key=lambda kv: -kv[1]["cited"]):
            hw = "-" if e["hit_with"] is None else "%.2f" % e["hit_with"]
            ho = "-" if e["hit_without"] is None else "%.2f" % e["hit_without"]
            print("    %-26s cited %3d   hit %s vs %s   %s"
                  % (name, e["cited"], hw, ho, e["verdict"]))
    return 0


def _recent_dates(n, asset="SP500"):
    """The last n trading dates, oldest first, from the bars themselves.

    Off a liquid asset's own bar dates rather than a calendar: a weekend or a
    holiday has no bar, and a judgment dated on one would have no outcome to be
    scored against. The last date is excluded because its horizon has not
    elapsed, so it could never be backfilled.
    """
    from core.track_record import ohlc_series

    bars = ohlc_series(asset, days=n + 40)
    dates = [b["date"] for b in bars][:-1]
    return dates[-n:] if n else []


def cmd_brains(args):
    """Which model each role uses, and optionally one short call to each."""
    from core.analyst import brains

    for pair in getattr(args, "set", None) or []:
        name, _, value = pair.partition("=")
        key = brains.env_key(name)
        if key is None:
            print("  refused: %r is not a role or a menu setting" % name)
            return 1
        try:
            brains.persist(key, value)
        except ValueError as exc:
            print("  refused: %s" % exc)
            return 1
        print("  saved %s in .env" % key)
    for name in getattr(args, "unset", None) or []:
        key = brains.env_key(name)
        if key is None:
            print("  refused: %r is not a role or a menu setting" % name)
            return 1
        brains.forget(key)
        print("  removed %s from .env" % key)
    if getattr(args, "cloud_key", False):
        import getpass
        key = getpass.getpass("Ollama Cloud API key (input hidden): ").strip()
        if not key:
            print("  nothing entered, key unchanged")
            return 1
        brains.persist("OLLAMA_API_KEY", key)
        print("  saved OLLAMA_API_KEY in .env")

    seen = {}
    for role in brains.ROLES:
        lab = brains.label(role)
        spc = brains.seconds_per_call(role)
        print("  %-12s %-34s %s" % (role, lab, "-" if spc is None else "%.0fs/call" % spc))
        seen.setdefault(lab, role)
    if not getattr(args, "ping", False):
        return 0
    bad = 0
    for lab, role in seen.items():
        try:
            out = brains.call_for(role)("Reply with the single word OK.")
            print("  ping %-34s ok (%r)" % (lab, (out or "")[:20]))
        except Exception as exc:
            bad += 1
            print("  ping %-34s FAILED: %s" % (lab, str(exc)[:160]))
    return 1 if bad else 0


def cmd_auto(args):
    """The scout picks the assets, the analyst (solo or team) judges them, and
    the day goes to reports/. Learns from newly scored calls first."""
    import datetime

    from core.analyst import brains, lessons, report, scout
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    if (os.getenv("GTRADE_ANALYST") or "1").strip() == "0":
        print("[analyst] disabled (GTRADE_ANALYST=0); auto spends nothing.")
        return 1
    if not _load_table():
        print("[analyst] no payoff_stats.json - run train_payoff.py first.")
        return 1
    mode = getattr(args, "mode", None) or os.getenv("GTRADE_ANALYST_MODE") or "solo"
    try:
        max_assets = int(getattr(args, "max_assets", 0)
                         or os.getenv("GTRADE_ANALYST_AUTO_MAX") or 5)
    except ValueError:
        max_assets = 5
    try:
        store.backfill_outcomes()
        print("[analyst] %d new lesson(s)" % lessons.learn(brains.call_for("memory")))
        _daily_macro()
        _weekly_recheck()
        picks = scout.pick(brains.call_for("scout"), scout.summary(panel=panel_assets()),
                           max_assets=max_assets)
    except (TerminalCallError, ProviderUnavailable) as exc:
        print("[analyst] auto stopped: %s" % exc)
        return 1
    if not picks:
        print("[analyst] the scout found nothing to look at.")
        return 0
    scout.log_picks(datetime.date.today().isoformat(), picks, brains.label("scout"))
    for p in picks:
        print("[analyst] %-10s %s (%s)" % (p["asset"], p["reason"], p["by"]))
    run_args = argparse.Namespace(
        assets=",".join(p["asset"] for p in picks), mode=mode,
        mode_label="auto-" + mode, skip_judged=True, depth=getattr(args, "depth", None),
        horizons=getattr(args, "horizons", None) or os.getenv("GTRADE_ANALYST_HORIZONS", "1"),
        llm=None, model=None, panel=False, max_calls=0, back=0, as_of=None)
    rc = cmd_run(run_args)
    # Named by calendar day; each pick is shown at its own last bar date.
    path = report.write_daily(datetime.date.today().isoformat(), picks,
                              mode_label="auto-" + mode,
                              path_dir=getattr(args, "report_dir", None) or "reports")
    print("[analyst] report: %s" % path)
    return rc


def _daily_macro():
    """Today's top-down view, once a day. A failure is reported, never fatal:
    the assets are still judged, just without the view."""
    import datetime

    from core.analyst import brains, macro

    day = datetime.date.today().isoformat()
    if macro.has(day):
        return
    print("[analyst] macro view for %s, brain %s" % (day, brains.label("macro")))
    try:
        ok = macro.run(brains.call_for("macro"), today=day, brain=brains.label("macro"))
        print("[analyst] macro view %s" % ("saved" if ok else "not produced (no evidenced driver)"))
    except Exception as exc:
        print("[analyst] macro view failed: %s" % exc)


def _weekly_recheck():
    """Re-verify the source registry when any source was last checked a week ago."""
    import datetime

    from core.analyst import hunt

    cut = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()
    if any(r["status"] != "off" and (r["verified_at"] or "") < cut for r in hunt.listing()):
        good, bad = hunt.recheck()
        print("[analyst] sources re-checked: %d working, %d broken" % (good, bad))


def cmd_macro(args):
    """Build (or rebuild) today's macro view and print it."""
    import datetime

    from core.analyst import brains, macro

    if args.brain:
        brains.parse(args.brain)
        os.environ["GTRADE_ANALYST_BRAIN_MACRO"] = args.brain
    day = datetime.date.today().isoformat()
    ok = macro.run(brains.call_for("macro"), today=day, brain=brains.label("macro"))
    view = macro.for_date(day, "us")
    if not ok or view is None:
        print("[analyst] no macro view: the brain gave no driver backed by raw data")
        return 1
    print("[analyst] regime: %s" % view["regime"])
    for d in view["drivers"]:
        print("  - %s" % d)
    return 0


def _hunt_markets():
    from core.analyst import hunt

    return hunt.MARKETS


def cmd_hunt(args):
    """The hunter brain proposes raw sources for a market; code keeps the real ones."""
    from core.analyst import brains, hunt
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    if args.brain:
        brains.parse(args.brain)
        os.environ["GTRADE_ANALYST_BRAIN_HUNTER"] = args.brain
    markets = hunt.MARKETS if args.market == "all" else (args.market,)
    for market in markets:
        print("[analyst] hunting raw sources: %s, brain %s" % (market, brains.label("hunter")))
        call = brains.call_for("hunter")
        try:
            hunt.run(market, call, brain=getattr(call, "last_label", brains.label("hunter")))
        except (TerminalCallError, ProviderUnavailable) as exc:
            print("[analyst] hunt stopped: %s" % exc)
            return 1
    return 0


def cmd_sources(args):
    """List the source registry; switch a source off or on; re-check them all."""
    from core.analyst import hunt

    for name, status in ((args.off, "off"), (args.on, "verified")):
        if name:
            n = hunt.set_status(name, status)
            print("[analyst] %s: %s" % (name, status if n else "no such source"))
    if args.recheck:
        good, bad = hunt.recheck()
        print("[analyst] re-checked: %d working, %d broken" % (good, bad))
    rows = hunt.listing()
    if not rows:
        print("[analyst] no sources yet; run: python analyst.py hunt --market all")
    for r in rows:
        print("  %-9s %-9s %-28s %s  (%s, %s)" % (r["status"], r["market"], r["name"],
                                                r["fields"] or "", r["found_by"],
                                                r["verified_at"]))
    return 0


def cmd_skills(args):
    """List or toggle domain playbooks loaded from analyst_skills/."""
    from core.analyst import skills as _skills

    enable_name = (getattr(args, "enable", "") or "").strip()
    disable_name = (getattr(args, "disable", "") or "").strip()
    if enable_name:
        item = _skills.set_skill_enabled(enable_name, True)
        if item is None:
            print("[analyst] unknown skill: %s" % enable_name)
            return 1
        print("[analyst] skill %s: enabled" % item["name"])
        return 0
    if disable_name:
        item = _skills.set_skill_enabled(disable_name, False)
        if item is None:
            print("[analyst] unknown skill: %s" % disable_name)
            return 1
        print("[analyst] skill %s: disabled" % item["name"])
        return 0

    items = _skills.list_skills()
    if not items:
        print("[analyst] no skills found in %s" % _skills.SKILLS_DIR)
        return 0
    print("[analyst] %d skill(s) in %s:" % (len(items), _skills.SKILLS_DIR))
    for item in items:
        state = "ON " if item["enabled"] else "OFF"
        markets = ",".join(item.get("markets") or ["ALL"])
        triggers = ",".join(item.get("triggers") or []) or "-"
        print("  [%s] %-18s markets=%-12s triggers=%-24s %s"
              % (state, item["name"], markets, triggers, item.get("description") or item["title"]))
    return 0


def cmd_learn(args):
    """A lesson for every scored judgment that has none, by the memory brain."""
    from core.analyst import brains, lessons
    from core.llm_proposer import ProviderUnavailable, TerminalCallError

    try:
        n = lessons.learn(brains.call_for("memory"), limit=getattr(args, "limit", 20))
    except (TerminalCallError, ProviderUnavailable) as exc:
        print("[analyst] learn stopped: %s" % exc)
        return 1
    print("[analyst] wrote %d lesson(s)" % n)
    return 0


LLM_CHOICES = ("anthropic", "openai", "ollama", "ollama-cloud", "claude-code")


def main(argv=None):
    import urllib3  # GTRADE_SSL_VERIFY=0 behind the proxy, as in data_engine

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    args = build_parser().parse_args(argv)
    return args.fn(args)


def build_parser():
    p = argparse.ArgumentParser(description="analyst agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--assets", help="comma-separated assets to judge now, "
                                      "instead of the watchlist")
    run.add_argument("--llm", choices=LLM_CHOICES,
                     help="provider for this run only")
    run.add_argument("--model", help="model name for this run only")
    run.add_argument("--revise", action="store_true",
                     help="with GTRADE_ANALYST_HOLD_CALLS=1, replace calls still in "
                          "force anyway (by default every run re-judges them)")
    run.add_argument("--mode", choices=("solo", "team"),
                     help="solo = one analyst; team = four specialists and a lead "
                          "(about five times the calls). Default GTRADE_ANALYST_MODE or solo")
    run.add_argument("--depth", choices=("brief", "full", "deep"),
                     help="how much reasoning to ask for. Default: full for a "
                          "named asset, brief for a sweep. deep = full plus a "
                          "critic pass that argues against the verdict")
    run.add_argument("--panel", action="store_true",
                     help="judge the fixed panel instead of the watchlist. The "
                          "watchlist is a moving set, so per-asset statistics "
                          "never accumulate; the panel is the same names every "
                          "day. Override the list with GTRADE_ANALYST_PANEL")
    run.add_argument("--max-calls", dest="max_calls", type=int, default=0,
                     help="refuse to start if assets x horizons exceeds this. "
                          "0 = no ceiling. Checked BEFORE the first call, so a "
                          "run that would overspend costs nothing")
    run.add_argument("--horizons", default=os.getenv("GTRADE_ANALYST_HORIZONS", "1,20"),
                     help="comma-separated horizons in exchange trading days "
                          "(default GTRADE_ANALYST_HORIZONS, else 1,20): "
                          "5 is a week, 20 a month, for every class; crypto "
                          "is scored over the same calendar span (20 -> 28 bars). "
                          "Each is its own question and its own LLM call; the "
                          "log's primary key has carried a horizon column since "
                          "it was written and nothing ever used it")
    run.add_argument("--back", type=int, default=0, metavar="N",
                     help="judge the last N TRADING dates instead of today, "
                          "oldest first, each with its own rewound dossier. "
                          "This is how the log reaches a sample without waiting "
                          "months; see --as-of for what a rewind can and cannot "
                          "restore")
    run.add_argument("--as-of", dest="as_of",
                     help="judge a PAST date (YYYY-MM-DD) instead of today. The "
                          "dossier is rewound: fundamentals and the three "
                          "market classifiers cannot be, "
                          "so they come back blank rather than carrying data "
                          "from after the date being judged")
    run.add_argument("--skill", dest="skills", action="append", default=None,
                     help="explicit domain playbook slug to load (repeatable, "
                          "max 2; omit to auto-select by market and triggers)")
    run.set_defaults(fn=cmd_run)
    sc = sub.add_parser("score")
    sc.add_argument("--fields", action="store_true",
                    help="per-field usage: how often the model cites each "
                         "dossier field and whether citing it pays")
    sc.set_defaults(fn=cmd_score)
    sub.add_parser("backfill").set_defaults(fn=cmd_backfill)
    it = sub.add_parser("intraday", help="one judgment of the NEXT session per "
                                         "asset: direction, gap, range, stand aside")
    it.add_argument("--assets", help="comma-separated assets, instead of the "
                                     "intraday panel (GTRADE_ANALYST_INTRADAY_PANEL)")
    it.add_argument("--llm", choices=LLM_CHOICES,
                    help="provider for this run only")
    it.add_argument("--model", help="model name for this run only")
    it.add_argument("--depth", choices=("brief", "full"),
                    help="default: full for named assets, brief for the panel")
    it.add_argument("--back", type=int, default=0, metavar="N",
                    help="judge the last N trading dates, oldest first. News, "
                         "fundamentals and the calendar are blank on a rewind, "
                         "so stand-aside is only tested by live runs")
    it.add_argument("--as-of", dest="as_of", help="judge a past date (YYYY-MM-DD)")
    it.set_defaults(fn=cmd_intraday)
    sub.add_parser("intraday-score", help="fill finished sessions, then score the "
                                          "four intraday questions"
                   ).set_defaults(fn=cmd_intraday_score)
    au = sub.add_parser("auto", help="the scout picks assets, then a run and a daily report")
    au.add_argument("--max-assets", dest="max_assets", type=lambda v: max(1, int(v)), default=0,
                    help="default GTRADE_ANALYST_AUTO_MAX or 5")
    au.add_argument("--mode", choices=("solo", "team"), help="default GTRADE_ANALYST_MODE or solo")
    au.add_argument("--depth", choices=("brief", "full", "deep"))
    au.add_argument("--horizons", default=None)
    au.add_argument("--report-dir", dest="report_dir", default="reports")
    au.set_defaults(fn=cmd_auto)
    ln = sub.add_parser("learn", help="write lessons from scored judgments")
    ln.add_argument("--limit", type=int, default=20, help="at most this many per run")
    ln.set_defaults(fn=cmd_learn)
    br = sub.add_parser("brains", help="which model each analyst role uses")
    br.add_argument("--ping", action="store_true", help="one short call per distinct brain")
    br.add_argument("--set", action="append", metavar="ROLE=provider:model",
                    help="save a role's brain (or default=..., or a menu setting "
                         "such as GTRADE_OLLAMA_MIN_FREE_MB=3500) in .env")
    br.add_argument("--unset", action="append", metavar="ROLE",
                    help="remove a role's brain from .env")
    br.add_argument("--cloud-key", dest="cloud_key", action="store_true",
                    help="enter OLLAMA_API_KEY without echoing it, saved in .env")
    br.set_defaults(fn=cmd_brains)
    hu = sub.add_parser("hunt", help="find new raw data sources for a market")
    hu.add_argument("--market", default="all", choices=("all",) + _hunt_markets())
    hu.add_argument("--brain", default="", help="provider:model for this hunt only")
    hu.set_defaults(fn=cmd_hunt)
    so = sub.add_parser("sources", help="the raw source registry")
    so.add_argument("--off", default="", help="switch a source off")
    so.add_argument("--on", default="", help="switch a source back on")
    so.add_argument("--recheck", action="store_true", help="re-verify every source")
    so.set_defaults(fn=cmd_sources)
    ma = sub.add_parser("macro", help="today's top-down view from raw data")
    ma.add_argument("--brain", default="", help="provider:model for this run only")
    ma.set_defaults(fn=cmd_macro)
    sk = sub.add_parser("skills", help="list or toggle domain playbooks in analyst_skills/")
    sk.add_argument("--enable", default="", help="enable a skill by slug")
    sk.add_argument("--disable", default="", help="disable a skill by slug")
    sk.set_defaults(fn=cmd_skills)
    return p


if __name__ == "__main__":
    sys.exit(main())
