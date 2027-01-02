"""The recommendation rule: what a decision needs, and whether it has earned it."""
import sqlite3

import pandas as pd
import pytest

from core import recommendation as rec


def test_acc_needed_reproduces_the_two_worked_figures():
    assert rec.acc_needed(0.005, 0.0183) == pytest.approx(0.6366, abs=1e-3)
    assert rec.acc_needed(0.005, 0.0410) == pytest.approx(0.5610, abs=1e-3)
    assert rec.acc_needed(0.005, None) is None
    assert rec.acc_needed(0.005, 0.0) is None


def test_round_trip_cost_uses_the_forex_pair_for_forex():
    from core.backtesting import COMMISSION, FOREX_COMMISSION, FOREX_SLIPPAGE, SLIPPAGE
    assert rec.round_trip_cost("SBER") == pytest.approx(2 * (COMMISSION + SLIPPAGE))
    assert rec.round_trip_cost("EURUSD", forex={"EURUSD"}) == pytest.approx(
        2 * (FOREX_COMMISSION + FOREX_SLIPPAGE))


def test_wilson_lower_bound():
    assert rec.wilson_lower(0, 0) is None
    assert rec.wilson_lower(60, 100) == pytest.approx(0.502, abs=2e-3)
    assert rec.wilson_lower(100, 100) > 0.96


def test_typical_move_is_the_median_absolute_move_over_the_hold():
    closes = [100, 110, 100, 110, 100, 110]
    assert rec.typical_move(closes, 1) == pytest.approx(0.100, abs=1e-6)
    assert rec.typical_move([100], 1) is None


def test_hold_falls_back_to_the_pooled_median_when_the_asset_has_few_positions():
    assert rec.hold_from_positions([3] * 10, pooled=7) == 3
    assert rec.hold_from_positions([3] * 9, pooled=7) == 7
    assert rec.hold_from_positions([], pooled=None) == 1


def test_entry_outcomes_score_direction_over_the_hold_and_skip_immature_rows():
    dates = ["d0", "d1", "d2", "d3"]
    closes = {"d0": 100, "d1": 101, "d2": 99, "d3": 105}
    rows = [{"date": "d0", "timing_action": "ENTER:+1"},   # d0 -> d2: 100 -> 99, wrong
            {"date": "d1", "timing_action": "ENTER:-1"},   # d1 -> d3: 101 -> 105, wrong
            {"date": "d2", "timing_action": "ENTER:+1"},   # d2 -> d4 missing: immature
            {"date": "d0", "timing_action": "HOLD"}]       # not an entry
    assert rec.entry_outcomes(rows, closes, dates, hold=2) == [False, False]


def test_record_pools_all_assets_below_min_record():
    own = [True] * 10
    pooled = [True] * 40 + [False] * 60
    r = rec.record_of(own, pooled)
    assert r["pooled"] is True and r["n"] == 100 and r["hit"] == pytest.approx(0.4)
    r = rec.record_of([True] * 30, pooled)
    assert r["pooled"] is False and r["n"] == 30 and r["hit"] == 1.0


def test_headline_enter_needs_the_lower_bound_above_the_break_even():
    good = {"hit": 0.9, "n": 100, "lower": 0.82, "pooled": False}
    weak = {"hit": 0.52, "n": 100, "lower": 0.42, "pooled": False}
    assert rec.headline("ENTER:+1", "FLAT", good, 0.56, 5)[0] == "ENTER LONG"
    assert rec.headline("ENTER:-1", "FLAT", good, 0.56, 5)[0] == "ENTER SHORT"
    head, reason = rec.headline("ENTER:+1", "FLAT", weak, 0.56, 5)
    assert head == "FLAT" and "no proven edge" in reason and "56%" in reason


def test_headline_exit_always_hold_when_open_and_stay_out_is_flat():
    none = {"hit": None, "n": 0, "lower": None, "pooled": True}
    assert rec.headline("EXIT", "LONG", none, None, 3)[0] == "EXIT"
    assert rec.headline("HOLD", "SHORT", none, None, 3)[0] == "HOLD"
    assert rec.headline("STAY_OUT", "FLAT", none, None, 3)[0] == "FLAT"


def test_headline_without_a_timing_decision_is_flat():
    none = {"hit": None, "n": 0, "lower": None, "pooled": True}
    head, reason = rec.headline(None, "FLAT", none, 0.6, 3)
    assert head == "FLAT" and "no timing decision" in reason


_COLS = ("date TEXT, asset TEXT, signal TEXT, probability REAL, actual_next_ret REAL, "
         "correct INTEGER, cb_prob REAL, lstm_prob REAL, meta_prob REAL, sig_shown TEXT, "
         "gate_reason TEXT, timing_action TEXT, timing_reason TEXT, shadow_action TEXT, "
         "tf_prob REAL, tcn_prob REAL, model_prob REAL, har_typical REAL, har_q90 REAL")


def _journal_db(tmp_path, asset, closes, actions):
    """A market.db with one asset: `closes` daily bars and a journal row per bar."""
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE prediction_log ({_COLS})")
    dates = list(pd.bdate_range("2026-01-01", periods=len(closes)).strftime("%Y-%m-%d"))
    pd.DataFrame({"Date": dates, "open": closes, "high": closes, "low": closes,
                  "close": closes}).to_sql(asset.lower(), con, index=False)
    for i, (d, act) in enumerate(zip(dates, actions)):
        sig = "BUY" if act in ("ENTER:+1", "HOLD") else "WAIT"
        nxt = closes[i + 1] / closes[i] - 1 if i + 1 < len(closes) else None
        con.execute("INSERT INTO prediction_log (date, asset, signal, probability, "
                    "actual_next_ret, sig_shown, timing_action, har_typical) "
                    "VALUES (?,?,?,?,?,?,?,?)", (d, asset, sig, 0.6, nxt, sig, act, 0.02))
    con.commit()
    con.close()
    return path, dates


def _no_levels(asset, row, segment):
    return {"status": "ok", "entry_low": None, "entry_high": None, "stop": None,
            "trailing": False}


def test_an_always_right_journal_earns_an_enter_headline(tmp_path):
    # price rises every bar; every other bar is an ENTER long (positive control)
    closes = [100 * 1.01 ** i for i in range(200)]
    actions = ["ENTER:+1" if i % 2 == 0 else "EXIT" for i in range(200)]
    actions[-1] = "ENTER:+1"
    path, _ = _journal_db(tmp_path, "XX", closes, actions)
    t = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    assert t["headline"] == "ENTER LONG"
    assert t["record"]["hit"] == 1.0 and t["record"]["n"] >= rec.MIN_RECORD
    assert t["target"] > t["close"]


def test_a_coin_flip_journal_stays_flat(tmp_path):
    # price alternates, so an ENTER long is right half the time
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    actions = ["ENTER:+1"] * 200
    path, _ = _journal_db(tmp_path, "XX", closes, actions)
    t = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    assert t["headline"] == "FLAT" and "no proven edge" in t["reason"]
    assert t["raw"]["signal"] == "BUY"


def test_an_asset_without_prices_still_gets_a_ticket(tmp_path):
    path, _ = _journal_db(tmp_path, "XX", [100.0, 101.0], ["ENTER:+1", "ENTER:+1"])
    con = sqlite3.connect(path)
    con.execute("DROP TABLE xx")
    con.commit()
    con.close()
    t = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    assert t["headline"] == "FLAT" and t["move"] is None and t["acc_needed"] is None


def _t(side=1, low=99.0, high=100.0, stop=97.0, target=104.0):
    return {"side": side, "entry_low": low, "entry_high": high, "stop": stop, "target": target}


def _bar(price, ts="2026-10-12 10:00:00"):
    return [{"ts": ts, "close": price}]


NOW = pd.Timestamp("2026-10-12 12:00:00", tz="UTC")


def test_intraday_states_for_a_long():
    assert rec.intraday_state(_t(), _bar(99.5), NOW)["state"] == "in_entry_zone"
    assert rec.intraday_state(_t(), _bar(101.0), NOW)["state"] == "chasing"
    assert rec.intraday_state(_t(), _bar(98.0), NOW)["state"] == "before_zone"
    assert rec.intraday_state(_t(), _bar(96.0), NOW)["state"] == "stop_crossed"
    assert rec.intraday_state(_t(), _bar(105.0), NOW)["state"] == "target_reached"


def test_intraday_states_for_a_short_mirror_the_long():
    t = _t(side=-1, low=100.0, high=101.0, stop=103.0, target=96.0)
    assert rec.intraday_state(t, _bar(99.0), NOW)["state"] == "chasing"
    assert rec.intraday_state(t, _bar(104.0), NOW)["state"] == "stop_crossed"
    assert rec.intraday_state(t, _bar(95.0), NOW)["state"] == "target_reached"


def test_no_bars_no_levels_and_stale_bars():
    assert rec.intraday_state(_t(), [], NOW)["state"] == "no_bars"
    assert rec.intraday_state(_t(side=0), _bar(99.5), NOW)["state"] == "no_levels"
    old = rec.intraday_state(_t(), _bar(99.5, ts="2026-10-10 10:00:00"), NOW)
    assert old["stale"] is True and old["state"] == "in_entry_zone"
    tz = rec.intraday_state(_t(), _bar(99.5, ts="2026-10-12T11:00:00+03:00"), NOW)
    assert tz["stale"] is False


def test_the_journal_replaces_the_replay_from_min_record_rows(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, _ = _journal_db(tmp_path, "XX", closes, ["ENTER:+1"] * 200)
    few = rec.build_tickets(path, levels_fn=_no_levels,
                            journal_record=lambda a: [True] * 5)["XX"]
    assert few["record"]["source"] == "replay"
    many = rec.build_tickets(path, levels_fn=_no_levels,
                             journal_record=lambda a: [True] * 40)["XX"]
    assert many["record"]["source"] == "journal" and many["record"]["hit"] == 1.0


def test_replay_and_journal_agree_on_the_same_entries(tmp_path, monkeypatch):
    import performance_tracker as pt
    closes = [100 * 1.01 ** i if i % 3 else 100 * 1.01 ** i * 0.97 for i in range(80)]
    path, dates = _journal_db(tmp_path, "XX", closes, ["ENTER:+1"] * 80)
    con = sqlite3.connect(path)
    pd.DataFrame({"Date": dates, "Open": closes, "High": closes, "Low": closes,
                  "Close": closes}).to_sql("xx", con, index=False, if_exists="replace")
    con.commit()
    con.close()
    monkeypatch.setattr(pt, "DB_PATH", path)
    monkeypatch.setattr(pt, "_ENGINE", None)
    ticket = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    for d in dates[:60]:
        pt.log_recommendations({"XX": ticket | {"headline": "ENTER LONG", "side": 1,
                                                "raw": {"timing_action": "ENTER:+1"}}},
                               date=d)
    pt.update_recommendation_outcomes()
    journal = pt.recommendation_record("XX")
    by_date = dict(zip(dates, closes))
    replay = rec.entry_outcomes([{"date": d, "timing_action": "ENTER:+1"} for d in dates[:60]],
                                by_date, dates, ticket["hold"])
    assert journal == replay and len(journal) == 60 and not all(journal)


def test_recommendations_has_one_cache_layer_and_my_positions_keeps_its_own():
    from core import dashboard
    assert not hasattr(dashboard.recommendations.__wrapped__, "__wrapped__")
    assert hasattr(dashboard.my_positions, "__wrapped__")


def test_cache_clear_can_keep_the_tickets():
    from core import dashboard
    dashboard._CACHE[("recommendations", (), ())] = (0.0, {"X": 1})
    dashboard._CACHE[("news_digest", (), ())] = (0.0, [])
    dashboard.cache_clear(keep=("recommendations",))
    assert ("recommendations", (), ()) in dashboard._CACHE
    assert ("news_digest", (), ()) not in dashboard._CACHE
    dashboard.cache_clear()


def test_exit_carries_the_side_the_timing_layer_entered(tmp_path):
    closes = [100.0 + i for i in range(12)]
    actions = ["ENTER:+1", "HOLD", "HOLD"] + ["STAY_OUT"] * 8 + ["EXIT"]
    path, _ = _journal_db(tmp_path, "XX", closes, actions)
    t = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    assert t["headline"] == "EXIT" and t["side"] == 1


def test_timing_hold_under_a_flat_ribbon_does_not_claim_it_stays_out():
    none = {"hit": None, "n": 0, "lower": None, "pooled": True}
    head, reason = rec.headline("HOLD", "FLAT", none, None, 2)
    assert head == "FLAT" and "stays out" not in reason and "holds a position" in reason


def test_the_ticket_close_is_the_close_of_its_own_date(tmp_path):
    closes = [100.0 + i for i in range(20)]
    path, dates = _journal_db(tmp_path, "XX", closes, ["STAY_OUT"] * 20)
    con = sqlite3.connect(path)
    con.execute("DELETE FROM prediction_log WHERE date > ?", (dates[16],))
    con.commit()
    con.close()
    t = rec.build_tickets(path, levels_fn=_no_levels)["XX"]
    assert t["date"] == dates[16] and t["close"] == closes[16]


def _ta_event(side=1, sig="rsi_2", hit=0.61, n=84):
    return {"signal": sig, "label": "Connors RSI(2) below 10 / above 90", "side": side,
            "horizon": 5, "hit": hit, "n": n, "bar": 0.56, "drift": 0.52, "q": 0.01}


def test_rule_version_is_rec_v2():
    assert rec.RULE_VERSION == "rec-v3"


def test_a_proven_ta_event_turns_flat_into_enter(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, _ = _journal_db(tmp_path, "XX", closes, ["STAY_OUT"] * 200)
    t = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [_ta_event()])["XX"]
    assert t["headline"] == "ENTER LONG" and t["reason"].startswith("TA: ")
    assert t["hold"] == 5 and "61%" in t["reason"]


def test_conflicting_proven_ta_events_stay_flat():
    head = rec.ta_headline([_ta_event(1), _ta_event(-1, sig="cci_100")])
    assert head[0] == "FLAT" and "conflicting" in head[1]


def test_exit_keeps_priority_over_ta(tmp_path):
    closes = [100.0 + i for i in range(12)]
    actions = ["ENTER:+1", "HOLD", "HOLD"] + ["STAY_OUT"] * 8 + ["EXIT"]
    path, _ = _journal_db(tmp_path, "XX", closes, actions)
    t = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [_ta_event(-1)])["XX"]
    assert t["headline"] == "EXIT"


def test_no_ta_data_behaves_like_rec_v1(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, _ = _journal_db(tmp_path, "XX", closes, ["ENTER:+1"] * 200)
    t = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [])["XX"]
    assert t["headline"] == "FLAT" and t["ta"] == []


def test_a_ta_event_from_an_earlier_day_does_not_drive_today(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, dates = _journal_db(tmp_path, "XX", closes, ["STAY_OUT"] * 200)
    old = _ta_event() | {"date": dates[-2]}
    t = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [old])["XX"]
    assert t["headline"] == "FLAT" and t["ta"] == []


def test_a_ta_entry_gets_levels_for_its_own_side(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, _ = _journal_db(tmp_path, "XX", closes, ["ENTER:+1"] * 200)
    rows = []

    def levels(asset, row, segment):
        rows.append(dict(row))
        return {"status": "ok", "entry_low": 1.0, "entry_high": 2.0, "stop": 3.0}
    t = rec.build_tickets(path, levels_fn=levels, ta_fn=lambda a: [_ta_event(-1)])["XX"]
    assert t["headline"] == "ENTER SHORT"
    assert rows[-1]["timing_action"] == "ENTER:-1" and rows[-1]["sig_shown"] == "SELL"


def test_multi_engine_synthesis_uses_session_rl_and_fundamentals_not_only_ta(tmp_path):
    closes = [100 * (1.01 if i % 2 else 1.0) for i in range(200)]
    path, _ = _journal_db(tmp_path, "XX", closes, ["STAY_OUT"] * 200)

    # 1a. Session timing policy enter long alone (no confirming pillar) is held back
    ctx_sp_solo = {
        "session_timing_assets": {"XX": {"action": "ENTER:+1", "pos": 1}},
        "session_timing_mkts": {"US": {"trade_hit": 0.908, "trades": 87}},
        "asset_market": {"XX": "US"},
        "session_assets": {}, "hybrid": {}, "guru": {}, "analyst": {},
        "storm": {}, "tail": {},
    }
    t_sp_solo = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [],
                                  multi_ctx=ctx_sp_solo)["XX"]
    assert t_sp_solo["headline"] == "FLAT"

    # 1b. Session timing policy enter long confirmed by an independent pillar (no opposition)
    ctx_sp = {
        "session_timing_assets": {"XX": {"action": "ENTER:+1", "pos": 1}},
        "session_timing_mkts": {"US": {"trade_hit": 0.908, "trades": 87}},
        "asset_market": {"XX": "US"},
        "session_assets": {},
        "hybrid": {"XX": {"pick": "TOP", "side": 1, "prob": 0.65}},
        "guru": {}, "analyst": {},
        "storm": {}, "tail": {},
    }
    t_sp = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [],
                             multi_ctx=ctx_sp)["XX"]
    assert t_sp["headline"] == "ENTER LONG"
    assert t_sp["source_tag"] == "session_policy"
    assert "Session Policy" in t_sp["reason"]

    # 1c. Session timing policy enter long opposed by strong pillar is blocked
    ctx_sp_opp = {
        **ctx_sp,
        "session_assets": {"XX": {"today": [{"side": "SELL", "target": "day", "strong": 1, "q": 0.05}]}},
    }
    t_sp_opp = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [],
                                 multi_ctx=ctx_sp_opp)["XX"]
    assert t_sp_opp["headline"] == "FLAT"

    # 2. Universal RL Suite consensus without TA
    rl_rec = {
        "consensus": "STRONG LONG", "side": 1, "rank": 0,
        "dpg": {"action": "BUY"}, "iql": {"action": "BUY", "adv": 0.015},
        "intraday": {"available": True, "decision": "EXECUTE NOW"},
    }
    ctx_empty = {
        "session_timing_assets": {}, "session_timing_mkts": {}, "asset_market": {},
        "session_assets": {}, "hybrid": {}, "guru": {}, "analyst": {},
        "storm": {}, "tail": {},
    }
    dec_rl, _ = rec.synthesize_multi_engine("XX", [], rl_rec, ctx_empty)
    assert dec_rl is not None
    assert dec_rl["headline"] == "ENTER LONG"
    assert dec_rl["source_tag"] == "rl_suite"
    assert "Universal RL" in dec_rl["reason"]

    # 3. Multi-factor confluence (Hybrid 5d + Guru Council + Analyst) without TA
    ctx_mf = {
        "session_timing_assets": {}, "session_timing_mkts": {}, "asset_market": {},
        "session_assets": {},
        "hybrid": {"XX": {"pick": "TOP", "side": 1, "prob": 0.65}},
        "guru": {"XX": {"verdict": "BUY", "side": 1, "pct": 85.0}},
        "analyst": {"XX": {"direction": "up", "side": 1, "conviction": 4, "horizon": 5}},
        "storm": {}, "tail": {},
    }
    t_mf = rec.build_tickets(path, levels_fn=_no_levels, ta_fn=lambda a: [],
                             multi_ctx=ctx_mf)["XX"]
    assert t_mf["headline"] == "ENTER LONG"
    assert t_mf["source_tag"] == "multi_factor"
    assert "Multi-Factor" in t_mf["reason"]
    assert len(t_mf["sources"]["pillars"]) == 3
