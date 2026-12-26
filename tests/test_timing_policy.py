"""Tests for core/timing_policy.py."""
import numpy as np

from core import timing_policy as tp
from core.timing_policy import display_label


def _arr(*vals):
    return np.asarray(vals, dtype=float)


def _apply(policy, probs, **kw):
    n = len(probs)
    kw.setdefault("buy_thr", 0.55)
    kw.setdefault("sell_thr", 0.45)
    kw.setdefault("atr", np.full(n, 0.02))
    kw.setdefault("taleb_hi", np.zeros(n, dtype=bool))
    kw.setdefault("risky", False)
    return policy.apply(_arr(*probs), **kw)


class TestBaselineIdentity:
    def test_default_params_equal_raw_signals(self):
        pol = tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))
        probs = [0.60, 0.60, 0.50, 0.40, 0.40, 0.50, 0.70]
        sides, _actions, _reasons = _apply(pol, probs)
        raw = [1, 1, 0, -1, -1, 0, 1]
        assert list(sides) == raw


class TestEntryRules:
    def test_entry_margin_blocks_weak_signal(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "entry_margin": 0.03})
        sides, _actions, reasons = _apply(pol, [0.56, 0.56])
        assert list(sides) == [0, 0]
        assert reasons[0] == "entry_margin"

    def test_confirm_days_delays_entry(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "confirm_days": 2})
        sides, actions, reasons = _apply(pol, [0.60, 0.60, 0.60])
        assert list(sides) == [0, 1, 1]
        assert reasons[0] == "confirm" and actions[1] == "ENTER"

    def test_taleb_margin_added_only_in_high_regime(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS,
                              "entry_margin_hi_taleb": 0.10})
        hi = np.asarray([True, False])
        sides, _, reasons = _apply(pol, [0.60, 0.60], taleb_hi=hi)
        assert list(sides) == [0, 1]
        assert reasons[0] == "entry_margin"

    def test_risky_margin(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS,
                              "entry_margin_risky": 0.10})
        sides, _, _ = _apply(pol, [0.60], risky=True)
        assert list(sides) == [0]

    def test_short_entry_symmetric(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "entry_margin": 0.03})
        sides, _, reasons = _apply(pol, [0.44, 0.40])
        assert list(sides) == [0, -1]
        assert reasons[0] == "entry_margin"


class TestExitRules:
    def test_hysteresis_holds_through_wobble(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "exit_hysteresis": 0.05})
        # enters at 0.60; prob dips to 0.52 (below buy_thr but above 0.55-0.05)
        sides, actions, _ = _apply(pol, [0.60, 0.52, 0.49])
        assert list(sides) == [1, 1, 0]
        assert actions[1] == "HOLD" and actions[2] == "EXIT"

    def test_flip_exits(self):
        pol = tp.RulesPolicy(dict(tp.DEFAULT_PARAMS))
        _sides, actions, reasons = _apply(pol, [0.60, 0.40])
        assert actions[1] == "EXIT" and reasons[1] == "flip"

    def test_max_hold_exits(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "max_hold_days": 2})
        sides, actions, reasons = _apply(pol, [0.60, 0.60, 0.60, 0.60])
        assert actions[2] == "EXIT" and reasons[2] == "max_hold"
        assert list(sides)[:3] == [1, 1, 0]

    def test_cooldown_blocks_reentry(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "max_hold_days": 2,
                              "cooldown_days": 2})
        _sides, actions, reasons = _apply(pol, [0.60] * 5)
        # enter@0, hold@1, max_hold exit@2, cooldown@3, cooldown expired -> enter@4
        assert actions[2] == "EXIT"
        assert actions[3] == "STAY_OUT" and reasons[3] == "cooldown"
        assert actions[4] == "ENTER"

    def test_trail_stop(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "trail_atr": 2.0})
        probs = [0.60, 0.60, 0.60, 0.60]
        next_ret = _arr(0.05, -0.03, -0.03, 0.0)  # peak .05, dd .06 > 2*.02
        _sides, actions, reasons = pol.apply(
            _arr(*probs), buy_thr=0.55, sell_thr=0.45,
            atr=np.full(4, 0.02), taleb_hi=np.zeros(4, dtype=bool),
            risky=False, next_ret=next_ret)
        assert "trail_stop" in reasons
        i = reasons.index("trail_stop")
        assert actions[i] == "EXIT"


class TestStepAndLoad:
    def test_policy_step_matches_apply(self):
        pol = tp.RulesPolicy({**tp.DEFAULT_PARAMS, "confirm_days": 1,
                              "exit_hysteresis": 0.05})
        probs = [0.60, 0.60, 0.52, 0.40]
        _sides, actions, _reasons = _apply(pol, probs)
        state = tp.FRESH_STATE.copy()
        for i, p in enumerate(probs):
            action, _reason, state = tp.policy_step(
                pol, p, 0.55, 0.45, 0.02, False, False, state)
            assert action == actions[i], f"bar {i}"

    def test_load_policy_missing(self, tmp_path):
        assert tp.load_policy(str(tmp_path / "nope.json")) is None

    def test_load_policy_roundtrip(self, tmp_path):
        import json
        p = tmp_path / "timing_policy.json"
        p.write_text(json.dumps(
            {"version": 1, "params": dict(tp.DEFAULT_PARAMS)}))
        pol = tp.load_policy(str(p))
        assert isinstance(pol, tp.RulesPolicy)

    def test_timing_on(self, monkeypatch):
        monkeypatch.delenv("GTRADE_TIMING_POLICY", raising=False)
        assert tp.timing_on() is False
        monkeypatch.setenv("GTRADE_TIMING_POLICY", "1")
        assert tp.timing_on() is True


def _seed_bar(db_path, asset, day, close=100.0):
    """Insert one price bar so log_prediction's _has_bar gate lets the row
    through (real schema: capital 'Date', lowercase table name/columns)."""
    import sqlite3
    con = sqlite3.connect(db_path)
    con.execute(f"CREATE TABLE IF NOT EXISTS {asset.lower()} (Date TEXT, close REAL)")
    con.execute(f"INSERT INTO {asset.lower()} VALUES (?, ?)", (day, close))
    con.commit()
    con.close()


class TestServeShadow:
    """Serve-side shadow integration: log_prediction gains two optional
    timing_* columns and performance_tracker.timing_state rebuilds the policy's
    position state from them. NOTE: log_prediction already takes a `date=`
    argument for exactly this purpose (see its docstring), so these tests reuse
    it rather than adding a redundant override kwarg. The real signature also
    gates every insert on `_has_bar` (a real price bar must exist for that
    asset/date), so each test seeds a matching price bar first."""

    def test_log_prediction_accepts_timing_fields(self, tmp_path, monkeypatch):
        import sqlite3
        from datetime import datetime

        import performance_tracker as pt

        db = str(tmp_path / "predictions.db")
        today = datetime.utcnow().strftime("%Y-%m-%d")
        _seed_bar(db, "TEST", today)
        monkeypatch.setattr(pt, "DB_PATH", db, raising=False)

        pt.log_prediction("TEST", "BUY", 0.61, cb_prob=0.6, lstm_prob=0.5,
                          model_version="v1", meta_prob=None,
                          sig_shown="BUY", gate_reason=None,
                          timing_action="ENTER:+1", timing_reason="ok")

        con = sqlite3.connect(db)
        row = con.execute("SELECT timing_action, timing_reason FROM "
                          "prediction_log WHERE asset='TEST'").fetchone()
        con.close()
        assert row == ("ENTER:+1", "ok")

    def test_log_prediction_off_path_nulls(self, tmp_path, monkeypatch):
        import sqlite3
        from datetime import datetime

        import performance_tracker as pt

        db = str(tmp_path / "predictions.db")
        today = datetime.utcnow().strftime("%Y-%m-%d")
        _seed_bar(db, "TEST2", today)
        monkeypatch.setattr(pt, "DB_PATH", db, raising=False)

        pt.log_prediction("TEST2", "BUY", 0.61, cb_prob=0.6, lstm_prob=0.5,
                          model_version="v1", meta_prob=None,
                          sig_shown="BUY", gate_reason=None)

        con = sqlite3.connect(db)
        row = con.execute("SELECT timing_action, timing_reason FROM "
                          "prediction_log WHERE asset='TEST2'").fetchone()
        con.close()
        assert row == (None, None)

    def test_timing_state_rebuild(self, tmp_path, monkeypatch):
        import performance_tracker as pt

        db = str(tmp_path / "predictions.db")
        rows = [("2026-07-01", "ENTER:+1"), ("2026-07-02", "HOLD"),
                ("2026-07-03", "HOLD")]
        for day, _act in rows:
            _seed_bar(db, "T3", day)
        monkeypatch.setattr(pt, "DB_PATH", db, raising=False)

        for day, act in rows:
            pt.log_prediction("T3", "BUY", 0.6, cb_prob=0.6, lstm_prob=0.5,
                              model_version="v1", meta_prob=None,
                              sig_shown="BUY", gate_reason=None,
                              timing_action=act, timing_reason="ok",
                              date=day)

        st = pt.timing_state("T3")
        assert st["pos"] == 1
        assert st["days_held"] == 2

    def test_timing_state_rebuilds_streak_and_cooldown(self, tmp_path, monkeypatch):
        import performance_tracker as pt

        db = str(tmp_path / "predictions.db")
        rows = [("2026-07-01", "ENTER:+1"), ("2026-07-02", "EXIT"),
                ("2026-07-03", "STAY_OUT")]
        for day, _act in rows:
            _seed_bar(db, "T4", day)
        monkeypatch.setattr(pt, "DB_PATH", db, raising=False)

        for day, act in rows:
            pt.log_prediction("T4", "BUY", 0.6, cb_prob=0.6, lstm_prob=0.5,
                              model_version="v1", meta_prob=None,
                              sig_shown="BUY", gate_reason=None,
                              timing_action=act, timing_reason="ok",
                              date=day)

        st = pt.timing_state("T4", cooldown_days=3)
        assert st == {"pos": 0, "days_held": 0, "seg_peak": 0.0, "seg_ret": 0.0,
                      "cooldown_left": 2, "streak": 3, "last_raw": 1}


class TestScoringOffPathGuard:
    """score_asset's timing-policy shadow block must be unreachable unless
    GTRADE_TIMING_POLICY=1 - checked structurally (rather than through a full
    score_asset() run, which needs a fitted champion + scaler + calibrator
    fixture set) because the guard is what makes the OFF path byte-identical:
    no load_policy() call, no timing_state()/DB touch, no policy file read."""

    def test_timing_block_gated_by_timing_on_before_load_policy(self):
        import inspect

        from core import scoring as scoring_mod

        src = inspect.getsource(scoring_mod.score_asset)
        assert "timing_policy.timing_on()" in src
        assert "timing_policy.load_policy(" in src
        on_idx = src.index("timing_policy.timing_on()")
        load_idx = src.index("timing_policy.load_policy(")
        assert on_idx < load_idx, (
            "load_policy() must appear textually after the timing_on() guard")


class TestDisplayLabel:
    def test_stay_out_confirm_is_divergence(self):
        assert display_label("STAY_OUT", "confirm") == (
            "policy: waiting for confirmation", True)

    def test_stay_out_entry_margin(self):
        assert display_label("STAY_OUT", "entry_margin") == (
            "policy: too weak to enter", True)

    def test_stay_out_cooldown(self):
        assert display_label("STAY_OUT", "cooldown") == (
            "policy: cooling down after exit", True)

    def test_enter_long_not_divergence(self):
        assert display_label("ENTER:+1", "ok") == ("policy: entering", False)

    def test_enter_short_not_divergence(self):
        assert display_label("ENTER:-1", "ok") == ("policy: entering", False)

    def test_hold_not_divergence(self):
        assert display_label("HOLD", "ok") == ("policy: holding", False)

    def test_exit_flip_is_divergence(self):
        assert display_label("EXIT", "flip") == (
            "policy: exit - signal flipped", True)

    def test_exit_trail_stop(self):
        assert display_label("EXIT", "trail_stop") == (
            "policy: exit - trailing stop", True)

    def test_exit_hysteresis(self):
        assert display_label("EXIT", "hysteresis") == (
            "policy: exit - momentum faded", True)

    def test_exit_max_hold(self):
        assert display_label("EXIT", "max_hold") == (
            "policy: exit - max hold reached", True)

    def test_stay_out_ok_is_blank(self):
        assert display_label("STAY_OUT", "ok") == (None, False)

    def test_none_action_is_blank(self):
        assert display_label(None, None) == (None, False)


class TestMinHoldDays:
    """The floor under a position's life.

    Motivated by the live journal, not by taste: 677 of the 1113 closed trades
    in level_log were held exactly one bar and lost 0.867% each, because a round
    trip costs about 0.5% and one bar of edge is worth about 0.0001. The floor
    prices that. It suppresses the three DISCRETIONARY exits and never the flip,
    because holding against your own reversed signal is not a timing choice.
    """

    def _walk(self, params, probs):
        pol = tp.RulesPolicy(params)
        st = dict(tp.FRESH_STATE)
        out = []
        for p in probs:
            action, reason, st = tp.policy_step(
                pol, p, 0.55, 0.45, 0.01, False, False, st)
            out.append((action, reason))
        return out

    def test_a_discretionary_exit_waits_for_the_floor(self):
        probs = [0.70, 0.50, 0.50, 0.50, 0.50]
        base = self._walk({**tp.DEFAULT_PARAMS, "exit_hysteresis": 0.0}, probs)
        held = self._walk({**tp.DEFAULT_PARAMS, "exit_hysteresis": 0.0,
                           "min_hold_days": 3}, probs)
        assert base[1] == ("EXIT", "hysteresis")
        assert held[1] == ("HOLD", "min_hold")
        assert held[2] == ("HOLD", "min_hold")
        assert held[3][0] == "EXIT", "the floor delays an exit, it never cancels it"

    def test_a_flip_still_closes_inside_the_floor(self):
        probs = [0.70, 0.30]
        held = self._walk({**tp.DEFAULT_PARAMS, "min_hold_days": 5}, probs)
        assert held[0][0] == "ENTER"
        assert held[1] == ("EXIT", "flip")

    def test_zero_reproduces_the_policy_that_never_heard_of_it(self):
        probs = [0.70, 0.50, 0.62, 0.30, 0.70, 0.70]
        assert (self._walk(dict(tp.DEFAULT_PARAMS), probs)
                == self._walk({**tp.DEFAULT_PARAMS, "min_hold_days": 0}, probs))

    def test_the_fitter_can_reach_it(self):
        assert "min_hold_days" in {n for n, _lo, _hi, _i in tp.PARAM_SPECS}
        assert tp.DEFAULT_PARAMS["min_hold_days"] == 0


def test_load_policy_version_2_by_market(tmp_path):
    import json

    from core import timing_policy as tp
    p = tmp_path / "timing_policy.json"
    p.write_text(json.dumps({"version": 2, "signal": "session", "params": None,
                             "by_market": {"RUS": {"entry_margin": 0.05}}}), encoding="utf-8")
    rus = tp.load_policy(str(p), market="RUS")
    assert rus.signal == "session" and rus.params["entry_margin"] == 0.05
    assert tp.load_policy(str(p), market="EU") is None          # no own fit and no pooled one: does not act there
    assert tp.load_policy(str(p)) is not None                   # display flags only ask whether a policy exists
    p.write_text(json.dumps({"version": 2, "signal": "session", "params": {"entry_margin": 0.03},
                             "by_market": {}}), encoding="utf-8")
    assert tp.load_policy(str(p), market="EU").params["entry_margin"] == 0.03
    p.write_text(json.dumps({"version": 1, "params": {"entry_margin": 0.01}}), encoding="utf-8")
    assert tp.load_policy(str(p), market="RUS").signal == "model"


def test_session_atr_is_the_mean_absolute_move():
    import pandas as pd

    from core import timing_policy as tp
    c = pd.Series([100.0, 101.0, 99.99, 100.99])
    assert abs(tp.session_atr(c).iloc[-1] - 0.01) < 1e-4


def test_every_market_has_a_day_model_for_the_timing_policy():
    from core import session_split as ss
    assert all("day" in ss.parts(m) for m in ss.MARKETS)
    assert ss.call_side("US", "day", 0.7) == "BUY" and ss.call_side("COMMOD", "day", 0.2) == "SELL"


def test_short_gate_menu_key_is_settable():
    from core.analyst import brains
    assert brains.env_key("GTRADE_SHORT_BREADTH_GATE") == "GTRADE_SHORT_BREADTH_GATE"
    assert not brains._VALID["GTRADE_SHORT_BREADTH_GATE"]("2")


class TestSessionQExtensions:
    def test_asymmetric_short_margin_and_regime_filter(self):
        pol = tp.RulesPolicy({
            **tp.DEFAULT_PARAMS,
            "entry_margin": 0.40,
            "entry_margin_short": 0.46,
            "short_mkt_max": -0.01,
            "long_mkt_min": -0.03,
        })
        # q = 0.08 fails stricter short margin (needs < 0.04); q = 0.02 blocked when mkt_r21 = +0.02 > -0.01
        sides, actions, reasons = pol.apply(
            _arr(0.08, 0.02, 0.02, 0.95),
            buy_thr=0.5, sell_thr=0.5,
            atr=np.full(4, 0.01), taleb_hi=np.zeros(4, dtype=bool),
            risky=False, mkt_r21=_arr(-0.02, 0.02, -0.02, 0.01),
        )
        assert reasons[0] == "entry_margin" and sides[0] == 0
        assert reasons[1] == "regime" and sides[1] == 0
        assert actions[2] == "ENTER" and sides[2] == -1

    def test_flip_margin_prevents_one_bar_wobble_from_bypassing_min_hold(self):
        pol = tp.RulesPolicy({
            **tp.DEFAULT_PARAMS,
            "entry_margin": 0.40,
            "exit_hysteresis": 0.05,
            "flip_margin": 0.40,
            "min_hold_days": 3,
        })
        # Enter at q=0.95; dip to q=0.48 (< 0.50, > 0.45 hysteresis, > 0.10 flip) -> holds!
        # Dip to q=0.40 (< 0.45 hysteresis, > 0.10 flip) on bar 2 -> min_hold delays exit!
        # Plunge to q=0.05 (< 0.10 flip) -> true flip exits immediately!
        sides, actions, reasons = pol.apply(
            _arr(0.95, 0.48, 0.40, 0.05),
            buy_thr=0.5, sell_thr=0.5,
            atr=np.full(4, 0.01), taleb_hi=np.zeros(4, dtype=bool), risky=False,
        )
        assert list(sides) == [1, 1, 1, 0]
        assert (actions[1], reasons[1]) == ("HOLD", "ok")
        assert (actions[2], reasons[2]) == ("HOLD", "min_hold")
        assert (actions[3], reasons[3]) == ("EXIT", "flip")

    def test_load_policy_reads_q_input_and_extra_keys(self, tmp_path):
        import json
        p = tmp_path / "timing_policy_session.json"
        p.write_text(json.dumps({
            "version": 2, "signal": "session", "input": "q", "params": None,
            "by_market": {"RUS": {"entry_margin": 0.45, "entry_margin_short": 0.44, "flip_margin": 0.42}},
        }), encoding="utf-8")
        pol = tp.load_policy(str(p), market="RUS")
        assert pol.input == "q"
        assert pol.params["entry_margin_short"] == 0.44
        assert pol.params["flip_margin"] == 0.42

    def test_min_z_edge_filters_weak_dispersion_days_and_allows_high_conviction_tails(self):
        pol = tp.RulesPolicy({
            **tp.DEFAULT_PARAMS,
            "entry_margin": 0.40,
            "entry_margin_short": 0.40,
            "min_z_edge": 1.80,
        })
        # q = 0.96 clears entry_margin (0.90), but bar 0 has z = +1.10 (< 1.80) -> blocked;
        # bar 1 has z = +2.10 (>= 1.80) -> enters long; bar 3 has q = 0.04 & z = -2.20 -> enters short
        sides, actions, reasons = pol.apply(
            _arr(0.96, 0.96, 0.40, 0.04),
            buy_thr=0.5, sell_thr=0.5,
            atr=np.full(4, 0.01), taleb_hi=np.zeros(4, dtype=bool),
            risky=False, z_edge=_arr(1.10, 2.10, -0.20, -2.20),
        )
        assert list(sides) == [0, 1, 0, -1]
        assert (actions[0], reasons[0]) == ("STAY_OUT", "entry_margin")
        assert actions[1] == "ENTER" and actions[3] == "ENTER"

    def test_take_profit_atr_exits_immediately_even_before_min_hold(self):
        pol = tp.RulesPolicy({
            **tp.SESSION_DEFAULT_PARAMS,
            "entry_margin": 0.0,
            "min_z_edge": 0.0,
            "min_hold_days": 4,
            "max_hold_days": 15,
            "exit_hysteresis": 0.52,
            "flip_margin": 0.52,
            "take_profit_atr": 1.0,
        })
        # Enters at bar 0 (q=0.90), next_ret=+0.025 >= 1.0 * 0.02 -> bar 1 exits immediately with take_profit
        sides, actions, reasons = pol.apply(
            _arr(0.90, 0.55, 0.48),
            buy_thr=0.5, sell_thr=0.5,
            atr=_arr(0.02, 0.02, 0.02),
            taleb_hi=np.zeros(3, dtype=bool),
            risky=False,
            next_ret=_arr(0.025, 0.0, 0.0),
        )
        assert list(sides) == [1, 0, 0]
        assert actions[0] == "ENTER"
        assert (actions[1], reasons[1]) == ("EXIT", "take_profit")

    def test_swing_pullback_trend_and_volatility_entry_gates(self):
        pol = tp.RulesPolicy({
            **tp.SESSION_DEFAULT_PARAMS,
            "entry_margin": 0.0,
            "entry_margin_short": 0.52,
            "min_z_edge": 0.0,
            "ibs_max": 0.20,
            "rsi2_max": 10.0,
            "trend_ma200": 1,
            "mkt_trend_ma": 2,
            "min_atr": 0.013,
            "long_br50_min": 0.60,
        })
        # Bar 0 fails min_atr, Bar 1 fails trend_ma200, Bar 2 fails mkt_trend_ma,
        # Bar 3 fails long_br50_min, Bar 4 fails ibs_max, Bar 5 fails rsi2_max, Bar 6 passes all.
        n = 7
        sides, actions, reasons = pol.apply(
            np.full(n, 0.90),
            buy_thr=0.5, sell_thr=0.5,
            atr=_arr(0.010, 0.020, 0.020, 0.020, 0.020, 0.020, 0.020),
            taleb_hi=np.zeros(n, dtype=bool),
            risky=False,
            above_ma200=np.array([True, False, True, True, True, True, True]),
            mkt_above_ma200=np.array([True, True, False, True, True, True, True]),
            mkt_breadth50=_arr(0.70, 0.70, 0.70, 0.40, 0.70, 0.70, 0.70),
            ibs=_arr(0.10, 0.10, 0.10, 0.10, 0.50, 0.10, 0.10),
            rsi2=_arr(5.0, 5.0, 5.0, 5.0, 5.0, 30.0, 5.0),
        )
        assert list(sides) == [0, 0, 0, 0, 0, 0, 1]
        assert reasons == ["volatility", "trend", "regime", "regime", "pullback", "pullback", "ok"]
        assert actions[-1] == "ENTER"

    def test_apply_sides_matches_apply_across_all_anchors_and_edge_cases(self):
        rng = np.random.default_rng(123)
        n = 140
        probs = np.clip(0.5 + rng.normal(0.0, 0.30, size=n), 0.01, 0.99)
        atr = np.clip(0.014 + rng.normal(0.0, 0.005, size=n), 0.003, 0.05)
        taleb_hi = rng.random(n) < 0.20
        next_ret = rng.normal(0.001, 0.02, size=n)
        mkt_r21 = rng.normal(0.0, 0.05, size=n)
        z_edge = rng.normal(0.5, 1.5, size=n)
        z_ov = rng.normal(0.5, 1.5, size=n)
        z_ov[::17] = np.nan
        ibs = rng.uniform(0.0, 1.0, size=n)
        ibs[::19] = np.nan
        rsi2 = rng.uniform(0.0, 100.0, size=n)
        rsi2[::23] = np.nan
        mkt_breadth = rng.uniform(0.2, 0.9, size=n)
        mkt_breadth50 = rng.uniform(0.2, 0.9, size=n)
        above_ma50 = rng.random(n) < 0.6
        above_ma200 = rng.random(n) < 0.7
        mkt_above_ma50 = rng.random(n) < 0.65
        mkt_above_ma200 = rng.random(n) < 0.75

        edge_configs = [
            {**tp.SESSION_DEFAULT_PARAMS, "confirm_days": 2, "cooldown_days": c, "min_hold_days": mh,
             "take_profit_atr": tp_v, "trail_atr": 2.0, "flip_margin": 0.40, "exit_hysteresis": 0.05,
             "exit_z_floor": 0.20, "ov_weight": 0.35, "entry_margin": 0.35, "entry_margin_short": 0.35}
            for c in (0, 1, 2, 3) for mh in (1, 3) for tp_v in (0.0, 0.8)
        ]
        for cfg in list(tp.SESSION_ANCHORS) + edge_configs:
            pol = tp.RulesPolicy(cfg)
            kw = {
                "buy_thr": 0.5, "sell_thr": 0.5, "atr": atr, "taleb_hi": taleb_hi, "risky": True,
                "next_ret": next_ret, "mkt_r21": mkt_r21, "z_edge": z_edge, "mkt_breadth": mkt_breadth,
                "above_ma50": above_ma50, "z_ov": z_ov, "ibs": ibs, "rsi2": rsi2, "above_ma200": above_ma200,
                "mkt_above_ma50": mkt_above_ma50, "mkt_above_ma200": mkt_above_ma200,
                "mkt_breadth50": mkt_breadth50,
            }
            ref_sides, _actions, _reasons = pol.apply(probs, **kw)
            fast_sides = pol.apply_sides(probs, **kw)
            assert np.array_equal(ref_sides, fast_sides)

    def test_symmetric_swing_ls_enters_and_takes_profit_on_short(self):
        cfg = {
            **tp.SESSION_DEFAULT_PARAMS,
            "entry_margin": 0.0,
            "entry_margin_short": 0.0,
            "min_z_edge": 2.0,
            "ibs_max": 0.25,
            "trend_ma200": 1,
            "take_profit_atr": 1.0,
            "max_hold_days": 10,
            "min_hold_days": 1,
            "exit_hysteresis": 0.52,
            "flip_margin": 0.52,
            "exit_z_floor": -1.0,
        }
        pol = tp.RulesPolicy(cfg)
        # Bar 0: q=0.10, z=-2.2, ibs=0.90 (symmetric upper >= 0.75), below ma200 -> ENTER short;
        # Bar 1: next_ret[0]=-0.025 -> seg_ret=+0.025 >= 1.0*0.02 -> EXIT take_profit.
        kw = {
            "buy_thr": 0.5, "sell_thr": 0.5,
            "atr": _arr(0.02, 0.02, 0.02),
            "taleb_hi": np.zeros(3, dtype=bool),
            "risky": False,
            "next_ret": _arr(-0.025, 0.0, 0.0),
            "z_edge": _arr(-2.2, -0.5, 0.0),
            "ibs": _arr(0.90, 0.50, 0.50),
            "above_ma200": np.array([False, False, False]),
        }
        sides, actions, reasons = pol.apply(_arr(0.10, 0.45, 0.50), **kw)
        fast_sides = pol.apply_sides(_arr(0.10, 0.45, 0.50), **kw)
        assert list(sides) == [-1, 0, 0]
        assert actions[0] == "ENTER"
        assert (actions[1], reasons[1]) == ("EXIT", "take_profit")
        assert np.array_equal(sides, fast_sides)

    def test_min_tp_ret_blocks_sub_friction_exit_and_locks_peak_profit(self):
        cfg = {
            **tp.SESSION_DEFAULT_PARAMS,
            "entry_margin": 0.0,
            "entry_margin_short": 0.52,
            "min_z_edge": 0.5,
            "take_profit_atr": 0.50,
            "min_tp_ret": 0.0056,
            "max_hold_days": 10,
            "min_hold_days": 1,
            "exit_hysteresis": 0.52,
            "flip_margin": 0.52,
            "exit_z_floor": -1.0,
            "trail_atr": 3.8,
        }
        pol = tp.RulesPolicy(cfg)
        # 1. Sub-friction move (+0.0035 >= 0.50 * 0.006 = 0.0030, but < 0.0056) must NOT exit take_profit.
        kw_sub = {
            "buy_thr": 0.5, "sell_thr": 0.5,
            "atr": _arr(0.006, 0.006, 0.006, 0.006),
            "taleb_hi": np.zeros(4, dtype=bool),
            "risky": False,
            "next_ret": _arr(0.0035, 0.0030, 0.0, 0.0),
            "z_edge": _arr(0.8, 0.8, 0.8, 0.8),
        }
        s1, a1, r1 = pol.apply(_arr(0.80, 0.70, 0.70, 0.50), **kw_sub)
        assert list(s1) == [1, 1, 0, 0]
        assert (a1[1], r1[1]) == ("HOLD", "ok")
        assert (a1[2], r1[2]) == ("EXIT", "take_profit")
        assert np.array_equal(s1, pol.apply_sides(_arr(0.80, 0.70, 0.70, 0.50), **kw_sub))

        # 2. Strong trend ride lets +0.020 run past tp_req, then pulling back to +0.012 (<= 0.70 * 0.020) locks profit.
        kw_lock = {
            "buy_thr": 0.5, "sell_thr": 0.5,
            "atr": _arr(0.02, 0.02, 0.02, 0.02),
            "taleb_hi": np.zeros(4, dtype=bool),
            "risky": False,
            "next_ret": _arr(0.020, -0.008, 0.0, 0.0),
            "z_edge": _arr(1.6, 1.6, 1.6, 1.6),
        }
        s2, a2, r2 = pol.apply(_arr(0.85, 0.85, 0.85, 0.50), **kw_lock)
        assert list(s2) == [1, 1, 0, 0]
        assert (a2[1], r2[1]) == ("HOLD", "ok")
        assert (a2[2], r2[2]) == ("EXIT", "take_profit")
        assert np.array_equal(s2, pol.apply_sides(_arr(0.85, 0.85, 0.85, 0.50), **kw_lock))
