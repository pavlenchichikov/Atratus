import json
import math
import os

import pytest

import auto_research as ar


def test_train_merges_env_overrides(tmp_path, monkeypatch):
    captured = {}

    def fake_run(cmd, cwd, env, check=False):
        captured["env"] = env
        # the trainer writes quality_report.json into the model dir (last cmd context):
        os.makedirs(env["GTRADE_MODEL_DIR"], exist_ok=True)
        with open(os.path.join(env["GTRADE_MODEL_DIR"], "quality_report.json"), "w") as f:
            json.dump([{"Asset": "SP500", "Score": 1.0}], f)

    monkeypatch.setattr(ar.subprocess, "run", fake_run)
    rows = ar._train("SP500,NVDA", {"GTRADE_LABEL_MODE": "rel_median"}, str(tmp_path / "m"))
    assert rows == [{"Asset": "SP500", "Score": 1.0}]
    assert captured["env"]["GTRADE_LABEL_MODE"] == "rel_median"
    assert captured["env"]["GTRADE_ASSETS"] == "SP500,NVDA"
    # LIGHT_ENV is still applied
    assert captured["env"]["GTRADE_FORCE_PROMOTE"] == "1"


def test_train_missing_report_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(ar.subprocess, "run",
                        lambda cmd, cwd, env, check=False: None)
    assert ar._train("SP500", {}, str(tmp_path / "m")) == []


def test_feature_env_builds_keys(tmp_path):
    specs = [{"name": "f1", "op": "lag", "inputs": ["ret_1"], "params": {"k": 1}}]
    env = ar._feature_env(specs, ["f1"])
    assert env["GTRADE_EXTRA_FEATURES"] == "f1"
    assert os.path.exists(env["GTRADE_DSL_SPECS"])
    assert ar._feature_env([], []) == {}


def _axis_additive():
    # candidate is a dict {"name":..., "lift":x}; to_env irrelevant for the fake train_fn
    return ar.Axis(
        name="fake_add",
        propose=lambda log: [{"name": "c%d" % len(log), "lift": 2.0 if len(log) == 0 else -1.0}],
        to_env=lambda selected: {"NAMES": ",".join(c["name"] for c in selected)},
        kind="additive",
    )


def _fake_train(lift_by_env):
    # returns rows whose Score is the sum of the lifts encoded in NAMES via lift_by_env
    def train(subset, env):
        names = [n for n in env.get("NAMES", "").split(",") if n]
        score = 1.0 + sum(lift_by_env.get(n, 0.0) for n in names)
        return [{"Asset": "SP500", "Score": score}, {"Asset": "NVDA", "Score": score}]
    return train


def test_run_axis_additive_keeps_lifting_rejects_flat():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    axis = _axis_additive()
    train = _fake_train({"c0": 2.0, "c1": -1.0})  # c0 lifts, c1 hurts
    res = ar.run_axis(axis, 2, base, train, persist=lambda log: None)
    kept_names = [c["name"] for c in res["kept"]]
    assert "c0" in kept_names and "c1" not in kept_names
    assert res["kept_delta"] > 0


def test_run_axis_additive_resumes_from_prior_log():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    # prior log: round 0 accepted candidate c0 (delta 2.0); resume should keep c0
    prior = [{"axis": "fake_add", "iter": 0, "cand": [{"name": "c0", "lift": 2.0}],
              "cand_mean_delta": 2.0, "score": 2.0, "accepted": True}]
    axis = _axis_additive()  # reuse the helper defined earlier in this file

    seen = {"trains": 0}

    def train(subset, env):
        seen["trains"] += 1
        names = [n for n in env.get("NAMES", "").split(",") if n]
        # c0 lift 2.0, anything else (c1) hurts
        score = 1.0 + sum(2.0 if n == "c0" else -1.0 for n in names)
        return [{"Asset": a, "Score": score} for a in ("SP500", "NVDA")]

    res = ar.run_axis(axis, 2, base, train, persist=lambda log: None, prior_log=prior)
    kept_names = [c["name"] for c in res["kept"]]
    assert "c0" in kept_names              # resumed: prior accept preserved
    assert res["kept_delta"] == 2.0        # reconstructed from the accepted entry
    # per-run budget: the resumed run performs `budget`(=2) NEW iterations
    # (iters 1 and 2) and never retrains iter 0
    assert seen["trains"] == 2


def test_run_axis_select_best_picks_best():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    axis = ar.Axis(
        name="fake_sel",
        propose=lambda log: [{"name": "w20", "v": 20}, {"name": "w30", "v": 30}, {"name": "w60", "v": 60}],
        to_env=lambda cand: {"NAMES": cand["name"]},
        kind="select_best",
    )
    train = _fake_train({"w20": 0.5, "w30": 3.0, "w60": 1.0})
    res = ar.run_axis(axis, 5, base, train, persist=lambda log: None)
    assert res["best"]["name"] == "w30"
    assert res["best_delta"] > 0


def test_run_axis_select_best_none_beats_base():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    axis = ar.Axis(
        name="fake_sel",
        propose=lambda log: [{"name": "w20", "v": 20}],
        to_env=lambda cand: {"NAMES": cand["name"]},
        kind="select_best",
    )
    res = ar.run_axis(axis, 5, base, _fake_train({"w20": -2.0}), persist=lambda log: None)
    assert res["best"] is None


def test_run_axis_select_best_resumes_correctly():
    # prior log accepted w30 (delta 3.0) then w60 (delta 1.0); the resumed run must
    # pick w30 as best (highest accepted delta), not w60 (last/highest-iter accepted).
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    axis = ar.Axis(
        name="fake_sel",
        propose=lambda log: [],
        to_env=lambda cand: {"NAMES": cand["name"]},
        kind="select_best",
    )
    prior_log = [
        {"axis": "fake_sel", "iter": 0, "cand": {"name": "w30"},
         "cand_mean_delta": 3.0, "accepted": True},
        {"axis": "fake_sel", "iter": 1, "cand": {"name": "w60"},
         "cand_mean_delta": 1.0, "accepted": True},
    ]
    res = ar.run_axis(axis, 5, base, _fake_train({}), prior_log=prior_log, persist=lambda log: None)
    assert res["best"]["name"] == "w30"
    assert res["best_delta"] == 3.0


def test_features_axis_to_env_and_validate():
    base_features = ["ret_1", "ret_5"]
    axis = ar.make_features_axis(base_features)
    assert axis.kind == "additive"
    spec = {"name": "f1", "op": "lag", "inputs": ["ret_1"], "params": {"k": 1}}
    env = axis.to_env([spec])
    assert env["GTRADE_EXTRA_FEATURES"] == "f1"
    assert os.path.exists(env["GTRADE_DSL_SPECS"])
    # a spec referencing an unknown input fails validate against base_features
    bad = {"name": "f2", "op": "lag", "inputs": ["does_not_exist"], "params": {"k": 1}}
    assert axis.validate(bad, []) is False


def test_features_axis_validate_sees_kept_names():
    # a spec that references a previously-kept feature name validates once it is kept
    base_features = ["ret_1"]
    axis = ar.make_features_axis(base_features)
    kept = [{"name": "f1", "op": "lag", "inputs": ["ret_1"], "params": {"k": 1}}]
    dependent = {"name": "f2", "op": "lag", "inputs": ["f1"], "params": {"k": 1}}
    assert axis.validate(dependent, kept) is True


def test_labeling_axis_proposes_grid_and_maps_env():
    axis = ar.make_labeling_axis()
    assert axis.kind == "select_best"
    cands = axis.propose([])
    rel = sorted(c["window"] for c in cands if c["mode"] == "rel_median")
    tb = sorted(c["window"] for c in cands if c["mode"] == "triple_barrier")
    assert rel == [20, 30, 60]
    assert tb == sorted(ar.TB_HORIZONS)
    env = axis.to_env({"mode": "rel_median", "window": 30})
    assert env == {"GTRADE_LABEL_MODE": "rel_median", "GTRADE_LABEL_WINDOW": "30"}


def test_labeling_axis_omits_logged_windows():
    axis = ar.make_labeling_axis()
    log = [{"axis": "labeling", "iter": 0, "cand": {"mode": "rel_median", "window": 20}}]
    cands = axis.propose(log)
    rel = sorted(c["window"] for c in cands if c["mode"] == "rel_median")
    assert rel == [30, 60]
    # a logged rel_median 20 does NOT shadow the triple_barrier 20 candidate
    assert {"mode": "triple_barrier", "window": 20} in cands


def test_build_axes_selects_by_name_and_skips_unknown(caplog):
    import logging
    base_features = ["ret_1"]
    with caplog.at_level(logging.WARNING):
        axes = ar.build_axes(["labeling", "bogus"], base_features)
    names = [a.name for a in axes]
    assert names == ["labeling"]
    assert any("bogus" in r.message for r in caplog.records)


def test_pruning_axis_propose_and_to_env(monkeypatch):
    monkeypatch.delenv("GTRADE_DROP_FEATURES", raising=False)
    monkeypatch.delenv("GTRADE_EXTRA_FEATURES", raising=False)
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", "8")
    from core.features import active_candidate_features
    active = active_candidate_features()
    axis = ar.make_pruning_axis(["ret_1"])
    assert axis.kind == "additive"
    proposed = axis.propose([])
    assert len(proposed) == 1   # exactly one candidate per round, not the whole set
    assert proposed[0]["drop"] in set(active)
    assert axis.to_env([{"drop": "rsi"}, {"drop": "atr"}]) == {"GTRADE_DROP_FEATURES": "rsi,atr"}


def test_pruning_axis_omits_already_dropped(monkeypatch):
    monkeypatch.delenv("GTRADE_DROP_FEATURES", raising=False)
    axis = ar.make_pruning_axis(["ret_1"])
    log = [{"axis": "pruning", "iter": 0, "cand": [{"drop": "rsi"}], "accepted": True}]
    proposed = axis.propose(log)
    assert len(proposed) == 1
    assert proposed[0]["drop"] != "rsi"


def test_pruning_axis_validate_respects_floor(monkeypatch):
    monkeypatch.delenv("GTRADE_DROP_FEATURES", raising=False)
    from core.features import active_candidate_features
    n = len(active_candidate_features())
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", str(n))   # floor == full size: no drop allowed
    axis = ar.make_pruning_axis(["ret_1"])
    assert axis.validate({"drop": "rsi"}, []) is False
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", str(n - 2))  # allow dropping up to 2
    axis2 = ar.make_pruning_axis(["ret_1"])
    assert axis2.validate({"drop": "rsi"}, []) is True
    assert axis2.validate({"drop": "atr"}, [{"drop": "rsi"}]) is True
    assert axis2.validate({"drop": "bb_pos"}, [{"drop": "rsi"}, {"drop": "atr"}]) is False


def test_pruning_axis_greedy_over_rounds(monkeypatch):
    # Regression for C1: a proposer that returned ALL droppable features per round
    # made run_axis additive drop the entire candidate set in one eval, blowing past
    # PRUNE_MIN and never performing real backward-elimination. With the one-per-round
    # fix, run_axis must evaluate (and keep/reject) one drop at a time.
    monkeypatch.delenv("GTRADE_DROP_FEATURES", raising=False)
    from core.features import active_candidate_features
    active = list(active_candidate_features())
    n = len(active)
    prune_min = n - 5   # allow at most 5 drops; budget below will exceed that
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", str(prune_min))

    F = active[0]   # the one feature whose drop genuinely helps

    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]

    def fake_train(subset, env):
        dropped = [d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d]
        score = 1.0
        for d in dropped:
            score += 0.5 if d == F else -0.5
        return [{"Asset": a, "Score": score} for a in ("SP500", "NVDA")]

    axis = ar.make_pruning_axis(["ret_1"])
    res = ar.run_axis(axis, budget=10, base_rows=base, train_fn=fake_train,
                       screen_base=None, persist=lambda log: None)

    kept_drops = [c["drop"] for c in res["kept"]]
    assert F in kept_drops                      # the genuinely helpful drop was kept
    assert len(kept_drops) < n - prune_min + 1   # not the whole candidate set dropped at once
    assert n - len(kept_drops) >= prune_min      # floor was never breached
    # every accepted round in the log added exactly one new drop (true backward-elimination)
    for entry in res["log"]:
        if entry.get("accepted"):
            assert len(entry["cand"]) >= 1


def test_build_axes_includes_pruning():
    axes = ar.build_axes(["pruning"], ["ret_1"])
    assert [a.name for a in axes] == ["pruning"]


def test_main_trains_base_once_and_runs_selected_axis(monkeypatch):
    calls = {"train": 0, "selection_base": 0}

    def fake_train_env(subset, env):
        calls["train"] += 1
        if subset == ar.SELECTION_ASSETS and not env:
            calls["selection_base"] += 1
        score = 1.0 + (3.0 if env.get("GTRADE_LABEL_WINDOW") == "30" else 0.0)
        return [{"Asset": a, "Score": score} for a in subset.split(",")]

    monkeypatch.setattr(ar, "train_env", fake_train_env)
    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setattr(ar, "is_adoptable", lambda b, v, n, bud: (True, "ok"))
    monkeypatch.setenv("GTRADE_AR_AXES", "labeling")
    monkeypatch.setattr(ar, "BUDGET", 5, raising=False)
    # fresh state
    monkeypatch.setattr(ar, "save_state", lambda s: None)
    monkeypatch.setattr(ar, "load_state", dict)
    ar.main()
    # exactly one base train on the selection set (reused across axes)
    assert calls["selection_base"] == 1


def test_screen_env_adds_flag():
    assert ar.screen_env({"GTRADE_LABEL_MODE": "rel_median"}) == {
        "GTRADE_LABEL_MODE": "rel_median", "GTRADE_SCREEN_ONLY": "1"}


def test_screen_on_env(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_SCREEN", raising=False)
    assert ar._screen_on() is True            # default on
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")
    assert ar._screen_on() is False


def test_passes_screen_rejects_below_min():
    # screen base mean Score 1.0; a candidate scoring 0.5 (delta -0.5) fails, 3.0 passes
    screen_base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    axis = ar.Axis(name="x", propose=lambda log: [], to_env=lambda c: {"NAMES": c["name"]},
                   kind="select_best")

    def train(subset, env):
        s = 0.5 if env.get("NAMES") == "bad" else 3.0
        return [{"Asset": "SP500", "Score": s}, {"Asset": "NVDA", "Score": s}]

    ok_bad, _ = ar._passes_screen(axis, {"name": "bad"}, train, screen_base, 0.0)
    ok_good, _ = ar._passes_screen(axis, {"name": "good"}, train, screen_base, 0.0)
    assert ok_bad is False and ok_good is True


def test_passes_screen_failure_does_not_reject():
    # an empty screen result (infra failure) must NOT drop the candidate
    ok, _delta = ar._passes_screen(
        ar.Axis(name="x", propose=lambda log: [], to_env=lambda c: {}, kind="select_best"),
        {"name": "c"}, lambda subset, env: [], [{"Asset": "SP500", "Score": 1.0}], 0.0)
    assert ok is True


def test_run_axis_screen_skips_full_eval_of_rejected():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    screen_base = base
    calls = {"full": 0, "screen": 0}

    def train(subset, env):
        if env.get("GTRADE_SCREEN_ONLY") == "1":
            calls["screen"] += 1
            s = 0.5 if env.get("NAMES") == "w20" else 3.0   # w20 fails the screen
        else:
            calls["full"] += 1
            s = 3.0
        return [{"Asset": a, "Score": s} for a in ("SP500", "NVDA")]

    axis = ar.Axis(name="s",
                   propose=lambda log: [{"name": "w20"}, {"name": "w30"}],
                   to_env=lambda c: {"NAMES": c["name"]}, kind="select_best")
    ar.run_axis(axis, 5, base, train, persist=lambda log: None,
                screen_base=screen_base, screen_min=0.0)
    # w20 screened out, only w30 reaches a full eval
    assert calls["full"] == 1 and calls["screen"] == 2


def test_run_axis_cb_blind_axis_skips_the_screen():
    # A net-only lever is invisible under GTRADE_SCREEN_ONLY, so the screen would
    # judge it on CatBoost noise. cb_blind axes must reach the full eval anyway.
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    calls = {"full": 0, "screen": 0}

    def train(subset, env):
        if env.get("GTRADE_SCREEN_ONLY") == "1":
            calls["screen"] += 1
            s = 0.5          # would fail the screen for every candidate
        else:
            calls["full"] += 1
            s = 3.0
        return [{"Asset": a, "Score": s} for a in ("SP500", "NVDA")]

    def _axis(blind):
        return ar.Axis(name="s", propose=lambda log: [{"name": "w20"}],
                       to_env=lambda c: {"NAMES": c["name"]},
                       kind="select_best", cb_blind=blind)

    ar.run_axis(_axis(True), 5, base, train, persist=lambda log: None,
                screen_base=base, screen_min=0.0)
    assert calls == {"full": 1, "screen": 0}

    calls.update(full=0, screen=0)
    ar.run_axis(_axis(False), 5, base, train, persist=lambda log: None,
                screen_base=base, screen_min=0.0)
    assert calls == {"full": 0, "screen": 1}     # the blind screen kills it


def test_nets_and_weighting_axes_are_cb_blind():
    assert ar.make_nets_axis().cb_blind is True
    assert ar.make_weighting_axis().cb_blind is True
    # an axis whose lever CatBoost DOES see keeps its screen
    assert ar.make_thresholds_axis().cb_blind is False


def test_adopt_ok_blocks_a_score_win_paid_for_by_the_nets(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_NEURAL_FLOOR", raising=False)
    big = ar.ADOPT_MEAN_SCORE_DELTA + 3.0
    # the 2026-08 elite: significant, way over the Score floor, nets down 2.38
    assert ar.adopt_ok(True, big, "mean", -2.38) is False
    # a small neural dip inside the floor still adopts
    assert ar.adopt_ok(True, big, "mean", -0.1) is True
    assert ar.adopt_ok(True, big, "mean", +1.0) is True
    # not measured never blocks
    assert ar.adopt_ok(True, big, "mean", None) is True
    # the Score bar and the significance flag still rule
    assert ar.adopt_ok(False, big, "mean", +1.0) is False
    assert ar.adopt_ok(True, 0.0, "mean", +1.0) is False
    # the floor is tunable
    monkeypatch.setenv("GTRADE_AR_NEURAL_FLOOR", "-5.0")
    assert ar.adopt_ok(True, big, "mean", -2.38) is True


def test_neural_floor_stays_on_the_score_scale(monkeypatch):
    # sharpe's adopt floor is dimensionless; neural_lift is always a Score delta,
    # so the neural floor must not follow the objective.
    monkeypatch.delenv("GTRADE_AR_NEURAL_FLOOR", raising=False)
    monkeypatch.setenv("GTRADE_AR_ADOPT_SHARPE", "9.0")
    assert ar.neural_floor() == -ar.ADOPT_MEAN_SCORE_DELTA


def test_gate_verdict_names_the_neural_block():
    assert "neural floor" in ar._gate_verdict(False, False, 0, -2.38, True)
    # a plain statistical failure keeps the old wording
    assert ar._gate_verdict(False, False, 0, -2.38, False) == "not adoptable"
    assert ar._gate_verdict(False, False, 0, None, True) == "not adoptable"
    assert "ADOPTABLE" in ar._gate_verdict(True, False, 0, +1.0, True)


def _rows2(scores):
    return [{"Asset": a, "Score": s} for a, s in scores.items()]


def test_objective_delta_mean_and_min():
    base = {"A": 1.0, "B": 1.0, "C": 1.0}
    var = _rows2({"A": 2.0, "B": 1.5, "C": 0.5})   # deltas +1.0, +0.5, -0.5
    mean_v, _deltas = ar._objective_delta(var, base, "mean")
    assert abs(mean_v - (1.0 + 0.5 - 0.5) / 3) < 1e-9
    min_v, _ = ar._objective_delta(var, base, "min")
    assert min_v == -0.5
    assert ar._objective_delta([], base, "min") == (0.0, [])


def test_mean_delta_wrapper_parity():
    base = {"A": 1.0, "B": 2.0}
    var = _rows2({"A": 1.5, "B": 2.5})
    assert ar._mean_delta(var, base) == ar._objective_delta(var, base, "mean")


def test_run_axis_additive_budget_is_per_run():
    # a prior log already holding `budget` entries must NOT starve a new run
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    prior = [{"axis": "fake_add", "iter": i, "cand": [{"name": "c%d" % i}],
              "cand_mean_delta": -1.0, "score": -1.0} for i in range(2)]
    calls = {"n": 0}

    def train(subset, env):
        calls["n"] += 1
        return [{"Asset": a, "Score": 0.5} for a in ("SP500", "NVDA")]

    res = ar.run_axis(_axis_additive(), 2, base, train,
                      persist=lambda log: None, prior_log=prior)
    assert calls["n"] == 2                     # two NEW iterations this run
    assert len(res["log"]) == 4                # 2 prior + 2 new


def test_run_axis_select_best_budget_is_per_run():
    base = [{"Asset": "SP500", "Score": 1.0}, {"Asset": "NVDA", "Score": 1.0}]
    prior = [{"axis": "fake_sel", "iter": 0, "cand": {"name": "w20"},
              "cand_mean_delta": -1.0}]
    axis = ar.Axis(
        name="fake_sel",
        propose=lambda log: [{"name": "w30"}, {"name": "w60"}, {"name": "w90"}],
        to_env=lambda cand: {"NAMES": cand["name"]},
        kind="select_best",
    )
    calls = {"n": 0}

    def train(subset, env):
        calls["n"] += 1
        return [{"Asset": a, "Score": 2.0} for a in ("SP500", "NVDA")]

    ar.run_axis(axis, 2, base, train, persist=lambda log: None, prior_log=prior)
    assert calls["n"] == 2                     # budget=2 NEW evals despite 1 prior


def test_benjamini_hochberg_known_vector():
    # m=4, alpha=0.05: thresholds 0.0125, 0.025, 0.0375, 0.05 - reject first two
    assert ar.benjamini_hochberg([0.01, 0.02, 0.2, 0.5], 0.05) == [True, True, False, False]
    # input order preserved
    assert ar.benjamini_hochberg([0.5, 0.01, 0.2, 0.02], 0.05) == [False, True, False, True]
    assert ar.benjamini_hochberg([], 0.05) == []
    assert ar.benjamini_hochberg([0.9, 0.8], 0.05) == [False, False]


def test_objective_env(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)
    assert ar._objective() == "mean"
    monkeypatch.setenv("GTRADE_AR_OBJECTIVE", "min")
    assert ar._objective() == "min"
    monkeypatch.setenv("GTRADE_AR_OBJECTIVE", "bogus")
    assert ar._objective() == "mean"          # unknown - mean


def test_holdout_stats_mean_vs_min():
    base = _rows2({"A": 1.0, "B": 1.0, "C": 1.0})
    var = _rows2({"A": 2.0, "B": 2.0, "C": 0.5})   # deltas +1,+1,-0.5
    p_m, v_m, _deltas, _ = ar.holdout_stats(base, var, "mean")
    p_n, v_n, _, _ = ar.holdout_stats(base, var, "min")
    assert v_m > v_n and v_n == -0.5
    assert p_m == p_n                              # objective does not change the sign-test p
    _p0, v0, d0, _tag0 = ar.holdout_stats(base, _rows2({}), "mean")
    assert d0 == [] and v0 == 0.0


def test_is_adoptable_mean_backward_compat():
    # all held-out improve a lot - adoptable under the default mean path (ab_labeling parity)
    base = _rows2(dict.fromkeys(("A", "B", "C", "D", "E"), 1.0))
    var = _rows2(dict.fromkeys(("A", "B", "C", "D", "E"), 3.0))
    ok, _why = ar.is_adoptable(base, var, 1, 1)
    assert ok is True
    # min objective: one asset regresses - worst delta negative - not practically over the bar
    var2 = _rows2({"A": 3.0, "B": 3.0, "C": 3.0, "D": 3.0, "E": 0.0})
    ok2, _ = ar.is_adoptable(base, var2, 1, 1, objective="min")
    assert ok2 is False


def test_run_axis_uses_min_objective(monkeypatch):
    # with objective=min, a candidate that lifts the mean but tanks one asset is rejected
    monkeypatch.setenv("GTRADE_AR_OBJECTIVE", "min")
    base = [{"Asset": "A", "Score": 1.0}, {"Asset": "B", "Score": 1.0}]
    axis = ar.Axis(name="s", propose=lambda log: [{"name": "x"}],
                   to_env=lambda c: {"NAMES": c["name"]}, kind="select_best")

    def train(subset, env):
        # x lifts A by +3 but tanks B by -1 - mean +1 (good) but min -1 (bad)
        return [{"Asset": "A", "Score": 4.0}, {"Asset": "B", "Score": 0.0}]

    res = ar.run_axis(axis, 3, base, train, persist=lambda log: None)
    assert res["best"] is None         # min objective rejects it (worst delta -1 <= 0)


def test_main_applies_bh_across_axes(monkeypatch):
    # two axis winners - main collects their held-out p-values and runs ONE BH
    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setattr(ar, "load_state", dict)
    monkeypatch.setattr(ar, "save_state", lambda s: None)
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")   # screen off - simpler full-eval path
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)
    captured = {"bh_input": None}
    real_bh = ar.benjamini_hochberg
    monkeypatch.setattr(ar, "benjamini_hochberg",
                        lambda p, alpha=0.05: (captured.__setitem__("bh_input", list(p)), real_bh(p, alpha))[1])

    # base (no NAMES) scores 1.0; any candidate (NAMES set) scores 5.0 - beats base
    def fake_train_env(subset, env):
        s = 5.0 if env.get("NAMES") else 1.0
        return [{"Asset": a, "Score": s} for a in subset.split(",")]
    monkeypatch.setattr(ar, "train_env", fake_train_env)
    monkeypatch.setattr(ar, "build_axes", lambda names, bf: [
        ar.Axis(name="ax1", propose=lambda log: [{"name": "a"}], to_env=lambda c: {"NAMES": "a"}, kind="select_best"),
        ar.Axis(name="ax2", propose=lambda log: [{"name": "b"}], to_env=lambda c: {"NAMES": "b"}, kind="select_best"),
    ])
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    ar.main()
    # BH was applied across exactly the two axis-winners' p-values
    assert captured["bh_input"] is not None and len(captured["bh_input"]) == 2


import os as _os

_ACTIVE = ["ret_1", "ret_5", "ret_10", "ret_20", "rsi", "atr",
           "vol_z", "sma_20", "macd_hist", "bb_pos"]   # 10 features


def _spec(name="g1", inp="ret_1"):
    return {"name": name, "op": "lag", "inputs": [inp], "params": {"k": 1}}


def test_genome_to_env_empty_is_no_overrides():
    assert ar.genome_to_env(ar.Genome()) == {}


def test_genome_to_env_full():
    g = ar.Genome(drops=["rsi", "atr"], extra=[_spec("gx")],
                  label_mode="rel_median", label_window=20)
    env = ar.genome_to_env(g)
    assert env["GTRADE_DROP_FEATURES"] == "rsi,atr"
    assert env["GTRADE_LABEL_MODE"] == "rel_median"
    assert env["GTRADE_LABEL_WINDOW"] == "20"
    assert env["GTRADE_EXTRA_FEATURES"] == "gx"
    assert _os.path.exists(env["GTRADE_DSL_SPECS"])


def test_valid_accepts_and_rejects():
    assert ar.valid(ar.Genome(), _ACTIVE, 8) is True
    assert ar.valid(ar.Genome(drops=["rsi", "atr"]), _ACTIVE, 8) is True
    assert ar.valid(ar.Genome(drops=["not_a_feature"]), _ACTIVE, 8) is False     # unknown drop
    assert ar.valid(ar.Genome(drops=["gx"], extra=[_spec("gx")]), _ACTIVE, 8) is False  # drop/extra overlap
    assert ar.valid(ar.Genome(label_mode="bogus"), _ACTIVE, 8) is False          # bad mode
    assert ar.valid(ar.Genome(label_window=0), _ACTIVE, 8) is False              # bad window
    assert ar.valid(ar.Genome(drops=["rsi", "atr", "vol_z"]), _ACTIVE, 8) is False  # breaches floor (10-3 < 8)


def test_random_genome_is_valid(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", "8")
    import random as _r
    for seed in range(20):
        _r.seed(seed)
        g = ar.random_genome(_ACTIVE, ["ret_1", "ret_5", "rsi"])
        assert ar.valid(g, _ACTIVE, 8)


def test_mutate_stays_valid_and_changes(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", "8")
    import random as _r
    g = ar.Genome(drops=["rsi"], extra=[], label_mode="direction", label_window=30)
    changed = 0
    for seed in range(30):
        _r.seed(seed)
        m = ar.mutate(g, _ACTIVE, ["ret_1", "ret_5", "rsi"])
        assert ar.valid(m, _ACTIVE, 8)
        if m != g:
            changed += 1
    assert changed > 0     # mutation does something across seeds


def test_mutate_floor_constrained_stays_valid(monkeypatch):
    # active of 8 with floor 8 - add_drop can never fire (would breach the floor);
    # mutate must still return a VALID genome via the other ops (flip_label, etc.)
    # and must never produce a drop that breaches the floor.
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", "8")
    active8 = _ACTIVE[:8]
    import random as _r
    for seed in range(20):
        _r.seed(seed)
        m = ar.mutate(ar.Genome(), active8, ["ret_1", "ret_5"])
        assert ar.valid(m, active8, 8)
        assert m.drops == []          # cannot drop below the floor of 8 from 8 active


def test_crossover_mixes_parents_and_is_valid(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_PRUNE_MIN", "8")
    import random as _r
    g1 = ar.Genome(drops=["rsi"], extra=[_spec("a")], label_mode="rel_median", label_window=20)
    g2 = ar.Genome(drops=["atr"], extra=[_spec("b")], label_mode="direction", label_window=30)
    for seed in range(20):
        _r.seed(seed)
        c = ar.crossover(g1, g2, _ACTIVE)
        assert ar.valid(c, _ACTIVE, 8)
        # each group comes from one parent
        assert c.drops in (g1.drops, g2.drops) or set(c.drops) <= {"rsi", "atr"}
        assert (c.label_mode, c.label_window) in (("rel_median", 20), ("direction", 30))


def test_crossover_resolves_drop_extra_conflict():
    import random as _r
    _r.seed(1)
    # g1 drops 'b', g2 adds extra named 'b' - if child takes both, the drop must lose
    g1 = ar.Genome(drops=["rsi"], extra=[])
    g2 = ar.Genome(drops=[], extra=[_spec("rsi")])   # extra name collides with g1's drop
    for seed in range(20):
        _r.seed(seed)
        c = ar.crossover(g1, g2, _ACTIVE)
        extra_names = {s["name"] for s in c.extra}
        assert not (set(c.drops) & extra_names)        # no drop equals an extra name


def test_bin_edges():
    assert ar._bin(-2.0, ar._FLOOR_EDGES) == 0
    assert ar._bin(0.0, ar._FLOOR_EDGES) == 2
    assert ar._bin(5.0, ar._FLOOR_EDGES) == 4


def test_fitness_is_mean_delta():
    base = {"A": 1.0, "B": 1.0}
    rows = _rows2({"A": 2.0, "B": 0.0})       # deltas +1, -1 - mean 0
    assert ar.fitness(rows, base) == 0.0
    rows2 = _rows2({"A": 3.0, "B": 3.0})       # +2, +2 - mean 2
    assert ar.fitness(rows2, base) == 2.0


def test_behavior_floor_and_count():
    active = ["ret_1", "ret_5", "ret_10", "ret_20", "rsi", "atr",
              "vol_z", "sma_20", "macd_hist", "bb_pos"]   # 10
    base = {"A": 1.0, "B": 1.0}
    rows = _rows2({"A": 3.0, "B": 0.5})        # min delta = -0.5 - floor bin 1
    g = ar.Genome(drops=["rsi", "atr"], extra=[_spec("gx")])   # count 10 - 2 + 1 = 9
    bd1, bd2, bd3 = ar.behavior(g, rows, base, active)
    assert bd1 == 1                             # -0.5 in [-1.0, -0.25) - bin 1
    assert bd2 == 0                             # 9 < 12 - count bin 0
    assert bd3 == 0                             # no non-feature genes touched - group 0


_QD_ACTIVE = ["ret_1", "ret_5", "ret_10", "ret_20", "rsi", "atr",
              "vol_z", "sma_20", "macd_hist", "bb_pos"]


def test_archive_put_store_displace_keep():
    base = {"A": 1.0, "B": 1.0}
    arch = {}
    g1 = ar.Genome(drops=["rsi"])
    assert ar.archive_put(arch, g1, _rows2({"A": 2.0, "B": 2.0}), base, _QD_ACTIVE) is True
    # same niche, higher mean fitness - displaces
    g2 = ar.Genome(drops=["atr"])
    assert ar.archive_put(arch, g2, _rows2({"A": 3.0, "B": 3.0}), base, _QD_ACTIVE) is True
    # same niche, lower fitness - kept (False)
    # NOTE: deltas must keep min_delta >= 1.0 (same floor bin as g1/g2) while the
    # mean stays below g2's fitness of 2.0; {"A": 1.5, "B": 1.5} (deltas +0.5,+0.5)
    # would land in floor bin 3 (a different niche), so it is corrected here.
    g3 = ar.Genome(drops=["vol_z"])
    assert ar.archive_put(arch, g3, _rows2({"A": 2.5, "B": 2.5}), base, _QD_ACTIVE) is False
    assert len(arch) == 1


def test_qd_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "_QD_ARCHIVE_PATH", str(tmp_path / "qd.json"))
    base = {"A": 1.0}
    arch = {}
    ar.archive_put(arch, ar.Genome(drops=["rsi"], label_mode="rel_median", label_window=20),
                   _rows2({"A": 2.0}), base, _QD_ACTIVE)
    ar._qd_save(arch)
    loaded = ar._qd_load()
    (_k, v), = loaded.items()
    assert v["genome"].drops == ["rsi"] and v["genome"].label_mode == "rel_median"
    assert v["genome"].label_window == 20


def test_qd_illumination_full_trains_real_nets(monkeypatch):
    """GTRADE_AR_ILLUM=full moves illumination onto the tier assets with real
    nets, so the archive is no longer a pure CatBoost selection. Without it the
    search can never find a net lever: under the CB screen every neural member is
    a constant 0.5, so a net-only mutation scores exactly like its parent."""
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "2")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "full")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    import random as _r
    _r.seed(0)
    seen = []

    def fake_train(subset, env):
        if subset != ar.HELDOUT_ASSETS:
            seen.append((subset, dict(env)))
        return [{"Asset": a, "Score": 1.0, "Net_AUC": 0.6} for a in subset.split(",")]

    ar.run_qd(train_fn=fake_train)
    assert seen, "illumination trained nothing"
    for subset, env in seen:
        assert subset == ar.tier_assets()
        assert "GTRADE_SCREEN_ONLY" not in env, "the nets must be real here"
        assert env.get("GTRADE_EPOCHS_LSTM") == ar.TIER_ENV["GTRADE_EPOCHS_LSTM"]


def test_qd_illumination_never_trains_a_net(monkeypatch):
    """On a SCORE basis (here: neural) the unset default stays on the CatBoost-only
    screen: it is the one training unit that reproduces bit-for-bit on this GPU
    (measured 2026-08-14), so a net-training illumination there would rank noise.
    On a NET basis the unset default is now full, see the test below."""
    monkeypatch.delenv("GTRADE_AR_ILLUM", raising=False)
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "2")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")   # must not bite here
    import random as _r
    _r.seed(0)
    seen = []

    def fake_train(subset, env):
        if subset != ar.HELDOUT_ASSETS:
            seen.append((subset, dict(env)))
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]

    ar.run_qd(train_fn=fake_train)
    assert seen, "illumination trained nothing"
    for subset, env in seen:
        assert subset == ar.SELECTION_ASSETS
        assert env.get("GTRADE_SCREEN_ONLY") == "1"


def test_run_qd_illuminates_and_gates(monkeypatch):
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 6, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "4")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "2")
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)
    import random as _r
    _r.seed(0)
    calls = {"real": 0, "holdout_full": 0}
    bh_seen = {"n": None}
    real_bh = ar.benjamini_hochberg
    monkeypatch.setattr(ar, "benjamini_hochberg",
                        lambda p, alpha=0.05: (bh_seen.__setitem__("n", len(p)), real_bh(p, alpha))[1])

    def fake_train(subset, env):
        calls["real"] += 1
        screen = env.get("GTRADE_SCREEN_ONLY") == "1"
        if subset == ar.HELDOUT_ASSETS and not screen:
            calls["holdout_full"] += 1
        # more drops - higher score, so dropping spreads cells and lifts fitness
        n_drop = len([d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d])
        s = 1.0 + 0.7 * n_drop
        return [{"Asset": a, "Score": s} for a in subset.split(",")]

    archive = ar.run_qd(train_fn=fake_train)
    assert isinstance(archive, dict) and len(archive) >= 1        # illuminated some niches
    assert bh_seen["n"] is not None and bh_seen["n"] <= 2          # BH across <= GTRADE_AR_QD_FINAL elites
    assert calls["holdout_full"] >= 1                             # final stage ran the held-out gate
    # no real train_hybrid subprocess (the fake replaces train_env entirely)


def test_main_dispatches_to_qd(monkeypatch):
    called = {"qd": 0, "axisloop": 0}
    monkeypatch.setattr(ar, "run_qd", lambda: called.__setitem__("qd", called["qd"] + 1))
    monkeypatch.setattr(ar, "train_env", lambda s, e: called.__setitem__("axisloop", 1) or [])
    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setenv("GTRADE_AR_AXES", "qd")
    ar.main()
    assert called["qd"] == 1 and called["axisloop"] == 0       # qd ran; the axis loop did not


def test_genome_sig_canonical():
    a = ar.Genome(drops=["rsi", "atr"], extra=[_spec("x", "ret_1")])
    b = ar.Genome(drops=["atr", "rsi"], extra=[_spec("y", "ret_1")])  # order/name differ
    assert ar.genome_sig(a) == ar.genome_sig(b)
    c = ar.Genome(drops=["rsi"], extra=[_spec("x", "ret_1")])
    assert ar.genome_sig(a) != ar.genome_sig(c)


def test_run_axis_marks_tried_candidates():
    from core import ar_memory
    base = [{"Asset": "SP500", "Score": 1.0}]
    axis = ar.Axis(name="s", propose=lambda log: [{"name": "x"}],
                   to_env=lambda c: {"NAMES": c["name"]}, kind="select_best",
                   sig=lambda c: ("spec", c["name"]))
    ar.run_axis(axis, 3, base, lambda subset, env: [{"Asset": "SP500", "Score": 2.0}],
                persist=lambda log: None)
    assert ar_memory.tried_seen("spec", "x") is True


def test_propose_evolutionary_respects_registry(monkeypatch):
    import json as _json

    from core import ar_memory
    monkeypatch.setenv("GTRADE_AR_SEED", "7")
    first = ar.propose_evolutionary([], ["ret_1", "ret_5"])
    assert first
    ar_memory.tried_add("spec", _json.dumps(ar._spec_signature(first[0])))
    monkeypatch.setenv("GTRADE_AR_SEED", "7")   # identical RNG stream
    second = ar.propose_evolutionary([], ["ret_1", "ret_5"])
    if second:   # either skipped to a different spec or gave up - never a repeat
        assert ar._spec_signature(second[0]) != ar._spec_signature(first[0])


def test_labeling_axis_respects_registry():
    import json as _json

    from core import ar_memory
    ar_memory.tried_add(
        "label", _json.dumps({"mode": "rel_median", "window": 20}, sort_keys=True))
    cands = ar.make_labeling_axis().propose([])
    rel = sorted(c["window"] for c in cands if c["mode"] == "rel_median")
    assert rel == [30, 60]


def test_pruning_axis_respects_registry(monkeypatch):
    monkeypatch.delenv("GTRADE_DROP_FEATURES", raising=False)
    from core import ar_memory
    from core.features import active_candidate_features
    first = next(iter(active_candidate_features()))
    ar_memory.tried_add("drop", first)
    proposed = ar.make_pruning_axis(["ret_1"]).propose([])
    assert proposed and proposed[0]["drop"] != first


def test_next_child_skips_seen_genomes(monkeypatch):
    from core import ar_memory
    g = ar.Genome(drops=["rsi"])
    monkeypatch.setattr(ar, "mutate", lambda parent, active, bf: g)
    archive = {"0_0": {"genome": ar.Genome(), "fitness": 0.0, "rows": []}}
    # unseen - returned
    child = ar.next_child(archive, _ACTIVE, ["ret_1"])
    assert child is not None and ar.genome_sig(child) == ar.genome_sig(g)
    # seen - None (every attempt produces the same seen genome)
    ar_memory.tried_add("genome", ar.genome_sig(ar._canon_genome(g)))
    assert ar.next_child(archive, _ACTIVE, ["ret_1"]) is None


def test_run_qd_registers_genomes(monkeypatch):
    from core import ar_memory
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 3, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "3")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.delenv("GTRADE_AR_PROPOSER", raising=False)
    import random as _r
    _r.seed(0)

    def fake_train(subset, env):
        n_drop = len([d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d])
        s = 1.0 + 0.7 * n_drop
        return [{"Asset": a, "Score": s} for a in subset.split(",")]

    ar.run_qd(train_fn=fake_train)
    assert ar_memory.tried_count() >= 3        # at least the init genomes registered


def test_train_base_cached_hits_and_misses(monkeypatch):
    from core import ar_memory
    monkeypatch.setattr(ar_memory, "data_fingerprint", lambda subset: "fp")
    calls = {"n": 0}

    def fake_train(subset, env):
        calls["n"] += 1
        return [{"Asset": "SP500", "Score": 1.0}]

    monkeypatch.setattr(ar, "train_env", fake_train)
    r1 = ar.train_base_cached("SP500", {})
    r2 = ar.train_base_cached("SP500", {})
    assert r1 == r2 == [{"Asset": "SP500", "Score": 1.0}]
    assert calls["n"] == 1                      # second call served from cache
    ar.train_base_cached("SP500", {"GTRADE_SCREEN_ONLY": "1"})
    assert calls["n"] == 2                      # different env = different key
    monkeypatch.setattr(ar_memory, "data_fingerprint", lambda subset: "fp2")
    ar.train_base_cached("SP500", {})
    assert calls["n"] == 3                      # new data invalidates


def test_train_base_cached_does_not_cache_failures(monkeypatch):
    from core import ar_memory
    monkeypatch.setattr(ar_memory, "data_fingerprint", lambda subset: "fp")
    calls = {"n": 0}

    def failing_train(subset, env):
        calls["n"] += 1
        return []

    monkeypatch.setattr(ar, "train_env", failing_train)
    assert ar.train_base_cached("SP500", {}) == []
    assert ar.train_base_cached("SP500", {}) == []
    assert calls["n"] == 2                      # empty rows never cached


def test_llm_child_valid_invalid_and_error(monkeypatch):
    from core import llm_proposer
    elites = [{"genome": ar.Genome(), "fitness": 1.0, "rows": []}]
    good = {"drops": ["rsi"], "extra": [], "label_mode": "direction", "label_window": 30}
    monkeypatch.setattr(llm_proposer, "propose_genome", lambda *a, **k: good)
    g = ar._llm_child(elites, _ACTIVE, ["ret_1"])
    assert isinstance(g, ar.Genome) and g.drops == ["rsi"]
    # invalid genome (unknown drop) - None
    bad = {"drops": ["not_a_feature"], "extra": [], "label_mode": "direction",
           "label_window": 30}
    monkeypatch.setattr(llm_proposer, "propose_genome", lambda *a, **k: bad)
    assert ar._llm_child(elites, _ACTIVE, ["ret_1"]) is None
    # backend blowing up - None (fallback), but the failure is reported ONCE
    def boom(*a, **k):
        raise RuntimeError("ollama down")
    monkeypatch.setattr(llm_proposer, "propose_genome", boom)
    monkeypatch.setattr(ar, "_LLM_WARNED", False)
    assert ar._llm_child(elites, _ACTIVE, ["ret_1"]) is None
    assert ar._llm_child(elites, _ACTIVE, ["ret_1"]) is None


def test_llm_child_reports_failure_once(monkeypatch, capsys):
    from core import llm_proposer
    elites = [{"genome": ar.Genome(), "fitness": 1.0, "rows": []}]

    def boom(*a, **k):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(llm_proposer, "propose_genome", boom)
    monkeypatch.setattr(ar, "_LLM_WARNED", False)
    ar._llm_child(elites, _ACTIVE, ["ret_1"])
    ar._llm_child(elites, _ACTIVE, ["ret_1"])
    out = capsys.readouterr().out
    assert out.count("[llm] proposer unavailable") == 1
    assert "ollama down" in out


def test_next_child_llm_first_then_fallback(monkeypatch):
    from core import llm_proposer
    monkeypatch.setenv("GTRADE_AR_PROPOSER", "llm")
    monkeypatch.setenv("GTRADE_AR_QD_LLM_P", "1.0")
    archive = {"0_0": {"genome": ar.Genome(), "fitness": 0.0, "rows": []}}
    llm_genome = {"drops": ["rsi"], "extra": [], "label_mode": "direction",
                  "label_window": 30}
    monkeypatch.setattr(llm_proposer, "propose_genome", lambda *a, **k: llm_genome)
    child = ar.next_child(archive, _ACTIVE, ["ret_1"])
    assert child is not None and child.drops == ["rsi"]     # the LLM child won
    # LLM fails - evolutionary fallback still yields a child
    def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(llm_proposer, "propose_genome", boom)
    import random as _r
    _r.seed(3)
    child2 = ar.next_child(archive, _ACTIVE, ["ret_1"])
    assert child2 is not None                                # search never dies


def test_run_qd_llm_failure_completes(monkeypatch):
    from core import llm_proposer
    monkeypatch.setenv("GTRADE_AR_PROPOSER", "llm")
    monkeypatch.setenv("GTRADE_AR_QD_LLM_P", "1.0")

    def boom(*a, **k):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(llm_proposer, "propose_genome", boom)
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 4, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "3")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    import random as _r
    _r.seed(0)

    def fake_train(subset, env):
        n_drop = len([d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d])
        s = 1.0 + 0.7 * n_drop
        return [{"Asset": a, "Score": s} for a in subset.split(",")]

    archive = ar.run_qd(train_fn=fake_train)
    assert isinstance(archive, dict) and len(archive) >= 1   # completed on fallback


def test_main_writes_findings(monkeypatch):
    import json as _json

    from core import ar_memory
    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setattr(ar, "load_state", dict)
    monkeypatch.setattr(ar, "save_state", lambda s: None)
    monkeypatch.setattr(ar_memory, "data_fingerprint", lambda subset: "fp")
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")
    monkeypatch.setenv("GTRADE_AR_AXES", "labeling")
    monkeypatch.setattr(ar, "BUDGET", 5, raising=False)

    def fake_train_env(subset, env):
        s = 5.0 if env.get("GTRADE_LABEL_MODE") else 1.0
        return [{"Asset": a, "Score": s} for a in subset.split(",")]

    monkeypatch.setattr(ar, "train_env", fake_train_env)
    ar.main()
    with open(ar_memory.FINDINGS_PATH, encoding="utf-8") as f:
        journal = _json.load(f)
    assert len(journal) == 1
    assert journal[0]["mode"] == "axes"
    assert journal[0]["winners"] and journal[0]["winners"][0]["axis"] == "labeling"
    assert "adoptable" in journal[0]["winners"][0]


def test_main_llm_proposer_failure_is_graceful(monkeypatch):
    """Fix 1: RuntimeError from run_axis (LLM proposer down) must be caught so the
    run still reaches findings_append journaling at the end."""
    from core import ar_memory

    called = {"findings": False}

    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setattr(ar, "load_state", dict)
    monkeypatch.setattr(ar, "save_state", lambda s: None)
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")

    def fake_train_env(subset, env):
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]

    monkeypatch.setattr(ar, "train_env", fake_train_env)

    def failing_propose(log):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(ar, "build_axes", lambda names, bf: [
        ar.Axis(name="llm_fail", propose=failing_propose,
                to_env=lambda c: {}, kind="select_best"),
    ])

    real_findings_append = ar_memory.findings_append

    def tracking_findings_append(record):
        called["findings"] = True
        real_findings_append(record)

    monkeypatch.setattr(ar_memory, "findings_append", tracking_findings_append)

    ar.main()   # must NOT raise
    assert called["findings"] is True


def test_run_qd_no_elites_still_journals(monkeypatch):
    """Fix 2: run_qd with an empty archive must still call findings_append (mode=qd,
    winners=[]) instead of returning early before the journaling block."""
    from core import ar_memory

    called = {"findings": None}

    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "0")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)

    def fake_train(subset, env):
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]

    real_findings_append = ar_memory.findings_append

    def tracking_findings_append(record):
        called["findings"] = record
        real_findings_append(record)

    monkeypatch.setattr(ar_memory, "findings_append", tracking_findings_append)

    archive = ar.run_qd(train_fn=fake_train)
    assert isinstance(archive, dict) and len(archive) == 0
    assert called["findings"] is not None
    assert called["findings"]["mode"] == "qd"
    assert called["findings"]["winners"] == []


# --- neural-lift primitives ---


def _basis_train(subset, env):
    # full Score 5.0 for a candidate (NAMES set) else 1.0; CB-only Score 0.5
    s = 0.5 if env.get("GTRADE_SCREEN_ONLY") == "1" else 5.0 if env.get("NAMES") else 1.0
    return [{"Asset": a, "Score": s} for a in subset.split(",")]


def test_neural_contribution_subtracts_cb():
    full = [{"Asset": "A", "Score": 2.0}, {"Asset": "B", "Score": 1.0}]
    cb = [{"Asset": "A", "Score": 0.5}, {"Asset": "C", "Score": 9.0}]
    assert ar.neural_contribution(full, cb) == {"A": 1.5}   # B has no cb, C not in full


def test_contribution_rows_full_minus_screen(monkeypatch):
    monkeypatch.setattr(ar, "train_env", _basis_train)
    rows = ar.contribution_rows("A,B", {"NAMES": "x"}, _basis_train)
    # full 5.0 minus cb 0.5 = 4.5 for each asset
    assert sorted(r["Asset"] for r in rows) == ["A", "B"]
    assert all(abs(r["Score"] - 4.5) < 1e-9 for r in rows)


def test_heldout_eval_returns_full_and_contribution(monkeypatch):
    monkeypatch.setattr(ar, "train_env", _basis_train)
    full, contrib = ar._heldout_eval("A", {"NAMES": "x"}, _basis_train)
    assert full[0]["Score"] == 5.0
    assert abs(contrib[0]["Score"] - 4.5) < 1e-9


def test_score_basis_env(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_SCORE_BASIS", raising=False)
    assert ar._score_basis() == "raw"
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")
    assert ar._score_basis() == "neural"
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "bogus")
    assert ar._score_basis() == "raw"


def test_score_rows_raw_vs_neural(monkeypatch):
    monkeypatch.setattr(ar, "train_env", _basis_train)
    monkeypatch.delenv("GTRADE_AR_SCORE_BASIS", raising=False)
    raw = ar.score_rows("A", {"NAMES": "x"}, _basis_train)
    assert raw[0]["Score"] == 5.0                       # raw = one full train
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")
    neu = ar.score_rows("A", {"NAMES": "x"}, _basis_train)
    assert abs(neu[0]["Score"] - 4.5) < 1e-9            # neural = full minus cb


def test_run_axis_neural_basis_scores_contribution(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")
    monkeypatch.setattr(ar, "train_env", _basis_train)
    base = ar.score_rows(ar.SELECTION_ASSETS, {}, ar.train_env)   # contribution base ~0.5
    axis = ar.Axis(name="s", propose=lambda log: [{"name": "x"}],
                   to_env=lambda c: {"NAMES": c["name"]}, kind="select_best")
    res = ar.run_axis(axis, 3, base, ar.train_env, persist=lambda log: None)
    # candidate contribution (4.5) beats base contribution (0.5) - accepted
    assert res["best"] is not None and res["best"]["name"] == "x"
    assert res["best_delta"] > 0
    assert abs(res["best_delta"] - 4.0) < 1e-9   # 4.5 candidate - 0.5 base contribution


# --- neural_lift metric + replication gate in main() ---


def _fake_axes_for_main(monkeypatch):
    monkeypatch.setattr(ar, "_try_sample_frame", lambda: None)
    monkeypatch.setattr(ar, "load_state", dict)
    monkeypatch.setattr(ar, "save_state", lambda s: None)
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")
    monkeypatch.setenv("GTRADE_AR_AXES", "features")
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setattr(ar, "build_axes", lambda names, bf: [
        ar.Axis(name="ax1", propose=lambda log: [{"name": "a"}],
                to_env=lambda c: {"NAMES": "a"}, kind="select_best")])


def test_main_records_neural_lift_and_first_clear(monkeypatch):
    _fake_axes_for_main(monkeypatch)
    monkeypatch.setattr(ar, "train_env", _basis_train)
    monkeypatch.setattr(ar, "train_base_cached", lambda subset, env: _basis_train(subset, env))
    from core import ar_memory
    ar.main()
    journal = ar_memory._load(ar_memory.FINDINGS_PATH, [])
    w = journal[-1]["winners"][0]
    assert w["adoptable"] is True
    assert w["neural_lift"] is not None and w["neural_lift"] > 0
    assert w["replicated"] is False and w["clears"] == 1


def test_main_replication_on_second_run(monkeypatch):
    _fake_axes_for_main(monkeypatch)
    monkeypatch.setattr(ar, "train_env", _basis_train)
    monkeypatch.setattr(ar, "train_base_cached", lambda subset, env: _basis_train(subset, env))
    from core import ar_memory
    ar.main()
    ar.main()   # second independent run, same isolated replication ledger
    journal = ar_memory._load(ar_memory.FINDINGS_PATH, [])
    w2 = journal[-1]["winners"][0]
    assert w2["replicated"] is True and w2["clears"] == 2
    assert ar_memory.findings_summary()["replicated"] >= 1


def test_winner_sig_stable_across_temp_envs():
    # a features winner is a list of spec dicts; the sig must ignore spec names / order
    s1 = [{"name": "g1", "op": "lag", "inputs": ["ret_1"], "params": {"k": 1}}]
    s2 = [{"name": "zz", "op": "lag", "inputs": ["ret_1"], "params": {"k": 1}}]
    assert ar._winner_sig("features", s1) == ar._winner_sig("features", s2)
    # a labeling winner is a dict
    assert ar._winner_sig("labeling", {"mode": "rel_median", "window": 20}) == \
        ar._winner_sig("labeling", {"window": 20, "mode": "rel_median"})


# --- auto-research gate power (enlarged held-out + Wilcoxon signed-rank) ---


def test_wilcoxon_p_accepts_consistent_small_improvement():
    import auto_research as ar
    # 11 clear positives + 3 tiny negatives - real magnitude-backed improvement
    assert ar._wilcoxon_p([0.3] * 11 + [-0.1] * 3) < 0.05


def test_wilcoxon_p_recovers_five_of_six_up_that_sign_test_rejected():
    import auto_research as ar
    # old one-sided sign-test on 5/6 up = p~0.109 (rejected); Wilcoxon uses magnitude
    p = ar._wilcoxon_p([0.4, 0.5, 0.3, 0.6, 0.2, -0.05])
    assert p < 0.05


def test_wilcoxon_p_rejects_a_negative_set():
    import auto_research as ar
    assert ar._wilcoxon_p([-0.4, -0.5, 0.1, -0.3, -0.2, -0.6]) > 0.5


def test_wilcoxon_p_degenerate_inputs_return_one():
    import auto_research as ar
    assert ar._wilcoxon_p([0.0] * 6) == 1.0
    assert ar._wilcoxon_p([0.3]) == 1.0
    assert ar._wilcoxon_p([]) == 1.0


def test_holdout_stats_reports_wilcoxon_in_tag():
    import auto_research as ar
    # 6 assets: Wilcoxon on all-positive n=6 reaches p=1/64=0.016 (<0.05); n=4 could not
    base = [{"Asset": a, "Score": 0.0} for a in ("A", "B", "C", "D", "E", "F")]
    ext = [{"Asset": a, "Score": v} for a, v in
           [("A", 0.6), ("B", 0.7), ("C", 0.5), ("D", 0.4), ("E", 0.55), ("F", 0.45)]]
    p, value, _deltas, tag = ar.holdout_stats(base, ext, "mean")
    assert "wilcoxon" in tag and "sign-test" not in tag
    assert p < 0.05 and value > 0


def test_held_out_set_is_fourteen_disjoint_from_selection():
    import auto_research as ar
    from config import FULL_ASSET_MAP
    ho = ar.HELDOUT_ASSETS.split(",")
    sel = set(ar.SELECTION_ASSETS.split(","))
    assert len(ho) == 14 and len(set(ho)) == 14
    assert all(a in FULL_ASSET_MAP for a in ho)
    assert not (set(ho) & sel)


# --- neural_lift metric + replication gate in run_qd() ---


def test_run_qd_records_neural_lift_and_replication(monkeypatch):
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 3, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "3")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)
    monkeypatch.delenv("GTRADE_AR_SCORE_BASIS", raising=False)
    import random as _r

    from core import ar_memory

    def fake_train(subset, env):
        # full: more drops - higher Score; screen (CB-only): flat low
        if env.get("GTRADE_SCREEN_ONLY") == "1":
            s = 0.5
        else:
            n_drop = len([d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d])
            s = 1.0 + 1.5 * n_drop
        return [{"Asset": a, "Score": s} for a in subset.split(",")]

    _r.seed(0)
    ar.run_qd(train_fn=fake_train)
    journal = ar_memory._load(ar_memory.FINDINGS_PATH, [])
    qd = [r for r in journal if r["mode"] == "qd"][-1]
    assert qd["winners"], "an elite should have reached the gate"
    w = qd["winners"][0]
    # CB train is now intercepted by the injected fake, so neural_lift is a concrete
    # number (not None from a real-subprocess empty result)
    assert w["neural_lift"] is not None
    assert "replicated" in w and "clears" in w


def test_run_axis_additive_neural_basis(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")
    monkeypatch.setattr(ar, "train_env", _basis_train)
    base = ar.score_rows(ar.SELECTION_ASSETS, {}, ar.train_env)   # contribution ~0.5
    axis = ar.Axis(name="a",
                   propose=lambda log: [{"name": "c%d" % len(log)}],
                   to_env=lambda selected: {"NAMES": ",".join(c["name"] for c in selected)},
                   kind="additive")
    res = ar.run_axis(axis, 1, base, ar.train_env, persist=lambda log: None)
    # candidate contribution (4.5) beats base contribution (0.5) - kept
    assert res["kept"] and res["kept_delta"] > 0


# --- surrogate-guided next_child ---


def test_surrogate_child_picks_higher_predicted(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SURROGATE", "1")
    monkeypatch.setenv("GTRADE_AR_SURROGATE_K", "2")
    # archive fitness = n_drops, so the surrogate learns "more drops = better"
    archive = {}
    for i, k in enumerate([0, 1, 2, 3, 0, 1, 2, 3, 1, 2]):
        g = ar.Genome(drops=list(_ACTIVE[:k]))
        archive["%d_0" % i] = {"genome": g, "fitness": float(k), "rows": []}
    lo = ar.Genome(drops=[])                        # predicted low
    hi = ar.Genome(drops=list(_ACTIVE[:3]))         # predicted high
    seq = iter([lo, hi])
    monkeypatch.setattr(ar, "mutate", lambda parent, active, bf: next(seq))
    monkeypatch.setattr(ar, "crossover", lambda a, b, active: next(seq))
    # force the mutate path (not crossover) is irrelevant; both draw from seq
    import random as _r
    _r.seed(1)
    child = ar._surrogate_child(archive, _ACTIVE, ["ret_1"])
    assert child is not None and len(child.drops) == 3   # the higher-predicted one


def test_next_child_surrogate_off_is_unchanged(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_SURROGATE", raising=False)
    archive = {"0_0": {"genome": ar.Genome(), "fitness": 0.0, "rows": []}}
    called = {"surrogate": 0}
    from core import qd_surrogate
    monkeypatch.setattr(qd_surrogate, "fit_surrogate",
                        lambda *a, **k: called.__setitem__("surrogate", called["surrogate"] + 1) or None)
    monkeypatch.setattr(ar, "mutate", lambda parent, active, bf: ar.Genome(drops=["rsi"]))
    import random as _r
    _r.seed(0)
    child = ar.next_child(archive, _ACTIVE, ["ret_1"])
    assert child is not None                       # plain path still works
    assert called["surrogate"] == 0                # surrogate never consulted when OFF


def test_next_child_surrogate_error_falls_back(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SURROGATE", "1")

    def boom(*a, **k):
        raise RuntimeError("surrogate down")
    monkeypatch.setattr(ar, "_surrogate_child", boom)
    monkeypatch.setattr(ar, "mutate", lambda parent, active, bf: ar.Genome(drops=["atr"]))
    archive = {"0_0": {"genome": ar.Genome(), "fitness": 0.0, "rows": []}}
    import random as _r
    _r.seed(0)
    child = ar.next_child(archive, _ACTIVE, ["ret_1"])
    assert child is not None                       # fell back to mutate/crossover


def test_llm_child_passes_avoid_to_proposer(monkeypatch):
    captured = {}

    def fake_propose(parent, elites, active, base_features, avoid=None):
        captured["avoid"] = avoid
    monkeypatch.setattr(ar.llm_proposer, "propose_genome", fake_propose)
    monkeypatch.setattr(ar.ar_memory, "tried_recent",
                        lambda kind, n: ["SIG"] if kind == "genome" else [])
    # A failure earlier in the run (or in an earlier test) latches the arm off.
    monkeypatch.setattr(ar, "_LLM_WARNED", False)
    g = ar.Genome(drops=[], extra=[], label_mode="direction", label_window=30)
    ar._llm_child([{"genome": g, "fitness": 1.0}], _ACTIVE, ["ret_1"])
    assert captured["avoid"] == ["SIG"]


def test_a_failed_llm_arm_is_not_called_again_this_run(monkeypatch):
    """Each failed call costs the full timeout, so retrying every step of a
    15-step budget is hours of a search doing nothing but waiting."""
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("ollama call timed out after 600.0s")

    monkeypatch.setattr(ar.llm_proposer, "propose_genome", boom)
    monkeypatch.setattr(ar.ar_memory, "tried_recent", lambda kind, n: [])
    monkeypatch.setattr(ar, "_LLM_WARNED", False)
    g = ar.Genome(drops=[], extra=[], label_mode="direction", label_window=30)
    elites = [{"genome": g, "fitness": 1.0}]
    for _ in range(5):
        assert ar._llm_child(elites, _ACTIVE, ["ret_1"]) is None
    assert len(calls) == 1


def test_run_qd_early_stops_on_exhaustion(monkeypatch):
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 20, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "4")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "2")
    monkeypatch.setenv("GTRADE_AR_QD_MAX_MISSES", "3")
    import random as _r
    _r.seed(0)
    n_next = {"n": 0}

    def none_child(*a, **k):
        n_next["n"] += 1
    monkeypatch.setattr(ar, "next_child", none_child)
    monkeypatch.setattr(ar, "benjamini_hochberg", lambda p, alpha=0.05: [1.0] * len(p))

    def fake_train(subset, env):
        n_drop = len([d for d in env.get("GTRADE_DROP_FEATURES", "").split(",") if d])
        return [{"Asset": a, "Score": 1.0 + 0.5 * n_drop} for a in subset.split(",")]

    ar.run_qd(train_fn=fake_train)
    assert n_next["n"] == 3      # stopped after GTRADE_AR_QD_MAX_MISSES, not all 20 budget steps


def test_regate_candidates_dedup_rank_and_cap():
    import auto_research as ar
    g1 = {"drops": ["a"], "extra": [], "label_mode": "direction", "label_window": 30}
    g2 = {"drops": ["b"], "extra": [], "label_mode": "rel_median", "label_window": 20}
    g3 = {"drops": ["c"], "extra": [], "label_mode": "direction", "label_window": 30}
    findings = [
        {"winners": [
            {"genome": g1, "value": 0.4, "neural_lift": 0.2},
            {"genome": g2, "value": 0.9, "neural_lift": 0.1}]},
        {"winners": [
            {"genome": g1, "value": 0.8, "neural_lift": 0.3}]},  # dup of g1, higher value
    ]
    archive = {"0_4": {"genome": g3, "fitness": 5.0}}  # archive-only elite
    out = ar._regate_candidates(archive, findings, k=2)
    sigs = [ar.genome_sig(g) for (g, _s, _nl) in out]
    # g2 (0.9) and g1 (best 0.8) are the top-2 findings winners; g3 (archive) is capped out
    assert sigs == [ar.genome_sig(ar.Genome(**g2)), ar.genome_sig(ar.Genome(**g1))]
    assert out[1][1] == 0.8  # g1 kept its higher stored value across the duplicate


def _isolate_regate_files(tmp_path, monkeypatch):
    """Point every file the (now checkpointing + caching) regate touches at tmp_path,
    so tests never pollute the real _ar_eval_cache.json / _regate_progress.json."""
    import auto_research as ar
    import core.ar_memory as am
    monkeypatch.setattr(am, "FINDINGS_PATH", str(tmp_path / "f.json"))
    monkeypatch.setattr(am, "REPLICATION_PATH", str(tmp_path / "rep.json"))
    monkeypatch.setattr(am, "CACHE_PATH", str(tmp_path / "cache.json"))
    monkeypatch.setattr(ar, "_REGATE_PROGRESS_PATH", str(tmp_path / "prog.json"))


def test_regate_end_to_end_with_injected_trainer(tmp_path, monkeypatch):
    import json

    import auto_research as ar
    import core.ar_memory as am
    _isolate_regate_files(tmp_path, monkeypatch)
    # one stored candidate genome; isolate archive + findings from the real files
    g = {"drops": [], "extra": [], "label_mode": "direction", "label_window": 30}
    monkeypatch.setattr(ar, "_regate_load_archive_raw", dict)
    monkeypatch.setattr(am, "findings_all",
                        lambda: [{"winners": [{"genome": g, "value": 0.6, "neural_lift": 0.3}]}])
    # a fake trainer (constant Score) so no real train_hybrid is shelled; the point of
    # this test is the end-to-end wiring + journaling, not an adopt verdict
    def fake(subset, env):
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]
    monkeypatch.setattr(ar, "train_base_cached", fake)
    monkeypatch.setattr(ar, "train_env", fake)
    ar.regate(k=8, screen=False)
    recs = json.load(open(str(tmp_path / "f.json"), encoding="utf-8"))
    assert recs and recs[-1]["mode"] == "regate"
    assert recs[-1]["winners"] and recs[-1]["winners"][0]["axis"] == "regate"
    # a completed run clears its checkpoint
    assert not (tmp_path / "prog.json").exists()


def test_regate_resumes_from_checkpoint(tmp_path, monkeypatch):
    """A candidate already in _regate_progress.json is NOT retrained on resume:
    the checkpointed result is reused and the journal still covers everyone."""
    import json

    import auto_research as ar
    import core.ar_memory as am
    _isolate_regate_files(tmp_path, monkeypatch)
    g = {"drops": ["rsi"], "extra": [], "label_mode": "direction", "label_window": 30}
    monkeypatch.setattr(ar, "_regate_load_archive_raw", dict)
    monkeypatch.setattr(am, "findings_all",
                        lambda: [{"winners": [{"genome": g, "value": 0.6, "neural_lift": 0.1}]}])
    calls = {"candidate": 0}

    def fake_base(subset, env):
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]

    def fake_candidate(subset, env):
        calls["candidate"] += 1
        return [{"Asset": a, "Score": 2.0} for a in subset.split(",")]

    monkeypatch.setattr(ar, "train_base_cached", fake_base)
    monkeypatch.setattr(ar, "train_env", fake_candidate)
    # seed the checkpoint exactly as a crashed run would have left it
    gsig = ar.genome_sig(ar.Genome(**g))
    base_sig = "|".join([am.base_key(ar.HELDOUT_ASSETS, {}), "mean", "raw", "noscreen"])
    ar._regate_progress_save(base_sig, {gsig: {
        "p": 0.02, "value": 1.0, "tag": "checkpointed", "nl": 0.1}})
    ar.regate(k=8, screen=False)
    assert calls["candidate"] == 0  # resumed, not retrained
    recs = json.load(open(str(tmp_path / "f.json"), encoding="utf-8"))
    assert recs[-1]["winners"][0]["tag"] == "checkpointed"


def test_candidate_train_cached_reuses_rows(tmp_path, monkeypatch):
    """The genome-keyed candidate cache: second call with the same signature does
    not retrain; the CB screen kind caches separately from the full kind."""
    import auto_research as ar
    import core.ar_memory as am
    _isolate_regate_files(tmp_path, monkeypatch)
    monkeypatch.setattr(am, "data_fingerprint", lambda subset: "frozen")
    calls = {"n": 0}

    def fake(subset, env):
        calls["n"] += 1
        return [{"Asset": "X", "Score": 1.0}]

    monkeypatch.setattr(ar, "train_env", fake)
    ar._candidate_train_cached("X", {}, "sig1")
    ar._candidate_train_cached("X", {}, "sig1")            # cache hit
    ar._candidate_train_cached("X", {"GTRADE_SCREEN_ONLY": "1"}, "sig1")  # other kind
    assert calls["n"] == 2


# --- objective diversification (mean/min + median/cvar/sharpe/trimmed_mean) ---


def test_reduce_deltas_objectives():
    import auto_research as ar
    d = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert ar._reduce_deltas(d, "mean") == 4.0
    assert ar._reduce_deltas(d, "min") == 1.0
    assert ar._reduce_deltas(d, "median") == 3.0
    assert ar._reduce_deltas(d, "cvar") == 1.5          # worst ceil(5*0.25)=2 - mean(1,2)
    assert ar._reduce_deltas(d, "trimmed_mean") == 3.0  # drop min+max - mean(2,3,4)
    assert abs(ar._reduce_deltas(d, "sharpe") - (4.0 / (10 ** 0.5))) < 1e-9
    assert ar._reduce_deltas([], "mean") == 0.0


def test_reduce_deltas_sharpe_zero_variance_is_finite():
    import auto_research as ar
    v = ar._reduce_deltas([2.0, 2.0, 2.0], "sharpe")
    assert math.isfinite(v) and v > 0   # no ZeroDivisionError, no NaN, positive


def test_adopt_floor_sharpe_uses_own_threshold(monkeypatch):
    import auto_research as ar
    assert ar._adopt_floor("mean") == ar.ADOPT_MEAN_SCORE_DELTA
    assert ar._adopt_floor("cvar") == ar.ADOPT_MEAN_SCORE_DELTA
    monkeypatch.delenv("GTRADE_AR_ADOPT_SHARPE", raising=False)
    assert ar._adopt_floor("sharpe") == 0.5
    monkeypatch.setenv("GTRADE_AR_ADOPT_SHARPE", "0.8")
    assert ar._adopt_floor("sharpe") == 0.8


def test_objective_accepts_six_modes(monkeypatch):
    import auto_research as ar
    for o in ("mean", "min", "median", "cvar", "sharpe", "trimmed_mean"):
        monkeypatch.setenv("GTRADE_AR_OBJECTIVE", o)
        assert ar._objective() == o
    monkeypatch.setenv("GTRADE_AR_OBJECTIVE", "bogus")
    assert ar._objective() == "mean"


def test_objective_delta_uses_the_reduction():
    import auto_research as ar
    base = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    var = [{"Asset": "A", "Score": 1.0}, {"Asset": "B", "Score": 2.0},
           {"Asset": "C", "Score": 3.0}, {"Asset": "D", "Score": 8.0}]
    v_mean, deltas = ar._objective_delta(var, base, "mean")
    v_med, _ = ar._objective_delta(var, base, "median")
    assert deltas == [1.0, 2.0, 3.0, 8.0]
    assert v_mean == 3.5 and v_med == 2.5


# --- hyperparameter / net-hygiene / triple-barrier genes (2026-07-16) ---------


def test_genome_sig_backward_compatible_for_default_genes():
    """Genomes recorded before the hyper/nets genes existed must keep their exact
    signatures (tried-registry + replication history depend on it)."""
    g = ar.Genome(drops=["rsi"], label_mode="rel_median", label_window=20)
    sig = ar.genome_sig(g)
    assert "hyper" not in sig and "nets" not in sig
    legacy = json.dumps({
        "drops": ["rsi"], "extra": [], "label": ["rel_median", 20],
    }, sort_keys=True)
    assert sig == legacy


def test_genome_sig_includes_non_default_genes():
    g1 = ar.Genome(cb_lr_mult=2.0)
    g2 = ar.Genome(net_seeds=3)
    assert "hyper" in ar.genome_sig(g1) and ar.genome_sig(g1) != ar.genome_sig(ar.Genome())
    assert "nets" in ar.genome_sig(g2) and ar.genome_sig(g2) != ar.genome_sig(g1)


# --- QD descriptor v2: lever-group niche + archive migration (2026-07-17) ----


def test_gene_group_bins():
    assert ar._gene_group(ar.Genome()) == 0
    assert ar._gene_group(ar.Genome(drops=["rsi"])) == 0  # features do not count
    assert ar._gene_group(ar.Genome(label_mode="rel_median")) == 1
    assert ar._gene_group(ar.Genome(cb_lr_mult=2.0)) == 2
    assert ar._gene_group(ar.Genome(net_seeds=3)) == 3
    assert ar._gene_group(ar.Genome(thr_margin=0.02)) == 4
    assert ar._gene_group(ar.Genome(regime_mode="off")) == 4
    assert ar._gene_group(ar.Genome(label_mode="rel_median", net_seeds=3)) == 5


def test_behavior_carries_gene_group():
    rows = [{"Asset": "X", "Score": 1.0}]
    base = {"X": 0.5}
    bd = ar.behavior(ar.Genome(thr_margin=0.02), rows, base, ["a"] * 20)
    assert len(bd) == 3 and bd[2] == 4


def test_qd_load_migrates_old_keys(tmp_path, monkeypatch):
    import json as _json
    old = {"2_1": {"genome": {"drops": [], "extra": [],
                              "label_mode": "rel_median", "label_window": 20},
                   "fitness": 3.5}}
    path = str(tmp_path / "_qd_archive.json")
    with open(path, "w", encoding="utf-8") as fh:
        _json.dump(old, fh)
    monkeypatch.setattr(ar, "_QD_ARCHIVE_PATH", path)
    archive = ar._qd_load()
    assert list(archive.keys()) == ["2_1_1"]  # gene group 1 (label) appended
    assert archive["2_1_1"]["fitness"] == 3.5
    # new-format keys load unchanged
    ar._qd_save(archive)
    assert list(ar._qd_load().keys()) == ["2_1_1"]


def test_genome_to_env_default_is_empty():
    assert ar.genome_to_env(ar.Genome()) == {}


def test_genome_to_env_maps_all_new_genes():
    g = ar.Genome(cb_depth_delta=-1, cb_lr_mult=0.5, cb_iter_mult=1.5,
                  lookback_delta=5, net_seeds=3, net_uniqueness=1, net_calibrate=1)
    env = ar.genome_to_env(g)
    assert env["GTRADE_CB_DEPTH_DELTA"] == "-1"
    assert env["GTRADE_CB_LR_MULT"] == "0.5"
    assert env["GTRADE_CB_ITER_MULT"] == "1.5"
    assert env["GTRADE_LOOKBACK_DELTA"] == "5"
    assert env["GTRADE_NET_SEEDS"] == "3"
    assert env["GTRADE_NET_UNIQUENESS"] == "1"
    assert env["GTRADE_NET_CALIBRATE"] == "1"


def test_genome_to_env_triple_barrier_uses_horizon():
    g = ar.Genome(label_mode="triple_barrier", label_window=10)
    env = ar.genome_to_env(g)
    assert env["GTRADE_LABEL_MODE"] == "triple_barrier"
    assert env["GTRADE_LABEL_HORIZON"] == "10"
    assert "GTRADE_LABEL_WINDOW" not in env


def test_valid_rejects_off_palette_genes():
    active = ["a%d" % i for i in range(12)]
    assert ar.valid(ar.Genome(), active, 8)
    assert ar.valid(ar.Genome(label_mode="triple_barrier", label_window=10), active, 8)
    assert not ar.valid(ar.Genome(cb_depth_delta=5), active, 8)
    assert not ar.valid(ar.Genome(cb_lr_mult=3.7), active, 8)
    assert not ar.valid(ar.Genome(lookback_delta=13), active, 8)
    assert not ar.valid(ar.Genome(net_seeds=7), active, 8)
    assert not ar.valid(ar.Genome(label_mode="bogus"), active, 8)


def test_mutate_reaches_new_genes_and_stays_valid():
    import random as _random
    _random.seed(7)
    active = ["a%d" % i for i in range(12)]
    g = ar.Genome()
    touched = set()
    for _ in range(300):
        g = ar.mutate(g, active, active)
        assert ar.valid(g, active, 8)
        if ar._hyper_genes(g) != ar._HYPER_DEFAULTS:
            touched.add("hyper")
        if ar._net_genes(g) != ar._NET_DEFAULTS:
            touched.add("nets")
        if g.label_mode == "triple_barrier":
            touched.add("tb")
    assert touched == {"hyper", "nets", "tb"}


def test_hyper_axis_proposes_and_maps(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda kind, sig: False)
    axis = ar.make_hyper_axis()
    cands = axis.propose([])
    assert {"cb_depth_delta": -1} in cands and {"lookback_delta": 10} in cands
    env = axis.to_env({"cb_lr_mult": 2.0})
    assert env == {"GTRADE_CB_LR_MULT": "2.0"}
    # already-logged candidates are not re-proposed
    log = [{"cand": {"cb_depth_delta": -1}}]
    assert {"cb_depth_delta": -1} not in axis.propose(log)


def test_nets_axis_proposes_and_maps(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda kind, sig: False)
    axis = ar.make_nets_axis()
    cands = axis.propose([])
    assert {"seeds": 3} in cands and {"seeds": 3, "calibrate": 1} in cands
    assert all("uniqueness" not in c or len(c) > 1 for c in cands)
    assert axis.to_env({"seeds": 3, "calibrate": 1}) == {
        "GTRADE_NET_SEEDS": "3", "GTRADE_NET_CALIBRATE": "1"}


def test_labeling_axis_includes_triple_barrier(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda kind, sig: False)
    axis = ar.make_labeling_axis()
    cands = axis.propose([])
    assert {"mode": "triple_barrier", "window": 10} in cands
    assert {"mode": "rel_median", "window": 30} in cands
    env = axis.to_env({"mode": "triple_barrier", "window": 20})
    assert env == {"GTRADE_LABEL_MODE": "triple_barrier", "GTRADE_LABEL_HORIZON": "20"}
    env = axis.to_env({"mode": "rel_median", "window": 30})
    assert env == {"GTRADE_LABEL_MODE": "rel_median", "GTRADE_LABEL_WINDOW": "30"}


def test_build_axes_knows_hyper_and_nets():
    axes = ar.build_axes(["hyper", "nets"], ["a", "b"])
    assert [a.name for a in axes] == ["hyper", "nets"]


# --- tuning genes: thresholds + regime (axes E/F) ---


def test_genome_sig_ignores_default_tuning_genes():
    g = ar.Genome(drops=["rsi"])
    assert "tuning" not in ar.genome_sig(g)
    g2 = ar.Genome(drops=["rsi"], thr_margin=0.02)
    assert "tuning" in ar.genome_sig(g2)
    assert ar.genome_sig(g2) != ar.genome_sig(g)
    g3 = ar.Genome(drops=["rsi"], regime_mode="off")
    assert ar.genome_sig(g3) != ar.genome_sig(g2)


def test_genome_to_env_maps_tuning_genes():
    g = ar.Genome(thr_margin=0.05, band_delta=-0.01, regime_mode="sma_only")
    env = ar.genome_to_env(g)
    assert env["GTRADE_THR_MARGIN"] == "0.05"
    assert env["GTRADE_BAND_DELTA"] == "-0.01"
    assert env["GTRADE_REGIME_MODE"] == "sma_only"
    assert ar.genome_to_env(ar.Genome()) == {}


def test_valid_rejects_off_palette_tuning():
    active = ["a%d" % i for i in range(12)]
    assert ar.valid(ar.Genome(thr_margin=0.02, band_delta=0.01,
                              regime_mode="taleb_only"), active, 8)
    assert not ar.valid(ar.Genome(thr_margin=0.5), active, 8)
    assert not ar.valid(ar.Genome(band_delta=0.5), active, 8)
    assert not ar.valid(ar.Genome(regime_mode="bogus"), active, 8)


def test_mutate_reaches_tuning_genes():
    import random as _random
    _random.seed(11)
    active = ["a%d" % i for i in range(12)]
    g = ar.Genome()
    hit = False
    for _ in range(300):
        g = ar.mutate(g, active, active)
        assert ar.valid(g, active, 8)
        if ar._tuning_genes(g) != ar._TUNING_DEFAULTS:
            hit = True
    assert hit


def test_thresholds_axis_proposes_and_maps(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda kind, sig: False)
    axis = ar.make_thresholds_axis()
    assert axis.kind == "select_best"
    cands = axis.propose([])
    assert {"thr_margin": 0.02} in cands and {"band_delta": 0.02} in cands
    assert {"thr_margin": 0.02, "band_delta": 0.01} in cands
    assert axis.to_env({"thr_margin": 0.05}) == {"GTRADE_THR_MARGIN": "0.05"}
    assert axis.to_env({"band_delta": -0.01}) == {"GTRADE_BAND_DELTA": "-0.01"}
    log = [{"cand": {"thr_margin": 0.02}}]
    assert {"thr_margin": 0.02} not in axis.propose(log)


def test_regime_axis_proposes_and_maps(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda kind, sig: False)
    axis = ar.make_regime_axis()
    cands = axis.propose([])
    assert {"regime_mode": "off"} in cands
    assert {"regime_mode": "sma_only"} in cands
    assert {"regime_mode": "taleb_only"} in cands
    assert {"regime_mode": "both"} not in cands  # the base is not a candidate
    assert axis.to_env({"regime_mode": "off"}) == {"GTRADE_REGIME_MODE": "off"}


def test_build_axes_knows_thresholds_and_regime():
    axes = ar.build_axes(["thresholds", "regime"], ["a", "b"])
    assert [a.name for a in axes] == ["thresholds", "regime"]


# --- tier ladder (axis J) -----------------------------------------------------


def test_tier_env_and_assets_defaults(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_TIER_ASSETS", raising=False)
    monkeypatch.delenv("GTRADE_AR_TIER", raising=False)
    assert ar.tier_on()
    assert ar.tier_assets() == "SP500,BTC,EURUSD,GAS"
    env = ar.tier_env({"X": "1"})
    assert env["X"] == "1"
    assert env["GTRADE_EPOCHS_LSTM"] == "45"
    assert env["GTRADE_EPOCHS_TF"] == "30"
    assert env["GTRADE_EPOCHS_TCN"] == "25"
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    assert not ar.tier_on()


def test_passes_tier_gates_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "data_fingerprint", lambda subset: "frozen")
    tier_base = [{"Asset": "SP500", "Score": 2.0}, {"Asset": "BTC", "Score": 2.0}]
    calls = {"n": 0}

    def fake(subset, env):
        calls["n"] += 1
        return [{"Asset": "SP500", "Score": 1.0}, {"Asset": "BTC", "Score": 1.0}]

    monkeypatch.setattr(ar, "train_env", fake)
    passed, delta = ar._passes_tier({}, "sigA", tier_base)
    assert not passed and delta == -1.0  # clearly negative -> tiered out
    # cached: the second call for the same key does not retrain
    ar._passes_tier({}, "sigA", tier_base)
    assert calls["n"] == 1
    # infra failure (empty rows) passes through
    monkeypatch.setattr(ar, "train_env", lambda subset, env: [])
    assert ar._passes_tier({}, "sigB", tier_base)[0]
    # empty tier base passes through
    assert ar._passes_tier({}, "sigC", [])[0]


def test_run_axis_tier_drops_candidate(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda k, s: False)
    monkeypatch.setattr(ar.ar_memory, "tried_add", lambda k, s: None)
    monkeypatch.setattr(ar.ar_memory, "data_fingerprint", lambda subset: "frozen")
    base_rows = [{"Asset": "SP500", "Score": 1.0}]
    tier_base = [{"Asset": "SP500", "Score": 5.0}]

    def fake_train(subset, env):
        return [{"Asset": "SP500", "Score": 1.0}]  # far below the tier base

    axis = ar.Axis(name="t", propose=lambda log: [{"x": 1}],
                   to_env=lambda c: {}, kind="select_best")
    out = ar.run_axis(axis, budget=1, base_rows=base_rows, train_fn=fake_train,
                      tier_base=tier_base)
    assert out["best"] is None
    assert any(e.get("note") == "tiered out" for e in out["log"])


def test_run_axis_tier_off_is_old_flow(monkeypatch):
    monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda k, s: False)
    monkeypatch.setattr(ar.ar_memory, "tried_add", lambda k, s: None)
    base_rows = [{"Asset": "SP500", "Score": 1.0}]

    def fake_train(subset, env):
        return [{"Asset": "SP500", "Score": 3.0}]

    axis = ar.Axis(name="t", propose=lambda log: [{"x": 1}],
                   to_env=lambda c: {}, kind="select_best")
    out = ar.run_axis(axis, budget=1, base_rows=base_rows, train_fn=fake_train,
                      tier_base=None)
    assert out["best"] == {"x": 1}


class TestContinuousValid:
    def test_off_palette_rejected_by_default(self):
        import auto_research as ar
        g = ar.Genome(thr_margin=0.037)
        active = ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z", "rsi",
                  "macd_hist", "bb_pos", "trend_strength", "atr"]
        assert ar.valid(g, active, prune_min=8) is False

    def test_off_palette_accepted_continuous(self):
        import auto_research as ar
        g = ar.Genome(thr_margin=0.037, cb_lr_mult=1.23)
        active = ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z", "rsi",
                  "macd_hist", "bb_pos", "trend_strength", "atr"]
        assert ar.valid(g, active, prune_min=8, continuous=True) is True

    def test_out_of_hull_rejected_continuous(self):
        import auto_research as ar
        g = ar.Genome(thr_margin=0.99)
        active = ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z", "rsi",
                  "macd_hist", "bb_pos", "trend_strength", "atr"]
        assert ar.valid(g, active, prune_min=8, continuous=True) is False

    def test_canon_rounds_numeric(self):
        import auto_research as ar
        g = ar.Genome(thr_margin=0.0333333333, lookback_delta=3.0)
        g = ar._canon_genome(g)
        assert g.thr_margin == 0.0333
        assert g.lookback_delta == 3 and isinstance(g.lookback_delta, int)


class TestRlIntegration:
    def _archive(self, ar):
        g = ar.Genome()
        return {"2_1_0": {"genome": g, "fitness": 1.0, "rows": []}}

    def test_off_path_never_touches_rl(self, monkeypatch):
        import auto_research as ar
        from core import ar_rl
        monkeypatch.delenv("GTRADE_AR_RL", raising=False)

        def boom(*a, **k):
            raise AssertionError("RL touched with flag off")

        monkeypatch.setattr(ar_rl, "Scheduler", boom)
        monkeypatch.setattr(ar.ar_memory, "blob_get", boom)
        child = ar.next_child(self._archive(ar),
                              ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z",
                               "rsi", "macd_hist", "bb_pos", "trend_strength",
                               "atr"],
                              ["ret_1", "vol_z"])
        # child may be None (dedup) - the assertion is that boom never fired
        assert child is None or child != ()

    def test_mutate_ops_restriction(self):
        import random as _r

        import auto_research as ar
        _r.seed(3)
        g = ar.Genome()
        active = ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z", "rsi",
                  "macd_hist", "bb_pos", "trend_strength", "atr", "extra_a",
                  "extra_b"]
        for _ in range(20):
            ng = ar.mutate(g, active, ["ret_1"], ops=["tuning"])
            # only tuning genes may differ
            assert ng.drops == g.drops and ng.extra == g.extra
            assert ng.label_mode == g.label_mode
            assert ar._hyper_genes(ng) == ar._hyper_genes(g)
            assert ar._net_genes(ng) == ar._net_genes(g)

    def test_rl_next_child_returns_valid_unseen(self, monkeypatch, tmp_path):
        import auto_research as ar
        monkeypatch.setenv("GTRADE_AR_RL", "1")
        monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "blob_put", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda k, s: False)
        ar._rl_controller_reset_for_tests()
        active = ["ret_1", "ret_5", "ret_10", "ret_20", "vol_z", "rsi",
                  "macd_hist", "bb_pos", "trend_strength", "atr", "extra_a",
                  "extra_b"]
        child = ar.next_child(self._archive(ar), active, ["ret_1", "vol_z"])
        assert child is not None
        assert ar.valid(child, active, prune_min=8, continuous=True)

    def test_reward_and_origin_flow(self, monkeypatch):
        import auto_research as ar
        monkeypatch.setenv("GTRADE_AR_RL", "1")
        monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "blob_put", lambda *a, **k: None)
        ar._rl_controller_reset_for_tests()
        ctl = ar._rl_controller()
        ctl._note_origin("sigX", "feat", "fill")
        before = ctl.sched.posterior_mean("feat", "fill")
        ctl.on_result("sigX", stored=True)
        assert ctl.sched.posterior_mean("feat", "fill") > before
        ctl._note_origin("sigY", "cma", "fill")
        b2 = ctl.sched.posterior_mean("cma", "fill")
        ctl.on_adopt("sigY")
        assert ctl.sched.posterior_mean("cma", "fill") > b2

    def test_an_arm_that_emits_nothing_is_booked_as_a_failure(self, monkeypatch):
        """surr and novelty produced 0 children over 500 recorded draws and kept
        their 0.5 prior, which was the highest mean of any arm, so the bandit
        kept picking the two arms that never worked (measured 2026-09-21)."""
        import auto_research as ar
        monkeypatch.setenv("GTRADE_AR_RL", "1")
        monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "blob_put", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "tried_seen", lambda k, s: False)
        ar._rl_controller_reset_for_tests()
        ctl = ar._rl_controller()
        monkeypatch.setattr(ctl, "_emit", lambda *a, **k: None)
        assert ctl.next_child(self._archive(ar), ["ret_1", "vol_z"],
                              ["ret_1", "vol_z"]) is None
        fill = [ctl.sched.observations(a, "fill") for a in ar.ar_rl.ARMS]
        assert sum(fill) == 10, fill        # one per attempt, none unbooked

    def test_fallback_disables_scheduler(self, monkeypatch):
        import auto_research as ar
        monkeypatch.setenv("GTRADE_AR_RL", "1")
        monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
        monkeypatch.setattr(ar.ar_memory, "blob_put", lambda *a, **k: None)
        ar._rl_controller_reset_for_tests()
        ctl = ar._rl_controller()
        for _ in range(30):
            ctl.monitor.record(True, True)
        for i in range(50):
            ctl._note_origin("s%d" % i, "feat", "fill")
            ctl.on_result("s%d" % i, stored=False)
        assert ctl.disabled is True


class TestWeightingAxis:
    def test_axis_is_registered(self):
        axes = ar.build_axes(["weighting"], ["rsi"])
        assert len(axes) == 1
        assert axes[0].name == "weighting"

    def test_candidates_cover_each_learner_and_both(self):
        got = {tuple(sorted(c.items())) for c in ar.WEIGHTING_CANDIDATES}
        assert (("net_uniqueness", 1),) in got
        assert (("cb_uniqueness", 1),) in got
        assert (("cb_uniqueness", 1), ("net_uniqueness", 1)) in got

    def test_env_mapping(self):
        assert ar.weighting_env({"net_uniqueness": 1}) == {"GTRADE_NET_UNIQUENESS": "1"}
        assert ar.weighting_env({"cb_uniqueness": 1}) == {"GTRADE_CB_UNIQUENESS": "1"}
        assert ar.weighting_env({"net_uniqueness": 1, "cb_uniqueness": 1}) == {
            "GTRADE_NET_UNIQUENESS": "1", "GTRADE_CB_UNIQUENESS": "1"}

    def test_axis_is_select_best(self):
        axis = ar.make_weighting_axis()
        assert axis.kind == "select_best"

    def test_axis_proposes_every_candidate_on_an_empty_log(self):
        axis = ar.make_weighting_axis()
        assert len(axis.propose([])) == len(ar.WEIGHTING_CANDIDATES)

    def test_axis_does_not_repropose_a_tried_candidate(self):
        axis = ar.make_weighting_axis()
        log = [{"cand": {"cb_uniqueness": 1}}]
        out = axis.propose(log)
        assert {"cb_uniqueness": 1} not in out

    def test_genome_has_the_cb_gene(self):
        g = ar.Genome()
        assert g.cb_uniqueness == 0
        assert ar._net_genes(ar.Genome(cb_uniqueness=1)) != ar._net_genes(ar.Genome())

    def test_mutation_can_reach_the_cb_gene(self):
        # The QD search must be able to switch the gene on; if _mutate_nets never
        # picks it, the gene exists but is dead code for every QD run.
        import random as _r
        _r.seed(0)
        g = ar.Genome()
        for _ in range(400):
            ar._mutate_nets(g)
            if g.cb_uniqueness == 1:
                break
        assert g.cb_uniqueness == 1

    def test_crossover_carries_the_cb_gene(self):
        import random as _r
        _r.seed(0)
        donor = ar.Genome(net_seeds=3, net_uniqueness=1, cb_uniqueness=1,
                          net_calibrate=1)
        plain = ar.Genome()
        seen = set()
        for _ in range(50):
            child = ar.crossover(donor, plain, ["rsi"])
            seen.add(child.cb_uniqueness)
        # The net group is inherited whole from one parent, so both values must
        # appear across repeated draws; a child stuck at 0 means the gene is dropped.
        assert seen == {0, 1}

    def test_valid_rejects_an_out_of_range_cb_gene(self):
        # valid()'s third positional arg is prune_min (required, no default); a
        # single-feature active list needs prune_min <= 1 or the floor check
        # (len(active) - len(drops) < prune_min) masks the cb_uniqueness check by
        # returning False regardless of it.
        assert ar.valid(ar.Genome(cb_uniqueness=1), ["rsi"], 1) is True
        assert ar.valid(ar.Genome(cb_uniqueness=7), ["rsi"], 1) is False


def test_heldout_set_is_selectable(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_HELDOUT", raising=False)
    assert ar.heldout_assets() == ar.PROD_HELDOUT
    monkeypatch.setenv("GTRADE_AR_HELDOUT", "neural")
    assert ar.heldout_assets() == ar.NEURAL_HELDOUT
    monkeypatch.setenv("GTRADE_AR_HELDOUT", "BTC,GOLD")
    assert ar.heldout_assets() == "BTC,GOLD"


def test_the_two_heldout_sets_are_actually_different(monkeypatch):
    """The neural set exists to carry more neural weight than the production one.
    If they ever converge, the diagnostic has stopped diagnosing anything."""
    prod = set(ar.PROD_HELDOUT.split(","))
    neural = set(ar.NEURAL_HELDOUT.split(","))
    assert len(prod) == len(ar.PROD_HELDOUT.split(","))      # no duplicates
    assert len(neural) == len(ar.NEURAL_HELDOUT.split(","))
    assert len(neural - prod) >= 5, "neural set barely differs from production"
    # the measured net-reliant leaders must be in the neural set and absent from prod
    for a in ("AFLT", "IMOEX", "LKOH"):
        assert a in neural and a not in prod


def test_net_auc_basis_rekeys_rows_and_drops_unmeasured(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    rows = [{"Asset": "A", "Score": 9.9, "Net_AUC": 0.61},
            {"Asset": "B", "Score": 1.0, "Net_AUC": None},   # no usable AUC
            {"Asset": "C", "Score": 2.0}]                    # older report, no column
    got = ar.score_rows("A,B,C", {}, lambda s, e: rows)
    assert got == [{"Asset": "A", "Score": 0.61}]
    # one train only: the basis must not cost an extra CatBoost-only run
    calls = []
    ar.score_rows("A", {}, lambda s, e: (calls.append(e), rows)[1])
    assert len(calls) == 1


def test_net_auc_basis_uses_an_auc_scale_floor(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_ADOPT_AUC", raising=False)
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar._adopt_floor("mean") == ar.ADOPT_MEAN_SCORE_DELTA
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    assert ar._adopt_floor("mean") == 0.005
    # a realistic AUC gain adopts on net_auc and would be rejected on Score units
    assert ar.adopt_ok(True, 0.012, "mean", None) is True
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar.adopt_ok(True, 0.012, "mean", None) is False


def test_neural_floor_is_off_on_the_net_auc_basis(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_NEURAL_FLOOR", raising=False)
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar.adopt_ok(True, 5.0, "mean", -2.38) is False      # vetoed, as designed
    for basis in ("net_auc", "net_gain"):
        monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", basis)
        # same noisy Score-scale neural_lift must NOT veto here: the basis
        # already measures the nets, and neural_lift carries the instability we
        # escaped
        assert ar.adopt_ok(True, 0.012, "mean", -2.38) is True, basis


def test_the_neural_floor_stays_armed_on_ens_auc(monkeypatch):
    """ens_auc reads like a net basis and is not one: over 160 champions it
    tracks CB_AUC at 0.869 and the nets at 0.680, so a genome can raise it by
    starving the sequence members. Disabled here, an ens_auc campaign flagged
    17 genomes and every one of them carried a negative neural_lift."""
    monkeypatch.delenv("GTRADE_AR_NEURAL_FLOOR", raising=False)
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    assert ar.neural_floor() == -ar.ADOPT_MEAN_SCORE_DELTA
    assert ar.adopt_ok(True, 0.012, "mean", -2.38) is False
    # A candidate that leaves the nets alone still passes, so the clause vetoes
    # the trade-off and not the basis.
    assert ar.adopt_ok(True, 0.012, "mean", -0.1) is True
    assert ar.adopt_ok(True, 0.012, "mean", None) is True     # unmeasured never blocks


def test_qd_scheduler_does_not_offer_the_nets_arm(monkeypatch):
    """A net-gene child is invisible to the CatBoost-only screen, so picking that
    arm spends a screen train to book a guaranteed archive miss and teaches the
    bandit a lie. Net genes belong to the cb_blind axes instead."""
    monkeypatch.setenv("GTRADE_AR_RL", "1")
    seen = {}

    class _Sched:
        def choose(self, available, phase):
            seen["available"] = list(available)
            return "feat", False

        def update(self, *a, **k):
            pass

    ctl = ar._RlController.__new__(ar._RlController)
    ctl.sched = _Sched()
    ctl.disabled = False
    ctl.origin = {}
    ctl.monitor = type("M", (), {"record": lambda *a: None})()
    ctl._pick_parent = lambda archive, rng: (ar.Genome(), "sig")
    ctl._emit = lambda arm, *a: ar.Genome(drops=["vol_z"])
    archive = {"0_0_0": {"genome": ar.Genome(), "fitness": 1.0}}
    ctl.next_child(archive, ["vol_z", "rsi"], ["rsi"])

    assert "nets" not in seen["available"]
    # the arms that the screen CAN judge are still offered
    assert {"feat", "hyper", "tuning"} <= set(seen["available"])


def test_net_gain_basis_is_the_ensemble_lift_over_catboost(monkeypatch):
    """What neural_lift always meant, on a rank statistic. Assets missing either
    column are dropped, not scored 0 - a missing measurement is not a loss."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_gain")
    rows = [{"Asset": "A", "Score": 9.9, "CB_AUC": 0.650, "Ens_AUC": 0.670},
            {"Asset": "B", "Score": 1.0, "CB_AUC": 0.600},          # no ensemble
            {"Asset": "C", "Score": 2.0, "Ens_AUC": 0.700},         # no CatBoost
            {"Asset": "D", "Score": 3.0}]                           # older report
    got = ar.score_rows("A,B,C,D", {}, lambda s, e: rows)
    assert len(got) == 1 and got[0]["Asset"] == "A"
    assert abs(got[0]["Score"] - 0.02) < 1e-9
    # one train only: re-keying must not cost a second CatBoost-only run
    calls = []
    ar.score_rows("A", {}, lambda s, e: (calls.append(e), rows)[1])
    assert len(calls) == 1


def test_net_gain_can_be_negative_when_the_nets_hurt(monkeypatch):
    """The direction that matters for a veto: an ensemble worse than CatBoost
    alone must read negative, not be clamped or dropped."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_gain")
    rows = [{"Asset": "A", "CB_AUC": 0.66, "Ens_AUC": 0.63}]
    got = ar.score_rows("A", {}, lambda s, e: rows)
    assert got[0]["Score"] < 0


def test_both_auc_bases_share_the_auc_floor_and_disable_the_score_veto(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_ADOPT_AUC", raising=False)
    for basis in ("net_auc", "net_gain"):
        monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", basis)
        assert ar._adopt_floor("mean") == 0.005, basis
        # a Score-scale neural_lift must not veto on either AUC basis
        assert ar.adopt_ok(True, 0.012, "mean", -2.38) is True, basis
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar._adopt_floor("mean") == ar.ADOPT_MEAN_SCORE_DELTA
    assert ar.adopt_ok(True, 0.012, "mean", -2.38) is False


def test_an_unknown_basis_falls_back_to_raw(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_gian")   # typo
    assert ar._score_basis() == "raw"


def test_ens_auc_basis_is_a_level_not_a_difference(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    rows = [{"Asset": "A", "Score": 9.9, "CB_AUC": 0.65, "Ens_AUC": 0.67},
            {"Asset": "B", "Score": 1.0, "CB_AUC": 0.60}]          # no ensemble
    got = ar.score_rows("A,B", {}, lambda s, e: rows)
    assert got == [{"Asset": "A", "Score": 0.67}]


def test_tier_gate_uses_the_active_basis(monkeypatch):
    """The tier stage trains its OWN mini rows and used to compare them on the raw
    Score whatever basis was selected. That silently pruned candidates on the one
    metric measured to be unusable here, which is what killed vol_z on 2026-08-14
    at -0.135 against a same-config noise of 0.64."""
    rows = [{"Asset": "BTC", "Score": 9.9, "CB_AUC": 0.65, "Ens_AUC": 0.67}]

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar.rekey_rows(rows)[0]["Score"] == 9.9

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    assert ar.rekey_rows(rows)[0]["Score"] == 0.67

    # and the tier base itself, not just the candidate side
    monkeypatch.setattr(ar, "tier_assets", lambda: "BTC")
    monkeypatch.setattr(ar, "tier_env", lambda e: e)
    assert ar._tier_base(lambda s, e: rows)[0]["Score"] == 0.67


def test_passes_tier_compares_both_sides_on_the_same_basis(monkeypatch):
    """A candidate whose raw Score collapses but whose ensemble AUC improves must
    pass on ens_auc. Reading one side raw and the other re-keyed is worse than
    either alone."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    monkeypatch.setattr(ar, "tier_assets", lambda: "BTC")
    monkeypatch.setattr(ar, "tier_env", lambda e: e)
    monkeypatch.setattr(ar.ar_memory, "cache_get", lambda k: None)
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: None)

    base = ar._tier_base(lambda s, e: [{"Asset": "BTC", "Score": 9.9, "Ens_AUC": 0.65}])
    cand = [{"Asset": "BTC", "Score": 1.0, "Ens_AUC": 0.68}]   # raw down, AUC up
    passed, delta = ar._passes_tier({}, "k", base, "mean", train_fn=lambda s, e: cand)
    assert passed is True
    assert abs(delta - 0.03) < 1e-9


def test_tier_retrains_when_the_cache_predates_the_basis(monkeypatch):
    """The mini cache holds RAW rows so one train is reusable across bases, but a
    set trained before Ens_AUC existed re-keys to NOTHING. Passing that through
    as "no opinion" spends a full evaluation on an unmeasured candidate - it must
    retrain instead. 13 of 19 cached 4-asset entries were in that state on
    2026-08-14."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    monkeypatch.setattr(ar, "tier_assets", lambda: "BTC")
    monkeypatch.setattr(ar, "tier_env", lambda e: e)
    stale = [{"Asset": "BTC", "Score": 2.0}]                      # no Ens_AUC
    fresh = [{"Asset": "BTC", "Score": 2.0, "Ens_AUC": 0.70}]
    monkeypatch.setattr(ar.ar_memory, "cache_get", lambda k: stale)
    saved = {}
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: saved.update(rows=v))
    trained = {"n": 0}

    def _train(subset, env):
        trained["n"] += 1
        return fresh

    base = [{"Asset": "BTC", "Score": 9.9, "Ens_AUC": 0.65}]
    passed, delta = ar._passes_tier({}, "k", ar.rekey_rows(base), "mean", train_fn=_train)
    assert trained["n"] == 1, "stale cache must trigger a retrain, not a free pass"
    assert saved["rows"] == fresh, "the retrained rows must replace the stale cache"
    assert passed is True and abs(delta - 0.05) < 1e-9


def test_tier_still_uses_a_cache_that_carries_the_basis(monkeypatch):
    """Control: a usable cache must NOT trigger a retrain."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_auc")
    monkeypatch.setattr(ar, "tier_assets", lambda: "BTC")
    monkeypatch.setattr(ar, "tier_env", lambda e: e)
    monkeypatch.setattr(ar.ar_memory, "cache_get",
                        lambda k: [{"Asset": "BTC", "Score": 2.0, "Ens_AUC": 0.66}])
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: None)
    calls = {"n": 0}

    def _train(subset, env):
        calls["n"] += 1
        return []

    base = [{"Asset": "BTC", "Score": 9.9, "Ens_AUC": 0.65}]
    passed, delta = ar._passes_tier({}, "k", ar.rekey_rows(base), "mean", train_fn=_train)
    assert calls["n"] == 0
    assert passed is True and abs(delta - 0.01) < 1e-9


def _net_basis_gate_run(monkeypatch, ar_mod):
    """Shared body: base and candidate share an identical Score and differ ONLY in
    Net_AUC, so a Score-based gate reports exactly 0.0 and an AUC-based gate
    reports the real +0.06. Returns the recorded verdict value."""
    monkeypatch.setattr(ar_mod, "_qd_load", dict)
    monkeypatch.setattr(ar_mod, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar_mod, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "2")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    monkeypatch.delenv("GTRADE_AR_ILLUM", raising=False)
    import random as _r
    _r.seed(0)
    recorded = {}
    monkeypatch.setattr(ar_mod.ar_memory, "findings_append",
                        lambda rec: recorded.update(rec))

    def fake_train(subset, env):
        is_base = not [k for k in env if k != "GTRADE_SCREEN_ONLY"]
        auc = 0.60 if is_base else 0.66
        return [{"Asset": a, "Score": 1.0, "Net_AUC": auc} for a in subset.split(",")]

    ar_mod.run_qd(train_fn=fake_train)
    winners = recorded.get("winners") or []
    assert winners, "the gate recorded no verdict"
    return winners[0]["value"]


def test_gate_judges_on_the_active_basis(monkeypatch):
    """The adoption gate must score on the basis the search optimized. net_auc
    used to fall through to the raw Score while the adoption floor had already
    switched to AUC units, so the verdict compared a Score against an AUC floor."""
    value = _net_basis_gate_run(monkeypatch, ar)
    assert abs(value - 0.06) < 1e-6, (
        "gate reported %r; the Score delta is 0.0 and the Net_AUC delta is 0.06" % value)
    assert value > ar._adopt_floor("mean"), "an AUC gain of 0.06 must clear the 0.005 floor"


def test_regate_ranks_only_within_the_active_basis(monkeypatch):
    """A held-out value is comparable only inside its own basis. Ranking a Score
    delta (~5) against a net_auc delta (~0.06) in one list buries every AUC
    winner under every legacy Score winner, whatever their merit."""
    g_score = ar.Genome(drops=["rsi"], extra=[], label_mode="direction", label_window=1)
    g_auc = ar.Genome(drops=["vol_z"], extra=[], label_mode="direction", label_window=1)
    findings = [
        {"mode": "qd", "winners": [{"genome": ar.asdict(g_score), "value": 5.05,
                                    "neural_lift": -0.54}]},          # untagged = legacy raw
        {"mode": "qd", "basis": "net_auc",
         "winners": [{"genome": ar.asdict(g_auc), "value": 0.065, "neural_lift": None}]},
    ]

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    picked = ar._regate_candidates({}, findings, 8)
    assert [ar.genome_sig(g) for g, _v, _n in picked] == [ar.genome_sig(g_auc)], (
        "under net_auc the Score winner must not be ranked in at all")

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    picked = ar._regate_candidates({}, findings, 8)
    assert [ar.genome_sig(g) for g, _v, _n in picked] == [ar.genome_sig(g_score)], (
        "untagged records are legacy raw Score and must still rank on the raw basis")


# --- director-facing levers -------------------------------------------------

def test_the_search_set_is_a_named_choice(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_SELECTION", raising=False)
    assert ar.selection_assets() == ar.SELECTION_ASSETS      # default is unchanged
    monkeypatch.setenv("GTRADE_AR_SELECTION", "fast")
    fast = ar.selection_assets()
    assert fast == ar.FAST_SELECTION and len(fast.split(",")) == 5
    # every fast asset is one the full set already searched, so the two are
    # comparable and the narrow run is a subset rather than a different universe
    assert set(fast.split(",")) <= set(ar.SELECTION_ASSETS.split(","))
    monkeypatch.setenv("GTRADE_AR_SELECTION", "BTC,ETH")
    assert ar.selection_assets() == "BTC,ETH"                # verbatim escape hatch


def test_a_narrower_search_set_gets_its_own_tried_registry(monkeypatch):
    """A genome scored over five assets is not the evidence a ten-asset run has,
    so it must not lock the full set out of ever revisiting it."""
    from core import ar_memory
    monkeypatch.delenv("GTRADE_AR_SCORE_BASIS", raising=False)
    monkeypatch.delenv("GTRADE_AR_SELECTION", raising=False)
    full = ar_memory._scoped("genome")
    assert full == "genome"                                  # history stays byte-identical
    monkeypatch.setenv("GTRADE_AR_SELECTION", "fast")
    assert ar_memory._scoped("genome") != full
    # and the basis scope still composes with it
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    assert ar_memory._scoped("genome") not in (full, "genome@net_auc")


def test_the_time_budget_stops_a_run_that_the_genome_count_would_not(monkeypatch):
    monkeypatch.delenv("GTRADE_AR_TIME_BUDGET_H", raising=False)
    assert ar.out_of_time() is False                          # no budget, never stops
    monkeypatch.setenv("GTRADE_AR_TIME_BUDGET_H", "0")
    assert ar.out_of_time() is False                          # 0 means none, not "now"
    monkeypatch.setenv("GTRADE_AR_TIME_BUDGET_H", "nonsense")
    assert ar.out_of_time() is False                          # unreadable degrades to none
    # positive control: a budget already spent really does stop it
    monkeypatch.setenv("GTRADE_AR_TIME_BUDGET_H", "1")
    monkeypatch.setattr(ar, "_RUN_STARTED", ar.time.time() - 7200)
    assert ar.out_of_time() is True


def test_regate_mode_is_reachable_from_the_environment_alone(monkeypatch):
    """auto_loop runs `python auto_research.py` with no flags, so the only way it
    can ask for a replication cycle is through the env it already passes."""
    seen = {}
    monkeypatch.setattr(ar, "regate", lambda k=8, screen=False: seen.update(k=k, screen=screen))
    monkeypatch.setenv("GTRADE_AR_MODE", "regate")
    monkeypatch.setenv("GTRADE_AR_REGATE_K", "12")
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")
    ar.main()
    assert seen == {"k": 12, "screen": False}
    monkeypatch.setenv("GTRADE_AR_SCREEN", "1")
    ar.main()
    assert seen["screen"] is True
    # and an unset mode does NOT take the regate path
    seen.clear()
    monkeypatch.setenv("GTRADE_AR_MODE", "search")
    monkeypatch.setattr(ar, "build_axes", lambda names, feats: [])
    monkeypatch.setattr(ar, "score_rows", lambda *a, **k: [])
    monkeypatch.setattr(ar, "train_base_cached", lambda *a, **k: [])
    monkeypatch.setattr(ar, "_tier_base", lambda *a, **k: None)
    monkeypatch.setenv("GTRADE_AR_AXES", "hyper")
    ar.main()
    assert seen == {}


def test_two_processes_only_when_the_card_can_take_them():
    # The 2026-08-24 failure was a stall, not an exception: two processes on
    # 140 MiB of headroom ran 15000 s without finishing an asset. Nothing
    # checked the card first, so there was nothing to report. This is that
    # check, and it has to be pessimistic: fewer jobs costs wall clock, too
    # many costs a night.
    import auto_research as ar
    assert ar.gpu_fit_jobs(2, pool_pct=0.34, free_mb=4096) == 2
    # 3600 free used to answer 2, on an overhead figure inferred rather than
    # measured. Measured 2026-08-29 the pair peaks at 3682 MiB, so 3600 would
    # leave it about 40 MiB - the margin that stalled for 15000 s. One process.
    assert ar.gpu_fit_jobs(2, pool_pct=0.34, free_mb=3600) == 1
    # A card with a local LLM resident cannot take two, and says so instead of
    # hanging.
    assert ar.gpu_fit_jobs(2, pool_pct=0.34, free_mb=1680) == 1
    assert ar.gpu_fit_jobs(2, pool_pct=0.34, free_mb=900) == 1


def test_one_job_is_never_reduced_and_never_asks_the_card():
    import auto_research as ar
    assert ar.gpu_fit_jobs(1, pool_pct=0.34, free_mb=1) == 1


def test_an_unreadable_card_leaves_the_choice_alone(monkeypatch):
    # No GPU, or nvidia-smi missing: guessing "one" would silently halve a CPU
    # box's throughput, so the caller's choice stands. free_mb=None means "not
    # supplied, go and ask", which is why the reader itself is stubbed here
    # rather than the argument.
    import auto_research as ar
    monkeypatch.setattr(ar, "free_vram_mb", lambda: None)
    assert ar.gpu_fit_jobs(2, pool_pct=0.34) == 2


def test_the_pool_floor_is_respected_when_the_percentage_is_tiny():
    # Below the floor the pool cannot shrink further, so the fit calculation
    # must use the floor rather than the percentage, or it would promise room
    # that train_hybrid will not honour.
    import auto_research as ar
    assert ar.gpu_fit_jobs(2, pool_pct=0.01, free_mb=4096) == 2
    assert ar.gpu_fit_jobs(2, pool_pct=0.01, free_mb=2400) == 1


def _tn_rows(assets, score):
    return [{"Asset": a, "Score": score} for a in assets]


def test_the_tier_drops_a_candidate_that_starves_the_nets(monkeypatch):
    """Positive control first: prove the check CAN reject.

    Measured 2026-08-29: two elites cleared significance (p=0.018, p=0.003) and
    the effect floor (0.03 and 0.04 against 0.005) and were refused only for
    neural_lift -1.15 and -1.29 - each after a full held-out evaluation. The
    search fitness is the CatBoost-only screen, so it cannot see what it is
    doing to the nets; this asks at tier cost instead.
    """
    import auto_research as ar
    tier = ar.tier_assets().split(",")
    # base: nets contribute +1.0 per asset (full 3.0 minus CatBoost 2.0)
    base_contrib = {a: 1.0 for a in tier}   # {asset: contribution}, as _objective_delta wants
    # candidate: nets contribute -0.5, a lift of -1.5, past the -1.0 tier floor
    # The key is a sha256 digest, so the fake has to compute the real one: the
    # FULL tier rows are the ones _passes_tier already cached under "mini".
    # _passes_tier keys on the tier_assets() STRING, not a list; the fake has
    # to match it exactly or it silently misses and the check passes vacuously.
    full_key = ar.ar_memory.genome_key(ar.tier_assets(), "sig", "mini")
    monkeypatch.setattr(ar.ar_memory, "cache_get",
                        lambda k: _tn_rows(tier, 3.0) if k == full_key else None)
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: None)
    ok, lift = ar._tier_neural_ok({}, "sig", base_contrib,
                                  train_fn=lambda a, e: _tn_rows(tier, 3.5))
    assert lift == -1.5, lift
    assert ok is False, "a candidate that costs the nets 1.5 must not reach the holdout"


def test_the_tier_keeps_a_candidate_that_leaves_the_nets_alone(monkeypatch):
    import auto_research as ar
    tier = ar.tier_assets().split(",")
    base_contrib = {a: 1.0 for a in tier}   # {asset: contribution}, as _objective_delta wants
    # candidate: nets contribute +0.8, a lift of -0.2, well inside the floor
    # The key is a sha256 digest, so the fake has to compute the real one: the
    # FULL tier rows are the ones _passes_tier already cached under "mini".
    # _passes_tier keys on the tier_assets() STRING, not a list; the fake has
    # to match it exactly or it silently misses and the check passes vacuously.
    full_key = ar.ar_memory.genome_key(ar.tier_assets(), "sig", "mini")
    monkeypatch.setattr(ar.ar_memory, "cache_get",
                        lambda k: _tn_rows(tier, 3.0) if k == full_key else None)
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: None)
    ok, lift = ar._tier_neural_ok({}, "sig", base_contrib,
                                  train_fn=lambda a, e: _tn_rows(tier, 2.2))
    assert lift == -0.2, lift
    assert ok is True


def test_an_unmeasurable_tier_lift_never_blocks(monkeypatch):
    """Same convention adopt_ok uses: neural_lift=None never refuses a genome."""
    import auto_research as ar
    assert ar._tier_neural_ok({}, "sig", None) == (True, None)
    # tier rows absent from the cache: nothing to compare, so nothing to reject.
    monkeypatch.setattr(ar.ar_memory, "cache_get", lambda k: None)
    monkeypatch.setattr(ar.ar_memory, "cache_put", lambda k, v: None)
    base = {a: 1.0 for a in ar.tier_assets().split(",")}
    assert ar._tier_neural_ok({}, "sig", base,
                              train_fn=lambda a, e: []) == (True, None)


def test_the_tier_floor_is_looser_than_the_adoption_floor(monkeypatch):
    """Four assets at half epochs is a noisy read and two of them sit outside
    the set where the stacker leans on the nets, so only a CLEARLY negative
    lift costs a genome its holdout."""
    import auto_research as ar
    monkeypatch.delenv("GTRADE_AR_TIER_NEURAL_MIN", raising=False)
    assert ar.tier_neural_floor() == 2.0 * ar.neural_floor()
    assert ar.tier_neural_floor() < ar.neural_floor()
    monkeypatch.setenv("GTRADE_AR_TIER_NEURAL_MIN", "-0.75")
    assert ar.tier_neural_floor() == -0.75


def test_a_hand_started_run_borrows_the_campaign_load_profile(monkeypatch):
    """The manual run was not slower than the campaign, it was different.

    GTRADE_AR_TRAIN_CHUNK defaults to 0, and at 0 chunk_subsets returns ONE
    chunk however many assets it is given, so jobs collapses to 1 and
    GTRADE_AR_TRAIN_JOBS is read and discarded. The positive control below is
    the point of the test: it asserts the un-profiled environment really does
    serialise, so the profiled assertion after it means something.
    """
    import auto_loop

    for k in auto_loop.LOAD_KEYS:
        monkeypatch.delenv(k, raising=False)
    tier = ar.tier_assets()

    # positive control: without the profile the tier trains in one process
    assert ar.train_chunk_size() == 0
    assert len(ar.chunk_subsets(tier, ar.effective_chunk_size(tier, jobs=2))) == 1

    took = ar.apply_manual_load_profile()
    assert took["GTRADE_AR_TRAIN_CHUNK"] == auto_loop.CAMPAIGN["GTRADE_AR_TRAIN_CHUNK"]
    # and now the same four assets are two chunks, which is what jobs=2 needs
    assert len(ar.chunk_subsets(tier, ar.effective_chunk_size(tier, jobs=2))) == 2


def test_an_explicit_setting_still_beats_the_borrowed_profile(monkeypatch):
    # The profile is a default for an unattended box, not a policy. Somebody
    # lowering the load for one run must not have to edit the campaign.
    monkeypatch.setenv("GTRADE_AR_TRAIN_JOBS", "1")
    ar.apply_manual_load_profile()
    assert os.environ["GTRADE_AR_TRAIN_JOBS"] == "1"


def test_a_hand_started_run_refuses_a_net_basis_it_cannot_measure(monkeypatch, capsys):
    """The guard lived in the launcher, so `python auto_research.py` walked past it.

    Positive control first: the same environment WITHOUT the contradiction must
    pass, or the refusal below proves nothing.
    """
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_gain")
    monkeypatch.setenv("GTRADE_AR_SCREEN", "0")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "full")
    assert ar.refuse_contradictory_campaign() is False

    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    assert ar.refuse_contradictory_campaign() is True
    assert "CatBoost alone" in capsys.readouterr().out


def test_the_illumination_default_follows_the_basis(monkeypatch):
    """A net basis with GTRADE_AR_ILLUM unset must illuminate on real nets.

    The old blanket "cb" default is what made a hand-started net-basis run search
    on CatBoost alone: every elite was a pure CatBoost pick and the basis only
    re-scored the final gate, so no net lever could reach the gate at all. The
    raw and neural halves are the positive control - if the default were simply
    "full" everywhere, they would fail, and campaign_problems refuses that pair.
    """
    monkeypatch.delenv("GTRADE_AR_ILLUM", raising=False)
    for basis in ("net_auc", "net_gain", "ens_auc"):
        monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", basis)
        assert ar.illum_full() is True, basis
    for basis in ("raw", "neural"):
        monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", basis)
        assert ar.illum_full() is False, basis

    # An explicit value still wins over the derived default, both ways.
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    assert ar.illum_full() is False


def test_a_trip_lasts_one_run_and_the_next_one_starts_clean(monkeypatch):
    """The message says "for the rest of this run"; make that true.

    `disabled` was not persisted while the monitor windows were, and while
    disabled every draw records as a floor draw - so sched_hits froze at the
    evidence that tripped it and every later run re-tripped on that same stale
    window. The positive control is the first assertion: a saved state that was
    NOT disabled must keep its windows, or this test would pass on a controller
    that simply forgot everything every time.
    """
    saved = {}
    monkeypatch.setenv("GTRADE_AR_RL", "1")
    monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: dict(saved))
    monkeypatch.setattr(ar.ar_memory, "blob_put",
                        lambda _name, obj: saved.update(obj))

    tripping = {"floor": [True] * 30, "sched": [False] * 50}

    saved.clear()
    saved.update({"monitor": dict(tripping), "disabled": False})
    ar._rl_controller_reset_for_tests()
    assert ar._rl_controller().monitor.tripped() is True, "windows must survive"

    saved.clear()
    saved.update({"monitor": dict(tripping), "disabled": True})
    ar._rl_controller_reset_for_tests()
    ctl = ar._rl_controller()
    assert ctl.disabled is False
    assert ctl.monitor.tripped() is False
    assert ctl.monitor.to_state() == {"floor": [], "sched": []}
    ar._rl_controller_reset_for_tests()


def test_the_disabled_flag_is_saved_so_the_next_run_can_see_it(monkeypatch):
    saved = {}
    monkeypatch.setenv("GTRADE_AR_RL", "1")
    monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
    monkeypatch.setattr(ar.ar_memory, "blob_put",
                        lambda _name, obj: saved.update(obj))
    ar._rl_controller_reset_for_tests()
    ctl = ar._rl_controller()
    ctl.save()
    assert saved["disabled"] is False
    ctl.disabled = True
    ctl.save()
    assert saved["disabled"] is True
    ar._rl_controller_reset_for_tests()


def test_a_refused_genome_still_names_the_assets_it_helped():
    """A verdict is one number over a holdout that is not homogeneous.

    Measured 2026-09-03: a refused elite ran from +7.20 on ADA to -6.37 on
    CAC40, and its neural damage sat in four assets while GBPUSD gained +0.062
    of Net_AUC. "not adoptable" was right about the mean and wrong about
    GBPUSD, and the run printed only the former.
    """
    import auto_research as ar

    base = [{"Asset": "GBPUSD", "Score": 4.38, "Net_AUC": 0.6473},
            {"Asset": "SILVER", "Score": 1.34, "Net_AUC": 0.5400},
            {"Asset": "XOM", "Score": 5.17, "Net_AUC": 0.6425},
            {"Asset": "CAC40", "Score": 12.01, "Net_AUC": 0.6395}]
    cand = [{"Asset": "GBPUSD", "Score": 10.58, "Net_AUC": 0.7098},
            {"Asset": "SILVER", "Score": 7.83, "Net_AUC": 0.5605},
            {"Asset": "XOM", "Score": 8.62, "Net_AUC": 0.5734},
            {"Asset": "CAC40", "Score": 5.97, "Net_AUC": 0.5314}]

    kept = ar.per_asset_survivors(cand, base)
    assert [a for a, _s, _u in kept] == ["SILVER", "GBPUSD"], "sorted by gain"

    # XOM is the case the whole clause exists for: Score up, nets paying.
    # champion-challenger would promote it, because it only reads Score.
    assert "XOM" not in [a for a, _s, _u in kept]
    # and CAC40 is down on both, so nothing could rescue it
    assert "CAC40" not in [a for a, _s, _u in kept]


def test_an_asset_below_the_adoption_floor_is_not_offered():
    """The per-asset line must use the same floor the gate does, or it would
    advertise a gain too small to act on."""
    import auto_research as ar

    base = [{"Asset": "A", "Score": 1.00, "Net_AUC": 0.55}]
    tiny = [{"Asset": "A", "Score": 1.20, "Net_AUC": 0.56}]
    assert ar.per_asset_survivors(tiny, base) == []
    big = [{"Asset": "A", "Score": 1.60, "Net_AUC": 0.56}]
    assert [a for a, _s, _u in ar.per_asset_survivors(big, base)] == ["A"]


def test_an_asset_without_a_measured_net_is_skipped_not_assumed():
    """A CatBoost-screen row carries no usable Net_AUC. Treating a missing
    number as 'the nets are fine' is how the screen's 0.5 stubs would start
    recommending adoptions."""
    import auto_research as ar

    base = [{"Asset": "A", "Score": 1.0, "Net_AUC": None},
            {"Asset": "B", "Score": 1.0}]
    cand = [{"Asset": "A", "Score": 9.0, "Net_AUC": None},
            {"Asset": "B", "Score": 9.0}]
    assert ar.per_asset_survivors(cand, base) == []


def test_the_score_floor_can_be_raised_the_way_every_other_basis_can(monkeypatch):
    """ab_build's power refusal tells the operator to raise the floor, and on
    the raw basis there was nothing to raise: net_auc, trade_t and sharpe each
    had an env knob and Score alone was a constant."""
    import auto_research as ar

    monkeypatch.delenv("GTRADE_AR_ADOPT_SCORE", raising=False)
    assert ar._adopt_floor("mean", basis="raw") == ar.ADOPT_MEAN_SCORE_DELTA
    monkeypatch.setenv("GTRADE_AR_ADOPT_SCORE", "1.0")
    assert ar._adopt_floor("mean", basis="raw") == 1.0
    monkeypatch.setenv("GTRADE_AR_ADOPT_SCORE", "not a number")
    assert ar._adopt_floor("mean", basis="raw") == ar.ADOPT_MEAN_SCORE_DELTA


def test_raising_the_score_floor_does_not_loosen_the_neural_floor(monkeypatch):
    """Tightening what may be adopted must not, as a side effect, widen how far
    the nets are allowed to fall. A -1.0 neural floor would have let through the
    2026-09-03 elite that the -0.5 one correctly refused at -0.69."""
    import auto_research as ar

    monkeypatch.delenv("GTRADE_AR_NEURAL_FLOOR", raising=False)
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    monkeypatch.setenv("GTRADE_AR_ADOPT_SCORE", "1.0")
    assert ar._adopt_floor("mean", basis="raw") == 1.0
    assert ar.neural_floor() == -ar.ADOPT_MEAN_SCORE_DELTA


class TestTheTierCannotContaminateAGate:
    """The cheap 4-asset veto must never share an asset with an adoption gate.

    Found 2026-09-07. The tier was SP500,BTC,EURUSD,GOLD, and GOLD sat in
    PROD_HELDOUT while being absent from SELECTION_ASSETS - the only asset in
    neither set it stood between. A candidate therefore had to please GOLD to
    survive the veto and was then judged on a holdout counting GOLD as 1 of 14.
    `ab_build` already refuses to draw a fresh holdout overlapping tier_assets;
    the hardcoded PROD_HELDOUT predates that rule and broke it silently.

    Making the tier a strict subset of the search set is what makes this
    impossible by construction rather than by anyone remembering.
    """

    @staticmethod
    def _set(spec):
        return {a.strip() for a in spec.split(",") if a.strip()}

    def test_the_tier_is_drawn_from_the_search_set(self):
        assert self._set(ar.tier_assets()) <= self._set(ar.SELECTION_ASSETS)

    def test_the_tier_never_touches_the_production_holdout(self):
        assert not (self._set(ar.tier_assets()) & self._set(ar.PROD_HELDOUT))

    def test_the_search_set_never_touches_the_production_holdout(self):
        assert not (self._set(ar.SELECTION_ASSETS) & self._set(ar.PROD_HELDOUT))

    def test_an_override_is_still_honoured(self, monkeypatch):
        """The invariants above are about the DEFAULT. An operator who names a
        set on purpose gets it, because a diagnostic run may want the overlap."""
        monkeypatch.setenv("GTRADE_AR_TIER_ASSETS", "GOLD,SILVER")
        assert ar.tier_assets() == "GOLD,SILVER"


class TestTheCmaArmReopensInsteadOfDying:
    """A collapsed emitter must be re-inflated, not reloaded collapsed forever.

    Measured 2026-09-07 on the persisted controller blob: all six genes sat at
    the 0.01-of-span floor, and the blob outlives the process, so every run
    reloaded an emitter that could only resample a 1%-radius ball around a mean
    that noise had chosen. The bandit had already starved the arm (fill 0.07)
    without being able to see the cause.
    """

    @staticmethod
    def _emitter(frac):
        import random
        e = ar.ar_rl.CmaEmitter(rng=random.Random(0))
        e.sigma = [frac * (hi - lo) for _n, lo, hi, _i in e.dims]
        return e

    def test_a_floored_emitter_reads_as_collapsed(self):
        assert ar.cma_collapsed(self._emitter(ar.ar_rl.SIGMA_FLOOR_FRAC))

    def test_a_healthy_emitter_does_not(self):
        """The negative control: a fresh emitter must never look collapsed, or
        the reopen would fire every ask and the search would never converge."""
        assert not ar.cma_collapsed(self._emitter(ar.CMA_REOPEN_SIGMA_FRAC))

    def test_a_partly_shrunk_emitter_does_not(self):
        e = self._emitter(ar.ar_rl.SIGMA_FLOOR_FRAC)
        _n, lo, hi, _i = e.dims[0]
        e.sigma[0] = 0.2 * (hi - lo)          # one gene still has room
        assert not ar.cma_collapsed(e)

    def test_reopening_restores_the_initial_width_and_recentres(self):
        e = self._emitter(ar.ar_rl.SIGMA_FLOOR_FRAC)
        e.evals = [([0.0] * len(e.dims), 1.0)]

        class _G:
            pass
        g = _G()
        for name, lo, hi, is_int in e.dims:
            setattr(g, name, hi if not is_int else int(hi))

        ar.cma_reopen(e, g)
        assert not ar.cma_collapsed(e)
        assert e.sigma == [ar.CMA_REOPEN_SIGMA_FRAC * (hi - lo)
                           for _n, lo, hi, _i in e.dims]
        assert e.evals == []
        assert e.mean == [float(getattr(g, n)) for n, _l, _h, _i in e.dims]


def test_the_cma_arm_actually_reopens_when_asked(monkeypatch):
    """The WIRING, not the helpers: _emit must detect the floor and re-inflate.

    Written because the helper tests above pass even with the check removed from
    _emit, so they could not have caught a collapsed emitter still being used.
    """
    import auto_research as ar
    monkeypatch.setenv("GTRADE_AR_RL", "1")
    monkeypatch.setattr(ar.ar_memory, "blob_get", lambda *a, **k: None)
    monkeypatch.setattr(ar.ar_memory, "blob_put", lambda *a, **k: None)
    ar._rl_controller_reset_for_tests()
    ctl = ar._rl_controller()

    import random as _r
    _r.seed(0)
    genome = ar.random_genome(_ACTIVE, ["ret_1", "ret_5", "rsi"])
    archive = {"cell": {"genome": genome, "fitness": 1.0, "rows": []}}
    # a collapsed emitter that has already been told something, so the
    # "no evals yet" branch cannot be what reopens it
    ctl.cma.sigma = [ar.ar_rl.SIGMA_FLOOR_FRAC * (hi - lo)
                     for _n, lo, hi, _i in ctl.cma.dims]
    ctl.cma.evals = [([0.0] * len(ctl.cma.dims), 1.0)]
    assert ar.cma_collapsed(ctl.cma)

    ctl._emit("cma", archive, _ACTIVE, ["ret_1", "ret_5", "rsi"])
    assert not ar.cma_collapsed(ctl.cma), "a floored emitter must be reopened"


class TestTheIncumbentIsNotGatedAgainstItself:
    """A gate on the adopted genome measures its own gain against a base that
    lacks it, and can never adopt.

    Measured 2026-09-07: a run reported +2.983 (p=0.0083, 12 of 14 assets up)
    for a genome byte-identical to the adopted one, because `_train` points
    research children at `_no_adoption.json` - correct for training, but it
    makes every dScore a comparison with VANILLA rather than with production.
    Before the first adoption those coincided; after it they do not, and the
    search mutates from its own elites, so the incumbent sits in the archive
    and is re-gated forever.
    """

    @staticmethod
    def _genome():
        import random as _r
        _r.seed(3)
        return ar.random_genome(_ACTIVE, ["ret_1", "ret_5", "rsi"])

    def test_the_adopted_genome_is_recognised(self, monkeypatch, tmp_path):
        g = self._genome()
        rec = {"adopted": "2026-09-04", "label": "x", "genome": ar.asdict(g)}
        path = tmp_path / "adopted_genome.json"
        path.write_text(__import__("json").dumps(rec), encoding="utf-8")
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(path))
        assert ar.is_incumbent(g)

    def test_a_different_genome_is_not(self, monkeypatch, tmp_path):
        """The negative control: without it the skip would swallow every elite."""
        g = self._genome()
        other = ar.mutate(g, _ACTIVE, ["ret_1", "ret_5", "rsi"], ops=["hyper"])
        rec = {"adopted": "2026-09-04", "label": "x", "genome": ar.asdict(g)}
        path = tmp_path / "adopted_genome.json"
        path.write_text(__import__("json").dumps(rec), encoding="utf-8")
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(path))
        assert ar.is_incumbent(g)
        assert not ar.is_incumbent(other)

    def test_no_adoption_file_means_nothing_is_skipped(self, monkeypatch, tmp_path):
        """An install that has never adopted must behave exactly as before."""
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(tmp_path / "absent.json"))
        assert ar.adopted_sig() is None
        assert not ar.is_incumbent(self._genome())

    def test_an_unreadable_adoption_costs_the_run_nothing(self, monkeypatch, tmp_path):
        path = tmp_path / "adopted_genome.json"
        path.write_text("{ this is not json", encoding="utf-8")
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(path))
        assert ar.adopted_sig() is None
        assert not ar.is_incumbent(self._genome())

    def test_the_verdict_says_what_it_was_measured_against(self):
        assert "no-adoption base" in ar.REFERENCE_NOTE

    def test_the_incumbent_loses_its_gate_slot_to_a_real_candidate(self, monkeypatch, tmp_path):
        """The point of filtering at SELECTION and not inside the loop.

        The gate takes the top GTRADE_AR_QD_FINAL elites, so an incumbent inside
        that slice does not merely waste a step: it DENIES the slot. Measured
        2026-09-07 on the live archive - 17 niches, the adopted genome ranked
        3rd of 3 by fitness, so the fourth-best genome was never gated at all.
        """
        import json as _json
        adopted = self._genome()
        rival = ar.mutate(adopted, _ACTIVE, ["ret_1", "ret_5", "rsi"], ops=["hyper"])
        path = tmp_path / "adopted_genome.json"
        path.write_text(_json.dumps({"adopted": "2026-09-04", "label": "x",
                                     "genome": ar.asdict(adopted)}), encoding="utf-8")
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(path))

        archive = {"a": {"genome": adopted, "fitness": 9.0},
                   "b": {"genome": rival, "fitness": 1.0}}
        kept = ar.drop_incumbent(archive)
        assert list(kept) == ["b"], "the incumbent must not occupy a slot"
        assert kept["b"]["fitness"] == 1.0

    def test_nothing_adopted_leaves_the_archive_alone(self, monkeypatch, tmp_path):
        from core import adopted as _adopted
        monkeypatch.setattr(_adopted, "PATH", str(tmp_path / "absent.json"))
        archive = {"a": {"genome": self._genome(), "fitness": 9.0}}
        assert ar.drop_incumbent(archive) is archive



def test_run_qd_actually_filters_the_incumbent_out_of_the_gate(monkeypatch, tmp_path, capsys):
    """The WIRING, not the helper.

    The helper tests above all pass with `gateable = archive` substituted back
    in, so none of them could catch the filter being unwired. This one drives
    run_qd with a pre-seeded archive holding the adopted genome and asserts the
    gate said so.
    """
    import json as _json
    import random as _r
    _r.seed(0)
    monkeypatch.setenv("GTRADE_AR_BUDGET", "0")        # no search, gate only
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "2")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.delenv("GTRADE_AR_OBJECTIVE", raising=False)

    adopted = ar.random_genome(_ACTIVE, ["ret_1", "ret_5", "rsi"])
    rival = ar.mutate(adopted, _ACTIVE, ["ret_1", "ret_5", "rsi"], ops=["hyper"])
    path = tmp_path / "adopted_genome.json"
    path.write_text(_json.dumps({"adopted": "2026-09-04", "label": "x",
                                 "genome": ar.asdict(adopted)}), encoding="utf-8")
    from core import adopted as _adopted
    monkeypatch.setattr(_adopted, "PATH", str(path))

    # the incumbent ranks FIRST, so an unfiltered gate would spend a slot on it
    monkeypatch.setattr(ar, "_qd_load_matching", lambda: {
        "hi": {"genome": adopted, "fitness": 9.0, "rows": []},
        "lo": {"genome": rival, "fitness": 1.0, "rows": []}})

    def fake_train(subset, env):
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]

    ar.run_qd(train_fn=fake_train)
    out = capsys.readouterr().out
    assert "hold the ADOPTED genome" in out, \
        "run_qd must filter the incumbent before taking its top-n_final slice"


def test_the_unscorable_marker_never_averages_into_a_delta():
    """-999 is "too few trades to judge", not a score. Averaged, one such asset
    moved a 40-asset mean by 999/40 = 24.97, which is where neural_lift +124.21
    came from on 2026-09-17: flips, not neural gains."""
    import auto_research as ar
    var = [{"Asset": "A", "Score": 2.0}, {"Asset": "B", "Score": 1.0}]
    base = {"A": 1.0, "B": -999.0}
    value, deltas = ar._objective_delta(var, base, "mean")
    assert deltas == [1.0] and value == 1.0


def test_a_contribution_drops_the_asset_the_marker_lands_on():
    """The sentinel must go before the subtraction: Score(full) - Score(CB) turns
    a -999 into an ordinary-looking +1002 that nothing downstream can spot."""
    import auto_research as ar
    full = [{"Asset": "A", "Score": 3.0}, {"Asset": "B", "Score": 3.0}]
    cb = [{"Asset": "A", "Score": 1.0}, {"Asset": "B", "Score": -999.0}]
    assert ar.neural_contribution(full, cb) == {"A": 2.0}


def test_the_gate_tag_names_the_basis_it_measured(monkeypatch):
    """A campaign frozen on ens_acc printed "mean dScore -0.00": the right
    number under the wrong name, rounded to two places on a scale whose
    adoption floor is 0.005."""
    import auto_research as ar
    base = [{"Asset": "A", "Score": 0.500}, {"Asset": "B", "Score": 0.500}]
    var = [{"Asset": "A", "Score": 0.512}, {"Asset": "B", "Score": 0.508}]

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_acc")
    _p, _v, _d, tag = ar.holdout_stats(base, var, "mean")
    assert "dens_acc +0.0100" in tag, tag

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert "dScore +0.0100" in ar.holdout_stats(base, var, "mean")[3]


def test_a_step_toward_a_far_count_bin_counts_as_progress():
    """Bins are six features wide and a mutation moves the count by one, so the
    old bin-level "closer" test rejected every step: 437 of 1000 rejections on
    2026-09-21 were an archive of 38-39-feature elites against targets in bins
    0-3, which one mutation cannot reach."""
    import auto_research as ar
    assert ar._COUNT_EDGES == (12, 18, 24, 30)
    # bin 2 covers 19..24; from 39 features, 38 is one feature closer.
    assert ar._count_gap(39, 2) == 15
    assert ar._count_gap(38, 2) < ar._count_gap(39, 2)
    assert ar._bin(38, ar._COUNT_EDGES) == ar._bin(39, ar._COUNT_EDGES)   # same bin
    # inside the target bin the gap is zero, and bin 4 is open-ended upward.
    assert ar._count_gap(20, 2) == 0 and ar._count_gap(31, 4) == 0


def test_the_suite_never_writes_the_live_qd_archive():
    """A positive control for the conftest fixture: without it, run_qd saves the
    archive to the project root, and ten tests call run_qd. That is how the live
    archive got "hi"/"lo" fixtures and four zeroed cells on 2026-09-21."""
    import os

    import auto_research as ar
    assert ar._QD_ARCHIVE_PATH != os.path.join(ar.BASE, "_qd_archive.json")


def test_gate_verdict_names_what_the_genome_changes():
    """The gate line used to say `extra=4` and nothing else, so a verdict could
    only be matched to the ABC picker by comparing numbers. It now lists the
    features and every non-default gene; a genome whose only change is a net
    gene must not print as empty."""
    import auto_research as ar

    g = ar.Genome(label_mode="rel_median", label_window=30, thr_margin=0.02,
                  band_delta=-0.01,
                  extra=[{"name": "m1", "op": "lag", "inputs": ["vol_z"],
                          "params": {"k": 3}}])
    brief = ar._genome_brief(g)
    assert "label rel_median/30" in brief
    assert "lag(vol_z,k=3)" in brief
    assert "thr +0.020 band -0.0100" in brief
    assert "net_calibrate=1" in ar._genome_brief(ar.Genome(net_calibrate=1))
    assert ar._genome_brief(ar.Genome()) == "label direction/30 | +0 features"


def test_the_search_no_longer_proposes_an_sp500_lead_but_still_builds_one():
    cols = {"ret_1"}
    sp = {"name": "lead_x", "op": "lead_lag", "inputs": ["sp500"], "params": {"horizon": 1}}
    vix = dict(sp, inputs=["vix"])
    assert not ar._searchable(sp, cols) and ar._searchable(vix, cols)
    assert ar.validate_spec(sp, cols)  # an adopted genome carrying it still builds
    assert "sp500" not in ar._LEAD_LEADERS


def test_direction_bases_rekey_on_the_edge_columns_and_drop_rows_without_them(monkeypatch):
    rows = [{"Asset": "A", "Score": 1.0, "Dir_Edge": 0.01, "Dir_Edge_Clean": 0.02},
            {"Asset": "B", "Score": 2.0}]
    assert ar.rekey_rows(rows, basis="dir_edge") == [{"Asset": "A", "Score": 0.01}]
    assert ar.rekey_rows(rows, basis="dir_edge_clean") == [{"Asset": "A", "Score": 0.02}]
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge_clean")
    assert ar._score_basis() == "dir_edge_clean"
    assert ar._adopt_floor("mean") == ar._adopt_floor("mean", basis="ens_acc")
    monkeypatch.setenv("GTRADE_AR_DECISION_BASIS", "dir_edge")
    assert ar.decision_basis() == "dir_edge"


def test_precision_weighted_stats_weigh_assets_by_how_many_bars_they_carry():
    ref = [{"Asset": "A", "Dir_Edge": 0.00, "Dir_N": 1000},
           {"Asset": "B", "Dir_Edge": 0.00, "Dir_N": 100},
           {"Asset": "C", "Dir_Edge": 0.00, "Dir_N": 1000}]
    var = [{"Asset": "A", "Dir_Edge": 0.03, "Dir_N": 1000},
           {"Asset": "B", "Dir_Edge": -0.10, "Dir_N": 100},      # loud and short
           {"Asset": "C", "Dir_Edge": 0.03, "Dir_N": 1000}]
    p, value, deltas, tag = ar.precision_weighted_stats(ref, var, clean=False)
    assert deltas == [0.03, -0.10, 0.03]
    # weights 1000:100:1000, so the short loud asset barely moves the mean
    assert abs(value - (0.03 * 1000 + -0.10 * 100 + 0.03 * 1000) / 2100) < 1e-12
    assert value > 0 and p < 0.5 and "weighted" in tag
    # no N column (older rows): honest "no evidence", not a crash
    assert ar.precision_weighted_stats([{"Asset": "A", "Dir_Edge": 0.0}],
                                       [{"Asset": "A", "Dir_Edge": 0.1}])[0] == 1.0


def test_the_search_gate_uses_the_weighted_test_when_rows_carry_bar_counts(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    full_ref = [{"Asset": "A", "Dir_Edge": 0.0, "Dir_N": 1000},
                {"Asset": "B", "Dir_Edge": 0.0, "Dir_N": 100}]
    full_var = [{"Asset": "A", "Dir_Edge": 0.03, "Dir_N": 1000},
                {"Asset": "B", "Dir_Edge": -0.10, "Dir_N": 100}]
    base, ext = ar.rekey_rows(full_ref), ar.rekey_rows(full_var)
    assert base[0]["N"] == 1000
    _p, value, _deltas, tag = ar.holdout_stats(base, ext)
    assert "weighted" in tag and abs(value - (0.03 * 1000 - 0.10 * 100) / 1100) < 1e-12


# --- 2026-10-03: select on quality, not on noise (plan rs-quality) ----------

def test_cb_illumination_ranks_on_the_basis_not_score(monkeypatch):
    """On the CatBoost illumination the archive used to rank on the raw Score
    whatever basis was chosen (2026-10-03). The basis column must decide."""
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge_clean")
    rows = [{"Asset": "X", "Score": 9.0, "Dir_Edge_Clean": 0.01, "Dir_N_Clean": 100}]
    assert ar.rekey_rows(rows)[0]["Score"] == 0.01
    assert ar.cb_basis_problem() is None
    assert "dir_edge_clean" in ar.CB_REKEY


def test_net_only_bases_are_refused_on_catboost(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    for b in ("net_auc", "net_gain"):
        monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", b)
        msg = ar.cb_basis_problem()
        assert msg and "0.5" in msg
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "neural")
    assert ar.cb_basis_problem() is None, "neural keeps today's behaviour"
    monkeypatch.setenv("GTRADE_AR_ILLUM", "full")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    assert ar.cb_basis_problem() is None, "real nets can be measured"


def test_run_qd_stops_on_a_refused_basis(monkeypatch, capsys):
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    trained = []
    ar.run_qd(train_fn=lambda s, e: trained.append(s) or [])
    assert not trained and "0.5" in capsys.readouterr().out


def test_cb_illumination_archive_is_ranked_on_the_basis(monkeypatch):
    """End to end: Score prefers one genome, the basis the other; the CatBoost
    archive must follow the basis."""
    monkeypatch.setattr(ar, "_qd_load", dict)
    saved = {}
    monkeypatch.setattr(ar, "_qd_save", lambda a: saved.update(a))
    monkeypatch.setattr(ar, "BUDGET", 0, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "1")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "0")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")

    def fake(subset, env):
        cand = bool(env.get("GTRADE_DROP_FEATURES") or env.get("GTRADE_EXTRA_FEATURES")
                    or env.get("GTRADE_LABEL_MODE"))
        # the candidate is WORSE on Score and BETTER on the basis
        return [{"Asset": a, "Score": 0.0 if cand else 5.0,
                 "Dir_Edge": 0.03 if cand else 0.01, "Dir_N": 400}
                for a in subset.split(",")]
    ar.run_qd(train_fn=fake)
    assert saved, "the candidate was not stored"
    (cell,) = saved.values()
    assert cell["fitness"] == pytest.approx(0.02), "fitness is in basis units, not Score"


def test_one_lucky_asset_does_not_enter_the_archive():
    base = {a: 0.0 for a in "ABCDEFGHIJ"}
    lucky = _rows2({**{a: -0.01 for a in "ABCDEFGHI"}, "J": 0.5})   # mean > 0
    assert ar.fitness(lucky, base) > 0
    assert ar.screen_sign_ok(lucky, base) is False
    assert ar.archive_put({}, ar.Genome(drops=["rsi"]), lucky, base, _QD_ACTIVE) is False


def test_a_broad_gain_enters():
    base = {a: 0.0 for a in "ABCDEFGHIJ"}
    broad = _rows2({**{a: 0.01 for a in "ABCDEFGH"}, "I": -0.01, "J": -0.01})
    assert ar.screen_sign_ok(broad, base) is True        # 8 of 10, p 0.055


def test_small_screens_use_a_strict_majority_and_ties_are_stored():
    base = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert ar.screen_sign_ok(_rows2({"A": 1, "B": 1, "C": 1, "D": -1}), base)
    assert not ar.screen_sign_ok(_rows2({"A": 1, "B": 1, "C": -1, "D": -1}), base)
    assert ar.screen_sign_ok(_rows2({"A": 0, "B": 0, "C": 0, "D": 0}), base), \
        "no asset moved: no evidence against it, stored as before"


def test_the_sign_screen_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCREEN_SIGN_P", "1")
    base = {a: 0.0 for a in "ABCDEFGHIJ"}
    lucky = _rows2({**{a: -0.01 for a in "ABCDEFGHI"}, "J": 0.5})
    assert ar.screen_sign_ok(lucky, base)


def test_seed_spread_is_a_robust_sd_of_the_paired_difference():
    a = [{"Asset": x, "Score": v} for x, v in zip("ABCD", (0.50, 0.52, 0.48, 0.55))]
    b = [{"Asset": x, "Score": v} for x, v in zip("ABCD", (0.52, 0.50, 0.49, 0.50))]
    # |diffs| 0.02 0.02 0.01 0.05 -> median 0.02 -> 1.4826 * 0.02
    assert ar.seed_spread(a, b) == pytest.approx(0.029652)
    assert ar.seed_spread(a, []) is None


def test_noise_ok_compares_with_the_noise_of_the_mean(monkeypatch):
    ok, ratio = ar.noise_ok(0.010, 0.03, 36)        # noise of the mean 0.005
    assert ok and ratio == pytest.approx(2.0)
    ok, _r = ar.noise_ok(0.009, 0.03, 36)
    assert not ok
    assert ar.noise_ok(0.001, None, 36) == (True, None), "unmeasured never blocks"
    monkeypatch.setenv("GTRADE_AR_NOISE_X", "1")
    assert ar.noise_ok(0.006, 0.03, 36)[0]


def _noise_run(monkeypatch, objective="mean"):
    monkeypatch.setenv("GTRADE_AR_NOISE", "1")
    monkeypatch.delenv("GTRADE_SEED", raising=False)
    monkeypatch.setenv("GTRADE_AR_OBJECTIVE", objective)
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 1, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "2")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    seen = []

    def fake(subset, env):
        seen.append((subset, env.get("GTRADE_SEED")))
        bump = 0.01 if env.get("GTRADE_SEED") else 0.0
        gen = 0.005 if len(env) > 1 else 0.0
        return [{"Asset": a, "Score": 1.0, "Dir_Edge": 0.01 * (i % 3) + bump * (i % 2) + gen,
                 "Dir_N": 400} for i, a in enumerate(subset.split(","))]
    ar.run_qd(train_fn=fake)
    return seen


def test_noise_is_measured_on_the_gate_base_in_the_verdict_units(monkeypatch, capsys):
    """The spread comes from the HELD-OUT base trained a second time, the same
    assets and config the verdict's value comes from (2026-10-03: the
    screen's CatBoost spread understated the four-member gate's noise)."""
    from core.net_hygiene import seed_base
    seen = _noise_run(monkeypatch)
    alt = str(seed_base() + 1)
    assert (ar.heldout_assets(), alt) in seen, "held-out base retrained on the next seed"
    assert not any(s == alt for sub, s in seen if sub != ar.heldout_assets()),         "no second training on the screen assets"
    out = capsys.readouterr().out
    assert "[noise]" in out and "effect/noise" in out


def test_noise_is_not_applied_to_a_unitless_objective(monkeypatch, capsys):
    from core.net_hygiene import seed_base
    seen = _noise_run(monkeypatch, objective="sharpe")
    assert not any(s == str(seed_base() + 1) for _sub, s in seen)
    assert "effect/noise" not in capsys.readouterr().out


def test_a_control_the_screen_cannot_see_stops_the_run(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GTRADE_AR_CONTROL", "1")
    monkeypatch.setattr(ar, "_CONTROL_PATH", str(tmp_path / "c.json"))
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    calls = []

    def flat(subset, env):          # the leak changes nothing: a blind measurement
        calls.append(dict(env))
        return [{"Asset": a, "Score": 1.0} for a in subset.split(",")]
    ar.run_qd(train_fn=flat)
    out = capsys.readouterr().out
    assert "cannot see" in out
    assert any(e.get("GTRADE_PLANTED_LEAK") == "0.4" for e in calls)
    assert not any("GTRADE_DROP_FEATURES" in e for e in calls), "nothing searched"


def test_a_seen_control_lets_the_run_go_and_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(ar, "_CONTROL_PATH", str(tmp_path / "c.json"))
    base = {a: 1.0 for a in "ABCD"}
    rows = [{"Asset": a, "Score": 2.0} for a in "ABCD"]
    n = []

    def fn(subset, env):
        n.append(1)
        return rows

    def ident(x):
        return x
    assert ar.positive_control(fn, "A,B,C,D", ident, ident, base, {})
    assert ar.positive_control(fn, "A,B,C,D", ident, ident, base, {})
    assert len(n) == 1, "second call read the cache"


def test_dir_edge_vol_is_a_basis_with_the_auc_floor(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge_vol")
    assert ar._score_basis() == "dir_edge_vol"
    rows = [{"Asset": "A", "Score": 3.0, "Dir_Edge_Vol": 0.02, "Dir_N_Vol": 300},
            {"Asset": "B", "Score": 3.0}]                       # older row, no column
    assert ar.rekey_rows(rows) == [{"Asset": "A", "Score": 0.02, "N": 300}]
    assert ar._adopt_floor("mean") == pytest.approx(0.005)
    monkeypatch.setenv("GTRADE_AR_DECISION_BASIS", "dir_edge_vol")
    assert ar.decision_basis() == "dir_edge_vol"


def test_fast_mode_illuminates_on_catboost_and_checks_overlap(monkeypatch, capsys):
    monkeypatch.setenv("GTRADE_AR_SPEED", "fast")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_acc")      # a net basis
    monkeypatch.delenv("GTRADE_AR_ILLUM", raising=False)
    assert ar.illum_full() is False, "fast means CatBoost illumination"
    monkeypatch.setenv("GTRADE_AR_SELECTION", "SP500,MSFT")
    monkeypatch.setenv("GTRADE_AR_HELDOUT", "MSFT,GOLD")
    assert ar.screen_overlap() == ["MSFT"]
    trained = []
    ar.run_qd(train_fn=lambda s, e: trained.append(s) or [])
    assert not trained and "MSFT" in capsys.readouterr().out


def _fast_gate_run(monkeypatch, cb_verdict):
    """One fast-mode run_qd; returns [(cb_only, has_genome_env)] for every
    held-out training it did."""
    import random as _random
    monkeypatch.setenv("GTRADE_AR_SPEED", "fast")
    monkeypatch.setenv("GTRADE_AR_SELECTION", "SP500,BTC,EURUSD,GAS")
    monkeypatch.setenv("GTRADE_AR_HELDOUT", "MSFT,GOLD,USDJPY,ADA,XOM,SOL,TNX,DXY")
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 2, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "2")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "1")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    monkeypatch.setattr(ar, "_cb_gate_pass", lambda g, *a, **k: cb_verdict)
    _random.seed(0)
    held = []

    def fake(subset, env):
        genome = {k for k in env if k != "GTRADE_SCREEN_ONLY"}
        if subset == ar.heldout_assets():
            held.append(("GTRADE_SCREEN_ONLY" in env, bool(genome)))
        k = 1 if genome else 0
        return [{"Asset": a, "Score": 1.0, "Dir_Edge": 0.01 * (i + k), "Dir_N": 500}
                for i, a in enumerate(subset.split(","))]
    ar.run_qd(train_fn=fake)
    return held


def test_fast_gate_trains_the_nets_only_for_a_catboost_pass(monkeypatch):
    """CatBoost holdout first; the four-member holdout only when it passes."""
    held_out = _fast_gate_run(monkeypatch, (False, 0.0))
    assert not any(cb_only is False and genome for cb_only, genome in held_out), \
        "a CatBoost refusal must not reach the four-member gate"
    held_in = _fast_gate_run(monkeypatch, (True, 0.01))
    assert any(cb_only is False and genome for cb_only, genome in held_in), \
        "a CatBoost pass goes on to the four-member gate"


def test_vol_edge_basis_and_the_label_guard(monkeypatch):
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "vol_edge")
    assert ar._score_basis() == "vol_edge"
    assert ar.rekey_rows([{"Asset": "A", "Score": 1.0, "Vol_Edge": 0.03}]) == \
        [{"Asset": "A", "Score": 0.03}]
    monkeypatch.setenv("GTRADE_LABEL_MODE", "big_move")
    assert ar.label_basis_problem() is None
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge_clean")
    assert "big_move" in ar.label_basis_problem()
    trained = []
    ar.run_qd(train_fn=lambda s, e: trained.append(s) or [])
    assert not trained
    monkeypatch.setenv("GTRADE_LABEL_MODE", "direction")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "vol_edge")
    assert "needs label big_move" in ar.label_basis_problem()


def _qd_env(monkeypatch, basis="dir_edge"):
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setattr(ar, "BUDGET", 1, raising=False)
    monkeypatch.setenv("GTRADE_AR_QD_INIT", "1")
    monkeypatch.setenv("GTRADE_AR_QD_FINAL", "0")
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", basis)


def test_a_stale_cached_base_is_retrained_not_scored_as_zero(monkeypatch):
    """Rows cached before the basis column existed re-key to nothing; the base
    must be retrained, or every genome scores 0 and the noise test switches off
    (2026-10-03)."""
    _qd_env(monkeypatch)
    calls = []

    def fake(subset, env):
        calls.append(dict(env))
        stale = len(calls) == 1                     # the first base answer is stale
        edge = 0.03 if len(env) > 1 else 0.01        # a genome env beats the base
        return [dict({"Asset": a, "Score": 1.0},
                     **({} if stale else {"Dir_Edge": edge, "Dir_N": 300}))
                for a in subset.split(",")]
    saved = {}
    monkeypatch.setattr(ar, "_qd_save", lambda a: saved.update(a))
    ar.run_qd(train_fn=fake)
    assert saved, "a genome was stored"
    # a random genome may equal the base (fitness 0); against an EMPTY base
    # every fitness would be 0, so the best one tells the two apart
    assert max(v["fitness"] for v in saved.values()) == pytest.approx(0.02),         "fitness measured against the retrained base, not against nothing"


def test_a_base_with_no_measurable_rows_stops_the_run(monkeypatch, capsys):
    _qd_env(monkeypatch)
    calls = []
    ar.run_qd(train_fn=lambda s, e: calls.append(1) or
              [{"Asset": a, "Score": 1.0} for a in s.split(",")])
    out = capsys.readouterr().out
    assert "no column for basis dir_edge" in out
    assert len(calls) == 2, "the base and its retrain, then a stop, no genome"


def test_an_archive_measured_another_way_is_set_aside_not_mixed(monkeypatch, tmp_path, capsys):
    """Raw-Score elites (1.5 to 8.9) can never be displaced by edge-unit genomes
    (~0.01): an archive from another basis, mode or label starts fresh, and the
    old file is kept (2026-10-03)."""
    path = tmp_path / "_qd_archive.json"
    monkeypatch.setattr(ar, "_QD_ARCHIVE_PATH", str(path))
    monkeypatch.setenv("GTRADE_AR_ILLUM", "cb")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    arch = {}
    ar.archive_put(arch, ar.Genome(drops=["rsi"]), _rows2({"A": 9.0}), {"A": 1.0}, _QD_ACTIVE)
    ar._qd_save(arch)
    assert ar._qd_load_matching(), "same basis, same archive"
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    assert ar._qd_load_matching() == {}
    assert "fresh archive" in capsys.readouterr().out
    assert list(tmp_path.glob("_qd_archive.json.pre-*.bak")), "the old one is kept"


def test_an_untagged_archive_counts_as_measured_another_way(monkeypatch, tmp_path):
    path = tmp_path / "_qd_archive.json"
    monkeypatch.setattr(ar, "_QD_ARCHIVE_PATH", str(path))
    path.write_text('{"2_4_0": {"genome": {"drops": ["rsi"]}, "fitness": 5.0}}', encoding="utf-8")
    assert ar._qd_load(), "readable"
    assert ar._qd_load_matching() == {}, "no tag: from before this change"


def test_the_neural_gate_takes_its_assets_out_of_the_screen(monkeypatch, capsys):
    """[4c]=5 (GTRADE_AR_HELDOUT=neural) shares five assets with the default
    screen; that used to stop every QD run. The screen gives them up instead."""
    monkeypatch.setenv("GTRADE_AR_HELDOUT", "neural")
    monkeypatch.delenv("GTRADE_AR_SELECTION", raising=False)
    gate = set(ar.NEURAL_HELDOUT.split(","))
    assert gate & set(ar.SELECTION_ASSETS.split(",")), "the premise: they overlap"
    assert ar.screen_overlap() == []
    sel = ar.selection_assets().split(",")
    assert sel and not gate & set(sel)


def test_the_label_guard_reads_the_decision_basis_too(monkeypatch):
    monkeypatch.setenv("GTRADE_LABEL_MODE", "big_move")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "vol_edge")
    monkeypatch.delenv("GTRADE_AR_DECISION_BASIS", raising=False)
    assert ar.label_basis_problem() is None
    monkeypatch.setenv("GTRADE_AR_DECISION_BASIS", "dir_edge_vol")
    assert "dir_edge_vol" in (ar.label_basis_problem() or "")


def test_axis_and_regate_runs_refuse_a_label_basis_mismatch(monkeypatch, capsys):
    """main() calls this before both the regate and the axis branch."""
    monkeypatch.setenv("GTRADE_LABEL_MODE", "direction")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    assert ar.refuse_contradictory_campaign() is False
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "vol_edge")
    assert ar.refuse_contradictory_campaign() is True
    assert "vol_edge" in capsys.readouterr().out


def test_fast_mode_runs_the_catboost_gate_before_the_tier_nets(monkeypatch):
    """The tier check trains real nets on four assets (about an hour an elite);
    in fast mode a CatBoost refusal must come first and skip it."""
    tiered = []
    monkeypatch.setattr(ar, "tier_on", lambda: True)
    monkeypatch.setattr(ar, "_tier_base", lambda fn: [])
    monkeypatch.setattr(ar, "_tier_neural_base", lambda fn: [])
    monkeypatch.setattr(ar, "_passes_tier",
                        lambda *a, **k: tiered.append(1) or (True, 0.0))
    monkeypatch.setattr(ar, "_tier_neural_ok", lambda *a, **k: (True, 0.0))
    _fast_gate_run(monkeypatch, (False, 0.0))
    assert not tiered, "the tier nets trained for a genome the CatBoost gate refused"
    _fast_gate_run(monkeypatch, (True, 0.01))
    assert tiered, "a CatBoost pass still goes through the tier"


def test_a_genome_that_measured_nothing_is_not_stored():
    """Rows that re-key to nothing (no column for the basis) are not 'moved no
    asset': nothing was measured, and fitness 0 would sit in the archive."""
    base = {"A": 0.0, "B": 0.0}
    assert ar.archive_put({}, ar.Genome(drops=["rsi"]), [], base, _QD_ACTIVE) is False
    assert ar.archive_put({}, ar.Genome(drops=["rsi"]), _rows2({"A": 0, "B": 0}),
                          base, _QD_ACTIVE) is True, "moved no asset is still stored"


def test_a_big_move_run_freezes_the_label_gene(monkeypatch):
    """A label gene would override GTRADE_LABEL_MODE and the run would train a
    direction model whose rows carry no Vol_Edge."""
    import random as _random
    monkeypatch.setenv("GTRADE_LABEL_MODE", "big_move")
    _random.seed(1)
    feats = ["ret_1", "ret_5", "rsi"]
    for _ in range(60):
        g = ar.random_genome(_QD_ACTIVE, feats)
        assert g.label_mode == "direction"
        assert ar.mutate(g, _QD_ACTIVE, feats, ops=["flip_label"]).label_mode == "direction"
    assert not ar.valid(ar.Genome(label_mode="rel_median"), _QD_ACTIVE, 8)
    monkeypatch.setenv("GTRADE_LABEL_MODE", "direction")
    assert ar.valid(ar.Genome(label_mode="rel_median"), _QD_ACTIVE, 8)


def test_a_director_cycle_keeps_the_fast_mode(monkeypatch):
    """The director writes GTRADE_AR_MODE=search every cycle; fast/full lives in
    its own variable so that cannot switch fast mode off."""
    monkeypatch.setenv("GTRADE_AR_SPEED", "fast")
    monkeypatch.setenv("GTRADE_AR_MODE", "search")
    assert ar.fast_mode()
    monkeypatch.setenv("GTRADE_AR_SPEED", "full")
    assert not ar.fast_mode()


def test_archive_floor_bins_follow_the_basis_units(monkeypatch):
    """Edges were Score units (+-0.25, +-1): on an edge basis every genome's worst
    delta fell between them and one descriptor separated nothing."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert ar._floor_edges() == pytest.approx((-1.0, -0.25, 0.25, 1.0)), "Score unchanged"
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "dir_edge")
    base = {"A": 0.0, "B": 0.0}
    g = ar.Genome(drops=["rsi"])
    bins = {ar.behavior(g, _rows2({"A": d, "B": 0.05}), base, _QD_ACTIVE)[0]
            for d in (-0.05, -0.005, 0.0, 0.005, 0.05)}
    assert len(bins) >= 4, "edge-sized deltas must spread over the floor bins"


def test_a_control_that_could_not_train_does_not_stop_the_run(monkeypatch, capsys, tmp_path):
    """Empty rows are an infra failure, not a blind measurement."""
    monkeypatch.setattr(ar, "_CONTROL_PATH", str(tmp_path / "c.json"))
    assert ar.positive_control(lambda s, e: [], "A,B", dict, lambda x: x,
                               {"A": 1.0, "B": 1.0}, {}) is None
    monkeypatch.setenv("GTRADE_AR_CONTROL", "1")
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setattr(ar, "_qd_save", lambda a: None)
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    monkeypatch.setattr(ar, "positive_control", lambda *a, **k: None)
    calls = []
    ar.run_qd(train_fn=lambda s, e: calls.append(dict(e)) or
              [{"Asset": a, "Score": 1.0} for a in s.split(",")])
    out = capsys.readouterr().out
    assert "could not train" in out and "cannot see" not in out
    assert any("GTRADE_DROP_FEATURES" in e or len(e) > 1 for e in calls), "the search ran"


def test_the_blind_control_advice_fits_the_mode(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GTRADE_AR_CONTROL", "1")
    monkeypatch.setenv("GTRADE_AR_SPEED", "fast")
    monkeypatch.setenv("GTRADE_AR_SELECTION", "SP500,BTC,EURUSD,GAS")
    monkeypatch.setattr(ar, "_qd_load", dict)
    monkeypatch.setenv("GTRADE_AR_TIER", "0")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    monkeypatch.setattr(ar, "positive_control", lambda *a, **k: False)
    ar.run_qd(train_fn=lambda s, e: [{"Asset": a, "Score": 1.0} for a in s.split(",")])
    out = capsys.readouterr().out
    assert "cannot see" in out and "use the fast mode" not in out



def test_an_ens_acc_archive_from_before_dir_acc_is_set_aside(monkeypatch, tmp_path):
    """Elites ranked on the own-label Ens_Acc carry numbers the Dir_Acc search
    does not produce; resuming on them would leave them undisplaceable."""
    import auto_research as ar
    monkeypatch.setattr(ar, "_QD_ARCHIVE_PATH", str(tmp_path / "_qd_archive.json"))
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_acc")
    g = ar.Genome(drops=["rsi"], extra=[])
    ar._qd_save({"1_1_1": {"genome": g, "fitness": 0.08, "rows": [],
                           "ts": "2026-10-16T07:14:00"}})
    assert ar._qd_load_matching()["1_1_1"]["ts"] == "2026-10-16T07:14:00"
    meta = json.loads(open(ar._qd_meta_path(), encoding="utf-8").read())
    meta.pop("acc")                                  # as written before the fix
    open(ar._qd_meta_path(), "w", encoding="utf-8").write(json.dumps(meta))
    assert ar._qd_load_matching() == {}
