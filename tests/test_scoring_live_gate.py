"""score_asset carries both the raw and the gated signal (core/scoring.py).
The heavy model-loading path is not exercised here - gate wiring is tested by
monkeypatching the pieces around it."""

import numpy as np
import pandas as pd
import pytest

from core import scoring


@pytest.fixture()
def fake_asset(tmp_path, monkeypatch):
    """Minimal df + a fake CatBoost so score_asset reaches the gate wiring."""
    n = 120
    df = pd.DataFrame({
        "close": np.linspace(100, 110, n),
        "trend_strength": np.full(n, 0.02),
        **{f"f{i}": np.random.rand(n) for i in range(6)},
    })
    reg = {"features": [f"f{i}" for i in range(6)], "score": 5.0}

    class _FakeCB:
        def load_model(self, path):
            return None

        def predict_proba(self, x):
            return np.array([[0.3, 0.7]])

    monkeypatch.setattr(scoring, "CatBoostClassifier", _FakeCB)
    monkeypatch.setattr(scoring, "load_or_fit_scaler",
                        lambda md, t, x: (__import__("sklearn.preprocessing",
                                          fromlist=["StandardScaler"]).StandardScaler().fit(x), "fit"))
    # champion file must "exist"
    cb = tmp_path / "aapl_cb.cbm"
    cb.write_bytes(b"x")
    return df, reg, str(tmp_path)


def test_gate_applied_and_raw_preserved(fake_asset, monkeypatch):
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate",
                        lambda name, prob, sig: ("WAIT", "live-gate: test"))
    res = scoring.score_asset(df, "AAPL", "aapl", reg,
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res is not None
    assert res["sig"] == "WAIT"
    assert res["sig_raw"] == "BUY"          # 0.7 > 0.55 pre-gate
    assert res["gate_reason"] == "live-gate: test"
    assert res["prob_raw"] == pytest.approx(res["prob"])  # no live pkl -> identity


def test_a_negative_score_is_shown_and_tagged_not_suppressed(fake_asset, monkeypatch):
    """The walk-forward Score says whether the TRADING result can be trusted;
    it does not decide whether the model's call is shown. It used to turn
    the call into WAIT before sig_raw was taken, so 76% of the honest champions
    showed nothing and their accuracy was never measured."""
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    res = scoring.score_asset(df, "AAPL", "aapl", dict(reg, score=-2.4),
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res["sig"] == res["sig_raw"] == "BUY"
    assert res["mode"].endswith("low-q")
    assert res["gate_reason"].startswith("low-q")


def test_the_sentinel_is_not_reported_as_a_catastrophic_backtest(fake_asset, monkeypatch):
    """-999 is the "too few trades to judge" marker, not a Score. It sits on 339
    of 839 champions, so printing it as a measured value told the operator that
    40% of the book had a disastrous backtest - SBER among them, whose champion
    accuracy is 0.49."""
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    res = scoring.score_asset(df, "AAPL", "aapl",
                              dict(reg, score=-999.0, ens_acc=0.49),
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res["sig"] == res["sig_raw"] == "BUY"     # still shown, still not a gate
    # templates/radar.html reads this prefix to tag rather than call it gated
    assert res["gate_reason"].startswith("low-q")
    assert "-999" not in res["gate_reason"]
    assert "too few trades" in res["gate_reason"]
    assert "0.490" in res["gate_reason"]


def test_a_champion_that_really_traded_and_lost_still_says_so(fake_asset, monkeypatch):
    """Regression guard: the sentinel wording must not swallow the case it was
    never about, a champion that took real trades and came out negative."""
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    res = scoring.score_asset(df, "AAPL", "aapl", dict(reg, score=-2.4),
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert "Score -2.40" in res["gate_reason"]
    assert "too few trades" not in res["gate_reason"]


def test_a_live_gate_reason_wins_and_keeps_the_low_q_note(fake_asset, monkeypatch):
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate",
                        lambda name, prob, sig: ("WAIT", "live-gate: test"))
    res = scoring.score_asset(df, "AAPL", "aapl", dict(reg, score=-2.4),
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res["sig"] == "WAIT" and res["sig_raw"] == "BUY"
    assert res["gate_reason"].startswith("live-gate: test") and "low-q" in res["gate_reason"]


def test_no_gate_no_reason(fake_asset, monkeypatch):
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    res = scoring.score_asset(df, "AAPL", "aapl", reg,
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res["sig"] == res["sig_raw"] == "BUY"
    assert res["gate_reason"] is None


def test_prob_model_is_the_value_before_the_calibrator(fake_asset, monkeypatch):
    """prob_model is what the thresholds were tuned on in training; prob is
    what they are compared with today. A calibrator that moves the value must
    move prob and leave prob_model alone, or the journal measures one scale
    twice."""
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    monkeypatch.setattr(scoring, "load_calibrator", lambda md, t: "cal")
    monkeypatch.setattr(scoring, "apply_calibrator",
                        lambda cal, p: np.asarray(p) * 0.5 if cal else np.asarray(p))
    res = scoring.score_asset(df, "AAPL", "aapl", reg,
                              {"AAPL": {"buy": 0.55, "sell": 0.45}}, model_dir)
    assert res["prob_model"] == pytest.approx(0.7)
    assert res["prob_raw"] == pytest.approx(0.35)


def test_thresholds_meet_the_uncalibrated_prob_unless_told_otherwise(fake_asset, monkeypatch):
    """The thresholds were tuned on the model's own probability; the calibrator stretches it, and
    compared on that scale the 10-06..10-27 journal called 4x the bars, the extra ones at 0.502."""
    df, reg, model_dir = fake_asset
    monkeypatch.setattr(scoring.live_gate, "gate", lambda name, prob, sig: (sig, None))
    monkeypatch.setattr(scoring, "apply_calibrator", lambda cal, p: np.full_like(p, 0.5))
    thr = {"AAPL": {"buy": 0.55, "sell": 0.45}}
    monkeypatch.delenv("GTRADE_THR_SCALE", raising=False)
    res = scoring.score_asset(df, "AAPL", "aapl", reg, thr, model_dir)
    assert res["prob_model"] == pytest.approx(0.7) and res["prob"] == pytest.approx(0.5)
    assert res["sig_raw"] == "BUY"                        # 0.7 on the scale the thresholds know
    monkeypatch.setenv("GTRADE_THR_SCALE", "calibrated")
    res = scoring.score_asset(df, "AAPL", "aapl", reg, thr, model_dir)
    assert res["sig_raw"] == "WAIT"                       # the old comparison, 0.5 inside the band
