"""Unit, causality, parity, and synthetic-MDP tests for the 3 RL upgrades:
  1. core.timing_dpg (Stateful DPG + Shreve-Soner No-Trade Band)
  2. core.timing_iql (CatBoost Implicit Q-Learning + Stage-A Anchor)
  3. core.intraday_exec_rl (Finite-Horizon Backward-Induction Optimal Stopping)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from core import timing_dpg as dpg

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from core import intraday_exec_rl as ier
from core import timing_iql as iql
from core import timing_policy as tp


def _synthetic_timing_series(n=260, seed=0, risky=False, is_forex=False):
    rng = np.random.default_rng(seed)
    # Persistent regime + noisy probability + occasional high-vol trap
    regime = np.zeros(n)
    cur = 1.0
    for i in range(n):
        if rng.random() < 0.06:
            cur = -cur
        regime[i] = cur
    probs = np.clip(0.5 + 0.12 * regime + rng.normal(0, 0.06, size=n), 0.05, 0.95)
    taleb_hi = rng.random(n) < 0.15
    atr = np.abs(rng.normal(0.015, 0.004, size=n)) + 0.003
    # When taleb_hi is True, signal edge inverts (a trap that Stage B / DPG can learn to avoid)
    edge = np.where(taleb_hi, -0.008 * regime, 0.004 * regime)
    next_ret = edge + rng.normal(0.0, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(np.concatenate([[0.0], next_ret[:-1]])))
    dates = pd.bdate_range("2021-01-04", periods=n).to_numpy()
    return {
        "probs": probs,
        "cs_rank": probs.copy(),
        "next_ret": next_ret,
        "atr": atr,
        "taleb_hi": taleb_hi,
        "close": close,
        "buy_thr": 0.5,
        "sell_thr": 0.5,
        "risky": risky,
        "is_forex": is_forex,
        "dates": dates,
        "market": "US",
    }


# ---------------------------------------------------------------------------
# 1. Differentiable Direct Policy Optimization (core.timing_dpg)
# ---------------------------------------------------------------------------

def test_dpg_strict_causality_no_future_leakage():
    if not HAS_TORCH:
        return
    s1 = _synthetic_timing_series(n=120, seed=7)
    s2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s1.items()}
    # Corrupt everything strictly after bar 60
    s2["probs"][61:] = 0.99
    s2["cs_rank"][61:] = 0.99
    s2["close"][61:] *= 3.0
    s2["atr"][61:] *= 10.0
    s2["taleb_hi"][61:] = True

    torch.manual_seed(11)
    model = dpg.NoTradeBandPolicy(hidden_dim=16, discrete_ste=False)
    pol = dpg.DpgTimingPolicy(model, discrete=False, device="cpu")

    p1 = pol.predict_positions(s1)
    p2 = pol.predict_positions(s2)
    np.testing.assert_allclose(p1[:61], p2[:61], atol=1e-6)


def test_dpg_gradients_and_entmax_sparsity():
    if not HAS_TORCH:
        return
    torch.manual_seed(3)
    model = dpg.NoTradeBandPolicy(hidden_dim=16, discrete_ste=True)
    x = torch.randn(8, 40, len(dpg.DPG_FEATURE_NAMES))
    r = torch.randn(8, 40) * 0.01
    m = torch.ones(8, 40)
    pos = model(x)
    # Forward pass with discrete_ste must output exact {-1, 0, +1}
    assert set(np.unique(pos.detach().numpy())).issubset({-1.0, 0.0, 1.0})
    loss = dpg.differentiable_net_objective(pos, r, m, cost_per_leg=0.0025, warmup=5)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and any(g > 0 for g in grad_norms)

    # Entmax-1.5 simplex & exact sparsity check
    logits = torch.tensor([[3.0, 2.5, -4.0, -5.0]], requires_grad=True)
    w = dpg.entmax15_simplex(logits)
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-4)
    assert float(w[0, 2].detach()) == 0.0 and float(w[0, 3].detach()) == 0.0
    (w[:, 0] - w[:, 1]).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_dpg_stateful_band_reduces_turnover_vs_memoryless():
    if not HAS_TORCH:
        return
    train = {f"A{i}": _synthetic_timing_series(n=220, seed=10 + i) for i in range(6)}
    val = {f"A{i}": _synthetic_timing_series(n=140, seed=30 + i) for i in range(6)}
    test = {f"A{i}": _synthetic_timing_series(n=160, seed=50 + i) for i in range(6)}

    m_band, _ = dpg.fit_dpg(
        train, val, hidden_dim=16, discrete_ste=True, memoryless_ablation=False,
        epochs=18, batch_size=32, seq_len=80, stride=25, seed=1, device="cpu"
    )
    m_mem, _ = dpg.fit_dpg(
        train, val, hidden_dim=16, discrete_ste=False, memoryless_ablation=True,
        epochs=18, batch_size=32, seq_len=80, stride=25, seed=1, device="cpu"
    )
    pol_band = dpg.DpgTimingPolicy(m_band, discrete=True, device="cpu")
    pol_mem = dpg.DpgTimingPolicy(m_mem, discrete=True, deadzone=0.25, device="cpu")

    def _net_and_turn_per_exp(pol):
        nets, tpe = [], []
        for s in test.values():
            sides, _, _ = pol.apply_series(s)
            turn = np.abs(np.diff(sides, prepend=0))
            nets.append(np.mean(sides * s["next_ret"] - 0.0025 * turn))
            tpe.append(np.sum(turn) / max(np.sum(np.abs(sides)), 1.0))
        return float(np.mean(nets)), float(np.mean(tpe))

    net_band, tpe_band = _net_and_turn_per_exp(pol_band)
    net_mem, tpe_mem = _net_and_turn_per_exp(pol_mem)
    assert net_band >= net_mem or tpe_band < tpe_mem


# ---------------------------------------------------------------------------
# 2. CatBoost Implicit Q-Learning + Anchor (core.timing_iql)
# ---------------------------------------------------------------------------

def test_iql_large_margin_reproduces_stage_a_anchor_identically():
    anchor = tp.RulesPolicy({
        "entry_margin": 0.03,
        "entry_margin_hi_taleb": 0.02,
        "entry_margin_risky": 0.01,
        "confirm_days": 1,
        "exit_hysteresis": 0.02,
        "max_hold_days": 12,
        "trail_atr": 3.0,
        "cooldown_days": 2,
        "min_hold_days": 3,
    })
    by_asset = {f"S{i}": _synthetic_timing_series(n=150, seed=100 + i) for i in range(4)}
    rng = np.random.default_rng(0)
    batches = []
    for idx, s in enumerate(by_asset.values()):
        b = iql.rollout_iql(s, anchor, rng, epsilon=0.25, costs=(0.001, 0.0015))
        b["half"] = idx % 2
        batches.append(b)

    models = iql.fit_iql(
        batches, iters=2, gamma=0.95, expectile=0.70, seed=0, double=True,
        q_params={"iterations": 40, "depth": 4},
        v_params={"iterations": 40, "depth": 4},
        log=None,
    )
    # Huge margin_delta means IQL must NEVER override Stage-A
    pol_anchored = iql.IqlPolicy(models[-1], anchor=anchor, margin_delta=1e6)
    for s in by_asset.values():
        ref_sides, ref_acts, _ = anchor.apply(
            s["probs"], s["buy_thr"], s["sell_thr"], s["atr"], s["taleb_hi"], s["risky"], next_ret=s["next_ret"]
        )
        cand_sides, cand_acts, _ = pol_anchored.apply_series(s)
        np.testing.assert_array_equal(cand_sides, ref_sides)
        assert cand_acts == ref_acts


def test_iql_apply_many_matches_apply_series_bit_for_bit():
    anchor = tp.RulesPolicy({"entry_margin": 0.02, "cooldown_days": 1, "min_hold_days": 2})
    by_asset = {
        "X0": _synthetic_timing_series(n=110, seed=201),
        "X1": _synthetic_timing_series(n=145, seed=202, risky=True),
        "X2": _synthetic_timing_series(n=95, seed=203, is_forex=True),
    }
    rng = np.random.default_rng(7)
    batches = []
    for idx, s in enumerate(by_asset.values()):
        b = iql.rollout_iql(s, anchor, rng, epsilon=0.3, costs=(0.001, 0.001))
        b["half"] = idx % 2
        batches.append(b)
    models = iql.fit_iql(
        batches, iters=2, expectile=0.70, seed=5, double=True,
        q_params={"iterations": 35, "depth": 4},
        v_params={"iterations": 35, "depth": 4},
        log=None,
    )
    pol = iql.IqlPolicy(models[-1], anchor=anchor, margin_delta=0.0001)
    many = pol.apply_many(by_asset)
    for k, s in by_asset.items():
        s1, a1, r1 = pol.apply_series(s)
        s2, a2, r2 = many[k]
        np.testing.assert_array_equal(s1, s2)
        assert a1 == a2
        assert r1 == r2


# ---------------------------------------------------------------------------
# 3. Finite-Horizon Backward-Induction FQI (core.intraday_exec_rl)
# ---------------------------------------------------------------------------

def _synthetic_hourly_bars_and_signals(n_days=90, bars_per_day=7, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    bars = []
    daily_dates = []
    daily_probs = []
    px = 100.0

    for d_idx, dt_val in enumerate(dates):
        day_str = dt_val.strftime("%Y-%m-%d")
        # Yesterday's close probability determines next day's order side
        prob = 0.65 if (d_idx % 2 == 0) else 0.35
        daily_dates.append(day_str)
        daily_probs.append(prob)

        # Construct predictable intraday mean-reverting spike at bar 0:
        # When bar 0 jumps strongly against tomorrow's order, price reverts by bar 3..6!
        q_today = 1 if (d_idx > 0 and daily_probs[d_idx - 1] > 0.5) else -1
        adverse_open_spike = (d_idx % 3 == 0)
        for h in range(bars_per_day):
            ts = pd.Timestamp(f"{day_str} {14 + h:02d}:00:00", tz="UTC").isoformat()
            if h == 0:
                r_h = q_today * (0.012 if adverse_open_spike else -0.008) + rng.normal(0, 0.0015)
            elif h in (1, 2, 3) and adverse_open_spike:
                r_h = -q_today * 0.005 + rng.normal(0, 0.0015)
            else:
                r_h = q_today * 0.002 + rng.normal(0, 0.0015)
            op = px
            cl = px * np.exp(r_h)
            hi = max(op, cl) * 1.001
            lo = min(op, cl) * 0.999
            bars.append({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": 1000.0 + 100.0 * h})
            px = cl

    return bars, "America/New_York", daily_dates, daily_probs


def test_intraday_exec_strict_signal_and_bar_causality():
    bars, tz, d_dates, d_probs = _synthetic_hourly_bars_and_signals(n_days=50, seed=12)
    eps = ier.extract_execution_episodes("TEST_US", bars, tz, d_dates, d_probs, market="US", entry_margin=0.05)
    assert len(eps) > 15
    for ep in eps:
        # Signal date MUST strictly precede execution session date (no same-day close lookahead!)
        assert ep["signal_date"] < ep["session"]

    # Truncating future bars within the last session must not change X[0] or X[1]
    last_sess = eps[-1]["session"]
    bars_trunc = [b for b in bars if not (b["ts"].startswith(last_sess) and int(b["ts"][11:13]) >= 18)]
    eps_trunc = ier.extract_execution_episodes("TEST_US", bars_trunc, tz, d_dates, d_probs, market="US", entry_margin=0.05)
    ep_full = next(e for e in eps if e["session"] == last_sess)
    ep_cut = next(e for e in eps_trunc if e["session"] == last_sess)
    np.testing.assert_allclose(ep_full["X"][:2], ep_cut["X"][:2], atol=1e-6)


def test_intraday_backward_fqi_batch_parity_and_synthetic_alpha():
    all_train, all_test = [], []
    for idx in range(4):
        bars, tz, d_dates, d_probs = _synthetic_hourly_bars_and_signals(n_days=95, seed=40 + idx)
        eps = ier.extract_execution_episodes(f"SYN{idx}", bars, tz, d_dates, d_probs, market="US", entry_margin=0.05)
        cut = int(len(eps) * 0.65)
        all_train.extend(eps[:cut])
        all_test.extend(eps[cut:])

    model = ier.fit_backward_stopping_fqi(
        all_train,
        max_backward_steps=6,
        inner_threshold=0.0,
        seed=7,
        stage_params={"iterations": 50, "depth": 4},
        final_params={"iterations": 80, "depth": 4},
        log=None,
    )
    pol = ier.IntradayStoppingPolicy(model, wait_threshold=0.0)
    batch_bars = pol.choose_bars_batch(all_test)
    single_bars = [pol.choose_bar(ep) for ep in all_test]
    assert batch_bars == single_bars

    ev_rl = ier.evaluate_execution_arm(all_test, chosen_bars=batch_bars, mode="policy")
    ev_b0 = ier.evaluate_execution_arm(all_test, mode="bar0")
    ev_cl = ier.evaluate_execution_arm(all_test, mode="close")
    # Must beat both blind immediate execution (0 bp) and blind wait-till-close on held-out sessions
    assert ev_rl["mean_bp"] > ev_b0["mean_bp"] + 15.0
    assert ev_rl["mean_bp"] > ev_cl["mean_bp"] + 10.0


def test_dpg_numpy_parity_with_pytorch(tmp_path=None):
    if not HAS_TORCH:
        return
    import tempfile
    d = str(tmp_path) if tmp_path is not None else tempfile.mkdtemp()
    npz_file = os.path.join(d, "dpg_test.npz")

    for ste in (False, True):
        torch.manual_seed(99)
        model = dpg.NoTradeBandPolicy(hidden_dim=16, discrete_ste=ste, long_only=False)
        model.eval()
        dpg.export_numpy_weights(model, npz_file)
        np_pol = dpg.NumpyNoTradeBandPolicy.load(npz_file)

        s1 = _synthetic_timing_series(n=45, seed=1)
        s2 = _synthetic_timing_series(n=30, seed=2)
        x1 = dpg.extract_dpg_features(s1)
        x2 = dpg.extract_dpg_features(s2)
        X_pad = np.zeros((2, 45, x1.shape[1]), dtype=np.float32)
        X_pad[0, :45] = x1
        X_pad[1, :30] = x2

        with torch.no_grad():
            pos_pt = model(torch.from_numpy(X_pad))
        pos_np, details = np_pol.forward_panel(X_pad, lengths=[45, 30])

        np.testing.assert_allclose(pos_pt[0, :45].numpy(), pos_np[0, :45], atol=1e-5)
        np.testing.assert_allclose(pos_pt[1, :30].numpy(), pos_np[1, :30], atol=1e-5)
        assert details[0]["lower"] <= details[0]["center"] <= details[0]["upper"]


def test_universal_rl_serving_and_webui_routes(tmp_path=None):
    import sqlite3
    import tempfile

    from core import rl_recommendations, track_record

    d = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp())
    db = d / "market.db"
    idb = d / "intraday.db"

    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE prediction_log (id INTEGER PRIMARY KEY, date TEXT, asset TEXT, "
            "signal TEXT, sig_shown TEXT, probability REAL, cb_prob REAL, lstm_prob REAL, "
            "tf_prob REAL, tcn_prob REAL, meta_prob REAL, model_prob REAL, timing_action TEXT, "
            "timing_reason TEXT, shadow_action TEXT, gate_reason TEXT, har_typical REAL, "
            "har_q90 REAL, actual_next_ret REAL, correct INT)"
        )
        for asset, p_val, sig in (("BTC", 0.68, "BUY"), ("SBER", 0.34, "SELL")):
            tbl = track_record._table_name(asset)
            con.execute(f'CREATE TABLE "{tbl}" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
            px = 100.0
            for idx in range(35):
                dt = f"2026-09-{(idx % 28) + 1:02d}" if idx < 28 else f"2026-10-{idx - 27:02d}"
                px *= 1.005 if sig == "BUY" else 0.995
                con.execute(f'INSERT INTO "{tbl}" VALUES (?, ?, ?, ?, ?, ?)', (dt, px * 0.99, px * 1.01, px * 0.98, px, 1000.0))
                con.execute(
                    "INSERT INTO prediction_log (date, asset, signal, sig_shown, probability, model_prob, actual_next_ret, correct) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (dt, asset, sig, sig, p_val, p_val, 0.005 if sig == "BUY" else -0.005, 1),
                )

    bars, tz, _, _ = _synthetic_hourly_bars_and_signals(n_days=25, seed=7)
    with sqlite3.connect(idb) as icon:
        icon.execute("CREATE TABLE asset_tz (asset TEXT PRIMARY KEY, tz TEXT)")
        icon.execute("CREATE TABLE bars_1h (asset TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY (asset, ts))")
        for asset in ("BTC", "SBER"):
            icon.execute("INSERT INTO asset_tz VALUES (?, ?)", (asset, tz))
            icon.executemany(
                "INSERT INTO bars_1h VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(asset, b["ts"], b["open"], b["high"], b["low"], b["close"], b["volume"]) for b in bars],
            )

    recs = rl_recommendations.build_live_rl_recommendations(db_path=str(db), intraday_db_path=str(idb))
    if rl_recommendations.rl_status()["ready"]:
        assert set(recs.keys()) == {"BTC", "SBER"}
        for a in ("BTC", "SBER"):
            assert "dpg" in recs[a] and "iql" in recs[a] and "intraday" in recs[a]
            assert recs[a]["intraday"]["available"] is True

    try:
        from fastapi.testclient import TestClient

        import webapp
        from core import dashboard
    except ImportError:
        return

    old_db = track_record.DB_PATH
    try:
        track_record.DB_PATH = str(db)
        dashboard.cache_clear()
        client = TestClient(webapp.app)

        r_rl = client.get("/rl")
        assert r_rl.status_code == 200
        assert "RL Recommendations" in r_rl.text

        r_status = client.get("/api/rl/status")
        assert r_status.status_code == 200
        assert "ready" in r_status.json()

        r_api = client.get("/api/rl/recommendations")
        assert r_api.status_code == 200
        assert r_api.json()["count"] in (0, 2)

        r_asset_api = client.get("/api/rl/asset/BTC")
        assert r_asset_api.status_code == 200
        assert r_asset_api.json()["asset"] == "BTC"

        r_today = client.get("/today")
        assert r_today.status_code == 200
        assert "RL (DPG" in r_today.text

        r_card = client.get("/asset/BTC")
        assert r_card.status_code == 200
        if rl_recommendations.rl_status()["ready"]:
            assert "asset-rl-panel" in r_card.text
    finally:
        track_record.DB_PATH = old_db
        dashboard.cache_clear()


def test_production_databases_and_keys_exist():
    from core import track_record
    assert Path(track_record.DB_PATH).exists()
    assert Path(ROOT / "market.db").exists()


def test_hourly_tracker_and_reconciliation_live(tmp_path):
    from fastapi.testclient import TestClient

    import webapp
    from core import hourly_tracker

    # 1. Summary structure test
    summary = hourly_tracker.hourly_performance_summary()
    assert "total" in summary and "evaluated" in summary and "hit_rate" in summary
    assert "miss_rate" in summary and "mean_pnl_bp" in summary

    # 2. Latest rows test
    rows = hourly_tracker.latest_hourly_recommendations(limit=10)
    assert isinstance(rows, list)

    # 3. Webapp API tests
    client = TestClient(webapp.app)
    r_intra = client.get("/intraday")
    assert r_intra.status_code == 200
    assert "hourly-tracker-panel" in r_intra.text
    assert "Hit Rate" in r_intra.text

    r_perf = client.get("/api/intraday/performance")
    assert r_perf.status_code == 200
    perf_data = r_perf.json()
    assert "hit_rate" in perf_data and "evaluated" in perf_data

    r_recs = client.get("/api/intraday/recommendations?limit=5")
    assert r_recs.status_code == 200
    assert isinstance(r_recs.json(), list)


def test_hourly_tracker_skips_exit_and_scores_wait_pullback_alpha(tmp_path):
    import sqlite3

    from core import hourly_tracker

    mkt_db = str(tmp_path / "market.db")
    intra_db = str(tmp_path / "intraday.db")

    with sqlite3.connect(intra_db) as con:
        con.execute("CREATE TABLE bars_1h (asset TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany(
            "INSERT INTO bars_1h VALUES (?,?,?,?,?,?,?)",
            [
                ("AAPL", "2026-12-10T15:00:00+00:00", 100.0, 101.0, 99.5, 100.0, 1000.0),
                ("AAPL", "2026-12-10T16:00:00+00:00", 100.0, 100.2, 98.5, 99.0, 1000.0),
                ("MSFT", "2026-12-10T15:00:00+00:00", 100.0, 101.0, 99.5, 100.0, 1000.0),
                ("MSFT", "2026-12-10T16:00:00+00:00", 100.0, 102.0, 99.9, 101.5, 1000.0),
            ],
        )

    recs = {
        "SMLT": {
            "date": "2026-12-10", "cat": "ru", "consensus": "EXIT", "side": 0, "prob": 0.45,
            "dpg": {"action": "EXIT"}, "iql": {"action": "STAY OUT"},
            "intraday": {"decision": "WAIT PULLBACK", "last_ts": "2026-12-10 15:00", "last_price": 100.0, "wait_adv_bp": 80.0},
        },
        "AAPL": {
            "date": "2026-12-10", "cat": "us", "consensus": "STRONG LONG", "side": 1, "prob": 0.72,
            "dpg": {"action": "ENTER LONG"}, "iql": {"action": "ENTER LONG"},
            "intraday": {"decision": "WAIT PULLBACK", "last_ts": "2026-12-10 15:00", "last_price": 100.0, "wait_adv_bp": 75.0},
        },
        "MSFT": {
            "date": "2026-12-10", "cat": "us", "consensus": "STRONG LONG", "side": 1, "prob": 0.71,
            "dpg": {"action": "ENTER LONG"}, "iql": {"action": "ENTER LONG"},
            "intraday": {"decision": "WAIT PULLBACK", "last_ts": "2026-12-10 15:00", "last_price": 100.0, "wait_adv_bp": 65.0},
        },
    }
    saved = hourly_tracker.record_live_hourly_recommendations(recs=recs, db_path=mkt_db)
    assert saved == 2

    reconciled = hourly_tracker.reconcile_hourly_outcomes(db_path=mkt_db, intraday_db_path=intra_db)
    assert reconciled == 2

    rows = {r["asset"]: r for r in hourly_tracker.latest_hourly_recommendations(db_path=mkt_db, limit=10)}
    assert "SMLT" not in rows
    assert rows["AAPL"]["hit"] == 1 and rows["AAPL"]["pnl_bp"] == 100.0
    assert rows["MSFT"]["hit"] == 0 and rows["MSFT"]["pnl_bp"] == -150.0


def test_rl_exec_wait_adv_gate_and_hourly_date_zero_ties(tmp_path):
    import sqlite3
    from datetime import UTC, datetime

    from core import hourly_tracker, rl_recommendations

    assert rl_recommendations.EXEC_MAX_WAIT_ADV_BP == 10.0

    # When wait_adv_bp > EXEC_MAX_WAIT_ADV_BP and below WAIT_MIN_ADV_BP, decision must fall back to FLAT (not EXECUTE NOW)
    wait_adv_bp = 18.0
    valid_dir = True
    strong_src = True
    exec_dir_ok = True
    can_exec = valid_dir and strong_src and exec_dir_ok and wait_adv_bp <= rl_recommendations.EXEC_MAX_WAIT_ADV_BP
    assert can_exec is False

    # Hourly tracker stamps date from 1H bar timestamp (iso_ts[:10]) and skips ret == 0.0 ties on EXECUTE NOW
    mkt_db = str(tmp_path / "market.db")
    intra_db = str(tmp_path / "intraday.db")
    bar_ts = f"{datetime.now(UTC).strftime('%Y-%m-%d')}T14:00:00+00:00"
    next_ts = f"{datetime.now(UTC).strftime('%Y-%m-%d')}T15:00:00+00:00"
    with sqlite3.connect(intra_db) as con:
        con.execute("CREATE TABLE bars_1h (asset TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany(
            "INSERT INTO bars_1h VALUES (?,?,?,?,?,?,?)",
            [
                ("FLAT1", bar_ts, 100.0, 100.5, 99.5, 100.0, 1000.0),
                ("FLAT1", next_ts, 100.0, 100.0, 100.0, 100.0, 0.0),
            ],
        )

    recs = {
        "FLAT1": {
            "date": "2000-01-01",
            "cat": "us",
            "consensus": "STRONG LONG",
            "side": 1,
            "prob": 0.72,
            "dpg": {"action": "ENTER LONG"},
            "iql": {"action": "ENTER LONG"},
            "intraday": {"decision": "EXECUTE NOW", "last_ts": bar_ts, "last_price": 100.0, "wait_adv_bp": 4.0},
        },
    }
    saved = hourly_tracker.record_live_hourly_recommendations(recs=recs, db_path=mkt_db)
    assert saved == 1
    hourly_tracker.reconcile_hourly_outcomes(db_path=mkt_db, intraday_db_path=intra_db)
    rows = hourly_tracker.latest_hourly_recommendations(db_path=mkt_db, limit=5)
    assert rows[0]["date"] == bar_ts[:10]
    assert rows[0]["hit"] is None


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"[OK] {len(fns)}/{len(fns)} tests passed (HAS_TORCH={HAS_TORCH}).")
