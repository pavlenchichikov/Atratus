"""Tests for risk_manager.py - Kelly sizing, circuit breakers, signal gating."""

import json
import os
import sys
import tempfile

import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk_manager import RISK_CONFIG, RiskManager


@pytest.fixture
def rm():
    """Fresh RiskManager with no persisted state."""
    # Temporarily override state path to avoid loading real state
    import risk_manager as rm_mod
    original_path = rm_mod.RISK_STATE_PATH
    rm_mod.RISK_STATE_PATH = os.path.join(tempfile.mkdtemp(), "test_risk_state.json")
    manager = RiskManager(initial_capital=10_000)
    yield manager
    rm_mod.RISK_STATE_PATH = original_path


class TestKellyFraction:
    def test_positive_edge(self, rm):
        size = rm.kelly_fraction(win_rate=0.60, avg_win=0.025, avg_loss=0.012)
        assert size > 0
        assert size <= RISK_CONFIG["max_single_position"]

    def test_no_edge_returns_zero(self, rm):
        # win_rate=0.3 with equal win/loss - negative Kelly
        size = rm.kelly_fraction(win_rate=0.30, avg_win=0.01, avg_loss=0.01)
        assert size == 0.0

    def test_a_high_tail_rank_reduces_size(self, rm):
        size_low = rm.kelly_fraction(win_rate=0.60, tail_rank=0.40)
        size_high = rm.kelly_fraction(win_rate=0.60, tail_rank=0.84)
        assert size_low > size_high
        assert rm.kelly_fraction(win_rate=0.60, tail_rank=None) == size_low

    def test_correlation_reduces_size(self, rm):
        size_0 = rm.kelly_fraction(win_rate=0.60, n_correlated=0)
        size_3 = rm.kelly_fraction(win_rate=0.60, n_correlated=3)
        assert size_0 > size_3

    def test_respects_max_single_position(self, rm):
        size = rm.kelly_fraction(win_rate=0.90, avg_win=0.10, avg_loss=0.001)
        assert size <= RISK_CONFIG["max_single_position"]

    def test_below_min_threshold_returns_zero(self, rm):
        # Very small edge - Kelly below min threshold
        size = rm.kelly_fraction(win_rate=0.505, avg_win=0.005, avg_loss=0.005)
        assert size == 0.0

    def test_invalid_inputs(self, rm):
        assert rm.kelly_fraction(win_rate=0.0) == 0.0
        assert rm.kelly_fraction(win_rate=1.0) == 0.0
        assert rm.kelly_fraction(win_rate=-0.1) == 0.0


class TestCircuitBreakers:
    def test_no_halt_on_fresh_state(self, rm):
        halted, reason = rm.is_trading_halted()
        assert halted is False
        assert reason == ""

    def test_halt_on_max_drawdown(self, rm):
        rm.peak_capital = 10_000
        rm.current_capital = 8_000  # -20% drawdown
        halted, reason = rm.is_trading_halted()
        assert halted is True
        assert "DRAWDOWN" in reason

    def test_halt_on_daily_loss(self, rm):
        rm.daily_start_capital = 10_000
        rm.current_capital = 9_400  # -6% daily loss
        halted, reason = rm.is_trading_halted()
        assert halted is True
        assert "DAILY" in reason

    def test_no_halt_within_limits(self, rm):
        rm.peak_capital = 10_000
        rm.current_capital = 9_600  # -4% drawdown (< 15% halt, < 5% daily)
        rm.daily_start_capital = 10_000
        halted, _ = rm.is_trading_halted()
        assert halted is False


class TestCheckSignal:
    def test_wait_always_approved(self, rm):
        result = rm.check_signal("BTC", "WAIT", confidence=0.5)
        assert result["approved"] is True

    def test_buy_with_good_confidence(self, rm):
        result = rm.check_signal("BTC", "BUY", confidence=0.65)
        assert result["approved"] is True
        assert result["position_size_usd"] > 0

    def test_both_sides_blocked_above_the_hard_rank(self, rm):
        # Kurtosis blocked only BUY; a short is as exposed to a violent week.
        for side in ("BUY", "SELL"):
            conf = 0.65 if side == "BUY" else 0.35
            result = rm.check_signal("BTC", side, confidence=conf, tail_rank=0.95)
            assert result["approved"] is False, side
            assert "TAIL RISK" in result["reason"]
        assert rm.check_signal("BTC", "BUY", confidence=0.65,
                               tail_rank=0.50)["approved"] is True

    def test_buy_blocked_by_drawdown_halt(self, rm):
        rm.peak_capital = 10_000
        rm.current_capital = 8_000
        result = rm.check_signal("BTC", "BUY", confidence=0.65)
        assert result["approved"] is False
        assert "HALTED" in result["reason"]

    def test_sell_signal_processed(self, rm):
        result = rm.check_signal("BTC", "SELL", confidence=0.35)
        # SELL with confidence 0.35 - effective win_rate = 1-0.35 = 0.65
        assert result["approved"] is True


class TestProperties:
    def test_current_drawdown(self, rm):
        rm.peak_capital = 10_000
        rm.current_capital = 9_000
        assert abs(rm.current_drawdown - 0.10) < 0.001

    def test_daily_pnl(self, rm):
        rm.daily_start_capital = 10_000
        rm.current_capital = 10_500
        assert abs(rm.daily_pnl - 0.05) < 0.001

    def test_total_exposure_empty(self, rm):
        assert rm.total_exposure == 0.0

    def test_total_exposure_with_positions(self, rm):
        rm.open_positions = {
            "BTC": {"size_usd": 1000},
            "ETH": {"size_usd": 500},
        }
        assert abs(rm.total_exposure - 0.15) < 0.001

    def test_remaining_capacity(self, rm):
        rm.open_positions = {"BTC": {"size_usd": 2000}}  # 20%
        remaining = rm.remaining_capacity
        assert abs(remaining - 0.10) < 0.001  # 30% - 20% = 10%


class TestManualHalt:
    def test_default_not_halted(self, rm):
        assert rm.manual_halt is False

    def test_manual_halt_blocks_regardless_of_drawdown(self, rm):
        rm.set_manual_halt(True)
        halted, reason = rm.is_trading_halted()
        assert halted is True
        assert "MANUAL HALT" in reason

    def test_manual_halt_persists(self, rm, tmp_path):
        import risk_manager as rm_mod
        rm_mod.RISK_STATE_PATH = str(tmp_path / "risk_state.json")
        rm.set_manual_halt(True)

        rm2 = RiskManager(initial_capital=10000)
        assert rm2.manual_halt is True

    def test_resume_clears_manual_halt(self, rm):
        rm.set_manual_halt(True)
        rm.set_manual_halt(False)
        halted, reason = rm.is_trading_halted()
        assert halted is False
        assert reason == ""


class TestRiskConfigOverride:
    def test_apply_known_key(self):
        import risk_manager as rm_mod
        original = dict(rm_mod.RISK_CONFIG)
        try:
            rm_mod.save_risk_config_override({"max_single_position": 0.2})
            assert rm_mod.RISK_CONFIG["max_single_position"] == 0.2
        finally:
            rm_mod.RISK_CONFIG.clear()
            rm_mod.RISK_CONFIG.update(original)

    def test_unknown_key_rejected(self):
        import risk_manager as rm_mod
        with pytest.raises(ValueError):
            rm_mod.save_risk_config_override({"not_a_real_key": 1.0})

    def test_out_of_bounds_fraction_rejected(self):
        import risk_manager as rm_mod
        with pytest.raises(ValueError):
            rm_mod.save_risk_config_override({"max_portfolio_exposure": 1.5})

    def test_a_tail_rank_outside_0_1_is_rejected(self):
        import risk_manager as rm_mod
        with pytest.raises(ValueError):
            rm_mod.save_risk_config_override({"tail_hard_rank": 5.0})

    def test_directional_tail_storm_and_market_stress_gates(self):
        from risk_manager import RiskManager
        rm = RiskManager(10000.0)
        # Bullish breakout: high overall tail (0.86), low downside (0.20), high upside (0.96)
        # BUY composite = 0.5*0.86 + 0.5*0.20 = 0.53 (approved); SELL composite = 0.91 (blocked)
        buy_res = rm.check_signal("BTC", "BUY", confidence=0.65, tail_rank=0.86,
                                  downside_rank=0.20, upside_rank=0.96)
        sell_res = rm.check_signal("BTC", "SELL", confidence=0.35, tail_rank=0.86,
                                   downside_rank=0.20, upside_rank=0.96)
        assert buy_res["approved"] is True
        assert sell_res["approved"] is False

        # Forward storm_prob elevates composite risk and can trigger hard cap
        storm_res = rm.check_signal("BTC", "BUY", confidence=0.65, tail_rank=0.82, storm_prob=0.95)
        assert storm_res["approved"] is False

        # Systemic market stress (> 0.30) cuts position size by market_stress_scale
        calm = rm.kelly_fraction(win_rate=0.60, tail_rank=0.40, market_stress=0.10)
        stressed = rm.kelly_fraction(win_rate=0.60, tail_rank=0.40, market_stress=0.45)
        assert stressed < calm and stressed > 0.0

    def test_a_renamed_key_in_an_old_override_file_is_ignored(self, tmp_path, monkeypatch):
        import json

        import risk_manager as rm_mod
        path = tmp_path / "override.json"
        path.write_text(json.dumps({"taleb_risk_cap": 5, "kelly_fraction": 0.2}))
        monkeypatch.setattr(rm_mod, "RISK_CONFIG_OVERRIDE_PATH", str(path))
        monkeypatch.setattr(rm_mod, "RISK_CONFIG", dict(rm_mod._DEFAULT_RISK_CONFIG))
        rm_mod._load_risk_config_override()
        assert "taleb_risk_cap" not in rm_mod.RISK_CONFIG
        assert rm_mod.RISK_CONFIG["kelly_fraction"] == 0.2

    def test_persists_to_override_file(self, tmp_path):
        import risk_manager as rm_mod
        original_path = rm_mod.RISK_CONFIG_OVERRIDE_PATH
        original = dict(rm_mod.RISK_CONFIG)
        rm_mod.RISK_CONFIG_OVERRIDE_PATH = str(tmp_path / "risk_config_override.json")
        try:
            rm_mod.save_risk_config_override({"kelly_fraction": 0.5})
            with open(rm_mod.RISK_CONFIG_OVERRIDE_PATH) as f:
                saved = json.load(f)
            assert saved["kelly_fraction"] == 0.5
        finally:
            rm_mod.RISK_CONFIG_OVERRIDE_PATH = original_path
            rm_mod.RISK_CONFIG.clear()
            rm_mod.RISK_CONFIG.update(original)


class TestPersistence:
    def test_save_and_load(self, rm, tmp_path):
        import risk_manager as rm_mod
        rm_mod.RISK_STATE_PATH = str(tmp_path / "risk_state.json")

        rm.current_capital = 9500
        rm.peak_capital = 10000
        rm.open_positions = {"BTC": {"size_usd": 500}}
        rm.save_state()

        rm2 = RiskManager(initial_capital=10000)
        assert rm2.current_capital == 9500
        assert rm2.peak_capital == 10000
        assert "BTC" in rm2.open_positions


class TestGoingLive:
    """The three gaps that stood between the paper book and a real account."""

    def _fresh(self, tmp_path, monkeypatch, **cfg):
        import risk_manager as rm_mod
        monkeypatch.setattr(rm_mod, "RISK_STATE_PATH",
                            str(tmp_path / "risk_state.json"))
        for k, v in cfg.items():
            monkeypatch.setitem(rm_mod.RISK_CONFIG, k, v)
        return rm_mod

    def test_closed_trades_survive_a_restart(self, tmp_path, monkeypatch):
        rm_mod = self._fresh(tmp_path, monkeypatch)
        rm = rm_mod.RiskManager(initial_capital=10_000)
        rm.record_trade("BTC", "BUY", 1_000.0, 100.0)
        rm.close_trade("BTC", 110.0)
        # A fresh process must still see the trade: without this the record of
        # every real fill is lost the moment the web request ends.
        again = rm_mod.RiskManager(initial_capital=10_000)
        assert len(again.trade_history) == 1
        assert again.trade_history[0]["asset"] == "BTC"

    def test_fees_are_charged_on_both_sides(self, tmp_path, monkeypatch):
        rm_mod = self._fresh(tmp_path, monkeypatch, fee_rate=0.001)
        rm = rm_mod.RiskManager(initial_capital=10_000)
        rm.record_trade("BTC", "BUY", 1_000.0, 100.0)
        pnl = rm.close_trade("BTC", 110.0)
        # gross 100.0, minus 0.1 percent of 1000 on entry and on exit
        assert abs(pnl - (100.0 - 2.0)) < 1e-9
        assert abs(rm.trade_history[0]["fee"] - 2.0) < 1e-9

    def test_zero_fee_rate_keeps_the_old_arithmetic(self, tmp_path, monkeypatch):
        rm_mod = self._fresh(tmp_path, monkeypatch, fee_rate=0.0)
        rm = rm_mod.RiskManager(initial_capital=10_000)
        rm.record_trade("BTC", "BUY", 1_000.0, 100.0)
        assert abs(rm.close_trade("BTC", 110.0) - 100.0) < 1e-9

    def test_configured_equity_restarts_a_stale_book(self, tmp_path, monkeypatch):
        rm_mod = self._fresh(tmp_path, monkeypatch, equity=0.0)
        stale = rm_mod.RiskManager(initial_capital=10_000)
        stale.current_capital = 1_483_142.0      # the leftover paper balance
        stale.peak_capital = 1_483_142.0
        stale.save_state()

        monkeypatch.setitem(rm_mod.RISK_CONFIG, "equity", 200_000.0)
        live = rm_mod.RiskManager()
        # Sizing a real trade off a stale paper balance is the failure this
        # guards: the book restarts from the real, configured account size.
        assert live.current_capital == 200_000.0
        assert live.peak_capital == 200_000.0
        assert os.path.exists(str(tmp_path / "risk_state.pre_equity.json"))

    def test_unchanged_equity_keeps_the_running_book(self, tmp_path, monkeypatch):
        rm_mod = self._fresh(tmp_path, monkeypatch, equity=200_000.0)
        first = rm_mod.RiskManager()
        first.current_capital = 205_000.0
        first.save_state()
        again = rm_mod.RiskManager()
        assert again.current_capital == 205_000.0   # profit is not wiped


class TestRiskEngineUpgrades:
    """Tests for MTM drawdown/halts, portfolio heat, sector/net caps, vol targeting, and VaR/CVaR."""

    def test_mtm_unrealized_drawdown_triggers_halt(self, rm):
        rm.record_trade("BTC", "BUY", 5_000.0, 100.0, stop_price=90.0)
        # Before MTM, realized drawdown is 0
        assert rm.current_drawdown == 0.0
        assert not rm.is_trading_halted()[0]
        # Price drops 35% -> unrealized loss = -$1,750 (-17.5% of $10,000) > 15% halt
        rm.mark_to_market({"BTC": 65.0})
        assert abs(rm.unrealized_pnl() - (-1_750.0)) < 1e-6
        assert rm.current_drawdown >= 0.15
        halted, reason = rm.is_trading_halted()
        assert halted
        assert "MAX DRAWDOWN" in reason

    def test_dynamic_drawdown_scaling_tiers(self, rm):
        assert rm.drawdown_scale == 1.0
        rm.current_capital = 9_400.0  # 6% DD -> tier 1 (0.75)
        assert rm.drawdown_scale == 0.75
        rm.current_capital = 8_900.0  # 11% DD -> tier 2 (0.50)
        assert rm.drawdown_scale == 0.50
        rm.current_capital = 8_400.0  # 16% DD -> halted (0.0)
        assert rm.drawdown_scale == 0.0

    def test_portfolio_heat_and_sector_and_net_caps(self, rm):
        # Open $1,500 BTC long with 40% stop distance -> heat = 6.0% (hits 6% heat cap)
        rm.record_trade("BTC", "BUY", 1_500.0, 100.0, stop_price=60.0, sector="crypto")
        assert abs(rm.portfolio_heat - 0.06) < 1e-6
        assert rm.remaining_heat == 0.0
        res = rm.check_signal("ETH", "BUY", confidence=0.70, stop_distance_pct=0.05, asset_sector="crypto")
        assert not res["approved"]
        assert "HEAT" in res["reason"] or "SECTOR" in res["reason"]

    def test_volatility_target_sizing_cap(self, rm):
        # High-vol asset (100% ann vol) vs 15% target -> vol cap = 15% (further clipped by max_single_position 10%)
        # Very high-vol asset (300% ann vol) -> vol cap = 5%
        s_hi = rm.kelly_fraction(win_rate=0.75, asset_vol_annual=3.0)
        s_lo = rm.kelly_fraction(win_rate=0.75, asset_vol_annual=0.20)
        assert s_hi <= 0.05 + 1e-9
        assert s_hi < s_lo

    def test_correlated_assets_counts_only_open_same_direction(self, rm):
        # Empty book: passing correlated_assets should NOT penalize sizing
        s_empty = rm.check_signal("BTC", "BUY", confidence=0.65, correlated_assets=["ETH", "SOL"])["position_size_pct"]
        # Open ETH in SAME direction -> should penalize
        rm.record_trade("ETH", "BUY", 500.0, 100.0)
        s_same = rm.check_signal("BTC", "BUY", confidence=0.65, correlated_assets=["ETH", "SOL"])["position_size_pct"]
        assert s_same < s_empty

    def test_sync_from_fills_merges_without_persisting_fill(self, rm):
        fills = {"GOLD": {"side": "BUY", "qty": 2.0, "price": 500.0, "entry_date": "2026-11-20"}}
        merged = rm.sync_from_fills(fills, stops={"GOLD": 480.0})
        assert merged == 1
        assert "GOLD" in rm.open_positions
        assert rm.open_positions["GOLD"]["source"] == "fill"
        assert rm.total_exposure == pytest.approx(0.10, abs=1e-6)
        rm.save_state()
        # Reloading disk state should NOT duplicate broker fills into risk_state.json
        rm2 = RiskManager(initial_capital=10_000)
        assert "GOLD" not in rm2.open_positions

    def test_compute_portfolio_var_and_crisis_stress(self, rm):
        import numpy as np
        rng = np.random.default_rng(42)
        r_a = rng.normal(0.0, 0.02, 100).tolist()
        r_b = (-0.5 * np.array(r_a) + rng.normal(0.0, 0.015, 100)).tolist()
        rm.record_trade("BTC", "BUY", 1_000.0, 100.0)
        rm.record_trade("GOLD", "BUY", 1_000.0, 100.0)
        vm = rm.compute_portfolio_var({"BTC": r_a, "GOLD": r_b}, horizon_days=5)
        assert vm["n_assets"] == 2
        assert vm["var_99_1d_pct"] >= vm["var_95_1d_pct"] > 0.0
        assert vm["cvar_99_1d_pct"] >= vm["var_99_1d_pct"]
        assert vm["stress_corr1_1d_pct"] >= vm["var_99_1d_pct"]
        assert vm["diversification_ratio"] > 1.0
