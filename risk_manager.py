"""Risk management: Kelly criterion, position and loss limits, drawdown stops."""

import json
import logging
import os
from datetime import date, datetime

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RISK_STATE_PATH = os.path.join(BASE_DIR, "models", "risk_state.json")
RISK_CONFIG_OVERRIDE_PATH = os.path.join(BASE_DIR, "models", "risk_config_override.json")

# -- Risk configuration --------------------------------------------------------
RISK_CONFIG = {
    # Position limits
    "max_portfolio_exposure": 0.30,   # Max 30 % of capital deployed at once
    "max_single_position":    0.10,   # Max 10 % per single trade
    # Circuit breakers
    "max_daily_loss":         0.05,   # Halt trading if today's loss > 5 %
    "max_drawdown_halt":      0.15,   # Halt if drawdown from peak > 15 %
    # Kelly tuning
    "kelly_fraction":         0.25,   # Fractional Kelly (quarter-Kelly)
    "min_kelly_threshold":    0.005,  # Ignore signals with Kelly < 0.5 %
    # Manual-execution sizing (core/levels.py). equity is the real account the
    # level sheet sizes against; 0 means unset, and the sheet then shows
    # percentages instead of money.
    "equity":                 0.0,
    "risk_per_trade":         0.01,   # 1 % of equity risked to the stop
    "fee_rate":               0.0,    # commission + spread per side, fraction
    # Risk adjustments
    # Tail risk: core.features.tail_rank, where today's volatility sits in the
    # asset's own history (0-1). The two cuts keep the share of days the old
    # kurtosis caps touched (about 30% and 16%), so what changed is WHICH days.
    "tail_soft_rank":         0.70,   # size shrinks above this rank
    "tail_hard_rank":         0.85,   # no new entry, either side, above this
    "market_stress_threshold": 0.30,  # systemic stress trigger (share of universe > 0.85)
    "market_stress_scale":    0.50,   # size & exposure multiplier during systemic stress
    "correlation_penalty":    0.15,   # Size reduction per correlated open position
    # Default trade expectations (used when historical stats are unavailable)
    "default_avg_win":        0.025,  # 2.5 % average winning trade
    "default_avg_loss":       0.012,  # 1.2 % average losing trade
}

# Snapshot taken before any override is applied, so save_risk_config_override
# always validates against the code's real defaults, not a previous override.
_DEFAULT_RISK_CONFIG = dict(RISK_CONFIG)

# Keys expressed as a fraction (0-1); everything else just needs to be >= 0.
_FRACTION_KEYS = {
    "max_portfolio_exposure", "max_single_position", "max_daily_loss",
    "max_drawdown_halt", "kelly_fraction", "min_kelly_threshold",
    "correlation_penalty", "default_avg_win", "default_avg_loss",
    "risk_per_trade", "fee_rate", "tail_soft_rank", "tail_hard_rank",
    "market_stress_threshold", "market_stress_scale",
}


def _load_risk_config_override() -> None:
    if not os.path.exists(RISK_CONFIG_OVERRIDE_PATH):
        return
    try:
        with open(RISK_CONFIG_OVERRIDE_PATH, encoding="utf-8") as fh:
            override = json.load(fh)
        # Only keys the code still has: an override written before a key was
        # renamed would otherwise sit in RISK_CONFIG looking like a live limit.
        RISK_CONFIG.update({k: v for k, v in override.items()
                            if k in _DEFAULT_RISK_CONFIG})
    except Exception as exc:
        logger.warning("Could not load risk config override: %s", exc)


def save_risk_config_override(updates: dict) -> None:
    """Validate and apply risk-limit overrides, then persist them to disk.

    Raises ValueError (caller maps this to an HTTP 400) on an unknown key or
    an out-of-range value; nothing is mutated until the whole batch validates.
    """
    for key, value in updates.items():
        if key not in _DEFAULT_RISK_CONFIG:
            raise ValueError(f"Unknown risk config key: {key}")
        value = float(value)
        if key in _FRACTION_KEYS and not (0.0 <= value <= 1.0):
            raise ValueError(f"{key} must be between 0 and 1, got {value}")
        if key not in _FRACTION_KEYS and value < 0.0:
            raise ValueError(f"{key} must be >= 0, got {value}")

    RISK_CONFIG.update(updates)

    existing = {}
    if os.path.exists(RISK_CONFIG_OVERRIDE_PATH):
        try:
            with open(RISK_CONFIG_OVERRIDE_PATH, encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception:
            existing = {}
    existing.update(updates)
    os.makedirs(os.path.dirname(RISK_CONFIG_OVERRIDE_PATH), exist_ok=True)
    with open(RISK_CONFIG_OVERRIDE_PATH, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)


_load_risk_config_override()


class RiskManager:
    """
    Manages position sizing, portfolio exposure, and trading halt conditions.

    Usage::

        rm = RiskManager(initial_capital=10_000)
        result = rm.check_signal("BTC", "BUY", confidence=0.62, tail_rank=0.40)
        if result["approved"]:
            print(f"Trade size: ${result['position_size_usd']:.2f}")
    """

    def __init__(self, initial_capital: float | None = None):
        # RISK_CONFIG["equity"] is the real account this book represents. It is
        # the single capital number: core/levels.py sizes from current_capital,
        # which starts here, so a trade cannot be sized off one figure while the
        # drawdown halt watches another.
        if initial_capital is None:
            initial_capital = RISK_CONFIG.get("equity") or 10_000.0
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.peak_capital = initial_capital
        self.daily_start_capital = initial_capital
        self.daily_start_date: str = date.today().isoformat()
        # {asset: {"size_usd": float, "entry_price": float, "direction": str}}
        self.open_positions: dict = {}
        self.trade_history: list = []
        self.manual_halt: bool = False
        self._load_state()

    # -- Persistence -----------------------------------------------------------

    def _load_state(self) -> None:
        if not os.path.exists(RISK_STATE_PATH):
            return
        try:
            with open(RISK_STATE_PATH, encoding="utf-8") as fh:
                state = json.load(fh)
            if self._equity_changed(state):
                return
            self.current_capital = float(state.get("current_capital", self.initial_capital))
            self.peak_capital = float(state.get("peak_capital", self.initial_capital))
            self.daily_start_capital = float(state.get("daily_start_capital", self.initial_capital))
            self.daily_start_date = state.get("daily_start_date", date.today().isoformat())
            self.open_positions = state.get("open_positions", {})
            self.trade_history = state.get("trade_history", [])
            self.manual_halt = bool(state.get("manual_halt", False))
            # Reset daily stats if it's a new day
            if self.daily_start_date != date.today().isoformat():
                self.daily_start_capital = self.current_capital
                self.daily_start_date = date.today().isoformat()
            logger.info("Risk state loaded: capital=%.2f, drawdown=%.2f%%",
                        self.current_capital, self.current_drawdown * 100)
        except Exception as exc:
            logger.warning("Could not load risk state: %s", exc)

    def _equity_changed(self, state) -> bool:
        """True when the configured equity no longer matches the book on disk,
        in which case the book restarts from the configured number.

        The stored balance is whatever the paper experiments left behind. Sizing
        a real trade off that number is the failure this prevents. The old file
        is copied aside first, because a balance is not something to overwrite
        on a guess.
        """
        if not RISK_CONFIG.get("equity"):
            return False
        stored = state.get("initial_capital")
        if stored is not None and abs(float(stored) - self.initial_capital) < 1e-9:
            return False
        backup = os.path.splitext(RISK_STATE_PATH)[0] + ".pre_equity.json"
        try:
            with open(backup, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2)
        except Exception as exc:
            logger.warning("Could not back up the previous risk state: %s", exc)
        logger.info("Equity set to %.2f: risk book restarted, previous state in %s",
                    self.initial_capital, backup)
        return True

    def save_state(self) -> None:
        os.makedirs(os.path.dirname(RISK_STATE_PATH), exist_ok=True)
        state = {
            "initial_capital":     self.initial_capital,
            "current_capital":     self.current_capital,
            "peak_capital":        self.peak_capital,
            "daily_start_capital": self.daily_start_capital,
            "daily_start_date":    self.daily_start_date,
            "open_positions":      self.open_positions,
            # Closed trades belong on disk: a webapp request builds a fresh
            # RiskManager, so an unsaved history means every real fill is gone
            # the moment the response is sent, and the drawdown behind a halt
            # can never be audited.
            "trade_history":       self.trade_history,
            "manual_halt":         self.manual_halt,
            "last_updated":        datetime.now().isoformat(),
        }
        try:
            with open(RISK_STATE_PATH, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2)
        except Exception as exc:
            logger.error("Could not save risk state: %s", exc)

    # -- Read-only properties --------------------------------------------------

    @property
    def current_drawdown(self) -> float:
        """Fraction of capital lost from all-time peak (0-1)."""
        if self.peak_capital <= 0:
            return 0.0
        return max(0.0, (self.peak_capital - self.current_capital) / self.peak_capital)

    @property
    def daily_pnl(self) -> float:
        """Today's P&L as a fraction of the day-start capital."""
        if self.daily_start_capital <= 0:
            return 0.0
        return (self.current_capital - self.daily_start_capital) / self.daily_start_capital

    @property
    def total_exposure(self) -> float:
        """Fraction of current capital currently deployed."""
        deployed = sum(p.get("size_usd", 0.0) for p in self.open_positions.values())
        return deployed / max(self.current_capital, 1.0)

    @property
    def remaining_capacity(self) -> float:
        """How much more exposure is allowed before hitting the portfolio limit."""
        return max(0.0, RISK_CONFIG["max_portfolio_exposure"] - self.total_exposure)

    # -- Circuit breakers -----------------------------------------------------

    def set_manual_halt(self, value: bool) -> None:
        """Set or clear the manual halt flag (persists immediately)."""
        self.manual_halt = value
        self.save_state()

    def is_trading_halted(self) -> tuple:
        """
        Returns (halted: bool, reason: str).
        If halted is True, no new trades should be opened.
        """
        if self.manual_halt:
            return True, "MANUAL HALT - resume from the dashboard"
        if self.current_drawdown >= RISK_CONFIG["max_drawdown_halt"]:
            return True, (f"MAX DRAWDOWN REACHED "
                          f"({self.current_drawdown:.1%} >= "
                          f"{RISK_CONFIG['max_drawdown_halt']:.0%})")
        if self.daily_pnl <= -RISK_CONFIG["max_daily_loss"]:
            return True, (f"DAILY LOSS LIMIT HIT "
                          f"({self.daily_pnl:.1%} <= "
                          f"-{RISK_CONFIG['max_daily_loss']:.0%})")
        return False, ""

    # -- Kelly Criterion -------------------------------------------------------

    def kelly_fraction(
        self,
        win_rate: float,
        avg_win: float | None = None,
        avg_loss: float | None = None,
        tail_rank: float | None = None,
        n_correlated: int = 0,
        market_stress: float | None = None,
    ) -> float:
        """
        Compute the recommended position size as a fraction of current capital.

        Formula: Kelly = (p*b - q) / b   where b = avg_win / avg_loss
        Then applies:
          - Fractional Kelly  (x kelly_fraction)
          - Tail penalty (linear shrink above the soft rank, floor 25%)
          - Systemic market-stress scaling when broad universe stress exceeds threshold
          - Correlation penalty (linear reduction per correlated position)
          - Hard cap at max_single_position and remaining_capacity

        Returns 0.0 if the edge is negative or position is too small.
        """
        avg_win = avg_win or RISK_CONFIG["default_avg_win"]
        avg_loss = avg_loss or RISK_CONFIG["default_avg_loss"]

        if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
            return 0.0

        p = win_rate
        q = 1.0 - p
        b = avg_win / avg_loss

        kelly_full = (p * b - q) / b
        if kelly_full <= 0:
            return 0.0

        # 1. Fractional Kelly (quarter-Kelly by default)
        size = kelly_full * RISK_CONFIG["kelly_fraction"]

        # 2. Tail penalty - from full size at the soft rank down to a quarter at
        # the top of the asset's own history
        soft = RISK_CONFIG["tail_soft_rank"]
        if tail_rank is not None and tail_rank > soft and soft < 1.0:
            size *= max(0.25, 1.0 - 0.75 * (tail_rank - soft) / (1.0 - soft))

        # 2b. Systemic market stress throttle: shrink size & effective exposure cap
        stress_thr = RISK_CONFIG["market_stress_threshold"]
        stress_mult = 1.0
        if market_stress is not None and market_stress > stress_thr:
            stress_mult = max(0.1, float(RISK_CONFIG["market_stress_scale"]))
            size *= stress_mult

        # 3. Correlation penalty - each correlated open position reduces size
        if n_correlated > 0:
            size *= max(0.1, 1.0 - n_correlated * RISK_CONFIG["correlation_penalty"])

        # 4. Hard caps (exposure cap also tightens under systemic market stress)
        eff_max_exp = RISK_CONFIG["max_portfolio_exposure"] * stress_mult
        eff_rem = max(0.0, eff_max_exp - self.total_exposure)
        size = min(size, RISK_CONFIG["max_single_position"] * stress_mult, eff_rem)

        if size < RISK_CONFIG["min_kelly_threshold"]:
            return 0.0

        return size

    # -- Main signal check -----------------------------------------------------

    def check_signal(
        self,
        asset: str,
        signal: str,          # "BUY" | "SELL" | "WAIT"
        confidence: float,    # model probability (0-1)
        tail_rank: float | None = None,
        n_correlated: int = 0,
        win_rate: float | None = None,
        avg_win: float | None = None,
        avg_loss: float | None = None,
        storm_prob: float | None = None,
        downside_rank: float | None = None,
        upside_rank: float | None = None,
        market_stress: float | None = None,
    ) -> dict:
        """
        Full risk gate for a trading signal.

        Returns a dict::

            {
                "approved":           bool,
                "reason":             str,
                "position_size_pct":  float,   # fraction of capital
                "position_size_usd":  float,
                "kelly_raw":          float,   # before caps
                "drawdown":           float,
                "daily_pnl":          float,
            }
        """
        result = {
            "approved": False,
            "reason": "",
            "position_size_pct": 0.0,
            "position_size_usd": 0.0,
            "kelly_raw": 0.0,
            "drawdown": self.current_drawdown,
            "daily_pnl": self.daily_pnl,
        }

        # Always allow WAIT
        if signal == "WAIT":
            result["approved"] = True
            result["reason"] = "WAIT - no capital required"
            return result

        # Circuit breaker
        halted, halt_reason = self.is_trading_halted()
        if halted:
            result["reason"] = f"TRADING HALTED - {halt_reason}"
            return result

        # Combine directional tail rank (downside for BUY, upside for SELL)
        # with forward vol_regime storm probability when provided.
        from core.features import composite_tail_risk
        eff_tail = composite_tail_risk(
            tail_rank, storm_prob=storm_prob, side=signal,
            downside_rank=downside_rank, upside_rank=upside_rank,
        )

        # No new entry in the top of the asset's own volatility history.
        if eff_tail is not None and eff_tail > RISK_CONFIG["tail_hard_rank"]:
            result["reason"] = (f"HIGH TAIL RISK - composite tail risk at "
                                f"{eff_tail:.0%} > cap {RISK_CONFIG['tail_hard_rank']:.0%}")
            return result

        # Map signal to win_rate
        effective_wr = win_rate if win_rate is not None else (
            confidence if signal == "BUY" else (1.0 - confidence)
        )

        # Kelly sizing
        size_pct = self.kelly_fraction(
            win_rate=effective_wr,
            avg_win=avg_win,
            avg_loss=avg_loss,
            tail_rank=eff_tail,
            n_correlated=n_correlated,
            market_stress=market_stress,
        )

        # Compute raw Kelly for reporting (no caps)
        avg_w = avg_win or RISK_CONFIG["default_avg_win"]
        avg_l = avg_loss or RISK_CONFIG["default_avg_loss"]
        b = avg_w / avg_l
        p, q = effective_wr, 1.0 - effective_wr
        result["kelly_raw"] = max(0.0, (p * b - q) / b)

        if size_pct < RISK_CONFIG["min_kelly_threshold"]:
            result["reason"] = (f"Edge too small - Kelly={size_pct:.2%} "
                                f"< min={RISK_CONFIG['min_kelly_threshold']:.2%}")
            return result

        result["approved"] = True
        result["position_size_pct"] = size_pct
        result["position_size_usd"] = self.current_capital * size_pct
        result["reason"] = (
            f"APPROVED - Kelly={size_pct:.1%}, "
            f"Capital=${self.current_capital:,.0f}, "
            f"DD={self.current_drawdown:.1%}"
        )
        return result

    # -- Trade lifecycle -------------------------------------------------------

    def record_trade(
        self,
        asset: str,
        direction: str,    # "BUY" | "SELL"
        size_usd: float,
        entry_price: float,
    ) -> None:
        """Register an opened position."""
        self.open_positions[asset] = {
            "size_usd":    size_usd,
            "direction":   direction,
            "entry_price": entry_price,
            "entry_ts":    datetime.now().isoformat(),
        }
        self.save_state()

    def close_trade(self, asset: str, exit_price: float) -> float:
        """
        Close a position and update capital.
        Returns the realised P&L in dollars.
        """
        pos = self.open_positions.pop(asset, None)
        if pos is None:
            return 0.0

        entry = pos["entry_price"]
        size = pos["size_usd"]
        direction = pos.get("direction", "BUY")

        ret = (exit_price - entry) / entry if direction == "BUY" else (entry - exit_price) / entry
        # Charged on both sides, because a round trip pays to get in and to get
        # out. On daily holding periods this is the difference between a live
        # edge and a backtest one; the default of 0 keeps old numbers unchanged.
        fee = size * RISK_CONFIG["fee_rate"] * 2
        pnl = size * ret - fee

        self.current_capital += pnl
        self.peak_capital = max(self.peak_capital, self.current_capital)

        self.trade_history.append({
            "asset":       asset,
            "direction":   direction,
            "entry_price": entry,
            "exit_price":  exit_price,
            "size_usd":    size,
            "fee":         fee,
            "pnl":         pnl,
            "closed_ts":   datetime.now().isoformat(),
        })
        self.save_state()
        return pnl

    # -- Summary ---------------------------------------------------------------

    def get_summary(self) -> dict:
        """Return a snapshot of the current risk state."""
        halted, halt_reason = self.is_trading_halted()
        return {
            "current_capital":   self.current_capital,
            "initial_capital":   self.initial_capital,
            "peak_capital":      self.peak_capital,
            "total_return_pct":  (self.current_capital - self.initial_capital) / self.initial_capital * 100,
            "current_drawdown":  self.current_drawdown,
            "daily_pnl":         self.daily_pnl,
            "total_exposure":    self.total_exposure,
            "remaining_capacity": self.remaining_capacity,
            "open_positions":    len(self.open_positions),
            "trading_halted":    halted,
            "halt_reason":       halt_reason,
        }

    def print_summary(self) -> None:
        s = self.get_summary()
        print("\n" + "="*55)
        print("  RISK MANAGER STATUS")
        print("="*55)
        print(f"  Capital:      ${s['current_capital']:>12,.2f}")
        print(f"  Total Return: {s['total_return_pct']:>+11.2f}%")
        print(f"  Drawdown:     {s['current_drawdown']:>11.1%}")
        print(f"  Daily P&L:    {s['daily_pnl']:>+11.1%}")
        print(f"  Exposure:     {s['total_exposure']:>11.1%} / {RISK_CONFIG['max_portfolio_exposure']:.0%}")
        print(f"  Open Pos.:    {s['open_positions']:>12}")
        status = "[HALTED]" if s["trading_halted"] else "[ACTIVE]"
        print(f"  Status:       {status}")
        if s["trading_halted"]:
            print(f"  Reason:       {s['halt_reason']}")
        print("="*55)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rm = RiskManager(initial_capital=10_000)
    rm.print_summary()

    # Demo checks
    for asset, conf, tail in [("BTC", 0.62, 0.40), ("ETH", 0.58, 0.95), ("GOLD", 0.54, 0.75)]:
        res = rm.check_signal(asset, "BUY", confidence=conf, tail_rank=tail)
        status = "[OK]" if res["approved"] else "[NO]"
        print(f"{status} {asset:<6} conf={conf:.0%} tail={tail:.0%} - "
              f"size={res['position_size_pct']:.1%} (${res['position_size_usd']:,.0f}) | {res['reason']}")
