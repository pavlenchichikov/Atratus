"""Risk management: Kelly criterion, position and loss limits, drawdown stops."""

import json
import logging
import math
import os
from datetime import date, datetime

import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RISK_STATE_PATH = os.path.join(BASE_DIR, "models", "risk_state.json")
RISK_CONFIG_OVERRIDE_PATH = os.path.join(BASE_DIR, "models", "risk_config_override.json")

# Realistic per-side commission + spread schedule by asset class (reference).
ASSET_CLASS_FEE_RATES = {
    "crypto":    0.0010,
    "stocks":    0.0005,
    "etf":       0.0003,
    "moex":      0.0005,
    "fx":        0.0002,
    "commodity": 0.0003,
    "other":     0.0005,
}


def _atomic_write_json(path: str, payload: dict) -> None:
    """Write JSON atomically via temp file + os.replace to prevent partial writes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, path)


def _infer_asset_sector(asset: str) -> str:
    """Best-effort asset class / sector lookup without hard-failing when config is absent."""
    try:
        from config import asset_class
        cls = asset_class(asset)
        if cls:
            return str(cls).lower()
    except Exception:
        pass
    return "other"


def schedule_fee_rate(asset: str) -> float:
    """Return per-side fee rate for an asset: explicit RISK_CONFIG override or class schedule."""
    explicit = float(RISK_CONFIG.get("fee_rate", 0.0) or 0.0)
    if explicit > 0.0:
        return explicit
    return ASSET_CLASS_FEE_RATES.get(_infer_asset_sector(asset), 0.0005)


# -- Risk configuration --------------------------------------------------------
RISK_CONFIG = {
    # Position limits
    "max_portfolio_exposure": 0.30,   # Max 30 % of capital deployed at once (gross)
    "max_single_position":    0.10,   # Max 10 % per single trade
    "max_portfolio_heat":     0.06,   # Max 6 % aggregate stop-distance risk across open book
    "max_sector_exposure":    0.15,   # Max 15 % gross exposure in one asset class / sector
    "max_net_exposure":       0.25,   # Max 25 % net directional exposure |long - short|
    # Circuit breakers & dynamic drawdown scaling
    "max_daily_loss":         0.05,   # Halt trading if today's loss > 5 %
    "max_drawdown_halt":      0.15,   # Halt if drawdown from peak > 15 %
    "dd_scale_tier1":         0.05,   # Drawdown >= 5 % -> scale sizing x0.75
    "dd_scale_tier2":         0.10,   # Drawdown >= 10 % -> scale sizing x0.50
    # Kelly & volatility targeting
    "kelly_fraction":         0.25,   # Fractional Kelly (quarter-Kelly)
    "min_kelly_threshold":    0.005,  # Ignore signals with Kelly < 0.5 %
    "target_annual_vol":      0.15,   # 15 % annualized vol target for vol-scaled sizing
    "var_confidence":         0.95,   # Confidence level for portfolio VaR / CVaR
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
    "max_portfolio_exposure", "max_single_position", "max_portfolio_heat",
    "max_sector_exposure", "max_net_exposure",
    "max_daily_loss", "max_drawdown_halt", "dd_scale_tier1", "dd_scale_tier2",
    "kelly_fraction", "min_kelly_threshold", "target_annual_vol", "var_confidence",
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
    _atomic_write_json(RISK_CONFIG_OVERRIDE_PATH, existing)


_load_risk_config_override()


class RiskManager:
    """
    Manages position sizing, portfolio exposure, risk budgets, VaR/CVaR,
    mark-to-market equity, and trading halt conditions.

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
        # {asset: {"size_usd": float, "entry_price": float, "direction": str, ...}}
        self.open_positions: dict = {}
        self.trade_history: list = []
        self.manual_halt: bool = False
        # Live mark-to-market prices {asset: latest_price} (in-memory, non-persisted)
        self._mtm_prices: dict[str, float] = {}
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
        # Only persist book-native positions (in-memory synced broker fills live in market.db)
        persisted_positions = {
            a: p for a, p in self.open_positions.items()
            if p.get("source") != "fill"
        }
        state = {
            "initial_capital":     self.initial_capital,
            "current_capital":     self.current_capital,
            "peak_capital":        self.peak_capital,
            "daily_start_capital": self.daily_start_capital,
            "daily_start_date":    self.daily_start_date,
            "open_positions":      persisted_positions,
            # Closed trades belong on disk: a webapp request builds a fresh
            # RiskManager, so an unsaved history means every real fill is gone
            # the moment the response is sent, and the drawdown behind a halt
            # can never be audited.
            "trade_history":       self.trade_history,
            "manual_halt":         self.manual_halt,
            "last_updated":        datetime.now().isoformat(),
        }
        try:
            _atomic_write_json(RISK_STATE_PATH, state)
        except Exception as exc:
            logger.error("Could not save risk state: %s", exc)

    # -- Live fills sync & Mark-to-Market --------------------------------------

    def sync_from_fills(
        self,
        fills_dict: dict[str, dict] | None = None,
        stops: dict[str, float] | None = None,
    ) -> int:
        """Merge open broker fills (core.fills.open_fills) into the live position view.

        Existing manual risk_state positions take precedence if an asset is in both;
        fills not in risk_state are attached with ``source='fill'`` so exposure,
        heat, VaR, and mark-to-market drawdown reflect actual broker holdings.
        Returns the number of fills merged.
        """
        if fills_dict is None:
            try:
                from core import fills as fills_mod
                fills_dict = fills_mod.open_fills()
            except Exception:
                fills_dict = {}
        merged = 0
        stops = stops or {}
        for asset, f in (fills_dict or {}).items():
            if asset in self.open_positions:
                if asset in stops and not self.open_positions[asset].get("stop_price"):
                    self.open_positions[asset]["stop_price"] = float(stops[asset])
                continue
            price = float(f.get("price") or 0.0)
            qty = float(f.get("qty") or 0.0)
            size_usd = price * qty
            if size_usd <= 0:
                continue
            self.open_positions[asset] = {
                "size_usd":    size_usd,
                "direction":   str(f.get("side") or "BUY").upper(),
                "entry_price": price,
                "entry_ts":    str(f.get("entry_date") or ""),
                "stop_price":  float(stops[asset]) if stops.get(asset) else None,
                "sector":      _infer_asset_sector(asset),
                "source":      "fill",
            }
            merged += 1
        return merged

    def unrealized_pnl(self, prices: dict[str, float] | None = None) -> float:
        """Mark-to-market unrealized P&L in dollars across open positions."""
        px_map = prices if prices is not None else self._mtm_prices
        if not px_map or not self.open_positions:
            return 0.0
        total = 0.0
        for asset, pos in self.open_positions.items():
            price = px_map.get(asset)
            entry = pos.get("entry_price")
            size = float(pos.get("size_usd") or 0.0)
            if not price or not entry or entry <= 0 or size <= 0:
                continue
            direction = str(pos.get("direction", "BUY")).upper()
            ret = (price - entry) / entry if direction == "BUY" else (entry - price) / entry
            total += size * ret
        return total

    def mark_to_market(self, prices: dict[str, float]) -> dict:
        """Attach live prices for MTM equity, drawdown, daily P&L, and circuit breakers."""
        self._mtm_prices = {k: float(v) for k, v in (prices or {}).items() if v is not None and v > 0}
        unreal = self.unrealized_pnl()
        eff_eq = self.effective_capital
        self.peak_capital = max(self.peak_capital, eff_eq)
        return {
            "unrealized_pnl":    unreal,
            "effective_capital": eff_eq,
            "mtm_drawdown":      self.current_drawdown,
            "mtm_daily_pnl":     self.daily_pnl,
            "drawdown_scale":    self.drawdown_scale,
        }

    # -- Read-only properties --------------------------------------------------

    @property
    def effective_capital(self) -> float:
        """Realized capital + live unrealized P&L (equals current_capital when no MTM prices)."""
        return self.current_capital + self.unrealized_pnl()

    @property
    def current_drawdown(self) -> float:
        """Fraction of capital lost from all-time peak (0-1), including MTM unrealized P&L."""
        if self.peak_capital <= 0:
            return 0.0
        return max(0.0, (self.peak_capital - self.effective_capital) / self.peak_capital)

    @property
    def daily_pnl(self) -> float:
        """Today's P&L as a fraction of the day-start capital, including MTM unrealized P&L."""
        if self.daily_start_capital <= 0:
            return 0.0
        return (self.effective_capital - self.daily_start_capital) / self.daily_start_capital

    @property
    def drawdown_scale(self) -> float:
        """Dynamic position-size throttle based on current drawdown tier.

        - DD >= max_drawdown_halt -> 0.00 (halted)
        - DD >= dd_scale_tier2    -> 0.50
        - DD >= dd_scale_tier1    -> 0.75
        - otherwise               -> 1.00
        """
        dd = self.current_drawdown
        if dd >= RISK_CONFIG["max_drawdown_halt"]:
            return 0.0
        if dd >= RISK_CONFIG["dd_scale_tier2"]:
            return 0.50
        if dd >= RISK_CONFIG["dd_scale_tier1"]:
            return 0.75
        return 1.0

    @property
    def total_exposure(self) -> float:
        """Gross exposure: sum of position notionals / effective capital."""
        deployed = sum(abs(float(p.get("size_usd", 0.0))) for p in self.open_positions.values())
        return deployed / max(self.effective_capital, 1.0)

    @property
    def net_exposure(self) -> float:
        """Signed net directional exposure: (longs - shorts) / effective capital."""
        net = 0.0
        for p in self.open_positions.values():
            size = abs(float(p.get("size_usd", 0.0)))
            direction = str(p.get("direction", "BUY")).upper()
            net += size if direction == "BUY" else -size
        return net / max(self.effective_capital, 1.0)

    @property
    def sector_exposures(self) -> dict[str, float]:
        """Gross exposure fraction broken down by asset class / sector."""
        cap = max(self.effective_capital, 1.0)
        by_sec: dict[str, float] = {}
        for asset, p in self.open_positions.items():
            sec = str(p.get("sector") or _infer_asset_sector(asset)).lower()
            by_sec[sec] = by_sec.get(sec, 0.0) + abs(float(p.get("size_usd", 0.0))) / cap
        return by_sec

    @property
    def portfolio_heat(self) -> float:
        """Aggregate risk-to-stop across all open positions as a fraction of effective capital.

        Uses each position's explicit ``stop_price`` when recorded; otherwise
        falls back to ``default_avg_loss`` as a conservative stop-distance proxy.
        """
        cap = max(self.effective_capital, 1.0)
        default_stop_pct = float(RISK_CONFIG.get("default_avg_loss", 0.012))
        heat = 0.0
        for asset, p in self.open_positions.items():
            size = abs(float(p.get("size_usd", 0.0)))
            if size <= 0:
                continue
            entry = float(p.get("entry_price") or 0.0)
            stop = p.get("stop_price")
            if stop is not None and entry > 0:
                price_ref = self._mtm_prices.get(asset, entry)
                direction = str(p.get("direction", "BUY")).upper()
                if direction == "BUY":
                    dist_pct = max(0.0, (price_ref - float(stop)) / entry)
                else:
                    dist_pct = max(0.0, (float(stop) - price_ref) / entry)
            else:
                dist_pct = default_stop_pct
            heat += (size * dist_pct) / cap
        return heat

    @property
    def remaining_heat(self) -> float:
        """Remaining stop-risk budget before hitting max_portfolio_heat."""
        return max(0.0, RISK_CONFIG["max_portfolio_heat"] - self.portfolio_heat)

    @property
    def remaining_capacity(self) -> float:
        """How much more gross exposure is allowed before hitting the portfolio limit."""
        return max(0.0, RISK_CONFIG["max_portfolio_exposure"] - self.total_exposure)

    # -- Circuit breakers -----------------------------------------------------

    def set_manual_halt(self, value: bool) -> None:
        """Set or clear the manual halt flag (persists immediately)."""
        self.manual_halt = value
        self.save_state()

    def set_capital(self, new_capital: float) -> None:
        """Update the account capital across both risk_config_override and risk_state,
        preserving existing open positions and closed trade history."""
        cap = float(new_capital)
        if cap <= 0:
            raise ValueError("capital must be > 0")
        save_risk_config_override({"equity": cap})
        self.initial_capital = cap
        self.current_capital = cap
        self.peak_capital = cap
        self.daily_start_capital = cap
        self.daily_start_date = date.today().isoformat()
        self.save_state()

    def update_position(
        self,
        asset: str,
        size_usd: float | None = None,
        stop_price: float | None = None,
        entry_price: float | None = None,
    ) -> dict:
        """Directly update size_usd, entry_price, or stop_price of an open position."""
        if asset not in self.open_positions:
            raise KeyError(f"No open position for {asset}")
        pos = self.open_positions[asset]
        if size_usd is not None:
            s = float(size_usd)
            if s <= 0:
                raise ValueError("size_usd must be > 0")
            pos["size_usd"] = s
        if entry_price is not None:
            ep = float(entry_price)
            if ep <= 0:
                raise ValueError("entry_price must be > 0")
            pos["entry_price"] = ep
        if stop_price is not None:
            sp = float(stop_price)
            pos["stop_price"] = sp if sp > 0 else None
        self.save_state()
        return pos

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
        asset_vol_annual: float | None = None,
        stop_distance_pct: float | None = None,
        asset_sector: str | None = None,
        direction: str | None = None,
    ) -> float:
        """
        Compute the recommended position size as a fraction of effective capital.

        Formula: Kelly = (p*b - q) / b   where b = avg_win / avg_loss
        Then applies:
          - Fractional Kelly  (x kelly_fraction)
          - Tail penalty (linear shrink above the soft rank, floor 25%)
          - Systemic market-stress scaling when broad universe stress exceeds threshold
          - Dynamic drawdown scaling (tier1 -> 0.75, tier2 -> 0.50)
          - Correlation penalty (linear reduction per correlated open position)
          - Combined hard caps:
              * max_single_position * stress_mult
              * remaining gross portfolio exposure
              * stop-risk sizing (risk_per_trade / stop_distance_pct)
              * portfolio heat budget (remaining_heat / stop_distance_pct)
              * volatility target (target_annual_vol / asset_vol_annual)
              * sector / asset-class concentration cap
              * net directional exposure cap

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

        # 2c. Dynamic drawdown scaling (step-down before hitting the hard halt)
        dd_mult = self.drawdown_scale
        if dd_mult <= 0.0:
            return 0.0
        size *= dd_mult

        # 3. Correlation penalty - each correlated open position reduces size and single-name cap
        corr_mult = max(0.1, 1.0 - n_correlated * RISK_CONFIG["correlation_penalty"]) if n_correlated > 0 else 1.0
        size *= corr_mult

        # 4. Hard caps (exposure cap also tightens under systemic market stress)
        eff_max_exp = RISK_CONFIG["max_portfolio_exposure"] * stress_mult
        eff_rem = max(0.0, eff_max_exp - self.total_exposure)
        cap = min(RISK_CONFIG["max_single_position"] * stress_mult * corr_mult, eff_rem)

        # 4b. Stop-risk & portfolio heat caps
        if stop_distance_pct is not None and stop_distance_pct > 0:
            stop_cap = (RISK_CONFIG["risk_per_trade"] * dd_mult * stress_mult) / stop_distance_pct
            heat_cap = self.remaining_heat / stop_distance_pct
            cap = min(cap, stop_cap, heat_cap)

        # 4c. Volatility targeting cap (normalize risk contribution across asset classes)
        if asset_vol_annual is not None and asset_vol_annual > 0:
            vol_cap = (RISK_CONFIG["target_annual_vol"] * dd_mult * stress_mult) / asset_vol_annual
            cap = min(cap, vol_cap)

        # 4d. Sector / asset-class concentration cap
        if asset_sector:
            sec_key = str(asset_sector).lower()
            sec_used = self.sector_exposures.get(sec_key, 0.0)
            sec_cap = max(0.0, RISK_CONFIG["max_sector_exposure"] * stress_mult - sec_used)
            cap = min(cap, sec_cap)

        # 4e. Net directional exposure cap (only constrains if trade increases |net|)
        if direction in ("BUY", "SELL"):
            cur_net = self.net_exposure
            max_net = RISK_CONFIG["max_net_exposure"] * stress_mult
            if direction == "BUY":
                net_cap = max(0.0, max_net - cur_net)
            else:
                net_cap = max(0.0, max_net + cur_net)
            cap = min(cap, net_cap)

        size = min(size, cap)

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
        asset_vol_annual: float | None = None,
        stop_distance_pct: float | None = None,
        asset_sector: str | None = None,
        correlated_assets: list[str] | None = None,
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
                "drawdown_scale":     float,
                "daily_pnl":          float,
                "portfolio_heat":     float,
                "net_exposure":       float,
                "eff_tail":           float | None,
            }
        """
        result = {
            "approved": False,
            "reason": "",
            "position_size_pct": 0.0,
            "position_size_usd": 0.0,
            "kelly_raw": 0.0,
            "drawdown": self.current_drawdown,
            "drawdown_scale": self.drawdown_scale,
            "daily_pnl": self.daily_pnl,
            "portfolio_heat": self.portfolio_heat,
            "net_exposure": self.net_exposure,
            "eff_tail": None,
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
        result["eff_tail"] = eff_tail

        # No new entry in the top of the asset's own volatility history.
        if eff_tail is not None and eff_tail > RISK_CONFIG["tail_hard_rank"]:
            result["reason"] = (f"HIGH TAIL RISK - composite tail risk at "
                                f"{eff_tail:.0%} > cap {RISK_CONFIG['tail_hard_rank']:.0%}")
            return result

        # If caller supplied correlated_assets list, count ONLY open same-direction positions.
        if correlated_assets is not None and n_correlated == 0:
            n_correlated = sum(
                1 for other in correlated_assets
                if other != asset and other in self.open_positions
                and str(self.open_positions[other].get("direction", "BUY")).upper() == signal
            )

        # Map signal to win_rate
        effective_wr = win_rate if win_rate is not None else (
            confidence if signal == "BUY" else (1.0 - confidence)
        )

        # Kelly + Vol-Target + Stop-Risk + Heat + Sector + Net sizing
        size_pct = self.kelly_fraction(
            win_rate=effective_wr,
            avg_win=avg_win,
            avg_loss=avg_loss,
            tail_rank=eff_tail,
            n_correlated=n_correlated,
            market_stress=market_stress,
            asset_vol_annual=asset_vol_annual,
            stop_distance_pct=stop_distance_pct,
            asset_sector=asset_sector,
            direction=signal,
        )

        # Compute raw Kelly for reporting (no caps)
        avg_w = avg_win or RISK_CONFIG["default_avg_win"]
        avg_l = avg_loss or RISK_CONFIG["default_avg_loss"]
        b = avg_w / avg_l
        p, q = effective_wr, 1.0 - effective_wr
        result["kelly_raw"] = max(0.0, (p * b - q) / b)

        if size_pct < RISK_CONFIG["min_kelly_threshold"]:
            if self.remaining_heat <= 1e-6 and stop_distance_pct:
                result["reason"] = (f"PORTFOLIO HEAT FULL - heat={self.portfolio_heat:.1%} "
                                    f">= cap={RISK_CONFIG['max_portfolio_heat']:.1%}")
            elif asset_sector and self.sector_exposures.get(str(asset_sector).lower(), 0.0) >= RISK_CONFIG["max_sector_exposure"]:
                result["reason"] = (f"SECTOR CAP REACHED - {asset_sector} "
                                    f">= {RISK_CONFIG['max_sector_exposure']:.0%}")
            else:
                result["reason"] = (f"Edge too small - Kelly={size_pct:.2%} "
                                    f"< min={RISK_CONFIG['min_kelly_threshold']:.2%}")
            return result

        eff_cap = self.effective_capital
        result["approved"] = True
        result["position_size_pct"] = size_pct
        result["position_size_usd"] = eff_cap * size_pct
        result["reason"] = (
            f"APPROVED - Size={size_pct:.1%}, "
            f"Equity=${eff_cap:,.0f}, "
            f"DD={self.current_drawdown:.1%} (x{self.drawdown_scale:.2f}), "
            f"Heat={self.portfolio_heat:.1%}"
        )
        return result

    # -- Trade lifecycle -------------------------------------------------------

    def record_trade(
        self,
        asset: str,
        direction: str,    # "BUY" | "SELL"
        size_usd: float,
        entry_price: float,
        stop_price: float | None = None,
        sector: str | None = None,
    ) -> None:
        """Register an opened position (or average into an existing same-side position)."""
        direction = str(direction).upper()
        existing = self.open_positions.get(asset)
        if existing and existing.get("source") != "fill" and str(existing.get("direction", "")).upper() == direction:
            old_size = float(existing.get("size_usd") or 0.0)
            old_entry = float(existing.get("entry_price") or entry_price)
            new_size = old_size + float(size_usd)
            avg_entry = ((old_size * old_entry) + (float(size_usd) * float(entry_price))) / max(new_size, 1e-9)
            self.open_positions[asset] = {
                "size_usd":    new_size,
                "direction":   direction,
                "entry_price": avg_entry,
                "entry_ts":    existing.get("entry_ts") or datetime.now().isoformat(),
                "stop_price":  float(stop_price) if stop_price is not None else existing.get("stop_price"),
                "sector":      (sector or existing.get("sector") or _infer_asset_sector(asset)).lower(),
            }
        else:
            self.open_positions[asset] = {
                "size_usd":    float(size_usd),
                "direction":   direction,
                "entry_price": float(entry_price),
                "entry_ts":    datetime.now().isoformat(),
                "stop_price":  float(stop_price) if stop_price is not None else None,
                "sector":      (sector or _infer_asset_sector(asset)).lower(),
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

    # -- Portfolio VaR / CVaR & Crisis Stress Test -----------------------------

    def compute_portfolio_var(
        self,
        returns_by_asset: dict[str, list[float]],
        horizon_days: int = 5,
    ) -> dict:
        """Compute 1-day and multi-day Parametric VaR, Historical VaR/CVaR (Expected Shortfall),
        diversification benefit, and crisis correlation-spike stress (rho -> 1.0).

        `returns_by_asset` maps asset name -> sequence of daily simple returns.
        """
        empty = {
            "n_assets": 0, "n_obs": 0, "horizon_days": horizon_days,
            "daily_vol_pct": 0.0, "annual_vol_pct": 0.0,
            "var_95_1d_pct": 0.0, "var_95_1d_usd": 0.0,
            "var_99_1d_pct": 0.0, "var_99_1d_usd": 0.0,
            "cvar_95_1d_pct": 0.0, "cvar_95_1d_usd": 0.0,
            "cvar_99_1d_pct": 0.0, "cvar_99_1d_usd": 0.0,
            "var_95_nd_pct": 0.0, "var_95_nd_usd": 0.0,
            "stress_corr1_1d_pct": 0.0, "stress_corr1_1d_usd": 0.0,
            "stress_corr1_nd_pct": 0.0, "stress_corr1_nd_usd": 0.0,
            "diversification_ratio": 1.0,
        }
        if not self.open_positions:
            return empty

        cap = max(self.effective_capital, 1.0)
        assets = []
        weights = []
        series_list = []
        for asset, pos in self.open_positions.items():
            rets = returns_by_asset.get(asset)
            if not rets or len(rets) < 10:
                continue
            arr = np.asarray(rets, dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr) < 10:
                continue
            sign = 1.0 if str(pos.get("direction", "BUY")).upper() == "BUY" else -1.0
            w = sign * abs(float(pos.get("size_usd", 0.0))) / cap
            assets.append(asset)
            weights.append(w)
            series_list.append(arr)

        if not assets:
            return empty

        min_len = min(len(s) for s in series_list)
        R = np.column_stack([s[-min_len:] for s in series_list])  # (T, N)
        w = np.asarray(weights, dtype=float)  # (N,)

        port_rets = R @ w  # (T,)
        if R.shape[1] == 1:
            cov = np.array([[float(np.var(R[:, 0], ddof=1))]])
        else:
            cov = np.cov(R, rowvar=False, ddof=1)
        port_var = float(max(0.0, w @ cov @ w))
        port_vol = math.sqrt(port_var)
        standalone_vols = np.sqrt(np.maximum(0.0, np.diag(cov)))
        undiv_vol = float(np.sum(np.abs(w) * standalone_vols))
        div_ratio = (undiv_vol / port_vol) if port_vol > 1e-12 else 1.0

        # Parametric & Historical VaR / CVaR (positive numbers represent loss fraction)
        z95, z99 = 1.6448536, 2.3263479
        es95_mult, es99_mult = 2.0627128, 2.6652142  # phi(z) / (1 - alpha)
        losses = -port_rets
        hist_var95 = float(max(0.0, np.quantile(losses, 0.95)))
        hist_var99 = float(max(0.0, np.quantile(losses, 0.99)))
        tail95 = losses[losses >= hist_var95]
        tail99 = losses[losses >= hist_var99]
        hist_cvar95 = float(max(hist_var95, np.mean(tail95))) if len(tail95) else hist_var95
        hist_cvar99 = float(max(hist_var99, np.mean(tail99))) if len(tail99) else hist_var99

        param_var95 = z95 * port_vol
        param_var99 = z99 * port_vol
        var95_1d = max(hist_var95, param_var95)
        var99_1d = max(hist_var99, param_var99)
        cvar95 = max(hist_cvar95, es95_mult * port_vol, var95_1d)
        cvar99 = max(hist_cvar99, es99_mult * port_vol, var99_1d)

        # Crisis stress: all correlations -> +1 (worst-case directional alignment)
        stress_1d = z99 * undiv_vol
        scale_nd = math.sqrt(max(1, int(horizon_days)))

        return {
            "n_assets": len(assets),
            "n_obs": int(min_len),
            "horizon_days": int(horizon_days),
            "daily_vol_pct": port_vol,
            "annual_vol_pct": port_vol * math.sqrt(252.0),
            "var_95_1d_pct": var95_1d,
            "var_95_1d_usd": var95_1d * cap,
            "var_99_1d_pct": var99_1d,
            "var_99_1d_usd": var99_1d * cap,
            "cvar_95_1d_pct": cvar95,
            "cvar_95_1d_usd": cvar95 * cap,
            "cvar_99_1d_pct": cvar99,
            "cvar_99_1d_usd": cvar99 * cap,
            "var_95_nd_pct": var95_1d * scale_nd,
            "var_95_nd_usd": var95_1d * scale_nd * cap,
            "stress_corr1_1d_pct": stress_1d,
            "stress_corr1_1d_usd": stress_1d * cap,
            "stress_corr1_nd_pct": stress_1d * scale_nd,
            "stress_corr1_nd_usd": stress_1d * scale_nd * cap,
            "diversification_ratio": round(div_ratio, 3),
        }

    # -- Summary ---------------------------------------------------------------

    def get_summary(self) -> dict:
        """Return a snapshot of the current risk state."""
        halted, halt_reason = self.is_trading_halted()
        unreal = self.unrealized_pnl()
        eff_cap = self.effective_capital
        return {
            "current_capital":    self.current_capital,
            "effective_capital":  eff_cap,
            "unrealized_pnl":     unreal,
            "initial_capital":    self.initial_capital,
            "peak_capital":       self.peak_capital,
            "total_return_pct":   (eff_cap - self.initial_capital) / self.initial_capital * 100,
            "current_drawdown":   self.current_drawdown,
            "drawdown_scale":     self.drawdown_scale,
            "daily_pnl":          self.daily_pnl,
            "total_exposure":     self.total_exposure,
            "net_exposure":       self.net_exposure,
            "portfolio_heat":     self.portfolio_heat,
            "remaining_heat":     self.remaining_heat,
            "sector_exposures":   self.sector_exposures,
            "remaining_capacity": self.remaining_capacity,
            "open_positions":     len(self.open_positions),
            "trading_halted":     halted,
            "halt_reason":        halt_reason,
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
