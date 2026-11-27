# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[**English**](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Multi-asset quantitative signal and execution-policy engine.** Covers **846 instruments across 35 market groups** (US, European, and Russian equities, crypto, forex, commodities, global indices, rates, volatility, and ETFs) with per-asset machine-learning ensembles, statistically validated technical analysis, continuous-action reinforcement learning, session-split timing, tail-risk controls, and a high-speed FastAPI dashboard. Signals and risk analytics only — execution remains manual.

> **Disclaimer.** Atratus is a research and educational project. Its outputs are statistical model estimates, **not financial advice or a recommendation to buy or sell any security**. Markets involve substantial risk of loss. See [Disclaimer](#disclaimer).

[![Download the Android app](https://img.shields.io/badge/Download-Android%20APK-brightgreen?logo=android&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus.apk)

---

## Contents

- [Core Architecture](#core-architecture)
- [Web Interface](#web-interface)
- [Screenshots](#screenshots)
- [Quick Start](#quick-start)
- [Daily Pipeline & Training](#daily-pipeline--training)
- [Configuration](#configuration)
- [Project Layout](#project-layout)
- [Tests & Quality](#tests--quality)
- [License & Disclaimer](#license--disclaimer)

---

## Core Architecture

Atratus separates directional forecasting from trade filtering, entry timing, and risk sizing so each layer is independently validated out of sample and reconciled against realized outcomes in SQLite (`market.db`, `intraday.db`).

- **Per-Asset ML Ensemble (`train_hybrid.py`, `train_chunked.py`)**
  Each instrument trains its own walk-forward ensemble (CatBoost + LSTM + Transformer + TCN) with embargoed folds, probability calibration, per-asset thresholds, and champion-challenger promotion.
- **Sniper Trade Levels (`train_levels.py`, `core/levels.py`)**
  Converts active calls into concrete ATR entry zones, trailing/breakeven stops, take-profit targets, and stop-bounded position sizes. Out-of-sample sniper qualification gates the active universe (`levels_policy.json`) toward **80%+ target-vs-stop hit rates** while keeping drawdown bounded.
- **Stage-2 BH-FDR Technical Analysis (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Screens chart patterns, candlestick structures, support/resistance clusters, and trend systems through strict out-of-sample holdout validation and Benjamini-Hochberg FDR control. Only statistically proven rules reach live signals (`ta_signal_stats`, `ta_signal_log`).
- **Universal Reinforcement Learning (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`)**
  Coordinates three cross-market 1H policies across the full asset map: continuous Shreve-Soner no-trade bands (DPG), offline Double-IQL advantage/sizing estimates, and finite-horizon Snell Envelope optimal stopping (`EXECUTE NOW` vs `WAIT PULLBACK`), reconciled hourly in `hourly_recommendations_log`.
- **Session Split & Timing Policy (`core/session_split.py`, `core/session_timing.py`, `train_timing.py`)**
  Decomposes daily returns into overnight gaps and regular trading sessions across 6 regional markets (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`) with out-of-sample calibrated entry/hold/exit rules.
- **Research & 80%+ Policy Lab (`core/research_audit.py`, `policy_status.py`)**
  Reconciles offline holdout metrics against realized live records across Sniper Levels, Proven TA, 1H Universal RL, and Session Timing with Wilson 95% lower bounds, multi-layer confluence attribution, confidence calibration checks, and rolling 60-day asset-class drift quarantine.
- **Risk Management & Tail Gate (`risk_manager.py`, `portfolio.py`)**
  Kelly-bounded sizing, drawdown caps, sector heat and correlation alerts (`correlation_alert.py`), and a causal **Taleb tail-risk gate** (percentile rank of EWMA/range volatility against each asset's own history) that scales down size above `0.70` and blocks new entries above `0.85`.
- **Fundamental & Cross-Sectional Overlays (`guru_report.py`, `core/rel_strength.py`, `core/hybrid_rank.py`)**
  Long-horizon value scoring (Lynch, Buffett, Graham, Munger) for equities, 12-month relative strength with HAR volatility scaling, and sector-relative cross-sectional ranking.

---

## Web Interface

Start the FastAPI dashboard (no TensorFlow import at serve time; reads precomputed SQLite tables with TTL/mtime caching):

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

| Area | Routes | Purpose |
| --- | --- | --- |
| **Live Signals** | `/`, `/radar`, `/today`, `/asset/{name}` | Signal radar, daily action sheet, per-asset charts, payoff bands, intraday reach odds |
| **Execution & Policies** | `/levels`, `/rl`, `/ta`, `/intraday`, `/sessions` | Sniper trade levels, 1H Universal RL (DPG/IQL/Snell), BH-FDR TA scanner, hourly fact log, session split |
| **Portfolio & Risk** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Open positions, diversification & sector heat, Taleb risk watchlist, what-if equity simulator |
| **Cross-Sectional & Macro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Market regime, breadth, sector rotation, relative strength, hybrid rank, value overlay |
| **Diagnostics & Research** | `/research`, `/models`, `/experience`, `/analyst` | 80%+ stack live vs holdout audit, confluence matrix, drift quarantine, model health, experiment archive |

All dashboard views expose matching JSON endpoints under `/api/...`, auto-refresh, and support quick `Ctrl/Cmd + K` navigation across assets and pages.

---

## Screenshots

**Signal Radar** — live regime, breadth, and top-conviction calls:

![Signal radar](assets/screenshot-radar.png)

**Per-Asset Detail** — candlestick chart, model consensus, tuned thresholds, and trade levels:

![Per-asset detail](assets/screenshot-asset.png)

**Historical Calls on Price** — realized BUY / SELL signals plotted over price history:

![Signals on the price](assets/screenshot-signals.png)

---

## Quick Start

### Requirements

- Python `3.10+` (`3.12` recommended; TensorFlow GPU optional for training)
- Windows launcher (`run_gtrade.bat`) or any POSIX shell

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
pip install -r requirements.txt
cp .env.example .env
```

### Run the Daily Workflow

```bash
# 1. Fetch daily/weekly quotes, market breadth, and FINRA short volume
python data_engine.py

# 2. Fetch 1H bars for intraday reach, TA, and Universal RL
python intraday_fetch.py

# 3. Generate calibrated signals, trade levels, and RL confluence
python predict.py

# 4. Reconcile realized outcomes and refresh policy audit snapshot
python performance_tracker.py
python policy_status.py

# 5. Launch the web dashboard
uvicorn webapp:app --host 127.0.0.1 --port 8000
```

On Windows, `run_gtrade.bat` provides a unified interactive menu for one-click data updates, predictions, retraining, health checks, and launching the web UI.

---

## Daily Pipeline & Training

| Command | Role |
| --- | --- |
| `python data_engine.py` | Incremental Yahoo Finance, MOEX ISS, and Binance quote updates + breadth & FINRA short volume |
| `python intraday_fetch.py` | Incremental 1H OHLCV updates into `intraday.db` |
| `python predict.py` | Full-universe scoring, live-gate filtering, trade levels, and RL consensus |
| `python performance_tracker.py` | Reconciles `prediction_log`, `level_log`, `recommendation_log`, and hourly RL facts |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Runs Stage-2 BH-FDR technical pattern, level, and trend validation |
| `python train_chunked.py` | RAM-safe chunked retraining of per-asset ensembles with champion-challenger gating |
| `python train_levels.py` | Fits and out-of-sample gates Sniper ATR entry/stop/target level parameters |
| `python train_timing.py` | Fits and gates session-split and timing policies |
| `python train_rl.py` | Trains cross-market DPG, Double-IQL, and 1H Snell execution policies |
| `python policy_status.py` | Computes `policy_status.json` (backtest vs live reconciliation + 80%+ stack audit) |
| `python backtest.py` | Out-of-sample portfolio & per-asset evaluation (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Read-only SQLite integrity audit and model coverage diagnostics |
| `python alert_bot.py` / `python scheduler.py` | Hourly Telegram signal bot and background pipeline scheduler |
| `python push_signals.py` | Publishes latest snapshots to Supabase for web and Android clients |

---

## Configuration

- `.env` — local secrets (Telegram bot token/chat ID, optional `SOCKS5_PROXY`, Supabase credentials; see `.env.example`, never committed).
- `config.py` — asset universe (`FULL_ASSET_MAP`, `ASSET_TYPES`), data sources, and base thresholds.
- `adopted_genome.json` — active feature/hyperparameter overrides loaded automatically via `core/adopted.py`.
- `levels_policy.json` — active Sniper trade-level parameters and qualified asset list.
- `auto_trader_config.json` — paper-trading simulation parameters.

Common environment switches:

| Variable | Description |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Restrict training or scoring to a specific subset of tickers |
| `GTRADE_WORKERS` / `GTRADE_MAX_FOLDS` | Parallel worker count and walk-forward fold cap |
| `GTRADE_ADAPTIVE_NETS=1` | Scale neural network capacity to per-asset history length |
| `GTRADE_FORCE_PROMOTE=1` | Force champion promotion after feature-set changes |
| `GTRADE_TIMING_POLICY=1` | Enable timing policy overlay (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Levels optimization objective (`sniper80`, `equity`, `rate`) |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Optional proxy routing (`auto`, `on`, `off`) with direct fallback |

---

## Project Layout

```text
data_engine.py          Daily/weekly quote ingestion (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       1H bar ingestion -> intraday.db
predict.py              Full-universe inference, live gating, and signal logging
performance_tracker.py  Live outcome reconciliation across daily, level, TA, and 1H RL logs
policy_status.py        Backtest vs live policy reconciliation & 80%+ stack audit CLI
webapp.py               FastAPI dashboard and JSON API
train_hybrid.py         Per-asset ensemble trainer (CatBoost + LSTM + Transformer + TCN)
train_chunked.py        RAM-safe multi-process chunked retrain runner
train_levels.py         Sniper trade-level optimizer and out-of-sample gate
train_timing.py         Session and entry-timing policy fitter
train_rl.py             Universal RL trainer (DPG, IQL, 1H Snell)
ta_scan.py              Daily Stage-2 BH-FDR technical analysis scanner
ta_scan_hourly.py       Hourly technical analysis scanner
backtest.py             Held-out evaluation (PnL, Sharpe, drawdown, Brier, alpha)
risk_manager.py         Kelly sizing, loss limits, and Taleb tail-risk gate
portfolio.py            Portfolio analytics, sector heat, and correlation checks
guru_report.py          Fundamental value overlay (Lynch, Buffett, Graham, Munger)
alert_bot.py            Hourly Telegram signal notifications
push_signals.py         Supabase snapshot publisher (web + Android APK)
scheduler.py            Background data/predict/health scheduler
run_gtrade.bat          Windows interactive pipeline launcher
core/                   Shared quantitative library (features, ensemble, levels, ta, research_audit, dashboard, ...)
templates/              Jinja2 templates for the FastAPI web UI
launcher/               Windows desktop launcher build assets
supabase/               SQL schema for mobile/web sync
tests/                  Pytest unit and integration test suite
```

---

## Tests & Quality

```bash
ruff check .
pytest -q
```

---

## License & Disclaimer

Licensed under the **PolyForm Noncommercial License 1.0.0** — free to use, modify, and share for noncommercial purposes (personal, research, education, nonprofits). Commercial use requires a separate license. See [`LICENSE`](LICENSE).

Atratus is provided **for research and educational purposes only**. Nothing in this repository constitutes investment, financial, legal, or tax advice, nor a solicitation to buy or sell any financial instrument. Past or simulated performance does not guarantee future results. The software is provided "as is", without warranty of any kind, and you assume full responsibility for any decisions made using its output.
