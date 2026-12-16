# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[**English**](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Multi-asset quantitative signal and execution-policy engine.** Covers **846 instruments across 35 market groups and 21 sectors** (US, European, and Russian equities, crypto, forex, commodities, global indices, rates, volatility, and ETFs) with cross-sectional session models, statistically validated technical analysis, continuous-action reinforcement learning, volatility-regime and tail-risk controls, and a bilingual (EN/RU) FastAPI dashboard. Signals and risk analytics only — execution remains manual.

> **Disclaimer.** Atratus is a research and educational project. Its outputs are statistical model estimates, **not financial advice or a recommendation to buy or sell any security**. Markets involve substantial risk of loss. See [License & Disclaimer](#license--disclaimer).

[![Download Windows Installer](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![Download macOS Installer](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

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

- **Session Split v4 & Timing Policy (`core/session_split.py`, `core/session_timing.py`, `core/timing_policy.py`, `train_timing.py`)**
  Primary radar engine (`~20–25s` full-universe scan). Decomposes daily moves into overnight gaps, intraday sessions, and full-day moves across **8 markets** (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`, `INDICES`, `ETFS`) using a 5-head tree ensemble (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoostClassifier`, `CatBoost-Huber` + BIS carry currency model for `FOREX`) blended with PyTorch sequence models (`Transformer` + `GRU`), causal volatility/z-score gates, and held-out `ENTER / HOLD / EXIT / STAY_OUT` timing rules (`timing_policy_session.json`).
- **Volatility Regime v4 & Range Forecasting (`core/vol_regime.py`)**
  98 causal HAR-CJ features (bipower variation, jump decomposition, Parkinson, Rogers-Satchell, Garman-Klass, Yang-Zhang, EWMA, VIX, and cross-sectional group/market state) fed into a global `LightGBM + CatBoost + Huber` ensemble plus 8 per-group specialist models (`grp_<G>.txt`) with calibrated regime thresholds (`<= 0.22` calm / `>= 0.78` rough), alongside HAR daily range estimates for stop sizing and risk gating.
- **Sniper Trade Levels (`train_levels.py`, `core/levels.py`)**
  Converts active `BUY` / `SELL` calls into ATR entry zones, trailing/breakeven stops, take-profit targets, and stop-bounded position sizes (`levels_policy.json`). Levels are surfaced across `/levels`, `/radar`, `/today`, `/intraday`, and `/asset/{name}`, with live fact reconciliation against `level_log`.
- **Universal Reinforcement Learning (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`, `core/rl_recommendations.py`, `core/hourly_tracker.py`)**
  Coordinates three cross-market 1H policies across the full asset map: continuous Shreve-Soner no-trade bands (DPG), offline Double-IQL advantage/sizing estimates, and finite-horizon Snell Envelope optimal stopping (`EXECUTE NOW` vs `WAIT PULLBACK`), reconciled hourly in `hourly_recommendations_log`.
- **Confluence Engine (`core/confluence_engine.py`)**
  Unifies Session Split, Session Timing, Hybrid Rank, Volatility Regime, and 1H RL execution into high-conviction confluence signals surfaced on the dashboard.
- **Stage-2 BH-FDR Technical Analysis (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Screens chart patterns, candlestick structures, support/resistance clusters, and trend systems through strict out-of-sample holdout validation and Benjamini-Hochberg FDR control. Only statistically proven rules reach live signals (`ta_signal_stats`, `ta_signal_log`).
- **Cross-Sectional & Fundamental Overlays (`core/hybrid_rank.py`, `core/rel_model.py`, `core/guru.py`, `guru_tracker.py`)**
  5-day sector-relative **Hybrid Rank v2** (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoost-Huber` + `Transformer`/`GRU` ensemble across 8 groups), multi-horizon **Model Rank** (`CatBoost` over `5–250d`) and 12-month **Relative Strength** with HAR volatility scaling, plus regime-calibrated 60-day **Guru Council** equity scoring across four philosophies (`Lynch` GARP, `Buffett` moat quality, `Graham` margin of safety, `Munger` risk filter & veto).
- **Risk Management, Sectors & Correlations (`risk_manager.py`, `portfolio.py`, `sector_rotation.py`, `correlation_alert.py`)**
  Kelly-bounded sizing, drawdown caps, a causal **Taleb tail-risk gate** (scaling size above `0.70` and blocking new entries above `0.85`), Friday-aligned chronological sector rotation heatmaps, and cross-asset correlation matrices (`20d / 60d / 120d`) with `mean(|r|)` systemic-stress tracking and regime-shift alerts.
- **Policy Audit & Reconciliation (`core/research_audit.py`, `policy_status.py`)**
  Reconciles offline holdout metrics against realized live records across Sniper Levels, Proven TA, 1H Universal RL, and Session Timing with Wilson 95% lower bounds, multi-layer confluence attribution, calibration checks, and rolling 60-day drift quarantine.

---

## Web Interface

Start the FastAPI dashboard (reads precomputed SQLite tables with TTL/mtime and SWR HTML caching, plus instant client-side **EN / RU** switching):

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

| Area | Routes | Purpose |
| --- | --- | --- |
| **Live Signals** | `/`, `/radar`, `/today`, `/asset/{name}` | Signal radar with active levels, daily action sheet (`Entry / Stop / Target + R:R`), per-asset charts, intraday reach odds |
| **Execution & Policies** | `/levels`, `/rl`, `/ta`, `/intraday`, `/sessions` | Sniper trade levels + live `level_log` reconciliation, 1H Universal RL (DPG/IQL/Snell), BH-FDR TA scanner, hourly fact log, session split |
| **Portfolio & Risk** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Open positions, diversification & sector heat, Taleb risk watchlist, what-if equity simulator, realized accuracy curves |
| **Cross-Sectional & Macro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Market regime, breadth, chronological sector heatmap, relative strength, hybrid rank, `20d/60d/120d` correlations & shifts, Guru Council, parallel RSS digest |
| **Diagnostics & Research** | `/research`, `/models`, `/experience` | Live vs holdout policy audit, confluence matrix, drift quarantine, model health, experiment archive |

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

- Python `3.10+` (`3.12` recommended; CUDA GPU optional for neural/RL training)
- Windows launchers (`run_gtrade.bat` out of the box; `AtratusHub.exe` and `AtratusCli.exe` built locally via `launcher\build.bat`) or any POSIX shell

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
# Optional CPU-only PyTorch before requirements (on machines without CUDA 13.2):
# pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

### First-Time Setup (Initial Data & Model Training)

Trained model weights (`models/`) and SQLite databases (`market.db`, `intraday.db`) are not bundled in Git or the desktop installers. Before running `predict.py` for the first time, download the full historical dataset across all data sources (quotes, breadth, FINRA US+ETF short volume, MOEX macro & TQBR microstructure, CBOE/credit/liquidity stress, CFTC Disaggregated/TFF + ECB yields, Binance OFI/perps, event/dividend calendar, and 1H bars) and train the base models once (all steps are also available from `AtratusHub.exe` on Windows or the macOS Control Hub):

```bash
# 1. Fetch all initial daily/weekly quotes & multi-year auxiliary datasets
#    (on an empty DB, data_engine.py automatically pulls full multi-year history)
python data_engine.py
python intraday_fetch.py --new

# Optional: run individual deep backfills explicitly if refreshing an existing DB
# python macro_stress_fetch.py --range 15y
# python cftc_pro_fetch.py --since 2010-01-01
# python crypto_ofi_fetch.py --days 2500
# python crypto_perp_fetch.py --days 90
# python moex_micro_fetch.py
# python finra_fetch.py --days 750
# python event_calendar_fetch.py

# 2. Train the initial model stack and policies (one-time before first predict)
python -m core.session_split --train
python -m core.session_split --oof
python -m core.hybrid_rank --train
python -m core.vol_regime --train
python train_levels.py
python train_timing.py --signal session --by-market
python train_rl.py
```

### Run the Daily Workflow

```bash
# 1. Fetch daily/weekly quotes, breadth, FINRA, MOEX micro/macro, CBOE/credit, CFTC/ECB, Binance OFI/perps & events
python data_engine.py

# 2. Top up 1H bars and reconcile hourly RL recommendations
python intraday_fetch.py --top-up

# 3. Generate calibrated signals, trade levels, and RL consensus
python predict.py

# 4. Reconcile realized outcomes and refresh policy audit snapshot
python performance_tracker.py
python policy_status.py

# 5. Launch the web dashboard
uvicorn webapp:app --host 127.0.0.1 --port 8000
```

On Windows, you can install Atratus directly via **`Atratus-Setup.exe`** from [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) (installs to `%LOCALAPPDATA%\Atratus` with an isolated Python 3.12 `.venv` and CPU/CUDA selection), build the installer locally via `installer\build_installer.bat`, or run `run_gtrade.bat` / build **`AtratusHub.exe`** (desktop GUI) and **`AtratusCli.exe`** (interactive TUI) via `launcher\build.bat`.

On macOS, open **`Atratus-macOS.dmg`** from [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) and drag `Atratus.app` into `Applications` (isolated Python 3.12 `.venv` and data are stored in `~/Library/Application Support/Atratus`, or build locally via `bash installer/macos/build_dmg.sh`). For unsigned builds, clear quarantine once if prompted: `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Daily Pipeline & Training

| Command | Role |
| --- | --- |
| `python data_engine.py` | Incremental Yahoo Finance, MOEX ISS, and Binance quote updates + breadth, FINRA US+ETF short volume, MOEX macro/micro, CBOE/credit stress, CFTC Disagg/TFF + ECB yields, Binance OFI/perps, and event/dividend calendar (auto-backfills on first run) |
| `python intraday_fetch.py --top-up` | Incremental 1H OHLCV top-up into `intraday.db` + hourly RL fact reconciliation (`--reconcile-only` for reconciliation alone) |
| `python predict.py` | Full-universe scoring, live-gate filtering, trade levels, and RL consensus |
| `python performance_tracker.py` | Reconciles `prediction_log`, `level_log`, `recommendation_log`, and TA outcomes |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Runs Stage-2 BH-FDR technical pattern, level, and trend validation |
| `python guru_report.py` / `python guru_tracker.py` | Fundamental value scoring (Lynch, Buffett, Graham, Munger) and 60-day track-record reconciliation |
| `python -m core.session_split --train` | Monthly refit of Session Split v4 cross-sectional models across all 8 markets |
| `python -m core.hybrid_rank --train` | Monthly refit of 5-day cross-sectional Hybrid Rank v2 (trees + Transformer/GRU) |
| `python -m core.vol_regime --train` | Monthly refit of 5-day Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 group specialists) |
| `python train_levels.py` | Fits and out-of-sample gates Sniper ATR entry/stop/target level parameters |
| `python train_timing.py --signal session --by-market` | Fits and gates the 8-market session timing policy (`timing_policy_session.json`) |
| `python train_rl.py` | Trains cross-market DPG, Double-IQL, and 1H Snell execution policies |
| `python policy_status.py` | Computes `policy_status.json` (backtest vs live reconciliation + policy audit) |
| `python backtest.py` | Out-of-sample portfolio & per-asset evaluation (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Read-only SQLite integrity audit and model coverage diagnostics |
| `python alert_bot.py` / `python scheduler.py` | Hourly Telegram signal bot and background pipeline scheduler |
| `python push_signals.py` | Publishes latest snapshots to Supabase for web and Android clients |

---

## Configuration

- `.env` — local secrets (Telegram bot token/chat ID, optional `SOCKS5_PROXY`, Supabase credentials; see `.env.example`, never committed).
- `config.py` — asset universe (`FULL_ASSET_MAP`, `ASSET_TYPES`, `SECTOR_MAP`), data sources, and base thresholds.
- `timing_policy_session.json` — active 8-market session timing policy rules and thresholds.
- `models/session_split/research_config.json` — causal filter and threshold configuration for Session Split.
- `levels_policy.json` — active Sniper trade-level parameters and qualified asset list.
- `auto_trader_config.json` — paper-trading / what-if simulation parameters (copy from `auto_trader_config.example.json`).

Common environment switches:

| Variable | Description |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Restrict training or scoring to a specific subset of tickers |
| `GTRADE_TIMING_POLICY=1` | Enable timing policy overlay (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Levels optimization objective (`sniper80`, `equity`, `rate`) |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Optional proxy routing (`auto`, `on`, `off`) with direct fallback |

---

## Project Layout

```text
data_engine.py          Daily/weekly quote ingestion (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       1H bar ingestion & hourly RL reconciliation -> intraday.db
predict.py              Full-universe inference, live gating, and signal logging
performance_tracker.py  Live outcome reconciliation across daily, level, TA, and 1H logs
policy_status.py        Backtest vs live policy reconciliation & audit CLI
webapp.py               FastAPI dashboard and JSON API (EN/RU)
train_levels.py         Sniper trade-level optimizer and out-of-sample gate
train_timing.py         Session and entry-timing policy fitter
train_rl.py             Universal RL trainer (DPG, IQL, 1H Snell)
ta_scan.py              Daily Stage-2 BH-FDR technical analysis scanner
ta_scan_hourly.py       Hourly technical analysis scanner
backtest.py             Held-out evaluation (PnL, Sharpe, drawdown, Brier, alpha)
risk_manager.py         Kelly sizing, loss limits, and Taleb tail-risk gate
portfolio.py            Portfolio analytics and sector heat
sector_rotation.py      Friday-aligned weekly sector returns & rotation momentum
correlation_alert.py    Cross-asset correlation matrix, stress index, and shift alerts
guru_report.py          Fundamental value scoring (Lynch, Buffett, Graham, Munger)
guru_tracker.py         60-day Guru Council track record & calibration
alert_bot.py            Hourly Telegram signal notifications
push_signals.py         Supabase snapshot publisher (web + Android APK)
scheduler.py            Background data/predict/health scheduler
run_gtrade.bat          Windows interactive pipeline launcher
core/                   Shared quantitative library (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, hourly_tracker, dashboard, ...)
templates/              Jinja2 templates for the FastAPI web UI
launcher/               Windows desktop (AtratusHub.exe) & CLI (AtratusCli.exe) launcher sources
installer/              Windows (Inno Setup 6) & macOS (.dmg / Atratus.app) installers and Python bootstrap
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
