# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
![BMSTU: Defended with Honors](https://img.shields.io/badge/BMSTU-Defended%20with%20Honors-004B87.svg)

[**English**](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Multi-asset quantitative signal and execution-policy engine.** Covers **1,969 live-verified instruments across 38 market groups and 22 sectors** (405 MOEX instruments including 63 FORTS perpetual futures and 31 OFZ/bond series; US, European, and APAC/LatAm equities & ADRs, crypto, forex crosses & exotics, commodities, global indices, CME 23/5 futures, rates, volatility, and broad/bond/theme/tactical leveraged ETFs) with cross-sectional session models, statistically validated technical analysis, continuous-action reinforcement learning, volatility-regime and tail-risk controls, and a bilingual (EN/RU) FastAPI dashboard. Signals and risk analytics only — execution remains manual.

> **Disclaimer.** Atratus is a research and educational project. Its outputs are statistical model estimates, **not financial advice or a recommendation to buy or sell any security**. Markets involve substantial risk of loss. See [License & Disclaimer](#license--disclaimer).

[![Download Windows Installer](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![Download macOS Installer](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

---

## Contents

- [Core Architecture](#core-architecture)
- [Web Interface & Desktop Window](#web-interface--desktop-window)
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
- **Live Intraday Monitor & Mistake-Driven Online RL (`live_intraday.py`, `core/live_trading.py`, `core/live_rl_online.py`)**
  Streams `1m` and `1s` bars plus L1 quotes (Binance, MOEX, Yahoo) with VWAP `±1σ`, Order Flow Imbalance (OFI), spread guard, single-trade deduplication per asset/direction, self-stabilizing online RL precision floors, and an **Active Trades & Exit Monitor** (`+ Track`) across up to **300 active assets** (`8–32` configurable parallel feed workers). Includes barrier-first TP/SL reconciliation, liquid-core session coverage, 20-minute causal bias buckets, contextual bandit logging, and autonomous mistake-driven Online RL (`--autolearn` 24/7 loop and fast `--bootstrap-rl` 1m Experience Replay).
- **Derivatives, Perpetuals & Options Lab (`core/derivatives_engine.py`, `core/options_engine.py`)**
  Tracks MOEX FORTS perpetual futures (`USDRUBF`, `EURRUBF`, `CNYRUBF`, `IMOEXF`, `GLDRUBF`, `BTCUSDF`, US equity perpetuals), Binance USDT-M perpetual funding/basis regimes, MOEX `TQOB` OFZ yield curve & DV01, and cointegrated StatArb basis spreads under `/derivatives` and `/options`.
- **Analyst & Domain Skills (`analyst.py`, `core/analyst/`, `analyst_skills/`)**
  Structured dossier evaluation (solo or multi-specialist team) with modular Markdown **domain playbooks** in `analyst_skills/<slug>/SKILL.md` (`moex-equities`, `us-earnings`, `crypto-perps`, `macro-rate-day`, `tail-risk-veto`, plus custom user playbooks). Automatically selects up to 2 relevant playbooks per asset by market and event/volatility triggers (pure text, zero code execution; global toggle `GTRADE_ANALYST_SKILLS=0`), manageable via CLI (`analyst.py skills`), WebUI (`/analyst`), and the desktop launcher (`ANR` / `ANSK`).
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

## Web Interface & Desktop Window

Start the FastAPI dashboard (reads precomputed SQLite tables with TTL/mtime and SWR HTML caching, supports **Dark / Light / System** themes, **Simple / Pro** view modes, strict **EN / RU** localization with locale-matched dates, and clean one-click **Exit** shutdown):

```bash
# Standard browser WebUI
uvicorn webapp:app --host 127.0.0.1 --port 8000

# Lightweight native desktop window (low RAM, WebView2 on Windows / WebKit on macOS)
# Automatically detects the project Python environment and shares port 8000 with WebUI
python desktop_app.py
```

| Area | Routes | Purpose |
| --- | --- | --- |
| **Live Signals** | `/`, `/radar`, `/today`, `/live`, `/asset/{name}` | Signal radar with active levels, daily action sheet (`Entry / Stop / Target + R:R`), real-time `1m/1s` Live RL monitor (configurable up to 300 streams & 32 threads, Bandit chart overlays, Telegram alerts), per-asset charts, intraday reach odds |
| **Execution & Policies** | `/levels`, `/rl`, `/derivatives`, `/options`, `/ta`, `/intraday`, `/sessions` | Sniper trade levels + live `level_log` reconciliation, 1H Universal RL (DPG/IQL/Snell), MOEX/Binance perpetuals, OFZ curve & StatArb, BH-FDR TA scanner, hourly fact log, session split |
| **Portfolio & Risk** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Open positions, diversification & sector heat, Taleb risk watchlist, what-if equity simulator, realized accuracy curves |
| **Cross-Sectional & Macro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Market regime, breadth, chronological sector heatmap, relative strength, hybrid rank, `20d/60d/120d` correlations & shifts, Guru Council, parallel RSS digest |
| **Diagnostics & Research** | `/research`, `/analyst`, `/models`, `/experience`, `/setup` | Live vs holdout policy audit, analyst dossier log & domain skill toggles, model health, experiment archive, guided setup wizard |

All dashboard views expose matching JSON endpoints under `/api/...`, auto-refresh, debounced hover prefetch, and quick `Ctrl/Cmd + K` navigation across assets and pages. On `/live`, the page opens immediately from cached local board snapshots (`_live_board_cache.json`) and streams live quotes asynchronously in the background.

---

## Screenshots

<details>
<summary>Show WebUI Screenshots (9 views: Radar, Live RL, Today, Asset Detail, Universal RL, Sniper Levels, Sectors, Performance, Setup Wizard)</summary>

<br>

**Signal Radar (`/radar`)** — live market regime, sentiment, breadth, session accuracy, and top-conviction calls:

![Signal radar](assets/screenshot-radar.png)

**Live Intraday RL Monitor (`/live`)** — 1m & 1s streams, VWAP, OFI, sub-hourly Snell execution, and live forward journal:

![Live intraday monitor](assets/screenshot-live.png)

**Daily Action Sheet (`/today`)** — actionable signals sorted by priority with Entry, Stop, Target, and R:R:

![Today action sheet](assets/screenshot-today.png)

**Per-Asset Detail (`/asset/AAPL`)** — timing direction, position size calculator, HAR range, RL consensus, and technical analysis:

![Per-asset detail](assets/screenshot-asset.png)

**1H Universal RL (`/rl`)** — cross-market Stateful DPG, Offline Double-IQL, and Intraday 1H Stopping consensus:

![Universal RL](assets/screenshot-rl.png)

**Sniper Price Levels (`/levels`)** — ATR entry zones, trailing stops, take-profit targets, and live `level_log` tracking:

![Sniper price levels](assets/screenshot-levels.png)

**Chronological Sector Heatmap (`/sectors`)** — Friday-aligned weekly sector returns and rotation momentum:

![Sector heatmap](assets/screenshot-sectors.png)

**Performance & Accuracy (`/performance`)** — realized accuracy curves and track-record audit:

![Performance and accuracy](assets/screenshot-signals.png)

**First-Time Setup Wizard (`/setup`)** — pre-flight GPU/disk checks, Lite/Full/Live profiles, step checklist, and live log:

![First-time setup wizard](assets/screenshot-setup.png)

</details>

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

### First-Time Setup (Guided Wizard & Selective Retraining)

> **Important — Training Time Notice:** Both **initial model training** and **subsequent periodic retraining** are compute-intensive and **take significant time** (Core `lite`: typically ~15–30 min on CUDA GPU / ~40–90 min on CPU; Full: ~45–120+ min on GPU / ~2–4+ h on CPU; depends on hardware, disk speed, and network bandwidth). When you only add new tickers or want to refresh a single instrument or market, use the fast **selective retraining** options (`--scope new`, `--scope assets`, or `--scope market`) instead of retraining the entire 1,969-asset universe.

Trained model weights (`models/`) and SQLite databases (`market.db`, `intraday.db`) are not bundled in Git or the desktop installers. Use the guided **First-Time Setup Wizard** to check your environment (Python, packages, CUDA GPU/CPU, free disk space), initialize default `.env` and JSON configs, download historical data, train models, and run the initial Radar forecast in one command — with automatic checkpointing (`_setup_state.json`) and resume on interruption:

```bash
# Inspect environment (Python, GPU/CPU, disk space) and current readiness
python setup_wizard.py --check

# Option A — Quick Start (Lite, ~15–30 min GPU / ~40–90 min CPU): daily history, Session Split v4, Vol Regime, Sniper Levels & first Radar forecast
python setup_wizard.py --profile lite

# Option B — Full Setup (45–120+ min GPU / 2–4+ h CPU): complete stack including 1H history, OOF calibration, Hybrid Rank, Session Timing & 1H Universal RL
python setup_wizard.py --profile full

# Option C — Live Intraday RL only (~5 min): fast bootstrap for the 24/7 /live 1m/1s monitor
python setup_wizard.py --profile live

# Selective / incremental retraining (avoids retraining all 1,969 instruments)
python retrain_models.py --status                       # Inspect DB coverage & GPU/CPU ETA
python retrain_models.py --scope new                    # Fetch & calibrate only newly added assets
python retrain_models.py --scope assets --assets SBER,GMKN,NVDA,BTC
python retrain_models.py --scope market --market RUS    # Retrain Session Split + OOF + Timing for one market
```

You can also run both setup and selective retraining visually:
- **Windows (`AtratusHub.exe` / `AtratusCli.exe`) & macOS (`Atratus.app` / `.dmg`)**: click **`[SETUP]` First-Time Setup Wizard** for initial onboarding, or **`[TRAIN]` Train / Retrain Models** in *Daily Operations* to pick *Only New Assets*, *Per-Asset*, *Single Market*, *Core*, *Full*, or *Coverage Status* with explicit time estimates.
- **Web UI (`/setup`, `/models`, `/asset/{name}`)**: open `/setup` for initial onboarding, `/models` for the full **Model Training & Selective Retraining** panel with live log streaming, or click **Train / Calibrate asset** directly inside any asset card (`/asset/{name}`).

<details>
<summary>Manual step-by-step setup (advanced)</summary>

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

</details>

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

# 5. Launch the web dashboard (browser or lightweight desktop window)
uvicorn webapp:app --host 127.0.0.1 --port 8000
# or:
python desktop_app.py
```

On Windows, you can install Atratus directly via **`Atratus-Setup.exe`** from [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) (installs to `%LOCALAPPDATA%\Atratus` with an isolated Python 3.12 `.venv` and CPU/CUDA selection), build the installer locally via `installer\build_installer.bat`, or run `run_gtrade.bat` / build **`AtratusHub.exe`** (desktop GUI with a segmented **Simple / Advanced** mode toggle, 5-card Simple home screen including Setup, WebUI, Desktop Window, Daily Update, and Analyst Run with domain skill picker, determinate `0–100%` progress bar, Live RL Auto-Learner, and automatic WebUI shutdown on close) and **`AtratusCli.exe`** (interactive TUI) via `launcher\build.bat`.

On macOS, open **`Atratus-macOS.dmg`** from [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) and drag `Atratus.app` into `Applications` (isolated Python 3.12 `.venv` and data are stored in `~/Library/Application Support/Atratus`; includes the matching macOS Control Hub with segmented **Simple / Advanced** mode switch, Analyst + Skills cards, determinate progress bar, Desktop Window, and Live RL cards; build locally via `bash installer/macos/build_dmg.sh`). For unsigned builds, clear quarantine once if prompted: `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Daily Pipeline & Training

| Command | Role |
| --- | --- |
| `python retrain_models.py --scope new\|assets\|market\|core\|full` | Selective & per-asset model training/retraining orchestrator (`--status` shows DB coverage & ETA; avoids retraining all 1,969 instruments) |
| `python data_engine.py [--assets CSV] [--new-only] [--fast]` | Incremental Yahoo Finance, MOEX ISS, and Binance quote updates + breadth, FINRA, MOEX macro/micro, CBOE/credit, CFTC/ECB, Binance OFI/perps & events (`--new-only` / `--fast` for fast additions) |
| `python intraday_fetch.py --top-up` | Incremental 1H OHLCV top-up into `intraday.db` + hourly RL fact reconciliation (`--reconcile-only` for reconciliation alone) |
| `python predict.py` | Full-universe scoring, live-gate filtering, trade levels, and RL consensus |
| `python performance_tracker.py` | Reconciles `prediction_log`, `level_log`, `recommendation_log`, and TA outcomes |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Runs Stage-2 BH-FDR technical pattern, level, and trend validation |
| `python guru_report.py` / `python guru_tracker.py` | Fundamental value scoring (Lynch, Buffett, Graham, Munger) and 60-day track-record reconciliation |
| `python -m core.session_split --train [--market RUS,US]` | Monthly refit of Session Split v4 cross-sectional models across all 8 markets (or selected markets via `--market`) |
| `python -m core.hybrid_rank --train` | Monthly refit of 5-day cross-sectional Hybrid Rank v2 (trees + Transformer/GRU) |
| `python -m core.vol_regime --train` | Monthly refit of 5-day Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 group specialists) |
| `python train_levels.py` | Fits and out-of-sample gates Sniper ATR entry/stop/target level parameters |
| `python train_timing.py --signal session --by-market` | Fits and gates the 8-market session timing policy (`timing_policy_session.json`) |
| `python train_rl.py` | Trains cross-market DPG, Double-IQL, and 1H Snell execution policies |
| `python live_intraday.py --monitor --telegram` | Streams live `1m/1s` feeds with real-time execution verdicts and optional plain-text Telegram alerts |
| `python live_intraday.py --autolearn --telegram` | Runs 24/7 autonomous feed refresh, TP/SL reconciliation, mistake-driven Online RL updates, and Telegram alerts |
| `python live_intraday.py --bootstrap-rl` | Fast vectorized 1m Experience Replay bootstrap for Online RL policies |
| `python analyst.py run [--skill <slug>]` | Runs structured analyst dossier evaluation (auto-selects matching domain skills or uses an explicit `--skill`) |
| `python analyst.py skills [--enable/--disable <slug>]` | Lists or toggles Markdown domain playbooks in `analyst_skills/` |
| `python desktop_app.py` | Opens Atratus WebUI in a lightweight native desktop window (low RAM, auto-detects project Python) |
| `python policy_status.py` | Computes `policy_status.json` (backtest vs live reconciliation + policy audit) |
| `python backtest.py` | Out-of-sample portfolio & per-asset evaluation (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Read-only SQLite integrity audit and model coverage diagnostics |
| `python alert_bot.py` / `python scheduler.py` | Telegram bot (`/top`, `/live [market]`, `/livealert [on\|off]`, `/signal`, `/risk`, `/digest`) and background pipeline scheduler |

---

## Configuration

- `.env` — local secrets (Telegram bot token/chat ID, optional `SOCKS5_PROXY`; see `.env.example`, never committed).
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
| `GTRADE_LIVE_TG_ALERTS=1` | Enable automatic Live RL signal push alerts in `alert_bot.py` (also toggleable via `/livealert on\|off`) |
| `ATRATUS_PYTHON` | Optional explicit Python interpreter path for `desktop_app.py` |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Optional proxy routing (`auto`, `on`, `off`) with direct fallback |
| `MOEX_LIVE_PROVIDER` | Real-time MOEX provider selector: `auto` (default: `moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`), or explicit `moex_apim` \| `tinvest` \| `finam` \| `alor` \| `bcs` \| `moex_iss` |

<details>
<summary><b>Real-Time MOEX Live Feeds Setup (Zero Delay: MOEX AlgoPack, T-Invest, Finam, Alor, BCS)</b></summary>

By default, anonymous **MOEX ISS** quotes are delayed by 15 minutes. To receive zero-delay real-time `1m` candles, `1s` tick tape (OFI), and L1 order books (`bid`/`ask`/spread) for Russian equities (`TQBR`) without installing any extra SDKs, connect **any one** free read-only broker token or a paid MOEX ISS / AlgoPack API key:

| Provider | `.env` Variable | Real-Time Data | Where to Issue Token / API Key |
| --- | --- | --- | --- |
| **MOEX ISS / AlgoPack (paid)** | `MOEX_API_KEY` | `1m`, `1s` (OFI), full-exchange L1 + `IMOEX` | MOEX AlgoPack / DataShop (`apim.moex.com`) → API Key (`Authorization: Bearer`) |
| **T-Invest API (T-Bank)** | `TINVEST_TOKEN` | `1m`, `1s` (OFI), L1 order book | T-Investments web cabinet → *Settings → T-Invest API Tokens* (select **Read-only**) |
| **Finam Trade API** | `FINAM_API_SECRET` | `1m`, `1s` (OFI), L1 order book | Finam client portal (`tradeapi.finam.ru`) → *API Tokens* (read-only secret key) |
| **Alor OpenAPI** | `ALOR_REFRESH_TOKEN` | `1m`, `1s` (OFI), L1 order book | Alor Developer Portal (`alor.dev` / client cabinet) → *Refresh Token* (read-only) |
| **BCS Trade API** | `BCS_REFRESH_TOKEN` | `1m`, L1 quote (`bid`/`ask`/`last`) | BCS World of Investments web cabinet → *API Tokens* (`trade-api-read` refresh token) |
| **MOEX ISS (default)** | *(none)* | `1m`, `1s`, L1 (15-min delay) | Works out of the box with no token; used automatically as fallback |

**Steps to connect:**

1. Issue a free **read-only** API token from any supported broker above (trading permissions are not required).
2. Copy `.env.example` to `.env` (if not already present) and add your token:

```env
MOEX_LIVE_PROVIDER=auto
# MOEX_API_KEY=your_moex_algopack_api_key
TINVEST_TOKEN=t.your_readonly_token
# FINAM_API_SECRET=your_finam_secret
# ALOR_REFRESH_TOKEN=your_alor_refresh_token
# BCS_REFRESH_TOKEN=your_bcs_refresh_token
```

3. Restart the WebUI (`webapp.py`) or desktop app (`desktop_app.py`).
4. In `auto` mode, Atratus tries configured providers in order (`moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) with automatic failover; set `MOEX_LIVE_PROVIDER=finam` (or `moex_apim`/`tinvest`/`alor`/`bcs`) to pin a specific provider.

</details>

---

## Project Layout

```text
data_engine.py          Daily/weekly quote ingestion (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       1H bar ingestion & hourly RL reconciliation -> intraday.db
predict.py              Full-universe inference, live gating, and signal logging
performance_tracker.py  Live outcome reconciliation across daily, level, TA, and 1H logs
policy_status.py        Backtest vs live policy reconciliation & audit CLI
webapp.py               FastAPI dashboard and JSON API (EN/RU, Dark/Light/System themes)
desktop_app.py          Lightweight native desktop window shell (pywebview WebView2/WebKit + --app fallback)
live_intraday.py        1m/1s multi-market feed collector, CLI monitor, --autolearn & --bootstrap-rl runner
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
scheduler.py            Background data/predict/health scheduler
analyst.py              Structured dossier analyst CLI (`run`, `skills`, `score`, `intraday`, `macro`, `brains`)
analyst_skills/         Modular Markdown domain playbooks (`<slug>/SKILL.md`) for market & event checklists
run_gtrade.bat          Windows interactive pipeline launcher
core/                   Shared quantitative library (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, live_trading, live_rl_online, hourly_tracker, dashboard, ...)
templates/              Jinja2 templates for the FastAPI web UI
launcher/               Windows desktop (AtratusHub.exe) & CLI (AtratusCli.exe) launcher sources
installer/              Windows (Inno Setup 6) & macOS (.dmg / Atratus.app) installers and Python bootstrap
tests/                  Pytest unit and integration test suite
```

---

## Tests & Quality

```bash
ruff check .
pytest -q
```

---

## Academic Background

Developed and defended with honors (*Excellent*) at **Bauman Moscow State Technical University (BMSTU)** as an applied quantitative research and software engineering project.

---

## License & Disclaimer

Licensed under the **PolyForm Noncommercial License 1.0.0** — free to use, modify, and share for noncommercial purposes (personal, research, education, nonprofits). Commercial use requires a separate license. See [`LICENSE`](LICENSE).

Atratus is provided **for research and educational purposes only**. Nothing in this repository constitutes investment, financial, legal, or tax advice, nor a solicitation to buy or sell any financial instrument. Past or simulated performance does not guarantee future results. The software is provided "as is", without warranty of any kind, and you assume full responsibility for any decisions made using its output.
