# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[**English**](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Multi-asset machine-learning trading-signal engine.** A per-asset ensemble (CatBoost + LSTM + Transformer + TCN) over 847 markets - crypto, US / European / Russian equities, indices, rates, volatility, bond and sector ETFs, forex and commodities - with walk-forward selection, calibrated probabilities, Kelly sizing, tail-risk controls, a FastAPI dashboard, and an autonomous, statistically-gated research agent. Signals only, human-in-the-loop - no auto-execution.

> **Disclaimer.** Atratus is a research and educational project. Its output is a set of model predictions - **not financial advice and not a recommendation to buy or sell any security**. Markets carry risk and you can lose money. The software is provided "as is", without warranty of any kind. Use it at your own risk; do your own research and consult a licensed professional before making any financial decision. See [Disclaimer](#disclaimer) in full.

[![Download the Android app](https://img.shields.io/badge/Download-Android%20APK-brightgreen?logo=android&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus.apk)

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Web UI](#web-ui)
- [Screenshots](#screenshots)
- [Auto-research agent](#auto-research-agent)
- [Per-asset adoption](#per-asset-adoption)
- [Analyst agent](#analyst-agent)
- [Self-maintaining loop](#self-maintaining-loop)
- [Live-accuracy gate and recalibration](#live-accuracy-gate-and-live-recalibration)
- [Telegram bot](#telegram-bot)
- [Publishing signals to the landing site](#publishing-signals-to-the-landing-site)
- [Mobile app](#mobile-app)
- [Tech stack](#tech-stack)
- [Requirements](#requirements)
- [Environment and GPU](#environment-and-gpu)
- [Quick start](#quick-start)
- [The launcher menu](#the-launcher-menu)
- [Daily use](#daily-use)
- [Training](#training)
- [Network](#network)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Tests](#tests)
- [License](#license)
- [Disclaimer](#disclaimer)

## Features

- **One model per asset, not one model for the market.** Every asset trains its own ensemble of four members (CatBoost, LSTM, Transformer, TCN), and the champion is chosen by how accurately it calls the NEXT BAR, walk-forward, with an embargo against leakage. Until 2026-09-12 a backtest Score chose it instead; that Score is still computed and still reported, it simply no longer decides, because the prediction is the product and profitability is the backtest's question. `GTRADE_CHAMPION_BASIS=score` restores the old rule exactly. This is the central design decision, and the counts below are what it costs and what it buys.

  As of 2026-09-05: **847 tickers in `FULL_ASSET_MAP`, 838 of them trained, 9 awaiting a first train.** The gap is not decay. A ticker is added to the map the moment it is worth following, and training it is a separate, expensive act, so the map always runs ahead of `models/`. The nine are recent listings and index additions; `[5F] Fill in / repair champions` is the entry that closes it.

  Of the 838, **535 were retrained on 2026-09-04 under the adopted genome `4_4_5` and promoted; 303 kept the champion they had**, because champion-challenger only replaces a champion the new model beats. The margin is `GTRADE_CHAMPION_ACC_MARGIN` (0.005 of accuracy) since 2026-09-12, and was 0.2 of Score before it; the first retrain on the accuracy basis promotes every asset once, because no champion stored under the old rule carries an accuracy to be compared against. That split is the mechanism working, not a failure - and 211 of those 303 are why the section on serving a per-asset genome exists.

  There are also **four model sets on disk whose map entry is gone** (`avb`, `eqr`, `wbs`, `brkb`). Three are assets dropped from the map. The fourth is a rename: Berkshire moved from `BRKB` to `BRK-B`, whose model filename is `brk_b`, so a trained model was orphaned and the asset now counts as untrained. Renaming a map key without moving its model files does that silently, and `[M] Model Health` is where it shows.
- **Honest, calibrated signals.** BUY / SELL / WAIT with a calibrated probability, per-asset tuned thresholds, and a live accuracy track record that reconciles each prediction against the realized next-bar move.
- **Risk-managed by design.** Kelly-based position sizing, drawdown stops, sector-exposure and correlation checks, and a Taleb risk gate that shrinks size when an asset's volatility climbs into the upper part of its own history and allows no new entry, long or short, at the very top.
- **Prices, not just calls.** A daily trade-level sheet turns each signal into numbers you can act on: an ATR entry zone around the last close, an emergency stop that trails the position, and a size derived from the distance to that stop and clipped by the risk limits. The same entry zone and stop appear on each asset's own page, every issued set is journalled and later scored against the bars that followed, and the two ATR multipliers behind them can be fitted over the whole history and are adopted only if a held-out slice agrees. Execution stays manual.
- **Rich feature set.** Returns and volatility-normalized returns, tail risk (kurtosis / skew / VaR), RSI / MACD / SMA / ATR, weekly and cross-asset correlations, cross-asset lead-lag, calendar position, and a macro regime read (10y yield, VIX, dollar).
- **Autonomous research agent.** A quality-diversity (MAP-Elites) search over features, labels and transforms, with a rigorous held-out adoption gate (Wilcoxon signed-rank + Benjamini-Hochberg + cross-run replication) so nothing is adopted on noise. Never touches production automatically.
- **Instant FastAPI dashboard.** Reads ready-made predictions from the database (no TensorFlow at serve time), so it starts immediately - signal radar, per-asset detail, portfolio analytics, an interactive risk manager, and a what-if backtester.
- **A second opinion that cannot see the first.** An analyst agent reads bars, volatility regime, fundamentals and the event calendar and returns a discrete judgment - a direction, a conviction, a risk and its reasoning - never a percentage, so each judgment cell accumulates history and can be recalibrated. It is walled off from the ensemble's probability and signal by two tests. Nothing it says reaches a decision until it beats three baselines over 500 scored judgments.
- **The card finally quotes a payoff.** Each asset page shows what a long and a short in it have historically been worth per bar, in percent with an 80% band, fitted from the verified prediction journal. It is frequently negative, and it is shown negative.
- **Value overlay.** A "Guru Council" (Lynch, Buffett, Graham, Munger) as a long-term fundamentals overlay for real stocks, tracked at a 60-day horizon while the ML signal stays primary.
- **Session Split & High-Conviction Confluence Engine.** Decomposes daily price moves into overnight gap and regular trading sessions across 6 markets (`RUS`, `US`, `EU`, `COMMOD`, `CRYPTO`, `FOREX`). Unites 4 independent systems (5-head tabular ML ensemble with cross-sectional tail conviction $z$-scores, sector momentum deciles, volatility storm veto, and 1H Snell RL limit execution) into high-conviction trade setups achieving **65–75%+ directional precision**.
- **All-Market Session Timing Policy (ADOPT Status).** Out-of-sample calibrated hold/exit policies promoted to active trading across all 6 markets (`RUS`: 68.2% hit / +69.7 bp/bar, `FOREX`: 70.1% hit / +7.9 bp/bar, `COMMOD`: 52.6% hit / +19.4 bp/bar, `CRYPTO`: 51.2% hit / +20.9 bp/bar, `EU`: 52.9% hit / +3.0 bp/bar, `US`: 52.1% hit / +1.4 bp/bar).
- **Universal Reinforcement Learning (Three Coordinated Engines).** Applied across all 840+ assets: (1) Stateful GRU Shreve-Soner continuous no-trade bands with transaction cost bounds (`models/rl/dpg_universal.npz`), (2) Offline CatBoost Double-IQL for position sizing, and (3) Finite-Horizon Snell Envelope optimal stopping on 1H bars (`WAIT PULLBACK` vs `EXECUTE NOW`).
- **Hourly Fact Reconciliation Engine.** Continuously reconciles hourly model recommendations against actual market closes, tracking real-time hit/miss rates, model productivity breakdown, and realized alpha.
- **Quality Relative Strength.** 12-month forward track record (+0.43%/month, 66.7% win rate) with adaptive HAR range volatility book sizing.
- **Standalone Desktop Launchers.** Native Windows dark-theme GUI (`AtratusHub.exe`) with embedded live logging and categorized commands, paired with an interactive console terminal (`AtratusCli.exe`).

## How it works

1. `data_engine.py` downloads up to 15 years of daily and weekly quotes from Yahoo Finance and MOEX into `market.db` (SQLite). PEPE and SHIB come from Binance instead: Yahoo rounds them to 1e-6 and 1e-8, so 90% and 81% of their closes repeated the previous one and a single rounding step read as a 20% move. Every run ends by rebuilding `market_breadth`, the book-wide breadth feature, which nothing else refreshes, and then tops up `finra_shvol`, FINRA's daily short-sale volume for the US names (`finra_fetch.py`; `python finra_fetch.py --days 2200` backfills about six years by hand).
2. `train_hybrid.py` builds the features (above), trains the ensemble, and saves the champion together with its scaler and probability calibrator, chosen by walk-forward accuracy on the next bar. The quality report carries `Ens_Acc` and `CB_Acc_Mean` beside the older columns: those two are averaged over every fold, while `CB_Acc` belongs to the champion fold alone. It also carries the **direction yardstick**: `Dir_Acc` is accuracy on the next bar's direction whatever label the model trained on, `Dir_Base` the same for "always the validation majority", `Dir_Edge` the difference, and `Dir_Edge_Clean` the difference on bars that moved at least half the median move (noise days left out), with their row counts `Dir_N` and `Dir_N_Clean`. `Ens_Acc` is accuracy on the model's OWN label, so two genomes with different labels cannot be compared on it; `Dir_Edge_Clean` can.
3. `predict.py` prints BUY / SELL / WAIT with confidence for all assets.
4. `backtest.py` checks champions on held-out data: PnL, win rate, Sharpe, directional accuracy, Brier, alpha vs buy & hold.
5. `risk_manager.py` and `portfolio.py` do position sizing, loss limits and correlation checks. Tail risk is gated by Taleb risk (where today's volatility sits in the asset's own history, 0 to 1): size shrinks above 0.70, no new entry either side above 0.85. See [Taleb risk](#taleb-risk).

Supporting layers: a **Guru Council** value overlay (`guru_report.py`, shown only for assets with real fundamentals), news sentiment (`news_analyzer.py`), a market regime / fear-greed read, and `db_check.py`, a read-only audit of `market.db` (freshness, OHLC sanity, gaps, coverage).

The Telegram bot sends signals every hour.

## Web UI

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

Lightweight web interface - no TensorFlow needed, reads predictions from the database, starts instantly. Pages:

- `/` - signal radar: BUY / SELL / WAIT per asset with confidence, live accuracy, a Taleb risk column (0-100), a live market-breadth panel and regime / fear-greed gauges, and a line saying how much of the asset map the snapshot covers and why the rest is absent (no champion, or no bar dated today)
- `/asset/BTC` - per-asset detail: price and candle charts, signal history (built from the signal the radar showed: a call the live gate held back is marked `gated BUY` and opens no position), model consensus, Taleb risk, the Guru Council value verdict (N/A for non-stocks) with on-demand recalculate, the **intraday reach odds** ("Reaches up/down today") with an **Update hourly bars** button that tops up that one asset, the **expected payoff** for a long and a short in that asset, the **analyst's own call** for each horizon (1 and 20 trading days by default), labelled with the day it resolves, with its reasoning, and its latest call on the **next session** (open to close, gap, range, stand aside) with the outcome once the session has closed
- `/analyst` - the analyst agent: how many judgments it has made and how many are scored, interval coverage, the latest judgments with forecast against outcome, a button that runs a pass, and an **Intraday** block: each of the four session questions against its baseline with its verdict, and the latest session calls with their outcomes
- `/levels` - the trade-level sheet: entry zone, stop and position size per active signal, with a reason on every row that has none
- `/portfolio` - portfolio analytics over open positions: diversification score, sector-exposure heat, held-asset correlation, per-position warnings
- `/whatif` - what-if simulator: "what if I had invested $X, N days ago, following the signals", with an equity curve and per-asset breakdown
- `/risk` - interactive risk manager: open / close positions, edit and persist risk limits, halt / resume trading, plus a Taleb risk watchlist
- `/loop` - self-maintaining loop: daily cycle status and drift proposals, with one-click approve of a champion-challenger retrain
- `/guru` - value overlay: the council verdict next to the ML signal, with a 60-day accuracy track record and a one-click **Recalculate all** that re-scores every stock in the background
- `/experience` - what the search has learned: the funnel from every genome ever
  tried down to the one adopted, per-lever yield, one genome's full record with its
  A/B verdicts and its nearest neighbours by shared genes, and live accuracy per
  model generation. Read-only and derived: it joins the research journals on each
  request and stores nothing
- `/sessions` - session split & high-conviction confluence: overnight vs regular day session calls across 6 markets, active Timing policy table with all 6 markets in ADOPT status (+1.4 to +69.7 bp/bar net), and the High-Conviction Confluence panel (65–75%+) combining tail conviction, sector momentum, volatility veto, and 1H RL execution advice (`WAIT PULLBACK` vs `EXECUTE NOW`)
- `/hybrid` - hybrid rank: 4-head tree ensemble on group-median relative targets, ranking relative momentum within sectors and asset classes
- `/strength` - relative strength: 12-month forward track record (+0.43%/month, 66.7% win rate) with adaptive HAR range volatility sizing
- `/rl` - universal reinforcement learning: coordinated continuous Shreve-Soner DPG bands, CatBoost IQL sizing, and 1H Snell Envelope execution policies with live status and retrain controls
- `/intraday` - hourly recommendations & fact reconciliation: real-time 1H bar predictions matched against subsequent price moves, live Hit/Miss odometer, and on-demand reconciliation
- `/market`, `/sectors`, `/correlations`, `/performance`, `/news`, `/models` - analytics pages

`/research` and `/experience` are deliberately off the nav bar and reached with Cmd/Ctrl-K, so the top row stays the pages looked at daily.

Same data as JSON under `/api/...`. Pages auto-refresh; a Cmd-K palette jumps to any asset or page; a ticker tape of top movers runs along the bottom. Works from a phone on the same network.

## Screenshots

**Signal radar** - the home dashboard: market regime and sentiment gauges, breadth, accuracy leaders, and the strongest live signals with their track record.

![Signal radar](assets/screenshot-radar.png)

**Per-asset detail** - candlestick chart with the model recommendation (per-model probabilities, tuned BUY / SELL thresholds) and the champion card (ensemble mode, training score, trust status).

![Per-asset detail](assets/screenshot-asset.png)

**Signals on the price** - historical BUY / SELL calls plotted on the price line, with a selectable time range.

![Signals on the price](assets/screenshot-signals.png)

**Console output** - `predict.py` prints BUY / SELL / WAIT for every asset with the calibrated probability, the ensemble mode and the Taleb tail-risk read.

```text
$ python predict.py
  REAL-TIME RADAR  |  2026-07-12 02:31

  BTC      BUY    p=0.62  STACK  taleb=0.3
  ETH      WAIT   p=0.51  STACK
  NVDA     BUY    p=0.66  STACK  taleb=0.4
  SBER     SELL   p=0.38  STACK  taleb=1.2
  EURUSD   WAIT   p=0.49  STACK
  GOLD     BUY    p=0.58  STACK  taleb=0.2
```

## Auto-research agent

The feature set can be extended at train time through a constrained transform DSL in `core/feature_dsl.py` (z-score, ratio, lag, diff, rolling, interaction, cross-asset lead-lag over existing columns - no `eval`). Point `GTRADE_DSL_SPECS` at a JSON file of specs and list their names in `GTRADE_EXTRA_FEATURES`; with both unset, training is unchanged.

`auto_research.py` (a local tool, run via `auto_research.bat`) automates the search - a quality-diversity (MAP-Elites) illumination over feature, label and transform genomes, or a simpler forward selection. A proposer suggests a candidate, a cheap CatBoost-only pre-screen drops the obvious losers, and the cached baseline is compared against the candidate. The default proposer is an evolutionary search with no LLM and no API key; `GTRADE_AR_PROPOSER=llm` uses a model instead (Anthropic by default, OpenAI or any OpenAI-compatible endpoint such as Mistral or a **local Ollama** via `GTRADE_AR_LLM=ollama`).

The genome also carries **relative model-hyperparameter genes** (a depth delta, learning-rate and iteration multipliers, a lookback delta - applied on top of each asset's tuned baseline, never as one absolute number for all assets), **net-hygiene genes** (seed-averaging, per-net calibration, uniqueness weighting) and the **triple-barrier label** (its window doubling as the horizon). The same levers are searchable one-at-a-time via the `hyper`, `nets`, `thresholds`, `regime` and extended `labeling` axes in the launcher menu.

Selection-time TUNING is searchable too: a threshold margin and neutral-band delta applied over each asset's own tuned thresholds, and the regime-filter mode (both / off / SMA-only / Taleb-only). The QD archive niches now also key on WHICH lever group a genome touches, so one lever class cannot monopolize the map, and a cheap mid tier (4 assets at half epochs, `GTRADE_AR_TIER=0` to disable) drops clearly-negative candidates before they earn a full training run.

**Illumination mode (`GTRADE_AR_ILLUM`, default `cb`).** What the QD search
trains while it fills the archive. Under `cb` every neural member is replaced by
a constant 0.5, which makes one search step cost seconds instead of minutes - but
it also means the archive, and therefore every elite the run proposes, is a pure
CatBoost selection. A net-only mutation scores exactly like its parent under that
screen, which is why the `nets` emitter is withheld from the bandit there. Set
`full` and the search trains the tier assets with real nets instead, re-keys both
baseline and candidate onto the active basis, and restores the `nets` emitter, so
the search can finally chase a neural lever. It costs roughly 12x per candidate
and is only meaningful together with `GTRADE_AR_SCORE_BASIS=net_auc`: the nets do
not reproduce bit-for-bit on GPU, so on the raw Score basis a full illumination
ranks noise. The launcher warns if the two are mismatched. One caveat that is
silent rather than loud: archive fitness is stored in the units of whichever
basis produced it, so `_qd_archive.json` must be cleared when the basis changes,
or Score-scale elites (1.5 to 8.9) will never lose their niche to an AUC-scale
challenger (~0.01).

Re-gating stored candidates (`--regate`) is **crash-safe**: every finished candidate checkpoints to `_regate_progress.json` and its trains are cached by genome signature, so an interrupted multi-day run resumes where it stopped (as long as the market data has not refreshed in between) instead of restarting from zero.

**It never touches production.** Candidates train into isolated temp directories, and a winner is flagged only after clearing a separate held-out set under a one-sided **Wilcoxon signed-rank** test (with a practical effect-size floor, a **Benjamini-Hochberg** correction across candidates, an iteration budget, and a **cross-run replication** gate) - designed to reject improvements that are only noise. Adopting a flagged winner stays a manual full retrain.

**What the gate measures, and what production decides on.** These were one
constant until they came apart in the open. The search basis is picked for
signal-to-noise: raw Score cannot measure a neural change on this box, so the
campaign searches on `net_auc`. That is an argument about measurability and says
nothing about the quantity production promotes on. On 2026-08-18 an A/B passed on
a mean `net_auc` gain of +0.036 over 14 held-out assets while the same rows, same
models, carried 3 promotions against 10 demotions on Score - rank correlation
between the two of -0.24. The retrain it authorised then kept the champion on 23
of the first 29 assets. Three things came out of it:

- `GTRADE_AR_DECISION_BASIS` lets a campaign name the basis an ADOPTION is judged
  on separately from the one the search optimises. Unset means "the same one", so
  every existing campaign is unchanged; both are frozen for the campaign's life.
- the A/B now also reports the decision production will actually make: how many
  held-out assets would be **promoted** and how many **demoted** at the same
  `+0.2` margin `train_hybrid` uses, with a sign test. A candidate that would
  take a champion away from more assets than it wins is refused whatever the mean
  says.
- a finding from an axis run is offered to the A/B twice: bare, and **composed
  onto the running reference** (`axis:labeling+ref`). The bare form answers "is
  this better than nothing"; only the composed one answers the adoption question,
  "is what runs better with it".
- the **gate size is asked in the launcher**, `[0d]` inside `[AL]`, and one answer
  moves both gates: the search's own held-out set and the final A/B. It is a
  resolution choice, not a preference. The smallest gain a gate can separate from
  noise is `14 -> +2.80`, `40 -> +1.66`, `80 -> +1.17`; the one genome ever
  adopted measured **+1.63**, under the resolution of the 14 it was measured with.
  The list is grown rather than redrawn, so every asset already in it stays and
  earlier measurements remain comparable.

### One yardstick: next-bar direction

Every candidate is now also measured on the same question, whatever label it
trained on: is the next bar's direction called right more often than "always the
validation majority"? The bases are `dir_edge` and `dir_edge_clean` (the second
leaves out bars that moved less than half the median move). They are search
basis `8` and `9` in `auto_research.bat`, and `dir_edge_clean` is the default
**decision basis** in `[AL]` and `[ABC]` (answer `4`, or Enter).

On these two bases the A/B is **precision-weighted**: each held-out asset's
delta is weighted by `1 / (0.5/N_candidate + 0.5/N_reference)`, its row counts,
and tested one-sided. An asset scored on 40 clean days no longer counts as much
as one scored on 400. An A/B also refuses a candidate whose mean `Ens_Acc` over
the held-out assets is not above the mean `Base_Acc`, the no-model barrier
`train_hybrid` scores on the same folds and label.

The RL director is paid on the same yardstick. On a direction basis, every cycle
that gated at least one candidate earns `(clip(z, -1, 1) + 1) / 2` per hour,
where `z` is the best candidate's one-sided p-value turned into a z-score. The
bandit therefore learns from the nine cycles in ten that never reach an A/B, not
only from the tenth. A pass or a replication still pays on top. After each run,
once the LLM and the evolutionary proposer have ten direction-basis cycles each,
one line compares their mean best edge per cycle. One model over every asset was also measured against one model per asset at 1, 5 and 10 bars (2026-10-01, the same rows and date folds, 792 paired assets): it lost at each, by 0.004 to 0.006 AUC at p below 0.002, so the per-asset system stays and the measurement is no longer part of the project.

Permanent cross-run memory: `_ar_tried.json` (no candidate is re-tested), `_ar_eval_cache.json` (base trainings reused until new data arrives) and `_ar_findings.json` (the cumulative findings journal), so the budget buys **new** experiments every run.

**Research wiki (optional, `GTRADE_AR_WIKI=1`).** Distills the append-only findings journal into a compounding, self-maintained knowledge base (Karpathy's "LLM Wiki" pattern): after each run an LLM folds new findings into a few interlinked markdown topic pages under `_ar_wiki/`, tagging claims by confidence and reconciling contradictions, and the proposer reads that distilled wiki instead of only the last few findings. The pages also render read-only on `/research`. Off by default (byte-identical).

**RL search scheduler (optional, `GTRADE_AR_RL=1`).** A learned budget allocator over the QD child sources: a discounted Thompson-sampling bandit (with a two-phase context and a guaranteed exploration floor) learns which of nine emitters - feature / hyperparameter / net-hygiene / tuning mutations, crossover, LLM proposals, surrogate picks, a CMA evolution strategy over the continuous genes, and a novelty emitter that targets empty archive niches - actually produce archive improvements, and spends the experiment budget accordingly. Curiosity-based parent selection favors elites whose children keep succeeding. The statistical adoption gate is untouched: the scheduler decides only what to TRY, never what passes. It self-disables within a run if it underperforms the uniform baseline (estimated live from its own exploration draws), and its arm posteriors are printed at run start/end - no black box. Off by default (byte-identical uniform search); toggle in the `auto_research.bat` menu, state in `rl_scheduler_v1.json`.

### Running it

`auto_research.bat` (or `python auto_research.py`) opens a menu. Every answer has
a working default, so pressing Enter through it is a valid run.

| Prompt | What it decides |
| --- | --- |
| `[0]` Action | `1` searches for new candidates; `2` re-gates candidates already stored, reusing their cached trainings |
| `[1]` Mode | `1` qd, the flagship MAP-Elites over the whole genome. `2` features, `3` labeling and pruning, `4` hyper / nets / thresholds / regime, `5` your own axes list. Axes search one lever at a time and do NOT compose, so a list runs them in sequence rather than together |
| `[1a]` Label | The label the whole run uses - the base and every candidate alike - so this is what decides which questions the run can even ask. `1` next-bar direction, `2` triple-barrier at 20 bars, `3` triple-barrier at a horizon you type. The `weighting` axis is a no-op under `1`: a next-bar label spans a single bar, the uniqueness weights come out all ones, and every candidate equals the base |
| `[2]` Proposer | `1` evolutionary, needs nothing. `2` local Ollama, `3` Anthropic, `4` OpenAI. Each then asks for a model name (`auto` picks the largest installed Ollama model) |
| LLM only: max tokens | Cap on one reply, `0` for none. A reasoning model needs room; too small a cap truncates the proposal into an unusable one |
| LLM only: timeout | Seconds for ONE call, `0` for no limit. A timeout is not retried, so a value that is too small quietly costs the whole LLM arm for the run. The 600s SDK default is short for a large local model |
| LLM only: reflect | `2` makes the model first write one line on why the recent experiments failed, then propose with that in front of it. One extra call per step |
| `[3]` Budget | How many NEW candidates this run. Past candidates are never re-tested |
| `[4]` Objective | How per-asset lifts become one number. `mean` by default; `cvar` and `min` optimize the worst assets instead of the average. Six options, table below |
| `[4b]` Score basis | `1` raw ensemble Score, `2` the neural contribution, `3` the nets' own AUC, `4` net gain, `5` ensemble AUC, `6` ensemble ACCURACY, `7` pooled trade t, `8` direction edge, `9` direction edge without noise days. See below and [One yardstick](#one-yardstick-next-bar-direction) |
| `[5]` Research wiki | `2` folds this run's findings into the knowledge base under `_ar_wiki/` and lets the proposer read it. Uses the LLM backend, so it costs one call at the end. Off by default |
| `[6]` RL scheduler | `2` lets the bandit allocate the budget across child sources instead of drawing uniformly. Off by default; it never affects what passes the gate |
| Illumination | Not a prompt: `GTRADE_AR_ILLUM` in the launcher's knobs block. `cb` (default) illuminates the QD archive on the CatBoost-only screen, `full` on real nets. See below |

**Choosing the objective.** Every candidate produces one Score delta per
held-out asset. The objective is how those numbers become the single value the
adoption gate tests.

| Objective | What it computes | Pick it when |
| --- | --- | --- |
| `mean` | Average lift across the held-out assets | Default. The book as a whole should improve, and one asset getting worse is acceptable if others gain more |
| `min` | The worst asset's lift | Nothing may regress at all. The strictest and the noisiest: a single unlucky asset decides the verdict |
| `median` | The middle lift | Same intent as `mean`, but you suspect one or two extreme assets are dragging the average around |
| `cvar` | Average of the worst quarter | The floor matters but `min` is too jumpy. Usually the better "do no harm" setting |
| `trimmed_mean` | Average with the single best and worst dropped | You want `mean` without the one lucky and the one unlucky asset (the menu calls this one `trimmed`) |
| `sharpe` | Mean divided by the spread of the lifts | Consistency across assets matters more than the size of the average gain |

`sharpe` is dimensionless, so it clears its own floor
(`GTRADE_AR_ADOPT_SHARPE`, default 0.5) rather than the Score-delta floor the
other five share. Changing the objective changes what "better" means, so runs
are comparable only within one objective; the result cache keys on it for that
reason.

**Can neural_lift be the objective?** It already can, through a different
setting. The objective decides how per-asset numbers are reduced; the *basis*
decides which number is measured in the first place.

```
GTRADE_AR_SCORE_BASIS=neural
```

scores each candidate on the neural contribution (the full ensemble minus a
CatBoost-only run) instead of the raw ensemble Score, and it composes with any
of the six objectives above. The `neural_lift` figure printed next to each
verdict is exactly that quantity, always reduced by `mean` for reporting.

It is menu item `[4b]`, which also offers a third basis, `net_auc`: the neural
members' own probabilities, scored as a fold-averaged AUC. Unlike the two Score
bases it is a rank statistic on raw probabilities, so it does not inherit the
Score's instability (measured: on an identical pair of runs the Score moved 129%
of its own noise floor and `net_auc` 6% of its own), which makes it the basis to
use whenever the nets are the subject.

That distinction stopped being academic in August 2026. Five attempts to lift the
neural members - engineered features, a 25-year pretraining set, the adopted
genome, giving the nets their own feature set, and net hygiene - all measured
flat or negative, and the conclusion drawn was that the labeling was the ceiling.
It was not. `build_sequences` was assembling a window that ended one bar BEFORE
the labelled row, so every sequence model was asked to forecast a move starting
from a bar it had never been shown, while CatBoost trained on exactly that bar.
The nets scored 0.5155 AUC, a coin. With the window fixed they read 0.60 and
several assets now beat CatBoost outright. The five earlier results were not
refuted by this, they were never measured, and each is worth re-running.

The practical lesson is in the controls, not the bug: a control has to be a
quantity the change cannot reach, and "cannot reach" has to be checked in the
code rather than assumed from the name. Two clean runs were discarded here
because the control was a CHAMPION-fold statistic, and the champion fold is
chosen by the ensemble's own score - so the nets moved it without CatBoost
changing at all. The honest control is the fold MEAN (`CB_AUC`), which reads
identically whether the nets are real or stubbed out.

Budget is not wall-clock. Under the default `cb` illumination the search phase is
cheap (a CatBoost-only screen, well under a minute per candidate on a GPU) and
the cost is the final gate, which trains the elites in full on the held-out
assets; a 15-candidate run is hours, not minutes. Under `GTRADE_AR_ILLUM=full`
the arithmetic inverts: the search itself becomes the bill at roughly nine
minutes per candidate, so a 100-candidate run is most of a day. `Ctrl+C` is safe
at any point - finished work is cached, the archive persists, and a re-run
resumes where it stopped.

Before spending a long budget, measure what the run can actually resolve:
`ab_noise.py --unit tier --seeds 1000,2000,3000` retrains one identical config
under different seeds and prints the spread next to the adoption floor. A search
whose candidate deltas are smaller than that spread is ranking noise. Run it in
the GPU environment - on CPU the training repeats bit-for-bit and the spread
reads zero, which is the one answer guaranteed to mislead.

Reading the output: `SCREEN_SKIPPED` is the cheap pre-screen doing its job, not
an error. What matters is the per-axis verdict line at the end, and only a
winner that clears the held-out test, the effect floor, the multiplicity
correction and the replication gate is worth acting on. Nothing is adopted
automatically - adopting stays `python adopt_genome.py` followed by a full
retrain.

**Using a local model.** Settings live in `.env` and the agent reads that file:

```
GTRADE_AR_LLM=ollama
GTRADE_AR_LLM_MODEL=gemma4:12b
GTRADE_AR_LLM_TIMEOUT=3600        # seconds per call; the 600s default is short
                                  # for a large local model on CPU
```

Menu answers override the file, so the model picked at the prompt wins. Every
call is traced to the console (`[llm] genome: asking ollama/... , N char prompt`
then the reply size and elapsed seconds), so a slow or empty local model is
visible rather than silent. A model that does not fit in RAM will be slow enough
to hit the timeout; if it does, the run says so once and finishes on the
evolutionary operators.

### How wide the gate is measured

Menu item `[4c]`. The final gate ran on a hardcoded fourteen assets for months,
and the width was selectable only from the campaign launcher `[AL]`, never from
`[RS]` itself.

Width is the lever because the gate, not the search, is the binding constraint.
Held-out Score deltas carry a spread of about 3.74, so the smallest effect a
gate can resolve is `2.8 * 3.74 / sqrt(n)` against an adoption floor of 0.5:

```
n =  14   resolves 2.80      n =  80   resolves 1.17
n =  40   resolves 1.66      n = 440   resolves 0.50
```

Below roughly 440 assets the gate cannot see an effect the size of its own
adoption floor, which is why a null verdict from it was never a null result.
Every verdict prints its own power line with the `n` it would have needed; take
that number rather than guessing one.

The list is built by `ab_build.py --search-gate N`, the same call `[AL]` makes.
It GROWS the current gate instead of replacing it, so earlier measurements stay
comparable, and it drops what a gate cannot score honestly: assets with too
little history, and assets whose price is quoted too coarsely to carry a one-bar
sign. Of the 847 assets in `FULL_ASSET_MAP`, 743 are eligible.

The cost is the four members. Measured per arm, a 14-asset gate is 33 minutes
and 40 assets about 95, while the older `PROGRESS_SEED` figure is an order of
magnitude higher, so treat several hundred assets as an overnight-to-days run
and read the real time off the progress console. The CatBoost-only screen is
about 12s per asset, and `[4c]` offers it as a second question, but it sets
every net probability to a constant 0.5: a candidate that helps only the nets
reads as exactly zero on it.

### Running the whole cycle unattended

`auto_loop.py` runs search, gate, A/B and adoption in sequence with no prompt,
and stops before the retrain. It is a state machine, not a model pressing the
menu buttons. Of the nine questions the menu asks, one is an open choice (the
axes) and two are budget; the rest are a lookup from the score basis or a
setting that must be frozen before anything is measured. Letting a model pick
the basis, objective or alpha after seeing a verdict would be p-hacking on a
schedule, so those live in `CAMPAIGN` at the top of the file, are frozen on the
first cycle and re-checked on every one. Nothing in that file decides whether a
result counts: that stays with the Benjamini-Hochberg gate in `auto_research`
and with `ab_build.verdict`.

```
python auto_loop.py               # cycle until an adoption, a failure or --stop
python auto_loop.py --dry-run     # the phase it would run now, touching nothing
python auto_loop.py --status      # the stage it is in, plus recent history
python auto_loop.py --hours 12    # add a deadline instead of running open-ended
python auto_loop.py --stop        # ask a running loop to stop cleanly
```

It keeps cycling until something is adopted. A failed A/B is not an ending: the
candidate is recorded as measured against this reference, the next cycle takes
the next gate-adoptable elite, and when none is left it goes back to searching.
Every phase prints a banner with the cycle number, the stage, the reference, the
campaign and the load it is running under, and the same stage is published to
the `/research` page so a run that started overnight can be read from a phone.
When an adoption finally happens the loop stops and prints the full report:
evidence with its p-value and floor in the right units, the genes that leave
their default, the training env a retrain will run under, the previous adoption
for comparison, and the genome itself. It is also written to
`_auto_loop_report.txt`, because a night of scrollback buries it otherwise.

The phase is derived from the files each cycle rather than stored, so a phase
run by hand leaves the loop in the right state. The campaign is also checked for
settings that contradict each other: `GTRADE_AR_SCREEN=1` on a net basis (the
screen stubs every neural member to a constant, so every candidate screens
alike), or `GTRADE_AR_ILLUM=full` on the raw Score basis (net training does not
reproduce on this GPU, so the archive would rank noise). Those rules used to
exist only as prose in the launcher's REM block, where a human reading the menu
applied them.

The phases are the same commands as by hand: `auto_research.py`,
`ab_build.py --auto`, `ab_build.py --run`, `adopt_genome.py --auto`. It stops
after an adoption on purpose: `models/` still holds the previous generation
until `train_chunked.py` runs, so a second adoption would stack two genome
changes onto one un-retrained model set.

**Stopping and resuming.** `python auto_loop.py --stop` asks a running loop to
finish its phase and exit, and `--status` prints where it stands. Killing it is
safe too: it costs only what the running phase had not checkpointed, and every
phase resumes on the next start. The search saves the archive after every genome
and banks the signature before evaluating it, so at most one genome is lost. A
finished A/B arm is cached by genome signature, so a restart re-reads it instead
of retraining. Held-out training caches per chunk under `GTRADE_AR_TRAIN_CHUNK`
(0, the default, is one process for the whole subset exactly as before), so an
interrupted arm loses one chunk rather than all 8 to 11 hours. That is the same
trick `train_chunked.py` uses on the production retrain, for the same reason.

**Load.** Net training on this box is host-bound, not compute-bound: the models
are small enough that the GPU is busy about 5 ms per step and idle 50 ms, so
roughly nine tenths of the wall clock is Python and TensorFlow bookkeeping
between steps. That is why adding concurrency *inside* a process does not help.
A second neural slot was tried on 2026-08-17 and every unit came back empty:
assets carry different sequence lengths, and two of them sharing one TF graph
produced models built for one length being handed another's data. It stays at 1.

The parallelism that does work is by PROCESS. `GTRADE_AR_TRAIN_JOBS` runs that
many training chunks at once, each a separate `train_hybrid` with its own graph,
so that failure cannot happen at all. `split_load` divides what is sized against
the whole box (the TF pool and the CatBoost threads) between them. Measured on
the four tier assets:

```
1 process    624.8 s   peak VRAM 3097 MiB
2 processes  458.8 s   peak VRAM 3956 MiB
```

27% faster, both returning all four rows. Each process is 43% slower than it was
alone; the gain is purely overlap, which is what a host-bound workload looks
like. `GTRADE_AR_TRAIN_CHUNK` is a CAP on assets per chunk, not a target: the
effective size is the smaller of it and `ceil(assets / jobs)`, because at 7 it
never split the 4-asset search unit at all and the parallel path was dead
exactly where the loop spends its time. The cost is headroom: 3956 of 4096 MiB leaves 140 MiB, so if a unit ever
dies out of memory the retry drops to one process and the fix is to lower
`GTRADE_TF_POOL_PCT`, not to raise the job count. `GTRADE_WORKERS` is
deliberately left derived: a holdout arm already holds about 6 GB with 4.1 free,
so raising it trades a stall for a swap.

**Campaign director (optional, `GTRADE_AR_DIRECTOR=1`).** An LLM that reads the
findings journal and picks the next experiment: axis, label, budget, whether to
spend the LLM proposer arm. Its reply is checked against a whitelist. An unknown
axis, a budget out of range, or any key outside the list is refused rather than
clamped, and a partly understood reply is never half applied, because a run
nobody chose is worse than a repeated one. It cannot set the score basis or the
objective at all: its only route to those is a `new_campaign` request carrying a
written reason. An unreachable or unparseable model falls back to the campaign
already in force, so the loop never stops for it.

**Choosing the basis and the objective.** They are frozen when a campaign starts,
because choosing them after seeing a verdict is a search for a verdict that
passes rather than a measurement. So they are picked at the start and nowhere
else: answer 2 to `[0]` in the launcher, or pass `--new-campaign`. Either way the
loop re-freezes them and sets the search archive aside, because Score-scale
fitness (1.5 to 8.9) would outrank AUC-scale fitness (about 0.01) for the rest of
the run. The screen and the illumination are then derived from the basis rather
than asked, since only one pairing of them is coherent with each. Moving a frozen
constant without starting a new campaign refuses the run, and the refusal names
this way out.

## Per-asset adoption

A genome's effect is not the same on every asset. Measured 2026-09-02: the
candidate that FAILED its gate at -0.30 over 40 assets was worth **+1.20 on RTX**
and **-3.84 on ROSN**, both confirmed afterwards on seeds the selection had never
seen. Adopting it everywhere or nowhere throws away both facts, so an asset can
keep the genome that was measured on IT while everything else stays on the global
adoption.

### The three steps

The order is not decoration. Each step answers a question the next one needs.

1. **Look for per-asset differences** (`ab_per_asset.py`, free, trains nothing).
   It recovers every per-seed arm of the last A/B out of `_ar_eval_cache.json`
   and prints, per asset, the delta with its OWN standard error, plus how much of
   the spread is real difference rather than seed noise. Read it by the ratio,
   not by the size: on the first run the asset with the largest `se` was the one
   that later flipped sign.

   The arms are identified by time against `gtrade.log`, which is an inference,
   so the tool checks it: the mean of the recovered deltas has to reproduce the
   `value_raw` the run recorded, and it refuses to report anything if it does not.

2. **Confirm the picks on fresh seeds** (`ab_confirm.py`, hours, trains). The
   assets step 1 picks are the extremes of a noisy set, and extremes are
   overstated by being picked: the three selected on 2026-09-02 kept **30%** of
   their measured effect when re-measured. This step re-measures exactly what
   step 1 picked, under seeds outside the A/B's own roll - it refuses a seed the
   A/B used, because the cache would answer it and the run would confirm its own
   numbers.

3. **Adopt what survived** (`adopt_genome.py --asset ASSET --evidence TEXT`).
   Refuses without evidence, without a genome, and without a global adoption to
   sit beside. The evidence must be the REPLICATION, never the pass that selected
   the asset.

Yield, over three runs: roughly one of every three picked extremes survives its
replication. RTX and AUDCAD are the two that did.

### A genome is per process, and serving is one process

Per-asset adoption was, until 2026-09-05, a **training-time** mechanism only.
`core/adopted.genome_for_assets` resolves one genome per process from
`GTRADE_ASSETS`, which is right for a trainer: `train_chunked.py` groups assets
by genome and starts a process per group. Serving names no assets - the radar
scans the whole map in one process - so it always got the global genome.

That seam had no consequence until an adoption changed the **feature set**. On
2026-09-04 the global genome moved from `A` (seven engineered features) to
`4_4_5` (one). Champion-challenger correctly kept the standing champion on 303
assets, and 211 of those champions are fit on `A`'s features. The next radar run
skipped every one of them:

```
[SKIP] CAC40:  feature(s) the champion needs are unavailable: m5851, m51698
[SKIP] IBEX35: feature(s) the champion needs are unavailable: m5851, m59561, m51698, m77763
```

The decision was right and unservable at the same time: by Score the old
champion wins, and by Score alone it is the better model - but it cannot produce
a prediction at all, which no comparison of scores can see.

**The fix is that serving now re-points the environment per asset.**
`serving_keys()` says which keys it may touch - everything any adopted genome
sets, minus whatever was already in the environment when the adoption applied,
so a value exported in the shell still wins. `apply_for()` puts one asset's
genome in force and **removes** any key that genome does not set; without the
removal the first asset processed would fix the genome for every asset after it,
because `apply()` never overwrites a key that is already there.

The 211 are pinned to `A` with that stated as the reason. It is a servability
constraint, not a measurement that `A` is better on them, and the evidence
string says so - a later reader must not mistake it for a replicated win.

**Order matters around an adoption.** `[AG]` changes the feature set the moment
it runs, so anything that predicts under the old champions has to happen first:

```
[4] Data Update  ->  [LC] reconcile  ->  [AG] adopt  ->  [5C] retrain
```

Reconciliation is safe on either side of the line (`performance_tracker.py`
imports no models; it compares a stored signal against a realized bar), but
prediction is not.

### Reading a later run against what is already adopted

Once an asset has a genome of its own, the question stops being "is this
candidate good" and becomes "is it better than what this asset already runs".
The reference arm has always answered that - it goes through the same
`config.py`, whose `ADOPTED_ENV_KEYS` resolves the per-asset genome - but
nothing on the row said so, and those are opposite claims. A `-3.8` on an
adopted asset means the pass would undo work already measured and replicated;
the same number on an unadopted one just means the candidate does not help
there.

Step 1 now prints which genome each asset's reference arm ran under:

```
adoption     : 1 of 12 holdout assets are on a genome of their own

  asset            on    delta      se      t        p   verdict
  AUDCAD          own   +4.178   0.815   5.13   0.0072   ADOPT
  ANET         global   -3.316   2.064  -1.61   0.8967

Against the genome each asset is ALREADY on:
  AUDCAD         +4.178   improves on it   (adopted 2026-09-03)
```

An adopted asset the candidate would make worse is named outright, because
that is the case a global adoption must not be allowed to walk into.

**And it warns when the comparison is not the one you think.** An adoption
dated after the run's reference arm was measured means the baseline predates
it. Read two ways, and they are opposites: if this is the run the adoption came
from, the delta is the discovery and not an improvement on top of it; if it is
a later run, the candidate is being credited with a gain already banked.
`_ar_eval_cache.json` is keyed by data fingerprint and seed, **not by genome**,
so a pre-adoption baseline row survives an adoption and gets reused in silence.

Two things follow that are worth expecting rather than discovering:

- **Every adoption raises the bar.** An adopted asset has already taken its
  gain, so a later candidate that helps the majority will look worse on it.
  That is arithmetic, not a weaker candidate.
- **The backtest cannot tell you an adoption helped.** Only the live number
  can. `core/adoption_ledger.py` writes each asset's live accuracy at the
  moment of adoption, because afterwards it cannot be recovered, and `[PA] ->
  [5]` reads it back. Per asset that is about one scored call a day, so read
  the counts and not the percentages, and expect nothing for months.

### What it costs the rest of the system

Almost nothing, because a genome is already a process-wide environment and the
trainer already starts one process per chunk:

- `core/adopted.py` gains `per_asset` in `adopted_genome.json`, `genome_for(asset)`
  for one asset and `genome_for_assets(csv)` for one PROCESS. `specs()` now
  returns the UNION of DSL specs over every genome in force, because `core.scoring`
  refuses an asset whose saved feature list names a column the frame does not have.
- `config.py` resolves the genome from `GTRADE_ASSETS` instead of always taking
  the global one, and exports the keys it set. Serving names no assets and so
  still gets the global genome, exactly as before.
- `train_chunked.py` groups the assets by genome before chunking, so a chunk never
  mixes two, and strips the parent's resolved keys from the child environment -
  otherwise every chunk would inherit whichever genome the parent resolved first.
- `train_hybrid.py` does not change at all.

`[AS]` lists every exception with its genes and its evidence. An exception nobody
can see is the worst kind.

## Analyst agent

A second opinion on each asset, formed **without ever seeing the ensemble's own
call**. It never sees the model probability, the emitted signal, the timing
action or the sizing decision; two tests enforce that, one scanning the
serialized dossier for forbidden keys and one pinning the dossier's exact key
set so a new field cannot be added without somebody declaring it.

It is built on raw data - 79 fields in twelve named blocks: price and
movement, where the price sits in its own units of volatility, the year behind
it against its index, flow, the market it moved in, its regime and sector,
reported fundamentals, headlines spread across publishers, the calendar and the
policy rate, and its own past calls on this asset. Nobody's verdict is in it:
the Guru Council's was removed on 2026-09-24, because a verdict is an opinion
however well it is scored. On top of the dossier it goes and fetches more, see
[Sources it can ask for](#sources-it-can-ask-for).

**A field the prompt does not ask for is a field the model does not read.**
Measured over the first 35 judgments: of the 21 fields the instruction
checklist named, 16 were cited as evidence; of the other 39, nine, mostly once
each. Every headline went unread. The dossier had grown and the checklist had
not. It now names most of them, and every run prints its own coverage:

```
[analyst] dossier coverage: 11 fields cited; nothing read from flow, news
```

A block counts as unread only if it had a value to read, so an asset whose
fundamentals nobody publishes is not reported as ignored.

**It returns a discrete judgment, never a percentage** - a direction, a
conviction 1 to 5, an expected volatility regime, the one risk most likely to
make it wrong, and its reasoning. That is the whole design: a free-form number
from a model is measurable but uncorrectable, because every answer is unique
and no bucket ever accumulates the history needed to recalibrate it. A discrete
cell does accumulate, and earns its own measured payoff.

The percentage on the card is therefore **not the analyst's number**. It is
what that judgment cell has historically been worth, so it can and does
contradict the call above it: on an asset class whose longs lost money, a
bullish call carries a negative figure, and the card says so rather than hiding
it. Until a cell has scored outcomes of its own the figure is the class
baseline, which means the conviction shown beside it moves nothing - a 1/5 and
a 5/5 call in the same direction currently produce the same number. The card
states that outright too.

That baseline comes from `train_payoff.py`, which fits what a position has
historically been worth per asset and per asset class in ATR units, from the
verified rows in `prediction_log`. One artifact, two jobs: the prior every
calibration cell starts from, and the baseline the analyst has to beat. Note
what it is measured over - only the bars the ensemble chose to signal on - so
it is that conditional payoff, not an unconditional historical average.

**And a conditional payoff still contains the market.** Over 2026-06 to 2026-09
the Russian class showed a raw BUY payoff of -0.116 ATR, which reads as a
verdict on the ensemble's long calls until the same window is measured on every
scored bar, signalled or not: -0.101 of it was simply a falling market. Each
cell therefore also carries `drift`, what a position on that side earned for
merely being open, and `excess`, the difference. `mean` stays raw because that
is what the file has always promised; `excess` is what the card reads. Refit
with `[AN] -> [F]` after the change, or an existing `payoff_stats.json` keeps
the uncorrected number.

Judgments are written to `analyst_log` before their outcome exists, and the
backfill that scores them runs inside `loop_cycle.py` as a step of the daily
cycle rather than as a script somebody has to remember. That is deliberate:
`guru_log` holds hundreds of verdicts and almost no scored outcomes for exactly
that reason.

**Nothing it says is trusted yet.** `analyst.py score` measures it against
three baselines - forecasting nothing, the empirical payoff for the direction
it chose, and the payoff for the direction the ensemble chose - and prints SHIP
or HOLD. SHIP needs at least 500 scored judgments, interval coverage between
0.75 and 0.85, a shuffle control that collapses when forecasts are detached
from their outcomes, and a lower error than both the zero and the empirical
baseline. A HOLD is a result, not a failure, and the criteria were fixed before
any number arrived.

### Sources it can ask for

The dossier is the floor, not the ceiling. Before it judges, the analyst
**asks for more raw evidence**, and by default it has to: its first reply must
be a request, and a judgment that arrives before any evidence was asked for is
sent back once (`GTRADE_ANALYST_REQUIRE_TOOL=0` makes asking optional). Left to
choose, gemma4:26b judged SBER from the dossier alone.

| Tool | What comes back | Covers |
|---|---|---|
| `news_search` | titles on a query the model picks, from many publishers | every asset |
| `macro_series` | FRED statistics: US 2y/10y yields and curve, fed funds, CPI, unemployment, breakevens, high-yield spread, Brent, broad dollar, VIX, with 1m/3m/1y changes | every asset |
| `web_search` | titles, links and snippets from the web, through Ollama's web search API (needs `OLLAMA_API_KEY`; without it the menu says "unavailable") | every asset |
| `web_fetch` | one page or data file: JSON and CSV come back as rows, HTML as plain text, 8000 characters at most | every asset |
| `raw_source` | the verified sources the hunter found for this asset's market (see [Finding new sources](#finding-new-sources)); with no name, the list | every asset |
| `attention` | daily English Wikipedia page views, last week against the prior quarter | every asset |
| `company_financials` | revenue, net income, operating cash flow, EPS and shares as filed with the SEC (XBRL) | US-listed names |
| `insider_filings` | trades officers DISCLOSED to the SEC on Form 4 | US-listed names |
| `short_volume` | FINRA daily short-sale volume: the share sold short, its 60-day mean and z-score, the recent days (not a model input; its A/B held on 2026-10-01) | US-listed names |
| `options_positioning` | put/call open interest and volume for the next two expiries | US-listed names |
| `crypto_derivatives` | Binance perpetuals: funding, open interest and its 7d/30d change, long/short account ratio | crypto |

The menu in the prompt lists only the tools that can answer for the asset in
front of it. Offered SEC filings and US options for SBER, the model spent two
of its six requests on empty replies. Implied volatility is left out of the
options tool on purpose: outside the session Yahoo reports it off an empty
book, and NVDA read 2 percent at a true 40.

**News is material, never the foundation.** Every headline block, in the
dossier and from `news_search`, is built the same way: at most two titles per
publisher, nothing older than 90 days, a title must name the company (a search
that does not name it, such as the key rate, must share half its own words),
the company's own channel is marked `company_own`, and `news_publishers` says
how many independent outlets are actually behind the block. The prompt tells
the model to treat one outlet as a claim and two or more as closer to a fact,
and to check every story against the numbers. SBER was once handed six
stories, four of them about its own India expansion; a Google News search for
"Sberbank crypto" returned Kalshi and an Ethereum explainer. Both are what
these rules remove.

Three rules keep asking from breaking the guarantee that a judgment can be
rebuilt from what it saw:

- **Every call and its result is recorded** on the judgment row
  (`analyst_log.tool_calls_json`).
- **Every tool declares whether it honours a past date.** A rewound run
  (`--as-of`, `--back`) is offered only those; an RSS feed has no archive, so
  `news_search` is refused for a past date rather than answered with today's
  news.
- **What a page says is data, not an instruction.** `web_fetch` reads a page
  the model chose, and everything it returns goes into a prompt, so a page could
  try to steer the model. Three things bound that: rating, target and forecast
  sites are refused by domain before anything is fetched; whatever the model
  cites as evidence passes the raw-evidence check (see
  [Raw evidence, checked by code](#raw-evidence-checked-by-code)); and every
  fetch is recorded on the row, so a strange verdict can be traced to the page
  behind it. `GTRADE_ANALYST_WEB_CALLS=0` turns the web tools off.

A tool may return material. It may not return somebody's conclusion: sell-side
consensus, price targets, broker ratings and the project's own Guru Council are
out by decision, and `tools.register()` raises rather than accepting one. The
analyst exists to form its own view.

One reply may ask for several tools at once, `{"tools": [{...}, {...}]}`,
because each round is a full model call. `GTRADE_ANALYST_TOOL_CALLS` bounds the
sources per judgment (default 6) and `GTRADE_ANALYST_TOOL_ROUNDS` the round
trips (default 2). `company_financials` and `insider_filings` need
`GTRADE_SEC_CONTACT` set to an email, because the SEC answers 403 to a
User-Agent without a contact address.

### Running it

```bash
python analyst.py run                        # watchlist, plus anything reporting earnings today
python analyst.py run --assets SBER,AAPL     # exactly these, now
python analyst.py run --llm ollama --model qwen2.5:32b   # this run only, .env untouched
python analyst.py run --assets SBER --horizons 5,20      # a week and a month ahead, one call each
python analyst.py run --panel --back 60      # the fixed panel over the last 60 trading dates
python analyst.py score                      # standings against the baselines, and the verdict
python analyst.py backfill                   # fill outcomes whose horizon has elapsed
python analyst.py run --assets SBER --llm claude-code --model claude-opus-5-5   # Claude Code, this run only
python analyst.py run --assets SBER,AAPL --mode team --depth deep   # four specialists, a lead and a critic
python analyst.py auto                       # macro view, source re-check, the scout's picks, a daily report
python analyst.py learn                      # a lesson from every newly scored call
python analyst.py brains                     # which model thinks for which role
python analyst.py hunt --market all          # look for new raw data sources, keep the verified ones
python analyst.py sources                    # the source registry; --off NAME, --on NAME, --recheck
python analyst.py macro                      # today's top-down view, printed
```

The horizon is in trading days. A run judges **1 and 20** unless told
otherwise (`GTRADE_ANALYST_HORIZONS`, `--horizons`). `LONG 20d` means "higher
in 20 trading days": LONG and SHORT name the side of the trade, the `Nd` beside
them names how long it is held. Each horizon is its own question and its own
model call, and the asset card shows the newest judgment of every horizon, each
labelled with its horizon and the day it resolves.

`GTRADE_ANALYST_MODEL` is the analyst's own model, apart from the one the
research loop's director uses, so a larger and slower model can judge without
slowing the search down.

`run_gtrade.bat` has the same under `[AN]`, which asks for the asset list, the
provider, the model and the horizon, and requires a typed YES for anything that
spends money. The web
page has a **Run now** button that refuses a second pass while one is running,
because a double click would pay for every eligible asset twice.

Cost is bounded four ways: it runs the watchlist plus earnings-today assets
rather than the whole map, it skips any asset whose dossier is unchanged since
it was last judged, `GTRADE_ANALYST_TOOL_CALLS` and `GTRADE_ANALYST_TOOL_ROUNDS`
cap what it may fetch, and
`GTRADE_ANALYST=0` switches it off entirely - in the web exactly as on the
command line.

Every run also reports what it paid for and discarded. A reply that fails the
judgment schema is retried once, and a retry used to be invisible: a two-asset
run made three model calls and finished saying `written=2 skipped=0 refused=0`,
with sixteen minutes of local inference thrown away. Now:

```
[analyst] written=2 skipped=0 refused=0 retried=1
[analyst] discarded: SBER 1d: conviction=2.5 is not an integer 1-5
```

The reason is the useful half. `conviction=2.5` is a prompt to fix; `the call
itself failed` is a dead provider; a count alone cannot tell them apart.

### Brains: which model thinks for which role

Every step of the analyst is a role, and every role can run on its own model:

| Role | What it does |
|---|---|
| `solo` | the one analyst of a solo run |
| `lead` | writes the verdict in a team run, from the specialists' reports |
| `macro`, `fundamental`, `technical`, `news` | the four team specialists; `macro` also builds the daily macro view |
| `critic` | argues against the verdict in a `--depth deep` run, and may change it |
| `scout` | picks which assets an auto run looks at |
| `memory` | writes a lesson from each scored call |
| `hunter` | searches for new raw data sources |

A role is set as `provider:model`. A role with nothing set uses the default
(`GTRADE_ANALYST_BRAIN`); with no default at all, the old `GTRADE_AR_LLM` route.

| Provider | Where it runs | Cost |
|---|---|---|
| `ollama` | a local model on this machine (`ollama list`) | free, uses the GPU or the CPU |
| `ollama-cloud` | Ollama Cloud (`https://ollama.com`) | needs `OLLAMA_API_KEY` |
| `claude-code` | the Claude Code CLI, on a Claude subscription | no API bill; subscription limits apply |
| `anthropic`, `openai` | their APIs | paid per token |

```text
GTRADE_ANALYST_BRAIN=claude-code:claude-opus-5-5     every role
GTRADE_ANALYST_BRAIN_CRITIC=ollama:gemma4:26b        one role on another model
GTRADE_ANALYST_FALLBACK=ollama:gemma4:26b            answers when claude-code cannot
```

Every setting has a menu entry: `run_gtrade.bat` -> `[AN]` -> `[M] Models`
shows each role with its model and its measured seconds per call, and sets the
default (`D`), one role (`R`), a role back to the default (`U`), the Ollama
Cloud key typed hidden (`K`), and a one-call check of every model (`P`). The
same from the command line: `python analyst.py brains --set default=...`,
`--set critic=...`, `--unset critic`, `--cloud-key`, `--ping`. Values are
checked before they are written to `.env`, because a bad number there would stop
every later run at startup.

**Claude Code as a brain.** Each call is one headless `claude -p` run: the
prompt on stdin, the answer from the JSON reply. It may search and read the web
with its own tools and do nothing else: no shell, no file edits, an empty
temporary folder as its working directory, no MCP servers, no saved session.
`ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are removed from its
environment, because with a key present the CLI bills the API instead of the
subscription. For the same reason `--bare` is never used: it forces key
authentication.

Calls are capped per day (`GTRADE_ANALYST_CLAUDE_MAX_CALLS`, default 20,
counted in `_analyst_claude_calls.json`). Over the cap, when the CLI is missing,
when it times out or when it reports a usage limit, the run **stops** with the
reason, and the same command later continues where it stopped. With
`GTRADE_ANALYST_FALLBACK` set to a brain, that brain answers instead, and the
row says so: `ollama:gemma4:26b (fallback)` when it gave the verdict,
`claude-code:opus +2 fallback` when it answered two of the calls behind it (a
specialist, the critic). That keeps the accuracy of each brain separable in
`score`. Stopping is the default because a local model started as a fallback
beside a training on the same machine ran it out of memory and crashed it. A judgment usually costs 2 to 3 calls (a round asking for sources,
then the verdict); a team run with a critic costs 10 to 12 per asset.

### Claude Code as the brain, step by step

1. Install Claude Code and log in once with your subscription (`claude` in a
   terminal, then `/login`). `claude --version` must answer.
2. `run_gtrade.bat` -> `AN` -> `M` -> `D` -> provider `5` (claude-code) ->
   model: a number from the list shown (`opus`, `claude-opus-5-5`, ...), an exact
   id, or Enter for Sonnet. Every prompt that asks for a model shows such a
   list: installed Ollama models, Ollama Cloud's catalogue, Claude and API ids. Every role now shows `claude-code:...`.
3. Still in `M`: `C` sets the Claude Code limits. Calls per day `100` is a good
   start for team runs; Enter keeps turns at 12; a timeout of `900` seconds
   leaves room for Opus with web searches on a deep run.
4. `F` sets the fallback, or none (the default: the run stops when Claude Code
   cannot answer). Local `ollama` is free but slow, and never a good fallback
   while a training runs on the same machine. `ollama-cloud` needs the key
   from `K`.
5. `W` sets how many web searches and page reads one judgment may make
   (default 6, `0` turns the web off).
6. `P` sends one short call to each model. Claude Code should answer `OK`.
7. Run as usual: `AN` -> `R`, Enter at the provider prompt, and the models from
   `M` are used. Picking `5` there switches one run to Claude Code without
   touching the settings, and asks for the model.

Only one role on Claude Code, for example the source hunter:
`M` -> `R` -> `hunter` -> `5` -> model.

### Raw evidence, checked by code

A judgment cites its evidence in two forms. A dossier field by name (`close`,
`policy_rate`), checked as before: a name the dossier does not have rejects the
judgment. Or an outside item, something the model read or a tool it called:

```json
{"source": "https://www.newyorkfed.org/...", "kind": "data", "value": "SOFR 3.90", "asof": "2026-09-28"}
```

`core/analyst/evidence.py` keeps an outside item only if its `kind` is one of
`data`, `filing`, `statistic`, `price` or `news`; its source is a URL or a tool
that was actually called in this judgment; the site is not a ratings, targets or
forecast site (TipRanks, MarketBeat, Seeking Alpha, Zacks, TradingView ideas and
the like, subdomains included); the text names no conclusion (consensus,
rating, price target, upgrade, as whole words, so "operating income" passes);
and, for news, it is at most the second story from that publisher and no older
than 90 days. Dropped items and the reason for each are stored on the row
(`analyst_log.dropped_json`). A judgment left with no evidence at all is
rejected and asked again, and is never scored.

### Finding new sources

The hunter looks for free, machine-readable RAW data for one market (`us`,
`ru`, `eu`, `crypto`, `commodity`, `fx`, `macro`, or `all`): official
statistics, exchange data, volumes, positioning, rates, filings. It proposes a
URL template that may carry `{ticker}`, `{secid}` (MOEX), `{pair}` (Binance) or
`{date}`. Nothing it says is trusted. Code fetches every candidate with a real
asset substituted and keeps it only if the reply:

- parses as rows: JSON, CSV, MOEX ISS, or the World Bank's `[metadata, [rows]]`;
- has at least three rows, a date field and a numeric field;
- is fresh for its frequency: 10 days daily, 17 weekly, 35 monthly, 100 quarterly;
- is not on a ratings or forecast site.

An HTML error page that answers 200 has no rows and is refused. Kept sources go
to the `analyst_sources` table with a sample, and the `raw_source` tool hands
them to every brain, local Ollama included, sorted oldest to newest even when
the feed lists the newest first. An auto run re-checks the registry once a week
and marks a source `broken` when it stops answering; a source switched `off` by
hand stays off. Only GET requests are made, and nothing fetched is executed.

```bash
python analyst.py hunt --market macro                      # the hunter role's model
python analyst.py hunt --market ru --brain claude-code:opus  # another model, this hunt only
python analyst.py sources --off worldbank_us_gdp_growth
python analyst.py sources --recheck
```

A first hunt on `macro` with Claude Code (Sonnet) took a minute and kept five of
seven candidates: the Fed balance sheet and the Treasury curve from FRED, SOFR
from the New York Fed, CFTC positioning, and World Bank GDP (later marked broken
on the weekly re-check as annual data); an ECB series was stale and a FRED
series had no numeric column.

### The daily macro view

Before the scout picks anything, an auto run builds one top-down view of the day
(`analyst.py macro` builds it by hand). The raw block is FRED (US 10y and 2y
yields, the curve, the broad dollar, Brent, the high-yield spread, VIX, each with
1m and 3m changes), the Fed and Bank of Russia key rates, the last 20 closes of
the S&P 500, the MOEX index, BTC and gold from `market.db`, and the release
calendar. The `macro` role may ask for more with the same tools.

It returns a regime line, two to six drivers, and one line per market. A driver
is kept only if it cites a key from the raw block (`fred.us_10y_yield`) or an
outside item that passes the raw-evidence check; a view with no evidenced driver
is not saved. It goes to `analyst_macro`, and every asset judged that day, or up
to four days later, carries `macro_view` in its dossier: the regime, the drivers
and the line for its own market. A failed macro step is reported and the run
goes on without it.

### Reasoning on a local model

On Ollama the analyst reasons before it judges (`GTRADE_ANALYST_THINK=1`, the
default) and the reasoning gets a 16000-token cap. Two things keep that from
turning into an hour of nothing, both measured on gemma4:26b:

- At temperature 0 the reasoning went in circles, one checklist repeated until
  the cap ran out, so a reasoning call is asked at the model's own sampling
  defaults instead. Without reasoning the analyst still asks at 0, so a changed
  verdict means changed evidence.
- The reasoning is read as it streams. Once a stretch of it repeats three times
  the call is cut, and the same question is asked again without reasoning,
  which has always answered. The tail of the lost reasoning is saved to
  `%TEMP%\atratus_lost_trace.txt`.

A finished judgment with reasoning took about 35 minutes on that machine, one
without about 16. `GTRADE_ANALYST_THINK=0` always asks without it.

### GPU layers, set for your own card

Ollama decides by itself how many of a model's layers go on the GPU, and on a
small card it can decide on none. It keeps about 2.2 GB of the card free and
reserves another 1.3 GB for gemma4's vision projector, so on a 4 GB RTX 2050 it
put **0 of 31** text layers on the GPU and ran the analyst on the CPU.

`GTRADE_OLLAMA_NUM_GPU` sets the number yourself. It is per machine: put it in
your own `.env`, never in the repository. Measured on gemma4:26b (Q4_K_M) at a
32k context:

| RTX 2050, 4 GB | result |
|---|---|
| unset (Ollama decides: 0) | 3.3 tokens/s |
| `4` | **5.1 tokens/s**, 3.6 GB of the card in use |
| `5` or more | does not load: the context no longer fits |

To find the number for your card:

1. Start from about `(VRAM in GB - 2) / 0.5` for gemma4:26b: 4 on a 4 GB card,
   12 on 8 GB, 20 on 12 GB. On 24 GB set 99, which means every layer.
2. Run one judgment and look for `offloaded N/31 layers to GPU` in
   `%LOCALAPPDATA%\Ollama\server.log`.
3. Raise it until the load fails, then keep the last value that loaded. A
   smaller context (`OLLAMA_CONTEXT_LENGTH` on the Ollama side) leaves room for
   more layers.

A value that fits only while the card is idle is safe to keep: when a training
run is holding the GPU and the load fails, the same request is sent again
without `num_gpu` and answers on the CPU, slower, instead of not at all.

### Intraday

`analyst.py intraday` asks about the NEXT session instead of the next day, and
one call answers four questions, each scored against its own baseline:

| Answer | What it claims | Baseline it has to beat |
|---|---|---|
| direction | the move from the session's open to its close | a coin |
| gap | where the session opens against the last close | "follow the last US session" (`lead_baseline.py`), on the lead assets |
| range | narrow, normal or wide high-low range for this asset | always saying normal |
| stand aside | the session should not be traded at all | "stand aside when the calendar has an event that day" |

The gap is asked for separately because the one intraday lead this project has
measured, the US close into Asia-Pacific (IC +0.44 on ASX200, NIKKEI, TAIEX and
AUDJPY), lives in the gap, and an open-to-close question would never see it.
The dossier is the daily one plus `us_last_session_ret`, SP500's move on the
same date.

```bash
python analyst.py intraday                   # the intraday panel
python analyst.py intraday --assets NIKKEI --llm ollama --model gemma4:26b
python analyst.py intraday --back 40         # the last 40 trading dates, for a sample
python analyst.py intraday-score             # fill finished sessions, then accuracy per question
```

Run it before the session opens: Asia-Pacific after the US close (about
23:00-00:00 MSK), MOEX before 10:00 MSK. Nothing schedules it yet. The panel is
ASX200, NIKKEI, TAIEX, AUDJPY, IMOEX, SBER, SP500 and GOLD
(`GTRADE_ANALYST_INTRADAY_PANEL` overrides). Judgments go to their own table,
`analyst_intraday_log`, so the daily score never sees them.

A session is scored only from a bar dated before today, because market.db can
hold a partial bar for a session still trading. Each question gets SHIP only at
100 scored sessions and a win over its baseline at p < 0.05; stand aside also
needs 20 stand-aside sessions and a bigger effect than the calendar rule's. A
rewind (`--back`, `--as-of`) cannot restore news or the calendar, so stand
aside is only really tested by live runs.

In `run_gtrade.bat` it is `[AN]` then `[I]`: run (assets, provider, model, YES)
or score. The web shows the same scores and the latest calls on `/analyst`, and
each asset card shows that asset's latest session call.

## Taleb risk

The idea: black swans cannot be foreseen, but a market that is getting fragile
can be felt, and the index puts a number on that feeling.

The risk manager's Taleb risk gate reads `core.features.tail_rank`: the 60-bar
volatility of an asset over a robust one-year scale, ranked against that same
ratio on every earlier bar of the asset, so 0.9 means "more volatile than 90% of
its own history". Above `tail_soft_rank` (0.70) the position is sized down,
linearly to a quarter at the top; above `tail_hard_rank` (0.85) there is no new
entry in either direction. Both are editable on `/risk`. The cuts keep the share
of days the old caps touched, about 30% and 16%.

Until 2026-09-19 the index was the 60-bar kurtosis of log-returns. Taleb himself
warns that sample kurtosis is unreliable on fat tails, one observation dominates
it, and the measurement agreed. Measured over 830 assets since 2010, predicting a move beyond four
robust sigmas within 20 bars:

| Read | Median IC across assets | Assets with IC > 0 |
|---|---|---|
| volatility / one-year robust scale | +0.176 | 97% |
| bars since the last 3-sigma day | +0.088 | 84% |
| kurtosis (the old Taleb index) | +0.060 | 77% |

Inside volatility quintiles the kurtosis IC was -0.009: it carried nothing the
volatility level did not. It also did not persist (IC +0.04 with itself 60 bars
later), because one outlier holds it up for exactly 60 bars and then drops out.

Still on kurtosis, because moving them needs a refit rather than a relabel: the
`taleb_hi` flag of the levels and entry-timing policies (`core.levels.TALEB_HI`),
the regime filter used in champion selection, and the `taleb_risk` model feature.

## Self-maintaining loop

`loop_cycle.py` runs the safe daily pipeline (data, macro calendar, predict, reconcile, analyst backfill) and scans every asset for drift - rolling accuracy below a floor, a drop from the trained baseline, model age, or stale data. Proposals surface on `/loop`. Approving one runs `loop_retrain.py`, a RAM-safe champion-challenger retrain that replaces a champion only if the fresh model beats it. **The loop never retrains on its own; retraining always waits for your approval.** Register `run_loop.bat` with Task Scheduler to run daily. Drift thresholds live in `core/drift.py` (`DRIFT_CONFIG`).

## Live-accuracy gate and live recalibration

Signals whose SEGMENT is provably bad in the live track record are suppressed
to WAIT before display (`core/live_gate.py`): an asset class below 45%
verified accuracy (n >= 100), an asset below 40% (n >= 20), or an
anti-calibrated extreme probability (>= 0.85 / <= 0.15). The tracker keeps
logging the RAW signal, so a gated segment rehabilitates itself when fresh
statistics improve; the radar and the web UI show a "gated" badge with the
reason. `GTRADE_LIVE_GATE=0` disables the gate; the thresholds live in
`GTRADE_LIVE_GATE_*` env knobs.

`python recalibrate_live.py` (weekly) fits a global isotonic layer mapping
raw serve probabilities to the live P(up) from verified outcomes
(`models/live_calib_global.pkl`; delete the file to roll back).

The accuracy shown per asset is scoped to the current model generation, but
falls back to the lifetime record across all generations when the active model
has too few verified signals yet - so a retrain never blanks the panel for an
asset with real history.

## Telegram bot

`python alert_bot.py` runs the hourly scan over the full asset universe, scoring each asset through the same shared pipeline as `predict.py` (`core/scoring.py`), so its Telegram calls match the dashboard. It also serves `/top`, `/signal BTC`, `/risk`, `/digest` (owner only), a morning digest (`GTRADE_DIGEST_HOUR`, default 9), and degradation warnings (data older than 7 days, or accuracy below 40% on the last 20 verified signals).

## Publishing signals to the landing site

`push_signals.py` exports the latest signal snapshot to a Supabase project that
backs the public landing site. It reads the per-asset latest signal and accuracy
from the local journal (no models are loaded), then upserts a full `signals`
table (gated behind a per-user allow-list by row-level security) and an
anonymized `public_stats` row (the public teaser: BUY / SELL / WAIT counts,
accuracy, breadth, and the snapshot date).

The same run also feeds the mobile app: it exports per-asset OHLC history
(`bars`), the recent signal track record (`signal_history`) and Guru Council
verdicts (`guru`, `guru_stats`) - all gated by the same allow-list - and, when
`GTRADE_FCM_CREDS` points to a Firebase service-account JSON, sends a personal
push notification reporting what changed since the previous snapshot (a flip,
a new entry, an exit) to registered devices of allow-listed users. It stays
silent when nothing changed, and tapping it opens the app straight to the
Today screen.

Set `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` in `.env` (the service key is
secret and must never be committed or shipped to the browser), then run it after
`predict.py`:

```bash
python push_signals.py          # or option [SG] in run_gtrade.bat
```

Run it by hand daily, or schedule it (Task Scheduler) once you are happy with it.

## Mobile app

A companion **Flutter** app (Android) is a thin client of the same Supabase
snapshot: no models and no market data ship in the app, it only reads the gated
feed `push_signals.py` publishes. Magic-link sign-in plus the same per-user
allow-list (row-level security) gate every screen. It offers a signal radar,
per-asset detail with charts, the Guru value overlay, a market-sector
breakdown, an accuracy leaderboard, a recent-verified-calls feed, a
client-side what-if simulator and the trade-level sheet, refreshing on
resume and pull-to-refresh. The levels screen is the one to trade from when
the orders themselves are placed by hand in a bank app.
Optional Firebase Cloud Messaging (`GTRADE_FCM_CREDS`) delivers a push
notification when signals change, opening the Today screen. The Supabase schema for these tables lives in
[`supabase/mobile_app.sql`](supabase/mobile_app.sql).

## Tech stack

- **Language:** Python 3.12
- **ML:** CatBoost, TensorFlow / Keras (LSTM, Transformer, TCN), scikit-learn, Optuna, scipy
- **Serving / UI:** FastAPI + Uvicorn (web UI), Jinja2
- **Mobile:** Flutter (Android) thin client over Supabase; Firebase Cloud Messaging
- **Data:** SQLite (`market.db`), pandas / numpy, Yahoo Finance + MOEX
- **Research agent:** MAP-Elites quality-diversity search; pluggable LLM proposer (Anthropic / OpenAI / local Ollama)
- **Ops / tooling:** Ruff, pytest, GitHub Actions CI, Telegram Bot API

## Requirements

- **Python 3.12** (3.11+ likely works; 3.12 is what CI runs).
- **OS:** Linux, macOS or Windows. On Windows a GPU needs the pinned environment described in [Environment and GPU](#environment-and-gpu): TensorFlow ships CPU-only Windows wheels from 2.11 on, so a default install never sees the card.
- **Disk:** ~8 GB free - trained models (~5.8 GB for 831 trained assets) plus `market.db` (~310 MB). Serving alone needs far less.
- **RAM:** 8 GB is enough to run the dashboard and `predict.py` (no TensorFlow at serve time). Training the full universe wants ~16 GB, or train in chunks of ~15 assets (`GTRADE_ASSETS`) on a smaller box.
- **GPU:** optional but worth having. On one RTX 2050 a single asset trains in 158 s against 2850 to 10480 s for the same asset on a 12-thread CPU. Everything still runs without a GPU, just slower. CatBoost can also use a GPU (`GTRADE_CB_DEVICE=GPU`) but is often slower on the small per-asset datasets.
- **Network:** outbound access to Yahoo Finance and MOEX for data (`SOCKS5_PROXY` supported).

## Environment and GPU

On Windows the project runs inside a dedicated conda environment. This is not a preference: **TensorFlow dropped native-Windows CUDA support after 2.10**, so every wheel from 2.11 on is CPU-only no matter which card is installed, and 2.10 has no build for Python 3.11+. The pinned combination is therefore Python 3.10 with TensorFlow 2.10.

### Getting it

Nothing to prepare. Any launcher creates the environment on first use and activates it afterwards:

```bat
auto_research.bat        :: research agent
run_gtrade.bat           :: main menu
call activate_env.bat    :: just the environment, for a manual session
```

The first run downloads CUDA, cuDNN and TensorFlow, which takes a while. Later runs only activate.

Three files, one responsibility each:

| File | Purpose |
| --- | --- |
| `env_config.bat` | the only place that names the environment and pins versions |
| `activate_env.bat` | finds conda, creates the environment if missing, activates, verifies |
| `setup_gpu.bat` | the installer; detects the card and picks matching CUDA/cuDNN |

### Different machines, different cards

`setup_gpu.bat` reads `nvidia-smi` and installs accordingly, so the same repository works on a laptop with an RTX 2050 and on a desktop with a 3090 without editing anything.

| Card | Result |
| --- | --- |
| GTX 16xx, RTX 20xx / 30xx / 40xx, Tesla and Quadro of those generations | GPU, CUDA 11.8 |
| Older NVIDIA, or a driver too old for 11.8 | GPU, automatic fallback to CUDA 11.2 |
| Anything newer than Ada (compute capability 9.0 and above) | CPU: CUDA 11.x does not support those cards, and TF 2.10 cannot use anything newer |
| AMD, Intel, no discrete card | CPU, `tensorflow-cpu` is installed instead |

VRAM matters more than model size here. The trainer keeps one neural slot per GPU precisely because concurrent cuDNN contexts fit poorly: on a 4 GB card TensorFlow gets about 1.6 GB after the desktop takes its share.

### Confirming it actually worked

Two lines in the first minute:

```
[env] jackpot_gpu active  (C:\Users\...\envs\jackpot_gpu)
[GPU] /physical_device:GPU:0  |  VRAM: 4096MB  |  TF pool: 2457MB
```

If the second line reads `[CPU] No GPU detected`, stop the run. A wrong environment does not fail loudly on its own: it just trains many times slower.

### Models are not portable between Keras versions

This is the sharp edge. Keras 3 writes `.keras` as a zip archive, Keras 2 writes HDF5 under the same file name, and **neither reads the other**. A champion saved by one environment loads as `None` in the other, and the legacy rebuild path then serves a half-initialised network at about 0.5 without an obvious error.

Consequences:

- Switching an existing installation to this environment requires retraining every asset. There is no converter.
- Back up `models/` before that retrain. Roughly 5.8 GB for 831 trained assets.
- Do not mix: train in one environment and serve in the other, and the neural members silently disappear from the ensemble.
- A champion that exists on disk but does not load now logs a `WARNING` naming the file and the reason. Grep the log for `Champion exists but did not load` after any environment change.

### Linux and macOS

No `.bat` files are involved. A normal virtualenv with the pinned requirements is enough, and TensorFlow finds a CUDA GPU natively without version gymnastics. The Windows constraints above exist only because of the dropped Windows CUDA builds.

### Troubleshooting

- **`conda activate` prints "The system cannot find the path specified"** and the run continues on the wrong python: conda has not been initialised for `cmd.exe`. `activate_env.bat` calls the conda hook itself, so use the launchers rather than typing `conda activate` in a bare console. Note that this failure does not set `errorlevel`, which is why the script verifies `CONDA_PREFIX` instead.
- **`Could not load dynamic library 'cudnn64_8.dll'`**: the environment's `Library\bin` is missing from `PATH`. It happens when the environment's `python.exe` is called by full path instead of being activated. Activate, do not point at the interpreter.
- **`conda env list` shows a different name**: edit `GTRADE_ENV` in `env_config.bat`. Both the installer and the launcher follow it.
- **The research agent looks slower than expected on a fresh machine**: the ETA is computed from a stored timing history that may have been measured on other hardware. It corrects itself after a few units.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # telegram token, proxy if needed

python data_engine.py         # download market data
python train_hybrid.py        # train models
python predict.py             # console signals
uvicorn webapp:app --port 8000  # web UI
```

`run_gtrade.bat` opens a text menu over all of the above (full cycle, dashboard, web UI, predict, DB audit, and more). `python db_check.py` runs a read-only audit of `market.db` (`--fix` repairs duplicates and date formats). `python scheduler.py` runs as a daemon: data every 6h, predictions every 4h, a daily DB check.

## The launcher menu

`run_gtrade.bat` is the front door. It never activates the GPU environment in the window you are sitting in: every entry that trains something runs through `run_in_env.bat` in a child process, so the menu itself stays on base python and a later serve cannot silently lose its neural champions.

Keys are case-insensitive. Enter on its own at a sub-prompt takes the default shown in brackets.

### DAILY

| Key | Runs | Notes |
| --- | --- | --- |
| `1` | `data_engine.py`, then `train_hybrid.py`, then `predict.py` | The whole cycle. Hours. |
| `3` | `predict.py` | Scores every asset and writes `prediction_log`. |
| `4` | `data_engine.py` | Today's bars only. |
| `WU` | `uvicorn webapp:app --port 8000` | The FastAPI web UI, opened on the dashboard. |
| `4H` | `intraday_fetch.py --top-up` | Hourly bars into `intraday.db` for the intraday card. See [Hourly bars](#hourly-bars-and-the-intraday-card). |

### TRAINING

| Key | Runs | Notes |
| --- | --- | --- |
| `5` | `train_hybrid.py` | Every asset in one process. |
| `5C` | `train_chunked.py` | One fresh process per chunk, resumable, champion-challenger. |
| `5R` | `train_hybrid.py` on a named list | Asks which assets, and whether to force-promote. |
| `5F` | `model_health.py --list`, then `train_chunked.py` | Asks: fill in assets with no champion, repair degraded ones, or both. |
| `T` | `optuna_tune.py` | Per-asset hyperparameter search. |
| `5S` | `.env` | Training settings: how the ensemble combines its models, `GTRADE_COMBINER` `fixed` (CatBoost half, the nets' mean the other half) or `stack` (a fitted combiner). The choice is stored with each champion, so serving always combines the way that champion was trained. |

### SIGNALS

| Key | Runs | Notes |
| --- | --- | --- |
| `6` | `backtest.py` | Walk-forward backtest over the champions on disk. Asks the asset list and the window. |
| `M` | `model_health.py` | Champion inventory and generations. |
| `E` | `export_signals.py` | CSV. |
| `L` | `signal_log.py` | The signals actually emitted, newest first, with what happened next where the outcome is known. |
| `H` | `performance_report.py` | HTML. |
| `Q` | `equity_curve.py` | The equity curve those signals would have produced, drawn to a PNG. |
| `SG` | `push_signals.py` | Publishes the latest snapshot to Supabase for the landing site. |

### ANALYTICS

| Key | Runs | Notes |
| --- | --- | --- |
| `N` | `news_analyzer.py` | Headlines per asset from ~30 weighted feeds plus Google News, with a sentiment reading. Asks the asset. |
| `D` | `news_analyzer.py --digest` | One market-wide digest instead of a per-asset read. |
| `R` | `regime_detector.py` | Trend, volatility and momentum per asset, plus market breadth. |
| `C` | `correlation_alert.py` | Cross-asset correlation and the stress reading. |
| `WL` | `watchlist.py` | Shows and edits `watchlist.json`, the small fixed set the analyst agent judges every day. |
| `P` | `paper_trading.py` | Runs the live signals against a paper book, so an execution idea can be tried without money. |
| `W1` to `W4` | `whatif_simulator.py` with fixed presets | Top-5 or top-10, 90 or 180 days, equal or Kelly weights. |
| `W5` | `whatif_simulator.py` | Asks for assets, days and capital. |
| `PF` | `performance.py` | What one asset returned over a period, against its class index: total and annualised return, volatility, max drawdown, excess and beta. Asks the asset and the windows. Reads `market.db` only, so it works with the VPN down. |
| `MC` | `macro_calendar.py` | Refreshes `macro_calendar.json` from the published schedules of the Bank of Russia and the Fed. Also a step of the daily cycle, so this is only for refreshing it by hand. |

### RESEARCH

| Key | Runs | Notes |
| --- | --- | --- |
| `RS` | `auto_research.bat` | Its own menu. See below. |
| `AN` | `analyst.py` | Its own menu. See below. |
| `AL` | `auto_loop.py` | The unattended search, A/B and adopt cycle. Its own questions. See below. |
| `ALS` | `auto_loop.py --status` | Asks whether to also stop the loop. |
| `LC` | `loop_cycle.py` | One daily maintenance pass. |
| `MORE` | submenu | POLICIES, GENOME and SERVICES. Their codes also work typed on the main screen, as do `ABC`, `ABR` and `AI`, which are no longer listed. |

### POLICIES (under `[MORE]`)

| Key | Runs | Notes |
| --- | --- | --- |
| `TP` | `train_timing.py` | Fits the Stage-A timing rules. Asks the search budget, the restart patience and the objective. |
| `TB` | `train_timing.py --stage b` | The fitted-Q challenger. Asks the Q iterations, the collection rounds and single or double Q. |
| `TO` | `train_timing_online.py` | One online tick. Asks the self-collection share. |
| `TL` | `train_levels.py` | Entry zone and stop. Asks the search budget. |
| `SZ` | `train_sizing.py` | Position sizing at matched exposure. Asks the budget. |
| `DR` | `train_direction.py` | Follow, stand aside or invert, fitted on LIVE outcomes. Asks how many days. |
| `RC` | `recalibrate_live.py` | Recalibrates live probabilities. |
| `OS` | `train_timing.py`, `train_sizing.py` or `train_levels.py` | Refits one policy on assets it was never scored on. Asks which, which assets, and the budget. |
| `PS` | `policy_status.py` | How the fitted policies did on LIVE signals. Asks how many days. |
| `TR` | `train_timing.py --replay` | How often each layer's decision was right. Asks which assets. |

### GENOME (under `[MORE]`)

| Key | Runs | Notes |
| --- | --- | --- |
| `AG` | `adopt_genome.py` | Adopt a genome. |
| `AS` | `adopt_genome.py --show` | What is adopted right now. |
| `AR` | `adopt_genome.py --revert` | Revert the adoption. |
| `PA` | submenu | Per-asset adoption, step by step. See below. |
| `ABC` | `ab_build.py` | Configures an A/B. |
| `ABR` | `ab_build.py --run` | Runs the configured one. |

### SERVICES (under `[MORE]`)

| Key | Runs | Notes |
| --- | --- | --- |
| `7` | `alert_bot.py` | Telegram bot, runs until stopped. |
| `8` | `scheduler.py` | Daemon: data every 6h, predictions every 4h, a daily DB check. |
| `9` | `db_check.py` | Read-only audit of `market.db`. |
| `F` | `db_check.py --fix` | Repairs duplicates and date formats. |
| `B` | `db_backup.py` | Copies `market.db` beside itself with a timestamp. Takes seconds and is worth doing before any `--fix`. |
| `I` | `pip install ...` | Install or repair the dependency set. |
| `0` | nothing | Leaves the launcher. Anything started in its own window keeps running. |

### The submenus

**`[RS]` auto-research.** Hands over to `auto_research.bat`, which asks, in order: the action (search for new candidates, or re-gate stored ones); the mode (`qd`, features, labeling, model levers, or a custom axes list); the label for the run; the proposer (evolutionary, or an LLM through Ollama, Anthropic or OpenAI); the budget in new genomes; the objective; the score basis; the wiki; and the RL scheduler.

The answer that matters most is the score basis. On a net basis (`net_auc`, `net_gain`, `ens_auc`, `ens_acc`) the screen switches off and the illumination trains real nets, so the basis decides which genomes become elites. On `raw` or `neural` the search illuminates on the CatBoost-only screen and the basis only re-scores the final gate. `ens_acc` is the ACCURACY basis, added 2026-09-12 and now the default campaign: it scores the ensemble's fold-averaged accuracy, the same quantity the champion itself is selected by (`GTRADE_CHAMPION_BASIS=acc`), so the search, the adoption and the champion all answer one question. It is accuracy on each candidate's OWN label, though, so it cannot compare a candidate that changed the label with one that did not; `dir_edge_clean` (`9`) can, and is the default decision basis for an A/B, see [One yardstick](#one-yardstick-next-bar-direction). Note that the `CB_Acc` column is NOT that quantity: it belongs to the champion fold, which under the `score` basis is an argmax, and its top quartile measured 0.6356 offline against 0.4820 live. Load settings are not asked: they are derived from the campaign, and they are not part of the eval-cache key, so changing them between runs would compare a cached base against differently trained candidates.

**`[AL]` autonomous cycle.** Runs search, A/B and adopt until something is adopted or you stop it, and stops before the retrain. It asks whether to continue the current campaign or start a new one; a new one then asks the score basis, the illumination, the objective, the decision basis and the gate size. Those are frozen for the campaign on purpose: choosing them after seeing a verdict is a search for a verdict that passes rather than a measurement. Then the director, the proposer, the wiki, the iterations per cycle, and a deadline in hours.

**`[PA]` per-asset adoption.** Six entries in the order they have to be run, each
saying what it costs: 1 looks for per-asset differences (free, trains nothing);
2 confirms what 1 picked, on fresh seeds, after showing the plan and asking
whether to start; 3 adopts one asset and asks for the replication evidence;
4 retrains only the assets whose genome moved; 5 shows the adoption with its
exceptions; 6 puts an asset back on the global genome. Steps 1 and 2 ship with
the project rather than living beside it - a menu entry pointing at a file that
is not in the repository is not an offer. See [Per-asset adoption](#per-asset-adoption).

**`[AN]` analyst agent.** Score, backfill outcomes, refit the payoff table, run one judgment per eligible asset, open the web UI on the analyst page, or `[I]` intraday: judge the next session or score the intraday questions. The run options ask for assets, the LLM provider (`5` is Claude Code) and model, the horizon in trading days, solo or team, the depth, and a typed `YES`, because each spends model calls. `[A]` runs the auto cycle (macro view, source re-check, the scout, a run and a daily report), `[L]` writes lessons, `[H]` hunts for new raw sources by market, `[D]` lists the source registry and switches a source off or on or re-checks them all, `[X]` builds today's macro view, and `[M]` sets the models: every role's brain, the Ollama Cloud key, the GPU guard, the default mode, the auto size, holding long calls, `[C]` the Claude Code model, daily call limit, turns and timeout, `[F]` the fallback brain, and `[W]` the web budget per judgment. See [Claude Code as the brain, step by step](#claude-code-as-the-brain-step-by-step).

**`[5F]` fill in / repair champions.** Asks whether to fill in assets that never had a champion, repair the ones whose neural champion does not load here, or both. Force-promote is on for the repair half, which needs it.

**`[TO]` one online tick.** Asks the self-collection share: how much of the transition buffer is generated by the current accepted Q instead of by the rules. Whatever you pick, agreement is still measured against the rules, so only the data moves and never the trust region.

**`[OS]` refit on unscored assets.** Asks which policy, which assets, and the search budget.

## Daily use

Two commands, in this order, every trading day:

```bash
python data_engine.py     # pull today's bars
python predict.py         # score every asset, write prediction_log
```

Order matters. `predict.py` writes a `prediction_log` row only for an asset that
has a bar dated today, and skips the rest rather than creating a row it could
never reconcile against a real move.

**The universe does not arrive all at once.** It spans four session families:

| family | assets | when today's bar exists |
|---|---|---|
| MOEX (Russian equities) | 50 | after the Moscow close, earliest of the three venues |
| European equities and indices | 36 | after the European close |
| US equities | 60 | last, only once the US session has produced a bar |
| forex, crypto, commodities, benchmarks | 62 | forex 24/5, crypto 24/7, the rest follow their venue |

So a morning run is expected to be short, and an evening Moscow-time run still
leaves the ~60 US names out. **A radar showing fewer than 847 assets is that, not
a bug.** Nothing is lost either way: a second run later the same day fills in the
assets that were missing, because a row already written for an asset today is
skipped rather than duplicated.

For one complete picture per day, run `data_engine.py` then `predict.py` after
the US close. If you want the Russian and European names acted on earlier, run
the pair twice - once in the Moscow evening, once after the US close.

Then open the dashboard and read it in this order:

```bash
uvicorn webapp:app --port 8000     # http://127.0.0.1:8000
```

| Page | The question it answers |
| --- | --- |
| `/` Radar | What is the model saying today, across every asset, with live accuracy per row |
| `/levels` | **At what price do I act** - entry zone, stop and size per setup |
| `/asset/NAME` | Why this asset: probability history, positions, Guru verdict, news, events |
| `/risk` | How much am I allowed to risk, and is trading halted |
| `/portfolio` | What is open now, and how correlated is it |
| `/performance` | Is the model actually right lately (verified outcomes only), including calibration by stated confidence, accuracy per asset, and a comparison of model generations |
| `/loop` | Which models have drifted and want a retrain |
| `/research` | What the research agent has learned so far |
| `/experience` | Which levers ever paid, and why a given genome was not adopted |

Signals alone do not tell you where to enter or where to get out. `/levels`
does, and it is the page to trade from.

Both numbers below are multiples of **ATR** (average true range over the last 14
bars): the typical distance this asset travels in a day, counting overnight gaps
rather than only the high-to-low range. Using it as the unit is what lets one
rule fit every market - the same `2 ATR` stop is wide on Bitcoin and tight on
EURUSD, with no per-asset tuning and no round numbers that a volatile asset would
blow through on an ordinary day.

- **Entry zone** - `close +- 0.5 ATR` around yesterday's close. Inside the zone,
  take the setup; outside it, skip that row. Atratus sees daily bars only, so it
  cannot check this for you - the zone is a morning plan, verified at the broker.
- **Stop** - `2 ATR` against the position, trailing to the best bar once a
  position is more than a day old. It is insurance against a gap, not the normal
  exit: the normal exit is the signal turning WAIT or SELL.
- **Size** - risk per trade divided by the distance to the stop, then clipped by
  the `/risk` limits. The row names whichever limit bound it.
- **`past its stop`** - the price has already gone through the trailing stop, so
  the position should already be closed. These rows are not new setups.
- **`entry_source`** - which entry the stop was measured from, `fill` or
  `signal`. The two differ and no price on the row reveals which one you are
  looking at, so the sheet says it.

**Tell it where you actually got in.** Orders are placed by hand, so until a
fill is recorded the trailing stop is measured from the bar the SIGNAL turned,
at that bar's close. A hand-placed order fills on another day at another price,
and the stop is the best `close - k * ATR` seen SINCE the entry, so an entry
three days later cannot claim the high the reconstruction claims.

```bash
python fills.py add SBER BUY 100 315.4 --date 2026-09-03
python fills.py close SBER 322.1
python fills.py list
```

One open position per asset, enforced by a partial unique index rather than by
every caller remembering to check. An open fill replaces the reconstructed
segment on the sheet; with none recorded nothing changes, so the journal is
additive and an install that never uses it behaves as it always did. It is
deliberately not a position manager: no P&L, no sizing, no reconciliation
against the risk book. It answers one question, what is open and since when,
because that is the one the levels need.

**Where those two multipliers come from, and whether they work.** They shipped as
constants (`0.5 ATR` for the zone, `2 ATR` for the stop) that nobody had ever
fitted or measured. Three things changed that:

- the same entry zone and stop now appear on each asset's own page, beside the
  signal, with a line saying whether the numbers come from the shipped constants
  or from a fitted policy and what evidence that policy was accepted on;
- every set of levels the radar issues is written to a `level_log` journal, and a
  later pass walks each one forward over real bars: was the zone touched, did the
  stop get hit or did the signal turn first, and what did the trade make net of
  both legs. Until this existed, "did the levels make money" could not be
  answered for a single day. One row per position OPENED, not one per day held:
  re-issuing on every held bar wrote rows that could never resolve into a trade,
  and 117 of the journal's first 248 closed as "not a setup: position already
  open". The fit scores one trade per entered segment, so the journal records
  one too;
- `[TL]` in the launcher fits the multipliers over the history of every asset at
  once, with the timing policy held fixed, and writes `levels_policy.json` ONLY
  if a held-out slice agrees. Every run writes `_levels_report.txt` either way,
  including the per-asset breakdown of who carried the result and who argued
  against it.

### Hourly bars and the intraday card

The asset card's "Reaches up/down today" block reads hourly bars from their own
store, `intraday.db`, never from `market.db`. Nothing else refreshes that store,
so it needs its own top-up:

```bash
python intraday_fetch.py --top-up                 # every asset, only bars since the last stored one
python intraday_fetch.py --top-up --assets SBER,AAPL
python intraday_fetch.py --refetch                # everything again, slow; rarely needed
```

Or `4H` in the launcher, or **Update hourly bars** on one asset's page
(`POST /api/intraday/{asset}/refresh`), which runs the same top-up for that asset
and reloads the card.

How it behaves:

- a top-up asks Yahoo for the last month and MOEX ISS from the last stored date.
  Bars are keyed on (asset, hour) and replaced, so a repeat run is harmless and
  also heals an hour stored before it was final;
- an hour that has not ended is never stored, so a run at 14:10 gets bars up to
  the 13:00-14:00 one;
- an asset with nothing stored gets a full first fetch (about two years from
  Yahoo). For listings younger than that (IBIT, GEV, DXYZ) Yahoo refuses
  `range=730d` with a 422, and the fetcher retries with an explicit 729-day
  window;
- the summary line counts `fetched` as assets that gained rows; an asset that
  was already current is neither fetched nor an error;
- timestamps are stored in UTC. MOEX candles arrive in naive Moscow time and are
  converted on the way in.

**When to run it.** The card only shows today's session once that session has
**three completed hours** (shorter sessions are dropped as having no path), and
the odds are computed from the session's first hour. Before that the card still
shows the previous session, with its date. Yahoo and the free ISS feed are about
15 minutes delayed, so add a margin after the hour. Times below are Moscow
(UTC+3, no daylight saving); Europe and the US move one hour later in winter.

| Market | Session day (zone) | Trading hours, MSK | Today on the card from | Session complete |
|---|---|---|---|---|
| Crypto | UTC day, 24/7 | round the clock | ~06:20 | 03:00 next day |
| Forex | UTC day, 24/5 | Mon 00:00 to Fri 21:00 UTC | ~06:20 | 03:00 next day |
| Japan, Australia | Tokyo / Sydney | 03:00-09:30 (Sydney shifts with its own DST) | ~06:20 | ~10:00 |
| Hong Kong, China | Hong Kong / Shanghai | 04:30-11:00 | ~07:50 | ~11:30 |
| India | Kolkata | 06:45-13:00 | ~10:00 | ~13:30 |
| MOEX | Moscow | 06:50-23:50 (morning, main, evening) | ~09:20 | ~00:10 |
| Europe | London / Paris / Berlin ... | 10:00-18:30 (winter 11:00-19:30) | ~13:20 (winter 14:20) | ~19:00 (winter 20:00) |
| US | New York | 16:30-23:00 (winter 17:30-00:00) | ~19:50 (winter 20:50) | ~23:30 (winter 00:30) |

A practical rhythm, if you trade from the card:

1. **~09:30 MSK**: crypto, forex, Asia and MOEX all have today's session.
2. **~13:30 MSK** (14:30 in winter): Europe.
3. **~20:00 MSK** (21:00 in winter): the US.
4. **Once a day, after the US close or the next morning**: a full `--top-up` so
   every session is complete in the store. This is the run that matters for the
   history the levels are fitted on; the intraday ones only move today's card.

For a single asset, use the button on its page at the matching time. Weekends
bring new bars only for crypto.

**What the hourly layer does NOT do.** It quotes where today's range can reach,
not which way to trade. Intraday direction measured 0.520 accuracy against a
0.515 baseline, and the timing overlay run on hourly bars (Stage A rules over
832 assets) came out HOLD: +0.000067 net per bar against a +0.000200 adoption
floor. The fitted-Q and online stages were fitted on DAILY bars only
(`timing_fqi_report.json`, `timing_online.json`) and were not started on hourly
bars, since the cheaper stage they would build on did not clear its floor.

### One number for the fit and the gate

`GTRADE_TIMING_OBJECTIVE` decides what a timing fit maximises AND what its gate
judges, and the point is that those are one setting and not two.

| value | what it measures | adopt floor |
| --- | --- | --- |
| `net` (default) | net return per BAR of the slice, what an account accrues | 0.0002 |
| `score` | `profit - 0.5 maxDD + 0.1 winrate + 2.0 Sharpe` | 0.5 |

Until 2026-09-05 the search maximised net return while the gate ranked the
composite, so the fitter climbed one hill and the selection kept another. That
is the same mistake the search basis made in August, one floor up, and it is
why a fitted timing policy could pass its own fit and mean nothing about what it
earns. `score` remains reachable because a rate cannot see drawdown at all, and
because every measurement recorded before that date was made on it.

A rate objective can be won by NOT TRADING, so the verdict now prints the trade
count of both arms beside it. A policy that wins by standing aside is a real
answer, but it has to be visible in the report rather than discovered in
production.

### Why the search restarts

`[TP]` asks for a restart patience, 40 by default, and 0 reproduces the
single-shot search used before 2026-09-06. It exists because of what the
single-shot one was measured doing.

The separable ES ranks its candidates and shrinks sigma toward the winners. On
a flat, noisy landscape it therefore ranks NOISE, and sigma falls from 0.25 of
each parameter's span to its 0.01 floor **by evaluation 60 of 400**, after which
every remaining candidate resamples one point. A 400-evaluation fit over 418
assets consequently returned its SIXTH candidate - a draw made before the first
adaptation, byte-identical to what a 12-asset run of the same seed produced,
because the emitter buffers its first six evaluations without adapting. The
other 394 bought nothing.

With a patience the search is reopened around its best-known vector whenever
the validation slice has not improved for that many evaluations, which reuses
the budget instead of burning it. The restart lives in `train_timing.py` and
not in `core/ar_rl.py` on purpose: that emitter is also the research agent's,
and its behaviour must not change underneath a campaign that is mid-flight.

### The timing layer, and watching a challenger

The signal says which side; the timing layer says whether to act on it, hold
through it, or sit it out. It is off unless `GTRADE_TIMING_POLICY=1`.

Which policy runs is a second, separate question, `GTRADE_TIMING_STAGE`:

| value | what serves | what is recorded |
| --- | --- | --- |
| unset / `a` | the fitted rules (Stage A) | nothing else |
| `b` | the fitted Q (Stage B, `timing_fqi.cbm`) | nothing else |
| `shadow` | the rules | the Q, beside them, on the same bars |

The two are exclusive, and the split matters: before it existed, `b` was the only
way to get the Q into the live log, and setting it also handed the Q the card's
badge, the journal's timing column and the side the levels are drawn and fitted
on. A policy meant to be watched was deciding everything a person reads.

Under `shadow` the challenger's decision goes to its own `shadow_action` column
and each policy's position is rebuilt from its own history, because a challenger
enters and exits on different bars. It is then checked against what the bar did,
on the same terms a signal's row is: **in a position, the bar went its way; flat
while the signal wanted in, the trade it skipped would not have paid**. The asset
page shows a `Watched Q` stat and a per-row correct/missed column, and
`policy_status.py` scores a `timing B (watched)` arm. The badge is dashed, dim
and worded "would", and it appears only where the challenger DISAGREES with what
actually served.

Stage B is fitted by `[TB]` in the launcher, or
`python train_timing.py --stage b --iters N`. Nothing needs to be run to serve
it: the Q is evaluated inside every radar pass.

Two things about HOW it is fitted are worth knowing, because both are asked
for by `[TB]` and both can be turned off to reproduce any earlier fit.

**Collection rounds** (`--rounds`, 3 by default). Round one logs transitions
under the adopted rules; every later round logs them under the Q the previous
round produced, and the data accumulates rather than being replaced. This is
cheap here for a reason that does not hold in most reinforcement learning: the
environment is a deterministic replay over fixed bars with no market impact, so
a policy that never ran can be rolled out EXACTLY rather than estimated. The
states a trained Q actually visits are therefore in its own training data by
round two, instead of being extrapolated from the states the rules happened to
visit. `--rounds 1` is the single-collection fit used before 2026-09-05.

**A double estimator** (`--single-q` turns it off). Two regressors are fitted
on disjoint halves of the ASSETS, and the Bellman target has one of them pick
the next action while the other values it, averaged both ways round. Splitting
by asset and not by row is the point: two rows of one trajectory are neighbours
in state and in bar, so a row-wise split leaks exactly what the second model
exists to be independent of. It matters more here than in most applications
because of the size of the reward - about one basis point of edge per bar under
a daily return whose spread is two orders of magnitude larger, so nearly every
difference a plain maximum finds between two actions is sampling noise, and a
single Q both picks that noise and believes it. A double fit writes two files,
`timing_fqi.cbm` and `timing_fqi_b.cbm`; if the second is missing or unreadable
serving falls back to the rules rather than to half a model.

### Fitting the levels policy

Six numbers, all multiples of one ATR: a base `k_entry` and `k_stop`, plus four
regime deltas added on top of them (`d_entry_hi_taleb`, `d_entry_risky`,
`d_stop_hi_taleb`, `d_stop_risky`). The deltas default to zero, so a policy that
carries only the base pair behaves exactly like one that never heard of regimes,
which is what makes the flat form the honest baseline for the conditioned one.

The fitter is the project's own **separable evolution strategy** from
`core/ar_rl.py` - the same search machinery the research agent's scheduler uses -
pooled over every asset that has a CatBoost champion, on its full history. The
history is cut 60/20/20 in time: the ES is scored on train, the returned
parameters are the best vector seen on **validation** (not the ES's own training
peak), and the verdict comes from a one-sided **Wilcoxon signed-rank** test on
**test** against the policy that is currently live, not against the shipped
constants - a conditioned fit judged against the constants would take credit for
whatever the flat fit already earned.

There are two environments, `--objective`:

- **`equity`** (default). One set of levels per position, issued on the bar the
  timing policy ENTERS, each trade sized the way production sizes it, off the
  distance to its own stop. The trades do not overlap, so an account could have
  ridden them. The score is **Sharpe and nothing else**: profit and drawdown both
  grow with position size on their own, so a score carrying them picks leverage
  rather than a stop. Measured on 300 synthetic trades at one fixed edge, the
  composite score reads +8.28 at size 0.05 and +13.19 at 0.20; Sharpe reads
  +0.689 at both.
- **`rate`**. A set of levels on every bar carrying a side, exactly as the radar
  issues them daily, scored as net return per bar. Every measurement stored
  before 2026-08-23 is this one. Its ceiling is that those trades overlap, so it
  is a rate and not an equity curve.

Neither reward is the **average of a trade**, which is gameable: a stop tight
enough to scratch every trade raises the mean of a trade while lowering what the
strategy makes.

**What the fit can and cannot answer.** `k_entry` is identifiable and the live
0.94 already sits at the top of its plateau. `k_stop` is **not**: gated against
the live policy over 143 assets, the Sharpe delta rises and then saturates, +0.138
at 8 ATR and +0.163 at both 20 and 40. A 40-ATR stop can never be hit, so the
plateau is the no-stop limit and the data prefers it. Corroborated live: the stop
binds 5.5% of trades at the live 2.05, and 0 of the first 10 resolved journal
trades exited on it - the timing layer's exit already does the work. Keep a stop
for gap and ruin protection, set it from a risk rule, and do not fit it.

The adopted **timing policy is held fixed** while these are fitted. It passed its
own gate already, and moving both at once would leave no way to say which half
earned the result.

```bash
python train_levels.py                        # every asset, budget 300
python train_levels.py --assets SP500,NVDA    # a subset
python train_levels.py --budget 400           # more ES evaluations
python train_levels.py --seed 7               # a different search seed
```

`[TL]` in the launcher is the same thing with a prompt for the budget. Roughly 40
minutes over 831 trained assets; it fits six numbers, so no GPU is involved and it can
run beside anything else. Nothing is written unless the gate says ADOPT, and
`_levels_report.txt` is written either way.

Sizes appear in money only after the real account is declared: set **Account
equity**, **Risk per trade** and **Fee per side** on `/risk`. Until then the
sheet shows percentages, on purpose - the persisted risk book still holds
whatever the paper experiments left in it, and sizing a real trade off that
number is the mistake this guards against.

Nothing here places an order. Execution is by hand, in your broker or bank app.

Two optional daily extras: `python alert_bot.py` (Telegram digest and alerts)
and `python push_signals.py` (pushes signals, levels, history and news to the
mobile app).

## Training

TensorFlow on Windows is CPU-only since 2.11, so neural training runs on CPU - fine for daily data. For a GPU, use WSL2 and `pip install tensorflow[and-cuda]`.

TensorFlow accumulates memory across many assets in one process, so a full 847-asset retrain on a memory-constrained box is best run in chunks (~15 assets via `GTRADE_ASSETS`), restarting a fresh process per chunk; the champion registry accumulates per asset, so chunks add up to a full run.

`train_chunked.py` is that run, automated. It splits the asset list, starts a
fresh `train_hybrid` process per chunk so TensorFlow's memory goes back to the
operating system between them, and merges the quality report at the end. It is
what `[5C]` and `[5F]` in the launcher call.

```bash
python train_chunked.py                          # every asset, chunks of 15, 2 processes
python train_chunked.py --jobs 1                 # one process, if a chunk dies out of memory
python train_chunked.py --assets-file list.txt   # only the assets named in the file
python train_chunked.py --assets-file list.txt --force-promote
```

Two chunk processes is the default because net training is host-bound: measured
on four assets, two processes finished in 458.8 s against 624.8 s for one, 27
percent faster, while each individual process ran 43 percent slower. The gain is
overlap, not extra work on the card.

What makes that safe is that everything sized against the whole box is divided
before a second process starts. The VRAM pool share is read from the same
campaign profile the unattended research run uses, so both launchers load the
card identically; the worker count is halved so the number of assets training at
once does not go up; and `GTRADE_NEURAL_SLOTS` is pinned to 1, because the
parallelism is the process count and a second slot INSIDE a process is what
handed models the wrong sequence length and silently emptied 27 genomes.

The card is asked before the second process is launched. Two processes on a card
with 140 MiB of headroom do not fail cleanly: they ran for 15000 s without
finishing a single asset, with no out-of-memory line at all. So if something else
holds the GPU, a local model server for instance, the run says so and drops to
one process instead of hanging:

```
[GPU] 1548 MiB free fits 1 chunk process(es), not 2. Running 1.
```

Use `--force-promote` only when repairing: it rewrites a champion even when the
challenger loses, which is what you want for an asset whose files and registry
entry disagree, and not what you want on an ordinary retrain.

A champion's registry entry is written the moment its model files are, not once
at the end of the run. Before that, an interrupted retrain left assets whose
`.cbm` on disk was newer than the entry describing it, and serving then handed a
10-feature pool to a 12-feature champion and dropped the asset with `Feature 10
is present in model but not in pool`. `python model_health.py --mismatched`
lists any asset left in that state, and `[5R]` in the launcher shows the same
list and retrains the ones you name. Answer `y` to its force-promote prompt
when repairing: without it a champion is only rewritten when the challenger
wins, and on a loss the orphaned file and the entry that disagrees with it
both survive.


Optional env flags for `train_hybrid.py`:

- `GTRADE_ADAPTIVE_NETS=1` - size each net to the asset's data (fewer params, faster, less overfit); off by default keeps the original flat nets
- `GTRADE_NET_CAP` - cap for the adaptive LSTM units (default 128); the main speed / RAM lever
- `GTRADE_EPOCHS_LSTM`, `GTRADE_EPOCHS_TF`, `GTRADE_EPOCHS_TCN` - per-net epoch caps (defaults 160, 100, 80)
- `GTRADE_FEATURE_SET=base|ext` - which candidate feature set to train on (`ext` is the adopted default)
- `GTRADE_FORCE_PROMOTE=1` - accept new champions regardless of score (use after a feature-set change)
- `GTRADE_ASSETS=BTC,ETH,NVDA` - train only the listed assets (subset or chunk)
- `GTRADE_HISTORY_DAYS`, `GTRADE_BACKFILL=1` - fetch depth and re-pull of older bars
- `GTRADE_WORKERS`, `GTRADE_MAX_FOLDS` - parallel workers and the walk-forward fold cap
- `GTRADE_CB_DEVICE=GPU` - run CatBoost on GPU (benchmark first; often slower on the small per-asset datasets)

The walk-forward selection objective has an env-gated v2
(`GTRADE_OBJECTIVE_V2=1`): costs are charged on position CHANGES instead of
every signal bar (matching how the asset pages display positions), Sharpe and
drawdown come from the daily equity curve, and the fixed 4% per-bar clip
becomes a per-asset vol-scaled cap. `python ab_objective.py` trains a subset
under both objectives into isolated dirs and compares the champions on the
shared `Score_v2` yardstick; the default stays v1 until that A/B and a full
retrain say otherwise.

## Network

If `SOCKS5_PROXY` is set in `.env`, outbound requests go through it; `net.py` checks the proxy is alive and falls back to a direct connection.

- `GTRADE_PROXY_MODE=auto|on|off` (default auto)
- `GTRADE_SSL_VERIFY=0` disables TLS certificate checks (on by default; turn off only if your proxy intercepts TLS)

## Configuration

- `.env` - telegram credentials, proxy (never committed; see `.env.example`)
- `config.py` - asset list and buy/sell thresholds
- `auto_trader_config.json` - paper-trading settings
- `pyproject.toml` - Ruff and pytest configuration

The switches that change what is served, all default to off:

| variable | effect |
| --- | --- |
| `GTRADE_TIMING_POLICY=1` | run a timing layer at all |
| `GTRADE_TIMING_OBJECTIVE` | what a timing fit maximises and its gate judges: `net` (default) or `score` |
| `GTRADE_TIMING_STAGE` | which one: unset/`a` rules, `b` the Q, `shadow` rules served and the Q watched |
| `GTRADE_LEVELS_OBJECTIVE` | `equity` (default) or `rate` for the levels fit |
| `GTRADE_AB_HOLDOUT_N` | how many assets a verdict is measured over |
| `GTRADE_TRAIN_EMBARGO_BARS` | bars dropped from the end of each training fold |
| `GTRADE_ANALYST=0` | switch the analyst agent off entirely, on the command line and in the web alike |
| `GTRADE_AR_ADOPT_SCORE` | the practical-effect floor on the raw Score basis (default 0.5). Raise it when the A/B refuses on power and the effect you are chasing is far above it; it does NOT loosen the neural floor |
| `GTRADE_ANALYST_THINK` | `1` (default): on Ollama the analyst reasons before it judges; `0` asks without reasoning |
| `GTRADE_ANALYST_MAX_TOKENS` | the cap on one judgment; unset = 16000 with reasoning on Ollama, 8000 without. The call timeout grows with it |
| `GTRADE_ANALYST_TEMPERATURE` | unset = 0 without reasoning, the model's own default with it; a number forces one |
| `GTRADE_ANALYST_PANEL` | the fixed daily panel for `run --panel` |
| `GTRADE_ANALYST_INTRADAY_PANEL` | the assets `analyst.py intraday` judges when none are named |
| `GTRADE_ANALYST_TOOL_CALLS` | how many extra sources one judgment may ask for (default 6, `0` disables asking) |
| `GTRADE_ANALYST_TOOL_ROUNDS` | how many round trips those requests may take (default 2). Each round is another full model call, on a local 26b another 10 to 25 minutes |
| `GTRADE_ANALYST_REQUIRE_TOOL` | `1` (default): the first reply must ask for evidence before judging; `0` makes asking optional |
| `GTRADE_ANALYST_MODEL` | the analyst's own model, apart from the research director's (for example `gemma4:26b`) |
| `GTRADE_ANALYST_HORIZONS` | the horizons a run judges when `--horizons` is not given, in trading days (default `1,20`) |
| `GTRADE_ANALYST_BRAIN` | the default brain for every analyst role, `provider:model` (`ollama`, `ollama-cloud`, `claude-code`, `anthropic`, `openai`) |
| `GTRADE_ANALYST_BRAIN_<ROLE>` | one role's brain: `SOLO`, `LEAD`, `MACRO`, `FUNDAMENTAL`, `TECHNICAL`, `NEWS`, `CRITIC`, `SCOUT`, `MEMORY`, `HUNTER` |
| `GTRADE_ANALYST_CLAUDE_MODEL` | the Claude Code model when the brain names none: `sonnet` (default), `opus`, `haiku` |
| `GTRADE_ANALYST_CLAUDE_MAX_CALLS` | Claude Code calls per day before the fallback answers (default 20) |
| `GTRADE_ANALYST_CLAUDE_TURNS` | turns one Claude Code call may take, its own searches and reads included (default 12) |
| `GTRADE_ANALYST_CLAUDE_TIMEOUT` | seconds before a Claude Code call is given up (default 600) |
| `GTRADE_ANALYST_FALLBACK` | the brain that answers when Claude Code cannot; unset or `none` (default) stops the run instead |
| `GTRADE_ANALYST_WEB_CALLS` | web searches and page reads one judgment may make, on top of `GTRADE_ANALYST_TOOL_CALLS` (default 6, `0` = none) |
| `OLLAMA_API_KEY` | Ollama Cloud models and the `web_search` tool |
| `GTRADE_ANALYST_MODE` | `solo` (default) or `team` |
| `GTRADE_ANALYST_HOLD_CALLS` | `1`: a long-horizon call stays until it resolves; `0` (default): every run re-judges it and records the revision |
| `GTRADE_COMBINER` | `fixed` or `stack`: how the ensemble combines its members, see `[5S]` |
| `GTRADE_OLLAMA_NUM_GPU` | how many model layers Ollama puts on the GPU; unset lets Ollama decide. Per machine, see [GPU layers](#gpu-layers-set-for-your-own-card) |
| `GTRADE_SEC_CONTACT` | an email for the User-Agent SEC requires; without it `company_financials` and `insider_filings` return the instruction instead of a 403. Never committed: it is your address, not the project's |
| `GTRADE_AR_WIKI_CHARS` | how much research wiki a prompt may carry (default 20000) |
| `GTRADE_NO_TICKER=1` | the trainer draws no progress bar, for a parent that owns the console |
| `GTRADE_TF_DETERMINISM=1` | pin the GPU kernels too. Costs nothing measurable (177s against 174s) and is NOT sufficient: two runs under it still scored 0.35 and 0.95 |
| `GTRADE_FOLD_DUMP=<dir>` | write the arrays each fold was SCORED from, so the same trained model can be re-scored under a different yardstick without training it again |

## Project layout

```text
data_engine.py        fetch daily/weekly quotes (Yahoo + MOEX, Binance for PEPE/SHIB) into market.db
intraday_fetch.py     hourly bars (Yahoo + MOEX ISS) into intraday.db, for the intraday card
train_hybrid.py       train the per-asset ensemble + walk-forward selection
train_chunked.py      RAM-safe full retrain (fresh process per chunk)
train_timing.py       fit + gate the entry-timing policy (when to act on a side)
train_levels.py       fit + gate the trade-levels policy (entry zone, stop)
fills.py              record what you actually filled at the broker
predict.py            console signal radar
backtest.py           held-out evaluation (PnL, Sharpe, Brier, alpha)
webapp.py             FastAPI web UI
analyst.py            analyst agent CLI: run / score / backfill / intraday / intraday-score
core/analyst/         its dossier, judgment parser, tool registry, log,
                      calibration and scorer
train_payoff.py       fits payoff_stats.json: what a position has been worth, in ATR units
performance.py        what an asset returned over a period, against its index
core/performance.py   the arithmetic behind it, and the three things it refuses to do
macro_calendar.py     refresh macro_calendar.json from the CBR and the Fed
core/macro.py         those parsers, plus the policy rate and its direction
alert_bot.py          Telegram bot (hourly scan)
risk_manager.py       Kelly sizing, loss/drawdown limits, Taleb risk gate
guru_report.py        Guru Council fundamentals overlay
auto_research.py      autonomous research agent (run via auto_research.bat)
auto_loop.py          unattended search / A/B / adopt cycle, stops before retrain
ab_per_asset.py       step 1: which assets a genome actually helped, from the cache
ab_confirm.py         step 2: re-measure those on seeds the selection never saw
push_signals.py       publish the snapshot to Supabase (web + mobile)
scheduler.py          daemon: data / predict / DB-check on a schedule
run_gtrade.bat        Windows text menu over the whole pipeline
core/                 shared library: features, ensemble, scoring, calibration,
                      backtesting, risk, live_gate, console_status, guru, ...
tests/                pytest suite (1994 tests, ~2 min)
supabase/             SQL schema for the mobile/web Supabase backend
```

## Tests

```bash
pytest -q
ruff check .
```

## License

PolyForm Noncommercial License 1.0.0. Free to use, modify and share for any noncommercial purpose (personal, research, education, nonprofits); commercial use requires a separate license from the owner. See [`LICENSE`](LICENSE).

## Disclaimer

Atratus is provided for **research and educational purposes only**. It is not investment advice, financial advice, or a recommendation, solicitation or offer to buy or sell any security or financial instrument. Trading and investing involve substantial risk of loss and are not suitable for every investor; past or simulated performance does not guarantee future results. The authors and contributors accept no liability for any loss or damage arising from the use of this software, which is provided "AS IS", without warranty of any kind. You are solely responsible for your own decisions - do your own research and consult a licensed financial professional before acting on anything produced by this project.


<a id="русский"></a>
