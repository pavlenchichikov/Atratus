# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[English](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [**Deutsch**](README.de.md)

**Multi-Asset-Engine für quantitative Handelssignale und Ausführungspolitiken.** Deckt **846 Instrumente in 35 Marktgruppen** ab (US-, europäische und russische Aktien, Krypto, Devisen, Rohstoffe, globale Indizes, Zinsen, Volatilität und ETFs) — mit eigenen Machine-Learning-Ensembles pro Asset, statistisch validierter technischer Analyse, stündlichem Reinforcement Learning, Session-Timing, Tail-Risk-Kontrolle und einem schnellen FastAPI-Dashboard. Ausschließlich Signale und Risikoanalytik — die Orderausführung bleibt manuell.

> **Haftungsausschluss.** Atratus ist ein Forschungs- und Bildungsprojekt. Die Ausgaben sind statistische Modellschätzungen und **keine Finanzberatung oder Empfehlung zum Kauf oder Verkauf von Wertpapieren**. Finanzmärkte bergen erhebliche Verlustrisiken. Siehe [Haftungsausschluss](#lizenz-und-haftungsausschluss).

[![Android-App herunterladen](https://img.shields.io/badge/Download-Android%20APK-brightgreen?logo=android&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus.apk)

---

## Inhalt

- [Kernarchitektur](#kernarchitektur)
- [Weboberfläche](#weboberfläche)
- [Screenshots](#screenshots)
- [Schnellstart](#schnellstart)
- [Tägliche Pipeline und Training](#tägliche-pipeline-und-training)
- [Konfiguration](#konfiguration)
- [Projektstruktur](#projektstruktur)
- [Tests und Qualität](#tests-und-qualität)
- [Lizenz und Haftungsausschluss](#lizenz-und-haftungsausschluss)

---

## Kernarchitektur

Atratus trennt die Richtungsprognose konsequent von Trade-Filterung, Einstiegs-Timing und Positionsgrößensteuerung. Jede Ebene wird Out-of-Sample validiert und in SQLite (`market.db`, `intraday.db`) mit realisierten Marktergebnissen abgeglichen.

- **ML-Ensemble pro Instrument (`train_hybrid.py`, `train_chunked.py`)**
  Jedes Asset trainiert sein eigenes Walk-Forward-Ensemble (CatBoost + LSTM + Transformer + TCN) mit Embargo gegen Lookahead-Leakage, Wahrscheinlichkeitskalibrierung, individuellen Schwellenwerten und Champion-Challenger-Auswahl.
- **Sniper-Handelsniveaus (`train_levels.py`, `core/levels.py`)**
  Übersetzt aktive Signale in konkrete ATR-Einstiegszonen, Trailing-/Breakeven-Stops, Take-Profit-Ziele und risikobegrenzte Positionsgrößen. Die Out-of-Sample-Qualifikation (`levels_policy.json`) zielt auf **80 %+ Trefferquote (TP vs. SL)** bei kontrolliertem Drawdown.
- **Technische Analyse Stage-2 BH-FDR (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Prüft Chartmuster, Kerzenformationen, Unterstützungs-/Widerstandscluster und Trendsysteme über Out-of-Sample-Holdout und Benjamini-Hochberg-FDR-Kontrolle. Nur statistisch bestätigte Regeln gelangen in Live-Signale (`ta_signal_stats`, `ta_signal_log`).
- **Universelles 1H-Reinforcement-Learning (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`)**
  Koordiniert drei marktübergreifende Stundenpolitiken: kontinuierliche Shreve-Soner-No-Trade-Bänder (DPG), Offline-Double-IQL für Vorteilsschätzung und Sizing sowie optimales Stoppen per Snell-Hülle (`EXECUTE NOW` vs. `WAIT PULLBACK`), stündlich abgeglichen in `hourly_recommendations_log`.
- **Session-Split & Timing-Politik (`core/session_split.py`, `core/session_timing.py`, `train_timing.py`)**
  Zerlegt Tagesbewegungen in Overnight-Gap und reguläre Handelssitzung für 6 Regionen (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`) mit Out-of-Sample-kalibrierten Ein-, Halte- und Ausstiegsregeln.
- **Research & 80%+ Policy Lab (`core/research_audit.py`, `policy_status.py`)**
  Vergleicht Holdout-Kennzahlen mit realisierten Live-Ergebnissen aller 4 Kernmodule (Sniper Levels, Proven TA, 1H Universal RL, Session Timing) inklusive 95-%-Wilson-Untergrenze, mehrschichtiger Konfluenz-Matrix, Kalibrierungsprüfung und rollierender 60-Tage-Quarantäne für schwache Anlageklassen.
- **Risikomanagement & Taleb-Tail-Gate (`risk_manager.py`, `portfolio.py`)**
  Kelly-Positionsgrößen, Drawdown-Grenzen, Sektor-Exposure- und Korrelationswarnungen (`correlation_alert.py`) sowie ein kausales **Taleb-Tail-Risk-Gate** (historisches Volatilitätsperzentil: Reduktion ab `0.70`, Einstiegsstopp ab `0.85`).
- **Fundamentale & Querschnitts-Overlays (`guru_report.py`, `core/rel_strength.py`, `core/hybrid_rank.py`)**
  Langfristige Value-Bewertung (Lynch, Buffett, Graham, Munger) für Aktien, 12-Monats-Relativstärke mit HAR-Volatilitätsskalierung und Sektor-Ranking.

---

## Weboberfläche

Starten Sie das FastAPI-Dashboard (ohne TensorFlow-Import beim Start; direkter SQLite-Zugriff mit TTL/mtime-Caching):

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

| Bereich | Routen | Funktion |
| --- | --- | --- |
| **Live-Signale** | `/`, `/radar`, `/today`, `/asset/{name}` | Signal-Radar, Tagesübersicht, Asset-Detailseite, Charts, erwarteter Payoff, Intraday-Trefferchancen |
| **Ausführung & Politiken** | `/levels`, `/rl`, `/ta`, `/intraday`, `/sessions` | Sniper-Niveaus, 1H Universal RL (DPG/IQL/Snell), BH-FDR-TA-Scanner, Stundenprotokoll, Session-Split |
| **Portfolio & Risiko** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Offene Positionen, Diversifikation, Taleb-Watchlist, What-If-Simulator |
| **Markt & Makro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Marktregime, Marktbreite, Sektorrotation, Relativstärke, Hybrid-Ranking, Value-Overlay |
| **Diagnose & Forschung** | `/research`, `/models`, `/experience`, `/analyst` | 80-%+-Stack-Audit (Holdout vs. Live), Konfluenz-Matrix, Drift-Quarantäne, Modellstatus, Experimentarchiv |

Alle Ansichten bieten passende JSON-Endpunkte unter `/api/...`, automatische Aktualisierung und Schnellnavigation über `Ctrl/Cmd + K`.

---

## Screenshots

**Signal-Radar** — Marktregime, Marktbreite und stärkste aktive Signale:

![Signal-Radar](assets/screenshot-radar.png)

**Asset-Detailansicht** — Candlestick-Chart, Modellkonsens, abgestimmte Schwellen und Handelsniveaus:

![Asset-Detailansicht](assets/screenshot-asset.png)

**Historische Signale im Kursverlauf** — realisierte BUY-/SELL-Signale direkt im Preisdiagramm:

![Signale im Kurs](assets/screenshot-signals.png)

---

## Schnellstart

### Voraussetzungen

- Python `3.10+` (`3.12` empfohlen; TensorFlow-GPU optional für das Training)
- Windows-Launcher (`run_gtrade.bat`) oder eine beliebige POSIX-Shell

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
pip install -r requirements.txt
cp .env.example .env
```

### Täglicher Ablauf

```bash
# 1. Tages-/Wochenkurse, Marktbreite und FINRA-Short-Volumen laden
python data_engine.py

# 2. Stundenbars (1H) für Intraday, TA und Universal RL aktualisieren
python intraday_fetch.py

# 3. Kalibrierte Signale, Handelsniveaus und RL-Konsens berechnen
python predict.py

# 4. Realisierte Ergebnisse abgleichen und Policy-Audit aktualisieren
python performance_tracker.py
python policy_status.py

# 5. Weboberfläche starten
uvicorn webapp:app --host 127.0.0.1 --port 8000
```

Unter Windows stellt `run_gtrade.bat` ein interaktives Menü für Daten-Updates, Prognosen, Neutraining, Datenbankprüfungen und den WebUI-Start bereit.

---

## Tägliche Pipeline und Training

| Befehl | Aufgabe |
| --- | --- |
| `python data_engine.py` | Inkrementelle Kurse von Yahoo Finance, MOEX ISS und Binance + Marktbreite & FINRA |
| `python intraday_fetch.py` | Inkrementelle 1H-OHLCV-Daten in `intraday.db` |
| `python predict.py` | Gesamtberechnung, Live-Gate-Filterung, Handelsniveaus und RL-Konsens |
| `python performance_tracker.py` | Abgleich von `prediction_log`, `level_log`, `recommendation_log` und 1H-RL-Ergebnissen |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Stage-2-BH-FDR-Prüfung von Mustern, Niveaus und Trendsystemen |
| `python train_chunked.py` | RAM-schonendes Chunk-Training aller Ensembles mit Champion-Challenger-Gate |
| `python train_levels.py` | Optimierung und Out-of-Sample-Prüfung der Sniper-ATR-Parameter |
| `python train_timing.py` | Anpassung und Prüfung der Session- und Einstiegs-Timing-Politiken |
| `python train_rl.py` | Training der marktübergreifenden DPG-, Double-IQL- und 1H-Snell-Politiken |
| `python policy_status.py` | Erzeugt `policy_status.json` (Backtest vs. Live + 80-%+-Stack-Audit) |
| `python backtest.py` | Holdout-Auswertung (PnL, Sharpe, Brier, Alpha) |
| `python db_check.py` / `python model_health.py` | Schreibgeschützte SQLite-Integritätsprüfung und Modellabdeckung |
| `python alert_bot.py` / `python scheduler.py` | Stündlicher Telegram-Bot und Hintergrund-Scheduler |
| `python push_signals.py` | Veröffentlicht Snapshots nach Supabase (Web und Android) |

---

## Konfiguration

- `.env` — lokale Zugangsdaten (Telegram-Bot, optionaler `SOCKS5_PROXY`, Supabase-Schlüssel; siehe `.env.example`, nicht im Repository).
- `config.py` — Asset-Universum (`FULL_ASSET_MAP`, `ASSET_TYPES`), Datenquellen und Basisschwellen.
- `adopted_genome.json` — aktive Feature-/Hyperparameter-Konfiguration (geladen über `core/adopted.py`).
- `levels_policy.json` — aktive Sniper-Parameter und Liste qualifizierter Instrumente.
- `auto_trader_config.json` — Einstellungen für die Paper-Trading-Simulation.

Wichtige Umgebungsvariablen:

| Variable | Beschreibung |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Training oder Prognose auf ausgewählte Ticker beschränken |
| `GTRADE_WORKERS` / `GTRADE_MAX_FOLDS` | Anzahl paralleler Worker und Walk-Forward-Fold-Limit |
| `GTRADE_ADAPTIVE_NETS=1` | Netzgröße an die Historienlänge je Instrument anpassen |
| `GTRADE_FORCE_PROMOTE=1` | Champion-Übernahme nach Feature-Änderungen erzwingen |
| `GTRADE_TIMING_POLICY=1` | Timing-Overlay aktivieren (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Zielgröße der Niveau-Optimierung (`sniper80`, `equity`, `rate`) |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Optionales Proxy-Routing (`auto`, `on`, `off`) mit direktem Fallback |

---

## Projektstruktur

```text
data_engine.py          Tages-/Wochenkurse (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       Stundenbars (1H) -> intraday.db
predict.py              Vollständige Inferenz, Live-Gating und Signalprotokollierung
performance_tracker.py  Live-Abgleich für Tages-, Niveau-, TA- und 1H-RL-Protokolle
policy_status.py        CLI-Audit Backtest vs. Live & 80-%+-Stack
webapp.py               FastAPI-Dashboard und JSON-API
train_hybrid.py         Ensemble-Trainer pro Instrument (CatBoost + LSTM + Transformer + TCN)
train_chunked.py        RAM-schonendes Multi-Prozess-Chunk-Training
train_levels.py         Sniper-Niveau-Optimierer und Out-of-Sample-Gate
train_timing.py         Session- und Timing-Policy-Trainer
train_rl.py             Universal-RL-Trainer (DPG, IQL, 1H Snell)
ta_scan.py              Täglicher Stage-2-BH-FDR-TA-Scanner
ta_scan_hourly.py       Stündlicher TA-Scanner
backtest.py             Holdout-Bewertung (PnL, Sharpe, Drawdown, Brier, Alpha)
risk_manager.py         Kelly-Sizing, Verlustlimits und Taleb-Tail-Risk-Gate
portfolio.py            Portfolioanalytik, Sektor-Exposure und Korrelationen
guru_report.py          Fundamentale Value-Bewertung (Lynch, Buffett, Graham, Munger)
alert_bot.py            Stündliche Telegram-Benachrichtigungen
push_signals.py         Supabase-Snapshot-Export (Web + Android-APK)
scheduler.py            Hintergrundplaner für Daten, Prognose und Checks
run_gtrade.bat          Interaktiver Windows-Launcher
core/                   Gemeinsame Quant-Bibliothek (features, ensemble, levels, ta, research_audit, dashboard, ...)
templates/              Jinja2-Vorlagen der Weboberfläche
launcher/               Build-Dateien des Windows-Desktop-Launchers
supabase/               SQL-Schema für Web-/Mobil-Synchronisation
tests/                  Pytest-Unit- und Integrationstests
```

---

## Tests und Qualität

```bash
ruff check .
pytest -q
```

---

## Lizenz und Haftungsausschluss

Lizenziert unter der **PolyForm Noncommercial License 1.0.0** — frei nutzbar, veränderbar und teilbar für nichtkommerzielle Zwecke (privat, Forschung, Lehre, gemeinnützige Organisationen). Kommerzielle Nutzung erfordert eine gesonderte Lizenz. Siehe [`LICENSE`](LICENSE).

Atratus wird **ausschließlich zu Forschungs- und Bildungszwecken** bereitgestellt. Nichts in diesem Repository stellt eine Anlage-, Finanz-, Rechts- oder Steuerberatung oder eine Aufforderung zum Kauf oder Verkauf von Finanzinstrumenten dar. Historische oder simulierte Ergebnisse sind keine Garantie für zukünftige Erträge. Die Software wird ohne jegliche Gewährleistung bereitgestellt; jede Entscheidung auf Basis der Ausgaben erfolgt in eigener Verantwortung.
