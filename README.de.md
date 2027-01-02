# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
![BMSTU: Mit Auszeichnung verteidigt](https://img.shields.io/badge/BMSTU-Mit%20Auszeichnung%20verteidigt-004B87.svg)

[English](README.md) | [Русский](README.ru.md) | [Français](README.fr.md) | [**Deutsch**](README.de.md)

**Quantitative Multi-Asset-Signal- und Execution-Policy-Engine.** Deckt **1.969 live-verifizierte Instrumente in 38 Marktgruppen und 22 Sektoren** ab (405 MOEX-Instrumente inkl. 63 FORTS-Perpetual-Futures und 31 OFZ-/Anleiheserien; US-, europäische und APAC-/LatAm-Aktien & ADRs, Krypto, Forex-Crosses & Exoten, Rohstoffe, globale Indizes, CME-23/5-Futures, Zinsen, Volatilität sowie Broad/Bond/Theme/Tactical-ETFs) mit querschnittlichen Session-Modellen, statistisch validierter technischer Analyse, kontinuierlichem Reinforcement Learning, Volatilitätsregime- und Tail-Risk-Kontrollen sowie einem zweisprachigen (EN/RU) FastAPI-Dashboard. Ausschließlich Signale und Risikoanalytik — die Orderausführung erfolgt manuell.

> **Haftungsausschluss.** Atratus ist ein Forschungs- und Bildungsprojekt. Die Ausgaben sind statistische Modellschätzungen und **keine Finanzberatung oder Empfehlung zum Kauf oder Verkauf von Wertpapieren**. Finanzmärkte bergen erhebliche Verlustrisiken. Siehe [Lizenz & Haftungsausschluss](#lizenz--haftungsausschluss).

[![Windows-Installer herunterladen](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![macOS-Installer herunterladen](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

---

## Inhalt

- [Kernarchitektur](#kernarchitektur)
- [Weboberfläche & Desktop-Fenster](#weboberfläche--desktop-fenster)
- [Screenshots](#screenshots)
- [Schnellstart](#schnellstart)
- [Tägliche Pipeline & Training](#tägliche-pipeline--training)
- [Konfiguration](#konfiguration)
- [Projektstruktur](#projektstruktur)
- [Tests & Codequalität](#tests--codequalität)
- [Lizenz & Haftungsausschluss](#lizenz--haftungsausschluss)

---

## Kernarchitektur

Atratus trennt Richtungsprognose, Signalfilterung, Einstiegstiming und Positionsgrößensteuerung, sodass jede Ebene unabhängig Out-of-Sample validiert und gegen realisierte Marktergebnisse in SQLite (`market.db`, `intraday.db`) abgeglichen wird.

- **Session Split v4 & Timing-Policy (`core/session_split.py`, `core/session_timing.py`, `core/timing_policy.py`, `train_timing.py`)**
  Primäre Radar-Engine (`~20–25 s` für das gesamte Universum). Zerlegt Tagesbewegungen in Overnight-Gaps (`overnight`), Intraday-Sitzungen (`intraday`) und Gesamttage (`day`) über **8 Märkte** (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`, `INDICES`, `ETFS`) mit einem 5-Kopf-Baum-Ensemble (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoostClassifier`, `CatBoost-Huber` + BIS-Carry-Währungsmodell für `FOREX`) kombiniert mit PyTorch-Sequenzmodellen (`Transformer` + `GRU`), kausalen Volatilitäts-/Z-Score-Filtern und `ENTER / HOLD / EXIT / STAY_OUT`-Regeln (`timing_policy_session.json`).
- **Volatilitätsregime v4 & Tagesbandbreite (`core/vol_regime.py`)**
  98 kausale HAR-CJ-Features (Bipower-Variation, Jump-Zerlegung, Parkinson, Rogers-Satchell, Garman-Klass, Yang-Zhang, EWMA, VIX und Gruppen-/Marktzustand im Querschnitt) in einem globalen `LightGBM + CatBoost + Huber`-Ensemble plus 8 Gruppenspezialisten (`grp_<G>.txt`) mit kalibrierten Regimeschwellen (`<= 0.22` ruhig / `>= 0.78` turbulent), ergänzt durch HAR-Bandbreitenschätzungen für Stops und Positionsgrößen.
- **Sniper-Handelslevels (`train_levels.py`, `core/levels.py`)**
  Übersetzt aktive `BUY`- / `SELL`-Signale in ATR-Einstiegszonen, Trailing-/Breakeven-Stops, Take-Profit-Ziele und stoppbegrenzte Positionsgrößen (`levels_policy.json`). Die Levels erscheinen auf `/levels`, `/radar`, `/today`, `/intraday` und `/asset/{name}` inklusive Live-Abgleich aus `level_log`.
- **Universal Reinforcement Learning (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`, `core/rl_recommendations.py`, `core/hourly_tracker.py`)**
  Koordiniert drei marktübergreifende 1H-Policies über das gesamte Universum: kontinuierliche Shreve-Soner-No-Trade-Bänder (DPG), Offline-Double-IQL-Vorteils-/Größenschätzungen und optimales Snell-Stoppen über endlichen Horizont (`EXECUTE NOW` vs `WAIT PULLBACK`), stündlich abgeglichen in `hourly_recommendations_log`.
- **Live-Intraday-Monitor & fehlerbasiertes Online RL (`live_intraday.py`, `core/live_trading.py`, `core/live_rl_online.py`)**
  Streamt `1m`- und `1s`-Kerzen sowie L1-Kurse (Binance, MOEX, Yahoo) mit VWAP `±1σ`, Order Flow Imbalance (OFI), Spread-Guard, Signal-Deduplizierung pro Asset/Richtung, selbststabilisierender Online-RL-Präzisionsuntergrenze und **Active Trades & Exit Monitor** (`+ Track`) für bis zu **300 aktive Assets** (`8–32` konfigurierbare parallele Feed-Threads). Enthält Barrier-First-TP/SL-Abgleich, Liquid-Core-Abdeckung, 20-Minuten-Kausal-Buckets, kontextuelles Bandit-Logging und autonomes Online RL (`--autolearn` 24/7 und schnelles `--bootstrap-rl` via 1m Experience Replay).
- **Derivate, Perpetuals & Optionen (`core/derivatives_engine.py`, `core/options_engine.py`)**
  Überwacht MOEX-FORTS-Perpetuals (`USDRUBF`, `EURRUBF`, `CNYRUBF`, `IMOEXF`, `GLDRUBF`, `BTCUSDF`, US-Aktien-Perpetuals), Binance-USDT-M-Funding/Basis, die MOEX-`TQOB`-OFZ-Zinskurve mit DV01 und StatArb-Spreads unter `/derivatives` und `/options`.
- **Analyst & Domain-Skills (`analyst.py`, `core/analyst/`, `analyst_skills/`)**
  Strukturierte Dossier-Bewertung (Solo- oder Team-Modus) mit modularen Markdown-**Domain-Playbooks** in `analyst_skills/<slug>/SKILL.md` (`moex-equities`, `us-earnings`, `crypto-perps`, `macro-rate-day`, `tail-risk-veto` sowie eigene Playbooks). Wählt automatisch bis zu 2 passende Playbooks nach Markt und Ereignis-/Volatilitätstriggern aus (reiner Text ohne Code-Ausführung; globaler Schalter `GTRADE_ANALYST_SKILLS=0`), steuerbar per CLI (`analyst.py skills`), WebUI (`/analyst`) und Desktop-Launcher (`ANR` / `ANSK`).
- **Confluence-Engine (`core/confluence_engine.py`)**
  Vereint Session Split, Session Timing, Hybrid Rank, Volatilitätsregime und 1H-RL-Ausführung zu High-Conviction-Konfluenzsignalen für das Dashboard.
- **Stage-2 BH-FDR Technische Analyse (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Prüft Chartmuster, Candlestick-Strukturen, Unterstützungs-/Widerstandszonen und Trendsysteme mittels strenger Holdout-Validierung und Benjamini-Hochberg-FDR-Kontrolle. Nur statistisch belegte Regeln gelangen in die Live-Signale (`ta_signal_stats`, `ta_signal_log`).
- **Querschnitts- & Fundamental-Overlays (`core/hybrid_rank.py`, `core/rel_model.py`, `core/guru.py`, `guru_tracker.py`)**
  5-Tage-Sektor-Ranking **Hybrid Rank v2** (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoost-Huber` + `Transformer`/`GRU`-Ensemble über 8 Gruppen), Mehrhorizont-Klassifikator **Model Rank** (`CatBoost` über `5–250 T`) mit 12-Monats-**Relative Strength** (HAR-Volatilitätsskalierung) sowie 60-Tage-**Guru Council**-Fundamental-Scoring nach vier Ansätzen (`Lynch` GARP, `Buffett` Qualität, `Graham` Sicherheitsmarge, `Munger` Risikofilter & Veto).
- **Risikomanagement, Sektoren & Korrelationen (`risk_manager.py`, `portfolio.py`, `sector_rotation.py`, `correlation_alert.py`)**
  Kelly-begrenztes Sizing, Drawdown-Limits, kausales **Taleb-Tail-Risk-Gate** (Reduktion über `0.70`, Sperre neuer Einstiege über `0.85`), chronologische freitagsausgerichtete Sektor-Heatmaps sowie Cross-Asset-Korrelationsmatrizen (`20d / 60d / 120d`) mit `mean(|r|)`-Systemstress und Regimewechsel-Alerts.
- **Policy-Audit & Abgleich (`core/research_audit.py`, `policy_status.py`)**
  Vergleicht Holdout-Kennzahlen mit realisierten Live-Ergebnissen über Sniper Levels, validierte TA, 1H Universal RL und Session Timing mit 95-%-Wilson-Untergrenzen, Konfluenz-Attribution, Kalibrierungsprüfungen und rollierender 60-Tage-Drift-Quarantäne.

---

## Weboberfläche & Desktop-Fenster

Start des FastAPI-Dashboards (liest vorberechnete SQLite-Tabellen mit TTL/mtime- und SWR-HTML-Caching, unterstützt **Dunkel / Hell / System**-Themes, **Simple / Pro**-Ansichten, strikte **EN / RU**-Lokalisierung mit passendem Datumsformat und sauberes Beenden per **Exit**-Button):

```bash
# Klassische Browser-Weboberfläche
uvicorn webapp:app --host 127.0.0.1 --port 8000

# Leichtgewichtiges natives Desktop-Fenster (wenig RAM, WebView2 unter Windows / WebKit unter macOS)
# Erkennt automatisch die Projekt-Python-Umgebung und teilt Port 8000 mit der WebUI
python desktop_app.py
```

| Bereich | Routen | Zweck |
| --- | --- | --- |
| **Live-Signale** | `/`, `/radar`, `/today`, `/live`, `/asset/{name}` | Signal-Radar mit aktiven Levels, Tagesaktionsblatt (`Entry / Stop / Target + R:R`), Echtzeit-`1m/1s`-Live-RL-Monitor (bis 300 Streams & 32 Threads, Bandit-Marker, Telegram-Alerts), Asset-Charts, Intraday-Wahrscheinlichkeiten |
| **Ausführung & Policies** | `/levels`, `/rl`, `/derivatives`, `/options`, `/ta`, `/intraday`, `/sessions` | Sniper-Levels + Live-Abgleich `level_log`, 1H Universal RL (DPG/IQL/Snell), MOEX/Binance-Perpetuals, OFZ-Kurve & StatArb, BH-FDR TA-Scanner, Stunden-Faktenjournal, Session Split |
| **Portfolio & Risiko** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Offene Positionen, Diversifikation & Sektorlast, Taleb-Watchlist, What-If-Simulator, realisierte Trefferquoten |
| **Querschnitt & Makro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Marktregime, Marktbreite, chronologische Sektor-Heatmap, Relative Stärke, Hybrid Rank, `20d/60d/120d`-Korrelationen & Shifts, Guru Council, paralleler RSS-Digest |
| **Diagnose & Forschung** | `/research`, `/analyst`, `/models`, `/experience`, `/setup` | Live- vs. Holdout-Audit, Analyst-Protokoll & Domain-Skill-Schalter, Modellstatus, Experimentarchiv, Setup-Assistent |

Alle Ansichten bieten passende JSON-Endpunkte unter `/api/...`, automatische Aktualisierung, Hover-Prefetching und schnelle Navigation über `Ctrl/Cmd + K`. `/live` öffnet sofort aus dem lokalen Board-Cache (`_live_board_cache.json`) und lädt Live-Kurse asynchron im Hintergrund nach.

---

## Screenshots

<details>
<summary>WebUI-Screenshots anzeigen (9 Ansichten: Radar, Live RL, Heute, Asset-Detail, Universal RL, Sniper-Levels, Sektoren, Performance, Setup-Assistent)</summary>

<br>

**Signal-Radar (`/radar`)** — Marktregime, Sentiment, Marktbreite, Session-Genauigkeit und Top-Chancen:

![Signal radar](assets/screenshot-radar.png)

**Live Intraday RL Monitor (`/live`)** — 1m- & 1s-Streams, VWAP, OFI, Sub-Hourly Snell und Live-Forward-Journal:

![Live intraday monitor](assets/screenshot-live.png)

**Tages-Aktionsliste (`/today`)** — priorisierte Handelssignale mit Entry, Stop, Target und R:R:

![Today action sheet](assets/screenshot-today.png)

**Asset-Detailansicht (`/asset/AAPL`)** — Timing-Richtung, Positionsgrößenrechner, HAR-Spanne, RL-Konsens und TA:

![Per-asset detail](assets/screenshot-asset.png)

**1H Universal RL (`/rl`)** — marktübergreifender Konsens aus Stateful DPG, Offline Double-IQL und Intraday 1H Stopping:

![Universal RL](assets/screenshot-rl.png)

**Sniper-Handelslevels (`/levels`)** — ATR-Einstiegszonen, Trailing-Stops, Take-Profit-Ziele und Live-`level_log`:

![Sniper price levels](assets/screenshot-levels.png)

**Chronologische Sektor-Heatmap (`/sectors`)** — freitagsausgerichtete Wochenrenditen und Sektorrotation:

![Sector heatmap](assets/screenshot-sectors.png)

**Performance & Genauigkeit (`/performance`)** — realisierte Trefferquoten und Track-Record-Audit:

![Performance and accuracy](assets/screenshot-signals.png)

**Einrichtungsassistent (`/setup`)** — GPU-/Speicherprüfung, Lite/Full/Live-Profile, Checkliste und Live-Log:

![First-time setup wizard](assets/screenshot-setup.png)

</details>

---

## Schnellstart

### Voraussetzungen

- Python `3.10+` (`3.12` empfohlen; CUDA-GPU optional für neuronales und RL-Training)
- Windows-Launcher (`run_gtrade.bat` direkt nach dem Klonen; `AtratusHub.exe` und `AtratusCli.exe` lokal gebaut über `launcher\build.bat`) oder eine beliebige POSIX-Shell

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
# Optional — CPU-only PyTorch vor requirements (auf Systemen ohne CUDA 13.2):
# pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

### Ersteinrichtung & selektives Neutraining

> **Wichtiger Hinweis zur Trainingsdauer:** Sowohl das **Ersttraining** als auch **späteres regelmäßiges Neutraining** sind rechenintensiv und **benötigen spürbar Zeit** (Core `lite`: ca. 15–30 Min. auf CUDA-GPU / ca. 40–90 Min. auf CPU; `full`: ca. 45–120+ Min. auf GPU / ca. 2–4+ Std. auf CPU). Wenn nur neue Ticker hinzugefügt oder einzelne Werte/Märkte aktualisiert werden sollen, nutzen Sie das schnelle **selektive Neutraining** (`--scope new`, `--scope assets`, `--scope market`), statt alle 1.969 Instrumente neu zu trainieren.

Trainierte Modellgewichte (`models/`) und SQLite-Datenbanken (`market.db`, `intraday.db`) sind nicht im Git-Repository oder den Installern enthalten. Nutzen Sie für den ersten Start den geführten **Einrichtungsassistenten (`setup_wizard.py`)** — er prüft die Umgebung (Python, Pakete, CUDA GPU/CPU, freien Speicherplatz), erstellt fehlende `.env`- und JSON-Konfigurationen, lädt die Historie, trainiert die Modelle und führt die erste Radar-Prognose in einem Schritt aus. Der Fortschritt wird in `_setup_state.json` gespeichert, sodass unterbrochene Läufe automatisch am letzten offenen Schritt fortgesetzt werden:

```bash
# Umgebung (Python, GPU/CPU, Speicherplatz) und aktuellen Bereitschaftsstatus prüfen
python setup_wizard.py --check

# Option A — Schnellstart (Lite, ~15–30 Min. GPU / ~40–90 Min. CPU): Tageshistorie, Session Split v4, Vol Regime, Sniper Levels & erste Prognose
python setup_wizard.py --profile lite

# Option B — Vollinstallation (Full, ~45–120+ Min. GPU / ~2–4+ Std. CPU): gesamter Stack inkl. 1H-Kerzen, OOF, Hybrid Rank, Session Timing & 1H Universal RL
python setup_wizard.py --profile full

# Option C — Nur Live Intraday RL (~5 Min.): schneller Start für den 24/7 /live 1m/1s-Monitor
python setup_wizard.py --profile live

# Selektives / pro-Asset-Neutraining (vermeidet komplettes Neutraining aller 1.969 Instrumente)
python retrain_models.py --status                       # DB-Abdeckung & ETA (GPU/CPU) prüfen
python retrain_models.py --scope new                    # Nur neu hinzugefügte Assets laden & kalibrieren
python retrain_models.py --scope assets --assets SBER,GMKN,NVDA,BTC
python retrain_models.py --scope market --market RUS    # Session Split + OOF + Timing für einen Markt
```

Beide Abläufe stehen auch grafisch bereit:
- **Windows (`AtratusHub.exe` / `AtratusCli.exe`) & macOS (`Atratus.app` / `.dmg`)**: **`[SETUP]` First-Time Setup Wizard** für die Ersteinrichtung sowie **`[TRAIN]` Train / Retrain Models** in *Daily Operations* (*Only New Assets*, *Per-Asset*, *Single Market*, *Core*, *Full* oder *Status & ETA*).
- **Web-UI (`/setup`, `/models`, `/asset/{name}`)**: `/setup` für die Ersteinrichtung, `/models` mit dem Panel **Model Training & Selective Retraining** inkl. Live-Log sowie **Train / Calibrate asset** direkt auf jeder Asset-Seite (`/asset/{name}`).

<details>
<summary>Manuelle schrittweise Einrichtung (für Fortgeschrittene)</summary>

```bash
# 1. Initialen Tages-/Wochen-Verlauf & mehrjährige Zusatzdaten laden
#    (bei leerer DB führt data_engine.py automatisch den vollständigen Backfill aus)
python data_engine.py
python intraday_fetch.py --new

# Optional: expliziter tiefer Backfill beim Nachrüsten einer bestehenden DB
# python macro_stress_fetch.py --range 15y
# python cftc_pro_fetch.py --since 2010-01-01
# python crypto_ofi_fetch.py --days 2500
# python crypto_perp_fetch.py --days 90
# python moex_micro_fetch.py
# python finra_fetch.py --days 750
# python event_calendar_fetch.py

# 2. Initiales Training des Modell-Stacks und der Policies (einmalig vor dem ersten predict)
python -m core.session_split --train
python -m core.session_split --oof
python -m core.hybrid_rank --train
python -m core.vol_regime --train
python train_levels.py
python train_timing.py --signal session --by-market
python train_rl.py
```

</details>

### Täglichen Workflow ausführen

```bash
# 1. Kurse, Marktbreite, FINRA, MOEX, CBOE/Kredit, CFTC/EZB, Binance OFI/Perps & Eventkalender laden
python data_engine.py

# 2. 1H-Kerzen nachladen und stündliche RL-Empfehlungen abgleichen
python intraday_fetch.py --top-up

# 3. Kalibrierte Signale, Handelslevels und RL-Konsens erzeugen
python predict.py

# 4. Realisierte Ergebnisse abgleichen und Policy-Audit aktualisieren
python performance_tracker.py
python policy_status.py

# 5. Web-Dashboard starten (Browser oder leichtgewichtiges Desktop-Fenster)
uvicorn webapp:app --host 127.0.0.1 --port 8000
# oder:
python desktop_app.py
```

Unter Windows lässt sich Atratus direkt über **`Atratus-Setup.exe`** von [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) installieren (Installation in `%LOCALAPPDATA%\Atratus` mit isoliertem Python 3.12 `.venv` und CPU/CUDA-Wahl), lokal per `installer\build_installer.bat` bauen oder über `run_gtrade.bat` bzw. **`AtratusHub.exe`** (Desktop-GUI mit segmentiertem **Simple / Advanced**-Umschalter, 5-Karten-Simple-Startbildschirm inkl. Setup, WebUI, Desktop-Fenster, Tages-Update und Analyst-Start mit Skill-Auswahl, `0–100 %`-Fortschrittsbalken, Live-RL-Auto-Learner und automatischem WebUI-Shutdown beim Schließen) / **`AtratusCli.exe`** (`launcher\build.bat`) starten.

Unter macOS **`Atratus-macOS.dmg`** von [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) öffnen und `Atratus.app` nach `Applications` ziehen (isoliertes Python 3.12 `.venv` und Daten in `~/Library/Application Support/Atratus`; enthält den entsprechenden macOS Control Hub mit **Simple / Advanced**-Umschalter, Analyst- & Skill-Karten, Fortschrittsbalken, Desktop-Fenster und Live RL; lokaler Build per `bash installer/macos/build_dmg.sh`). Bei unsignierten Builds ggf. einmalig Quarantäne entfernen: `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Tägliche Pipeline & Training

| Befehl | Aufgabe |
| --- | --- |
| `python retrain_models.py --scope new\|assets\|market\|core\|full` | Orchestrator für selektives & pro-Asset-Training/Neutraining (`--status` zeigt DB-Abdeckung & ETA) |
| `python data_engine.py [--assets CSV] [--new-only] [--fast]` | Inkrementelle Kursupdates (Yahoo Finance, MOEX ISS, Binance) + Makro-/Mikrodaten & Eventkalender (`--new-only` / `--fast` für schnelle Ergänzungen) |
| `python intraday_fetch.py --top-up` | Inkrementelles 1H-OHLCV-Top-Up in `intraday.db` + stündlicher RL-Abgleich (`--reconcile-only` nur Abgleich) |
| `python predict.py` | Vollständiges Universum-Scoring, Live-Gate-Filterung, Handelslevels und RL-Konsens |
| `python performance_tracker.py` | Abgleich von `prediction_log`, `level_log`, `recommendation_log` und TA-Ergebnissen |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Stage-2 BH-FDR-Validierung technischer Muster, Levels und Trends |
| `python guru_report.py` / `python guru_tracker.py` | Fundamental-Scoring (Lynch, Buffett, Graham, Munger) und 60-Tage-Abgleich |
| `python -m core.session_split --train [--market RUS,US]` | Monatliches Neutraining der querschnittlichen Session-Split-v4-Modelle über 8 Märkte (oder ausgewählte über `--market`) |
| `python -m core.hybrid_rank --train` | Monatliches Neutraining des 5-Tage-Stacks Hybrid Rank v2 (Bäume + Transformer/GRU) |
| `python -m core.vol_regime --train` | Monatliches Neutraining des 5-Tage-Modells Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 Gruppenspezialisten) |
| `python train_levels.py` | Optimierung und Holdout-Prüfung der Sniper-ATR-Levelparameter |
| `python train_timing.py --signal session --by-market` | Kalibrierung und Prüfung der Session-Timing-Policies über 8 Märkte (`timing_policy_session.json`) |
| `python train_rl.py` | Training der marktübergreifenden RL-Policies DPG, Double-IQL und 1H Snell |
| `python live_intraday.py --monitor --telegram` | Live-`1m/1s`-Feed-Monitor mit Echtzeit-Ausführungsstatus und optionalen Klartext-Telegram-Alerts |
| `python live_intraday.py --autolearn --telegram` | Autonome 24/7-Schleife (Feed-Update, TP/SL-Abgleich, fehlerbasiertes Online RL und Telegram-Alerts) |
| `python live_intraday.py --bootstrap-rl` | Schnelles vektorisiertes 1m-Experience-Replay-Training für Online RL |
| `python analyst.py run [--skill <slug>]` | Strukturierte Dossier-Bewertung (wählt passende Domain-Skills automatisch oder nutzt `--skill`) |
| `python analyst.py skills [--enable/--disable <slug>]` | Listet oder schaltet Markdown-Domain-Playbooks in `analyst_skills/` ein/aus |
| `python desktop_app.py` | Öffnet Atratus im leichtgewichtigen nativen Desktop-Fenster (wenig RAM, automatische Python-Erkennung) |
| `python policy_status.py` | Erstellt `policy_status.json` (Backtest- vs. Live-Abgleich) |
| `python backtest.py` | Holdout-Auswertung auf Portfolio- und Asset-Ebene (PnL, Sharpe, Brier, Alpha) |
| `python db_check.py` / `python model_health.py` | Read-only-Integritätsprüfung für SQLite und Modellabdeckung |
| `python alert_bot.py` / `python scheduler.py` | Telegram-Bot (`/top`, `/live [Markt]`, `/livealert [on\|off]`, `/signal`, `/risk`, `/digest`) und Hintergrund-Scheduler |

---

## Konfiguration

- `.env` — lokale Zugangsdaten (Telegram-Token/Chat-ID, optional `SOCKS5_PROXY`; siehe `.env.example`, nicht versioniert).
- `config.py` — Asset-Universum (`FULL_ASSET_MAP`, `ASSET_TYPES`, `SECTOR_MAP`), Datenquellen und Basisschwellen.
- `timing_policy_session.json` — aktive Regeln und Schwellenwerte der Session-Timing-Policy über 8 Märkte.
- `models/session_split/research_config.json` — Konfiguration kausaler Filter und Schwellenwerte für Session Split.
- `levels_policy.json` — aktive Sniper-Levelparameter und qualifizierte Assets.
- `auto_trader_config.json` — Parameter für Paper-Trading- / What-If-Simulationen (aus `auto_trader_config.example.json` kopieren).

Häufige Umgebungsvariablen:

| Variable | Beschreibung |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Training oder Scoring auf eine Teilmenge von Tickern beschränken |
| `GTRADE_TIMING_POLICY=1` | Timing-Policy-Overlay aktivieren (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Optimierungsziel für Levels (`sniper80`, `equity`, `rate`) |
| `GTRADE_LIVE_TG_ALERTS=1` | Automatische Live-RL-Push-Alerts in `alert_bot.py` aktivieren (auch per `/livealert on\|off`) |
| `ATRATUS_PYTHON` | Optionaler expliziter Python-Interpreterpfad für `desktop_app.py` |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Optionales Proxy-Routing (`auto`, `on`, `off`) mit direktem Fallback |
| `MOEX_LIVE_PROVIDER` | Echtzeit-MOEX-Anbieter: `auto` (Standard: `moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) oder explizit `moex_apim` \| `tinvest` \| `finam` \| `alor` \| `bcs` \| `moex_iss` |

<details>
<summary><b>Anleitung: Echtzeit-MOEX-Feeds für Live-Trading verbinden (ohne 15-Min.-Verzögerung)</b></summary>

Standardmäßig sind anonyme **MOEX ISS**-Kurse um 15 Minuten verzögert. Für verzögerungsfreie `1m`-Kerzen, `1s`-Trades (OFI) und L1-Orderbücher (`bid`/`ask`/Spread) auf `TQBR` ohne zusätzliche SDKs genügt **ein beliebiger** kostenloser Read-only-Broker-Token oder ein kostenpflichtiger MOEX ISS / AlgoPack API-Key:

| Anbieter | `.env`-Variable | Echtzeitdaten | Token / API-Key erstellen |
| --- | --- | --- | --- |
| **MOEX ISS / AlgoPack (kostenpflichtig)** | `MOEX_API_KEY` | `1m`, `1s` (OFI), Börsen-L1 + `IMOEX` | MOEX AlgoPack / DataShop (`apim.moex.com`) → API-Key (`Authorization: Bearer`) |
| **T-Invest API (T-Bank)** | `TINVEST_TOKEN` | `1m`, `1s` (OFI), L1-Orderbuch | T-Investments-Webportal → *Einstellungen → T-Invest API-Tokens* (**Nur Lesen**) |
| **Finam Trade API** | `FINAM_API_SECRET` | `1m`, `1s` (OFI), L1-Orderbuch | Finam-Kundenportal (`tradeapi.finam.ru`) → *API-Tokens* (Read-only-Secret) |
| **Alor OpenAPI** | `ALOR_REFRESH_TOKEN` | `1m`, `1s` (OFI), L1-Orderbuch | Alor Developer Portal (`alor.dev`) → *Refresh Token* (nur Lesen) |
| **BCS Trade API** | `BCS_REFRESH_TOKEN` | `1m`, L1-Quote (`bid`/`ask`/`last`) | BCS-Webportal → *API-Tokens* (`trade-api-read` Refresh-Token) |
| **MOEX ISS (Standard)** | *(keine)* | `1m`, `1s`, L1 (15 Min. verzögert) | Funktioniert sofort ohne Token und dient automatisch als Fallback |

**Schritte zur Einrichtung:**

1. Erstellen Sie bei einem der oben genannten Broker einen kostenlosen **Read-only**-API-Token (Handelsrechte werden nicht benötigt).
2. Kopieren Sie `.env.example` nach `.env` (falls noch nicht vorhanden) und tragen Sie den Token ein:

```env
MOEX_LIVE_PROVIDER=auto
# MOEX_API_KEY=ihr_moex_algopack_api_key
TINVEST_TOKEN=t.ihr_readonly_token
# FINAM_API_SECRET=ihr_finam_secret
# ALOR_REFRESH_TOKEN=ihr_alor_refresh_token
# BCS_REFRESH_TOKEN=ihr_bcs_refresh_token
```

3. Starten Sie WebUI (`webapp.py`) oder die Desktop-App (`desktop_app.py`) neu.
4. Im `auto`-Modus prüft Atratus konfigurierte Anbieter der Reihe nach (`moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) mit automatischem Failover; mit `MOEX_LIVE_PROVIDER=finam` (oder `moex_apim`/`tinvest`/`alor`/`bcs`) legen Sie einen festen Anbieter fest.

</details>

---

## Projektstruktur

```text
data_engine.py          Tages-/Wochenkurs-Import (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       1H-Kerzen-Import & stündlicher RL-Abgleich -> intraday.db
predict.py              Volluniversum-Inferenz, Live-Gating und Signallogging
performance_tracker.py  Live-Abgleich über Tages-, Level-, TA- und 1H-Logs
policy_status.py        CLI für Backtest- vs. Live-Policy-Audit
webapp.py               FastAPI-Dashboard und JSON-API (EN/RU, Dunkel/Hell/System-Themes)
desktop_app.py          Leichtgewichtiges natives Desktop-Fenster (pywebview WebView2/WebKit + --app-Fallback)
live_intraday.py        1m/1s-Multi-Market-Feed-Collector, CLI-Monitor, --autolearn & --bootstrap-rl
train_levels.py         Sniper-Level-Optimierer und Holdout-Gate
train_timing.py         Session- und Entry-Timing-Policy-Fitter
train_rl.py             Universal-RL-Trainer (DPG, IQL, 1H Snell)
ta_scan.py              Täglicher Stage-2 BH-FDR-TA-Scanner
ta_scan_hourly.py       Stündlicher TA-Scanner
backtest.py             Holdout-Bewertung (PnL, Sharpe, Drawdown, Brier, Alpha)
risk_manager.py         Kelly-Sizing, Verlustlimits und Taleb-Tail-Risk-Gate
portfolio.py            Portfolioanalytik und Sektorbelastung
sector_rotation.py      Freitagsausgerichtete Wochenrenditen & Sektor-Momentum
correlation_alert.py    Cross-Asset-Korrelationsmatrix, Stressindex und Shift-Alerts
guru_report.py          Fundamental-Scoring (Lynch, Buffett, Graham, Munger)
guru_tracker.py         60-Tage-Track-Record & Kalibrierung des Guru Council
alert_bot.py            Stündliche Telegram-Benachrichtigungen
scheduler.py            Hintergrund-Scheduler für Daten, Prognosen und Checks
analyst.py              Strukturierte Analyst-CLI (`run`, `skills`, `score`, `intraday`, `macro`, `brains`)
analyst_skills/         Modulare Markdown-Domain-Playbooks (`<slug>/SKILL.md`) für Markt- & Event-Checklisten
run_gtrade.bat          Interaktiver Windows-Launcher
core/                   Gemeinsame Quant-Bibliothek (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, live_trading, live_rl_online, hourly_tracker, dashboard, ...)
templates/              Jinja2-Vorlagen für die FastAPI-Weboberfläche
launcher/               Quellcode der nativen Windows-Launcher (AtratusHub.exe, AtratusCli.exe)
installer/              Windows- (Inno Setup 6) & macOS-Installer (.dmg / Atratus.app) + Python-Bootstrap
tests/                  Pytest-Unit- und Integrationstestsuite
```

---

## Tests & Codequalität

```bash
ruff check .
pytest -q
```

---

## Akademischer Hintergrund

Entwickelt und mit Auszeichnung (*Ausgezeichnet*) an der **Staatlichen Technischen Universität Moskau „N. E. Bauman“ (BMSTU)** als angewandtes quantitatives Forschungs- und Software-Engineering-Projekt verteidigt.

---

## Lizenz & Haftungsausschluss

Lizenziert unter der **PolyForm Noncommercial License 1.0.0** — frei nutzbar, veränderbar und teilbar für nichtkommerzielle Zwecke (Privatgebrauch, Forschung, Bildung, gemeinnützige Organisationen). Für kommerzielle Nutzung ist eine separate Lizenz erforderlich. Siehe [`LICENSE`](LICENSE).

Atratus wird **ausschließlich zu Forschungs- und Bildungszwecken** bereitgestellt. Nichts in diesem Repository stellt eine Anlage-, Finanz-, Rechts- oder Steuerberatung oder eine Aufforderung zum Kauf oder Verkauf von Finanzinstrumenten dar. Historische oder simulierte Ergebnisse garantieren keine zukünftigen Resultate. Die Software wird „wie besehen“ ohne jegliche Gewährleistung bereitgestellt; Sie tragen die volle Verantwortung für sämtliche Entscheidungen auf Grundlage ihrer Ausgaben.
