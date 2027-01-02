# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
![BMSTU : Soutenu avec mention](https://img.shields.io/badge/BMSTU-Soutenu%20avec%20mention-004B87.svg)

[English](README.md) | [Русский](README.ru.md) | [**Français**](README.fr.md) | [Deutsch](README.de.md)

**Moteur quantitatif multi-actifs de signaux et de politiques d'exécution.** Couvre **1 969 instruments vérifiés répartis sur 38 groupes de marché et 22 secteurs** (405 instruments MOEX dont 63 contrats perpétuels FORTS et 31 séries OFZ/obligations ; actions américaines, européennes et Asie/LatAm & ADR, crypto, paires forex majeures/croisées/exotiques, matières premières, indices mondiaux, futures CME 23/5, taux, volatilité et ETF larges/obligataires/thématiques/tactiques) avec des modèles de session en coupe transversale, une analyse technique validée statistiquement, de l'apprentissage par renforcement à action continue, un contrôle du régime de volatilité et du risque extrême, et un tableau de bord FastAPI bilingue (EN/RU). Signaux et analytique de risque uniquement — l'exécution reste manuelle.

> **Avertissement.** Atratus est un projet de recherche et d'éducation. Ses sorties sont des estimations statistiques de modèles, **et non un conseil financier ni une recommandation d'achat ou de vente d'un titre**. Les marchés comportent un risque substantiel de perte. Voir [Licence et avertissement](#licence-et-avertissement).

[![Télécharger l'installateur Windows](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![Télécharger pour macOS](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

---

## Sommaire

- [Architecture principale](#architecture-principale)
- [Interface Web et fenêtre bureau](#interface-web-et-fenêtre-bureau)
- [Captures d'écran](#captures-décran)
- [Démarrage rapide](#démarrage-rapide)
- [Pipeline quotidien et entraînement](#pipeline-quotidien-et-entraînement)
- [Configuration](#configuration)
- [Structure du projet](#structure-du-projet)
- [Tests et qualité](#tests-et-qualité)
- [Licence et avertissement](#licence-et-avertissement)

---

## Architecture principale

Atratus sépare la prévision directionnelle du filtrage des trades, du timing d'entrée et du dimensionnement du risque afin que chaque couche soit validée indépendamment hors échantillon et réconciliée avec les résultats réalisés dans SQLite (`market.db`, `intraday.db`).

- **Session Split v4 et politique de timing (`core/session_split.py`, `core/session_timing.py`, `core/timing_policy.py`, `train_timing.py`)**
  Moteur principal du radar (`~20–25 s` sur tout l'univers). Décompose les mouvements quotidiens en gaps nocturnes (`overnight`), séances intrajournalières (`intraday`) et journées complètes (`day`) sur **8 marchés** (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`, `INDICES`, `ETFS`) via un ensemble de 5 têtes arborescentes (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoostClassifier`, `CatBoost-Huber` + modèle de carry BIS pour `FOREX`) combiné à des réseaux PyTorch (`Transformer` + `GRU`), avec filtres causaux de volatilité/z-score et règles `ENTER / HOLD / EXIT / STAY_OUT` (`timing_policy_session.json`).
- **Régime de volatilité v4 et amplitude journalière (`core/vol_regime.py`)**
  98 variables causales HAR-CJ (variation bipolaire, décomposition des sauts, Parkinson, Rogers-Satchell, Garman-Klass, Yang-Zhang, EWMA, VIX et état transversal du groupe/marché) traitées par un ensemble global `LightGBM + CatBoost + Huber` et 8 modèles spécialistes par groupe (`grp_<G>.txt`) avec seuils calibrés (`<= 0.22` calme / `>= 0.78` turbulent), associés aux estimations HAR d'amplitude journalière pour le dimensionnement et les stops.
- **Niveaux de trading Sniper (`train_levels.py`, `core/levels.py`)**
  Convertit les signaux actifs `BUY` / `SELL` en zones d'entrée ATR, stops suiveurs/seuil de rentabilité, objectifs de prise de profit et tailles de position bornées par le stop (`levels_policy.json`). Les niveaux sont affichés sur `/levels`, `/radar`, `/today`, `/intraday` et `/asset/{name}`, avec réconciliation en direct sur `level_log`.
- **Apprentissage par renforcement universel (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`, `core/rl_recommendations.py`, `core/hourly_tracker.py`)**
  Coordonne trois politiques 1H multi-marchés sur l'ensemble de l'univers : bandes de non-échange continues de Shreve-Soner (DPG), estimations hors ligne Double-IQL d'avantage/taille, et arrêt optimal de Snell à horizon fini (`EXECUTE NOW` vs `WAIT PULLBACK`), réconciliés chaque heure dans `hourly_recommendations_log`.
- **Moniteur intrajournalier Live et Online RL sur erreurs (`live_intraday.py`, `core/live_trading.py`, `core/live_rl_online.py`)**
  Diffuse les barres `1m` / `1s` et cotations L1 (Binance, MOEX, Yahoo) avec VWAP `±1σ`, Order Flow Imbalance (OFI), garde de spread, déduplication unique par actif/direction, plancher de précision Online RL auto-stabilisant et **moniteur de trades actifs et sorties** (`+ Track`) jusqu'à **300 actifs simultanés** (`8–32` threads parallèles configurables). Inclut la réconciliation TP/SL par barrière, la couverture du noyau liquide, des créneaux causaux de 20 minutes, le journal du bandit contextuel et l'apprentissage autonome Online RL (`--autolearn` 24/7 et `--bootstrap-rl` rapide par Experience Replay 1m).
- **Dérivés, perpétuels et options (`core/derivatives_engine.py`, `core/options_engine.py`)**
  Suit les contrats perpétuels MOEX FORTS (`USDRUBF`, `EURRUBF`, `CNYRUBF`, `IMOEXF`, `GLDRUBF`, `BTCUSDF`, perpétuels sur actions US), le funding/basis Binance USDT-M, la courbe des taux OFZ (`TQOB`) avec DV01 et les spreads StatArb sur `/derivatives` et `/options`.
- **Analyste et compétences métier (`analyst.py`, `core/analyst/`, `analyst_skills/`)**
  Évaluation structurée de dossiers d'actifs (mode solo ou équipe) avec des **playbooks métier Markdown** modulaires dans `analyst_skills/<slug>/SKILL.md` (`moex-equities`, `us-earnings`, `crypto-perps`, `macro-rate-day`, `tail-risk-veto`, plus vos propres playbooks). Sélectionne automatiquement jusqu'à 2 playbooks pertinents selon le marché et les déclencheurs d'événements/volatilité (texte pur, aucune exécution de code ; interrupteur global `GTRADE_ANALYST_SKILLS=0`), gérable via CLI (`analyst.py skills`), WebUI (`/analyst`) et le lanceur bureau (`ANR` / `ANSK`).
- **Moteur de confluence (`core/confluence_engine.py`)**
  Unifie Session Split, Session Timing, Hybrid Rank, Volatility Regime et l'exécution RL 1H en signaux de confluence à forte conviction affichés dans le tableau de bord.
- **Analyse technique BH-FDR de niveau 2 (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Filtre les figures chartistes, structures en chandeliers, zones de support/résistance et systèmes de tendance par validation hors échantillon stricte et contrôle FDR de Benjamini-Hochberg. Seules les règles statistiquement prouvées atteignent les signaux en direct (`ta_signal_stats`, `ta_signal_log`).
- **Couches fondamentales et transversales (`core/hybrid_rank.py`, `core/rel_model.py`, `core/guru.py`, `guru_tracker.py`)**
  Classement sectoriel **Hybrid Rank v2** à 5 jours (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoost-Huber` + ensemble `Transformer`/`GRU` sur 8 groupes), classificateur multi-horizons **Model Rank** (`CatBoost` sur `5–250 j`) avec **Relative Strength** sur 12 mois (volatilité HAR), et notation fondamentale **Guru Council** à 60 jours selon quatre approches (`Lynch` GARP, `Buffett` qualité, `Graham` marge de sécurité, `Munger` filtre de risque et veto).
- **Gestion du risque, secteurs et corrélations (`risk_manager.py`, `portfolio.py`, `sector_rotation.py`, `correlation_alert.py`)**
  Dimensionnement borné par Kelly, plafonds de drawdown, **porte causale de risque extrême Taleb** (réduction de taille au-dessus de `0.70`, blocage des nouvelles entrées au-dessus de `0.85`), cartes thermiques sectorielles chronologiques alignées au vendredi et matrices de corrélation multi-actifs (`20d / 60d / 120d`) avec stress systémique `mean(|r|)` et alertes de rupture de régime.
- **Audit des politiques et réconciliation (`core/research_audit.py`, `policy_status.py`)**
  Réconcilie les métriques hors échantillon et les résultats réels sur Sniper Levels, TA prouvée, Universal RL 1H et Session Timing avec bornes inférieures de Wilson à 95 %, attribution de confluence, calibration et quarantaine de dérive sur 60 jours.

---

## Interface Web et fenêtre bureau

Démarrer le tableau de bord FastAPI (lit les tables SQLite précalculées avec cache TTL/mtime et SWR HTML, prend en charge les thèmes **Sombre / Clair / Système**, les modes **Simple / Pro**, la localisation stricte **EN / RU** avec dates adaptées et l'arrêt propre en un clic **Exit**) :

```bash
# Interface Web classique dans le navigateur
uvicorn webapp:app --host 127.0.0.1 --port 8000

# Fenêtre bureau native légère (faible RAM, WebView2 sous Windows / WebKit sous macOS)
# Détecte automatiquement l'environnement Python du projet et partage le port 8000
python desktop_app.py
```

| Domaine | Routes | Rôle |
| --- | --- | --- |
| **Signaux en direct** | `/`, `/radar`, `/today`, `/live`, `/asset/{name}` | Radar avec niveaux actifs, feuille d'action quotidienne (`Entry / Stop / Target + R:R`), moniteur Live RL `1m/1s` en temps réel (jusqu'à 300 flux et 32 threads, marqueurs Bandit, alertes Telegram), graphiques par actif, probabilités intrajournalières |
| **Exécution et politiques** | `/levels`, `/rl`, `/derivatives`, `/options`, `/ta`, `/intraday`, `/sessions` | Niveaux Sniper + réconciliation `level_log`, Universal RL 1H (DPG/IQL/Snell), perpétuels MOEX/Binance, courbe OFZ & StatArb, scanner TA BH-FDR, journal horaire, session split |
| **Portefeuille et risque** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Positions ouvertes, diversification et exposition sectorielle, veille Taleb, simulateur What-If, courbes de précision réalisée |
| **Transversal et macro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Régime de marché, largeur, carte sectorielle chronologique, force relative, Hybrid Rank, corrélations `20d/60d/120d` et décalages, Conseil Guru, flux RSS parallèle |
| **Diagnostics et recherche** | `/research`, `/analyst`, `/models`, `/experience`, `/setup` | Audit direct vs hors échantillon, journal d'analyste et gestion des skills métier, santé des modèles, archive d'expériences, assistant de configuration |

Toutes les vues exposent des points de terminaison JSON correspondants sous `/api/...`, une actualisation automatique, un préchargement au survol et une navigation rapide via `Ctrl/Cmd + K`. La page `/live` s'ouvre instantanément depuis le cache local (`_live_board_cache.json`) et diffuse les cotations en arrière-plan.

---

## Captures d'écran

<details>
<summary>Afficher les captures WebUI (9 vues : Radar, Live RL, Aujourd'hui, Détail actif, Universal RL, Niveaux Sniper, Secteurs, Performance, Assistant d'installation)</summary>

<br>

**Radar de signaux (`/radar`)** — régime de marché, sentiment, largeur, précision des sessions et meilleures opportunités :

![Signal radar](assets/screenshot-radar.png)

**Moniteur Live Intraday RL (`/live`)** — flux 1m & 1s, VWAP, OFI, exécution Snell infra-horaire et journal en direct :

![Live intraday monitor](assets/screenshot-live.png)

**Feuille d'actions du jour (`/today`)** — signaux prioritaires avec entrée, stop, objectif et R:R :

![Today action sheet](assets/screenshot-today.png)

**Détail par actif (`/asset/AAPL`)** — direction du timing, calculateur de taille, amplitude HAR, consensus RL et analyse technique :

![Per-asset detail](assets/screenshot-asset.png)

**1H Universal RL (`/rl`)** — consensus multi-marchés Stateful DPG, Offline Double-IQL et Intraday 1H Stopping :

![Universal RL](assets/screenshot-rl.png)

**Niveaux de trading Sniper (`/levels`)** — zones d'entrée ATR, stops suiveurs, objectifs de profit et suivi `level_log` :

![Sniper price levels](assets/screenshot-levels.png)

**Carte thermique des secteurs (`/sectors`)** — rendements hebdomadaires alignés au vendredi et rotation sectorielle :

![Sector heatmap](assets/screenshot-sectors.png)

**Performance et précision (`/performance`)** — courbes de précision réalisée et audit de l'historique :

![Performance and accuracy](assets/screenshot-signals.png)

**Assistant de configuration (`/setup`)** — vérification GPU/disque, profils Lite/Full/Live, liste d'étapes et journal en direct :

![First-time setup wizard](assets/screenshot-setup.png)

</details>

---

## Démarrage rapide

### Prérequis

- Python `3.10+` (`3.12` recommandé ; GPU CUDA optionnel pour l'entraînement neuronal et RL)
- Lanceurs Windows (`run_gtrade.bat` prêt après clonage ; `AtratusHub.exe` et `AtratusCli.exe` compilés localement via `launcher\build.bat`) ou tout shell POSIX

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
# Optionnel — PyTorch CPU avant requirements (sur les machines sans CUDA 13.2) :
# pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

### Configuration initiale et réentraînement sélectif

> **Important — temps d'entraînement :** L'**entraînement initial** comme le **réentraînement périodique ultérieur** sont gourmands en calcul et **prennent un temps significatif** (profil `lite` : ~15–30 min sur GPU CUDA / ~40–90 min sur CPU ; profil `full` : ~45–120+ min sur GPU / ~2–4+ h sur CPU). Pour ajouter de nouveaux titres ou actualiser un seul actif ou marché sans réentraîner les 1 969 instruments, utilisez le **réentraînement sélectif** (`--scope new`, `--scope assets` ou `--scope market`).

Les poids entraînés (`models/`) et les bases SQLite (`market.db`, `intraday.db`) ne sont pas inclus dans Git ni dans les installateurs. Utilisez l'**assistant de configuration initiale (`setup_wizard.py`)** pour vérifier l'environnement (Python, paquets, GPU CUDA/CPU, espace disque), créer les fichiers `.env` et JSON par défaut, télécharger l'historique, entraîner les modèles et lancer la première prédiction Radar en une seule commande — avec points de sauvegarde (`_setup_state.json`) et reprise automatique en cas d'interruption :

```bash
# Vérifier l'environnement (Python, GPU/CPU, espace disque) et l'état de préparation
python setup_wizard.py --check

# Option A — Démarrage rapide (Lite, ~15–30 min GPU / ~40–90 min CPU) : historique quotidien, Session Split v4, Vol Regime, Sniper Levels et premier Radar
python setup_wizard.py --profile lite

# Option B — Installation complète (Full, ~45–120+ min GPU / ~2–4+ h CPU) : pile complète avec barres 1H, OOF, Hybrid Rank, Session Timing et 1H Universal RL
python setup_wizard.py --profile full

# Option C — Live Intraday RL uniquement (~5 min) : démarrage rapide pour le moniteur 24/7 /live (1m/1s)
python setup_wizard.py --profile live

# Réentraînement sélectif / par actif (évite de réentraîner les 1 969 instruments)
python retrain_models.py --status                       # Couverture DB & estimation de durée (GPU/CPU)
python retrain_models.py --scope new                    # Télécharger et calibrer uniquement les nouveaux actifs
python retrain_models.py --scope assets --assets SBER,GMKN,NVDA,BTC
python retrain_models.py --scope market --market RUS    # Session Split + OOF + Timing pour un seul marché
```

Les mêmes options sont disponibles visuellement :
- **Windows (`AtratusHub.exe` / `AtratusCli.exe`) & macOS (`Atratus.app` / `.dmg`)** : carte **`[SETUP]` First-Time Setup Wizard** pour l'installation initiale et **`[TRAIN]` Train / Retrain Models** dans *Daily Operations* (*Only New Assets*, *Per-Asset*, *Single Market*, *Core*, *Full* ou *Status & ETA*).
- **Interface Web (`/setup`, `/models`, `/asset/{name}`)** : `/setup` pour la configuration initiale, `/models` avec le panneau **Model Training & Selective Retraining** et journal en direct, ou le bouton **Train / Calibrate asset** directement dans la fiche d'un actif (`/asset/{name}`).

<details>
<summary>Configuration manuelle étape par étape (avancé)</summary>

```bash
# 1. Téléchargement initial des cours et sources auxiliaires multi-années
#    (sur une base vide, data_engine.py télécharge automatiquement tout l'historique)
python data_engine.py
python intraday_fetch.py --new

# Optionnel : backfill profond explicite sur une base existante
# python macro_stress_fetch.py --range 15y
# python cftc_pro_fetch.py --since 2010-01-01
# python crypto_ofi_fetch.py --days 2500
# python crypto_perp_fetch.py --days 90
# python moex_micro_fetch.py
# python finra_fetch.py --days 750
# python event_calendar_fetch.py

# 2. Entraînement initial des modèles et politiques (une fois avant le premier predict)
python -m core.session_split --train
python -m core.session_split --oof
python -m core.hybrid_rank --train
python -m core.vol_regime --train
python train_levels.py
python train_timing.py --signal session --by-market
python train_rl.py
```

</details>

### Exécuter le flux quotidien

```bash
# 1. Récupérer les cotations, la largeur de marché, FINRA, MOEX, CBOE/crédit, CFTC/BCE, Binance OFI/perps et le calendrier
python data_engine.py

# 2. Compléter les barres 1H et réconcilier les recommandations RL horaires
python intraday_fetch.py --top-up

# 3. Générer les signaux calibrés, niveaux de trading et consensus RL
python predict.py

# 4. Réconcilier les résultats réalisés et mettre à jour l'audit des politiques
python performance_tracker.py
python policy_status.py

# 5. Lancer le tableau de bord web (navigateur ou fenêtre bureau légère)
uvicorn webapp:app --host 127.0.0.1 --port 8000
# ou :
python desktop_app.py
```

Sous Windows, vous pouvez installer Atratus directement via **`Atratus-Setup.exe`** depuis [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) (installation dans `%LOCALAPPDATA%\Atratus` avec Python 3.12 isolé `.venv` et choix CPU/CUDA), compiler l'installateur localement via `installer\build_installer.bat`, ou exécuter `run_gtrade.bat` et **`AtratusHub.exe`** (lanceur bureau avec sélecteur segmenté **Simple / Advanced**, écran d'accueil Simple à 5 cartes incluant Setup, WebUI, Fenêtre bureau, Mise à jour quotidienne et Lancement Analyste avec choix du skill métier, barre de progression `0–100 %`, Auto-Learner Live RL 24/7 et arrêt automatique du WebUI à la fermeture) / **`AtratusCli.exe`** (compilés via `launcher\build.bat`).

Sur macOS, ouvrez **`Atratus-macOS.dmg`** depuis [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) et glissez `Atratus.app` dans `Applications` (Python 3.12 isolé `.venv` et données dans `~/Library/Application Support/Atratus` ; inclut le Control Hub macOS équivalent avec sélecteur **Simple / Advanced**, cartes Analyste & Skills, barre de progression, Fenêtre bureau et Live RL ; compilation locale via `bash installer/macos/build_dmg.sh`). Pour une build non signée, levez la quarantaine une fois si besoin : `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Pipeline quotidien et entraînement

| Commande | Rôle |
| --- | --- |
| `python retrain_models.py --scope new\|assets\|market\|core\|full` | Orchestrateur d'entraînement/réentraînement sélectif et par actif (`--status` affiche la couverture DB et la durée estimée) |
| `python data_engine.py [--assets CSV] [--new-only] [--fast]` | Mises à jour incrémentales Yahoo Finance, MOEX ISS et Binance + macro/micro et calendrier (`--new-only` / `--fast` pour les ajouts rapides) |
| `python intraday_fetch.py --top-up` | Complément incrémental OHLCV 1H dans `intraday.db` + réconciliation RL horaire (`--reconcile-only` pour la réconciliation seule) |
| `python predict.py` | Scoring complet de l'univers, filtrage live-gate, niveaux de trading et consensus RL |
| `python performance_tracker.py` | Réconcilie `prediction_log`, `level_log`, `recommendation_log` et les résultats TA |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Validation technique Stage-2 BH-FDR (figures, niveaux et tendances) |
| `python guru_report.py` / `python guru_tracker.py` | Notation fondamentale (Lynch, Buffett, Graham, Munger) et suivi à 60 jours |
| `python -m core.session_split --train [--market RUS,US]` | Réentraînement mensuel des modèles transversaux Session Split v4 sur 8 marchés (ou marchés choisis via `--market`) |
| `python -m core.hybrid_rank --train` | Réentraînement mensuel du classement Hybrid Rank v2 à 5 jours (arbres + Transformer/GRU) |
| `python -m core.vol_regime --train` | Réentraînement mensuel du modèle Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 spécialistes par groupe) |
| `python train_levels.py` | Calibrage et validation hors échantillon des paramètres Sniper ATR |
| `python train_timing.py --signal session --by-market` | Calibrage et validation des politiques de timing sur 8 marchés (`timing_policy_session.json`) |
| `python train_rl.py` | Entraînement des politiques RL multi-marchés DPG, Double-IQL et Snell 1H |
| `python live_intraday.py --monitor --telegram` | Flux `1m/1s` en direct avec verdicts d'exécution et alertes Telegram texte brut optionnelles |
| `python live_intraday.py --autolearn --telegram` | Boucle autonome 24/7 (flux `1m/1s`, réconciliation TP/SL, mise à jour Online RL sur erreurs et alertes Telegram) |
| `python live_intraday.py --bootstrap-rl` | Amorçage vectorisé rapide Online RL par Experience Replay 1m |
| `python analyst.py run [--skill <slug>]` | Évaluation structurée par dossier (sélection automatique des skills métier ou `--skill` explicite) |
| `python analyst.py skills [--enable/--disable <slug>]` | Liste, active ou désactive les playbooks métier Markdown dans `analyst_skills/` |
| `python desktop_app.py` | Ouvre Atratus dans une fenêtre bureau native légère (faible RAM, détection auto de Python) |
| `python policy_status.py` | Calcule `policy_status.json` (comparaison backtest vs réel) |
| `python backtest.py` | Évaluation hors échantillon portefeuille et par actif (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Audit d'intégrité SQLite en lecture seule et diagnostics de couverture |
| `python alert_bot.py` / `python scheduler.py` | Bot Telegram (`/top`, `/live [marché]`, `/livealert [on\|off]`, `/signal`, `/risk`, `/digest`) et planificateur d'arrière-plan |

---

## Configuration

- `.env` — secrets locaux (jeton/ID Telegram, `SOCKS5_PROXY` optionnel ; voir `.env.example`, jamais versionné).
- `config.py` — univers d'actifs (`FULL_ASSET_MAP`, `ASSET_TYPES`, `SECTOR_MAP`), sources de données et seuils de base.
- `timing_policy_session.json` — règles et seuils actifs de la politique de timing sur 8 marchés.
- `models/session_split/research_config.json` — configuration des filtres causaux et seuils pour Session Split.
- `levels_policy.json` — paramètres actifs des niveaux Sniper et liste des actifs qualifiés.
- `auto_trader_config.json` — paramètres de simulation papier / what-if (copier depuis `auto_trader_config.example.json`).

Variables d'environnement courantes :

| Variable | Description |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Limiter l'entraînement ou le scoring à un sous-ensemble de tickers |
| `GTRADE_TIMING_POLICY=1` | Activer la couche de timing (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Objectif d'optimisation des niveaux (`sniper80`, `equity`, `rate`) |
| `GTRADE_LIVE_TG_ALERTS=1` | Activer l'envoi automatique des alertes Live RL dans `alert_bot.py` (aussi via `/livealert on\|off`) |
| `ATRATUS_PYTHON` | Chemin explicite optionnel de l'interpréteur Python pour `desktop_app.py` |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Routage proxy optionnel (`auto`, `on`, `off`) avec repli direct |
| `MOEX_LIVE_PROVIDER` | Fournisseur MOEX temps réel : `auto` (défaut : `moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`), ou explicite `moex_apim` \| `tinvest` \| `finam` \| `alor` \| `bcs` \| `moex_iss` |

<details>
<summary><b>Guide : connecter des flux MOEX en temps réel pour le trading Live (sans délai)</b></summary>

Par défaut, **MOEX ISS** anonyme est différé de 15 minutes. Pour recevoir les bougies `1m`, le ruban de transactions `1s` (OFI) et le carnet L1 (`bid`/`ask`/spread) en temps réel sur `TQBR` sans SDK supplémentaire, connectez **n'importe quel** jeton courtier gratuit en lecture seule ou une clé API MOEX ISS / AlgoPack payante :

| Fournisseur | Variable `.env` | Données temps réel | Où obtenir le jeton / la clé API |
| --- | --- | --- | --- |
| **MOEX ISS / AlgoPack (payant)** | `MOEX_API_KEY` | `1m`, `1s` (OFI), L1 complet + `IMOEX` | MOEX AlgoPack / DataShop (`apim.moex.com`) → clé API (`Authorization: Bearer`) |
| **T-Invest API (T-Bank)** | `TINVEST_TOKEN` | `1m`, `1s` (OFI), carnet L1 | Espace web T-Investments → *Paramètres → Jetons T-Invest API* (**Lecture seule**) |
| **Finam Trade API** | `FINAM_API_SECRET` | `1m`, `1s` (OFI), carnet L1 | Portail client Finam (`tradeapi.finam.ru`) → *Jetons API* (clé secrète lecture seule) |
| **Alor OpenAPI** | `ALOR_REFRESH_TOKEN` | `1m`, `1s` (OFI), carnet L1 | Portail développeur Alor (`alor.dev`) → *Refresh Token* (lecture seule) |
| **BCS Trade API** | `BCS_REFRESH_TOKEN` | `1m`, cotation L1 (`bid`/`ask`/`last`) | Espace web BCS → *Jetons API* (refresh token `trade-api-read`) |
| **MOEX ISS (défaut)** | *(aucune)* | `1m`, `1s`, L1 (délai 15 min) | Fonctionne sans jeton et sert automatiquement de repli |

**Étapes de connexion :**

1. Générez un jeton API gratuit **en lecture seule** chez l'un des courtiers ci-dessus (aucun droit de passage d'ordres requis).
2. Copiez `.env.example` vers `.env` (si nécessaire) et ajoutez le jeton :

```env
MOEX_LIVE_PROVIDER=auto
# MOEX_API_KEY=votre_cle_api_moex_algopack
TINVEST_TOKEN=t.votre_jeton_lecture_seule
# FINAM_API_SECRET=votre_secret_finam
# ALOR_REFRESH_TOKEN=votre_refresh_token_alor
# BCS_REFRESH_TOKEN=votre_refresh_token_bcs
```

3. Redémarrez le WebUI (`webapp.py`) ou l'application bureau (`desktop_app.py`).
4. En mode `auto`, Atratus bascule automatiquement sur le fournisseur suivant (`moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) en cas d'indisponibilité ; définissez `MOEX_LIVE_PROVIDER=finam` (ou `moex_apim`/`tinvest`/`alor`/`bcs`) pour forcer un fournisseur précis.

</details>

---

## Structure du projet

```text
data_engine.py          Ingestion quotidienne/hebdomadaire (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       Ingestion 1H et réconciliation RL horaire -> intraday.db
predict.py              Inférence sur tout l'univers, filtrage et journalisation
performance_tracker.py  Réconciliation des résultats quotidiens, niveaux, TA et 1H
policy_status.py        CLI d'audit backtest vs réel des politiques
webapp.py               Tableau de bord FastAPI et API JSON (EN/RU, thèmes Sombre/Clair/Système)
desktop_app.py          Fenêtre bureau native légère (pywebview WebView2/WebKit + repli --app)
live_intraday.py        Collecteur 1m/1s multi-marchés, moniteur CLI, --autolearn et --bootstrap-rl
train_levels.py         Optimiseur et validateur hors échantillon des niveaux Sniper
train_timing.py         Ajustement des politiques de session et de timing
train_rl.py             Entraînement Universal RL (DPG, IQL, Snell 1H)
ta_scan.py              Scanner TA quotidien Stage-2 BH-FDR
ta_scan_hourly.py       Scanner TA horaire
backtest.py             Évaluation hors échantillon (PnL, Sharpe, drawdown, Brier, alpha)
risk_manager.py         Dimensionnement Kelly, limites de perte et porte Taleb
portfolio.py            Analytique de portefeuille et exposition sectorielle
sector_rotation.py      Rendements sectoriels hebdomadaires alignés au vendredi et momentum
correlation_alert.py    Matrice de corrélation, indice de stress et alertes de rupture
guru_report.py          Notation fondamentale (Lynch, Buffett, Graham, Munger)
guru_tracker.py         Suivi et calibration à 60 jours du Conseil Guru
alert_bot.py            Notifications horaires Telegram
scheduler.py            Planificateur d'arrière-plan données/prédictions/santé
analyst.py              CLI d'analyste structuré (`run`, `skills`, `score`, `intraday`, `macro`, `brains`)
analyst_skills/         Playbooks métier Markdown modulaires (`<slug>/SKILL.md`) par marché et événement
run_gtrade.bat          Lanceur interactif Windows
core/                   Bibliothèque quantitative partagée (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, live_trading, live_rl_online, hourly_tracker, dashboard, ...)
templates/              Gabarits Jinja2 pour l'interface FastAPI
launcher/               Sources des lanceurs Windows natifs (AtratusHub.exe, AtratusCli.exe)
installer/              Installateurs Windows (Inno Setup 6) & macOS (.dmg / Atratus.app) + bootstrap Python
tests/                  Suite de tests unitaires et d'intégration pytest
```

---

## Tests et qualité

```bash
ruff check .
pytest -q
```

---

## Contexte académique

Développé et soutenu avec mention (*Excellent*) à l'**Université technique d'État de Moscou-Bauman (BMSTU)** en tant que projet appliqué de recherche quantitative et d'ingénierie logicielle.

---

## Licence et avertissement

Distribué sous licence **PolyForm Noncommercial License 1.0.0** — libre d'utilisation, de modification et de partage à des fins non commerciales (usage personnel, recherche, éducation, associations). Toute utilisation commerciale nécessite une licence distincte. Voir [`LICENSE`](LICENSE).

Atratus est fourni **exclusivement à des fins de recherche et d'éducation**. Rien dans ce dépôt ne constitue un conseil en investissement, financier, juridique ou fiscal, ni une sollicitation d'achat ou de vente d'un instrument financier. Les performances passées ou simulées ne préjugent pas des résultats futurs. Le logiciel est fourni « tel quel », sans garantie d'aucune sorte, et vous assumez l'entière responsabilité des décisions prises à partir de ses résultats.
