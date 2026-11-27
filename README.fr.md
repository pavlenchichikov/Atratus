# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[English](README.md) | [Русский](README.ru.md) | [**Français**](README.fr.md) | [Deutsch](README.de.md)

**Moteur quantitatif multi-actifs de signaux et de politiques d'exécution.** Couvre **846 instruments répartis en 35 groupes de marché** (actions américaines, européennes et russes, cryptomonnaies, devises, matières premières, indices mondiaux, taux, volatilité et ETF) grâce à des ensembles de machine learning par actif, une analyse technique validée statistiquement, un apprentissage par renforcement horaire, un timing par session, un contrôle des risques extrêmes et un tableau de bord FastAPI rapide. Signaux et gestion du risque uniquement — l'exécution reste manuelle.

> **Avertissement.** Atratus est un projet de recherche et d'éducation. Ses sorties sont des estimations statistiques, **et non des conseils financiers ni une recommandation d'achat ou de vente**. Les marchés comportent un risque de perte en capital. Voir [Avertissement](#licence-et-avertissement).

[![Télécharger l'application Android](https://img.shields.io/badge/Download-Android%20APK-brightgreen?logo=android&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus.apk)

---

## Sommaire

- [Architecture principale](#architecture-principale)
- [Interface Web](#interface-web)
- [Captures d'écran](#captures-décran)
- [Démarrage rapide](#démarrage-rapide)
- [Pipeline quotidien et entraînement](#pipeline-quotidien-et-entraînement)
- [Configuration](#configuration)
- [Structure du projet](#structure-du-projet)
- [Tests et qualité](#tests-et-qualité)
- [Licence et avertissement](#licence-et-avertissement)

---

## Architecture principale

Atratus sépare la prévision directionnelle du filtrage des transactions, du timing d'entrée et du dimensionnement du risque afin que chaque couche soit validée hors échantillon et réconciliée avec les résultats réels stockés dans SQLite (`market.db`, `intraday.db`).

- **Ensemble ML par actif (`train_hybrid.py`, `train_chunked.py`)**
  Chaque instrument entraîne son propre ensemble walk-forward (CatBoost + LSTM + Transformer + TCN) avec embargo anti-fuite, calibration des probabilités, seuils dédiés et sélection champion-challenger.
- **Niveaux de trading Sniper (`train_levels.py`, `core/levels.py`)**
  Convertit les signaux actifs en zones d'entrée ATR, stops suiveurs / seuil de rentabilité, objectifs de prise de profit et tailles de position bornées par le risque. La qualification hors échantillon (`levels_policy.json`) cible un taux de réussite **80 %+ (TP vs SL)** avec drawdown maîtrisé.
- **Analyse technique Stage-2 BH-FDR (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Filtre les figures chartistes, configurations de chandeliers, zones de support/résistance et systèmes de tendance par validation hors échantillon et contrôle FDR de Benjamini-Hochberg. Seules les règles statistiquement validées alimentent les signaux actifs (`ta_signal_stats`, `ta_signal_log`).
- **Apprentissage par renforcement universel 1H (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`)**
  Coordonne trois politiques horaires multi-marchés : bandes continues de non-négociation de Shreve-Soner (DPG), estimation hors ligne Double-IQL pour l'avantage et le dimensionnement, et arrêt optimal par enveloppe de Snell (`EXECUTE NOW` vs `WAIT PULLBACK`), réconciliés chaque heure dans `hourly_recommendations_log`.
- **Découpage par session et timing (`core/session_split.py`, `core/session_timing.py`, `train_timing.py`)**
  Décompose le mouvement journalier en gap nocturne et séance régulière sur 6 marchés régionaux (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`) avec règles calibrées d'entrée, de maintien et de sortie.
- **Laboratoire Research & 80%+ Policy Lab (`core/research_audit.py`, `policy_status.py`)**
  Compare les métriques hors échantillon aux résultats réels sur les 4 piliers (Sniper Levels, Proven TA, 1H Universal RL, Session Timing) avec borne inférieure de Wilson à 95 %, matrice de confluence multicouche, contrôle de calibration et quarantaine glissante sur 60 jours par classe d'actifs.
- **Gestion du risque et filtre de Taleb (`risk_manager.py`, `portfolio.py`)**
  Dimensionnement de Kelly, limites de drawdown, contrôle d'exposition sectorielle et alertes de corrélation (`correlation_alert.py`), ainsi qu'un **filtre causal de risque extrême (Taleb)** basé sur le rang percentile historique de volatilité (réduction au-delà de `0.70`, blocage des nouvelles entrées au-delà de `0.85`).
- **Couches fondamentales et transversales (`guru_report.py`, `core/rel_strength.py`, `core/hybrid_rank.py`)**
  Notation fondamentale long terme (Lynch, Buffett, Graham, Munger) pour les actions, force relative sur 12 mois avec ajustement de volatilité HAR et classement intrasectoriel.

---

## Interface Web

Lancez le tableau de bord FastAPI (sans chargement de TensorFlow au démarrage ; lecture directe SQLite avec cache TTL/mtime) :

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

| Domaine | Routes | Rôle |
| --- | --- | --- |
| **Signaux actifs** | `/`, `/radar`, `/today`, `/asset/{name}` | Radar de signaux, feuille du jour, fiche actif détaillée, graphiques, espérance de gain, probabilités intrajournalières |
| **Exécution et politiques** | `/levels`, `/rl`, `/ta`, `/intraday`, `/sessions` | Niveaux Sniper, Universal RL 1H (DPG/IQL/Snell), scanner TA BH-FDR, journal horaire, découpage par session |
| **Portefeuille et risque** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Positions ouvertes, diversification, liste de surveillance Taleb, simulateur What-If |
| **Marché et macro** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Régime de marché, largeur du marché, rotation sectorielle, force relative, classement hybride, valorisation |
| **Diagnostics et recherche** | `/research`, `/models`, `/experience`, `/analyst` | Audit 80 %+ (holdout vs live), matrice de confluence, quarantaine de dérive, santé des modèles, archive d'expériences |

Toutes les pages disposent d'API JSON sous `/api/...`, d'un rafraîchissement automatique et d'une palette rapide `Ctrl/Cmd + K`.

---

## Captures d'écran

**Radar de signaux** — régime de marché, largeur et convictions principales :

![Radar de signaux](assets/screenshot-radar.png)

**Fiche actif** — graphique en chandeliers, consensus des modèles, seuils ajustés et niveaux de trading :

![Fiche actif](assets/screenshot-asset.png)

**Historique des signaux** — signaux BUY / SELL tracés sur l'historique des prix :

![Signaux sur le prix](assets/screenshot-signals.png)

---

## Démarrage rapide

### Prérequis

- Python `3.10+` (`3.12` recommandé ; GPU TensorFlow optionnel pour l'entraînement)
- Lanceur Windows (`run_gtrade.bat`) ou tout shell POSIX

### Installation

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
pip install -r requirements.txt
cp .env.example .env
```

### Flux quotidien

```bash
# 1. Télécharger les cotations journalières/hebdomadaires, la largeur de marché et FINRA
python data_engine.py

# 2. Télécharger les barres horaires (1H) pour l'intraday, l'analyse technique et Universal RL
python intraday_fetch.py

# 3. Calculer les signaux calibrés, niveaux de trading et consensus RL
python predict.py

# 4. Réconcilier les résultats réels et actualiser l'audit des politiques
python performance_tracker.py
python policy_status.py

# 5. Lancer l'interface Web
uvicorn webapp:app --host 127.0.0.1 --port 8000
```

Sous Windows, `run_gtrade.bat` offre un menu interactif unifié pour mettre à jour les données, calculer les signaux, réentraîner les modèles et ouvrir le tableau de bord.

---

## Pipeline quotidien et entraînement

| Commande | Rôle |
| --- | --- |
| `python data_engine.py` | Mises à jour incrémentales Yahoo Finance, MOEX ISS et Binance + largeur de marché et FINRA |
| `python intraday_fetch.py` | Mises à jour incrémentales des barres 1H dans `intraday.db` |
| `python predict.py` | Inférence complète, filtrage live-gate, niveaux de trading et consensus RL |
| `python performance_tracker.py` | Réconciliation de `prediction_log`, `level_log`, `recommendation_log` et des résultats RL 1H |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Validation Stage-2 BH-FDR des figures, niveaux et systèmes de tendance |
| `python train_chunked.py` | Réentraînement par lots économe en RAM avec sélection champion-challenger |
| `python train_levels.py` | Optimisation et validation hors échantillon des paramètres Sniper ATR |
| `python train_timing.py` | Calibration et validation des politiques de timing de session |
| `python train_rl.py` | Entraînement multi-marchés DPG, Double-IQL et Snell 1H |
| `python policy_status.py` | Génération de `policy_status.json` (backtest vs live + audit 80 %+) |
| `python backtest.py` | Évaluation hors échantillon (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Audit d'intégrité SQLite et couverture des modèles |
| `python alert_bot.py` / `python scheduler.py` | Bot Telegram horaire et planificateur d'exécution en arrière-plan |
| `python push_signals.py` | Publication des instantanés vers Supabase (Web et Android) |

---

## Configuration

- `.env` — secrets locaux (jeton Telegram, `SOCKS5_PROXY` optionnel, accès Supabase ; voir `.env.example`, jamais versionné).
- `config.py` — univers d'actifs (`FULL_ASSET_MAP`, `ASSET_TYPES`), sources et seuils de base.
- `adopted_genome.json` — surcharges actives de variables et d'hyperparamètres chargées via `core/adopted.py`.
- `levels_policy.json` — paramètres Sniper actifs et liste des actifs qualifiés.
- `auto_trader_config.json` — paramètres de simulation sur compte virtuel.

Variables d'environnement principales :

| Variable | Description |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Limiter l'entraînement ou l'inférence à un sous-ensemble d'actifs |
| `GTRADE_WORKERS` / `GTRADE_MAX_FOLDS` | Nombre de processus parallèles et limite de plis walk-forward |
| `GTRADE_ADAPTIVE_NETS=1` | Adapter la taille des réseaux neuronaux à l'historique disponible |
| `GTRADE_FORCE_PROMOTE=1` | Forcer la promotion des champions après changement de variables |
| `GTRADE_TIMING_POLICY=1` | Activer la couche de timing (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Objectif d'optimisation des niveaux (`sniper80`, `equity`, `rate`) |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Routage proxy optionnel (`auto`, `on`, `off`) avec repli direct |

---

## Structure du projet

```text
data_engine.py          Collecte journalière/hebdomadaire (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       Collecte horaire 1H -> intraday.db
predict.py              Inférence globale, filtrage live et journalisation des signaux
performance_tracker.py  Réconciliation des résultats réels (journalier, niveaux, TA, RL 1H)
policy_status.py        Audit CLI backtest vs live et pile de précision 80 %+
webapp.py               Tableau de bord FastAPI et API JSON
train_hybrid.py         Entraînement de l'ensemble par actif (CatBoost + LSTM + Transformer + TCN)
train_chunked.py        Réentraînement multi-processus par lots maîtrisant la RAM
train_levels.py         Optimiseur et filtre hors échantillon des niveaux Sniper
train_timing.py         Calibration des politiques de timing et de session
train_rl.py             Entraînement Universal RL (DPG, IQL, Snell 1H)
ta_scan.py              Scanner d'analyse technique journalier Stage-2 BH-FDR
ta_scan_hourly.py       Scanner d'analyse technique horaire
backtest.py             Évaluation hors échantillon (PnL, Sharpe, drawdown, Brier, alpha)
risk_manager.py         Dimensionnement de Kelly, limites de perte et filtre de Taleb
portfolio.py            Analytique de portefeuille, exposition sectorielle et corrélations
guru_report.py          Couche fondamentale valeur (Lynch, Buffett, Graham, Munger)
alert_bot.py            Notifications horaires Telegram
push_signals.py         Publication vers Supabase (Web + APK Android)
scheduler.py            Planificateur de mise à jour, prédiction et contrôle
run_gtrade.bat          Menu interactif Windows
core/                   Bibliothèque quantitative partagée (features, ensemble, levels, ta, research_audit, dashboard, ...)
templates/              Gabarits Jinja2 de l'interface Web
launcher/               Ressources de compilation du lanceur Windows
supabase/               Schéma SQL pour la synchronisation Web/mobile
tests/                  Suite de tests unitaires et d'intégration pytest
```

---

## Tests et qualité

```bash
ruff check .
pytest -q
```

---

## Licence et avertissement

Distribué sous licence **PolyForm Noncommercial License 1.0.0** — libre d'utilisation, de modification et de partage à des fins non commerciales (usage personnel, recherche, enseignement, organismes sans but lucratif). Tout usage commercial nécessite une licence distincte. Voir [`LICENSE`](LICENSE).

Atratus est fourni **uniquement à des fins de recherche et d'éducation**. Aucun élément de ce dépôt ne constitue un conseil en investissement, financier, juridique ou fiscal, ni une sollicitation d'achat ou de vente d'instruments financiers. Les performances passées ou simulées ne préjugent pas des résultats futurs. Le logiciel est fourni « en l'état », sans garantie d'aucune sorte ; vous assumez l'entière responsabilité des décisions prises à partir de ses résultats.
