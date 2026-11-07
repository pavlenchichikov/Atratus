# -*- coding: utf-8 -*-

# 1. Update README.de.md
with open("README.de.md", "r", encoding="utf-8") as f:
    de = f.read()

de_features = """- **Session-Split & High-Conviction Confluence Engine.** Zerlegt die tägliche Kursbewegung in Übernacht-Gap und reguläre Handelssitzung über 6 Märkte (`RUS`, `US`, `EU`, `COMMOD`, `CRYPTO`, `FOREX`). Verbindet 4 unabhängige Systeme (5-Kopf-Ensemble mit $z$-Scores für Überzeugung, Sektor-Momentum-Dezile, Volatilitäts-Sturm-Veto und 1H-Snell-RL-Limit-Ausführung) zu High-Conviction-Setups mit **65–75%+ Richtungspräzision**.

- **Session-Timing-Politik (Alle 6 Märkte im ADOPT-Status).** Walk-Forward-kalibrierte Haltedauer-Politiken in den aktiven Handel übernommen über alle 6 Märkte (`RUS`: 68,2 % Treffer / +69,7 bp/Bar, `FOREX`: 70,1 % / +7,9 bp, `COMMOD`: 52,6 % / +19,4 bp, `CRYPTO`: 51,2 % / +20,9 bp, `EU`: 52,9 % / +3,0 bp, `US`: 52,1 % / +1,4 bp).

- **Universelles Reinforcement Learning (Drei koordinierte Algorithmen).** Über alle 840+ Werte: (1) Kontinuierliche Shreve-Soner-DPG-Bänder mit Transaktionskosten (`models/rl/dpg_universal.npz`), (2) Offline-CatBoost-IQL für Positionsgrößen, (3) Optimale Stoppzeit via Snell-Envelope auf 1H-Balken (`WAIT PULLBACK` vs `EXECUTE NOW`).

- **Stündlicher Faktenabgleich in Echtzeit.** Protokolliert 1H-Empfehlungen und gleicht sie automatisch mit echten Schlusskursen ab (Live-Hit/Miss-Tacho und Alpha-Erfassung).

- **Quality Relative Strength.** 12-Monats-Forward-Bilanz (+0,43 %/Monat, 66,7 % Win-Rate) mit adaptiver HAR-Volatilitätsskalierung.

- **Eigenständige Desktop-Launcher.** Native Windows-Oberfläche im Dark-Design (`AtratusHub.exe`) und interaktives Konsolen-Terminal (`AtratusCli.exe`).
"""

de_pages = """
Seiten:
- `/sessions` - Session-Split & Confluence: Tages- vs. Übernacht-Signale über 6 Märkte, aktive Timing-Tabelle mit allen 6 übernommenen Märkten (+1,4 bis +69,7 bp/Bar) und High-Conviction Confluence-Panel (65–75%+) mit 1H-RL-Ausführungshinweisen (`WAIT PULLBACK` vs `EXECUTE NOW`)
- `/hybrid` - Hybrid-Rank: 4-Kopf-Ensemble auf Gruppenmedian-Ziele, relatives Momentum je Sektor und Anlageklasse
- `/strength` - Relative Stärke: 12-Monats-Forward-Bilanz (+0,43 %/Monat, 66,7 % Win-Rate) mit HAR-Skalierung
- `/rl` - Universelles RL: Status von Shreve-Soner DPG, CatBoost-IQL und 1H-Snell-Envelope mit 1-Klick-Nachschulung
- `/intraday` - Stündliche Empfehlungen & Faktenabgleich: Echtzeit-Hit/Miss-Tacho und Abgleich auf Knopfdruck
"""

if "Session-Split & High-Conviction Confluence" not in de:
    de = de.replace("## Funktionsweise", de_features + "\n## Funktionsweise")
    de = de.replace("Oder Menüpunkt `[WU]`, der sie direkt auf dem Dashboard öffnet.",
                    "Oder Menüpunkt `[WU]`, der sie direkt auf dem Dashboard öffnet.\n" + de_pages)
    with open("README.de.md", "w", encoding="utf-8", newline="\r\n") as f:
        f.write(de)
    print("README.de.md updated")

# 2. Update README.fr.md
with open("README.fr.md", "r", encoding="utf-8") as f:
    fr = f.read()

fr_features = """- **Décomposition en sessions et moteur de confluence (Confluence Engine).** Décompose le mouvement quotidien entre gap nocturne (overnight) et session régulière sur 6 marchés (`RUS`, `US`, `EU`, `COMMOD`, `CRYPTO`, `FOREX`). Réunit 4 systèmes indépendants (ensemble tabulaire à 5 têtes avec scores $z$ de conviction, déciles de momentum sectoriel, veto de tempête de volatilité et exécution limite RL Snell 1H) pour atteindre une **précision directionnelle de 65 à 75%+**.

- **Politique de timing de session (Les 6 marchés au statut ADOPT).** Politiques de maintien et sortie calibrées hors échantillon et promues en trading actif sur l'ensemble des 6 marchés (`RUS` : 68,2 % de succès / +69,7 bp/barre, `FOREX` : 70,1 % / +7,9 bp, `COMMOD` : 52,6 % / +19,4 bp, `CRYPTO` : 51,2 % / +20,9 bp, `EU` : 52,9 % / +3,0 bp, `US` : 52,1 % / +1,4 bp).

- **Apprentissage par renforcement universel (Trois moteurs coordonnés).** Appliqué sur l'ensemble des 840+ actifs : (1) Bandes continues de non-négociation de Shreve-Soner DPG avec coûts de transaction (`models/rl/dpg_universal.npz`), (2) IQL CatBoost hors ligne pour le dimensionnement, (3) Arrêt optimal par enveloppe de Snell sur barres 1H (`WAIT PULLBACK` vs `EXECUTE NOW`).

- **Rapprochement horaire des faits en temps réel.** Enregistre les recommandations horaires et les confronte automatiquement aux cours de clôture réels (odomètre Hit/Miss en direct et suivi de l'alpha généré).

- **Force relative de qualité (Quality Relative Strength).** Bilan prospectif sur 12 mois (+0,43 %/mois, 66,7 % de victoires) avec dimensionnement adaptatif basé sur la volatilité HAR.

- **Lanceurs de bureau autonomes.** Interface graphique Windows native en thème sombre (`AtratusHub.exe`) et terminal de console interactif (`AtratusCli.exe`).
"""

fr_pages = """
Pages principales :
- `/sessions` - Décomposition de session & Confluence : signaux jour vs nuit sur 6 marchés, tableau des politiques de timing avec les 6 marchés adoptés (+1,4 à +69,7 bp/barre) et panneau de confluence à haute conviction (65–75%+) avec conseil d'exécution RL 1H (`WAIT PULLBACK` vs `EXECUTE NOW`)
- `/hybrid` - Rang hybride : ensemble à 4 têtes sur cibles relatives médianes, classement du momentum relatif par secteur et classe d'actifs
- `/strength` - Force relative : bilan prospectif sur 12 mois (+0,43 %/mois, 66,7 % de victoires) avec dimensionnement HAR
- `/rl` - RL universel : état des bandes Shreve-Soner DPG, dimensionnement IQL et enveloppe de Snell 1H avec réentraînement en un clic
- `/intraday` - Recommandations horaires & rapprochement des faits : odomètre Hit/Miss en temps réel et réconciliation sur demande
"""

if "Décomposition en sessions et moteur de confluence" not in fr:
    fr = fr.replace("## Comment ça marche", fr_features + "\n## Comment ça marche")
    fr = fr.replace("Ou l'entrée `[WU]` du menu, qui l'ouvre directement sur le tableau de bord.",
                    "Ou l'entrée `[WU]` du menu, qui l'ouvre directement sur le tableau de bord.\n" + fr_pages)
    with open("README.fr.md", "w", encoding="utf-8", newline="\r\n") as f:
        f.write(fr)
    print("README.fr.md updated")
