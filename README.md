# TerraVue

TerraVue est un prototype d'aide à l'analyse territoriale à partir de tuiles Sentinel-2. Il classe dix types d'occupation du sol, affiche les trois classes les plus probables et une carte Grad-CAM, signale les images à vérifier, consulte un corpus documentaire et compare deux acquisitions d'un même lieu. **Les prédictions restent des hypothèses à contrôler par une personne compétente.**

Le projet est **en cours** : l'évaluation EuroSAT est réalisée, mais les quatre zones marocaines contiguës, les validations humaines et le rapport final manquent encore. [État détaillé face au cahier des charges](docs/suivi_cahier_des_charges.md).

## État du projet

| Partie | Ce qui est disponible | Limite actuelle |
| --- | --- | --- |
| Vision EuroSAT | CNN entraîné de zéro et ResNet18 sélectionnés sur validation, puis testés sur les mêmes 4 050 tuiles. F1 macro test : **92,74 %** et **96,69 %**. Matrices de confusion, Top-3 et Grad-CAM. | Ces scores ne mesurent pas la performance au Maroc. |
| Signalement F4 | **20/20** images difficiles signalées ; **203/4 043** tuiles EuroSAT normales également signalées dans l'essai local. | Une alerte demande une inspection ; l'absence d'alerte ne valide pas la classe. |
| Test externe Maroc | 50 tuiles Sentinel-2 et deux kits d'annotation en aveugle. | Les deux grilles humaines et le F1 externe restent à produire. |
| Deux dates | Six paires de tuiles marocaines analysées ; agrégateur de tuiles adjacentes et bornes liées à F4. | Les six sites sont dispersés. Aucune des **quatre zones contiguës** exigées n'est assemblée ; les changements réels ne sont pas validés. |
| Documents RAG | Recherche locale avec sources ; rappel@5 de **18/40** sur un jeu de développement. | Références à relire et nouveau test indépendant nécessaires. |
| Extraction et assistant | LoRA local 1,5B avec repli par règles, mémoire et journal. **20/20 scénarios de développement** réussis après correction du routage. | Le test F5 de 50 demandes rédigées à la main et l'évaluation indépendante de l'agent manquent. |
| Note et corrections | Générateur de note PDF provisoire pour une zone vérifiée ; correction de tuile enregistrée séparément avec auteur déclaré et motif. | Pas de note de zone réelle. L'identité du correcteur n'est pas authentifiée et la correction ne vaut pas arbitrage. |

Les chiffres de développement ne sont pas des résultats finaux. Les avis visuels, annotations, relectures et mesures manquantes ne sont pas remplacés par des données synthétiques.

## Démarrage local

Depuis la racine du dépôt, avec **Python 3.12** et les dépendances déjà disponibles dans l'environnement du projet :

```powershell
python -m src.rag.web
```

Ouvrir [http://127.0.0.1:8765](http://127.0.0.1:8765). L'interface donne accès aux résultats EuroSAT, aux tuiles Maroc, aux six comparaisons T1/T2, à la recherche documentaire et à l'assistant. Le serveur écoute sur `127.0.0.1`.

Le parcours **Documents RAG → Rechercher** utilise l'index local. S'il est absent et si les dépendances et modèles OCR sont déjà disponibles localement, le reconstruire à partir des PDF présents :

```powershell
python -m src.rag.search build --ocr
```

L'onglet **Assistant** utilise le LoRA local si le modèle, son adaptateur, CUDA et leurs dépendances sont disponibles ; sinon il indique le repli par règles. L'onglet **Deux dates** permet de déclarer une correction de classe. Elle est ajoutée à `results/bitemporal/corrections.jsonl` sans modifier la prédiction initiale.

**Accès externe optionnel :** le bouton « Réponse NVIDIA » appelle l'API NVIDIA et lui transmet la question ainsi que des passages et métadonnées documentaires. Ne pas utiliser ce bouton pour un travail strictement local. La recherche documentaire et les tests ci-dessous n'en ont pas besoin. Le fichier `.env`, s'il est utilisé pour cette option, reste local et ne doit jamais être publié.

Le dépôt peut ne pas contenir les jeux de données, les poids et certains résultats : `data/raw/`, `data/processed/`, `data/external/`, `models/` et les archives ZIP sont ignorés par Git. Les dépendances sont décrites dans [requirements.txt](requirements.txt) et [requirements-llm.txt](requirements-llm.txt). Le démarrage du serveur n'installe pas de logiciel ; vérifier séparément la disponibilité des modèles locaux avant de reconstruire l'index ou d'utiliser le LoRA.

## Vérifier le code

```powershell
python -m pytest -q
```

La suite couvre notamment le découpage EuroSAT, le routage de l'assistant, les pannes et garde-fous, l'alignement GeoTIFF, l'adjacence des zones, les corrections tracées et le PDF provisoire. Les tests utilisent des données locales ou simulées ; ils ne remplacent pas les évaluations humaines du cahier des charges.

## Principaux flux de travail

### EuroSAT et modèles

- `data/raw/eurosat/eurosat/2750/` : images RGB d'origine, réparties en dix classes.
- `python -m scripts.audit_eurosat` : contrôle d'intégrité et découpage stratifié **70/15/15**, graine 42. Les augmentations concernent seulement l'entraînement.
- `results/scratch_final_20261227_172543/` et `results/resnet18_20261227_173516/` : historiques, mesures de test et matrices de confusion déjà produits.
- [Protocole Maroc50](docs/test_externe_maroc.md) : distribution des deux kits et évaluation après annotations indépendantes. Les prédictions réservées doivent rester masquées jusqu'à la clôture de la double lecture.

### Analyse à deux dates et note territoriale

Le [protocole bitemporel](docs/analyse_bitemporelle.md) explique la préparation et l'analyse d'une paire RGB/SCL sur une même emprise de **640 × 640 m à 10 m/pixel**. Pour une zone composée de tuiles **réellement adjacentes**, déjà analysées aux mêmes dates :

```powershell
python -m scripts.summarize_zone --zone-id zone_01 --analysis chemin/tuile_1/analysis.json chemin/tuile_2/analysis.json --out results/zones/zone_01.json
python -m scripts.generate_zone_note results/zones/zone_01.json --out results/zones/zone_01_note.pdf
```

L'agrégateur vérifie les sources GeoTIFF, leurs empreintes, les masques SCL, les dates et la contiguïté. Les « surfaces » sont celles des **classes prédites par tuile entière** ; les bornes F4 traitent les tuiles signalées comme inconnues. Ce ne sont ni des intervalles de confiance statistiques, ni une carte pixel par pixel, ni une mesure du changement réel. Les six sites actuels ne peuvent pas être regroupés artificiellement en zone.

### Documents, extraction et agent

- [Recherche et évaluation RAG](docs/rag_evaluation_initiale.md) : méthode, résultats de développement et grilles de relecture.
- [Extraction F5 et LoRA](docs/extraction_f5.md) : 300 demandes synthétiques d'entraînement, 50 de validation et une grille **vierge** pour les 50 demandes de test à rédiger et annoter à la main. Sur la validation synthétique, l'extraction exacte passe de 32/50 en few-shot à 46/50 avec LoRA, tandis que le F1 macro de l'objectif baisse de 0,949 à 0,919.
- [Assistant et scénarios](docs/agent_premier_jalon.md) : mémoire de session, choix des outils, demandes de précision, traitement des pannes et refus des conclusions juridiques ou de surveillance. Le résultat des 20 scénarios est un **diagnostic de développement**, pas un test indépendant.

## Structure du dépôt

| Chemin | Rôle |
| --- | --- |
| `src/vision/` | Chargement EuroSAT, modèles, prédictions, Grad-CAM et F4. |
| `src/geospatial/` | Alignement T1/T2 et validation des zones contiguës. |
| `src/nlp/`, `src/rag/`, `src/agent/` | Extraction locale, recherche documentaire et assistant. |
| `src/reports/` | Note territoriale PDF provisoire. |
| `scripts/` | Préparation, analyse, évaluation et génération des artefacts. |
| `presentation/`, `TerraVue.html` | Interface servie localement. |
| `tests/`, `docs/`, `results/` | Tests, protocoles et résultats disponibles. |

## Ce qu'il reste à livrer

1. Préparer **quatre zones marocaines contiguës à deux dates** avec leurs images et masques locaux, puis vérifier les surfaces, l'incertitude et les transitions sur le terrain.
2. Obtenir deux annotations indépendantes pour Maroc50, les avis visuels T1/T2 et les 50 demandes F5 rédigées et annotées par les membres.
3. Relire les références et réponses RAG, comparer les stratégies de prompt demandées et évaluer l'agent sur des cas indépendants.
4. Produire les notes de zones réelles et le **rapport final de 15 à 20 pages**, avec sources, limites et contributions des membres.

Le [suivi du cahier des charges](docs/suivi_cahier_des_charges.md) détaille les preuves présentes et les conditions de clôture. Le [rapport intermédiaire](results/rapport_intermediaire_terravue.pdf) est un brouillon, pas le rapport final.
