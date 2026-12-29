# Analyse bitemporelle Sentinel-2 : premier flux reproductible

Le code prépare deux composites RGB Sentinel-2 L2A et leurs masques SCL sur la **même emprise de 640 × 640 m à 10 m/pixel**, puis compare les classes proposées par le ResNet18 EuroSAT. Le site par défaut est MA001 (Casablanca), déjà fixé dans le lot Maroc50. T1 reprend sa scène de mai 2024 ; la recherche T2 cible mai–juin 2025. Les liens de scènes, dates, CRS et emprise sont consignés dans `sources.json`.

Depuis la racine du projet, avec Python et les dépendances installées :

```powershell
python -m scripts.prepare_bitemporal --site-id MA001 --start 2025-05-01 --end 2025-06-30 --out data/external/bitemporal/MA001
python -m scripts.bitemporal --rgb-t1 data/external/bitemporal/MA001/t1_rgb.tif --scl-t1 data/external/bitemporal/MA001/t1_scl.tif --date-t1 2024-05-05 --rgb-t2 data/external/bitemporal/MA001/t2_rgb.tif --scl-t2 data/external/bitemporal/MA001/t2_scl.tif --date-t2 2025-05-25 --out results/bitemporal/MA001
```

Pour un autre site ou une autre période, utiliser la date T2 indiquée dans `sources.json`. La préparation refuse les scènes sans couverture complète ou avec pixels SCL invalides, nuages, ombres ou neige. L'analyse vérifie l'ordre des dates par rapport au manifeste des scènes, la grille T1, le CRS, l'échelle et les deux masques ; elle recale T2 sur T1 si nécessaire. Elle écrit les deux images, leurs cartes Grad-CAM, `analysis.json` avec Top-3, score, statut « à vérifier » et transition de classes candidate, ainsi qu'une grille `review.csv` à remplir après inspection visuelle. Elle copie aussi `sources.json` dans le dossier de résultats.

Les commandes refusent d'écraser un dossier de résultats déjà rempli. Pour reproduire l'essai sans toucher à `MA001`, choisir un autre chemin avec `--out` pour chacune des deux commandes.

Une différence entre classes prédites ne prouve pas un changement réel. Une même classe n'exclut pas des modifications à l'intérieur de la tuile. Le résultat requiert une vérification visuelle des deux scènes et de leurs dates ; ce flux ne produit pas de surface de changement ni de carte de transitions pixel par pixel. Le test externe Maroc50 et ses annotations restent séparés.

**Premier essai réel MA001 :** scènes Sentinel-2 `S2A_29SPT_20240505_1_L2A` (5 mai 2024) et `S2B_29SPT_20250525_0_L2A` (25 mai 2025). Les deux images sont sur la grille EPSG:32629, à 10 m/pixel. ResNet18 propose « Highway » aux deux dates, avec des scores respectifs de 80,14 % et 67,87 %. Le filtre F4 indique « à vérifier » pour les deux. Le modèle ne propose donc pas de transition **entre classes prédites** sur ce site, mais aucune conclusion sur le changement réel n'est validée. Les images, cartes et métadonnées sont dans `results/bitemporal/MA001/` ; une personne doit compléter `review.csv` après comparaison visuelle.

## Pilote de six secteurs

Avant de consulter les cinq nouvelles prédictions, les premiers identifiants des secteurs Doukkala, Azrou, Sous-Massa, Loukkos et Haouz ont été ajoutés à MA001 dans `data/bitemporal_cohort.csv`. Chaque fenêtre T2 couvre au plus 30 jours avant et après l'anniversaire de T1. Le script `python -m scripts.run_bitemporal_cohort` reprend les sites déjà analysés et écrit `results/bitemporal/cohort_summary.csv`.

| Site | Secteur | Classe T1 → T2 proposée | Transition de classes candidate |
| --- | --- | --- | --- |
| MA001 | Casablanca | Highway → Highway | Non |
| MA003 | Doukkala | PermanentCrop → AnnualCrop | Oui |
| MA004 | Azrou | PermanentCrop → PermanentCrop | Non |
| MA006 | Sous-Massa | PermanentCrop → PermanentCrop | Non |
| MA011 | Loukkos | AnnualCrop → AnnualCrop | Non |
| MA021 | Haouz | PermanentCrop → PermanentCrop | Non |

Les **six paires** ont été acquises et analysées. F4 signale les **12 images** comme atypiques par rapport à EuroSAT. Ce signalement empêche de traiter la transition MA003 comme une conversion confirmée. Des parcelles changent visuellement d'aspect entre les dates ; l'activité agricole, la saison et le rendu RGB peuvent expliquer une partie de ces différences. Le pilote ciblé ne représente ni les 50 sites Maroc50 ni le territoire national.

La planche `results/bitemporal/planche_6_sites.png` montre les six paires. Le kit `results/bitemporal/revue_visuelle_6_sites.zip` contient les 12 images, cette planche et `annotation_visuelle.csv` **sans prédictions**. Après une lecture indépendante, remplir chaque ligne avec `oui`, `non` ou `incertain`, un indice visuel et le nom du relecteur. Puis importer la grille complétée :

```powershell
python -m scripts.import_bitemporal_review annotation_visuelle.csv
```

L'import refuse les lignes incomplètes ou les dates incompatibles et conserve l'avis dans `results/bitemporal/visual_review.csv`. À ce stade, **aucune des six paires n'a reçu cette validation visuelle**. Le résumé du modèle reste descriptif et ne mesure pas la précision de détection d'un changement réel.

## Préparer une zone contiguë à partir de tuiles vérifiées

`python -m scripts.summarize_zone --zone-id zone_01 --analysis <tuile_1>/analysis.json <tuile_2>/analysis.json <tuile_3>/analysis.json <tuile_4>/analysis.json --out results/zones/zone_01.json` assemble des analyses **déjà calculées**. Le script vérifie les quatre GeoTIFF sources et leurs empreintes SHA-256 pour chaque tuile, les masques SCL, les dates du manifeste lorsqu'il existe, le CRS, l'échelle de 10 m/pixel et une grille rectangulaire complète sans chevauchement ni trou. Il refuse d'écraser un résultat existant.

La sortie compte la surface des **classes prédites pour des tuiles entières**. Pour chaque classe, les bornes F4 traitent les tuiles « à vérifier » comme inconnues : la borne basse ne compte que les tuiles non signalées prédites dans cette classe ; la borne haute y ajoute toutes les tuiles signalées. Ces bornes ne sont pas des intervalles de confiance et ne corrigent pas les erreurs éventuelles sur les tuiles non signalées. Le script compte séparément les transitions de classes candidates ; il ne mesure pas la surface de changement réel ni une carte pixel par pixel.

Les six sites du pilote sont dispersés et leurs dates diffèrent : ils ne constituent donc pas les quatre zones exigées. Il faut acquérir ou préparer localement de vraies tuiles adjacentes à deux dates cohérentes, puis effectuer la relecture visuelle et la validation terrain avant de conclure.

Quand un fichier de zone valide existe, `python -m scripts.generate_zone_note results/zones/zone_01.json --out results/zones/zone_01_note.pdf` crée une note PDF **provisoire** avec les deux composites RGB, les dates, les surfaces prédites, les bornes F4, les transitions candidates et les références locales. Le générateur recalcule la zone à partir des analyses et refuse un résumé modifié. Aucune note de zone réelle n'est encore produite, faute de quatre zones contiguës.

L'onglet « Deux dates » permet aussi de déclarer une correction de classe pour une tuile T1 ou T2. L'API locale `POST /api/agent/correction` demande `site_id`, `date_label`, `classe_corrigee`, `auteur` et `motif`. Elle ajoute une entrée horodatée à `results/bitemporal/corrections.jsonl`, avec l'empreinte de l'analyse initiale ; elle ne change pas la prédiction ni la grille de relecture indépendante. L'identité est déclarative et n'est pas authentifiée : cette fonction ne vaut pas arbitrage humain à elle seule.
