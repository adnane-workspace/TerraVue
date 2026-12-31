# Revue visuelle proposée par l'assistant — Maroc50

Le fichier `data/assistant_review/maroc50_propositions.csv` contient **50 propositions de lecture visuelle de l'assistant** et un indice pour chaque tuile. Les images ont été inspectées depuis les PNG locaux, à l'aveugle : les prédictions réservées du ResNet18 n'ont pas été ouvertes pour établir ces propositions. Ce dossier n'est pas servi par l'interface web, afin de préserver une éventuelle annotation humaine ultérieure.

Ce fichier n'est **pas une annotation humaine**. Il ne remplace ni la double lecture indépendante du cahier des charges, ni une vérité terrain, ni l'arbitrage. Il ne doit pas être renommé `annotation_membre_1.csv` ou `annotation_membre_2.csv`, ni fourni à `scripts.maroc50 evaluate` comme une grille humaine. Aucun F1 Maroc officiel n'est calculé à partir de cette revue.

Une seule acquisition RGB de 64 × 64 pixels ne permet souvent pas de distinguer culture annuelle, culture permanente, jachère et sol nu. `Indetermine` signale ces cas ou les paysages mixtes ; `HorsTaxonomie` signale un sol aride dominant hors des dix classes EuroSAT. Ces décisions sont des **propositions visuelles**, à vérifier avec les images d'origine, d'autres dates et une personne compétente.
