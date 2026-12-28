# Test externe Maroc sur EuroSAT RGB

Le lot comprend cinq sites ciblés dans chacun de dix secteurs. Les points ont été choisis avant l’inférence. MA041 remplace un point voisin du Saïss pour lequel aucune acquisition utilisable n’a passé le filtre. Cette sélection géographique et limitée à une saison ne permet pas d’estimer la performance nationale.

Les données contiennent des observations Copernicus Sentinel-2 de 2024. Le catalogue public Element 84 Earth Search fournit les produits Sentinel-2 L2A. Le manifeste identifie chaque scène, l’URL du composite RGB TCI et du masque SCL, la date, les coordonnées, l’emprise et son système de projection. Le composite de visualisation et les conditions d’acquisition peuvent différer du rendu EuroSAT. Chaque image représente 640 × 640 m à 10 m/pixel. Le filtre SCL écarte les fenêtres contenant des pixels invalides, non classés, des ombres de nuages, des nuages ou de la neige.

## Double lecture

Distribuer séparément les ZIP membre_1 et membre_2. Chaque personne extrait son ZIP, ouvre `annotation.html` dans un navigateur et remplit les 50 classes et notes. Le bouton **Exporter mon CSV** fournit `annotation_membre_N.csv` ; le CSV vierge peut aussi être rempli dans un tableur. L’interface hors ligne n’affiche aucune prédiction. Exporter régulièrement le CSV pour sauvegarder la saisie. Conserver les prédictions réservées à part jusqu’à la clôture des annotations. Après retour des deux grilles, lancer depuis la racine du projet avec l’environnement activé :

```powershell
python -m scripts.maroc50 evaluate annotation_membre_1.csv annotation_membre_2.csv
```

En cas de désaccord, remplir une copie de la grille des désaccords, puis relancer la même commande avec `--consensus arbitrage.csv`. Le programme calcule l’accord brut et le kappa avant arbitrage. Il conserve les exclusions, leurs motifs de classe et le nombre de références utilisables. Le macro-F1 principal est calculé sur les classes présentes au Maroc et comparé à la moyenne des F1 EuroSAT pour ces mêmes classes. Le F1 marocain sur dix classes est rapporté si toutes sont représentées.

## Interprétation des résultats

Examiner la matrice de confusion et les lignes de analyse_tuiles.csv avec leur image d’origine et les notes des deux membres. Signaler les classes rares ou absentes, les cas mixtes, les confusions entre sols nus et cultures et les limites d’une observation à date unique. Toute explication de l’écart doit s’appuyer sur les erreurs et les effectifs effectivement observés. Si le groupe complète des classes absentes avec des sites d’autres pays, publier ces résultats séparément. Le compte Copernicus du groupe relève du suivi administratif du projet.
