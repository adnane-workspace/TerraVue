# Premier RAG TerraVue

Le corpus contient 30 PDF dans `data/documents`. L'index texte actuel couvre 28 PDF et conserve pour chaque passage le titre, l'organisme, la date de publication, la page et le lien source. Les PDF URB-005 et URB-006 sont des scans à traiter par OCR avant indexation. Ne pas les considérer comme couverts.

## Recherche locale

Depuis la racine du dépôt, avec les dépendances installées :

```powershell
python -m src.rag.search build
python -m src.rag.search search "Quelle est la résolution spatiale des bandes Sentinel-2 ?"
```

La commande affiche les cinq passages les mieux classés, chacun avec sa référence. Elle affiche « Information non trouvée dans le corpus » si aucun passage ne dépasse le seuil lexical. Ce seuil est provisoire. Une réponse rédigée en français et fidèle aux documents reste à intégrer.

## Évaluation

```powershell
python -m scripts.evaluate_rag prepare
```

La première grille contient 40 questions à rédiger, chacune avec l'identifiant du document et la page du passage attendu, vérifiés humainement. Le script `evaluate` refuse une grille incomplète puis mesure le rappel@5 en comparant les cinq références retrouvées à ces passages attendus.

La seconde grille prépare la double relecture de 20 réponses. Une case de fidélité ne doit être remplie qu'après lecture du passage cité et de la réponse produite. Aucun score RAG ou taux de fidélité n'est revendiqué avant ces contrôles.
