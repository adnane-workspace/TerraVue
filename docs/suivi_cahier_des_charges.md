# État vérifiable face au cahier des charges

Ce suivi distingue les artefacts présents des validations qui demandent une relecture humaine. Les scénarios créés pour développer le logiciel ne sont pas un test final indépendant.

| Priorité | Exigence | État et preuve locale | À faire |
|---|---|---|---|
| 1 | Analyse territoriale T1/T2, quatre zones, surfaces et incertitude | Six paires de tuiles isolées ; agrégateur de tuiles adjacentes et bornes F4 dans `src/geospatial/zones.py` ; aucune des quatre zones réelles n'est assemblée | Préparer quatre emprises contiguës à deux dates, contrôler les surfaces et l'incertitude avec une méthode adaptée, puis faire valider l'interprétation avant toute note territoriale. |
| 2 | F5 et agent : extraction, outils, scénarios | Adaptateur local, routage et tests ; `src/nlp/lora_extractor.py`, `src/agent/core.py`, `tests/test_agent_core.py` | Rédiger et annoter 50 demandes F5 indépendantes ; faire évaluer des scénarios d'agent non utilisés pour le développement. |
| 3 | Test externe Maroc | Lot de 50 sites et grilles préparées ; `docs/test_externe_maroc.md` | Deux annotations humaines indépendantes, arbitrage des désaccords et mesure du décalage EuroSAT/Maroc. |
| 4 | RAG documentaire | Index, interface et évaluation de développement ; `docs/rag_evaluation_initiale.md` | Revoir les références et réponses à deux, puis tester sur de nouvelles questions ; comparer les stratégies de prompt requises. |
| 5 | Explicabilité et qualité des images | Grad-CAM, F4 et pilote documentés dans `docs/analyse_bitemporelle.md` | Relecture visuelle des paires T1/T2 et des alertes ; conserver la distinction entre transition candidate et changement confirmé. |
| 6 | F15, F16, rapport et livraison | Générateur de note provisoire pour une zone vérifiée dans `src/reports/zone_note.py` ; correction tracée et déclarative dans `src/agent/corrections.py` ; rapport intermédiaire disponible | Produire une note sur une vraie zone, faire authentifier et arbitrer les corrections, puis rédiger le rapport final de 15 à 20 pages avec les contributions et résultats validés. |

La prochaine étape est l'acquisition ou la préparation locale des quatre zones contiguës. L'agrégateur fournit des surfaces de classes **prédites par tuile entière** et des bornes liées au seul signalement F4 ; il ne fournit ni segmentation, ni intervalle statistique, ni preuve de changement réel. Les annotations, relectures et mesures manquantes ne peuvent pas être remplacées par des valeurs synthétiques.
