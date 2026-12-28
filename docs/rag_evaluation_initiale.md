# Évaluation initiale de la recherche RAG

Le jeu `data/rag_questions.csv` contient 40 questions rédigées et un document/page de référence pour chacune. Les références ont été sélectionnées à partir de passages extraits directement des PDF. Il s'agit d'un jeu de travail préparé par l'assistant, qui demande une relecture indépendante, notamment pour les pages contenant plusieurs sujets ou des tableaux.

Le premier passage de `python -m scripts.evaluate_rag evaluate` retrouve la page attendue dans les cinq premiers résultats pour 8 questions sur 40, soit un rappel@5 de 0,20. Le détail question par question est dans `data/rag_recall_results.json`. L'objectif du cahier des charges est 0,80. Le score initial montre que la recherche lexicale actuelle, surtout sur les documents anglais interrogés en français, est insuffisante.

Les 40 questions ont servi au premier diagnostic. Pour préserver une évaluation finale, préparer un autre jeu de développement pour les modifications du moteur et réserver une nouvelle série de 40 questions, rédigées et vérifiées par les membres, à la mesure finale. Les 20 questions de `data/rag_review.csv` attendent des réponses sourcées et deux jugements de fidélité indépendants. Aucun taux de fidélité n'est disponible.

Les PDF URB-005 et URB-006 sont des scans. Ils étaient absents de l'index lors de la première mesure.
## Itération de recherche du jeu de développement

Les 40 questions préparées par l'assistant sont utilisées uniquement pour le développement. Le premier moteur retrouvait la page attendue pour 8 questions sur 40. Après filtrage des mots courants, ajout d'un lexique français/anglais de télédétection et prise en compte du titre du document, le rappel@5 atteint 13 questions sur 40 (32,5 %). Voir `data/rag_development_results.json`.

Ce résultat reste inférieur à la cible de 80 %. Les références de ce jeu doivent être relues par le groupe. Un nouveau jeu de 40 questions, indépendant des réglages, est requis pour la mesure finale.

La commande `python -m src.rag.search build --ocr` active RapidOCR sur les deux scans après installation des dépendances de `requirements.txt`.

## Nouvelle itération OCR et réponses

L'inspection visuelle des PDF a montré que URB-005 est en arabe. Sa langue a été corrigée dans l'inventaire. URB-006 est en français. Un moteur RapidOCR local a extrait les deux scans. L'index comprend maintenant 30 documents et 6 974 passages. L'OCR arabe comporte des erreurs de caractères ; vérifier toute citation par rapport à la page d'origine.

Le RAG propose un extrait et sa référence en français. Cet extrait peut être seulement lié au sujet sans répondre à la question. Les extraits en anglais ou en arabe restent dans la langue d'origine. Les 20 brouillons sont dans `data/rag_review.csv`, avec les deux avis de fidélité encore vides. Ils ne sont pas approuvés.

Une recherche hybride sur les mots et les groupes de caractères améliore légèrement le rappel sur le jeu de développement : 16/40 (40 %), contre 14/40 (35 %) avant ce changement. Les groupes de caractères aident avec les accents, les flexions et les erreurs OCR ; un résultat doit aussi contenir un mot de la requête pour éviter les correspondances dues aux seuls caractères. Le score final exige un nouveau jeu indépendant, dont le modèle vierge est `data/rag_final_questions.csv`. Le script `python -m scripts.evaluate_rag review` refuse de calculer la fidélité tant que les deux avis ne sont pas renseignés.

Un filtre rejette aussi les questions qui contiennent plusieurs termes absents du vocabulaire documentaire, comme une recette de cuisine ou un résultat de football. Il s'agit d'une heuristique limitée : elle ne garantit pas que tous les passages retrouvés répondent à la question. Le classement des passages reste lexical ; le connecteur LLM optionnel intervient après cette recherche.

Les questions qui nomment explicitement Sentinel-2, WorldCover ou CORINE recherchent d'abord les documents de ce programme. Cette règle empêche notamment une question Sentinel-2 de remonter un document agricole seulement parce qu'il contient le terme « niveau 1C ». Le rappel sur le jeu de développement reste à 16/40.

Un connecteur optionnel pour le modèle NVIDIA `nvidia/nemotron-3.5-lightning-30b-a3b` est disponible dans l'interface via l'API NVIDIA. Il prend les trois premiers passages et ajoute leurs métadonnées bibliographiques à une réponse provisoire. La clé se configure dans `.env`, ignoré par Git, et n'est jamais envoyée au navigateur. Le taux de fidélité du cahier des charges attend les avis indépendants des deux membres.

## Vérification réelle du connecteur NVIDIA

La clé a ensuite été configurée localement et une requête réelle sur les bandes Sentinel-2 à 20 mètres a réussi en environ 20 secondes, avec les pages 51, 52 et 48 du manuel COP-001. Le modèle a répondu B8a. La page 52 contient à la fois « B8b » dans la légende de la figure 19 et « B8a » dans le texte des six bandes à 20 mètres. La réponse est donc présente dans un passage, mais le document comporte une contradiction. Le contrôle automatique signale désormais les variantes contradictoires de bande et affiche les sources pour vérification. Cet essai unique ne mesure pas la fidélité des 20 réponses demandées par le cahier des charges.

Les 24 questions manquées sont listées dans `data/rag_development_audit.csv` pour une vérification humaine de la page attendue. Par exemple, la question Q02 indique la page 53, alors que l'index retrouve la liste des bandes à 20 m à la page 52 du manuel. Le taux de 40 % dépend donc aussi de la qualité des références du jeu de développement. Aucune correction automatique des références n'a été faite.

`data/rag_reference_review.csv` place côte à côte un extrait de la page attendue et un extrait du premier résultat pour ces 24 cas. Les colonnes `human_verified_*` et `review_notes` restent vides. La question Q35 indique par exemple la page 30 du document FAO-006, qui traite de l'exploitation forestière, alors que la page 12 contient la définition de forêt plantée. Les membres doivent choisir et justifier la bonne référence avant tout recalcul du rappel.

Pour la mesure finale, les membres remplissent les 40 questions, documents et pages vérifiés de `data/rag_final_questions.csv`, puis lancent `python -m scripts.evaluate_rag evaluate --questions data/rag_final_questions.csv`. Deux membres lisent indépendamment l'extrait et la source de chaque ligne de `data/rag_review.csv`, remplissent les colonnes `reviewer_1_faithful` et `reviewer_2_faithful` avec `oui` ou `non`, puis lancent `python -m scripts.evaluate_rag review`.
