# Évaluation initiale de la recherche RAG

Le jeu `data/rag_questions.csv` contient 40 questions rédigées et un document/page de référence pour chacune. Les références ont été sélectionnées à partir de passages extraits directement des PDF. Il s'agit d'un jeu de travail préparé par l'assistant, qui demande une relecture indépendante, notamment pour les pages contenant plusieurs sujets ou des tableaux.

Le premier passage de `python -m scripts.evaluate_rag evaluate` retrouve la page attendue dans les cinq premiers résultats pour 8 questions sur 40, soit un rappel@5 de 0,20. Le détail question par question est dans `data/rag_recall_results.json`. L'objectif du cahier des charges est 0,80. Le score initial montre que la recherche lexicale actuelle, surtout sur les documents anglais interrogés en français, est insuffisante.

Les 40 questions ont servi au premier diagnostic. Pour préserver une évaluation finale, réserver une nouvelle série de 40 questions, rédigées et vérifiées par les membres, à la mesure finale. Les 20 questions de travail disposent maintenant de réponses NVIDIA sourcées dans `data/rag_nvidia_review.csv` ; deux jugements de fidélité indépendants restent nécessaires. Aucun taux de fidélité n'est disponible.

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

Les 24 questions manquées sont listées dans `data/rag_development_audit.csv` pour une vérification humaine de la page attendue. La question Q02 illustre la limite de la comparaison à une seule page : la page 52 contient la liste des bandes à 20 m et la page 53 contient aussi leur tableau de résolution et de signal/bruit. La page 52 retrouvée est donc pertinente, même si la référence indiquée est la page 53. Le taux de 40 % dépend aussi de la manière dont les pages acceptables sont annotées. Aucune correction automatique des références n'a été faite.

`data/rag_reference_review.csv` place côte à côte un extrait de la page attendue et un extrait du premier résultat pour ces 24 cas. Les colonnes `human_verified_*` et `review_notes` restent vides. La question Q35 indique par exemple la page 30 du document FAO-006, qui traite de l'exploitation forestière, alors que la page 12 contient la définition de forêt plantée. Les membres doivent choisir et justifier la bonne référence avant tout recalcul du rappel.

`data/rag_reference_assistant_triage.csv` contient une préanalyse des 24 cas à confronter aux PDF : 12 références semblent pertinentes, 9 pages demandent une relecture ciblée et 3 questions ont plusieurs pages plausibles. Ces catégories sont des propositions de l'assistant ; les quatre colonnes de validation humaine restent vides. Lorsque chaque ligne porte un document, une ou plusieurs pages et le nom du relecteur, `python -m scripts.finalize_rag_reference_triage` prépare `data/rag_questions_partially_reviewed.csv` sans modifier le jeu initial. Les 16 références qui n'étaient pas dans cet audit gardent leur annotation initiale et nécessitent elles aussi une validation avant une évaluation indépendante.

Pour la mesure finale, les membres remplissent les 40 questions, documents et pages vérifiés de `data/rag_final_questions.csv`, puis lancent `python -m scripts.evaluate_rag evaluate --questions data/rag_final_questions.csv`. Deux membres lisent indépendamment l'extrait et la source de chaque ligne de `data/rag_review.csv`, remplissent les colonnes `reviewer_1_faithful` et `reviewer_2_faithful` avec `oui` ou `non`, puis lancent `python -m scripts.evaluate_rag review`.

## Lot de 20 réponses NVIDIA à relire

`data/rag_nvidia_review.csv` contient 20 réponses produites avec l'API NVIDIA à partir des 20 questions de travail. Les passages envoyés proviennent uniquement des documents COP-001 à COP-008 marqués dans l'inventaire Copernicus Open Access, ESA Open Documentation ou CC BY 4.0. Le script `python -m scripts.prepare_nvidia_rag_review` reprend après interruption et refuse de remplacer une grille contenant déjà des avis humains. Une réponse signale la contradiction B8a/B8b du manuel, et trois réponses indiquent une absence d'information. Ces cas doivent être jugés comme les autres ; aucun taux de fidélité n'est encore calculé.

Les deux membres renseignent séparément `reviewer_1_faithful` et `reviewer_2_faithful` dans ce CSV, avec `oui` ou `non`, après lecture de la question, de la réponse et des pages consultées. Ils peuvent décrire une erreur dans `notes`. Ensuite : `python -m scripts.evaluate_rag review --review-file data/rag_nvidia_review.csv`. Le calcul exige les 20 paires d'avis. Pour le rappel@5, `expected_page` peut contenir plusieurs pages vérifiées, séparées par `|`, lorsque chacune répond réellement à la question.

## Réglage lexical suivant

Une comparaison des pondérations du moteur hybride sur les **40 questions de développement déjà utilisées** a conduit à réduire le poids des groupes de caractères de 0,50 à 0,25 et à augmenter celui du titre de 0,05 à 0,10. Sur ces mêmes références provisoires, le rappel@5 exact passe de **16/40 à 18/40 (45 %)** ; détail dans `data/rag_development_results_v2.json`. Ce résultat sert au diagnostic et n'est pas une évaluation indépendante. Il reste inférieur à l'objectif de 80 %. Les 24 références du premier audit attendent toujours leur vérification humaine ; certaines pages alternatives peuvent être correctes. Le lot figé de 20 réponses NVIDIA à relire n'a pas été régénéré après ce réglage.
