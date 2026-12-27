# Évaluation initiale de la recherche RAG

Le jeu `data/rag_questions.csv` contient 40 questions rédigées et un document/page de référence pour chacune. Les références ont été sélectionnées à partir de passages extraits directement des PDF. Il s'agit d'un jeu de travail préparé par l'assistant, qui demande une relecture indépendante, notamment pour les pages contenant plusieurs sujets ou des tableaux.

Le premier passage de `python -m scripts.evaluate_rag evaluate` retrouve la page attendue dans les cinq premiers résultats pour 8 questions sur 40, soit un rappel@5 de 0,20. Le détail question par question est dans `data/rag_recall_results.json`. L'objectif du cahier des charges est 0,80. Le score initial montre que la recherche lexicale actuelle, surtout sur les documents anglais interrogés en français, est insuffisante.

Les 40 questions ont servi au premier diagnostic. Pour préserver une évaluation finale, préparer un autre jeu de développement pour les modifications du moteur et réserver une nouvelle série de 40 questions, rédigées et vérifiées par les membres, à la mesure finale. Les 20 questions de `data/rag_review.csv` attendent des réponses sourcées et deux jugements de fidélité indépendants. Aucun taux de fidélité n'est disponible.

Les PDF URB-005 et URB-006 sont des scans. Le poste ne dispose pas actuellement d'un moteur OCR local, ils restent absents de l'index des passages.
