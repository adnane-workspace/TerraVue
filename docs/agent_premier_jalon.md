# Premier assistant territorial TerraVue

L'onglet « Assistant » et l'API locale `POST /api/agent/query` utilisent désormais l'extracteur LoRA F5 **local** si ses poids et CUDA sont présents. La sortie JSON est contrôlée strictement ; en cas d'erreur, le routage déterministe prend le relais. Le champ `extraction_mode` indique `lora`, `repli_règles`, `règles` ou `protection`. Une demande de documentation consulte le RAG sans lancer d'analyse de zone. Une demande sur un site MA001, MA003, MA004, MA006, MA011 ou MA021 utilise les résultats T1/T2 déjà calculés. L'extraction renvoie `zone`, `periode`, `theme` et `objectif` ; le journal nomme les outils appelés (maximum six).

L'assistant demande la zone ou la période manquante, retient la zone et la période pendant la session du serveur et accepte une nouvelle période pour la zone déjà choisie. Il refuse de conclure à une infraction ou de surveiller une personne. Si l'image T2 ou la recherche documentaire manque, il le signale sans affirmer un changement. La session peut être supprimée via le bouton de l'interface ou `DELETE /api/agent/session/<id>`.

Exemple de requête locale, après `python -m src.rag.web` :

```powershell
$body = @{message='Comment les surfaces ont changé sur MA003 entre 2024 et 2025 ?'; session_id='demo_1'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8765/api/agent/query -Method Post -ContentType 'application/json' -Body $body
```

Le pilote porte sur des **tuiles isolées**. L'outil `estimer_surfaces` renvoie donc `indisponible_pilote_tuile_unique` et l'assistant le dit clairement. Les classes et transitions prédites restent « à vérifier » ; F4 signale les douze images du pilote. Le jeu local `scripts/evaluate_agent_scenarios.py` couvre dix demandes usuelles, cinq erreurs et cinq demandes de prudence, avec une absence T2 simulée. Le dernier passage a réussi 20/20 cas : 14 ont utilisé LoRA, un a utilisé le repli déterministe et cinq ont été arrêtés par la protection avant modèle (`results/agent/scenarios_developpement.json`). Ses cas ont été rédigés pendant le développement et ajustés après observation des échecs ; leur résultat ne mesure donc pas une généralisation indépendante. Les quatre zones contiguës à deux dates, les surfaces avec incertitude, les avis humains, le test indépendant de l'agent et la note territoriale PDF restent à produire. Le PDF intermédiaire résume les résultats existants.
