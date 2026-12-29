# Premier assistant territorial TerraVue

L'onglet « Assistant » et l'API locale `POST /api/agent/query` exposent un premier flux **déterministe**. Une demande de documentation consulte le RAG sans lancer d'analyse de zone. Une demande sur un site MA001, MA003, MA004, MA006, MA011 ou MA021 utilise les résultats T1/T2 déjà calculés. L'extraction renvoie `zone`, `periode`, `theme` et `objectif` dans un objet JSON ; le journal nomme les outils appelés (maximum six).

L'assistant demande la zone ou la période manquante, retient la zone et la période pendant la session du serveur et accepte une nouvelle période pour la zone déjà choisie. Il refuse de conclure à une infraction ou de surveiller une personne. Si l'image T2 ou la recherche documentaire manque, il le signale sans affirmer un changement. La session peut être supprimée via le bouton de l'interface ou `DELETE /api/agent/session/<id>`.

Exemple de requête locale, après `python -m src.rag.web` :

```powershell
$body = @{message='Comment les surfaces ont changé sur MA003 entre 2024 et 2025 ?'; session_id='demo_1'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8765/api/agent/query -Method Post -ContentType 'application/json' -Body $body
```

Le pilote porte sur des **tuiles isolées**. L'outil `estimer_surfaces` renvoie donc `indisponible_pilote_tuile_unique` et l'assistant le dit clairement. Les classes et transitions prédites restent « à vérifier » ; F4 signale les douze images du pilote. Ce jalon ne satisfait pas encore l'exigence des quatre zones à deux dates, l'agent LLM entraîné, les surfaces avec incertitude, l'évaluation de vingt scénarios, ni la note territoriale PDF issue d'une analyse de zone. Le PDF intermédiaire résume seulement les résultats du projet déjà disponibles.
