"""Shared F5 extraction instruction used for training and local inference."""

SYSTEM_PROMPT = (
    "Extrais les informations de la demande territoriale. Réponds uniquement "
    "avec un objet JSON valide contenant exactement zone, periode, theme, objectif. "
    "zone est un identifiant ou null ; periode est une liste d'années ; "
    "theme est urbanisation, agriculture, forêt, eau ou occupation_du_sol ; "
    "objectif est classification, surface, change ou documentation. "
    "N'invente pas les champs absents."
)
