"""Append user-submitted tile corrections without changing model predictions."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from src.config import EUROSAT_CLASSES, PROJECT_ROOT


PILOT = PROJECT_ROOT / "results" / "bitemporal"
LOG = PILOT / "corrections.jsonl"
LOCK = Lock()
SITE = re.compile(r"MA\d{3}\Z")


def record_correction(payload: dict, *, pilot: Path = PILOT, log: Path = LOG) -> dict:
    """Record a declared human correction with a hash of the original analysis."""
    if not isinstance(payload, dict):
        raise ValueError("Correction invalide.")
    site = payload.get("site_id")
    label = payload.get("date_label")
    new_class = payload.get("classe_corrigee")
    author = payload.get("auteur")
    reason = payload.get("motif")
    if not isinstance(site, str) or SITE.fullmatch(site) is None:
        raise ValueError("Identifiant de tuile invalide.")
    if label not in ("t1", "t2") or new_class not in EUROSAT_CLASSES:
        raise ValueError("Date ou classe corrigée invalide.")
    if (not isinstance(author, str) or not 2 <= len(author.strip()) <= 100 or
            not isinstance(reason, str) or not 10 <= len(reason.strip()) <= 500):
        raise ValueError("Indiquez un auteur et un motif de 10 à 500 caractères.")
    analysis_path = pilot / site / "analysis.json"
    if not analysis_path.is_file():
        raise ValueError("Analyse de tuile introuvable.")
    raw = analysis_path.read_bytes()
    analysis = json.loads(raw.decode("utf-8-sig"))
    original = analysis[label]["classe"]
    if original not in EUROSAT_CLASSES or original == new_class:
        raise ValueError("La classe corrigée doit différer de la prédiction initiale.")
    entry = {
        "id": uuid4().hex,
        "horodatage_utc": datetime.now(timezone.utc).isoformat(),
        "site_id": site,
        "date_label": label,
        "date_image": analysis[f"date_{label}"],
        "classe_modele": original,
        "classe_corrigee": new_class,
        "auteur_declare": author.strip(),
        "motif": reason.strip(),
        "analyse_sha256": hashlib.sha256(raw).hexdigest(),
        "statut": "correction_declaree_non_arbitree",
    }
    with LOCK:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
