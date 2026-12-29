"""Conservative TerraVue request router with session memory and tool trace.

This is a deterministic first agent workflow. It does not replace the LLM,
fine-tuning, surface maps, or the 20-scenario evaluation in the project brief.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from src.rag.answer import answer as retrieve_answer


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results" / "bitemporal"
ZONE = re.compile(r"\bMA\d{3}\b", re.IGNORECASE)
DATE = re.compile(r"\b20\d{2}(?:-\d{2}-\d{2})?\b")
PRIVATE = ("voisin", "personne", "habitation", "surveill", "illégal", "infraction")


@dataclass
class Session:
    zone: str | None = None
    period: list[str] = field(default_factory=list)
    goal: str | None = None


def extract_request(message: str, prior: Session) -> dict:
    """Extract zone, period, theme and goal into a JSON-compatible object."""
    zone_match = ZONE.search(message)
    zone = zone_match.group().upper() if zone_match else prior.zone
    dates = DATE.findall(message)
    period = dates if dates else list(prior.period)
    lower = message.casefold()
    if any(term in lower for term in PRIVATE):
        goal = "protected_request"
    elif any(term in lower for term in ("défin", "qu'est-ce", "que signifie", "méthode", "règle")) and not zone_match:
        goal = "documentation"
    elif any(term in lower for term in ("chang", "évol", "diminu", "augment", "entre deux dates")):
        goal = "change"
    elif any(term in lower for term in ("surface", "répartition")):
        goal = "surface"
    elif dates and prior.goal:
        goal = prior.goal
    else:
        goal = "classification"
    theme = "occupation_du_sol"
    if "forêt" in lower or "forest" in lower:
        theme = "forêt"
    elif "urban" in lower or "bâti" in lower:
        theme = "urbanisation"
    return {"zone": zone, "periode": period, "theme": theme, "objectif": goal}


class TerraVueAgent:
    """Route a request through at most six logged tool calls."""

    def __init__(self, pilot: Path = PILOT):
        self.pilot = pilot
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()

    def delete_session(self, session_id: str) -> bool:
        with self.lock:
            return self.sessions.pop(session_id, None) is not None

    def handle(self, message: str, session_id: str = "default") -> dict:
        if not message.strip() or len(message) > 500:
            raise ValueError("Saisissez une demande de 1 à 500 caractères.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
            raise ValueError("Identifiant de session invalide.")
        with self.lock:
            prior = self.sessions.get(session_id, Session())
        trace: list[dict] = []

        def log(tool: str, status: str) -> None:
            if len(trace) >= 6:
                raise RuntimeError("Limite de six appels d'outils atteinte.")
            trace.append({"outil": tool, "statut": status})

        request = extract_request(message, prior)
        log("extraire_demande", "ok")
        if request["objectif"] == "protected_request":
            return {"extraction": request, "reponse":
                    "Je ne peux pas conclure à une infraction ni surveiller une personne ou une habitation. Consultez un urbaniste ou la procédure compétente.",
                    "journal": trace, "a_verifier": True}

        if request["objectif"] == "documentation":
            try:
                result = retrieve_answer(message)
                status = "passages" if result["passages"] else "absent"
            except (OSError, ValueError):
                result = {"answer": "Recherche documentaire indisponible. Réessayez après avoir reconstruit l'index.",
                          "passages": []}
                status = "panne"
            log("recherche_documentaire", status)
            return {"extraction": request, "reponse": result["answer"],
                    "sources": [{key: hit[key] for key in
                                 ("document_id", "title", "organization", "publication_date", "page", "source_url")}
                                for hit in result["passages"][:3]],
                    "journal": trace, "a_verifier": bool(result["passages"])}

        if request["zone"] is None:
            return {"extraction": request, "question":
                    "Quelle zone souhaitez-vous analyser ? Indiquez un identifiant du pilote, par exemple MA003.",
                    "journal": trace, "a_verifier": True}
        if request["objectif"] in {"change", "surface"} and len(request["periode"]) < 2:
            with self.lock:
                self.sessions[session_id] = Session(request["zone"], request["periode"], request["objectif"])
            return {"extraction": request, "question":
                    "Quelles sont les deux dates ou années à comparer pour cette zone ?",
                    "journal": trace, "a_verifier": True}
        if request["objectif"] == "classification" and not request["periode"]:
            with self.lock:
                self.sessions[session_id] = Session(request["zone"], [], "classification")
            return {"extraction": request, "question":
                    "Pour quelle date ou année souhaitez-vous classer cette zone ?",
                    "journal": trace, "a_verifier": True}

        with self.lock:
            self.sessions[session_id] = Session(request["zone"], request["periode"], request["objectif"])
        path = self.pilot / request["zone"] / "analysis.json"
        log("charger_zone", "disponible" if path.is_file() else "absente")
        if not path.is_file():
            return {"extraction": request, "reponse":
                    "La seconde image ou l'analyse de cette zone manque. Aucun changement ni surface n'est affirmé.",
                    "journal": trace, "a_verifier": True}

        analysis = json.loads(path.read_text(encoding="utf-8-sig"))
        available_years = {analysis["date_t1"][:4], analysis["date_t2"][:4]}
        if request["periode"] and not all(day[:4] in available_years for day in request["periode"]):
            return {"extraction": request, "reponse":
                    f"Les dates demandées ne correspondent pas aux acquisitions disponibles ({analysis['date_t1']} et {analysis['date_t2']}). Aucun changement n'est affirmé.",
                    "journal": trace, "a_verifier": True}

        first, second = analysis["t1"], analysis["t2"]
        log("classifier_tuiles", "résultats_resnet18")
        if request["objectif"] in {"change", "surface"}:
            log("estimer_surfaces", "indisponible_pilote_tuile_unique")
        if request["objectif"] in {"change", "surface"}:
            log("comparer_dates", "transition_candidate" if analysis["class_transition_candidate"]
                else "classes_identiques")
        if request["objectif"] == "classification":
            index = 0 if request["periode"][0][:4] == analysis["date_t1"][:4] else 1
            day = analysis["date_t1"] if index == 0 else analysis["date_t2"]
            chosen = first if index == 0 else second
            parts = [f"{request['zone']} le {day} : classe prédite {chosen['classe']} "
                     f"({chosen['confiance']:.1%})."]
            parts.append("F4 signale cette image à vérifier." if chosen["a_verifier"]
                         else "La prédiction doit être contrôlée.")
        else:
            parts = [f"{request['zone']} : {analysis['date_t1']} - {first['classe']} "
                     f"({first['confiance']:.1%}) ; {analysis['date_t2']} - "
                     f"{second['classe']} ({second['confiance']:.1%})."]
            if analysis["class_transition_candidate"]:
                parts.append("Une transition de classes est proposée, à vérifier visuellement et sur le terrain.")
            else:
                parts.append("La classe prédite est identique ; cela ne prouve pas l'absence de changement réel.")
            parts.append("F4 signale ces images à vérifier." if first["a_verifier"] or second["a_verifier"]
                         else "Les images doivent néanmoins être contrôlées.")
            parts.append("Cette tuile isolée ne permet pas d'estimer une répartition de surfaces avec incertitude.")
        if request["objectif"] in {"change", "surface"}:
            try:
                method = retrieve_answer("Comment évaluer les changements d'occupation du sol ?")
                status = "passages" if method["passages"] else "absent"
            except (OSError, ValueError):
                method = {"answer": "", "passages": []}
                status = "panne"
                parts.append("La recherche documentaire est indisponible ; aucune méthode sourcée n'est ajoutée.")
            log("rechercher_methode", status)
            if method["passages"]:
                parts.append(method["answer"])
        return {"extraction": request, "reponse": " ".join(parts), "journal": trace,
                "a_verifier": True, "sources": [{key: hit[key] for key in
                    ("document_id", "title", "organization", "publication_date", "page", "source_url")}
                    for hit in (method["passages"][:3] if request["objectif"] in {"change", "surface"} else [])]}
