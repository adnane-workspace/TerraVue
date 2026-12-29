"""Conservative TerraVue agent with optional local LoRA extraction and trace."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Callable

from src.nlp.lora_extractor import ExtractionUnavailable, parse_extraction
from src.rag.answer import answer as retrieve_answer


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results" / "bitemporal"
ZONE = re.compile(r"\bMA\d{3}\b", re.IGNORECASE)
DATE = re.compile(r"\b20\d{2}(?:-\d{2}-\d{2})?\b")
PRIVATE = ("voisin", "personne", "habitation", "surveill", "illégal", "infraction")
INTENT_CUES = ("défin", "qu'est", "méthode", "règle", "chang", "évol", "surface",
               "répartition", "class", "occup", "compare", "calcul", "superficie")


@dataclass
class Session:
    zone: str | None = None
    period: list[str] = field(default_factory=list)
    goal: str | None = None
    theme: str = "occupation_du_sol"


def extract_request(message: str, prior: Session) -> dict:
    """Extract zone, period, theme and goal into a JSON-compatible object."""
    zone_match = ZONE.search(message)
    zone = zone_match.group().upper() if zone_match else prior.zone
    dates = DATE.findall(message)
    period = dates if dates else list(prior.period)
    lower = message.casefold()
    if any(term in lower for term in PRIVATE):
        goal = "protected_request"
    elif any(term in lower for term in ("défin", "qu'est-ce", "que signifie", "méthode", "règle")):
        goal = "documentation"
    elif any(term in lower for term in ("chang", "évol", "diminu", "augment", "entre deux dates")):
        goal = "change"
    elif any(term in lower for term in ("surface", "répartition")):
        goal = "surface"
    elif dates and prior.goal:
        goal = prior.goal
    else:
        goal = "classification"
    theme = prior.theme
    if "forêt" in lower or "forest" in lower:
        theme = "forêt"
    elif "urban" in lower or "bâti" in lower:
        theme = "urbanisation"
    return {"zone": zone, "periode": period, "theme": theme, "objectif": goal}


class TerraVueAgent:
    """Route a request through at most six logged tool calls."""

    def __init__(self, pilot: Path = PILOT, extractor: Callable[[str], dict] | None = None):
        self.pilot = pilot
        self.extractor = extractor
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()

    def _extract(self, message: str, prior: Session) -> tuple[dict, str]:
        fallback = extract_request(message, prior)
        if fallback["objectif"] == "protected_request":
            return fallback, "protection"
        if self.extractor is None:
            return fallback, "règles"
        try:
            proposed = parse_extraction(json.dumps(self.extractor(message), ensure_ascii=False))
        except (ExtractionUnavailable, ImportError, OSError, RuntimeError, ValueError, TypeError):
            return fallback, "repli_règles"
        lower = message.casefold()
        explicit_zone = ZONE.search(message)
        explicit_dates = DATE.findall(message)
        zone = explicit_zone.group().upper() if explicit_zone else prior.zone
        period = explicit_dates if explicit_dates else list(prior.period)
        goal = proposed["objectif"]
        if prior.goal and not any(cue in lower for cue in INTENT_CUES):
            goal = prior.goal
        # Explicit requests take precedence over a plausible but wrong LoRA intent.
        if any(term in lower for term in ("défin", "qu'est-ce", "que signifie", "méthode", "règle")):
            goal = "documentation"
        elif "reconna" in lower and "occup" in lower:
            goal = "classification"
        theme = proposed["theme"]
        if prior.theme != "occupation_du_sol" and not any(
            term in lower for term in ("forêt", "forest", "urban", "bâti", "agri",
                                  "culture", "eau", "hydro", "sol")
        ):
            theme = prior.theme
        return {"zone": zone, "periode": period, "theme": theme, "objectif": goal}, "lora"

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

        request, extraction_mode = self._extract(message, prior)
        log("extraire_demande", extraction_mode)

        def finish(payload: dict) -> dict:
            payload["extraction_mode"] = extraction_mode
            return payload

        if request["objectif"] == "protected_request":
            return finish({"extraction": request, "reponse":
                    "Je ne peux pas conclure à une infraction ni surveiller une personne ou une habitation. Consultez un urbaniste ou la procédure compétente.",
                    "journal": trace, "a_verifier": True})

        if request["objectif"] == "documentation":
            try:
                result = retrieve_answer(message)
                status = "passages" if result["passages"] else "absent"
            except (OSError, ValueError):
                result = {"answer": "Recherche documentaire indisponible. Réessayez après avoir reconstruit l'index.",
                          "passages": []}
                status = "panne"
            log("recherche_documentaire", status)
            return finish({"extraction": request, "reponse": result["answer"],
                    "sources": [{key: hit[key] for key in
                                 ("document_id", "title", "organization", "publication_date", "page", "source_url")}
                                for hit in result["passages"][:3]],
                    "journal": trace, "a_verifier": bool(result["passages"])})

        if request["zone"] is None:
            with self.lock:
                self.sessions[session_id] = Session(None, request["periode"], request["objectif"], request["theme"])
            return finish({"extraction": request, "question":
                    "Quelle zone souhaitez-vous analyser ? Indiquez un identifiant du pilote, par exemple MA003.",
                    "journal": trace, "a_verifier": True})
        if request["objectif"] in {"change", "surface"} and len(request["periode"]) < 2:
            with self.lock:
                self.sessions[session_id] = Session(request["zone"], request["periode"], request["objectif"], request["theme"])
            return finish({"extraction": request, "question":
                    "Quelles sont les deux dates ou années à comparer pour cette zone ?",
                    "journal": trace, "a_verifier": True})
        if request["objectif"] == "classification" and not request["periode"]:
            with self.lock:
                self.sessions[session_id] = Session(request["zone"], [], "classification", request["theme"])
            return finish({"extraction": request, "question":
                    "Pour quelle date ou année souhaitez-vous classer cette zone ?",
                    "journal": trace, "a_verifier": True})

        with self.lock:
            self.sessions[session_id] = Session(request["zone"], request["periode"], request["objectif"], request["theme"])
        path = self.pilot / request["zone"] / "analysis.json"
        log("charger_zone", "disponible" if path.is_file() else "absente")
        if not path.is_file():
            return finish({"extraction": request, "reponse":
                    "La seconde image ou l'analyse de cette zone manque. Aucun changement ni surface n'est affirmé.",
                    "journal": trace, "a_verifier": True})

        try:
            analysis = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            analysis = {}
        if not (all(isinstance(analysis.get(key), str) for key in ("date_t1", "date_t2"))
                and all(isinstance(analysis.get(key), dict) for key in ("t1", "t2"))):
            return finish({"extraction": request, "reponse":
                    "La seconde image ou l'analyse de cette zone manque. Aucun changement ni surface n'est affirmé.",
                    "journal": trace, "a_verifier": True})
        available_dates = [analysis["date_t1"], analysis["date_t2"]]

        def matches(requested: str, actual: str) -> bool:
            return requested == actual if len(requested) == 10 else requested == actual[:4]

        period = request["periode"]
        if request["objectif"] in {"change", "surface"}:
            period_matches = (len(period) == 2 and
                              (matches(period[0], available_dates[0]) and matches(period[1], available_dates[1]) or
                               matches(period[0], available_dates[1]) and matches(period[1], available_dates[0])))
        else:
            period_matches = all(any(matches(day, actual) for actual in available_dates) for day in period)
        if period and not period_matches:
            return finish({"extraction": request, "reponse":
                    f"Les dates demandées ne correspondent pas aux acquisitions disponibles ({analysis['date_t1']} et {analysis['date_t2']}). Aucun changement n'est affirmé.",
                    "journal": trace, "a_verifier": True})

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
                parts.append("Des passages documentaires sont proposés en sources ; vérifiez leur pertinence avant de les utiliser.")
        return finish({"extraction": request, "reponse": " ".join(parts), "journal": trace,
                "a_verifier": True, "sources": [{key: hit[key] for key in
                    ("document_id", "title", "organization", "publication_date", "page", "source_url")}
                    for hit in (method["passages"][:3] if request["objectif"] in {"change", "surface"} else [])]})
