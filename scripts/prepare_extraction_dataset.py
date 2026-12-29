"""Prepare synthetic F5 extraction examples without fabricating the manual test set.

The project brief requires 300 training, 50 validation, and 50 hand-written,
hand-annotated test requests. This script creates only the first two splits.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "nlp" / "extraction"
GOALS = ("classification", "surface", "change", "documentation")
THEMES = ("urbanisation", "agriculture", "forêt", "eau", "occupation_du_sol")
THEME_LABELS = {"urbanisation": "l'urbanisation", "agriculture": "l'agriculture",
                "forêt": "la forêt", "eau": "l'eau",
                "occupation_du_sol": "l'occupation du sol"}
YEARS = ("2019", "2020", "2021", "2022", "2023", "2024", "2025")
MISSING_VERBS = {
    "classification": "identifier la classe d'occupation du sol",
    "surface": "estimer les surfaces",
    "change": "analyser les changements",
    "documentation": "rechercher une méthode documentée",
}

# The validation wording and zone IDs are disjoint from training.
TEMPLATES = {
    "train": {
        "classification": (
            "Classe l'occupation du sol de {zone} en {y1} pour {theme}.",
            "Dans {zone}, identifie la classe liée à {theme} pour {y1}.",
            "Je veux classifier une tuile de {zone} en {y1} concernant {theme}.",
        ),
        "surface": (
            "Estime la surface liée à {theme} dans {zone} en {y1}.",
            "Quelle superficie de {theme} trouve-t-on à {zone} en {y1} ?",
            "Pour {zone} en {y1}, calcule les surfaces de {theme}.",
        ),
        "change": (
            "Analyse le changement de {theme} dans {zone} entre {y1} et {y2}.",
            "Quelle est l'évolution de {theme} à {zone} de {y1} à {y2} ?",
            "Compare {zone} en {y1} et {y2} pour les changements de {theme}.",
        ),
        "documentation": (
            "Quelle méthode documentée concerne {theme} pour {zone} en {y1} ?",
            "Recherche une règle sur {theme} applicable à {zone} en {y1}.",
            "Trouve des sources expliquant {theme} à {zone} pour {y1}.",
        ),
    },
    "validation": {
        "classification": (
            "Peux-tu reconnaître l'occupation associée à {theme} au secteur {zone}, année {y1} ?",
            "À la date {y1}, donne la catégorie de {theme} observée dans {zone}.",
        ),
        "surface": (
            "Pour le territoire {zone}, chiffre en {y1} l'étendue de {theme}.",
            "Je cherche la répartition en superficie de {theme} sur {zone} pour {y1}.",
        ),
        "change": (
            "Sur {zone}, quelle différence concernant {theme} apparaît de {y1} jusqu'à {y2} ?",
            "Entre les millésimes {y1} et {y2}, décris l'évolution de {theme} à {zone}.",
        ),
        "documentation": (
            "Pour {zone} et {y1}, cite une procédure publiée relative à {theme}.",
            "Qu'indiquent les guides sur {theme} au secteur {zone} pour {y1} ?",
        ),
    },
}


def make_split(split: str, count: int, seed: int) -> list[dict]:
    """Create balanced synthetic requests with stable IDs and structured targets."""
    if split not in TEMPLATES or count < len(GOALS):
        raise ValueError("Split ou taille invalide.")
    rng = random.Random(seed)
    zones = range(101, 131) if split == "train" else range(131, 141)
    cases: list[dict] = []
    seen: set[str] = set()
    for goal_index, goal in enumerate(GOALS):
        quota = count // len(GOALS) + (goal_index < count % len(GOALS))
        for position in range(quota):
            # Keep absent fields in both splits so the extractor can learn null/[]
            # and later ask a targeted follow-up instead of guessing.
            period_gap = 11 if split == "validation" else 19
            omission = ("zone" if position % 17 == 0 else
                        "periode" if position % period_gap == 0 else "none")
            for _ in range(1000):
                zone = None if omission == "zone" else f"MA{rng.choice(list(zones)):03d}"
                theme = rng.choice(THEMES)
                theme_label = THEME_LABELS[theme]
                y1, y2 = sorted(rng.sample(YEARS, 2))
                period = [] if omission == "periode" else [y1, y2] if goal == "change" else [y1]
                verb = MISSING_VERBS[goal]
                if omission == "zone":
                    years = f"entre {y1} et {y2}" if goal == "change" else f"en {y1}"
                    text = (f"Je souhaite {verb} sur {theme_label} {years}." if split == "train"
                            else f"Merci de {verb} au sujet de {theme_label} {years}.")
                elif omission == "periode":
                    text = (f"Je souhaite {verb} sur {theme_label} à {zone}." if split == "train"
                            else f"Peux-tu {verb} au sujet de {theme_label} dans {zone} ?")
                else:
                    template = rng.choice(TEMPLATES[split][goal])
                    text = template.format(zone=zone, theme=theme_label, y1=y1, y2=y2)
                if text not in seen:
                    break
            else:
                raise RuntimeError("Impossible de générer une demande unique.")
            seen.add(text)
            target = {"zone": zone, "periode": period, "theme": theme, "objectif": goal}
            cases.append({"id": f"{split}_{len(cases) + 1:03d}", "texte": text,
                          "cible": target})
    rng.shuffle(cases)
    return cases


def validate(train: list[dict], validation: list[dict]) -> None:
    if len(train) != 300 or len(validation) != 50:
        raise ValueError("Le cahier demande 300/50 exemples synthétiques.")
    if {item["texte"] for item in train} & {item["texte"] for item in validation}:
        raise ValueError("Fuite de texte entre entraînement et validation.")
    for split in (train, validation):
        if len({item["texte"] for item in split}) != len(split):
            raise ValueError("Doublon dans un split.")
        counts = Counter(item["cible"]["objectif"] for item in split)
        if max(counts.values()) - min(counts.values()) > 1 or set(counts) != set(GOALS):
            raise ValueError("Objectifs déséquilibrés.")
        for item in split:
            target = item["cible"]
            if set(target) != {"zone", "periode", "theme", "objectif"}:
                raise ValueError("Schéma F5 invalide.")
            if target["zone"] is not None and not target["zone"].startswith("MA"):
                raise ValueError("Zone invalide.")
            if not isinstance(target["periode"], list) or target["theme"] not in THEMES:
                raise ValueError("Période ou thème invalide.")


def write_jsonl(path: Path, cases: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in cases:
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    train = make_split("train", 300, seed=1201)
    validation = make_split("validation", 50, seed=1202)
    validate(train, validation)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "train.jsonl", train)
    write_jsonl(OUTPUT / "validation.jsonl", validation)
    test_path = OUTPUT / "test_manuel_modele.csv"
    if not test_path.exists():
        with test_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "texte_redige_par_membre", "zone", "periode_json",
                             "theme", "objectif", "auteur", "relecteur"))
            writer.writerows((f"test_{number:03d}", "", "", "", "", "", "", "")
                             for number in range(1, 51))
    print(f"F5 : {len(train)} entraînement, {len(validation)} validation ; "
          f"50 lignes de test réservées à la rédaction humaine dans {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
