"""Measure the current rule-based extractor on synthetic F5 validation data.

This is a development diagnostic, not the hand-written 50-message test or a
few-shot versus LoRA comparison required by the final project brief.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.agent.core import Session, extract_request


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "nlp" / "extraction" / "validation.jsonl"
OUTPUT = ROOT / "results" / "nlp" / "extraction_baseline_validation.json"
FIELDS = ("zone", "periode", "theme", "objectif")


def evaluate(path: Path = INPUT) -> dict:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if len(cases) != 50:
        raise ValueError("La validation F5 doit contenir exactement 50 demandes.")
    correct = Counter()
    exact = 0
    failures = []
    for case in cases:
        actual = extract_request(case["texte"], Session())
        expected = case["cible"]
        for field in FIELDS:
            correct[field] += actual.get(field) == expected[field]
        if actual == expected:
            exact += 1
        else:
            failures.append({"id": case["id"], "texte": case["texte"],
                             "attendu": expected, "obtenu": actual})
    return {"jeu": str(path.relative_to(ROOT)).replace("\\", "/"),
            "nature": "validation synthétique de développement",
            "total": len(cases), "json_valide": len(cases),
            "correspondance_exacte": exact,
            "champs_corrects": dict(correct), "erreurs": failures}


def main() -> int:
    result = evaluate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Extraction actuelle : {result['correspondance_exacte']}/{result['total']} "
          "extractions exactes sur la validation synthétique.")
    print("Champs : " + ", ".join(f"{name}={value}/50"
                                 for name, value in result["champs_corrects"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
