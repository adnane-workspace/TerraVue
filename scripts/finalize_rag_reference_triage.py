"""Apply the 24 human-reviewed misses without changing the original development set."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from src.rag.search import ROOT

TRIAGE = ROOT / "data" / "rag_reference_assistant_triage.csv"
QUESTIONS = ROOT / "data" / "rag_questions.csv"
OUTPUT = ROOT / "data" / "rag_questions_partially_reviewed.csv"


def finalize(
    triage_path: Path = TRIAGE,
    questions_path: Path = QUESTIONS,
    output: Path = OUTPUT,
) -> Path:
    with triage_path.open(encoding="utf-8-sig", newline="") as stream:
        triage = list(csv.DictReader(stream))
    with questions_path.open(encoding="utf-8-sig", newline="") as stream:
        questions = list(csv.DictReader(stream))
    with (ROOT / "data" / "inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = {row["id"]: row for row in csv.DictReader(stream)}
    if len(triage) != 24 or len({row["id"] for row in triage}) != 24:
        raise ValueError("La grille doit contenir 24 identifiants distincts.")
    if len(questions) != 40 or len({row["id"] for row in questions}) != 40:
        raise ValueError("Le jeu de développement doit contenir 40 questions distinctes.")

    verified = {}
    for row in triage:
        doc_id = row["human_verified_document_id"].strip()
        pages_text = row["human_verified_pages"].strip()
        reviewer = row["reviewer"].strip()
        if not doc_id or not pages_text or not reviewer:
            raise ValueError(f'Validation humaine manquante pour {row["id"]}.')
        if doc_id not in inventory:
            raise ValueError(f'Document inconnu pour {row["id"]}: {doc_id}')
        pages = pages_text.split("|")
        if not all(page.isdigit() and 1 <= int(page) <= int(inventory[doc_id]["page_count"])
                   for page in pages):
            raise ValueError(f'Page invalide pour {row["id"]}.')
        verified[row["id"]] = (doc_id, "|".join(str(int(page)) for page in pages), reviewer)

    if not set(verified).issubset({row["id"] for row in questions}):
        raise ValueError("La grille contient un identifiant absent du jeu de développement.")
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "id", "question", "expected_document_id", "expected_page", "annotator"
        ))
        writer.writeheader()
        for row in questions:
            if row["id"] in verified:
                row["expected_document_id"], row["expected_page"], row["annotator"] = verified[row["id"]]
            writer.writerow(row)
    os.replace(temporary, output)
    return output


if __name__ == "__main__":
    print(finalize())
