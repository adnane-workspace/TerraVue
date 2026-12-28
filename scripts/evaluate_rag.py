"""Evaluate a human-annotated RAG question set against citation-ready retrieval."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.rag.search import search

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "rag_questions.csv"
REVIEW = ROOT / "data" / "rag_review.csv"


def prepare() -> None:
    if not BENCHMARK.exists():
        with BENCHMARK.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "question", "expected_document_id", "expected_page", "annotator"))
            for number in range(1, 41):
                writer.writerow((f"Q{number:02}", "", "", "", ""))
    if not REVIEW.exists():
        with REVIEW.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "question", "answer", "sources", "reviewer_1_faithful", "reviewer_2_faithful", "notes"))
            for number in range(1, 21):
                writer.writerow((f"R{number:02}", "", "", "", "", "", ""))


def evaluate(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 40 or len({r["id"] for r in rows}) != 40:
        raise ValueError("Le jeu doit contenir 40 questions distinctes.")
    for row in rows:
        if not all(row[k].strip() for k in ("question", "expected_document_id", "expected_page", "annotator")):
            raise ValueError(f'Annotation incomplète pour {row["id"]}.')
        pages = row["expected_page"].split("|")
        if not all(page.isdigit() and int(page) >= 1 for page in pages):
            raise ValueError(f'Page invalide pour {row["id"]}.')
    details = []
    for row in rows:
        hits = search(row["question"], top_k=5)
        pages = [int(page) for page in row["expected_page"].split("|")]
        expected = (row["expected_document_id"], pages[0] if len(pages) == 1 else pages)
        found = any(hit["document_id"] == row["expected_document_id"] and hit["page"] in pages for hit in hits)
        details.append({"id": row["id"], "hit": found, "expected": expected, "retrieved":
                        [(hit["document_id"], hit["page"]) for hit in hits]})
    return {"recall_at_5": sum(d["hit"] for d in details) / len(details), "questions": 40, "details": details}


def review(path: Path = REVIEW) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20:
        raise ValueError("La relecture exige 20 réponses.")
    for row in rows:
        if not row["answer"].strip() or not row["sources"].strip():
            raise ValueError(f'Réponse ou source manquante pour {row["id"]}.')
        if row["reviewer_1_faithful"] not in ("oui", "non") or row["reviewer_2_faithful"] not in ("oui", "non"):
            raise ValueError(f'Deux avis oui/non requis pour {row["id"]}.')
    both = sum(row["reviewer_1_faithful"] == row["reviewer_2_faithful"] == "oui" for row in rows)
    agreement = sum(row["reviewer_1_faithful"] == row["reviewer_2_faithful"] for row in rows)
    return {"both_faithful": both, "total": 20, "faithfulness_rate": both / 20,
            "reviewer_agreement": agreement / 20}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "evaluate", "review"))
    parser.add_argument("--questions", type=Path, default=BENCHMARK)
    parser.add_argument("--review-file", type=Path, default=REVIEW)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        print(BENCHMARK, REVIEW)
    elif args.action == "evaluate":
        print(json.dumps(evaluate(args.questions), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(review(args.review_file), ensure_ascii=False, indent=2))

