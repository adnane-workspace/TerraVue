"""Prepare side-by-side PDF evidence for missed development references.

This is an assistant-prepared review aid. It never fills human verification fields.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pymupdf

from scripts.evaluate_rag import evaluate
from src.rag.search import ROOT, expand_question, search


def relevant_excerpt(text: str, question: str, width: int = 420) -> str:
    clean = " ".join(text.split())
    terms = {word.lower() for word in re.findall(r"\w+", expand_question(question)) if len(word) > 3}
    if len(clean) <= width:
        return clean
    windows = (clean[start:start + width] for start in range(0, len(clean), width // 2))
    return max(windows, key=lambda part: len(terms.intersection(re.findall(r"\w+", part.lower()))))


def prepare() -> Path:
    inventory_path = ROOT / "data" / "inventory.csv"
    with inventory_path.open(encoding="utf-8-sig", newline="") as stream:
        inventory = {row["id"]: row for row in csv.DictReader(stream)}
    questions_path = ROOT / "data" / "rag_questions.csv"
    with questions_path.open(encoding="utf-8-sig", newline="") as stream:
        questions = {row["id"]: row for row in csv.DictReader(stream)}
    missed = [row for row in evaluate(questions_path)["details"] if not row["hit"]]
    output = ROOT / "data" / "rag_reference_review.csv"
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as stream:
            prior = list(csv.DictReader(stream))
        if any(row.get("human_verified_document_id") or row.get("human_verified_page")
               or row.get("review_notes") for row in prior):
            raise RuntimeError("La grille contient une relecture humaine et ne peut pas être remplacée.")

    pdfs: dict[str, pymupdf.Document] = {}

    def page_excerpt(document_id: str, page_number: int, question: str) -> str:
        if document_id not in pdfs:
            pdfs[document_id] = pymupdf.open(ROOT / inventory[document_id]["file_path"])
        return relevant_excerpt(pdfs[document_id][page_number - 1].get_text(), question)

    try:
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "id", "question", "expected_document_id", "expected_page", "expected_excerpt",
                "candidate_document_id", "candidate_page", "candidate_excerpt",
                "human_verified_document_id", "human_verified_page", "review_notes",
            ))
            for detail in missed:
                question = questions[detail["id"]]
                expected_id = question["expected_document_id"]
                expected_page = int(question["expected_page"])
                candidate = search(question["question"], top_k=1)
                candidate_id = candidate[0]["document_id"] if candidate else ""
                candidate_page = candidate[0]["page"] if candidate else ""
                writer.writerow((
                    detail["id"], question["question"], expected_id, expected_page,
                    page_excerpt(expected_id, expected_page, question["question"]),
                    candidate_id, candidate_page,
                    page_excerpt(candidate_id, candidate_page, question["question"]) if candidate else "",
                    "", "", "",
                ))
    finally:
        for document in pdfs.values():
            document.close()
    return output


if __name__ == "__main__":
    print(prepare())
