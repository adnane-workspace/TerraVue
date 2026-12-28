"""Prepare source-backed draft responses for independent review."""
import csv
from pathlib import Path

from src.rag.answer import answer

root = Path(__file__).resolve().parents[1]
questions = list(csv.DictReader((root / "data/rag_questions.csv").open(encoding="utf-8-sig")))
output = root / "data/rag_review.csv"
if output.exists():
    with output.open(encoding="utf-8-sig", newline="") as existing:
        current = list(csv.DictReader(existing))
    if any(row["reviewer_1_faithful"] or row["reviewer_2_faithful"] for row in current):
        raise RuntimeError("La grille contient des avis humains ; elle ne peut pas être régénérée.")
with output.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("id", "question", "answer", "sources", "reviewer_1_faithful", "reviewer_2_faithful", "notes"))
    count = 0
    for row in questions:
        result = answer(row["question"])
        if not result["passages"]:
            continue
        sources = " | ".join(
            f'{hit["document_id"]} p.{hit["page"]} {hit["source_url"]}'
            for hit in result["passages"][:1]
        )
        count += 1
        writer.writerow((f"R{count:02}", row["question"], result["answer"], sources, "", "", ""))
        if count == 20:
            break
if count < 20:
    raise RuntimeError(f"Seulement {count} questions ont un passage retrouvé ; 20 sont nécessaires.")
print(f"Préparé {count} brouillons de réponse dans {output}")
