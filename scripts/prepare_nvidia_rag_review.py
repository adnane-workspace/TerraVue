"""Generate 20 NVIDIA RAG drafts from openly licensed sources for human review."""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from src.rag.llm import NOT_FOUND, ModelUnavailable, generate_answer
from src.rag.search import ROOT, search

QUESTIONS = ROOT / "data" / "rag_review.csv"
OUTPUT = ROOT / "data" / "rag_nvidia_review.csv"
FIELDNAMES = (
    "id", "question", "answer", "sources", "mode", "latency_seconds",
    "reviewer_1_faithful", "reviewer_2_faithful", "notes",
)


def open_sources_only(hits: list[dict], inventory: dict[str, dict]) -> None:
    if not hits:
        return
    accepted = ("Open Access", "Open Documentation", "CC BY 4.0")
    for hit in hits:
        license_name = inventory[hit["document_id"]]["license"]
        if not any(term in license_name for term in accepted):
            raise ValueError(f'Source sans droit de transmission confirmé : {hit["document_id"]}')


def prepare(limit: int = 20) -> tuple[int, int]:
    with QUESTIONS.open(encoding="utf-8-sig", newline="") as stream:
        questions = list(csv.DictReader(stream))
    if len(questions) != 20:
        raise ValueError("La grille de relecture doit contenir 20 questions.")
    with (ROOT / "data" / "inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = {row["id"]: row for row in csv.DictReader(stream)}

    completed = set()
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
        if any(row.get("reviewer_1_faithful") or row.get("reviewer_2_faithful") for row in existing):
            raise RuntimeError("La grille contient une relecture humaine ; ne pas la régénérer.")
        repaired = False
        for row in existing:
            if row["answer"] == NOT_FOUND and not row["sources"]:
                hits = search(row["question"], top_k=3)
                open_sources_only(hits, inventory)
                row["sources"] = " | ".join(
                    f'{hit["document_id"]} p.{hit["page"]} {hit["source_url"]}'
                    for hit in hits
                )
                repaired = True
        if repaired:
            temporary = OUTPUT.with_suffix(".csv.tmp")
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(existing)
            os.replace(temporary, OUTPUT)
        completed = {row["id"] for row in existing if row["answer"].strip()}

    new_count = 0
    with OUTPUT.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        if not OUTPUT.stat().st_size:
            writer.writeheader()
        for row in questions:
            if row["id"] in completed:
                continue
            if new_count >= limit:
                break
            hits = search(row["question"], top_k=3)
            open_sources_only(hits, inventory)
            start = time.perf_counter()
            try:
                result = generate_answer(row["question"], passages=hits)
            except ModelUnavailable as exc:
                print(f'{row["id"]}: {exc}', flush=True)
                continue
            source_text = " | ".join(
                f'{source["document_id"]} p.{source["page"]} {source["source_url"]}'
                for source in result["sources"]
            )
            writer.writerow({
                "id": row["id"], "question": row["question"], "answer": result["answer"],
                "sources": source_text, "mode": result["mode"],
                "latency_seconds": f"{time.perf_counter() - start:.2f}",
                "reviewer_1_faithful": "", "reviewer_2_faithful": "", "notes": "",
            })
            stream.flush()
            completed.add(row["id"])
            new_count += 1
            print(f'{row["id"]}: {result["mode"]} ({new_count} nouveaux)', flush=True)
    return new_count, len(completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    added, total = prepare(args.limit)
    print(f"Préparé {added} nouvelles réponses, {total}/20 au total dans {OUTPUT}")
