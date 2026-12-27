"""Local, citation-ready retrieval over TerraVue's documented PDF corpus."""
from __future__ import annotations

import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "processed" / "rag_passages.jsonl"
TOKEN = re.compile(r"\w+", re.UNICODE)


def chunks(text: str, limit: int = 900) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    words = cleaned.split()
    result = []
    start = 0
    while start < len(words):
        end = min(len(words), start + 140)
        passage = " ".join(words[start:end])
        if len(passage) > limit:
            end = max(start + 1, start + int((end-start) * limit / len(passage)))
            passage = " ".join(words[start:end])
        if len(TOKEN.findall(passage)) >= 25:
            result.append(passage)
        if end == len(words):
            break
        start = max(start + 1, end - 25)
    return result


def build_index(inventory: Path = ROOT / "data" / "inventory.csv", output: Path = INDEX) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    documents = 0
    skipped = []
    with inventory.open(encoding="utf-8-sig", newline="") as source, output.open("w", encoding="utf-8") as target:
        for item in csv.DictReader(source):
            path = ROOT / item["file_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            doc_count = 0
            with pymupdf.open(path) as document:
                for number, page in enumerate(document, 1):
                    for passage in chunks(page.get_text("text")):
                        entry = {
                            "document_id": item["id"],
                            "title": item["title"],
                            "organization": item["organization"],
                            "publication_date": item["publication_date"],
                            "source_url": item["source_url"],
                            "page": number,
                            "text": passage,
                        }
                        target.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        count += 1
                        doc_count += 1
            if doc_count:
                documents += 1
            else:
                skipped.append(item["id"])
    return {"documents_indexed": documents, "passages": count, "documents_without_text": skipped}



@lru_cache(maxsize=2)
def load_index(path: str, modified: int):
    with Path(path).open(encoding="utf-8") as source:
        passages = [json.loads(line) for line in source]
    if not passages:
        return [], None, None
    vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2),
                                 min_df=2, max_df=0.9, max_features=100000)
    matrix = vectorizer.fit_transform([item["text"] for item in passages])
    return passages, vectorizer, matrix
def search(question: str, index: Path = INDEX, top_k: int = 5, min_score: float = 0.10) -> list[dict]:
    if not question.strip():
        raise ValueError("La question est vide.")
    passages, vectorizer, matrix = load_index(str(index.resolve()), index.stat().st_mtime_ns)
    if not passages:
        return []
    translations = {
        "résolution spatiale": "spatial resolution",
        "bandes": "bands",
        "nuages": "clouds",
        "occupation du sol": "land cover",
        "classification": "classification",
        "surface": "area",
    }
    expanded = question.lower()
    for french, english in translations.items():
        if french in expanded:
            expanded += " " + english
    query = vectorizer.transform([expanded])
    scores = linear_kernel(query, matrix).ravel()
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected = []
    seen = set()
    for i in ranked:
        if scores[i] < min_score or len(selected) >= top_k:
            break
        item = passages[i]
        key = (item["document_id"], item["page"])
        if key in seen:
            continue
        selected.append({**item, "score": float(scores[i])})
        seen.add(key)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("build")
    query = sub.add_parser("search")
    query.add_argument("question")
    args = parser.parse_args()
    if args.action == "build":
        print(json.dumps(build_index(), ensure_ascii=False))
    else:
        hits = search(args.question)
        if not hits:
            print("Information non trouvée dans le corpus.")
        else:
            for hit in hits:
                print(f'{hit["title"]} | {hit["organization"]} | {hit["publication_date"]} | p. {hit["page"]}')
                print(hit["text"])
                print(hit["source_url"])
                print()


if __name__ == "__main__":
    main()



