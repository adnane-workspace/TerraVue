"""Local, citation-ready retrieval over TerraVue's documented PDF corpus."""
from __future__ import annotations

import argparse
import csv
import json
import re
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import pymupdf
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "processed" / "rag_passages.jsonl"
TOKEN = re.compile(r"\w+", re.UNICODE)
TRANSLATIONS = {
    "résolution spatiale": "spatial resolution",
    "bandes": "spectral bands",
    "nuages": "clouds",
    "ombres": "shadows",
    "occupation du sol": "land cover",
    "surface": "area",
    "estimation": "estimation",
    "échantillon": "sample",
    "stratifié": "stratified",
    "données de référence": "reference data",
    "matrice de confusion": "confusion matrix error matrix",
    "incertitude": "uncertainty confidence interval",
    "revisite": "revisit",
    "vapeur d'eau": "water vapour",
    "aérosols": "aerosol optical thickness",
    "correction atmosphérique": "atmospheric correction",
    "classification de scène": "scene classification",
    "cartographiés": "mapping",
    "changements": "changes",
    "unité cartographique minimale": "minimum mapping unit",
    "classes": "classes",
    "capteurs": "sensors",
    "forêt": "forest",
    "déforestation": "deforestation",
    "boisement": "afforestation",
    "plantées": "planted",
    "carbone": "carbon",
}
QUESTION_STOPWORDS = {
    "quel", "quelle", "quelles", "quels", "comment", "combien", "pourquoi", "quoi",
    "est", "sont", "dans", "avec", "pour", "par", "une", "des", "les", "leur",
    "leurs", "son", "ses", "que", "qui", "aux", "sur", "selon", "entre", "dont",
    "plus", "cette", "ces", "elle", "ils", "elles", "être", "avoir", "fait",
    "faites", "fait-il", "t-il", "de", "du", "la", "le", "un", "en", "à", "d",
    "l", "se", "il", "il", "et", "ou", "au", "été",
}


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


def build_index(
    inventory: Path = ROOT / "data" / "inventory.csv",
    output: Path = INDEX,
    ocr: bool = False,
) -> dict:
    engines = None
    if ocr:
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as exc:
            raise RuntimeError("Installer rapidocr[rtl] et onnxruntime pour l'OCR.") from exc
        engines = {
            "ar": RapidOCR(params={"Rec.lang_type": LangRec.ARABIC,
                                   "Rec.ocr_version": OCRVersion.PPOCRV5,
                                   "Rec.model_type": ModelType.MOBILE}),
            "fr": RapidOCR(params={"Rec.lang_type": LangRec.LATIN,
                                   "Rec.ocr_version": OCRVersion.PPOCRV4,
                                   "Rec.model_type": ModelType.MOBILE}),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    documents = 0
    skipped = []
    temporary = output.with_suffix(output.suffix + ".tmp")
    with inventory.open(encoding="utf-8-sig", newline="") as source, temporary.open("w", encoding="utf-8") as target:
        for item in csv.DictReader(source):
            path = ROOT / item["file_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            doc_count = 0
            with pymupdf.open(path) as document:
                for number, page in enumerate(document, 1):
                    page_text = page.get_text("text")
                    if engines and item["status"] == "needs_ocr" and len(page_text.strip()) < 20:
                        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), alpha=False)
                        pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                            pixmap.height, pixmap.width, 3
                        )
                        recognized = engines[item["language"]](pixels)
                        page_text = " ".join(recognized.txts or [])
                    for passage in chunks(page_text):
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
    os.replace(temporary, output)
    load_index.cache_clear()
    return {"documents_indexed": documents, "passages": count, "documents_without_text": skipped}



@lru_cache(maxsize=2)
def load_index(path: str, modified: int):
    with Path(path).open(encoding="utf-8") as source:
        passages = [json.loads(line) for line in source]
    if not passages:
        return [], None, None, None, None, None, None
    vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2),
                                 min_df=2, max_df=0.9, max_features=100000, sublinear_tf=True)
    matrix = vectorizer.fit_transform([item["text"] for item in passages])
    title_vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2))
    titles = [item["title"] for item in passages]
    title_matrix = title_vectorizer.fit_transform(titles)
    # Character n-grams tolerate accents, inflections and OCR spelling noise.
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode",
        min_df=2, max_features=60000, sublinear_tf=True,
    )
    char_matrix = char_vectorizer.fit_transform([item["text"] for item in passages])
    return passages, vectorizer, matrix, title_vectorizer, title_matrix, char_vectorizer, char_matrix


def expand_question(question: str) -> str:
    original = question.lower()
    terms = [word for word in TOKEN.findall(original) if word not in QUESTION_STOPWORDS]
    for french, english in TRANSLATIONS.items():
        if french in original:
            terms.extend(TOKEN.findall(english))
    if "mètres" in original or "mètre" in original:
        terms.extend(("metre", "resolution"))
    return " ".join(terms)


def clearly_outside_corpus(question: str, vocabulary: dict) -> bool:
    """Reject queries with several unknown content terms and no known translation."""
    original = question.lower()
    if any(french in original for french in TRANSLATIONS):
        return False
    stop = {"".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
            for word in QUESTION_STOPWORDS}
    content = ["".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
               for word in TOKEN.findall(original)]
    content = [word for word in content if len(word) >= 4 and word not in stop and not word.isdigit()]
    unknown = sum(word not in vocabulary for word in content)
    return unknown >= 2 and unknown / max(1, len(content)) >= 0.3


def named_document_scope(question: str, passages: list[dict]) -> set[str] | None:
    """Prefer manuals for an explicitly named source programme."""
    names = ("sentinel-2", "worldcover", "corine")
    mentioned = [name for name in names if name in question.lower()]
    if not mentioned:
        return None
    scope = {item["document_id"] for item in passages
             if any(name in item["title"].lower() for name in mentioned)}
    return scope or None


def search(question: str, index: Path = INDEX, top_k: int = 5, min_score: float = 0.10) -> list[dict]:
    if not question.strip():
        raise ValueError("La question est vide.")
    passages, vectorizer, matrix, title_vectorizer, title_matrix, char_vectorizer, char_matrix = load_index(
        str(index.resolve()), index.stat().st_mtime_ns
    )
    if not passages:
        return []
    if clearly_outside_corpus(question, vectorizer.vocabulary_):
        return []
    expanded = expand_question(question)
    query = vectorizer.transform([expanded])
    text_scores = linear_kernel(query, matrix).ravel()
    char_scores = linear_kernel(char_vectorizer.transform([expanded]), char_matrix).ravel()
    title_query = title_vectorizer.transform([expanded])
    title_scores = linear_kernel(title_query, title_matrix).ravel()
    # Give document titles enough weight to resolve manual/version ambiguity,
    # while keeping word matches more important than OCR-tolerant characters.
    scores = np.asarray(text_scores + 0.25 * char_scores + 0.10 * title_scores)
    # Character similarity alone can match placeholders such as "zzzzzz".
    scores[(text_scores == 0) & (title_scores == 0)] = 0
    # Tables of contents contain many query terms but rarely answer a question.
    dotted_lines = np.asarray([item["text"].count("....") for item in passages])
    scores /= 1 + 0.2 * np.maximum(dotted_lines - 1, 0)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    scope = named_document_scope(question, passages)
    selected = []
    seen = set()
    for i in ranked:
        if scores[i] < min_score or len(selected) >= top_k:
            break
        item = passages[i]
        if scope is not None and item["document_id"] not in scope:
            continue
        key = (item["document_id"], item["page"])
        if key in seen:
            continue
        selected.append({**item, "score": float(scores[i])})
        seen.add(key)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("--ocr", action="store_true")
    query = sub.add_parser("search")
    query.add_argument("question")
    args = parser.parse_args()
    if args.action == "build":
        print(json.dumps(build_index(ocr=args.ocr), ensure_ascii=False))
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
