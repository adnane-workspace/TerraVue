"""Show a short source excerpt without implying that retrieval answered the question."""

from __future__ import annotations

import re

from src.rag.search import expand_question, search


def answer(question: str) -> dict:
    passages = search(question)
    if not passages:
        return {"answer": "Information non trouvée dans le corpus.", "passages": []}

    best = passages[0]
    terms = {word for word in expand_question(question).lower().split() if len(word) >= 4}
    sentences = re.split(r"(?<=[.!?])\s+", best["text"])
    chosen = max(sentences, key=lambda sentence: len(terms.intersection(sentence.lower().split())))
    excerpt = chosen.strip()[:350].strip()
    reference = f'{best["title"]} ({best["organization"]}, {best["publication_date"]}), p. {best["page"]}'
    return {
        "answer": f"Extrait à examiner dans {reference} : « {excerpt} »",
        "passages": passages,
    }
