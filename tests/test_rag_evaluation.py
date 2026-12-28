"""Checks for reviewed RAG references and independent fidelity judgments."""

import csv

import pytest

from scripts import evaluate_rag
from scripts.prepare_nvidia_rag_review import open_sources_only


def test_recall_accepts_each_human_verified_page(tmp_path, monkeypatch):
    path = tmp_path / "questions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "question", "expected_document_id", "expected_page", "annotator"))
        for number in range(40):
            writer.writerow((f"Q{number:02}", "question", "COP-001", "52|53", "membre"))
    monkeypatch.setattr(
        evaluate_rag, "search",
        lambda question, top_k: [{"document_id": "COP-001", "page": 52}],
    )
    assert evaluate_rag.evaluate(path)["recall_at_5"] == 1.0


def test_fidelity_refuses_missing_second_opinion(tmp_path):
    path = tmp_path / "review.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "id", "answer", "sources", "reviewer_1_faithful", "reviewer_2_faithful"
        ))
        for number in range(20):
            writer.writerow((f"R{number:02}", "réponse", "COP-001 p.52", "oui", ""))
    with pytest.raises(ValueError, match="Deux avis"):
        evaluate_rag.review(path)


def test_bulk_generation_rejects_unapproved_document_license():
    hits = [{"document_id": "DOC-001"}]
    inventory = {"DOC-001": {"license": "unverified"}}
    with pytest.raises(ValueError, match="DOC-001"):
        open_sources_only(hits, inventory)
