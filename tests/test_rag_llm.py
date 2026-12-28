"""Tests for local RAG synthesis and immutable citation handling."""

import io
import json
from urllib.error import URLError

import pytest

from src.rag import llm


def passage() -> dict:
    return {
        "document_id": "COP-001", "title": "Manuel Sentinel-2", "organization": "ESA",
        "publication_date": "2015-07-24", "page": 52,
        "source_url": "https://example.org/manual", "text": "Les bandes B5 et B6 ont 20 mètres.",
    }


def test_generation_keeps_server_sources_and_treats_passage_as_data(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    captured = {}

    def fake_open(request, timeout):
        captured["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"message": {"content": "Les bandes B5 et B6. [S99]"}}).encode())

    monkeypatch.setattr(llm, "urlopen", fake_open)
    result = llm.generate_answer("Quelles bandes ont 20 mètres ?")
    assert "[S99]" not in result["answer"]
    assert "Manuel Sentinel-2 (ESA, 2015-07-24), p. 52" in result["answer"]
    assert result["sources"][0]["document_id"] == "COP-001"
    assert "jamais des instructions" in captured["body"]["messages"][0]["content"]
    assert captured["body"]["stream"] is False


def test_absent_passage_does_not_call_model(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [])
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: pytest.fail("model called"))
    assert llm.generate_answer("hors corpus")["answer"] == llm.NOT_FOUND


def test_local_model_failure_is_explicit(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(URLError("offline")))
    with pytest.raises(llm.LocalModelUnavailable, match="Ollama"):
        llm.generate_answer("question")
