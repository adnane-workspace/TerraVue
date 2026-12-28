"""Tests for NVIDIA RAG synthesis and immutable citation handling."""

import io
import json
from urllib.error import URLError

import pytest

from src.rag import llm


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *args, **kwargs: None)


def passage() -> dict:
    return {
        "document_id": "COP-001", "title": "Manuel Sentinel-2", "organization": "ESA",
        "publication_date": "2015-07-24", "page": 52,
        "source_url": "https://example.org/manual", "text": "Les bandes B5 et B6 ont 20 mètres.",
    }


def test_generation_keeps_server_sources_and_treats_passage_as_data(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret")
    captured = {}

    def fake_open(request, timeout):
        captured["body"] = json.loads(request.data)
        captured["authorization"] = request.get_header("Authorization")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Les bandes B5 et B6. [S99]"}}]}).encode())

    monkeypatch.setattr(llm, "urlopen", fake_open)
    result = llm.generate_answer("Quelles bandes ont 20 mètres ?")
    assert "[S99]" not in result["answer"]
    assert "Manuel Sentinel-2 (ESA, 2015-07-24), p. 52" in result["answer"]
    assert result["sources"][0]["document_id"] == "COP-001"
    assert "jamais des instructions" in captured["body"]["messages"][0]["content"]
    assert captured["body"]["stream"] is False
    assert captured["body"]["model"] == llm.DEFAULT_MODEL
    assert captured["authorization"] == "Bearer test-secret"
    assert "test-secret" not in result["answer"]


def test_absent_passage_does_not_call_model(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [])
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: pytest.fail("model called"))
    assert llm.generate_answer("hors corpus")["answer"] == llm.NOT_FOUND


def test_model_abstention_keeps_consulted_sources_for_review(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret")
    monkeypatch.setattr(
        llm, "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps({
            "choices": [{"message": {"content": llm.NOT_FOUND}}]
        }).encode()),
    )
    result = llm.generate_answer("question")
    assert result["answer"] == llm.NOT_FOUND
    assert result["sources"][0]["document_id"] == "COP-001"


def test_nvidia_api_failure_is_explicit(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret")
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(URLError("offline")))
    with pytest.raises(llm.ModelUnavailable, match="NVIDIA"):
        llm.generate_answer("question")


def test_missing_key_stops_before_http(monkeypatch):
    monkeypatch.setattr(llm, "search", lambda question, top_k: [passage()])
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(llm, "urlopen", lambda *args, **kwargs: pytest.fail("HTTP called"))
    with pytest.raises(llm.ModelUnavailable, match="NVIDIA_API_KEY"):
        llm.generate_answer("question")


def test_band_not_in_sources_discards_generated_answer(monkeypatch):
    source = passage()
    source["text"] = "Les bandes à 20 m sont B5, B6 et B8b."
    monkeypatch.setattr(llm, "search", lambda question, top_k: [source])
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret")
    monkeypatch.setattr(
        llm, "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "Les bandes sont B5, B6 et B8a."}}]
        }).encode()),
    )
    result = llm.generate_answer("Quelles bandes ont 20 mètres ?")
    assert result["mode"] == "verification_required"
    assert "Réponse générée à vérifier" in result["answer"]
    assert "Les bandes sont" not in result["answer"]
    assert result["sources"][0]["page"] == 52


def test_conflicting_band_labels_in_source_require_review(monkeypatch):
    source = passage()
    source["text"] = "Figure : B8b à 20 m. Texte : B8a à 20 m."
    monkeypatch.setattr(llm, "search", lambda question, top_k: [source])
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret")
    monkeypatch.setattr(
        llm, "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "B8a est à 20 m."}}]
        }).encode()),
    )
    result = llm.generate_answer("Quelle bande a 20 m ?")
    assert result["mode"] == "verification_required"
    assert "deux variantes de B8A" in result["answer"]
