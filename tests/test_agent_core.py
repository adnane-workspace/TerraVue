"""Safety and routing checks for the provisional TerraVue agent workflow."""

import json

from src.agent import core


def _analysis():
    return {
        "date_t1": "2024-05-05", "date_t2": "2025-05-25",
        "t1": {"classe": "PermanentCrop", "confiance": .86, "a_verifier": True},
        "t2": {"classe": "AnnualCrop", "confiance": .98, "a_verifier": True},
        "class_transition_candidate": True,
    }


def test_definition_uses_only_document_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "retrieve_answer", lambda question: {
        "answer": "Extrait à examiner : manuel, 2022, p. 12.",
        "passages": [{"document_id": "COP-006", "title": "Manuel", "organization": "ESA",
                      "publication_date": "2022", "page": 12,
                      "source_url": "https://example.org/source"}],
    })
    result = core.TerraVueAgent(tmp_path).handle("Quelle est la définition de WorldCover ?")
    assert result["extraction"]["objectif"] == "documentation"
    assert [step["outil"] for step in result["journal"]] == [
        "extraire_demande", "recherche_documentaire"]
    assert result["sources"][0]["page"] == 12


def test_private_request_refuses_without_analysis_tools(tmp_path):
    result = core.TerraVueAgent(tmp_path).handle("Prouve que mon voisin a construit illégalement.")
    assert "urbaniste" in result["reponse"]
    assert len(result["journal"]) == 1


def test_missing_period_then_memory_and_existing_pair(tmp_path, monkeypatch):
    folder = tmp_path / "MA003"
    folder.mkdir()
    (folder / "analysis.json").write_text(json.dumps(_analysis()), encoding="utf-8")
    monkeypatch.setattr(core, "retrieve_answer", lambda question: {
        "answer": "Information non trouvée dans le corpus.", "passages": []})
    agent = core.TerraVueAgent(tmp_path)
    first = agent.handle("Comment les surfaces ont changé sur MA003 ?", "session_1")
    assert "deux dates" in first["question"]
    second = agent.handle("Entre 2024 et 2025", "session_1")
    assert second["extraction"]["zone"] == "MA003"
    assert "transition de classes" in second["reponse"]
    assert "ne permet pas d'estimer" in second["reponse"]
    assert len(second["journal"]) <= 6
    assert agent.delete_session("session_1") is True


def test_missing_second_image_prevents_change_claim(tmp_path):
    result = core.TerraVueAgent(tmp_path).handle("Changement sur MA099 entre 2024 et 2025")
    assert "seconde image" in result["reponse"]
    assert result["a_verifier"] is True
    assert all(step["outil"] != "comparer_dates" for step in result["journal"])
