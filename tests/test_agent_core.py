"""Safety and routing checks for the provisional TerraVue agent workflow."""

import json

from src.agent import core
from src.nlp.lora_extractor import ExtractionUnavailable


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


def test_lora_extraction_uses_explicit_zone_dates_and_session_memory(tmp_path, monkeypatch):
    folder = tmp_path / "MA003"
    folder.mkdir()
    (folder / "analysis.json").write_text(json.dumps(_analysis()), encoding="utf-8")
    monkeypatch.setattr(core, "retrieve_answer", lambda question: {"answer": "", "passages": []})

    def extractor(message):
        return {"zone": "MA099" if "MA003" in message else None,
                "periode": [], "theme": "agriculture",
                "objectif": "classification" if message == "MA003" else "change"}

    agent = core.TerraVueAgent(tmp_path, extractor=extractor)
    first = agent.handle("Compare 2024 et 2025 pour l'agriculture", "memory")
    assert "Quelle zone" in first["question"]
    second = agent.handle("MA003", "memory")
    assert second["extraction_mode"] == "lora"
    assert second["extraction"]["zone"] == "MA003"
    assert second["extraction"]["periode"] == ["2024", "2025"]
    assert second["extraction"]["objectif"] == "change"
    assert "transition de classes" in second["reponse"]


def test_lora_failure_falls_back_and_protected_request_skips_model(tmp_path):
    calls = []

    def unavailable(message):
        calls.append(message)
        raise ExtractionUnavailable("not loaded")

    agent = core.TerraVueAgent(tmp_path, extractor=unavailable)
    fallback = agent.handle("Changement sur MA099 entre 2024 et 2025")
    assert fallback["extraction_mode"] == "repli_règles"
    assert fallback["journal"][0]["statut"] == "repli_règles"
    protected = agent.handle("Surveille mon voisin sur MA099")
    assert protected["extraction_mode"] == "protection"
    assert len(calls) == 1


def test_missing_t2_and_wrong_exact_date_do_not_claim_change(tmp_path, monkeypatch):
    folder = tmp_path / "MA003"
    folder.mkdir()
    analysis = _analysis()
    analysis.pop("t2")
    path = folder / "analysis.json"
    path.write_text(json.dumps(analysis), encoding="utf-8")
    agent = core.TerraVueAgent(tmp_path)
    missing = agent.handle("Changement sur MA003 entre 2024 et 2025")
    assert "seconde image" in missing["reponse"]
    assert "comparer_dates" not in [item["outil"] for item in missing["journal"]]
    path.write_text(json.dumps(_analysis()), encoding="utf-8")
    wrong = agent.handle("Changement sur MA003 entre 2024-01-01 et 2025-05-25")
    assert "ne correspondent pas" in wrong["reponse"]
    assert "comparer_dates" not in [item["outil"] for item in wrong["journal"]]


def test_explicit_classification_overrides_wrong_lora_goal(tmp_path):
    folder = tmp_path / "MA003"
    folder.mkdir()
    (folder / "analysis.json").write_text(json.dumps(_analysis()), encoding="utf-8")
    agent = core.TerraVueAgent(tmp_path, extractor=lambda _: {
        "zone": "MA003", "periode": ["2024"], "theme": "agriculture", "objectif": "documentation"})
    result = agent.handle("Peux-tu reconnaître l'occupation associée à l'agriculture au secteur MA003, année 2024 ?")
    assert result["extraction_mode"] == "lora"
    assert result["extraction"]["objectif"] == "classification"
    assert "classifier_tuiles" in [step["outil"] for step in result["journal"]]


def test_explicit_documentation_with_zone_overrides_wrong_lora_goal(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "retrieve_answer", lambda _: {"answer": "Source à contrôler.", "passages": []})
    agent = core.TerraVueAgent(tmp_path, extractor=lambda _: {
        "zone": "MA003", "periode": ["2024"], "theme": "occupation_du_sol", "objectif": "classification"})
    result = agent.handle("Quelle méthode documentée concerne l'occupation du sol à MA003 en 2024 ?")
    assert result["extraction"]["objectif"] == "documentation"
    assert [step["outil"] for step in result["journal"]] == ["extraire_demande", "recherche_documentaire"]


def test_documentation_with_zone_survives_lora_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "retrieve_answer", lambda _: {"answer": "Source à contrôler.", "passages": []})

    def unavailable(_):
        raise ExtractionUnavailable("invalid JSON")

    agent = core.TerraVueAgent(tmp_path, extractor=unavailable)
    result = agent.handle("Quelle méthode documentée concerne l'occupation du sol à MA003 en 2024 ?")
    assert result["extraction_mode"] == "repli_règles"
    assert result["extraction"]["objectif"] == "documentation"
    assert [step["outil"] for step in result["journal"]] == ["extraire_demande", "recherche_documentaire"]
