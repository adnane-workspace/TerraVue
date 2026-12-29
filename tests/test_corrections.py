"""F16 corrections are explicit, traceable, and leave model output intact."""

import json

import pytest

from src.agent.corrections import record_correction


def _analysis(pilot):
    folder = pilot / "MA003"
    folder.mkdir(parents=True)
    path = folder / "analysis.json"
    path.write_text(json.dumps({"date_t1": "2024-05-05", "date_t2": "2025-05-25",
                                "t1": {"classe": "PermanentCrop"},
                                "t2": {"classe": "AnnualCrop"}}), encoding="utf-8")
    return path


def test_appends_declared_correction_and_preserves_prediction(tmp_path):
    pilot = tmp_path / "pilot"
    original = _analysis(pilot)
    before = original.read_bytes()
    log = tmp_path / "corrections.jsonl"
    payload = {"site_id": "MA003", "date_label": "t1", "classe_corrigee": "Forest",
               "auteur": "Urbaniste déclaré", "motif": "Contrôle visuel de la tuile et du terrain."}
    first = record_correction(payload, pilot=pilot, log=log)
    second = record_correction({**payload, "motif": "Seconde lecture visuelle indépendante."},
                               pilot=pilot, log=log)
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert [line["id"] for line in lines] == [first["id"], second["id"]]
    assert first["classe_modele"] == "PermanentCrop"
    assert first["statut"] == "correction_declaree_non_arbitree"
    assert len(first["analyse_sha256"]) == 64
    assert original.read_bytes() == before


@pytest.mark.parametrize("change", [
    {"site_id": "../MA003"}, {"date_label": "t3"},
    {"classe_corrigee": "PermanentCrop"}, {"auteur": ""},
    {"motif": "court"},
])
def test_rejects_invalid_correction_without_writing(tmp_path, change):
    pilot = tmp_path / "pilot"
    _analysis(pilot)
    log = tmp_path / "corrections.jsonl"
    payload = {"site_id": "MA003", "date_label": "t1", "classe_corrigee": "Forest",
               "auteur": "Urbaniste déclaré", "motif": "Contrôle visuel de la tuile et du terrain."}
    with pytest.raises(ValueError):
        record_correction({**payload, **change}, pilot=pilot, log=log)
    assert not log.exists()
