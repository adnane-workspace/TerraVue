"""Checks for the F5 dataset boundary and the hand-written test reserve."""

import csv

from scripts import prepare_extraction_dataset as prep


def test_synthetic_splits_are_balanced_and_disjoint():
    train = prep.make_split("train", 300, 1201)
    validation = prep.make_split("validation", 50, 1202)
    prep.validate(train, validation)
    train_zones = {row["cible"]["zone"] for row in train} - {None}
    validation_zones = {row["cible"]["zone"] for row in validation} - {None}
    assert train_zones.isdisjoint(validation_zones)
    assert any(row["cible"]["zone"] is None for row in train)
    assert any(not row["cible"]["periode"] for row in validation)


def test_regeneration_preserves_manual_test_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "OUTPUT", tmp_path)
    assert prep.main() == 0
    path = tmp_path / "test_manuel_modele.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 50
    rows[0]["texte_redige_par_membre"] = "Demande rédigée par un membre"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    assert prep.main() == 0
    assert "Demande rédigée par un membre" in path.read_text(encoding="utf-8-sig")
