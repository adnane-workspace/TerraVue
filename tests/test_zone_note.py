"""F15 note generation refuses altered source summaries and includes required fields."""

import json

import pytest
from pypdf import PdfReader

from src.geospatial.zones import summarize_zone
from src.reports.zone_note import build_zone_note
from tests.test_zones import _square


def test_builds_source_checked_provisional_pdf(tmp_path):
    zone = summarize_zone(_square(tmp_path / "inputs"), "zone_test")
    source = tmp_path / "zone.json"
    source.write_text(json.dumps(zone), encoding="utf-8")
    output = tmp_path / "note.pdf"
    assert build_zone_note(source, output) == output
    pages = PdfReader(output).pages
    text = "\n".join(page.extract_text() or "" for page in pages)
    assert len(pages) >= 2
    assert "zone_test" in text
    assert "2024-05-05" in text and "2025-05-25" in text
    assert "Surfaces par classe" in text
    assert "Sources locales" in text
    assert "validation terrain" in text
    with pytest.raises(FileExistsError):
        build_zone_note(source, output)


def test_rejects_tampered_zone_summary(tmp_path):
    zone = summarize_zone(_square(tmp_path / "inputs"), "zone_test")
    zone["surface_emprise_km2"] = 900
    source = tmp_path / "zone.json"
    source.write_text(json.dumps(zone), encoding="utf-8")
    with pytest.raises(ValueError, match="ne correspond plus"):
        build_zone_note(source, tmp_path / "note.pdf")
    assert not (tmp_path / "note.pdf").exists()
