"""Strict local F5 output validation, without loading weights or making API calls."""

import json

import pytest

from src.nlp.lora_extractor import ExtractionUnavailable, parse_extraction


VALID = {"zone": "MA003", "periode": ["2024", "2025-05-25"],
         "theme": "agriculture", "objectif": "change"}


def test_accepts_exact_f5_object():
    assert parse_extraction(json.dumps(VALID)) == VALID


@pytest.mark.parametrize("raw", [
    "```json\n" + json.dumps(VALID) + "\n```",
    json.dumps({**VALID, "confidence": 0.9}),
    json.dumps({**VALID, "zone": "zone secrète"}),
    json.dumps({**VALID, "periode": "2024"}),
    json.dumps({**VALID, "objectif": "surveillance"}),
])
def test_rejects_unstructured_or_invalid_f5_output(raw):
    with pytest.raises(ExtractionUnavailable):
        parse_extraction(raw)
