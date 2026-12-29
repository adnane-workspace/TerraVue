"""Guard strict F5 grading against repaired or incomplete model output."""

from scripts.compare_extraction_lora import grade, parse_strict


def test_strict_parser_rejects_markdown_and_incomplete_schema():
    valid = '{"zone":null,"periode":[],"theme":"forêt","objectif":"documentation"}'
    assert parse_strict(valid) == (True, True, {
        "zone": None, "periode": [], "theme": "forêt", "objectif": "documentation"})
    assert parse_strict("```json\n" + valid + "\n```")[0] is False
    assert parse_strict('{"zone":null}')[1] is False


def test_invalid_prediction_does_not_get_credit_for_missing_zone():
    expected = {"zone": None, "periode": [], "theme": "forêt", "objectif": "documentation"}
    result = grade([{"attendu": expected, "prediction": {}, "json_valide": False,
                     "schema_valide": False, "latence_s": 0.1}])
    assert result["champs_corrects"]["zone"] == 0
    assert result["extraction_exacte"] == 0
    assert result["json_valide"] == 0
