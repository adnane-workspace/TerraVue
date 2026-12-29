"""Compare a base-model few-shot prompt with the local LoRA on F5 validation.

This development comparison never reads the hand-written 50-message test set.
It reports strict JSON validity and extraction scores without repairing output.
"""

from __future__ import annotations

import gc
import json
import time
from collections import Counter
from pathlib import Path

from scripts.train_extraction_lora import CONFIG, ROOT, load_cases
from src.nlp.prompt import SYSTEM_PROMPT


OUTPUT = ROOT / "results" / "nlp" / "extraction_comparison_validation.json"
FIELDS = ("zone", "periode", "theme", "objectif")
THEMES = ("urbanisation", "agriculture", "forêt", "eau", "occupation_du_sol")
GOALS = ("classification", "surface", "change", "documentation")


def example_rows(train: list[dict]) -> list[dict]:
    """Use training-only demonstrations covering goals and missing fields."""
    selected = []
    for goal in GOALS:
        candidates = [row for row in train if row["cible"]["objectif"] == goal]
        if goal == "surface":
            candidates = [row for row in candidates if not row["cible"]["periode"]]
        elif goal == "documentation":
            candidates = [row for row in candidates if row["cible"]["zone"] is None]
        else:
            candidates = [row for row in candidates if row["cible"]["zone"] and row["cible"]["periode"]]
        selected.append(sorted(candidates, key=lambda item: item["id"])[0])
    return selected


def messages(text: str, examples: list[dict] | None = None) -> list[dict]:
    result = [{"role": "system", "content": SYSTEM_PROMPT}]
    for row in examples or []:
        result.append({"role": "user", "content": row["texte"]})
        result.append({"role": "assistant", "content": json.dumps(
            row["cible"], ensure_ascii=False, separators=(",", ":"))})
    result.append({"role": "user", "content": text})
    return result


def parse_strict(raw: str) -> tuple[bool, bool, dict]:
    try:
        value = json.loads(raw.strip())
    except (ValueError, TypeError):
        return False, False, {}
    if not isinstance(value, dict):
        return True, False, {}
    valid = (set(value) == set(FIELDS) and
             (value["zone"] is None or isinstance(value["zone"], str)) and
             isinstance(value["periode"], list) and
             all(isinstance(year, str) for year in value["periode"]) and
             value["theme"] in THEMES and value["objectif"] in GOALS)
    return True, bool(valid), value if valid else {}


def macro_f1(truth: list[str], predicted: list[str], classes: tuple[str, ...]) -> float:
    scores = []
    for label in classes:
        tp = sum(a == label and b == label for a, b in zip(truth, predicted))
        fp = sum(a != label and b == label for a, b in zip(truth, predicted))
        fn = sum(a == label and b != label for a, b in zip(truth, predicted))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def grade(rows: list[dict]) -> dict:
    total = len(rows)
    correct = Counter()
    for row in rows:
        for field in FIELDS:
            correct[field] += (field in row["prediction"] and
                               row["prediction"][field] == row["attendu"][field])
    return {
        "total": total,
        "json_valide": sum(row["json_valide"] for row in rows),
        "schema_valide": sum(row["schema_valide"] for row in rows),
        "extraction_exacte": sum(row["prediction"] == row["attendu"] for row in rows),
        "champs_corrects": dict(correct),
        "exactitude_champs": sum(correct.values()) / (total * len(FIELDS)),
        "f1_macro_objectif": macro_f1(
            [row["attendu"]["objectif"] for row in rows],
            [row["prediction"].get("objectif", "<invalid>") for row in rows], GOALS),
        "f1_macro_theme": macro_f1(
            [row["attendu"]["theme"] for row in rows],
            [row["prediction"].get("theme", "<invalid>") for row in rows], THEMES),
        "latence_moyenne_s": sum(row["latence_s"] for row in rows) / total,
    }


def generate_batch(model, tokenizer, validation: list[dict], examples: list[dict] | None) -> list[dict]:
    import torch

    predictions = []
    model.eval()
    for index, case in enumerate(validation, start=1):
        prompt = tokenizer.apply_chat_template(
            messages(case["texte"], examples), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**prompt, do_sample=False, max_new_tokens=96,
                                    pad_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(output[0, prompt["input_ids"].shape[-1]:],
                               skip_special_tokens=True).strip()
        json_valid, schema_valid, parsed = parse_strict(raw)
        predictions.append({"id": case["id"], "texte": case["texte"],
                            "attendu": case["cible"], "brut": raw,
                            "prediction": parsed, "json_valide": json_valid,
                            "schema_valide": schema_valid,
                            "latence_s": round(time.perf_counter() - started, 3)})
        if index % 10 == 0:
            print(f"{index}/{len(validation)} générations terminées", flush=True)
    return predictions


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train = load_cases(ROOT / config["train_file"], 300)
    validation = load_cases(ROOT / config["validation_file"], 50)
    training = json.loads((ROOT / "results" / "nlp" / "lora_training.json").read_text(encoding="utf-8"))
    if training["status"] != "trained":
        raise RuntimeError("L'adaptateur LoRA n'est pas encore terminé.")
    adapter_dir = ROOT / config["adapter_dir"]
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("Poids de l'adaptateur absents.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible pour la comparaison.")
    model_dir = ROOT / config["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True)
    shots = example_rows(train)
    print("Évaluation few-shot du modèle de base", flush=True)
    before = generate_batch(model, tokenizer, validation, shots)
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    print("Évaluation du modèle adapté", flush=True)
    after = generate_batch(model, tokenizer, validation, None)
    output = {"jeu": "validation synthétique de développement",
              "model_id": config["model_id"], "adapter_dir": config["adapter_dir"],
              "few_shot_examples": [row["id"] for row in shots],
              "before_few_shot": grade(before), "after_lora": grade(after),
              "predictions_before": before, "predictions_after": after,
              "test_manuel_evalue": False}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"before": output["before_few_shot"], "after": output["after_lora"]},
                     ensure_ascii=False), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
