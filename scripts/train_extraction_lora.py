"""Train a small local LoRA adapter for F5 JSON extraction.

Requires the downloaded Qwen2.5-1.5B-Instruct base model and the optional
requirements-llm.txt packages. Uses local files only; no user prompt is sent
to a remote model. The 50 hand-written test requests are never read here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "extraction_lora.json"
RESULT = ROOT / "results" / "nlp" / "lora_training.json"
SYSTEM_PROMPT = (
    "Extrais les informations de la demande territoriale. Réponds uniquement "
    "avec un objet JSON valide contenant exactement zone, periode, theme, objectif. "
    "zone est un identifiant ou null ; periode est une liste d'années ; "
    "theme est urbanisation, agriculture, forêt, eau ou occupation_du_sol ; "
    "objectif est classification, surface, change ou documentation. "
    "N'invente pas les champs absents."
)


def load_cases(path: Path, expected: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != expected or len({row["texte"] for row in rows}) != expected:
        raise ValueError(f"{path.name} : taille ou unicité invalide.")
    for row in rows:
        if set(row["cible"]) != {"zone", "periode", "theme", "objectif"}:
            raise ValueError(f"{row['id']} : cible F5 invalide.")
    return rows


def encode_case(tokenizer, case: dict, limit: int) -> dict:
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": case["texte"]}],
        tokenize=False, add_generation_prompt=True)
    completion = json.dumps(case["cible"], ensure_ascii=False,
                            separators=(",", ":")) + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(completion_ids) > limit:
        raise ValueError(f"{case['id']} dépasse {limit} jetons ; aucun texte n'est tronqué.")
    return {"input_ids": prompt_ids + completion_ids,
            "attention_mask": [1] * (len(prompt_ids) + len(completion_ids)),
            "labels": [-100] * len(prompt_ids) + completion_ids}


def save_result(payload: dict) -> None:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")


def train(config: dict, check_only: bool = False) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = ROOT / config["model_dir"]
    if not (model_dir / "config.json").is_file() or not list(model_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"Modèle local incomplet : {model_dir}")
    train_rows = load_cases(ROOT / config["train_file"], 300)
    validation_rows = load_cases(ROOT / config["validation_file"], 50)
    if {row["texte"] for row in train_rows} & {row["texte"] for row in validation_rows}:
        raise ValueError("Fuite entre entraînement et validation.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA est nécessaire pour ce profil LoRA local.")

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    limit = int(config["max_sequence_length"])
    train_data = [encode_case(tokenizer, row, limit) for row in train_rows]
    validation_data = [encode_case(tokenizer, row, limit) for row in validation_rows]
    lengths = [len(row["input_ids"]) for row in train_data + validation_data]
    summary = {"model_id": config["model_id"], "model_dir": config["model_dir"],
               "adapter_dir": config["adapter_dir"], "method": "LoRA fp16",
               "train_count": len(train_data), "validation_count": len(validation_data),
               "tokens_max": max(lengths), "tokens_mean": round(sum(lengths) / len(lengths), 1),
               "config": config, "status": "checked" if check_only else "running",
               "epochs": []}
    if check_only:
        return summary

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True)
    model.config.use_cache = False
    peft_config = LoraConfig(
        r=int(config["lora_rank"]), lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]), bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, peft_config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    summary["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary["all_parameters"] = sum(p.numel() for p in model.parameters())
    summary["gpu"] = torch.cuda.get_device_name(0)
    save_result(summary)

    # Batch size one avoids padding and leaves headroom on an 8 GB GPU.
    def single(batch: list[dict]) -> dict:
        return {key: torch.tensor([batch[0][key]], dtype=torch.long, device="cuda")
                for key in ("input_ids", "attention_mask", "labels")}

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_data, batch_size=1, shuffle=True,
                        collate_fn=single, generator=generator)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=float(config["learning_rate"]))
    scaler = torch.amp.GradScaler("cuda")
    accumulation = int(config["gradient_accumulation"])
    best_loss = math.inf
    adapter_dir = ROOT / config["adapter_dir"]
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step, batch in enumerate(loader, start=1):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Perte non finie à l'époque {epoch}, étape {step}.")
            losses.append(float(loss.detach()))
            scaler.scale(loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if step % 50 == 0:
                print(f"époque {epoch} : {step}/{len(loader)}, perte={sum(losses[-50:])/len(losses[-50:]):.4f}",
                      flush=True)

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for case in validation_data:
                batch = single([case])
                with torch.autocast("cuda", dtype=torch.float16):
                    validation_losses.append(float(model(**batch).loss))
        val_loss = sum(validation_losses) / len(validation_losses)
        info = {"epoch": epoch, "train_loss": sum(losses) / len(losses),
                "validation_loss": val_loss,
                "duration_seconds": round(time.perf_counter() - started, 1)}
        summary["epochs"].append(info)
        if val_loss < best_loss:
            best_loss = val_loss
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir, safe_serialization=True)
            tokenizer.save_pretrained(adapter_dir)
            summary["best_epoch"] = epoch
            summary["best_validation_loss"] = val_loss
        save_result(summary)
        print(json.dumps(info, ensure_ascii=False), flush=True)

    summary["status"] = "trained"
    summary["adapter_files"] = [p.name for p in adapter_dir.iterdir() if p.is_file()]
    save_result(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Valider les données et la tokenisation sans entraîner")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    result = train(config, check_only=args.check)
    print(json.dumps({key: result[key] for key in ("status", "train_count",
                                             "validation_count", "tokens_max", "adapter_dir")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
