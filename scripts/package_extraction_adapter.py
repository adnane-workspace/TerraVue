"""Package the trained F5 adapter and its reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "nlp" / "extraction_lora_adapter.zip"


def main() -> int:
    config_path = ROOT / "configs" / "extraction_lora.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    training_path = ROOT / "results" / "nlp" / "lora_training.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    adapter = ROOT / config["adapter_dir"]
    if training["status"] != "trained" or not (adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError("Adaptateur LoRA non terminé.")
    files = sorted(path for path in adapter.iterdir() if path.is_file())
    manifest = {"base_model": config["model_id"],
                "base_model_revision": config["model_revision"],
                "method": "LoRA fp16", "best_epoch": training["best_epoch"],
                "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in files}}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, f"extraction_lora/{path.name}")
        archive.write(config_path, "extraction_lora/experiment_config.json")
        archive.write(training_path, "extraction_lora/training_result.json")
        archive.writestr("extraction_lora/manifest.json",
                         json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{OUTPUT} ({OUTPUT.stat().st_size:,} octets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
