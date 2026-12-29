"""Download the pinned public 1.5B base model into the ignored models folder."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    from huggingface_hub import snapshot_download

    config = json.loads((ROOT / "configs" / "extraction_lora.json").read_text(encoding="utf-8"))
    target = ROOT / config["model_dir"]
    snapshot_download(
        repo_id=config["model_id"], revision=config["model_revision"],
        local_dir=target, max_workers=2,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
    )
    if not (target / "config.json").is_file() or not list(target.glob("*.safetensors")):
        raise FileNotFoundError("Le téléchargement du modèle est incomplet.")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
