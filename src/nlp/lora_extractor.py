"""Lazy, local F5 LoRA inference with strict structured output validation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Lock

from src.nlp.prompt import SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen2.5-1.5b-instruct"
ADAPTER_DIR = ROOT / "models" / "extraction_lora"
FIELDS = {"zone", "periode", "theme", "objectif"}
THEMES = {"urbanisation", "agriculture", "forêt", "eau", "occupation_du_sol"}
GOALS = {"classification", "surface", "change", "documentation"}
ZONE = re.compile(r"MA\d{3}", re.IGNORECASE)
DATE = re.compile(r"20\d{2}(?:-\d{2}-\d{2})?")


class ExtractionUnavailable(RuntimeError):
    """The local model could not be loaded or returned an invalid F5 object."""


def parse_extraction(raw: str) -> dict:
    """Reject prose, code fences, unexpected keys and fabricated field types."""
    try:
        value = json.loads(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ExtractionUnavailable("La sortie du modèle n'est pas un JSON strict.") from exc
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ExtractionUnavailable("Le JSON ne contient pas exactement les quatre champs F5.")
    if value["zone"] is not None and (not isinstance(value["zone"], str) or
                                       ZONE.fullmatch(value["zone"]) is None):
        raise ExtractionUnavailable("Identifiant de zone invalide.")
    if (not isinstance(value["periode"], list) or
            not all(isinstance(date, str) and DATE.fullmatch(date)
                    for date in value["periode"])):
        raise ExtractionUnavailable("Période invalide.")
    if (not isinstance(value["theme"], str) or value["theme"] not in THEMES or
            not isinstance(value["objectif"], str) or value["objectif"] not in GOALS):
        raise ExtractionUnavailable("Thème ou objectif inconnu.")
    return value


class LoRAExtractor:
    """Keep one 1.5B model in GPU memory and serialize generation calls."""

    def __init__(self, model_dir: Path = MODEL_DIR, adapter_dir: Path = ADAPTER_DIR):
        self.model_dir = model_dir
        self.adapter_dir = adapter_dir
        self._lock = Lock()
        self._model = None
        self._tokenizer = None

    def available(self) -> bool:
        return ((self.model_dir / "config.json").is_file() and
                (self.adapter_dir / "adapter_model.safetensors").is_file())

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.available():
            raise ExtractionUnavailable("Modèle de base ou adaptateur local absent.")
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ExtractionUnavailable("Dépendances LoRA non installées.") from exc
        if not torch.cuda.is_available():
            raise ExtractionUnavailable("CUDA indisponible pour le LoRA local.")
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            base = AutoModelForCausalLM.from_pretrained(
                self.model_dir, dtype=torch.float16, device_map={"": 0},
                attn_implementation="sdpa", local_files_only=True)
            model = PeftModel.from_pretrained(base, self.adapter_dir, is_trainable=False)
            model.eval()
        except (OSError, ValueError, RuntimeError) as exc:
            raise ExtractionUnavailable("Chargement du modèle LoRA impossible.") from exc
        self._tokenizer = tokenizer
        self._model = model

    def __call__(self, message: str) -> dict:
        with self._lock:
            self._load()
            import torch

            prompt = self._tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": message}],
                add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
            if prompt["input_ids"].shape[-1] > 512:
                raise ExtractionUnavailable("Demande trop longue pour le modèle local.")
            prompt = prompt.to("cuda")
            try:
                with torch.inference_mode():
                    output = self._model.generate(
                        **prompt, do_sample=False, max_new_tokens=96,
                        pad_token_id=self._tokenizer.eos_token_id)
            except RuntimeError as exc:
                raise ExtractionUnavailable("Génération LoRA indisponible.") from exc
            raw = self._tokenizer.decode(
                output[0, prompt["input_ids"].shape[-1]:], skip_special_tokens=True)
            return parse_extraction(raw)
