"""Unified F1 -> F2 -> F3 -> F4 vision inference service for TerraVue.

Loads the trained ResNet18 checkpoint and calibrated F4 `ImageReviewGate`,
validates user-supplied tiles (F1), predicts Top-3 land-use classes (F2),
generates a Grad-CAM overlay (F3), and flags uncertain/atypical tiles as
"à vérifier" (F4).

CLI usage:
    python -m src.vision.service data/external/maroc50/tiles/MA001.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from src.config import EUROSAT_CLASSES, PROJECT_ROOT, TerraVueConfig, get_config
from src.logging_config import get_logger
from src.vision.config import EuroSATConfig, get_eurosat_config
from src.vision.dataset import get_eval_transforms
from src.vision.explainability import overlay_heatmap
from src.vision.inference import PredictionResult, VisionPredictor
from src.vision.resnet18 import EuroSATResNet18
from src.vision.review_gate import ImageReviewGate
from src.vision.validation import TileValidationError, ValidatedTile, validate_tile_file

logger = get_logger("vision.service")

DEFAULT_RUN_ID = "resnet18_20261227_173516"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / DEFAULT_RUN_ID / "best.pt"
DEFAULT_REVIEW_GATE_PATH = (
    PROJECT_ROOT / "results" / DEFAULT_RUN_ID / "f4_calibre" / "review_gate.npz"
)


@dataclass
class TileAnalysis:
    """Complete F1-F4 analysis output for a single satellite tile."""

    tile: ValidatedTile
    prediction: PredictionResult
    status_label: str  # "à vérifier" or "fiable"
    gradcam_overlay: Optional[np.ndarray] = None

    @property
    def a_verifier(self) -> bool:
        return self.prediction.uncertainty.is_uncertain

    def to_dict(self) -> Dict[str, Any]:
        """Serialize analysis results into a JSON-friendly dictionary."""
        return {
            "fichier": str(self.tile.path),
            "format": self.tile.image_format,
            "dimensions_px": [self.tile.width, self.tile.height],
            "taille_octets": self.tile.file_size_bytes,
            "avertissements_echelle": list(self.tile.scale_warnings),
            "classe_predite": self.prediction.predicted_class,
            "confiance": round(self.prediction.confidence, 4),
            "top_3": [
                {
                    "classe": item.class_name,
                    "index": item.class_index,
                    "score": round(item.confidence, 4),
                }
                for item in self.prediction.top_k
            ],
            "statut": self.status_label,
            "a_verifier": self.a_verifier,
            "incertitude": {
                "confiance_max": round(self.prediction.uncertainty.max_confidence, 4),
                "entropie": round(self.prediction.uncertainty.entropy, 4),
                "marge_top2": round(self.prediction.uncertainty.confidence_margin, 4),
                "motifs": list(self.prediction.uncertainty.reasons),
            },
            "gradcam_disponible": self.gradcam_overlay is not None,
        }


class TerraVueVisionService:
    """Production-ready F1-F4 satellite tile analyzer backed by ResNet18 + ImageReviewGate."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
        review_gate_path: Path | str | None = DEFAULT_REVIEW_GATE_PATH,
        config: TerraVueConfig | None = None,
        eurosat_config: EuroSATConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or get_config()
        self.eurosat_config = eurosat_config or get_eurosat_config(self.config)
        self.checkpoint_path = Path(checkpoint_path)
        self.review_gate_path = Path(review_gate_path) if review_gate_path is not None else None

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint ResNet18 introuvable : '{self.checkpoint_path}'."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        classes = checkpoint.get("classes", list(EUROSAT_CLASSES))
        if list(classes) != list(self.config.vision.class_names):
            raise ValueError(
                f"Classes du checkpoint ({classes}) incompatibles avec la configuration "
                f"({list(self.config.vision.class_names)})."
            )

        self.model = EuroSATResNet18(num_classes=len(classes), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.checkpoint_epoch = checkpoint.get("epoch")

        review_gate: Optional[ImageReviewGate] = None
        if self.review_gate_path is not None:
            if not self.review_gate_path.is_file():
                raise FileNotFoundError(
                    f"Filtre F4 (review_gate.npz) introuvable : '{self.review_gate_path}'."
                )
            review_gate = ImageReviewGate.load(self.review_gate_path)

        self.transform = get_eval_transforms(self.eurosat_config)
        self.predictor = VisionPredictor(
            model=self.model,
            config=self.config,
            device=device,
            review_gate=review_gate,
        )
        logger.info(
            "TerraVueVisionService initialized (checkpoint=%s, epoch=%s, device=%s, review_gate=%s)",
            self.checkpoint_path.name,
            self.checkpoint_epoch,
            self.predictor.device,
            review_gate is not None,
        )

    def analyze_tile(
        self,
        image_path: Path | str,
        *,
        include_gradcam: bool = True,
        gsd_m: Optional[float] = None,
        strict_scale: bool = True,
        gradcam_alpha: float = 0.45,
    ) -> TileAnalysis:
        """Run the full F1 -> F2 -> F3 -> F4 pipeline on a single image file."""
        # F1: Validate format, size (<= 10 Mo), and tile scale
        validated = validate_tile_file(
            image_path,
            gsd_m=gsd_m,
            strict_scale=strict_scale,
        )

        # F2 + F3 + F4: ResNet18 Top-3 + Grad-CAM + Uncertainty / ImageReviewGate
        tensor = self.transform(validated.image)
        prediction = self.predictor.predict(tensor, include_gradcam=include_gradcam)[0]

        overlay: Optional[np.ndarray] = None
        if include_gradcam and prediction.gradcam_heatmap is not None:
            target_size = self.eurosat_config.image_size  # (height, width)
            resized_rgb = np.asarray(
                validated.image.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            overlay = overlay_heatmap(resized_rgb, prediction.gradcam_heatmap, alpha=gradcam_alpha)

        status = "à vérifier" if prediction.uncertainty.is_uncertain else "fiable"
        return TileAnalysis(
            tile=validated,
            prediction=prediction,
            status_label=status,
            gradcam_overlay=overlay,
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyser une tuile satellite avec le pipeline TerraVue (F1 -> F4)."
    )
    parser.add_argument("image", type=Path, help="Chemin vers une image PNG ou JPG (<= 10 Mo).")
    parser.add_argument(
        "--gsd",
        type=float,
        default=None,
        help="Résolution spatiale connue en mètres/pixel (attendue ~10 m/px).",
    )
    parser.add_argument(
        "--no-gradcam",
        action="store_true",
        help="Désactiver le calcul de la carte Grad-CAM (F3).",
    )
    parser.add_argument(
        "--save-gradcam",
        type=Path,
        default=None,
        help="Chemin optionnel pour enregistrer la superposition Grad-CAM en PNG.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Afficher le résultat au format JSON.",
    )
    args = parser.parse_args(argv)

    try:
        # Fail fast on F1 validation before loading ResNet18 onto GPU/CPU
        validate_tile_file(args.image, gsd_m=args.gsd)
        service = TerraVueVisionService()
        analysis = service.analyze_tile(
            args.image,
            include_gradcam=not args.no_gradcam,
            gsd_m=args.gsd,
        )
    except TileValidationError as exc:
        print(f"[ERREUR F1] {exc}")
        return 2
    except Exception as exc:
        print(f"[ERREUR] {exc}")
        return 1

    if args.save_gradcam and analysis.gradcam_overlay is not None:
        args.save_gradcam.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(analysis.gradcam_overlay).save(args.save_gradcam)

    if args.as_json:
        print(json.dumps(analysis.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print("=" * 64)
    print(f"TerraVue · Analyse de tuile (F1-F4) — {analysis.tile.path.name}")
    print("=" * 64)
    print(
        f"Validation F1 : OK ({analysis.tile.image_format}, "
        f"{analysis.tile.width}x{analysis.tile.height} px, "
        f"{analysis.tile.file_size_bytes:,} octets)"
    )
    if analysis.tile.scale_warnings:
        for warn in analysis.tile.scale_warnings:
            print(f"  Note échelle : {warn}")
    print("\nTop-3 prédictions (F2) :")
    for rank, item in enumerate(analysis.prediction.top_k, start=1):
        print(f"  {rank}. {item.class_name:<22} : {item.confidence * 100:6.2f} %")
    print(f"\nStatut F4     : {analysis.status_label.upper()}")
    if analysis.prediction.uncertainty.reasons:
        for reason in analysis.prediction.uncertainty.reasons:
            print(f"  - {reason}")
    if args.save_gradcam and analysis.gradcam_overlay is not None:
        print(f"\nGrad-CAM (F3) : sauvegardé dans {args.save_gradcam}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
