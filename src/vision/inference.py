"""Inference pipeline: Top-3 predictions, confidence scores, and uncertainty detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.config import EUROSAT_CLASSES, TerraVueConfig, get_config
from src.vision.review_gate import ImageReviewGate, image_features
from src.vision.explainability import GradCAM


@dataclass(frozen=True)
class TopKPrediction:
    """Single ranked land-use prediction entry."""

    class_name: str
    class_index: int
    confidence: float


@dataclass(frozen=True)
class UncertaintyMetrics:
    """Uncertainty signals derived from a model's softmax probability distribution."""

    max_confidence: float
    entropy: float
    normalized_entropy: float
    confidence_margin: float
    is_uncertain: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class PredictionResult:
    """Structured explainable prediction returned for a satellite image."""

    predicted_class: str
    predicted_index: int
    confidence: float
    top_k: List[TopKPrediction]
    uncertainty: UncertaintyMetrics
    probabilities: Dict[str, float]
    gradcam_heatmap: Optional[np.ndarray] = None


def compute_uncertainty(
    probabilities: Tensor,
    confidence_threshold: float = 0.60,
    entropy_threshold: float = 1.20,
    margin_threshold: float = 0.15,
) -> UncertaintyMetrics:
    """Compute confidence, Shannon entropy, and top-2 margin to flag uncertain predictions.

    Args:
        probabilities: 1D probability tensor summing to 1.0 of shape `(num_classes,)`.
        confidence_threshold: Minimum top-1 probability required for a confident prediction.
        entropy_threshold: Maximum allowed Shannon entropy (nats) before flagging uncertainty.
        margin_threshold: Minimum gap between top-1 and top-2 probabilities.

    Returns:
        `UncertaintyMetrics` summarizing confidence and uncertainty flags.
    """
    if probabilities.ndim != 1:
        raise ValueError(
            f"Expected 1D probability vector, got shape {tuple(probabilities.shape)}."
        )

    probs = probabilities.detach().float().cpu()
    num_classes = probs.shape[0]
    safe_probs = torch.clamp(probs, min=1e-12, max=1.0)

    entropy = float(-(safe_probs * torch.log(safe_probs)).sum().item())
    max_entropy = math.log(num_classes) if num_classes > 1 else 1.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    top2 = torch.topk(probs, k=min(2, num_classes)).values
    max_confidence = float(top2[0].item())
    second_confidence = float(top2[1].item()) if top2.shape[0] > 1 else 0.0
    margin = max_confidence - second_confidence

    reasons: List[str] = []
    if max_confidence < confidence_threshold:
        reasons.append(
            f"Low top-1 confidence ({max_confidence:.3f} < {confidence_threshold:.3f})"
        )
    if entropy > entropy_threshold:
        reasons.append(f"High predictive entropy ({entropy:.3f} > {entropy_threshold:.3f})")
    if margin < margin_threshold:
        reasons.append(f"Narrow top-2 margin ({margin:.3f} < {margin_threshold:.3f})")

    return UncertaintyMetrics(
        max_confidence=max_confidence,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        confidence_margin=margin,
        is_uncertain=bool(reasons),
        reasons=reasons,
    )


def decode_predictions(
    logits: Tensor,
    class_names: Sequence[str] = EUROSAT_CLASSES,
    top_k: int = 3,
    confidence_threshold: float = 0.60,
    entropy_threshold: float = 1.20,
    margin_threshold: float = 0.15,
) -> List[PredictionResult]:
    """Decode raw model logits into Top-K predictions with confidence and uncertainty metrics."""
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    if logits.ndim != 2:
        raise ValueError(f"Expected logits of shape (N, C), got {tuple(logits.shape)}.")
    if logits.shape[1] != len(class_names):
        raise ValueError(
            f"Logits class dimension ({logits.shape[1]}) does not match "
            f"len(class_names) ({len(class_names)})."
        )

    probs_batch = F.softmax(logits.detach().float(), dim=1).cpu()
    k = min(top_k, len(class_names))
    results: List[PredictionResult] = []

    for probs in probs_batch:
        top_vals, top_idxs = torch.topk(probs, k=k)
        top_predictions = [
            TopKPrediction(
                class_name=class_names[int(idx.item())],
                class_index=int(idx.item()),
                confidence=float(val.item()),
            )
            for val, idx in zip(top_vals, top_idxs)
        ]
        uncertainty = compute_uncertainty(
            probs,
            confidence_threshold=confidence_threshold,
            entropy_threshold=entropy_threshold,
            margin_threshold=margin_threshold,
        )
        prob_map = {
            class_names[i]: float(probs[i].item()) for i in range(len(class_names))
        }
        results.append(
            PredictionResult(
                predicted_class=top_predictions[0].class_name,
                predicted_index=top_predictions[0].class_index,
                confidence=top_predictions[0].confidence,
                top_k=top_predictions,
                uncertainty=uncertainty,
                probabilities=prob_map,
            )
        )
    return results


class VisionPredictor:
    """High-level inference orchestrator supporting Top-3, uncertainty, and Grad-CAM."""

    def __init__(
        self,
        model: nn.Module,
        config: TerraVueConfig | None = None,
        device: str | None = None,
        review_gate: ImageReviewGate | None = None,
    ) -> None:
        self.review_gate = review_gate
        self.config = config or get_config()
        self.device = torch.device(device or self.config.hardware.resolve_device())
        self.model = model.to(self.device)
        self.model.eval()

    def predict(
        self,
        images: Tensor,
        include_gradcam: bool = False,
        target_layer: Optional[nn.Module] = None,
    ) -> List[PredictionResult]:
        """Run inference on a single `(C, H, W)` or batch `(N, C, H, W)` tensor."""
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(images.shape)}.")

        batch = images.to(self.device, non_blocking=True)
        use_amp = self.config.hardware.use_amp and self.device.type == "cuda"

        with torch.inference_mode():
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                logits = self.model(batch)

        results = decode_predictions(
            logits=logits,
            class_names=self.config.vision.class_names,
            top_k=self.config.vision.top_k,
            confidence_threshold=self.config.vision.confidence_threshold,
            entropy_threshold=self.config.vision.entropy_threshold,
            margin_threshold=self.config.vision.margin_threshold,
        )

        if self.review_gate is not None:
            distances = self.review_gate.distances(image_features(images))
            for result, distance in zip(results, distances):
                if distance > self.review_gate.threshold:
                    result.uncertainty = replace(
                        result.uncertainty, is_uncertain=True,
                        reasons=[*result.uncertainty.reasons,
                                 f"Aspect atypique pour EuroSAT (distance {distance:.2f})"],
                    )

        if include_gradcam:
            layer = target_layer
            if layer is None and hasattr(self.model, "get_gradcam_target_layer"):
                layer = self.model.get_gradcam_target_layer()
            if layer is None:
                raise ValueError(
                    "Grad-CAM requested, but no target_layer was provided and "
                    "model does not implement get_gradcam_target_layer()."
                )
            with GradCAM(self.model, layer) as cam:
                for idx, result in enumerate(results):
                    heatmap, _, _ = cam.generate(
                        batch[idx : idx + 1], target_class=result.predicted_index
                    )
                    result.gradcam_heatmap = heatmap

        return results

