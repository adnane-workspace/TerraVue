"""TerraVue Vision module.

Provides the EuroSAT dataset interface, ScratchCNN baseline, ResNet18 transfer
learning wrapper, Grad-CAM explainability, Top-3 / uncertainty inference,
bitemporal change comparison, and F1 Macro evaluation utilities.
"""

from src.vision.change_detection import ChangeDetectionResult, compare_bitemporal_predictions
from src.vision.dataset import (
    EUROSAT_CLASS_TO_IDX,
    EUROSAT_IDX_TO_CLASS,
    EuroSATDataModule,
    EuroSATDatasetSpec,
    build_eurosat_transforms,
)
from src.vision.explainability import GradCAM, overlay_heatmap
from src.vision.inference import (
    PredictionResult,
    TopKPrediction,
    UncertaintyMetrics,
    VisionPredictor,
    compute_uncertainty,
    decode_predictions,
)
from src.vision.metrics import (
    EvaluationReport,
    MacroF1Tracker,
    compute_classification_metrics,
)
from src.vision.resnet18 import EuroSATResNet18, build_vision_model
from src.vision.scratch_cnn import ScratchCNN

__all__ = [
    "EUROSAT_CLASS_TO_IDX",
    "EUROSAT_IDX_TO_CLASS",
    "EuroSATDataModule",
    "EuroSATDatasetSpec",
    "build_eurosat_transforms",
    "ScratchCNN",
    "EuroSATResNet18",
    "build_vision_model",
    "GradCAM",
    "overlay_heatmap",
    "TopKPrediction",
    "UncertaintyMetrics",
    "PredictionResult",
    "compute_uncertainty",
    "decode_predictions",
    "VisionPredictor",
    "EvaluationReport",
    "MacroF1Tracker",
    "compute_classification_metrics",
    "ChangeDetectionResult",
    "compare_bitemporal_predictions",
]
