"""TerraVue Vision module.

Provides centralized EuroSAT configuration, dataset loading and stratified
DataLoaders, ScratchCNN baseline, ResNet18 transfer learning wrapper, Grad-CAM
explainability, Top-3 / uncertainty inference, bitemporal change comparison,
and F1 Macro evaluation utilities.
"""

from src.vision.change_detection import ChangeDetectionResult, compare_bitemporal_predictions
from src.vision.config import EuroSATConfig, IMAGENET_MEAN, IMAGENET_STD, get_eurosat_config
from src.vision.dataset import (
    EUROSAT_CLASS_TO_IDX,
    EUROSAT_IDX_TO_CLASS,
    EuroSATDataModule,
    EuroSATDatasetSpec,
    build_eurosat_transforms,
    create_eurosat_dataloaders,
    create_eurosat_datasets,
    create_stratified_splits,
    download_eurosat,
    find_eurosat_imagefolder_root,
    get_eval_transforms,
    get_train_transforms,
    is_eurosat_available,
    load_eurosat_dataset,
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
    "EuroSATConfig",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "get_eurosat_config",
    "EUROSAT_CLASS_TO_IDX",
    "EUROSAT_IDX_TO_CLASS",
    "EuroSATDataModule",
    "EuroSATDatasetSpec",
    "build_eurosat_transforms",
    "get_train_transforms",
    "get_eval_transforms",
    "find_eurosat_imagefolder_root",
    "is_eurosat_available",
    "download_eurosat",
    "load_eurosat_dataset",
    "create_stratified_splits",
    "create_eurosat_datasets",
    "create_eurosat_dataloaders",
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
