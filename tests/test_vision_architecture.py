"""Unit tests for the TerraVue vision architecture (no dataset or weight downloads)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.vision import (
    EUROSAT_CLASS_TO_IDX,
    EuroSATDataModule,
    EuroSATDatasetSpec,
    EuroSATResNet18,
    GradCAM,
    MacroF1Tracker,
    ScratchCNN,
    VisionPredictor,
    build_eurosat_transforms,
    build_vision_model,
    compare_bitemporal_predictions,
    compute_classification_metrics,
    compute_uncertainty,
    decode_predictions,
    overlay_heatmap,
)


def test_eurosat_datamodule_does_not_download_by_default(tmp_path: Path) -> None:
    spec = EuroSATDatasetSpec(root_dir=tmp_path / "eurosat", allow_download=False)
    dm = EuroSATDataModule(spec=spec)
    assert dm.is_available_locally() is False
    assert len(EUROSAT_CLASS_TO_IDX) == 10
    with pytest.raises(FileNotFoundError, match="Automatic download is disabled"):
        dm.load_dataset()

    train_idx, val_idx, test_idx = dm.create_split_indices(100)
    assert len(train_idx) == 70
    assert len(val_idx) == 15
    assert len(test_idx) == 15
    assert len(set(train_idx) | set(val_idx) | set(test_idx)) == 100

    tf = build_eurosat_transforms(image_size=64, is_train=True)
    assert tf is not None


def test_scratch_cnn_forward_and_gradcam() -> None:
    model = ScratchCNN(num_classes=10)
    dummy = torch.randn(2, 3, 64, 64)
    logits = model(dummy)
    assert logits.shape == (2, 10)

    with GradCAM(model, model.get_gradcam_target_layer()) as cam:
        heatmap, class_idx, single_logits = cam.generate(dummy[:1])
    assert heatmap.shape == (64, 64)
    assert 0 <= class_idx < 10
    assert single_logits.shape == (1, 10)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0

    blended = overlay_heatmap(np.zeros((64, 64, 3), dtype=np.uint8), heatmap)
    assert blended.shape == (64, 64, 3)
    assert blended.dtype == np.uint8


def test_resnet18_wrapper_without_pretrained_download() -> None:
    model = EuroSATResNet18(num_classes=10, pretrained=False, freeze_backbone=True)
    trainable = [name for name, p in model.backbone.named_parameters() if p.requires_grad]
    assert all(name.startswith("fc.") for name in trainable)

    model.unfreeze_layer4_and_head()
    trainable_ft = [name for name, p in model.backbone.named_parameters() if p.requires_grad]
    assert any(name.startswith("layer4.") for name in trainable_ft)

    dummy = torch.randn(1, 3, 224, 224)
    logits = model(dummy)
    assert logits.shape == (1, 10)

    with GradCAM(model, model.get_gradcam_target_layer()) as cam:
        heatmap, _, _ = cam.generate(dummy)
    assert heatmap.shape == (224, 224)

    assert isinstance(build_vision_model("scratch_cnn"), ScratchCNN)
    assert isinstance(build_vision_model("resnet18", pretrained=False), EuroSATResNet18)


def test_top3_confidence_uncertainty_and_bitemporal_comparison() -> None:
    confident_logits = torch.tensor([[6.0, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    uncertain_logits = torch.zeros((1, 10))

    confident_res = decode_predictions(confident_logits, top_k=3)[0]
    uncertain_res = decode_predictions(uncertain_logits, top_k=3)[0]

    assert len(confident_res.top_k) == 3
    assert confident_res.top_k[0].confidence >= confident_res.top_k[1].confidence
    assert confident_res.uncertainty.is_uncertain is False

    assert uncertain_res.uncertainty.is_uncertain is True
    assert len(uncertain_res.uncertainty.reasons) >= 1

    direct_unc = compute_uncertainty(torch.full((10,), 0.1))
    assert direct_unc.is_uncertain is True
    assert pytest.approx(direct_unc.normalized_entropy, rel=1e-4) == 1.0

    change = compare_bitemporal_predictions(
        confident_res,
        uncertain_res,
        date_t1="2020-06-01",
        date_t2="2025-06-01",
    )
    assert change.requires_human_review is True
    assert change.date_t1 == "2020-06-01"


def test_vision_predictor_with_gradcam_on_cpu() -> None:
    model = ScratchCNN(num_classes=10)
    predictor = VisionPredictor(model=model, device="cpu")
    dummy = torch.randn(1, 3, 64, 64)
    results = predictor.predict(dummy, include_gradcam=True)
    assert len(results) == 1
    assert len(results[0].top_k) == 3
    assert results[0].gradcam_heatmap is not None
    assert results[0].gradcam_heatmap.shape == (64, 64)


def test_f1_macro_evaluation_and_tracker() -> None:
    y_true = list(range(10)) * 2
    y_pred = list(range(10)) * 2
    report = compute_classification_metrics(y_true, y_pred)
    assert report.f1_macro == pytest.approx(1.0)
    assert report.accuracy == pytest.approx(1.0)
    assert len(report.per_class_f1) == 10
    assert len(report.confusion_matrix) == 10

    tracker = MacroF1Tracker()
    tracker.update(y_true[:10], y_pred[:10])
    tracker.update(y_true[10:], [0] * 10)
    partial_report = tracker.compute()
    assert 0.0 < partial_report.f1_macro < 1.0
