"""Pytest suite validating the EuroSAT RGB dataset, stratified splits, and DataLoaders."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
import torch
from torchvision import transforms

from src.config import EUROSAT_CLASSES
from src.vision.config import EuroSATConfig, get_eurosat_config
from src.vision.dataset import (
    create_eurosat_dataloaders,
    create_eurosat_datasets,
    create_stratified_splits,
    get_eval_transforms,
    get_train_transforms,
    is_eurosat_available,
    load_eurosat_dataset,
)


def _require_local_eurosat() -> EuroSATConfig:
    cfg = get_eurosat_config()
    if not is_eurosat_available(cfg.dataset_dir):
        pytest.skip(f"EuroSAT RGB dataset not found under {cfg.dataset_dir}")
    return cfg


def test_eurosat_config_defaults_and_validation() -> None:
    cfg = get_eurosat_config()
    assert cfg.dataset_dir.name == "eurosat"
    assert cfg.image_size == (64, 64)
    assert cfg.num_channels == 3
    assert cfg.num_classes == 10
    assert cfg.random_seed == 42
    assert cfg.train_ratio == pytest.approx(0.70)
    assert cfg.val_ratio == pytest.approx(0.15)
    assert cfg.test_ratio == pytest.approx(0.15)

    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        EuroSATConfig(train_ratio=0.80, val_ratio=0.15, test_ratio=0.15)


def test_eurosat_dataset_loading_and_ten_classes() -> None:
    cfg = _require_local_eurosat()
    dataset = load_eurosat_dataset(root_dir=cfg.dataset_dir, transform=None, download=False)

    assert len(dataset) == 27000
    assert len(dataset.classes) == 10
    assert tuple(dataset.classes) == EUROSAT_CLASSES
    assert set(dataset.class_to_idx.values()) == set(range(10))


def test_eurosat_image_tensor_shape_and_label_validity() -> None:
    cfg = _require_local_eurosat()
    train_ds, val_ds, test_ds = create_eurosat_datasets(config=cfg, download=False)

    for ds in (train_ds, val_ds, test_ds):
        image, label = ds[0]
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 64, 64)
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()
        assert isinstance(label, int)
        assert 0 <= label < 10


def test_eurosat_stratified_splitting_and_class_distribution_preservation() -> None:
    cfg = _require_local_eurosat()
    raw_ds = load_eurosat_dataset(root_dir=cfg.dataset_dir, transform=None, download=False)
    targets = raw_ds.targets

    train_a, val_a, test_a = create_stratified_splits(
        targets=targets,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    train_b, val_b, test_b = create_stratified_splits(
        targets=targets,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    # Exact reproducibility with seed=42
    assert train_a == train_b
    assert val_a == val_b
    assert test_a == test_b

    # Strict disjointness (no data leakage) and full coverage
    set_tr, set_va, set_te = set(train_a), set(val_a), set(test_a)
    assert set_tr.isdisjoint(set_va)
    assert set_tr.isdisjoint(set_te)
    assert set_va.isdisjoint(set_te)
    assert len(set_tr) + len(set_va) + len(set_te) == len(targets)

    # Exact 70 / 15 / 15 overall split sizes
    assert len(train_a) == int(round(len(targets) * 0.70))
    assert len(val_a) == int(round(len(targets) * 0.15))
    assert len(test_a) == int(round(len(targets) * 0.15))

    # Class distribution preserved across every single class
    total_counts = Counter(int(t) for t in targets)
    train_counts = Counter(int(targets[i]) for i in train_a)
    val_counts = Counter(int(targets[i]) for i in val_a)
    test_counts = Counter(int(targets[i]) for i in test_a)

    for cls_idx, total_c in total_counts.items():
        assert train_counts[cls_idx] / total_c == pytest.approx(0.70, abs=0.005)
        assert val_counts[cls_idx] / total_c == pytest.approx(0.15, abs=0.005)
        assert test_counts[cls_idx] / total_c == pytest.approx(0.15, abs=0.005)


def test_no_training_augmentation_on_val_or_test() -> None:
    cfg = _require_local_eurosat()
    train_tf = get_train_transforms(cfg)
    eval_tf = get_eval_transforms(cfg)

    random_ops = (
        transforms.RandomHorizontalFlip,
        transforms.RandomVerticalFlip,
        transforms.RandomRotation,
    )
    assert any(isinstance(op, random_ops) for op in train_tf.transforms)
    assert not any(isinstance(op, random_ops) for op in eval_tf.transforms)

    _, val_ds, test_ds = create_eurosat_datasets(config=cfg, download=False)
    val_img_1, val_lbl_1 = val_ds[0]
    val_img_2, val_lbl_2 = val_ds[0]
    assert val_lbl_1 == val_lbl_2
    assert torch.equal(val_img_1, val_img_2)

    test_img_1, test_lbl_1 = test_ds[0]
    test_img_2, test_lbl_2 = test_ds[0]
    assert test_lbl_1 == test_lbl_2
    assert torch.equal(test_img_1, test_img_2)


def test_eurosat_dataloaders_batch_dimensions() -> None:
    cfg = _require_local_eurosat()
    loader_cfg = replace(cfg, batch_size=32, num_workers=0)
    loaders = create_eurosat_dataloaders(config=loader_cfg, download=False)

    assert set(loaders.keys()) == {"train", "val", "test"}
    for split_name, loader in loaders.items():
        images, labels = next(iter(loader))
        assert images.shape == (32, 3, 64, 64), f"Unexpected shape in {split_name} loader"
        assert images.dtype == torch.float32
        assert labels.shape == (32,)
        assert int(labels.min()) >= 0
        assert int(labels.max()) < 10
