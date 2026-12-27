"""Centralized configuration for the TerraVue Vision & EuroSAT data pipeline.

Provides an easily editable `EuroSATConfig` dataclass integrated with the
project-wide `TerraVueConfig` (`src/config.py`) and tuned for Windows + NVIDIA
RTX 4060 (8GB VRAM).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from src.config import EUROSAT_CLASSES, PROJECT_ROOT, TerraVueConfig, get_config

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EuroSATConfig:
    """Configuration for EuroSAT RGB dataset loading, splitting, and DataLoaders."""

    dataset_dir: Path = PROJECT_ROOT / "data" / "raw" / "eurosat"
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    random_seed: int = 42
    image_height: int = 64
    image_width: int = 64
    num_channels: int = 3
    num_classes: int = 10
    class_names: Tuple[str, ...] = EUROSAT_CLASSES
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    normalization_mean: Tuple[float, float, float] = IMAGENET_MEAN
    normalization_std: Tuple[float, float, float] = IMAGENET_STD

    def __post_init__(self) -> None:
        self.validate()

    @property
    def image_size(self) -> Tuple[int, int]:
        """Expected `(height, width)` spatial dimensions."""
        return (self.image_height, self.image_width)

    def validate(self) -> None:
        """Validate configuration invariants."""
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.6f} "
                f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})."
            )
        if any(r <= 0.0 for r in (self.train_ratio, self.val_ratio, self.test_ratio)):
            raise ValueError("All split ratios (train, val, test) must be strictly positive.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError(
                f"Image dimensions must be positive, got ({self.image_height}, {self.image_width})."
            )
        if self.num_channels != 3:
            raise ValueError(f"EuroSAT RGB requires 3 channels, got {self.num_channels}.")
        if self.num_classes != len(self.class_names):
            raise ValueError(
                f"num_classes ({self.num_classes}) must match len(class_names) ({len(self.class_names)})."
            )
        if len(self.normalization_mean) != 3 or len(self.normalization_std) != 3:
            raise ValueError("Normalization mean and std must each have 3 RGB values.")

    @classmethod
    def from_global_config(cls, config: TerraVueConfig | None = None) -> EuroSATConfig:
        """Build `EuroSATConfig` inheriting global project paths and hardware settings."""
        cfg = config or get_config()
        return cls(
            dataset_dir=cfg.paths.raw_data_dir / "eurosat",
            batch_size=cfg.hardware.batch_size,
            num_workers=cfg.hardware.num_workers,
            pin_memory=cfg.hardware.pin_memory,
            random_seed=cfg.seed,
            image_height=cfg.vision.image_size,
            image_width=cfg.vision.image_size,
            num_channels=cfg.vision.in_channels,
            num_classes=cfg.vision.num_classes,
            class_names=cfg.vision.class_names,
            normalization_mean=cfg.vision.imagenet_mean,
            normalization_std=cfg.vision.imagenet_std,
        )


def get_eurosat_config(config: TerraVueConfig | None = None) -> EuroSATConfig:
    """Convenience accessor for the default `EuroSATConfig`."""
    return EuroSATConfig.from_global_config(config=config)
