"""EuroSAT dataset interface, transforms, and DataLoader preparation.

Note:
    By design, this module does NOT trigger automatic downloads unless
    `allow_download=True` is explicitly provided by the caller during
    a dedicated data ingestion step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.config import EUROSAT_CLASSES, TerraVueConfig, get_config
from src.logging_config import get_logger

logger = get_logger("vision.dataset")

EUROSAT_CLASS_TO_IDX: Dict[str, int] = {
    name: idx for idx, name in enumerate(EUROSAT_CLASSES)
}
EUROSAT_IDX_TO_CLASS: Dict[int, str] = {
    idx: name for idx, name in enumerate(EUROSAT_CLASSES)
}


@dataclass(frozen=True)
class EuroSATDatasetSpec:
    """Specification for preparing EuroSAT data pipelines."""

    root_dir: Path
    image_size: int = 64
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    allow_download: bool = False

    def validate_ratios(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, received {total:.6f} "
                f"({self.train_ratio}, {self.val_ratio}, {self.test_ratio})."
            )


def build_eurosat_transforms(
    image_size: int = 64,
    is_train: bool = False,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Build preprocessing and augmentation transforms for EuroSAT RGB tiles.

    Satellite imagery is approximately rotation- and flip-invariant, making
    horizontal/vertical flips and 90-degree rotations well-suited for training.
    """
    ops: list[object] = [transforms.Resize((image_size, image_size))]
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(ops)


class EuroSATDataModule:
    """Structured data manager for local EuroSAT RGB datasets.

    Supports both `torchvision.datasets.EuroSAT` layouts and standard
    `ImageFolder` directories organized by the 10 EuroSAT class names.
    """

    def __init__(
        self,
        spec: EuroSATDatasetSpec | None = None,
        config: TerraVueConfig | None = None,
    ) -> None:
        cfg = config or get_config()
        self.config = cfg
        self.spec = spec or EuroSATDatasetSpec(
            root_dir=cfg.paths.raw_data_dir / "eurosat",
            image_size=cfg.vision.image_size,
            batch_size=cfg.hardware.batch_size,
            num_workers=cfg.hardware.num_workers,
            pin_memory=cfg.hardware.pin_memory and cfg.hardware.resolve_device() == "cuda",
            seed=cfg.seed,
            allow_download=False,
        )
        self.spec.validate_ratios()

    @property
    def class_names(self) -> Tuple[str, ...]:
        return EUROSAT_CLASSES

    def _find_imagefolder_root(self) -> Path | None:
        """Locate a directory containing all 10 EuroSAT class subdirectories."""
        candidates = [
            self.spec.root_dir,
            self.spec.root_dir / "2750",
            self.spec.root_dir / "eurosat" / "2750",
        ]
        for candidate in candidates:
            if candidate.is_dir() and all((candidate / cls).is_dir() for cls in EUROSAT_CLASSES):
                return candidate
        return None

    def is_available_locally(self) -> bool:
        """Return True if the 10-class EuroSAT directory structure exists on disk."""
        return self._find_imagefolder_root() is not None

    def load_dataset(self, is_train: bool = False) -> Dataset:
        """Load the local EuroSAT dataset without downloading unless permitted."""
        transform = build_eurosat_transforms(
            image_size=self.spec.image_size,
            is_train=is_train,
            mean=self.config.vision.imagenet_mean,
            std=self.config.vision.imagenet_std,
        )
        local_root = self._find_imagefolder_root()
        if local_root is not None:
            logger.info("Loading local EuroSAT ImageFolder from %s", local_root)
            return datasets.ImageFolder(root=str(local_root), transform=transform)

        if not self.spec.allow_download:
            raise FileNotFoundError(
                f"EuroSAT dataset not found under '{self.spec.root_dir}'. "
                "Automatic download is disabled by default. Place the extracted "
                "EuroSAT RGB class folders under data/raw/eurosat/2750 or enable "
                "download explicitly during the data ingestion phase."
            )

        logger.info("Downloading EuroSAT dataset to %s", self.spec.root_dir)
        return datasets.EuroSAT(
            root=str(self.spec.root_dir),
            transform=transform,
            download=True,
        )

    def create_split_indices(self, total_samples: int) -> Tuple[Sequence[int], Sequence[int], Sequence[int]]:
        """Generate reproducible train/val/test index splits."""
        generator = torch.Generator().manual_seed(self.spec.seed)
        perm = torch.randperm(total_samples, generator=generator).tolist()
        n_train = int(total_samples * self.spec.train_ratio)
        n_val = int(total_samples * self.spec.val_ratio)
        train_idx = perm[:n_train]
        val_idx = perm[n_train : n_train + n_val]
        test_idx = perm[n_train + n_val :]
        return train_idx, val_idx, test_idx

    def build_dataloaders(self) -> Dict[str, DataLoader]:
        """Build train, validation, and test DataLoaders from the local dataset."""
        base_dataset = self.load_dataset(is_train=False)
        train_dataset = self.load_dataset(is_train=True)
        train_idx, val_idx, test_idx = self.create_split_indices(len(base_dataset))

        common_kwargs = {
            "batch_size": self.spec.batch_size,
            "num_workers": self.spec.num_workers,
            "pin_memory": self.spec.pin_memory,
            "persistent_workers": self.spec.num_workers > 0,
        }
        return {
            "train": DataLoader(Subset(train_dataset, train_idx), shuffle=True, **common_kwargs),
            "val": DataLoader(Subset(base_dataset, val_idx), shuffle=False, **common_kwargs),
            "test": DataLoader(Subset(base_dataset, test_idx), shuffle=False, **common_kwargs),
        }
