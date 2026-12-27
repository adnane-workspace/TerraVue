"""EuroSAT RGB dataset loading, stratified splitting, and PyTorch DataLoader pipeline.

Key guarantees:
    - Uses `torchvision.datasets.EuroSAT` stored under `data/raw/eurosat/`.
    - Downloads only when explicitly permitted and only if not already present locally.
    - Performs reproducible stratified 70% / 15% / 15% train/val/test splitting (seed=42).
    - Prevents data leakage by isolating training augmentations from validation/test splits.
    - Never modifies original RGB image files on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.config import EUROSAT_CLASSES, TerraVueConfig, get_config
from src.logging_config import get_logger
from src.vision.config import EuroSATConfig, IMAGENET_MEAN, IMAGENET_STD, get_eurosat_config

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
    normalization_mean: Tuple[float, float, float] = IMAGENET_MEAN
    normalization_std: Tuple[float, float, float] = IMAGENET_STD

    def validate_ratios(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, received {total:.6f} "
                f"({self.train_ratio}, {self.val_ratio}, {self.test_ratio})."
            )

    @classmethod
    def from_eurosat_config(
        cls,
        cfg: EuroSATConfig,
        allow_download: bool = False,
    ) -> EuroSATDatasetSpec:
        """Convert an `EuroSATConfig` into an `EuroSATDatasetSpec`."""
        return cls(
            root_dir=cfg.dataset_dir,
            image_size=cfg.image_height,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory and torch.cuda.is_available(),
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
            seed=cfg.random_seed,
            allow_download=allow_download,
            normalization_mean=cfg.normalization_mean,
            normalization_std=cfg.normalization_std,
        )


def find_eurosat_imagefolder_root(root_dir: Path) -> Optional[Path]:
    """Locate the extracted 10-class EuroSAT directory if already available locally."""
    root = Path(root_dir)
    candidates = [
        root / "eurosat" / "2750",  # Standard torchvision.datasets.EuroSAT layout
        root / "2750",
        root,
    ]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / cls).is_dir() for cls in EUROSAT_CLASSES):
            has_files = all(any((candidate / cls).iterdir()) for cls in EUROSAT_CLASSES)
            if has_files:
                return candidate
    return None


def is_eurosat_available(root_dir: Path) -> bool:
    """Return True if all 10 non-empty EuroSAT class folders exist locally."""
    return find_eurosat_imagefolder_root(root_dir) is not None


def download_eurosat(root_dir: Path | None = None) -> Path:
    """Download the official EuroSAT RGB dataset via `torchvision` if not already local.

    Args:
        root_dir: Target directory (defaults to `data/raw/eurosat`).

    Returns:
        Path to the verified root directory containing the dataset.

    Raises:
        RuntimeError: If downloading or extracting EuroSAT fails.
    """
    target_root = Path(root_dir) if root_dir is not None else get_eurosat_config().dataset_dir
    target_root.mkdir(parents=True, exist_ok=True)

    existing = find_eurosat_imagefolder_root(target_root)
    if existing is not None:
        logger.info("EuroSAT dataset already available at %s; skipping download.", existing)
        return target_root

    logger.info("Downloading official EuroSAT RGB dataset to %s ...", target_root)
    try:
        datasets.EuroSAT(root=str(target_root), download=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download EuroSAT RGB dataset into '{target_root}'. "
            "Check your network connection or place the extracted '2750/' folder "
            f"under '{target_root / 'eurosat'}'."
        ) from exc

    verified = find_eurosat_imagefolder_root(target_root)
    if verified is None:
        raise RuntimeError(
            f"EuroSAT download completed, but the expected 10 class directories were not found under '{target_root}'."
        )
    logger.info("EuroSAT RGB dataset verified at %s.", verified)
    return target_root


def build_eurosat_transforms(
    image_size: int | Tuple[int, int] = 64,
    is_train: bool = False,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build preprocessing and augmentation transforms for EuroSAT RGB tiles.

    Training augmentations (horizontal/vertical flips and small rotations) are
    applied ONLY when `is_train=True`. Validation and test splits remain strictly
    deterministic to prevent data leakage.
    """
    size_tuple = (image_size, image_size) if isinstance(image_size, int) else image_size
    ops: list[object] = [transforms.Resize(size_tuple)]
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


def get_train_transforms(config: EuroSATConfig | None = None) -> transforms.Compose:
    """Return training transforms with satellite-appropriate augmentations."""
    cfg = config or get_eurosat_config()
    return build_eurosat_transforms(
        image_size=cfg.image_size,
        is_train=True,
        mean=cfg.normalization_mean,
        std=cfg.normalization_std,
    )


def get_eval_transforms(config: EuroSATConfig | None = None) -> transforms.Compose:
    """Return deterministic validation/test transforms without augmentation."""
    cfg = config or get_eurosat_config()
    return build_eurosat_transforms(
        image_size=cfg.image_size,
        is_train=False,
        mean=cfg.normalization_mean,
        std=cfg.normalization_std,
    )


def load_eurosat_dataset(
    root_dir: Path | None = None,
    transform: Optional[Callable] = None,
    download: bool = False,
) -> Union[datasets.EuroSAT, datasets.ImageFolder]:
    """Load the EuroSAT RGB dataset using `torchvision.datasets.EuroSAT` when structured natively.

    Args:
        root_dir: Root directory (default `data/raw/eurosat`).
        transform: Optional torchvision transform applied on-the-fly (originals untouched).
        download: If True and dataset is absent locally, download it via torchvision.

    Returns:
        Loaded PyTorch `Dataset` instance (`EuroSAT` or `ImageFolder`).
    """
    target_root = Path(root_dir) if root_dir is not None else get_eurosat_config().dataset_dir
    torchvision_dir = target_root / "eurosat" / "2750"

    if torchvision_dir.is_dir() and all((torchvision_dir / cls).is_dir() for cls in EUROSAT_CLASSES):
        logger.debug("Loading EuroSAT via torchvision.datasets.EuroSAT from %s", target_root)
        return datasets.EuroSAT(root=str(target_root), transform=transform, download=False)

    local_root = find_eurosat_imagefolder_root(target_root)
    if local_root is not None:
        logger.debug("Loading local EuroSAT ImageFolder from %s", local_root)
        return datasets.ImageFolder(root=str(local_root), transform=transform)

    if not download:
        raise FileNotFoundError(
            f"EuroSAT dataset not found under '{target_root}'. "
            "Automatic download is disabled by default. Extract EuroSAT.zip under "
            f"'{target_root / 'eurosat'}' or pass download=True."
        )

    download_eurosat(target_root)
    return datasets.EuroSAT(root=str(target_root), transform=transform, download=False)


def create_stratified_splits(
    targets: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Create reproducible, disjoint stratified train/val/test index splits.

    Args:
        targets: Integer class label for every sample in the dataset.
        train_ratio: Fraction allocated to training (default 0.70).
        val_ratio: Fraction allocated to validation (default 0.15).
        test_ratio: Fraction allocated to testing (default 0.15).
        seed: Fixed random seed (default 42).

    Returns:
        Tuple of `(train_indices, val_indices, test_indices)`.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, received {total_ratio:.6f}.")

    y = np.asarray(targets, dtype=np.int64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("targets must be a non-empty 1D sequence of integer class indices.")

    indices = np.arange(y.size)
    temp_ratio = val_ratio + test_ratio

    train_idx, temp_idx, _, y_temp = train_test_split(
        indices,
        y,
        test_size=temp_ratio,
        stratify=y,
        random_state=seed,
    )

    relative_test_ratio = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        stratify=y_temp,
        random_state=seed,
    )

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def create_eurosat_datasets(
    config: EuroSATConfig | None = None,
    download: bool = False,
) -> Tuple[Subset, Subset, Subset]:
    """Create stratified `(train_dataset, val_dataset, test_dataset)` with isolated transforms.

    Training augmentations are attached exclusively to `train_dataset`; `val_dataset`
    and `test_dataset` use deterministic normalization only.
    """
    cfg = config or get_eurosat_config()
    train_base = load_eurosat_dataset(
        root_dir=cfg.dataset_dir,
        transform=get_train_transforms(cfg),
        download=download,
    )
    eval_base = load_eurosat_dataset(
        root_dir=cfg.dataset_dir,
        transform=get_eval_transforms(cfg),
        download=False,
    )

    targets = getattr(eval_base, "targets", None)
    if targets is None:
        raise RuntimeError("Loaded EuroSAT dataset does not expose a 'targets' attribute.")

    train_idx, val_idx, test_idx = create_stratified_splits(
        targets=targets,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.random_seed,
    )
    return (
        Subset(train_base, train_idx),
        Subset(eval_base, val_idx),
        Subset(eval_base, test_idx),
    )


def create_eurosat_dataloaders(
    config: EuroSATConfig | None = None,
    download: bool = False,
) -> Dict[str, DataLoader]:
    """Build reproducible PyTorch DataLoaders for EuroSAT train, val, and test splits."""
    cfg = config or get_eurosat_config()
    train_ds, val_ds, test_ds = create_eurosat_datasets(config=cfg, download=download)

    use_pin_memory = bool(cfg.pin_memory and torch.cuda.is_available())
    persistent = cfg.num_workers > 0
    generator = torch.Generator().manual_seed(cfg.random_seed)

    common_kwargs = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": use_pin_memory,
        "persistent_workers": persistent,
    }
    return {
        "train": DataLoader(train_ds, shuffle=True, generator=generator, **common_kwargs),
        "val": DataLoader(val_ds, shuffle=False, **common_kwargs),
        "test": DataLoader(test_ds, shuffle=False, **common_kwargs),
    }


class EuroSATDataModule:
    """Structured data manager for EuroSAT RGB datasets, stratified splits, and DataLoaders."""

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
            normalization_mean=cfg.vision.imagenet_mean,
            normalization_std=cfg.vision.imagenet_std,
        )
        self.spec.validate_ratios()

    @property
    def class_names(self) -> Tuple[str, ...]:
        return EUROSAT_CLASSES

    def _to_eurosat_config(self) -> EuroSATConfig:
        return EuroSATConfig(
            dataset_dir=self.spec.root_dir,
            batch_size=self.spec.batch_size,
            num_workers=self.spec.num_workers,
            pin_memory=self.spec.pin_memory,
            random_seed=self.spec.seed,
            image_height=self.spec.image_size,
            image_width=self.spec.image_size,
            train_ratio=self.spec.train_ratio,
            val_ratio=self.spec.val_ratio,
            test_ratio=self.spec.test_ratio,
            normalization_mean=self.spec.normalization_mean,
            normalization_std=self.spec.normalization_std,
        )

    def is_available_locally(self) -> bool:
        """Return True if the 10-class EuroSAT directory structure exists on disk."""
        return is_eurosat_available(self.spec.root_dir)

    def load_dataset(self, is_train: bool = False) -> Dataset:
        """Load the EuroSAT dataset with train or eval transforms."""
        transform = build_eurosat_transforms(
            image_size=self.spec.image_size,
            is_train=is_train,
            mean=self.spec.normalization_mean,
            std=self.spec.normalization_std,
        )
        return load_eurosat_dataset(
            root_dir=self.spec.root_dir,
            transform=transform,
            download=self.spec.allow_download,
        )

    def create_split_indices(
        self,
        targets_or_total: Union[int, Sequence[int]],
    ) -> Tuple[List[int], List[int], List[int]]:
        """Generate reproducible train/val/test index splits.

        When given a sequence of class labels (`targets`), performs stratified
        splitting via `create_stratified_splits`. When given a plain integer count
        (e.g., synthetic unit tests without labels), falls back to deterministic
        seeded permutation splitting.
        """
        if isinstance(targets_or_total, int):
            generator = torch.Generator().manual_seed(self.spec.seed)
            perm = torch.randperm(targets_or_total, generator=generator).tolist()
            n_train = int(targets_or_total * self.spec.train_ratio)
            n_val = int(targets_or_total * self.spec.val_ratio)
            return perm[:n_train], perm[n_train : n_train + n_val], perm[n_train + n_val :]

        return create_stratified_splits(
            targets=targets_or_total,
            train_ratio=self.spec.train_ratio,
            val_ratio=self.spec.val_ratio,
            test_ratio=self.spec.test_ratio,
            seed=self.spec.seed,
        )

    def build_datasets(self) -> Tuple[Subset, Subset, Subset]:
        """Build stratified `(train, val, test)` dataset subsets with isolated transforms."""
        return create_eurosat_datasets(
            config=self._to_eurosat_config(),
            download=self.spec.allow_download,
        )

    def build_dataloaders(self) -> Dict[str, DataLoader]:
        """Build stratified train, validation, and test DataLoaders."""
        return create_eurosat_dataloaders(
            config=self._to_eurosat_config(),
            download=self.spec.allow_download,
        )
