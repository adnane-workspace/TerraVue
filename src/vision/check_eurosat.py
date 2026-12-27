"""EuroSAT RGB dataset exploration, integrity validation, and DataLoader verification.

Run from the repository root:
    python -m src.vision.check_eurosat
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import EUROSAT_CLASSES
from src.vision.config import EuroSATConfig, get_eurosat_config
from src.vision.dataset import (
    create_eurosat_dataloaders,
    create_eurosat_datasets,
    download_eurosat,
    load_eurosat_dataset,
)


@dataclass(frozen=True)
class SampleImageInfo:
    """Metadata describing a sample EuroSAT image."""

    index: int
    path: str
    class_name: str
    class_index: int
    mode: str
    size: Tuple[int, int]
    channels: int
    dtype: str
    min_pixel: int
    max_pixel: int


@dataclass(frozen=True)
class EuroSATInspectionReport:
    """Actual statistics and validation results collected from the EuroSAT RGB dataset."""

    dataset_dir: Path
    total_images: int
    num_classes: int
    class_names: Tuple[str, ...]
    class_to_idx: Dict[str, int]
    class_counts: Dict[str, int]
    unique_dimensions: Tuple[Tuple[int, int], ...]
    unique_modes: Tuple[str, ...]
    unique_channels: Tuple[int, ...]
    raw_dtype: str
    pixel_min: int
    pixel_max: int
    corrupted_files: Tuple[str, ...]
    samples: Tuple[SampleImageInfo, ...]
    split_sizes: Dict[str, int]
    split_class_counts: Dict[str, Dict[str, int]]
    dataloader_batch_shapes: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]]
    validation_errors: Tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0


def inspect_eurosat_dataset(
    config: EuroSATConfig | None = None,
    allow_download: bool = True,
    num_samples: int = 5,
    dataloader_workers: int = 0,
) -> EuroSATInspectionReport:
    """Inspect every image in EuroSAT RGB and validate structure, integrity, and splits."""
    cfg = config or get_eurosat_config()
    if allow_download:
        download_eurosat(cfg.dataset_dir)

    raw_dataset = load_eurosat_dataset(root_dir=cfg.dataset_dir, transform=None, download=False)
    total_images = len(raw_dataset)
    classes = tuple(raw_dataset.classes)
    class_to_idx = dict(raw_dataset.class_to_idx)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}

    # Count images per class from dataset targets
    target_counts = Counter(int(t) for t in raw_dataset.targets)
    class_counts = {name: int(target_counts.get(idx, 0)) for name, idx in class_to_idx.items()}

    # Inspect every single image file on disk for corruption, dimensions, channels, dtype, min/max
    unique_dims: Set[Tuple[int, int]] = set()
    unique_modes: Set[str] = set()
    unique_channels: Set[int] = set()
    dtypes: Set[str] = set()
    corrupted: List[str] = []
    global_min: int | None = None
    global_max: int | None = None
    samples_info: List[SampleImageInfo] = []

    raw_samples = getattr(raw_dataset, "samples", None)
    if raw_samples is None:
        raise RuntimeError("Dataset does not expose file paths via `.samples`.")

    sample_step = max(1, total_images // max(1, num_samples))
    sample_indices = set(range(0, total_images, sample_step)[:num_samples])

    for idx, (filepath, label_idx) in enumerate(raw_samples):
        try:
            with Image.open(filepath) as img:
                img.load()
                arr = np.asarray(img)
                height, width = arr.shape[0], arr.shape[1]
                channels = arr.shape[2] if arr.ndim == 3 else 1
                img_min = int(arr.min())
                img_max = int(arr.max())

                unique_dims.add((width, height))
                unique_modes.add(img.mode)
                unique_channels.add(channels)
                dtypes.add(str(arr.dtype))

                global_min = img_min if global_min is None else min(global_min, img_min)
                global_max = img_max if global_max is None else max(global_max, img_max)

                if idx in sample_indices:
                    samples_info.append(
                        SampleImageInfo(
                            index=idx,
                            path=str(Path(filepath).relative_to(cfg.dataset_dir)),
                            class_name=idx_to_class[int(label_idx)],
                            class_index=int(label_idx),
                            mode=img.mode,
                            size=(width, height),
                            channels=channels,
                            dtype=str(arr.dtype),
                            min_pixel=img_min,
                            max_pixel=img_max,
                        )
                    )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupted.append(f"{filepath} ({exc})")

    # Verify stratified 70/15/15 datasets and class balance preservation
    train_ds, val_ds, test_ds = create_eurosat_datasets(config=cfg, download=False)
    split_sizes = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    split_class_counts: Dict[str, Dict[str, int]] = {}
    all_targets = raw_dataset.targets
    for split_name, subset in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        counts = Counter(int(all_targets[i]) for i in subset.indices)
        split_class_counts[split_name] = {
            name: int(counts.get(idx, 0)) for name, idx in class_to_idx.items()
        }

    # Verify PyTorch DataLoaders produce valid batch shapes
    loader_cfg = replace(cfg, num_workers=dataloader_workers)
    loaders = create_eurosat_dataloaders(config=loader_cfg, download=False)
    batch_shapes: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for split_name, loader in loaders.items():
        images, labels = next(iter(loader))
        batch_shapes[split_name] = (tuple(images.shape), tuple(labels.shape))

    # Validation checks
    errors: List[str] = []
    if len(classes) != 10:
        errors.append(f"Expected exactly 10 classes, found {len(classes)}.")
    if set(classes) != set(EUROSAT_CLASSES):
        errors.append(f"Class names mismatch. Expected {EUROSAT_CLASSES}, found {classes}.")
    if unique_modes != {"RGB"}:
        errors.append(f"Expected all images to be RGB, found modes: {sorted(unique_modes)}.")
    if unique_channels != {3}:
        errors.append(f"Expected 3 channels for all images, found: {sorted(unique_channels)}.")
    if unique_dims != {(64, 64)}:
        errors.append(f"Expected 64x64 image dimensions, found: {sorted(unique_dims)}.")
    if corrupted:
        errors.append(f"Found {len(corrupted)} corrupted image(s).")
    if sum(split_sizes.values()) != total_images:
        errors.append("Train/val/test split sizes do not sum to total dataset size.")

    return EuroSATInspectionReport(
        dataset_dir=cfg.dataset_dir,
        total_images=total_images,
        num_classes=len(classes),
        class_names=classes,
        class_to_idx=class_to_idx,
        class_counts=class_counts,
        unique_dimensions=tuple(sorted(unique_dims)),
        unique_modes=tuple(sorted(unique_modes)),
        unique_channels=tuple(sorted(unique_channels)),
        raw_dtype=", ".join(sorted(dtypes)) if dtypes else "unknown",
        pixel_min=global_min if global_min is not None else -1,
        pixel_max=global_max if global_max is not None else -1,
        corrupted_files=tuple(corrupted),
        samples=tuple(samples_info),
        split_sizes=split_sizes,
        split_class_counts=split_class_counts,
        dataloader_batch_shapes=batch_shapes,
        validation_errors=tuple(errors),
    )


def print_inspection_report(report: EuroSATInspectionReport) -> None:
    """Print a clean, human-readable summary of actual EuroSAT dataset properties."""
    print("=" * 72)
    print("TerraVue — EuroSAT RGB Dataset Exploration & Validation Report")
    print("=" * 72)
    print(f"Dataset Directory     : {report.dataset_dir}")
    print(f"Total Images          : {report.total_images:,}")
    print(f"Total Classes         : {report.num_classes}")
    print(f"Class Names           : {', '.join(report.class_names)}")
    print(f"Image Dimensions      : {report.unique_dimensions}")
    print(f"Image Modes           : {report.unique_modes}")
    print(f"Number of Channels    : {report.unique_channels}")
    print(f"Raw Image Data Type   : {report.raw_dtype}")
    print(f"Pixel Value Range     : [{report.pixel_min}, {report.pixel_max}]")
    print(f"Corrupted Images      : {len(report.corrupted_files)}")

    print("\n--- Class Distribution (Total & Stratified 70/15/15 Splits) ---")
    header = f"{'Idx':<4} {'Class Name':<22} {'Total':>7} {'Share':>7} {'Train':>7} {'Val':>6} {'Test':>6}"
    print(header)
    print("-" * len(header))
    for cls_name in report.class_names:
        idx = report.class_to_idx[cls_name]
        total = report.class_counts[cls_name]
        pct = 100.0 * total / report.total_images if report.total_images else 0.0
        n_tr = report.split_class_counts["train"][cls_name]
        n_va = report.split_class_counts["val"][cls_name]
        n_te = report.split_class_counts["test"][cls_name]
        print(f"{idx:<4} {cls_name:<22} {total:>7} {pct:>6.2f}% {n_tr:>7} {n_va:>6} {n_te:>6}")

    print("\n--- Split Sizes ---")
    for split_name, count in report.split_sizes.items():
        pct = 100.0 * count / report.total_images if report.total_images else 0.0
        img_shape, lbl_shape = report.dataloader_batch_shapes[split_name]
        print(
            f"  {split_name:<6}: {count:>6,} images ({pct:5.2f}%) | "
            f"Sample batch: images={img_shape}, labels={lbl_shape}"
        )

    print("\n--- Sample Image Information ---")
    for sample in report.samples:
        print(
            f"  [{sample.index:>5}] {sample.class_name:<20} (idx={sample.class_index}) | "
            f"{sample.mode} {sample.size[0]}x{sample.size[1]}x{sample.channels} | "
            f"dtype={sample.dtype} | range=[{sample.min_pixel}, {sample.max_pixel}] | "
            f"file={sample.path}"
        )

    print("\n--- Validation Status ---")
    if report.is_valid:
        print("[OK] All EuroSAT RGB integrity, schema, and DataLoader checks PASSED.")
    else:
        print("[FAILED] Validation issues detected:")
        for err in report.validation_errors:
            print(f"  - {err}")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and validate the EuroSAT RGB dataset.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download EuroSAT if it is missing locally.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes for batch verification (default: 0).",
    )
    args = parser.parse_args()

    report = inspect_eurosat_dataset(
        allow_download=not args.no_download,
        dataloader_workers=args.workers,
    )
    print_inspection_report(report)
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
