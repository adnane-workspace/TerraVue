"""Centralized configuration management for TerraVue.

Loads settings from environment variables (with optional `.env` support) and
provides strongly typed defaults tuned for Windows + NVIDIA RTX 4060 (8GB VRAM).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback when dotenv is not installed
    load_dotenv = None

EUROSAT_CLASSES: Tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _resolve_path(raw: str | None, default_rel: str, root: Path) -> Path:
    if raw is None or not raw.strip():
        return (root / default_rel).resolve()
    candidate = Path(raw.strip())
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


@dataclass(frozen=True)
class PathConfig:
    """Filesystem layout for datasets, models, logs, and documentation."""

    root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    raw_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    external_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "external")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    notebooks_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "notebooks")
    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "docs")


@dataclass(frozen=True)
class HardwareConfig:
    """Compute defaults optimized for Windows and RTX 4060 8GB VRAM."""

    device: str = "auto"
    use_amp: bool = True
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True

    def resolve_device(self) -> str:
        """Return `'cuda'` when available and requested, otherwise `'cpu'`."""
        requested = self.device.strip().lower()
        if requested == "cpu":
            return "cpu"
        try:
            import torch

            if requested in {"auto", "cuda"} and torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"


@dataclass(frozen=True)
class VisionConfig:
    """Vision pipeline settings for EuroSAT classification and explainability."""

    dataset_name: str = "EuroSAT"
    class_names: Tuple[str, ...] = EUROSAT_CLASSES
    image_size: int = 64
    resnet_image_size: int = 224
    in_channels: int = 3
    top_k: int = 3
    confidence_threshold: float = 0.60
    entropy_threshold: float = 1.20
    margin_threshold: float = 0.15
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class LoggingConfig:
    """Centralized logging configuration."""

    level: str = "INFO"
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    log_filename: str = "terravue.log"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3


@dataclass(frozen=True)
class TerraVueConfig:
    """Top-level configuration container for the TerraVue platform."""

    env: str = "development"
    seed: int = 42
    paths: PathConfig = field(default_factory=PathConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_env(cls, env_file: Path | str | None = None, root: Path | None = None) -> TerraVueConfig:
        """Build configuration from environment variables and an optional `.env` file."""
        project_root = (Path(root) if root is not None else PROJECT_ROOT).resolve()
        dotenv_path = Path(env_file) if env_file is not None else project_root / ".env"

        if load_dotenv is not None and dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)

        data_dir = _resolve_path(os.getenv("TERRAVUE_DATA_DIR"), "data", project_root)
        models_dir = _resolve_path(os.getenv("TERRAVUE_MODELS_DIR"), "models", project_root)
        logs_dir = _resolve_path(os.getenv("TERRAVUE_LOGS_DIR"), "logs", project_root)

        paths = PathConfig(
            root=project_root,
            data_dir=data_dir,
            raw_data_dir=data_dir / "raw",
            processed_data_dir=data_dir / "processed",
            external_data_dir=data_dir / "external",
            models_dir=models_dir,
            logs_dir=logs_dir,
            notebooks_dir=project_root / "notebooks",
            docs_dir=project_root / "docs",
        )

        hardware = HardwareConfig(
            device=os.getenv("TERRAVUE_DEVICE", "auto"),
            use_amp=_parse_bool(os.getenv("TERRAVUE_USE_AMP"), default=True),
            batch_size=_parse_int(os.getenv("TERRAVUE_BATCH_SIZE"), default=32),
            num_workers=_parse_int(os.getenv("TERRAVUE_NUM_WORKERS"), default=4),
        )

        vision = VisionConfig(
            image_size=_parse_int(os.getenv("TERRAVUE_IMAGE_SIZE"), default=64),
            top_k=_parse_int(os.getenv("TERRAVUE_TOP_K"), default=3),
            confidence_threshold=_parse_float(
                os.getenv("TERRAVUE_CONFIDENCE_THRESHOLD"), default=0.60
            ),
            entropy_threshold=_parse_float(os.getenv("TERRAVUE_ENTROPY_THRESHOLD"), default=1.20),
            margin_threshold=_parse_float(os.getenv("TERRAVUE_MARGIN_THRESHOLD"), default=0.15),
        )

        logging_cfg = LoggingConfig(
            level=os.getenv("TERRAVUE_LOG_LEVEL", "INFO").upper(),
            log_dir=logs_dir,
        )

        return cls(
            env=os.getenv("TERRAVUE_ENV", "development"),
            seed=_parse_int(os.getenv("TERRAVUE_SEED"), default=42),
            paths=paths,
            hardware=hardware,
            vision=vision,
            logging=logging_cfg,
        )


_CONFIG_CACHE: TerraVueConfig | None = None


def get_config(reload: bool = False) -> TerraVueConfig:
    """Return the cached global `TerraVueConfig` instance."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None or reload:
        _CONFIG_CACHE = TerraVueConfig.from_env()
    return _CONFIG_CACHE


def reset_config() -> None:
    """Clear the cached configuration instance (useful in tests)."""
    global _CONFIG_CACHE
    _CONFIG_CACHE = None
