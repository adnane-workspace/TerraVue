"""Tests verifying TerraVue's directory layout, required files, and module imports."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

REQUIRED_DIRECTORIES = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src/vision",
    "src/nlp",
    "src/rag",
    "src/agent",
    "src/geospatial",
    "src/reports",
    "models",
    "tests",
    "docs",
    "scripts",
]

REQUIRED_FILES = [
    "requirements.txt",
    "README.md",
    ".gitignore",
    ".env.example",
    "pyproject.toml",
    "scripts/verify_env.py",
    "src/config.py",
    "src/logging_config.py",
    "src/vision/config.py",
    "src/vision/dataset.py",
    "src/vision/check_eurosat.py",
    "src/vision/scratch_cnn.py",
    "src/vision/resnet18.py",
    "src/vision/explainability.py",
    "src/vision/inference.py",
    "src/vision/metrics.py",
    "src/vision/change_detection.py",
    "src/vision/review_gate.py",
    "src/vision/validation.py",
    "src/vision/service.py",
    "notebooks/01_dataset_exploration.ipynb",
]

REQUIRED_PACKAGES = [
    "src",
    "src.config",
    "src.logging_config",
    "src.vision",
    "src.nlp",
    "src.rag",
    "src.agent",
    "src.geospatial",
    "src.reports",
]


@pytest.mark.parametrize("relative_dir", REQUIRED_DIRECTORIES)
def test_required_directories_exist(project_root: Path, relative_dir: str) -> None:
    target = project_root / relative_dir
    assert target.is_dir(), f"Missing required directory: {relative_dir}"


@pytest.mark.parametrize("relative_file", REQUIRED_FILES)
def test_required_files_exist(project_root: Path, relative_file: str) -> None:
    target = project_root / relative_file
    assert target.is_file(), f"Missing required file: {relative_file}"


@pytest.mark.parametrize("module_name", REQUIRED_PACKAGES)
def test_core_packages_are_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None
