"""Shared Pytest fixtures for TerraVue."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, reset_config


@pytest.fixture(autouse=True)
def _reset_global_config() -> None:
    """Ensure every test starts with a fresh configuration cache."""
    reset_config()
    yield
    reset_config()


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT
