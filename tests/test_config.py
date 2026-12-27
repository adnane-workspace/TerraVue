"""Tests for centralized TerraVue configuration and logging setup."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import EUROSAT_CLASSES, LoggingConfig, TerraVueConfig, get_config
from src.logging_config import get_logger, setup_logging


def test_default_config_values(project_root: Path) -> None:
    cfg = get_config(reload=True)
    assert cfg.paths.root == project_root
    assert cfg.paths.raw_data_dir == project_root / "data" / "raw"
    assert cfg.paths.processed_data_dir == project_root / "data" / "processed"
    assert cfg.paths.external_data_dir == project_root / "data" / "external"
    assert cfg.vision.num_classes == 10
    assert cfg.vision.class_names == EUROSAT_CLASSES
    assert cfg.vision.top_k == 3
    assert cfg.hardware.use_amp is True
    assert cfg.hardware.batch_size > 0


def test_config_respects_environment_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TERRAVUE_ENV", "testing")
    monkeypatch.setenv("TERRAVUE_BATCH_SIZE", "16")
    monkeypatch.setenv("TERRAVUE_DEVICE", "cpu")
    monkeypatch.setenv("TERRAVUE_CONFIDENCE_THRESHOLD", "0.75")
    monkeypatch.setenv("TERRAVUE_LOGS_DIR", str(tmp_path / "custom_logs"))

    cfg = TerraVueConfig.from_env(env_file=tmp_path / "nonexistent.env", root=tmp_path)
    assert cfg.env == "testing"
    assert cfg.hardware.batch_size == 16
    assert cfg.hardware.resolve_device() == "cpu"
    assert cfg.vision.confidence_threshold == 0.75
    assert cfg.logging.log_dir == (tmp_path / "custom_logs").resolve()


def test_logging_creates_file_and_avoids_duplicate_handlers(tmp_path: Path) -> None:
    log_cfg = LoggingConfig(level="DEBUG", log_dir=tmp_path, log_filename="test_terravue.log")
    logger_first = setup_logging(config=log_cfg, enable_file_handler=True)
    handler_count_first = len(logger_first.handlers)

    logger_second = setup_logging(config=log_cfg, enable_file_handler=True)
    assert len(logger_second.handlers) == handler_count_first == 2

    child = get_logger("tests.sample")
    child.info("TerraVue logging verification message")

    for handler in logger_second.handlers:
        handler.flush()

    log_file = tmp_path / "test_terravue.log"
    assert log_file.is_file()
    assert "TerraVue logging verification message" in log_file.read_text(encoding="utf-8")

    # Clean up file handlers before tmp_path teardown on Windows.
    for handler in list(logger_second.handlers):
        logger_second.removeHandler(handler)
        handler.close()
    assert logging.getLogger("terravue").handlers == []
