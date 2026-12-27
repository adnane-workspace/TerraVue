"""Centralized logging configuration for TerraVue.

Configures console output and rotating file logs under `logs/terravue.log`
without duplicating handlers across repeated imports or test runs.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import LoggingConfig, get_config

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
ROOT_LOGGER_NAME = "terravue"


def setup_logging(
    config: LoggingConfig | None = None,
    enable_file_handler: bool = True,
) -> logging.Logger:
    """Initialize and return the root `terravue` logger.

    Args:
        config: Optional `LoggingConfig`. Defaults to the active global config.
        enable_file_handler: When True, writes rotating logs to disk.

    Returns:
        Configured `logging.Logger` instance for the `terravue` namespace.
    """
    cfg = config or get_config().logging
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    level = getattr(logging, cfg.level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate log entries on re-initialization.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if enable_file_handler:
        log_dir = Path(cfg.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / cfg.log_filename
        file_handler = RotatingFileHandler(
            filename=log_file,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger under `terravue`."""
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not root.handlers:
        setup_logging()
    if name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
