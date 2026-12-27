"""TerraVue: AI-powered territorial analysis assistant.

Provides modular packages for satellite computer vision, NLP, RAG,
agent orchestration, geospatial processing, and explainable reporting.
"""

from src.config import TerraVueConfig, get_config
from src.logging_config import get_logger, setup_logging

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TerraVueConfig",
    "get_config",
    "setup_logging",
    "get_logger",
]
