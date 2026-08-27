"""Validation, logging, serialization, and artifact helpers."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import SETTINGS


SYMBOL_PATTERN = re.compile(r"^[A-Z0-9&.-]{1,24}$")


class StockPredictorError(RuntimeError):
    """Base exception for expected application failures."""


class DataDownloadError(StockPredictorError):
    """Raised when market data cannot be downloaded or normalized."""


class InsufficientDataError(StockPredictorError):
    """Raised when indicator or model training data is too short."""


class ModelNotTrainedError(StockPredictorError):
    """Raised when a prediction is requested without an artifact."""


def configure_logging() -> None:
    """Configure file and console logging exactly once."""
    SETTINGS.prepare_directories()
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    resolved_path = SETTINGS.log_path.resolve()
    has_file_handler = any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == resolved_path
        for handler in root_logger.handlers
    )
    if not has_file_handler:
        file_handler = logging.FileHandler(
            SETTINGS.log_path,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    has_console = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)


def normalize_symbol(symbol: str) -> str:
    """Validate a Yahoo Finance symbol and default Indian equities to NSE."""
    normalized = symbol.strip().upper()
    if not normalized:
        raise ValueError("Stock symbol cannot be empty.")
    if "." not in normalized:
        normalized = f"{normalized}.NS"
    if not SYMBOL_PATTERN.fullmatch(normalized):
        raise ValueError(
            "Invalid symbol. Use values such as RELIANCE.NS or TCS.NS."
        )
    if not normalized.endswith(".NS"):
        raise ValueError("This project supports NSE symbols ending in .NS.")
    return normalized


def artifact_path(symbol: str) -> Path:
    """Return a filesystem-safe artifact path for a symbol."""
    safe_name = re.sub(r"[^A-Z0-9]+", "_", normalize_symbol(symbol)).strip("_")
    return SETTINGS.model_directory / f"{safe_name}.joblib"


def adaptive_artifact_path(symbol: str) -> Path:
    """Return the separate 15-minute online-learning artifact path."""
    safe_name = re.sub(r"[^A-Z0-9]+", "_", normalize_symbol(symbol)).strip("_")
    return SETTINGS.model_directory / f"{safe_name}_adaptive_15m.joblib"


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_safe(value: Any) -> Any:
    """Convert NumPy values and arrays into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write formatted JSON metadata."""
    path.write_text(
        json.dumps(json_safe(value), indent=2),
        encoding="utf-8",
    )
