"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def _get_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable with a safe fallback."""
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings for the local chatbot."""

    app_name: str = os.getenv("APP_NAME", "Local AI Chat")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    default_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    database_path: Path = Path(
        os.getenv("CHAT_DATABASE_PATH", str(BASE_DIR / "data" / "chats.db"))
    )
    log_path: Path = Path(
        os.getenv("CHAT_LOG_PATH", str(BASE_DIR / "logs" / "app.log"))
    )
    request_timeout: int = _get_int("OLLAMA_TIMEOUT", 300)
    max_prompt_chars: int = _get_int("MAX_PROMPT_CHARS", 20_000)
    max_history_messages: int = _get_int("MAX_HISTORY_MESSAGES", 40)
    temperature: float = _get_float("OLLAMA_TEMPERATURE", 0.7)
    system_prompt: str = os.getenv(
        "SYSTEM_PROMPT",
        "You are a helpful, accurate, and concise local AI assistant.",
    )

    def prepare_directories(self) -> None:
        """Create directories used for persistent data and logs."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)


def configure_logging(settings: Settings) -> None:
    """Configure application-wide file and console logging."""
    settings.prepare_directories()
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    resolved_log_path = settings.log_path.resolve()
    has_file_handler = any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == resolved_log_path
        for handler in root_logger.handlers
    )
    if not has_file_handler:
        file_handler = logging.FileHandler(
            settings.log_path,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    has_console_handler = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)


SETTINGS = Settings()
