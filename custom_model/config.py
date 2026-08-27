"""Configuration for the from-scratch local chatbot."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture settings saved inside every model checkpoint."""

    vocab_size: int = 262
    max_seq_len: int = 384
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 768
    dropout: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        """Build configuration from checkpoint metadata."""
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in allowed})


MODEL_PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(),
    "small": ModelConfig(
        max_seq_len=512,
        d_model=256,
        n_heads=8,
        n_layers=6,
        d_ff=1024,
    ),
}


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Paths and inference defaults for the application."""

    app_name: str = "My Local Chatbot"
    checkpoint_path: Path = Path(
        os.getenv(
            "CHATBOT_CHECKPOINT",
            str(ROOT_DIR / "checkpoints" / "chatbot.pt"),
        )
    )
    database_path: Path = Path(
        os.getenv(
            "CHATBOT_DATABASE",
            str(ROOT_DIR / "data" / "chats.db"),
        )
    )
    dataset_path: Path = Path(
        os.getenv(
            "CHATBOT_DATASET",
            str(ROOT_DIR / "data" / "training_data.jsonl"),
        )
    )
    max_prompt_chars: int = 2_000
    default_max_new_tokens: int = 160
    default_temperature: float = 0.8
    default_top_k: int = 40
    system_prompt: str = (
        "You are Nova, a friendly local assistant. Give clear, concise, "
        "honest answers. Say when you do not know something."
    )

    def prepare_directories(self) -> None:
        """Create writable runtime directories."""
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)


APP_CONFIG = AppConfig()
