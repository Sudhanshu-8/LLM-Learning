"""Small formatting, validation, estimation, and export helpers."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Protocol, Sequence


class ExportableMessage(Protocol):
    """Shape required by the chat export helpers."""

    role: str
    message: str
    timestamp: str


def validate_user_input(prompt: str, max_chars: int) -> str:
    """Normalize and validate a user prompt."""
    normalized = prompt.strip()
    if not normalized:
        raise ValueError("Please enter a message.")
    if len(normalized) > max_chars:
        raise ValueError(
            f"Message is too long ({len(normalized):,} characters). "
            f"The limit is {max_chars:,}."
        )
    if "\x00" in normalized:
        raise ValueError("The message contains an unsupported null character.")
    return normalized


def estimate_tokens(text: str) -> int:
    """Estimate tokens without loading a model-specific tokenizer."""
    if not text:
        return 0
    word_like = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    character_estimate = math.ceil(len(text) / 4)
    return max(1, round((len(word_like) + character_estimate) / 2))


def truncate_title(text: str, max_length: int = 42) -> str:
    """Create a compact, single-line title from a first prompt."""
    title = re.sub(r"\s+", " ", text).strip()
    if len(title) <= max_length:
        return title
    return f"{title[: max_length - 3].rstrip()}..."


def format_timestamp(timestamp: str) -> str:
    """Format an ISO timestamp in the computer's local timezone."""
    try:
        parsed = datetime.fromisoformat(timestamp)
        return parsed.astimezone().strftime("%d %b %Y, %I:%M %p")
    except (ValueError, TypeError):
        return timestamp


def export_chat_txt(messages: Sequence[ExportableMessage]) -> str:
    """Serialize a conversation as readable plain text."""
    sections = ["LOCAL AI CHAT EXPORT", "=" * 24, ""]
    for item in messages:
        role = item.role.upper()
        sections.extend(
            [
                f"{role} | {format_timestamp(item.timestamp)}",
                item.message,
                "",
            ]
        )
    return "\n".join(sections).rstrip() + "\n"


def export_chat_markdown(messages: Sequence[ExportableMessage]) -> str:
    """Serialize a conversation as Markdown."""
    sections = ["# Local AI Chat Export", ""]
    for item in messages:
        role = "You" if item.role == "user" else item.role.title()
        sections.extend(
            [
                f"## {role}",
                "",
                f"*{format_timestamp(item.timestamp)}*",
                "",
                item.message,
                "",
            ]
        )
    return "\n".join(sections).rstrip() + "\n"
