"""Tests for user input and export helpers."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from utils.helpers import (
    estimate_tokens,
    export_chat_markdown,
    export_chat_txt,
    truncate_title,
    validate_user_input,
)


@dataclass
class ExampleMessage:
    """Minimal message used by export tests."""

    role: str
    message: str
    timestamp: str


class HelperTests(unittest.TestCase):
    """Verify deterministic helper behavior."""

    def test_input_is_trimmed(self) -> None:
        self.assertEqual("hello", validate_user_input("  hello  ", 100))

    def test_empty_and_oversized_input_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_user_input("   ", 100)
        with self.assertRaises(ValueError):
            validate_user_input("abcdef", 5)

    def test_token_estimate_and_title_are_compact(self) -> None:
        self.assertGreater(estimate_tokens("A useful sentence."), 0)
        self.assertEqual("Short title", truncate_title("Short   title"))
        self.assertTrue(truncate_title("x" * 100, 20).endswith("..."))

    def test_exports_include_roles_and_content(self) -> None:
        messages = [
            ExampleMessage(
                role="user",
                message="Hello",
                timestamp="2026-06-15T00:00:00+00:00",
            ),
            ExampleMessage(
                role="assistant",
                message="Hi!",
                timestamp="2026-06-15T00:00:01+00:00",
            ),
        ]

        text_export = export_chat_txt(messages)
        markdown_export = export_chat_markdown(messages)

        self.assertIn("USER", text_export)
        self.assertIn("Hi!", text_export)
        self.assertIn("## You", markdown_export)
        self.assertIn("## Assistant", markdown_export)


if __name__ == "__main__":
    unittest.main()
