"""Tests for Ollama message preparation and streamed output handling."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from chatbot import Chatbot
from config import Settings


class FakeClient:
    """Small Ollama client substitute used by unit tests."""

    def __init__(self) -> None:
        self.last_request: dict[str, Any] = {}

    def list(self) -> dict[str, list[dict[str, str]]]:
        """Return both current and alternate SDK model fields."""
        return {
            "models": [
                {"model": "llama3.2:latest"},
                {"name": "qwen2.5:3b"},
            ]
        }

    def chat(self, **kwargs: Any) -> list[SimpleNamespace]:
        """Capture the request and return two streamed chunks."""
        self.last_request = kwargs
        return [
            SimpleNamespace(message=SimpleNamespace(content="Hello")),
            SimpleNamespace(message=SimpleNamespace(content=" world")),
        ]


class ChatbotTests(unittest.TestCase):
    """Verify model discovery, context limits, and chunk extraction."""

    def setUp(self) -> None:
        self.client = FakeClient()
        self.settings = Settings(max_history_messages=2)
        self.chatbot = Chatbot(self.settings, client=self.client)

    def test_installed_models_are_discovered(self) -> None:
        self.assertEqual(
            ["llama3.2:latest", "qwen2.5:3b"],
            self.chatbot.list_models(),
        )

    def test_stream_response_yields_all_chunks(self) -> None:
        messages = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "old reply"},
            {"role": "user", "content": "new"},
        ]

        result = "".join(self.chatbot.stream_response(messages, "test-model"))

        self.assertEqual("Hello world", result)
        self.assertEqual("test-model", self.client.last_request["model"])
        prepared = self.client.last_request["messages"]
        self.assertEqual("system", prepared[0]["role"])
        self.assertEqual(["assistant", "user"], [item["role"] for item in prepared[1:]])


if __name__ == "__main__":
    unittest.main()
