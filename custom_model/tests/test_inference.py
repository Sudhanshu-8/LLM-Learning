"""Tests for reliable local dataset-assisted responses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from inference import DatasetMemory, LocalChatbot
from model import GenerationSettings


class DatasetMemoryTests(unittest.TestCase):
    """Verify exact, fuzzy, and unknown prompt handling."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.dataset_path = (
            Path(self.temporary_directory.name) / "training.jsonl"
        )
        records = [
            {
                "messages": [
                    {"role": "user", "content": "Hello!"},
                    {"role": "assistant", "content": "Hello there."},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is Python?"},
                    {
                        "role": "assistant",
                        "content": "Python is a programming language.",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is JSON?"},
                    {
                        "role": "assistant",
                        "content": "JSON is a structured text format.",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is JSONL?"},
                    {
                        "role": "assistant",
                        "content": "JSONL stores one JSON value per line.",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is an API?"},
                    {
                        "role": "assistant",
                        "content": "An API is a software interface.",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Explain a Python list."},
                    {
                        "role": "assistant",
                        "content": "A Python list is an ordered collection.",
                    },
                ]
            },
        ]
        with self.dataset_path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record) + "\n")
        self.memory = DatasetMemory(self.dataset_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_exact_match_ignores_case_and_punctuation(self) -> None:
        self.assertEqual(
            "Hello there.",
            self.memory.find_response("  HELLO  "),
        )

    def test_high_confidence_typo_can_match(self) -> None:
        self.assertEqual(
            "Python is a programming language.",
            self.memory.find_response("What is Pythn?"),
        )

    def test_short_topic_name_matches_definition(self) -> None:
        self.assertEqual(
            "Python is a programming language.",
            self.memory.find_response("Python"),
        )
        self.assertEqual(
            "JSON is a structured text format.",
            self.memory.find_response("JSON"),
        )
        self.assertEqual(
            "An API is a software interface.",
            self.memory.find_response("API"),
        )

    def test_bare_topic_prompt_still_matches_when_dataset_has_duplicates(
        self,
    ) -> None:
        self.assertEqual(
            "Python is a programming language.",
            self.memory.find_response("python"),
        )

    def test_topic_intent_prefix_is_optional(self) -> None:
        self.assertEqual(
            "JSON is a structured text format.",
            self.memory.find_response("Tell me about JSON"),
        )
        self.assertEqual(
            "A Python list is an ordered collection.",
            self.memory.find_response("list"),
        )

    def test_topic_names_do_not_confuse_json_and_jsonl(self) -> None:
        self.assertEqual(
            "JSON is a structured text format.",
            self.memory.find_response("JSON"),
        )
        self.assertEqual(
            "JSONL stores one JSON value per line.",
            self.memory.find_response("JSONL"),
        )

    def test_unknown_or_very_short_prompt_does_not_guess(self) -> None:
        self.assertIsNone(self.memory.find_response("hi"))
        self.assertIsNone(
            self.memory.find_response("How should I repair a bicycle chain?")
        )


class StreamResponseTests(unittest.TestCase):
    """Verify contextual generation uses the full recent message history."""

    def test_stream_response_uses_generation_when_memory_misses(self) -> None:
        chatbot = object.__new__(LocalChatbot)
        chatbot.memory = SimpleNamespace(find_response=lambda _prompt: None)

        seen_messages: list[dict[str, str]] = []

        def fake_stream_model_response(messages, settings):
            seen_messages.extend(messages)
            self.assertIsInstance(settings, GenerationSettings)
            yield "contextual reply"

        chatbot.stream_model_response = fake_stream_model_response

        output = "".join(
            chatbot.stream_response(
                [
                    {"role": "system", "content": "You are Nova."},
                    {"role": "user", "content": "What is Python?"},
                    {
                        "role": "assistant",
                        "content": "Python is a programming language.",
                    },
                    {"role": "user", "content": "How do I learn it?"},
                ],
                GenerationSettings(max_new_tokens=32, temperature=0.8, top_k=40),
            )
        )

        self.assertEqual("contextual reply", output)
        self.assertEqual(4, len(seen_messages))
        self.assertEqual("How do I learn it?", seen_messages[-1]["content"])

    def test_stream_response_prefers_dataset_memory_match(self) -> None:
        chatbot = object.__new__(LocalChatbot)
        chatbot.memory = SimpleNamespace(
            find_response=lambda prompt: "Remembered answer"
        )

        def fail_stream_model_response(*args, **kwargs):
            raise AssertionError("model generation should not run on memory hit")

        chatbot.stream_model_response = fail_stream_model_response

        output = "".join(
            chatbot.stream_response(
                [
                    {"role": "system", "content": "You are Nova."},
                    {"role": "user", "content": "What is Python?"},
                ],
                GenerationSettings(max_new_tokens=32, temperature=0.8, top_k=40),
            )
        )

        self.assertEqual("Remembered answer", output)


if __name__ == "__main__":
    unittest.main()
