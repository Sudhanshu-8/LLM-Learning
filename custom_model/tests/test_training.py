"""Tests for dataset validation and batch padding."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from model import ByteTokenizer
from train import ConversationDataset, collate_batch


class TrainingDataTests(unittest.TestCase):
    """Exercise JSONL loading without running a full training job."""

    def test_dataset_loads_and_collates(self) -> None:
        records = [
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Bye"},
                    {"role": "assistant", "content": "Goodbye"},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "data.jsonl"
            with path.open("w", encoding="utf-8") as output:
                for record in records:
                    output.write(json.dumps(record) + "\n")

            dataset = ConversationDataset(path, ByteTokenizer(), 128)
            input_ids, labels = collate_batch([dataset[0], dataset[1]])

        self.assertEqual(2, len(dataset))
        self.assertEqual(input_ids.shape, labels.shape)
        self.assertEqual(2, input_ids.shape[0])


if __name__ == "__main__":
    unittest.main()
