"""Tests for tokenization and the custom Transformer."""

from __future__ import annotations

import unittest

import torch

from config import ModelConfig
from model import ByteTokenizer, ChatTransformer


class TokenizerTests(unittest.TestCase):
    """Verify lossless text and supervised answer masking."""

    def setUp(self) -> None:
        self.tokenizer = ByteTokenizer()

    def test_unicode_round_trip(self) -> None:
        text = "Hello, local model."
        self.assertEqual(text, self.tokenizer.decode(self.tokenizer.encode_text(text)))

    def test_training_labels_only_cover_final_answer(self) -> None:
        messages = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
        input_ids, labels = self.tokenizer.training_pair(messages, 128)

        self.assertEqual(len(input_ids), len(labels))
        self.assertIn(-100, labels)
        supervised = [token for token in labels if token != -100]
        self.assertEqual("Answer", self.tokenizer.decode(supervised))


class TransformerTests(unittest.TestCase):
    """Run a small forward and backward pass."""

    def test_forward_loss_and_gradients(self) -> None:
        config = ModelConfig(
            max_seq_len=32,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            dropout=0.0,
        )
        model = ChatTransformer(config)
        input_ids = torch.tensor([[1, 4, 70, 71, 2]], dtype=torch.long)
        labels = torch.tensor([[-100, -100, 71, 2, -100]], dtype=torch.long)

        logits, loss = model(input_ids, labels)

        self.assertEqual((1, 5, config.vocab_size), tuple(logits.shape))
        self.assertIsNotNone(loss)
        assert loss is not None
        loss.backward()
        self.assertIsNotNone(model.token_embedding.weight.grad)


if __name__ == "__main__":
    unittest.main()
