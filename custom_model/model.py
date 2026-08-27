"""A small decoder-only Transformer and fixed byte-level tokenizer."""

from __future__ import annotations

import codecs
import math
from dataclasses import dataclass
from typing import Final, Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import ModelConfig


PAD_ID: Final = 0
BOS_ID: Final = 1
EOS_ID: Final = 2
SYSTEM_ID: Final = 3
USER_ID: Final = 4
ASSISTANT_ID: Final = 5
BYTE_OFFSET: Final = 6
VOCAB_SIZE: Final = 262

ROLE_TOKEN_IDS: Final = {
    "system": SYSTEM_ID,
    "user": USER_ID,
    "assistant": ASSISTANT_ID,
}


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer with six reserved control tokens."""

    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID
    assistant_id = ASSISTANT_ID

    def encode_text(self, text: str) -> list[int]:
        """Encode arbitrary Unicode text without an external vocabulary."""
        return [byte + BYTE_OFFSET for byte in text.encode("utf-8")]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode byte tokens and ignore reserved control tokens."""
        raw_bytes = bytes(
            token_id - BYTE_OFFSET
            for token_id in token_ids
            if BYTE_OFFSET <= token_id < VOCAB_SIZE
        )
        return raw_bytes.decode("utf-8", errors="replace")

    def encode_messages(
        self,
        messages: Sequence[dict[str, str]],
        add_generation_prompt: bool = False,
    ) -> list[int]:
        """Serialize role-tagged messages into one causal token sequence."""
        token_ids = [BOS_ID]
        for message in messages:
            role = message.get("role", "").strip().lower()
            content = message.get("content", "").strip()
            if role not in ROLE_TOKEN_IDS or not content:
                continue
            token_ids.append(ROLE_TOKEN_IDS[role])
            token_ids.extend(self.encode_text(content))
            token_ids.append(EOS_ID)

        if add_generation_prompt:
            token_ids.append(ASSISTANT_ID)
        return token_ids

    def training_pair(
        self,
        messages: Sequence[dict[str, str]],
        max_seq_len: int,
    ) -> tuple[list[int], list[int]]:
        """Create causal inputs with loss only on the final assistant answer."""
        final_assistant_index = max(
            (
                index
                for index, message in enumerate(messages)
                if message.get("role") == "assistant"
            ),
            default=-1,
        )
        if final_assistant_index < 0:
            raise ValueError("Each example needs an assistant response.")

        prefix = self.encode_messages(messages[:final_assistant_index])
        answer = messages[final_assistant_index].get("content", "").strip()
        full_sequence = (
            prefix
            + [ASSISTANT_ID]
            + self.encode_text(answer)
            + [EOS_ID]
        )

        if len(full_sequence) > max_seq_len + 1:
            overflow = len(full_sequence) - (max_seq_len + 1)
            removable_prefix = max(0, len(prefix) - 2)
            trim = min(overflow, removable_prefix)
            prefix = [BOS_ID] + prefix[1 + trim :]
            full_sequence = (
                prefix
                + [ASSISTANT_ID]
                + self.encode_text(answer)
                + [EOS_ID]
            )
            full_sequence = full_sequence[: max_seq_len + 1]
            if full_sequence[-1] != EOS_ID:
                full_sequence[-1] = EOS_ID

        assistant_position = len(prefix)
        input_ids = full_sequence[:-1]
        labels = full_sequence[1:]
        labels[:assistant_position] = [-100] * assistant_position
        return input_ids, labels

    def incremental_decoder(self) -> codecs.IncrementalDecoder:
        """Return a decoder suitable for token-by-token generation."""
        return codecs.getincrementaldecoder("utf-8")(errors="ignore")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        inputs: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply masked self-attention."""
        length = inputs.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, device=inputs.device, dtype=torch.bool),
            diagonal=1,
        )
        attended, _ = self.attention(
            inputs,
            inputs,
            inputs,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        return self.dropout(attended)


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer decoder block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        inputs: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Run attention and feed-forward residual branches."""
        inputs = inputs + self.attention(
            self.attention_norm(inputs),
            padding_mask,
        )
        return inputs + self.feed_forward(self.feed_forward_norm(inputs))


class ChatTransformer(nn.Module):
    """Compact decoder-only language model trained from random weights."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.vocab_size != VOCAB_SIZE:
            raise ValueError(
                f"ByteTokenizer requires vocab_size={VOCAB_SIZE}."
            )
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=PAD_ID,
        )
        self.position_embedding = nn.Embedding(
            config.max_seq_len,
            config.d_model,
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )
        self.output.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize trainable weights without loading a checkpoint."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return next-token logits and optional causal language-model loss."""
        _, sequence_length = input_ids.shape
        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds model limit "
                f"{self.config.max_seq_len}."
            )

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0)
        hidden = self.token_embedding(input_ids)
        hidden = hidden + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        padding_mask = input_ids.eq(PAD_ID)

        for block in self.blocks:
            hidden = block(hidden, padding_mask)

        logits = self.output(self.final_norm(hidden))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @property
    def parameter_count(self) -> int:
        """Return the number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters())


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Sampling controls for autoregressive generation."""

    max_new_tokens: int = 160
    temperature: float = 0.8
    top_k: int = 40
    repetition_penalty: float = 1.08


def sample_next_token(
    logits: Tensor,
    generated_ids: Sequence[int],
    settings: GenerationSettings,
) -> int:
    """Sample one token with temperature, top-k, and repetition penalty."""
    next_logits = logits.float().clone()
    for token_id in set(generated_ids[-64:]):
        if next_logits[token_id] < 0:
            next_logits[token_id] *= settings.repetition_penalty
        else:
            next_logits[token_id] /= settings.repetition_penalty

    control_bytes = [
        byte + BYTE_OFFSET
        for byte in [*range(0, 9), *range(11, 32), 127]
    ]
    forbidden_ids = [
        PAD_ID,
        BOS_ID,
        SYSTEM_ID,
        USER_ID,
        ASSISTANT_ID,
        *control_bytes,
    ]
    next_logits[forbidden_ids] = -math.inf
    temperature = max(settings.temperature, 0.05)
    next_logits /= temperature

    top_k = min(max(settings.top_k, 1), next_logits.numel())
    values, indices = torch.topk(next_logits, top_k)
    probabilities = torch.softmax(values, dim=-1)
    sampled_index = torch.multinomial(probabilities, num_samples=1)
    return int(indices[sampled_index].item())
