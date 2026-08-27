"""Checkpoint loading and local autoregressive chat inference."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch

from config import APP_CONFIG, ModelConfig
from model import (
    BYTE_OFFSET,
    EOS_ID,
    VOCAB_SIZE,
    ByteTokenizer,
    ChatTransformer,
    GenerationSettings,
    sample_next_token,
)
from dataset_utils import resolve_dataset_files


class ModelNotReadyError(RuntimeError):
    """Raised when no trained checkpoint can be loaded."""


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """One prompt and response loaded from the local training dataset."""

    prompt: str
    normalized_prompt: str
    topics: tuple[str, ...]
    response: str


class DatasetMemory:
    """Retrieve reliable responses directly from learned local examples."""

    def __init__(self, dataset_path: Path | str) -> None:
        self.dataset_path = Path(dataset_path)
        self.entries = self._load_entries()
        self.exact_responses = {
            entry.normalized_prompt: entry.response for entry in self.entries
        }
        self.topic_responses = self._build_topic_index()

    def _load_entries(self) -> list[MemoryEntry]:
        """Read valid final user/assistant pairs from JSONL."""
        dataset_files = resolve_dataset_files(self.dataset_path)
        if not dataset_files:
            return []

        entries: list[MemoryEntry] = []
        for dataset_file in dataset_files:
            with dataset_file.open("r", encoding="utf-8") as dataset_file_handle:
                for line in dataset_file_handle:
                    if not line.strip():
                        continue
                    try:
                        messages = json.loads(line)["messages"]
                        user_messages = [
                            item["content"]
                            for item in messages
                            if item.get("role") == "user"
                        ]
                        assistant_messages = [
                            item["content"]
                            for item in messages
                            if item.get("role") == "assistant"
                        ]
                        if not user_messages or not assistant_messages:
                            continue
                        prompt = str(user_messages[-1]).strip()
                        response = str(assistant_messages[-1]).strip()
                        if prompt and response:
                            entries.append(
                                MemoryEntry(
                                    prompt=prompt,
                                    normalized_prompt=self.normalize(prompt),
                                    topics=self.extract_topics(prompt),
                                    response=response,
                                )
                            )
                    except (KeyError, TypeError, json.JSONDecodeError):
                        continue
        return entries

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize punctuation, case, and spacing for prompt comparison."""
        normalized = unicodedata.normalize("NFKC", text).casefold()
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        return " ".join(normalized.split())

    @classmethod
    def extract_topics(cls, prompt: str) -> tuple[str, ...]:
        """Extract subject aliases from definition-style questions."""
        normalized = cls.normalize(prompt)
        patterns = (
            r"^(?:what|who) (?:is|are|was|were)\s+",
            r"^(?:define|explain|describe)\s+",
            r"^tell me about\s+",
        )
        topic = normalized
        matched = False
        for pattern in patterns:
            stripped = re.sub(pattern, "", topic, count=1)
            if stripped != topic:
                topic = stripped
                matched = True
                break

        if not matched:
            return ()

        topic = re.sub(r"^(?:a|an|the)\s+", "", topic)
        if not topic:
            return ()

        aliases = [topic]
        words = topic.split()
        if len(words) > 1:
            aliases.append(words[-1])
        return tuple(dict.fromkeys(aliases))

    def _build_topic_index(self) -> dict[str, str]:
        """Prefer the first curated response for each topic and alias."""
        topic_index: dict[str, str] = {}
        for entry in self.entries:
            if not entry.topics:
                continue
            topic_index.setdefault(entry.topics[0], entry.response)
            for alias in entry.topics[1:]:
                topic_index.setdefault(alias, entry.response)
        return topic_index

    @classmethod
    def query_topics(cls, prompt: str) -> tuple[str, ...]:
        """Return normalized query forms suitable for topic lookup."""
        normalized = cls.normalize(prompt)
        extracted = cls.extract_topics(prompt)
        return tuple(dict.fromkeys((normalized, *extracted)))

    def find_response(self, prompt: str) -> str | None:
        """Return an exact or confidently similar local answer."""
        normalized = self.normalize(prompt)
        if not normalized:
            return None

        exact_response = self.exact_responses.get(normalized)
        if exact_response:
            return exact_response

        for topic in self.query_topics(prompt):
            topic_response = self.topic_responses.get(topic)
            if topic_response:
                return topic_response

        if len(normalized) < 5:
            return None

        query_words = set(normalized.split())
        best_score = 0.0
        best_response: str | None = None
        for entry in self.entries:
            entry_words = set(entry.normalized_prompt.split())
            sequence_score = SequenceMatcher(
                None,
                normalized,
                entry.normalized_prompt,
            ).ratio()
            union = query_words | entry_words
            word_score = len(query_words & entry_words) / len(union) if union else 0
            score = max(sequence_score, word_score)
            if score > best_score:
                best_score = score
                best_response = entry.response

        return best_response if best_score >= 0.86 else None


def select_device(requested: str = "auto") -> torch.device:
    """Choose CUDA when available, otherwise use CPU."""
    normalized = requested.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation is CPU-only."
        )
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("Device must be 'auto', 'cpu', or 'cuda'.")
    return torch.device(normalized)


class LocalChatbot:
    """Run a trained custom Transformer entirely in the current process."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str = "auto",
        dataset_path: Path | str = APP_CONFIG.dataset_path,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise ModelNotReadyError(
                "No trained checkpoint exists yet. Train the model with "
                "'python train.py' before chatting."
            )

        self.device = select_device(device)
        checkpoint = self._load_checkpoint(self.checkpoint_path)
        config_values = checkpoint.get("model_config")
        if not isinstance(config_values, dict):
            raise ModelNotReadyError(
                "The checkpoint is missing model configuration metadata."
            )

        self.config = ModelConfig.from_dict(config_values)
        self.tokenizer = ByteTokenizer()
        self.model = ChatTransformer(self.config)
        state_dict = checkpoint.get("model_state")
        if not isinstance(state_dict, dict):
            raise ModelNotReadyError(
                "The checkpoint does not contain trained model weights."
            )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.training_metadata = checkpoint.get("training", {})
        self.memory = DatasetMemory(dataset_path)

    def _load_checkpoint(self, path: Path) -> dict[str, Any]:
        """Load a checkpoint onto CPU before moving the model."""
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except Exception as exc:
            raise ModelNotReadyError(
                f"Could not load checkpoint '{path.name}': {exc}"
            ) from exc
        if not isinstance(checkpoint, dict):
            raise ModelNotReadyError("Unsupported checkpoint format.")
        return checkpoint

    @torch.inference_mode()
    def stream_response(
        self,
        messages: Sequence[dict[str, str]],
        settings: GenerationSettings,
    ) -> Iterator[str]:
        """Yield a dataset match first, then fall back to contextual generation."""
        latest_prompt = next(
            (
                message.get("content", "")
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        memory_response = self.memory.find_response(latest_prompt)
        if memory_response:
            yield from self._stream_text(memory_response)
            return

        yielded_chunk = False
        for chunk in self.stream_model_response(messages, settings):
            yielded_chunk = True
            yield chunk

        if not yielded_chunk:
            fallback = (
                "I have not learned a reliable answer for that yet. Add "
                "examples for this kind of question to data/training_data.jsonl, "
                "then retrain the model."
            )
            yield from self._stream_text(fallback)

    @staticmethod
    def _stream_text(text: str) -> Iterator[str]:
        """Yield readable chunks while preserving a streaming effect."""
        for chunk in re.findall(r"\S+\s*|\s+", text):
            yield chunk

    @torch.inference_mode()
    def stream_model_response(
        self,
        messages: Sequence[dict[str, str]],
        settings: GenerationSettings,
    ) -> Iterator[str]:
        """Expose raw Transformer generation for model evaluation."""
        prompt_ids = self.tokenizer.encode_messages(
            messages,
            add_generation_prompt=True,
        )
        maximum_prompt = self.config.max_seq_len - settings.max_new_tokens
        maximum_prompt = max(16, maximum_prompt)
        if len(prompt_ids) > maximum_prompt:
            prompt_ids = [prompt_ids[0]] + prompt_ids[-(maximum_prompt - 1) :]

        generated_ids: list[int] = []
        all_ids = prompt_ids.copy()
        decoder = self.tokenizer.incremental_decoder()

        for _ in range(settings.max_new_tokens):
            context = all_ids[-self.config.max_seq_len :]
            input_ids = torch.tensor(
                [context],
                dtype=torch.long,
                device=self.device,
            )
            logits, _ = self.model(input_ids)
            token_id = sample_next_token(
                logits[0, -1],
                generated_ids,
                settings,
            )
            if token_id == EOS_ID:
                break

            generated_ids.append(token_id)
            all_ids.append(token_id)
            if BYTE_OFFSET <= token_id < VOCAB_SIZE:
                text = decoder.decode(bytes([token_id - BYTE_OFFSET]))
                if text:
                    yield text

        remainder = decoder.decode(b"", final=True)
        if remainder:
            yield remainder

    @property
    def parameter_count(self) -> int:
        """Return model size for display in the UI."""
        return self.model.parameter_count
