"""Train the custom chatbot Transformer from random initialization."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, Subset

from dataset_utils import resolve_dataset_files
from config import APP_CONFIG, MODEL_PRESETS, ModelConfig
from inference import select_device
from model import PAD_ID, ByteTokenizer, ChatTransformer


@dataclass(slots=True)
class TrainingArguments:
    """Command-line training settings saved with the checkpoint."""

    dataset: Path
    checkpoint: Path
    preset: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    validation_fraction: float
    seed: int
    device: str
    max_samples: int | None
    resume: bool


class ConversationDataset(Dataset[tuple[list[int], list[int]]]):
    """Load role-tagged JSONL conversations into causal training pairs."""

    def __init__(
        self,
        path: Path,
        tokenizer: ByteTokenizer,
        max_seq_len: int,
        max_samples: int | None = None,
    ) -> None:
        self.examples: list[tuple[list[int], list[int]]] = []
        dataset_files = resolve_dataset_files(path)
        if not dataset_files:
            raise FileNotFoundError(f"Dataset not found: {path}")

        for dataset_file in dataset_files:
            with dataset_file.open("r", encoding="utf-8") as file_handle:
                for line_number, line in enumerate(file_handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        messages = record["messages"]
                        if not isinstance(messages, list):
                            raise TypeError("'messages' must be a list")
                        pair = tokenizer.training_pair(messages, max_seq_len)
                        if any(label != -100 for label in pair[1]):
                            self.examples.append(pair)
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        json.JSONDecodeError,
                    ) as exc:
                        raise ValueError(
                            "Invalid dataset record in "
                            f"{dataset_file.name} line {line_number}: {exc}"
                        ) from exc
                    if max_samples and len(self.examples) >= max_samples:
                        break
            if max_samples and len(self.examples) >= max_samples:
                break

        if len(self.examples) < 2:
            raise ValueError("The dataset must contain at least two examples.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        return self.examples[index]


def collate_batch(
    examples: list[tuple[list[int], list[int]]],
) -> tuple[Tensor, Tensor]:
    """Pad variable-length sequences for batched training."""
    maximum_length = max(len(input_ids) for input_ids, _ in examples)
    inputs = torch.full(
        (len(examples), maximum_length),
        PAD_ID,
        dtype=torch.long,
    )
    labels = torch.full(
        (len(examples), maximum_length),
        -100,
        dtype=torch.long,
    )
    for row, (input_ids, target_ids) in enumerate(examples):
        length = len(input_ids)
        inputs[row, :length] = torch.tensor(input_ids, dtype=torch.long)
        labels[row, :length] = torch.tensor(target_ids, dtype=torch.long)
    return inputs, labels


def split_dataset(
    dataset: ConversationDataset,
    validation_fraction: float,
    seed: int,
) -> tuple[Subset[Any], Subset[Any]]:
    """Create deterministic train and validation subsets."""
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    validation_size = max(1, round(len(indices) * validation_fraction))
    validation_size = min(validation_size, len(indices) - 1)
    return (
        Subset(dataset, indices[validation_size:]),
        Subset(dataset, indices[:validation_size]),
    )


def evaluate(
    model: ChatTransformer,
    loader: DataLoader[Any],
    device: torch.device,
) -> float:
    """Calculate mean validation loss."""
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            _, loss = model(input_ids, labels)
            if loss is not None:
                losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def save_checkpoint(
    path: Path,
    model: ChatTransformer,
    optimizer: torch.optim.Optimizer,
    model_config: ModelConfig,
    arguments: TrainingArguments,
    epoch: int,
    validation_loss: float,
) -> None:
    """Atomically save weights and metadata needed for inference or resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": model_config.to_dict(),
            "training": {
                "epoch": epoch,
                "validation_loss": validation_loss,
                "arguments": {
                    **asdict(arguments),
                    "dataset": str(arguments.dataset),
                    "checkpoint": str(arguments.checkpoint),
                },
            },
        },
        temporary_path,
    )
    temporary_path.replace(path)


def train(arguments: TrainingArguments) -> None:
    """Execute the complete local training loop."""
    random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    device = select_device(arguments.device)
    model_config = MODEL_PRESETS[arguments.preset]
    tokenizer = ByteTokenizer()
    dataset = ConversationDataset(
        arguments.dataset,
        tokenizer,
        model_config.max_seq_len,
        arguments.max_samples,
    )
    train_dataset, validation_dataset = split_dataset(
        dataset,
        arguments.validation_fraction,
        arguments.seed,
    )
    generator = torch.Generator().manual_seed(arguments.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=arguments.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
    )

    model = ChatTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )
    start_epoch = 1
    best_validation_loss = math.inf

    if arguments.resume and arguments.checkpoint.exists():
        checkpoint = torch.load(
            arguments.checkpoint,
            map_location=device,
            weights_only=False,
        )
        saved_config = ModelConfig.from_dict(checkpoint["model_config"])
        if saved_config != model_config:
            raise ValueError(
                "Checkpoint architecture does not match the selected preset."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        training_metadata = checkpoint.get("training", {})
        start_epoch = int(training_metadata.get("epoch", 0)) + 1
        best_validation_loss = float(
            training_metadata.get("validation_loss", math.inf)
        )

    use_mixed_precision = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_mixed_precision)
    print(f"Device: {device}")
    print(f"Examples: {len(train_dataset)} train / {len(validation_dataset)} val")
    print(f"Parameters: {model.parameter_count:,}")
    print(f"Checkpoint: {arguments.checkpoint}")

    for epoch in range(start_epoch, start_epoch + arguments.epochs):
        epoch_started = time.perf_counter()
        running_loss = 0.0
        model.train()

        for step, (input_ids, labels) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            autocast_context = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if use_mixed_precision
                else nullcontext()
            )
            with autocast_context:
                _, loss = model(input_ids, labels)
                if loss is None:
                    raise RuntimeError("Training loss was not calculated.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

            if step % 10 == 0 or step == len(train_loader):
                average = running_loss / step
                print(
                    f"Epoch {epoch} | step {step}/{len(train_loader)} "
                    f"| train loss {average:.4f}"
                )

        validation_loss = evaluate(model, validation_loader, device)
        duration = time.perf_counter() - epoch_started
        perplexity = math.exp(min(validation_loss, 20))
        print(
            f"Epoch {epoch} complete in {duration:.1f}s | "
            f"validation loss {validation_loss:.4f} | "
            f"perplexity {perplexity:.2f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(
                arguments.checkpoint,
                model,
                optimizer,
                model_config,
                arguments,
                epoch,
                validation_loss,
            )
            print("Saved new best checkpoint.")


def parse_arguments() -> TrainingArguments:
    """Parse and validate command-line options."""
    parser = argparse.ArgumentParser(
        description="Train My Local Chatbot from random weights.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=APP_CONFIG.dataset_path,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=APP_CONFIG.checkpoint_path,
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS),
        default="tiny",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    values = parser.parse_args()

    if values.epochs < 1 or values.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if not 0 < values.validation_fraction < 0.5:
        parser.error("validation-fraction must be between 0 and 0.5")

    return TrainingArguments(
        dataset=values.dataset,
        checkpoint=values.checkpoint,
        preset=values.preset,
        epochs=values.epochs,
        batch_size=values.batch_size,
        learning_rate=values.learning_rate,
        weight_decay=values.weight_decay,
        validation_fraction=values.validation_fraction,
        seed=values.seed,
        device=values.device,
        max_samples=values.max_samples,
        resume=values.resume,
    )


if __name__ == "__main__":
    train(parse_arguments())
