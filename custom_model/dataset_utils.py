"""Helpers for loading one or many JSONL training-data files."""

from __future__ import annotations

from pathlib import Path


def resolve_dataset_files(dataset_path: Path | str) -> list[Path]:
    """Return the JSONL files that should be treated as one dataset."""
    path = Path(dataset_path)
    candidates: list[Path] = []

    if path.is_dir():
        candidates.extend(sorted(path.rglob("*.jsonl")))
    else:
        if path.exists() and path.suffix.lower() == ".jsonl":
            candidates.append(path)
        if path.parent.exists():
            candidates.extend(sorted(path.parent.glob(f"{path.stem}*.jsonl")))

    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_paths.append(candidate)

    return unique_paths