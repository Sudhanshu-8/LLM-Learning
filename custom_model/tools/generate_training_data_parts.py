"""Generate extra synthetic training data for the local chatbot."""

from __future__ import annotations

import json
from pathlib import Path

SYSTEM_PROMPT = "You are Nova, a friendly and honest local assistant."
OUTPUT_FILES = 4
RECORDS_PER_FILE = 250

SUBJECTS = [
    {
        "name": "Python",
        "definition": "a high-level programming language used for automation, web work, data work, and scripts",
        "use": "you want readable code and a large library ecosystem",
        "example": 'print("Hello")',
        "benefit": "it is easy to read and widely used",
        "issue": "trying to write Python code without respecting indentation",
    },
    {
        "name": "variable",
        "definition": "a named reference to a value",
        "use": "you want to store data under a readable name",
        "example": "age = 20",
        "benefit": "it makes code easier to understand",
        "issue": "using names that do not describe the value",
    },
    {
        "name": "function",
        "definition": "a reusable block of code that can accept inputs and return a result",
        "use": "you want to repeat logic without copying it everywhere",
        "example": "def greet(name): return f'Hello, {name}'",
        "benefit": "it keeps code organized and reusable",
        "issue": "making one function do too many different jobs",
    },
    {
        "name": "list",
        "definition": "an ordered, mutable collection",
        "use": "you want to store multiple values in a specific order",
        "example": 'colors = ["red", "blue", "green"]',
        "benefit": "it is simple and flexible for sequences of items",
        "issue": "changing a shared list by accident",
    },
    {
        "name": "dictionary",
        "definition": "a key-value mapping",
        "use": "you want to look up values by a meaningful key",
        "example": 'user = {"name": "Asha", "age": 21}',
        "benefit": "it gives fast, readable lookups",
        "issue": "assuming keys are in a fixed order",
    },
    {
        "name": "tuple",
        "definition": "an ordered, immutable collection",
        "use": "you want a fixed group of related values",
        "example": "point = (10, 20)",
        "benefit": "it protects values that should not change",
        "issue": "trying to modify it like a list",
    },
    {
        "name": "set",
        "definition": "an unordered collection of unique values",
        "use": "you want to remove duplicates or test membership quickly",
        "example": "tags = {\"python\", \"ml\", \"tools\"}",
        "benefit": "it makes uniqueness checks easy",
        "issue": "expecting it to preserve item order",
    },
    {
        "name": "loop",
        "definition": "a way to repeat code over items or until a condition changes",
        "use": "you need to process a sequence or repeat an action",
        "example": "for item in items: print(item)",
        "benefit": "it avoids repeating the same code by hand",
        "issue": "creating a loop that never stops",
    },
    {
        "name": "if statement",
        "definition": "a branch that runs only when a condition is true",
        "use": "you want different behavior in different cases",
        "example": "if score >= 50: print(\"pass\")",
        "benefit": "it lets programs react to conditions",
        "issue": "writing a condition that does the opposite of what you meant",
    },
    {
        "name": "class",
        "definition": "a blueprint for creating objects that bundle data and behavior",
        "use": "you want to model related data and methods together",
        "example": "class Counter: pass",
        "benefit": "it helps structure larger programs",
        "issue": "adding state without a clear purpose",
    },
    {
        "name": "exception",
        "definition": "an error signal raised during execution",
        "use": "you need to handle unexpected runtime problems",
        "example": "try: value = int(text)\nexcept ValueError: print(\"bad input\")",
        "benefit": "it helps code fail in a controlled way",
        "issue": "catching every error without understanding it",
    },
    {
        "name": "module",
        "definition": "a Python file that groups related code",
        "use": "you want to split a project into smaller pieces",
        "example": "from helpers import format_name",
        "benefit": "it keeps code easier to navigate",
        "issue": "creating circular imports by over-linking files",
    },
    {
        "name": "package",
        "definition": "a folder of Python modules that acts as a unit",
        "use": "you want to organize a larger codebase",
        "example": "from app.utils import slugify",
        "benefit": "it keeps related code together",
        "issue": "using package names that conflict with standard library modules",
    },
    {
        "name": "virtual environment",
        "definition": "an isolated Python environment for one project",
        "use": "you want project dependencies separated from other projects",
        "example": "python -m venv .venv",
        "benefit": "it reduces package version conflicts",
        "issue": "installing dependencies into the wrong interpreter",
    },
    {
        "name": "type hint",
        "definition": "an annotation that describes expected value types",
        "use": "you want better editor help and static checks",
        "example": "def add(a: int, b: int) -> int:",
        "benefit": "it makes function intent clearer",
        "issue": "treating hints as runtime enforcement",
    },
    {
        "name": "JSON",
        "definition": "a text format for structured data",
        "use": "you need to exchange data between tools and programs",
        "example": '{"name": "Nova", "ready": true}',
        "benefit": "it is simple and widely supported",
        "issue": "forgetting that JSON uses double quotes for strings",
    },
    {
        "name": "JSONL",
        "definition": "one JSON value per line",
        "use": "you want a format that is easy to stream and append to",
        "example": '{"messages":[{"role":"user","content":"Hi"}]}',
        "benefit": "it works well for datasets and logs",
        "issue": "putting pretty-printed multi-line JSON objects in a JSONL file",
    },
    {
        "name": "SQLite",
        "definition": "a lightweight database stored in a local file",
        "use": "you want simple local persistence without a server",
        "example": "import sqlite3",
        "benefit": "it is easy to ship with an app",
        "issue": "assuming it is ideal for every high-concurrency workload",
    },
    {
        "name": "Git",
        "definition": "a version control tool for tracking changes",
        "use": "you want to save history and collaborate safely",
        "example": "git status",
        "benefit": "it makes rollback and branching possible",
        "issue": "committing without reviewing the diff",
    },
    {
        "name": "API",
        "definition": "a defined way for software to communicate",
        "use": "one program needs to use another program's capabilities",
        "example": "GET /messages",
        "benefit": "it separates callers from implementation details",
        "issue": "depending on undocumented behavior",
    },
    {
        "name": "unit test",
        "definition": "a small test for one behavior or function",
        "use": "you want to verify code in isolation",
        "example": "assert add(2, 3) == 5",
        "benefit": "it catches regressions early",
        "issue": "writing tests that only repeat the implementation",
    },
    {
        "name": "debugging",
        "definition": "the process of finding and fixing bugs",
        "use": "you need to understand why code behaves incorrectly",
        "example": "reproduce the bug with the smallest input that still fails",
        "benefit": "it turns confusion into evidence",
        "issue": "changing several things at once and not knowing what fixed it",
    },
    {
        "name": "training data",
        "definition": "examples used to teach a model behavior",
        "use": "you want the model to learn specific patterns",
        "example": '{"messages":[{"role":"user","content":"What is Python?"}]}',
        "benefit": "it drives the model's behavior more than guesswork does",
        "issue": "mixing in contradictory or low-quality examples",
    },
    {
        "name": "checkpoint",
        "definition": "saved model weights and metadata",
        "use": "you want to resume training or run inference later",
        "example": "checkpoints/chatbot.pt",
        "benefit": "it preserves the progress of training",
        "issue": "forgetting to back up the saved file",
    },
    {
        "name": "epoch",
        "definition": "one full pass through the training data",
        "use": "you want a simple way to measure training progress",
        "example": "Epoch 1 complete",
        "benefit": "it gives a standard training milestone",
        "issue": "assuming more epochs always mean a better model",
    },
    {
        "name": "batch",
        "definition": "a group of examples processed together",
        "use": "you want more efficient training updates",
        "example": "batch_size = 16",
        "benefit": "it helps balance speed and memory use",
        "issue": "choosing a batch size that does not fit in memory",
    },
    {
        "name": "learning rate",
        "definition": "the step size for optimizer updates",
        "use": "you want to control how aggressively training changes weights",
        "example": "learning_rate = 3e-4",
        "benefit": "it strongly influences training stability",
        "issue": "setting it too high and making training unstable",
    },
    {
        "name": "loss",
        "definition": "a number that measures error",
        "use": "you want a signal that training can minimize",
        "example": "training loss = 1.42",
        "benefit": "it gives direct feedback during training",
        "issue": "watching loss without also checking validation behavior",
    },
    {
        "name": "overfitting",
        "definition": "memorizing training examples too closely",
        "use": "you want to recognize when a model stops generalizing well",
        "example": "the model repeats the training answer but fails on new wording",
        "benefit": "knowing it helps you diagnose weak generalization",
        "issue": "mistaking memorization for real understanding",
    },
    {
        "name": "validation data",
        "definition": "held-out examples used to judge generalization",
        "use": "you want a check that the model is not only learning the training set",
        "example": "a separate unseen split of the dataset",
        "benefit": "it gives a more honest quality signal",
        "issue": "tuning directly on the validation set too many times",
    },
    {
        "name": "tokenizer",
        "definition": "a component that converts text into model units",
        "use": "you need text to become numbers a model can process",
        "example": "encode and decode text",
        "benefit": "it defines the vocabulary the model sees",
        "issue": "changing tokenization without retraining the model",
    },
    {
        "name": "token",
        "definition": "one unit the model processes",
        "use": "you want to think about model input and output in chunks",
        "example": "a byte, word piece, or character depending on the tokenizer",
        "benefit": "it is the basic unit of sequence modeling",
        "issue": "assuming a token is always a full word",
    },
    {
        "name": "Transformer",
        "definition": "a neural network architecture that uses attention",
        "use": "you want a strong sequence model for language tasks",
        "example": "a decoder-only text generator",
        "benefit": "it handles context better than older recurrent models in many settings",
        "issue": "ignoring the need for enough data and compute",
    },
    {
        "name": "attention",
        "definition": "a mechanism that weights relevant context",
        "use": "you want the model to focus on important tokens",
        "example": "tokens can attend to earlier words in the sequence",
        "benefit": "it helps the model mix useful context",
        "issue": "assuming attention automatically solves every reasoning problem",
    },
    {
        "name": "model parameter",
        "definition": "a learned numeric weight",
        "use": "you want the model to store what it learned during training",
        "example": "millions of weights inside the network",
        "benefit": "it captures the model's learned behavior",
        "issue": "thinking more parameters alone guarantee better output",
    },
    {
        "name": "prompt",
        "definition": "the input text that asks the model to respond",
        "use": "you want to guide what the model should answer",
        "example": "What is a list in Python?",
        "benefit": "it frames the model's task clearly",
        "issue": "writing vague prompts and expecting precise answers",
    },
    {
        "name": "inference",
        "definition": "using a trained model to generate output",
        "use": "you want answers after training is finished",
        "example": "streaming a chatbot response",
        "benefit": "it turns a trained checkpoint into useful behavior",
        "issue": "expecting inference to fix a poorly trained model",
    },
    {
        "name": "generation temperature",
        "definition": "a setting that controls randomness",
        "use": "you want to trade off predictability and variety",
        "example": "temperature = 0.8",
        "benefit": "it lets you tune response style",
        "issue": "raising it too much and getting noisy output",
    },
    {
        "name": "Streamlit",
        "definition": "a Python framework for simple interactive apps",
        "use": "you want to build a fast local web UI",
        "example": "streamlit run app.py",
        "benefit": "it is quick to prototype and easy to share locally",
        "issue": "building huge app logic directly in the UI layer",
    },
    {
        "name": "local app",
        "definition": "an application that runs on your own machine",
        "use": "you want privacy and offline control",
        "example": "a chatbot that stores history in SQLite",
        "benefit": "it keeps data and execution on your device",
        "issue": "forgetting that local apps still need updates and backups",
    },
    {
        "name": "CUDA",
        "definition": "NVIDIA's platform for GPU computing",
        "use": "you want faster training on a compatible NVIDIA GPU",
        "example": "torch.cuda.is_available()",
        "benefit": "it can speed up heavy tensor work",
        "issue": "assuming a CUDA-capable driver alone makes PyTorch use the GPU",
    },
    {
        "name": "CPU",
        "definition": "the general-purpose processor that runs most programs",
        "use": "you need a reliable default compute device",
        "example": "device = \"cpu\"",
        "benefit": "it works on almost every machine",
        "issue": "expecting it to match a GPU for large neural-network training",
    },
    {
        "name": "privacy",
        "definition": "protecting data from unnecessary exposure",
        "use": "you want to keep sensitive information under control",
        "example": "keeping chat history local instead of sending it to a remote service",
        "benefit": "it reduces the risk of leaks",
        "issue": "sharing secrets with tools that do not need them",
    },
    {
        "name": "backup",
        "definition": "a saved copy you can restore later",
        "use": "you want protection against data loss",
        "example": "copying the checkpoint file to another folder",
        "benefit": "it gives you recovery options",
        "issue": "keeping only one copy of important data",
    },
    {
        "name": "password manager",
        "definition": "a tool for storing unique passwords safely",
        "use": "you want strong passwords without memorizing all of them",
        "example": "generating a long random password for each account",
        "benefit": "it helps you avoid password reuse",
        "issue": "storing passwords in plain text notes",
    },
    {
        "name": "habit",
        "definition": "a behavior repeated until it becomes routine",
        "use": "you want a task to happen with less decision-making",
        "example": "reviewing notes for five minutes after lunch",
        "benefit": "it makes progress easier to sustain",
        "issue": "starting with a habit that is too large to repeat consistently",
    },
    {
        "name": "focus",
        "definition": "directing attention to one task",
        "use": "you want to reduce distraction and finish work faster",
        "example": "closing extra tabs before a work session",
        "benefit": "it improves depth and efficiency",
        "issue": "trying to multitask through a hard task",
    },
    {
        "name": "note-taking",
        "definition": "recording important information for later use",
        "use": "you want to remember ideas, steps, or decisions",
        "example": "writing a short checklist after a meeting",
        "benefit": "it makes recall easier later",
        "issue": "writing so much detail that the notes become hard to use",
    },
    {
        "name": "meeting request",
        "definition": "a polite message asking for time to talk",
        "use": "you want to schedule a discussion without being abrupt",
        "example": "Could we meet tomorrow to review the project?",
        "benefit": "it keeps communication clear and respectful",
        "issue": "being vague about the goal or time frame",
    },
    {
        "name": "summary",
        "definition": "a short version of the main points",
        "use": "you want to reduce a long message to the essentials",
        "example": "three bullet points that capture the outcome",
        "benefit": "it saves time and improves clarity",
        "issue": "including every detail instead of the key ideas",
    },
]

PROMPT_VARIANTS = {
    "definition": [
        "What is {name}?",
        "Define {name}.",
        "Explain {name}.",
        "Give me a simple definition of {name}.",
    ],
    "use": [
        "When should I use {name}?",
        "How do I use {name}?",
        "Why would I use {name}?",
        "What is {name} good for?",
    ],
    "example": [
        "Show me an example of {name}.",
        "Give me a quick example of {name}.",
        "Can you show an example of {name}?",
        "What does {name} look like in practice?",
    ],
    "why": [
        "Why does {name} matter?",
        "Why is {name} important?",
        "What is the point of {name}?",
        "Why should I care about {name}?",
    ],
    "caution": [
        "What is a common mistake with {name}?",
        "What should I watch out for with {name}?",
        "What is an easy mistake with {name}?",
        "What can go wrong with {name}?",
    ],
}


def build_records() -> list[dict[str, list[dict[str, str]]]]:
    """Build a deterministic set of prompt/answer examples."""
    records: list[dict[str, list[dict[str, str]]]] = []
    for subject in SUBJECTS:
        for variant in PROMPT_VARIANTS["definition"]:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": variant.format(**subject)},
                        {
                            "role": "assistant",
                            "content": f'{subject["name"]} is {subject["definition"]}.',
                        },
                    ]
                }
            )
        for variant in PROMPT_VARIANTS["use"]:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": variant.format(**subject)},
                        {
                            "role": "assistant",
                            "content": f'Use {subject["name"]} when {subject["use"]}.',
                        },
                    ]
                }
            )
        for variant in PROMPT_VARIANTS["example"]:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": variant.format(**subject)},
                        {
                            "role": "assistant",
                            "content": f'Example: {subject["example"]}.',
                        },
                    ]
                }
            )
        for variant in PROMPT_VARIANTS["why"]:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": variant.format(**subject)},
                        {
                            "role": "assistant",
                            "content": f'{subject["name"]} matters because {subject["benefit"]}.',
                        },
                    ]
                }
            )
        for variant in PROMPT_VARIANTS["caution"]:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": variant.format(**subject)},
                        {
                            "role": "assistant",
                            "content": f'A common mistake with {subject["name"]} is {subject["issue"]}.',
                        },
                    ]
                }
            )

    return records


def write_files(records: list[dict[str, list[dict[str, str]]]]) -> None:
    """Write the records into numbered JSONL files."""
    if len(records) != OUTPUT_FILES * RECORDS_PER_FILE:
        raise RuntimeError(
            f"Expected {OUTPUT_FILES * RECORDS_PER_FILE} records, got {len(records)}."
        )

    output_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    for index in range(OUTPUT_FILES):
        chunk = records[index * RECORDS_PER_FILE : (index + 1) * RECORDS_PER_FILE]
        output_path = output_dir / f"training_data_part_{index + 1:02d}.jsonl"
        with output_path.open("w", encoding="utf-8") as output_file:
            for record in chunk:
                output_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                output_file.write("\n")
        print(f"Wrote {len(chunk)} records to {output_path.name}")


def main() -> None:
    records = build_records()
    write_files(records)


if __name__ == "__main__":
    main()
