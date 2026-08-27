# My Local Chatbot

A fully local educational chatbot with a Transformer model that you train from
random initialization. It does not use Ollama, a model API, Hugging Face model
weights, or any pretrained language model.

The previous Ollama application is preserved in the sibling
[`../ollama/`](../ollama/) directory.

## Important Expectation

This is genuinely your own model, but "from scratch" has a real tradeoff. Large
language models learn from billions or trillions of tokens on expensive
hardware. This project's starter dataset has only a little over one hundred
examples and the default network has only a few million parameters.

It can learn the supplied style and narrow answers. It will not have the
general knowledge, reasoning, or language reliability of Llama or ChatGPT.
Improvement mainly comes from adding a much larger, cleaner dataset.

## What Is Included

- Custom byte-level tokenizer written in Python.
- Custom decoder-only causal Transformer written with PyTorch.
- Random weight initialization with no downloaded model.
- JSONL instruction dataset and validation split.
- CPU and optional CUDA training.
- Best-checkpoint saving and resumable training.
- Token streaming, temperature, top-k, and repetition control.
- Dataset-assisted responses for reliable learned prompts.
- One-file Streamlit frontend in `app.py`.
- SQLite chat history, sessions, copy, and exports.
- Unit tests and VS Code tasks.

## Project Structure

```text
.
|-- app.py                       # Entire frontend and UI styling
|-- model.py                     # Tokenizer and Transformer architecture
|-- train.py                     # Dataset loader and training loop
|-- inference.py                 # Checkpoint loading and generation
|-- database.py                  # SQLite chat history
|-- config.py                    # Model presets and application settings
|-- requirements.txt
|-- data/
|   |-- training_data.jsonl      # Your editable training dataset
|   `-- chats.db                 # Created by the application
|-- checkpoints/
|   `-- chatbot.pt               # Created by training
|-- docs/
|   `-- ARCHITECTURE.md
`-- tests/
```

At the parent workspace level, `custom_model`, `ollama`, and the shared `venv`
are separate directories.

## Requirements

- Windows 10 or 11.
- Python 3.11 or newer.
- 16 GB RAM recommended.
- CPU training works.
- A CUDA-compatible PyTorch build is optional for the GTX 1650.

Your existing environment currently has:

- Python 3.13.3
- PyTorch 2.12.0 CPU-only
- Streamlit 1.58.0

The NVIDIA driver sees the GTX 1650, but the installed PyTorch package cannot
use it because that package is a CPU build.

## Installation

Open a terminal in `custom_model`, then activate the shared environment:

```powershell
..\venv\Scripts\Activate.ps1
```

Install or confirm the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

No Ollama installation is required for this project.

## Optional: Enable NVIDIA GPU Training

PyTorch installation commands change by Python and CUDA version. Use the
official selector at:

https://pytorch.org/get-started/locally/

Choose Windows, Pip, Python, and an available CUDA build. Install its generated
command inside `venv`, then verify:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

The result must begin with `True` before `--device cuda` will work. The NVIDIA
driver's reported CUDA version does not by itself make a CPU-only PyTorch wheel
GPU-enabled.

## Dataset Format

Edit [`data/training_data.jsonl`](data/training_data.jsonl). Each line is one
valid JSON object. The trainer and chatbot also load any sibling files that
match `training_data*.jsonl`, so you can split larger datasets across multiple
files:

```json
{"messages":[
  {"role":"system","content":"You are Nova, a helpful assistant."},
  {"role":"user","content":"What is Python?"},
  {"role":"assistant","content":"Python is a programming language."}
]}
```

Keep each record on one physical line in the actual JSONL file. The final
message must be an assistant answer. The trainer calculates loss only on that
final answer.

### Dataset Guidelines

1. Add accurate examples of the behavior you want.
2. Use varied wording for similar user intentions.
3. Avoid contradictions and low-quality generated filler.
4. Include examples where the assistant admits uncertainty.
5. Keep private data, passwords, and secrets out of the dataset.
6. Add hundreds or thousands of examples for a useful narrow domain.
7. Keep separate unseen prompts for manual evaluation.

Training learns patterns, not application logic. Add deterministic tools in
code for arithmetic, live data, or actions instead of expecting a tiny model
to become perfectly reliable.

## Train the Model

### Quick Smoke Training

This verifies the pipeline but does not produce a useful model:

```powershell
python train.py --epochs 1 --max-samples 12 --checkpoint checkpoints\smoke.pt
```

### Recommended First Training

```powershell
python train.py --preset tiny --epochs 40 --batch-size 16
```

The best validation checkpoint is saved as `checkpoints/chatbot.pt`.

CPU training may take several minutes or longer. CUDA training is selected
automatically when `torch.cuda.is_available()` is true.

### Continue Training

Use the same preset and checkpoint:

```powershell
python train.py --preset tiny --epochs 20 --resume
```

### Larger Preset

After substantially expanding the dataset:

```powershell
python train.py --preset small --epochs 40 --batch-size 8
```

The small preset needs more time and memory. A larger model does not repair a
small or inconsistent dataset.

### Useful Training Options

```text
--dataset PATH
--checkpoint PATH
--preset tiny|small
--epochs NUMBER
--batch-size NUMBER
--learning-rate NUMBER
--device auto|cpu|cuda
--max-samples NUMBER
--resume
```

Use `python train.py --help` for the complete list.

## Run the Chatbot

After `checkpoints/chatbot.pt` exists:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically.

The application detects a newly saved checkpoint by modification time. Use
**Reload Checkpoint** in the sidebar after training while Streamlit is open.

## Run from VS Code

1. Open the `custom_model` directory in VS Code.
2. Select `..\venv\Scripts\python.exe` with **Python: Select Interpreter**.
3. Open **Terminal > Run Task**.
4. Choose **Train Custom Chatbot**.
5. After training, choose **Run Custom Chatbot**.

The included **Run Tests** task executes the unit tests.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover tokenization, answer masking, model gradients, JSONL loading,
batching, and SQLite persistence.

## Model Details

The default `tiny` preset uses:

- 262-token vocabulary: 256 bytes plus six control tokens.
- 384-token context.
- 192-dimensional embeddings.
- Four Transformer blocks.
- Six attention heads.
- 768-dimensional feed-forward layers.

The checkpoint contains model weights, optimizer state, architecture settings,
epoch, and validation loss. It contains no downloaded base model.

### Why Responses Use Dataset Memory

A two-million-parameter byte model trained on a few hundred examples can learn
text patterns but cannot reliably generate fluent general language. The app
therefore checks the local training dataset first:

- exact and very high-confidence prompt matches return the curated answer;
- topic aliases let shorthand such as `JSON`, `API`, or `tell me about JSON`
  match definition-style examples;
- short keyword matches are used only when they identify one unambiguous topic;
- unknown prompts return an honest message asking for more training examples;
- raw Transformer generation remains available in code through
  `LocalChatbot.stream_model_response()` for experimentation and evaluation.

This prevents unreadable output while keeping the project fully local and
free of pretrained weights. Add multiple prompt variations for each behavior
you want the chatbot to handle.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the data flow.
Use [`docs/TRAINING_PLAN.md`](docs/TRAINING_PLAN.md) to grow the model in
measurable stages.

## Troubleshooting

### The application says the model is not trained

Run:

```powershell
python train.py --epochs 40
```

Confirm `checkpoints/chatbot.pt` exists.

### Output is random or unreadable

One epoch is only a pipeline test. Train longer, inspect validation loss, and
add more clean examples. Try a lower UI temperature such as `0.4`.

### Output memorizes exact answers

Add more diverse prompts and answers, reduce duplicate examples, and evaluate
with unseen wording.

### CUDA is unavailable

Your current torch package is CPU-only. Install a CUDA build using the official
PyTorch selector, restart VS Code, and verify `torch.cuda.is_available()`.

### CUDA runs out of memory

Use the `tiny` preset, reduce `--batch-size`, or train on CPU:

```powershell
python train.py --device cpu --batch-size 8
```

### Training is interrupted

Only the best completed epoch is saved. Continue with:

```powershell
python train.py --resume --epochs 20
```

## Privacy

There is no network client in the new model pipeline. The dataset, model
weights, inference, and chat database remain in this project on your laptop.
