# Local AI Chat

A private ChatGPT-style chatbot that runs on your Windows laptop with
Streamlit, Ollama, Python, and SQLite. Prompts, responses, and chat history
remain local. No API key, cloud model, LangChain, or internet connection is
needed after installation and model download.

The detailed requirements and acceptance criteria are in
[`docs/SRS.md`](docs/SRS.md).

## Features

- Streamed Ollama responses with a typing indicator.
- Configurable model with `llama3.2` as the default.
- Persistent SQLite chat sessions.
- New, load, clear, and delete chat controls.
- Token estimates and response generation time.
- Copy controls for assistant messages.
- TXT and Markdown downloads.
- Dark, responsive Streamlit interface.
- File and console error logging.

## Project Structure

```text
.
|-- app.py                 # Streamlit UI and application workflow
|-- chatbot.py             # Ollama client and streaming service
|-- database.py            # SQLite models and persistence manager
|-- config.py              # Environment-based settings and logging
|-- requirements.txt       # Runtime Python packages
|-- README.md
|-- docs/
|   `-- SRS.md             # Software Requirements Specification
|-- data/
|   `-- chats.db           # Created automatically on first run
|-- utils/
|   |-- __init__.py
|   `-- helpers.py         # Validation, tokens, dates, and exports
|-- assets/
|   `-- styles.css
|-- tests/
|   |-- test_database.py
|   `-- test_helpers.py
|-- .streamlit/
|   `-- config.toml
`-- .vscode/
    |-- settings.json
    `-- tasks.json
```

## Prerequisites

- Windows 10 or Windows 11.
- Python 3.11 or newer.
- VS Code with the Microsoft Python extension.
- Ollama for Windows.
- Enough disk space for the selected model.

This workspace's existing `venv` uses Python 3.13.3, which is compatible with
the application's Python 3.11+ requirement.

## 1. Install Ollama

1. Download the Windows installer from
   [Ollama's official Windows page](https://docs.ollama.com/windows).
2. Run `OllamaSetup.exe`. Administrator access is normally not required.
3. Open a new PowerShell terminal after installation.
4. Verify the command:

   ```powershell
   ollama --version
   ```

5. Download the default model:

   ```powershell
   ollama pull llama3.2
   ```

6. Confirm the model is installed:

   ```powershell
   ollama list
   ```

The Windows Ollama application normally starts its local service
automatically at `http://localhost:11434`. If it is not running, open Ollama
from the Start menu. The application never uses Ollama's optional cloud
features.

## 2. Prepare the Virtual Environment

An environment already exists in this project. Activate it in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, either use the interpreter directly in the
commands below or allow scripts for your user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

To recreate the environment later:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 3. Install Python Dependencies

```powershell
python -m pip install -r requirements.txt
```

Only two direct runtime packages are required:

- `streamlit`: web interface.
- `ollama`: official local Ollama Python client.

SQLite is included in Python's standard library. LangChain is intentionally
not required because the official client already supports chat streaming and
keeps this project smaller.

## 4. Run in VS Code

1. Open this project folder in VS Code.
2. Press `Ctrl+Shift+P` and choose **Python: Select Interpreter**.
3. Select `venv\Scripts\python.exe`.
4. Open **Terminal > New Terminal**.
5. Run:

   ```powershell
   python -m streamlit run app.py
   ```

Streamlit opens `http://localhost:8501` in your browser. You can also press
`Ctrl+Shift+P`, choose **Tasks: Run Task**, and select **Run Local AI Chat**.

Stop the application with `Ctrl+C` in its terminal.

## Configuration

Defaults work without configuration. Set any of these environment variables
in the terminal before starting Streamlit:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Default model |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_TIMEOUT` | `300` | Request timeout in seconds |
| `OLLAMA_TEMPERATURE` | `0.7` | Response randomness |
| `MAX_PROMPT_CHARS` | `20000` | Input size limit |
| `MAX_HISTORY_MESSAGES` | `40` | Messages sent as model context |
| `SYSTEM_PROMPT` | Helpful assistant prompt | Assistant behavior |
| `CHAT_DATABASE_PATH` | `data/chats.db` | SQLite file location |
| `CHAT_LOG_PATH` | `logs/app.log` | Error log location |

Example:

```powershell
$env:OLLAMA_MODEL = "qwen2.5:3b"
$env:OLLAMA_TEMPERATURE = "0.4"
python -m streamlit run app.py
```

The sidebar automatically lists models returned by `ollama list`. Pull a new
one, refresh the page, and select it.

## Hardware Guidance

For a Ryzen 5, 16 GB RAM, and 4 GB NVIDIA GPU, start with smaller quantized
models such as `llama3.2` (3B) or another 1B-4B model. Larger models can spill
into system RAM and use the CPU, but responses will be slower. Ollama manages
CPU/GPU placement automatically; this Python application does not load model
weights itself.

## Data and Privacy

- Chat history is stored in `data/chats.db`.
- Logs are stored in `logs/app.log`.
- Exports are generated in memory and downloaded by your browser.
- The application contains no analytics and makes no cloud API calls.
- Deleting a chat removes its rows from SQLite. SQLite may retain free pages
  internally until maintenance such as `VACUUM`; this is normal database
  behavior.

Back up `data/chats.db` while Streamlit is stopped if the conversations are
important.

## Tests

The tests use Python's built-in `unittest`, so no test package is required:

```powershell
python -m unittest discover -s tests -v
```

The VS Code task **Run Tests** executes the same command.

## Troubleshooting

### `ollama` is not recognized

Install Ollama, close and reopen VS Code, then try `ollama --version`. If it
still fails, launch Ollama from the Start menu and verify its installation
directory is on `PATH`.

### Ollama is offline in the sidebar

Open the Ollama application. Check the local endpoint:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

### Model is not installed

```powershell
ollama pull llama3.2
```

Replace `llama3.2` with the exact model selected in the sidebar.

### Slow responses or out-of-memory errors

Close GPU-heavy applications and use a smaller model. A 4 GB GPU is not
expected to hold large 7B+ models completely.

### Streamlit package is missing

Make sure VS Code is using this project's `venv`, then run:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Database or unexpected application error

Read `logs/app.log`. To start with a fresh database, stop Streamlit, rename
`data/chats.db`, and restart the app.
