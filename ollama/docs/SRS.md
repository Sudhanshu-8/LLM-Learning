# Software Requirements Specification

## 1. Product Overview

Local AI Chat is a single-user desktop web application that provides a
ChatGPT-style interface for models served by Ollama. The application runs on
the user's laptop, stores conversations in a local SQLite database, and does
not require a cloud API or account.

## 2. Goals

- Run completely locally after the model and Python packages are installed.
- Support any chat-capable model installed in Ollama.
- Stream model output into a responsive, beginner-friendly interface.
- Persist, load, export, clear, and delete conversations.
- Fail gracefully when Ollama is stopped or a model is unavailable.

## 3. Scope

### In scope

- Python 3.11 or newer.
- Streamlit web interface.
- Ollama's local HTTP API through the official Python client.
- SQLite conversation persistence.
- Configurable Ollama host, model, generation settings, and limits.
- Local logging, input validation, exports, token estimates, and timing.

### Out of scope

- User accounts and authentication.
- Cloud-hosted models or telemetry.
- Internet search, retrieval-augmented generation, and file uploads.
- Multi-user deployment and network exposure.
- Exact tokenizer-specific token accounting.

## 4. Users and Environment

The primary user is a beginner running the project from VS Code on Windows.
The target machine has a Ryzen 5 CPU, 16 GB RAM, and a 4 GB NVIDIA GPU. The
default `llama3.2` model is appropriate for this class of hardware, although
actual speed and GPU offload depend on model size, quantization, and drivers.

## 5. Functional Requirements

### FR-1: Conversation

- The user can enter a non-empty prompt.
- The application sends the current conversation context to Ollama.
- The response appears incrementally as chunks arrive.
- User and assistant messages are displayed in chronological order.

### FR-2: Models

- The default model is `llama3.2`.
- The default can be changed with the `OLLAMA_MODEL` environment variable.
- Installed models are discovered from the configured Ollama server.
- The user can enter or select another model without changing source code.

### FR-3: Sessions

- New Chat creates a unique UUID session.
- Previous chats are listed by a title derived from the first user message.
- Selecting a previous chat loads all of its messages.
- Clear Chat removes all messages in the current session.
- Delete Chat removes the current session and opens a new session.

### FR-4: Persistence

- Messages are written to `data/chats.db`.
- Data remains available after application or laptop restart.
- The `chats` table contains `id`, `session_id`, `role`, `message`, and
  `timestamp`.

### FR-5: Utilities

- The interface shows estimated tokens for each message.
- The current generated response shows elapsed generation time.
- Assistant responses have a browser clipboard copy control.
- The active conversation can be downloaded as TXT or Markdown.

### FR-6: Error Handling

- Invalid input is rejected with a useful message.
- Ollama connection, missing model, database, and unexpected errors are
  logged and shown without crashing the interface.

## 6. Non-Functional Requirements

- **Privacy:** Prompts, responses, and history remain on the local machine.
- **Usability:** The UI uses a dark theme and adapts to narrow screens.
- **Maintainability:** Components are separated into UI, model, storage,
  configuration, and utility modules with type hints and docstrings.
- **Reliability:** SQLite uses transactions, WAL mode, indexes, and parameter
  binding.
- **Performance:** Only a bounded number of recent messages is sent as model
  context; conversation history itself remains fully stored.
- **Security:** User content is parameterized in SQL and escaped when embedded
  in the copy-control component.

## 7. Architecture

```text
Streamlit UI (app.py)
    |-- Chatbot (chatbot.py) ------ Ollama at localhost:11434
    |-- DatabaseManager (database.py) ------ SQLite data/chats.db
    |-- Settings (config.py)
    `-- Helpers (utils/helpers.py)
```

LangChain is intentionally omitted because direct use of the official Ollama
client is smaller, easier to understand, and sufficient for this application.

## 8. Data Model

```sql
CREATE TABLE chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    message TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
```

Indexes are created on `session_id` and `(session_id, id)`.

## 9. Acceptance Criteria

- `streamlit run app.py` opens the application.
- With Ollama running and `llama3.2` installed, a prompt produces a streamed
  response.
- Restarting Streamlit retains saved chats.
- New, load, clear, delete, copy, TXT export, and Markdown export work.
- Stopping Ollama produces a helpful local-service error instead of a crash.
- Automated tests pass for persistence, validation, and export behavior.

## 10. Constraints and Assumptions

- Ollama is installed separately and its local service is running.
- A selected model has already been pulled with `ollama pull <model>`.
- A 4 GB GPU may not fully hold larger models; Ollama can use CPU/RAM, but
  generation will be slower.
- Token counts are estimates because models use different tokenizers.
