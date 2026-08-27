"""Single-file Streamlit frontend for the custom local chatbot."""

from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch

from config import APP_CONFIG
from database import ChatMessage, DatabaseManager
from inference import LocalChatbot, ModelNotReadyError
from model import GenerationSettings


st.set_page_config(
    page_title=APP_CONFIG.app_name,
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root { color-scheme: dark; }
.stApp {
    background:
        radial-gradient(circle at 75% 0%, rgba(96, 72, 220, .17),
        transparent 30rem), #0c0f15;
}
.block-container {
    max-width: 930px;
    padding-top: 1.8rem;
    padding-bottom: 7rem;
}
[data-testid="stSidebar"] {
    background: #11151d;
    border-right: 1px solid rgba(255, 255, 255, .07);
}
[data-testid="stChatMessage"] {
    background: rgba(24, 29, 39, .88);
    border: 1px solid rgba(255, 255, 255, .07);
    border-radius: 16px;
    padding: .3rem .75rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(108, 84, 238, .12);
}
.hero { padding: 1rem 0 1.5rem; }
.hero h1 {
    font-size: clamp(2rem, 5vw, 3.2rem);
    letter-spacing: -.04em;
    margin-bottom: .2rem;
}
.hero p, .muted { color: #a9b2c1; }
.model-card {
    background: #171c26;
    border: 1px solid rgba(255, 255, 255, .08);
    border-radius: 13px;
    padding: .8rem;
    margin: .5rem 0;
}
.dot {
    width: .55rem;
    height: .55rem;
    display: inline-block;
    border-radius: 50%;
    margin-right: .4rem;
}
.ready { background: #3ddc97; box-shadow: 0 0 .5rem #3ddc9788; }
.missing { background: #ff6678; }
.typing { display: inline-flex; gap: .32rem; padding: .5rem 0; }
.typing span {
    width: .42rem;
    height: .42rem;
    background: #9a87ff;
    border-radius: 50%;
    animation: bounce 1.2s infinite ease-in-out;
}
.typing span:nth-child(2) { animation-delay: .15s; }
.typing span:nth-child(3) { animation-delay: .3s; }
@keyframes bounce {
    0%, 60%, 100% { transform: translateY(0); opacity: .4; }
    30% { transform: translateY(-.3rem); opacity: 1; }
}
@media (max-width: 640px) {
    .block-container { padding: .8rem .6rem 6rem; }
    [data-testid="stChatMessage"] { padding: .2rem .4rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

COPY_BUTTON = st.components.v2.component(
    "copy_response_button",
    html=(
        '<button type="button">Copy response</button>'
        '<span aria-live="polite"></span>'
    ),
    css="""
    button {
        border: 1px solid #394150;
        border-radius: 8px;
        padding: 5px 10px;
        color: #cbd3df;
        background: #171c26;
        cursor: pointer;
        font: 13px sans-serif;
    }
    button:hover { border-color: #657087; }
    span { margin-left: 8px; color: #8fd8b8; font: 12px sans-serif; }
    """,
    js="""
    export default function(component) {
        const { data, parentElement } = component;
        const button = parentElement.querySelector("button");
        const status = parentElement.querySelector("span");

        const fallbackCopy = (text) => {
            const area = document.createElement("textarea");
            area.value = text;
            area.setAttribute("readonly", "");
            area.style.position = "fixed";
            area.style.opacity = "0";
            document.body.appendChild(area);
            area.select();
            const copied = document.execCommand("copy");
            area.remove();
            return copied;
        };

        const copyText = async () => {
            let copied = false;
            try {
                if (navigator.clipboard && window.isSecureContext) {
                    await navigator.clipboard.writeText(data.text);
                    copied = true;
                } else {
                    copied = fallbackCopy(data.text);
                }
            } catch (_) {
                copied = fallbackCopy(data.text);
            }

            button.textContent = copied ? "Copied" : "Copy failed";
            status.textContent = copied ? "Copied to clipboard" : "";
            window.setTimeout(() => {
                button.textContent = "Copy response";
                status.textContent = "";
            }, 1400);
        };

        button.addEventListener("click", copyText);
        return () => button.removeEventListener("click", copyText);
    }
    """,
)


@st.cache_resource
def get_database(path: Path) -> DatabaseManager:
    """Reuse the database manager across Streamlit reruns."""
    return DatabaseManager(path)


@st.cache_resource
def load_model(
    path: Path,
    modified_time: float,
    dataset_path: Path,
    dataset_modified_time: float,
) -> LocalChatbot:
    """Load one model instance until its checkpoint or dataset changes."""
    del modified_time, dataset_modified_time
    return LocalChatbot(path, dataset_path=dataset_path)


def checkpoint_modified_time(path: Path) -> float:
    """Return a cache key that changes when a local file changes."""
    return path.stat().st_mtime if path.exists() else 0.0


def initialize_state() -> None:
    """Initialize UI-only session values."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())


def validate_prompt(prompt: str) -> str:
    """Normalize and validate chat input."""
    normalized = prompt.strip()
    if not normalized:
        raise ValueError("Please enter a message.")
    if len(normalized) > APP_CONFIG.max_prompt_chars:
        raise ValueError(
            f"Message exceeds the {APP_CONFIG.max_prompt_chars:,}-character "
            "limit."
        )
    return normalized


def short_title(text: str, limit: int = 38) -> str:
    """Create a compact label for previous chats."""
    single_line = " ".join(text.split())
    return (
        single_line
        if len(single_line) <= limit
        else single_line[: limit - 3].rstrip() + "..."
    )


def token_estimate(text: str) -> int:
    """Report exact UTF-8 byte tokens used by this model."""
    return len(text.encode("utf-8"))


def local_time(timestamp: str) -> str:
    """Format a stored UTC timestamp in local time."""
    try:
        return datetime.fromisoformat(timestamp).astimezone().strftime(
            "%d %b, %I:%M %p"
        )
    except ValueError:
        return timestamp


def export_chat(messages: list[ChatMessage], markdown: bool) -> str:
    """Serialize the current conversation for download."""
    if markdown:
        sections = ["# My Local Chatbot Export", ""]
        for message in messages:
            role = "You" if message.role == "user" else "Assistant"
            sections.extend([f"## {role}", "", message.message, ""])
        return "\n".join(sections)

    sections = ["MY LOCAL CHATBOT EXPORT", "=" * 25, ""]
    for message in messages:
        sections.extend([message.role.upper(), message.message, ""])
    return "\n".join(sections)


def copy_button(text: str, message_id: int) -> None:
    """Render a browser clipboard control for an assistant response."""
    COPY_BUTTON(
        key=f"copy-{message_id}",
        data={"text": text},
        width="content",
        height=38,
    )


def render_message(message: ChatMessage) -> None:
    """Display one persisted message with local metadata."""
    with st.chat_message(message.role):
        st.markdown(message.message)
        st.caption(
            f"{token_estimate(message.message):,} byte tokens"
            f"  |  {local_time(message.timestamp)}"
        )
        if message.role == "assistant":
            copy_button(message.message, message.id)


def render_sidebar(
    database: DatabaseManager,
    messages: list[ChatMessage],
    chatbot: LocalChatbot | None,
) -> GenerationSettings:
    """Render all sidebar navigation and generation settings."""
    with st.sidebar:
        st.title(APP_CONFIG.app_name)
        st.caption("Your architecture. Your data. Your weights.")

        if st.button("New Chat", type="primary", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()

        clear_column, delete_column = st.columns(2)
        if clear_column.button(
            "Clear",
            use_container_width=True,
            disabled=not messages,
        ):
            database.delete_session(st.session_state.session_id)
            st.rerun()
        if delete_column.button(
            "Delete",
            use_container_width=True,
            disabled=not messages,
        ):
            database.delete_session(st.session_state.session_id)
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()

        st.divider()
        st.subheader("Model")
        if chatbot is None:
            st.markdown(
                '<div class="model-card"><span class="dot missing"></span>'
                "<strong>Not trained</strong><br><span class=\"muted\">"
                "Run python train.py</span></div>",
                unsafe_allow_html=True,
            )
        else:
            device_name = (
                torch.cuda.get_device_name(0)
                if chatbot.device.type == "cuda"
                else "CPU"
            )
            st.markdown(
                '<div class="model-card"><span class="dot ready"></span>'
                f"<strong>Checkpoint loaded</strong><br>"
                f'<span class="muted">{chatbot.parameter_count:,} parameters'
                f" | {device_name}</span></div>",
                unsafe_allow_html=True,
            )

        if st.button("Reload Checkpoint", use_container_width=True):
            load_model.clear()
            st.rerun()

        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=1.5,
            value=APP_CONFIG.default_temperature,
            step=0.1,
        )
        max_new_tokens = st.slider(
            "Maximum response tokens",
            min_value=32,
            max_value=256,
            value=APP_CONFIG.default_max_new_tokens,
            step=16,
        )
        top_k = st.slider(
            "Top-k sampling",
            min_value=1,
            max_value=100,
            value=APP_CONFIG.default_top_k,
        )

        st.divider()
        st.subheader("Previous Chats")
        sessions = database.list_sessions()
        if not sessions:
            st.caption("Saved chats will appear here.")
        for session in sessions:
            label = short_title(session.title or "Untitled chat")
            if session.session_id == st.session_state.session_id:
                label = f"> {label}"
            if st.button(
                label,
                key=f"session-{session.session_id}",
                use_container_width=True,
            ):
                st.session_state.session_id = session.session_id
                st.rerun()

        st.divider()
        st.subheader("Export")
        stem = f"chat-{st.session_state.session_id[:8]}"
        st.download_button(
            "Download TXT",
            export_chat(messages, markdown=False),
            file_name=f"{stem}.txt",
            disabled=not messages,
            use_container_width=True,
        )
        st.download_button(
            "Download Markdown",
            export_chat(messages, markdown=True),
            file_name=f"{stem}.md",
            disabled=not messages,
            use_container_width=True,
        )
        st.caption("Everything stays on this laptop.")

    return GenerationSettings(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )


def main() -> None:
    """Run the complete frontend workflow."""
    APP_CONFIG.prepare_directories()
    initialize_state()
    database = get_database(APP_CONFIG.database_path)
    messages = database.get_messages(st.session_state.session_id)

    chatbot: LocalChatbot | None = None
    model_error = ""
    try:
        chatbot = load_model(
            APP_CONFIG.checkpoint_path,
            checkpoint_modified_time(APP_CONFIG.checkpoint_path),
            APP_CONFIG.dataset_path,
            checkpoint_modified_time(APP_CONFIG.dataset_path),
        )
    except ModelNotReadyError as exc:
        model_error = str(exc)

    generation_settings = render_sidebar(database, messages, chatbot)
    st.markdown(
        '<section class="hero"><h1>Train it. Then talk to it.</h1>'
        "<p>This model runs locally from weights created on your laptop.</p>"
        "</section>",
        unsafe_allow_html=True,
    )

    if chatbot is None:
        st.warning(model_error)
        st.code(
            r".\venv\Scripts\python.exe train.py --epochs 40",
            language="powershell",
        )
    elif not messages:
        st.info(
            "The model is ready. Its answers reflect only the training data "
            "and patterns it learned from that data."
        )

    for message in messages:
        render_message(message)

    prompt_value = st.chat_input(
        "Message your model",
        max_chars=APP_CONFIG.max_prompt_chars,
        disabled=chatbot is None,
    )
    if prompt_value is None or chatbot is None:
        return

    try:
        prompt = validate_prompt(prompt_value)
        database.add_message(st.session_state.session_id, "user", prompt)
    except (ValueError, sqlite3.Error) as exc:
        st.error(str(exc))
        return

    with st.chat_message("user"):
        st.markdown(prompt)
        st.caption(f"{token_estimate(prompt):,} byte tokens")

    stored_messages = database.get_messages(st.session_state.session_id)
    model_messages = [{"role": "system", "content": APP_CONFIG.system_prompt}]
    model_messages.extend(
        {"role": item.role, "content": item.message}
        for item in stored_messages[-16:]
    )

    with st.chat_message("assistant"):
        response_area = st.empty()
        response_area.markdown(
            '<div class="typing"><span></span><span></span><span></span></div>',
            unsafe_allow_html=True,
        )
        started = time.perf_counter()
        parts: list[str] = []
        try:
            for text_chunk in chatbot.stream_response(
                model_messages,
                generation_settings,
            ):
                parts.append(text_chunk)
                response_area.markdown("".join(parts) + " ▌")

            response = "".join(parts).strip()
            if not response:
                response = (
                    "I could not form a response. Train for more epochs or "
                    "add similar examples to the dataset."
                )
            response_area.markdown(response)
            elapsed = time.perf_counter() - started
            message_id = database.add_message(
                st.session_state.session_id,
                "assistant",
                response,
            )
            st.caption(
                f"{token_estimate(response):,} byte tokens"
                f"  |  generated in {elapsed:.1f}s"
            )
            copy_button(response, message_id)
        except Exception as exc:
            response_area.empty()
            st.error(f"Local generation failed: {exc}")


if __name__ == "__main__":
    main()
