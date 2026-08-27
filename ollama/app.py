"""Streamlit entry point for the fully local Ollama chatbot."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from chatbot import Chatbot, ChatbotError
from config import SETTINGS, Settings, configure_logging
from database import ChatMessage, DatabaseError, DatabaseManager
from utils.helpers import (
    estimate_tokens,
    export_chat_markdown,
    export_chat_txt,
    format_timestamp,
    truncate_title,
    validate_user_input,
)


st.set_page_config(
    page_title=SETTINGS.app_name,
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

configure_logging(SETTINGS)
LOGGER = logging.getLogger(__name__)


@st.cache_resource
def get_database(database_path: Path) -> DatabaseManager:
    """Return one reusable database manager per Streamlit process."""
    return DatabaseManager(database_path)


@st.cache_resource
def get_chatbot(settings: Settings) -> Chatbot:
    """Return one reusable Ollama client per Streamlit process."""
    return Chatbot(settings)


def load_styles() -> None:
    """Load application-specific responsive styling."""
    css_path = Path(__file__).parent / "assets" / "styles.css"
    try:
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except OSError:
        LOGGER.warning("Could not load stylesheet at %s", css_path)


def new_session_id() -> str:
    """Create an opaque unique identifier for a conversation."""
    return str(uuid.uuid4())


def initialize_state() -> None:
    """Initialize browser-session values used by the UI."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = new_session_id()
    if "model_name" not in st.session_state:
        st.session_state.model_name = SETTINGS.default_model
    if "generation_times" not in st.session_state:
        st.session_state.generation_times = {}


def copy_response_button(text: str, message_id: int | str) -> None:
    """Render a compact copy button that writes text to the browser clipboard."""
    safe_text = json.dumps(text).replace("</", "<\\/")
    component = f"""
    <div>
      <button id="copy-{message_id}" onclick="copyText()" style="
        border: 1px solid #3a4150; border-radius: 8px; padding: 5px 10px;
        color: #cbd2df; background: #171b24; cursor: pointer; font: 13px sans-serif;
      ">Copy response</button>
    </div>
    <script>
      async function copyText() {{
        const text = {safe_text};
        const button = document.getElementById("copy-{message_id}");
        try {{
          await navigator.clipboard.writeText(text);
        }} catch (_) {{
          const area = document.createElement("textarea");
          area.value = text;
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          document.execCommand("copy");
          area.remove();
        }}
        button.textContent = "Copied";
        setTimeout(() => button.textContent = "Copy response", 1400);
      }}
    </script>
    """
    components.html(component, height=38)


def render_message(message: ChatMessage) -> None:
    """Display one stored message and its local metadata."""
    avatar = "user" if message.role == "user" else "assistant"
    with st.chat_message(avatar):
        st.markdown(message.message)
        details = (
            f"{estimate_tokens(message.message):,} estimated tokens"
            f"  |  {format_timestamp(message.timestamp)}"
        )
        generation_time = st.session_state.generation_times.get(message.id)
        if generation_time is not None:
            details += f"  |  {generation_time:.1f}s"
        st.caption(details)
        if message.role == "assistant":
            copy_response_button(message.message, message.id)


def render_sidebar(
    database: DatabaseManager,
    chatbot: Chatbot,
    messages: list[ChatMessage],
) -> str:
    """Render navigation, model controls, history, and export actions."""
    with st.sidebar:
        st.title(SETTINGS.app_name)
        st.caption("Private, local, and powered by Ollama")

        if st.button("New Chat", type="primary", use_container_width=True):
            st.session_state.session_id = new_session_id()
            st.rerun()

        first, second = st.columns(2)
        if first.button(
            "Clear Chat",
            use_container_width=True,
            disabled=not messages,
            help="Remove all messages but keep this empty chat open.",
        ):
            database.delete_session(st.session_state.session_id)
            st.session_state.generation_times.clear()
            st.rerun()

        if second.button(
            "Delete Chat",
            use_container_width=True,
            disabled=not messages,
            help="Delete this chat and start a new one.",
        ):
            database.delete_session(st.session_state.session_id)
            st.session_state.session_id = new_session_id()
            st.session_state.generation_times.clear()
            st.rerun()

        st.divider()
        st.subheader("Model Information")
        try:
            installed_models = chatbot.list_models()
            ollama_online = True
        except ChatbotError:
            installed_models = []
            ollama_online = False

        model_options = list(
            dict.fromkeys([SETTINGS.default_model, *installed_models])
        )
        if st.session_state.model_name not in model_options:
            model_options.append(st.session_state.model_name)

        selected_model = st.selectbox(
            "Ollama model",
            options=model_options,
            key="model_name",
            help="Install another model with: ollama pull <model-name>",
        )

        status_class = "status-online" if ollama_online else "status-offline"
        status_text = "Ollama connected" if ollama_online else "Ollama offline"
        st.markdown(
            f'<p class="muted"><span class="status-dot {status_class}"></span>'
            f"{status_text}</p>",
            unsafe_allow_html=True,
        )
        st.caption(f"Endpoint: {SETTINGS.ollama_host}")
        st.caption(
            f"{len(installed_models)} installed model(s)"
            if ollama_online
            else "Start Ollama, then refresh this page."
        )

        st.divider()
        st.subheader("Previous Chats")
        sessions = database.list_sessions()
        if not sessions:
            st.caption("Your saved conversations will appear here.")
        for session in sessions:
            label = truncate_title(session.title)
            if session.session_id == st.session_state.session_id:
                label = f"> {label}"
            if st.button(
                label,
                key=f"session-{session.session_id}",
                use_container_width=True,
                help=f"{session.message_count} messages",
            ):
                st.session_state.session_id = session.session_id
                st.rerun()

        st.divider()
        st.subheader("Export Chat")
        export_disabled = not messages
        file_stem = f"chat-{st.session_state.session_id[:8]}"
        st.download_button(
            "Download TXT",
            data=export_chat_txt(messages) if messages else "",
            file_name=f"{file_stem}.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=export_disabled,
        )
        st.download_button(
            "Download Markdown",
            data=export_chat_markdown(messages) if messages else "",
            file_name=f"{file_stem}.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=export_disabled,
        )

        st.caption("Chats stay in data/chats.db on this computer.")
        return selected_model


def generate_reply(
    database: DatabaseManager,
    chatbot: Chatbot,
    messages: list[ChatMessage],
    model_name: str,
) -> None:
    """Stream, display, and persist one assistant response."""
    ollama_messages = [
        {"role": item.role, "content": item.message} for item in messages
    ]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown(
            '<div class="typing" aria-label="Assistant is typing">'
            "<span></span><span></span><span></span></div>",
            unsafe_allow_html=True,
        )

        started_at = time.perf_counter()
        response_parts: list[str] = []
        try:
            for chunk in chatbot.stream_response(ollama_messages, model_name):
                response_parts.append(chunk)
                placeholder.markdown("".join(response_parts) + " ▌")

            response_text = "".join(response_parts).strip()
            elapsed = time.perf_counter() - started_at
            placeholder.markdown(response_text)
            message_id = database.add_message(
                st.session_state.session_id,
                "assistant",
                response_text,
            )
            st.session_state.generation_times[message_id] = elapsed
            st.caption(
                f"{estimate_tokens(response_text):,} estimated tokens"
                f"  |  generated in {elapsed:.1f}s"
            )
            copy_response_button(response_text, message_id)
        except (ChatbotError, DatabaseError) as exc:
            placeholder.empty()
            st.error(str(exc))
        except Exception:
            LOGGER.exception("Unexpected response generation failure")
            placeholder.empty()
            st.error(
                "An unexpected local error occurred. Details were written "
                "to logs/app.log."
            )


def main() -> None:
    """Run the Streamlit application."""
    load_styles()
    initialize_state()

    try:
        database = get_database(SETTINGS.database_path)
        chatbot = get_chatbot(SETTINGS)
        messages = database.get_messages(st.session_state.session_id)
        selected_model = render_sidebar(database, chatbot, messages)
    except DatabaseError as exc:
        st.error(str(exc))
        st.stop()

    st.markdown(
        '<section class="hero"><h1>How can I help?</h1>'
        "<p>Ask anything. Your conversation stays on this laptop.</p></section>",
        unsafe_allow_html=True,
    )

    if not messages:
        st.info(
            "Start a conversation below. For the first run, make sure Ollama "
            f"is open and run `ollama pull {selected_model}` in a terminal."
        )

    for message in messages:
        render_message(message)

    submitted_prompt = st.chat_input(
        "Message your local model",
        max_chars=SETTINGS.max_prompt_chars,
    )
    if submitted_prompt is None:
        return

    try:
        prompt = validate_user_input(
            submitted_prompt,
            SETTINGS.max_prompt_chars,
        )
        database.add_message(st.session_state.session_id, "user", prompt)
        messages = database.get_messages(st.session_state.session_id)
    except (ValueError, DatabaseError) as exc:
        st.error(str(exc))
        return

    with st.chat_message("user"):
        st.markdown(prompt)
        st.caption(f"{estimate_tokens(prompt):,} estimated tokens")

    generate_reply(database, chatbot, messages, selected_model)


if __name__ == "__main__":
    main()
