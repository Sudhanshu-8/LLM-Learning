"""Ollama-backed chat generation service."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import Any

from ollama import Client, ResponseError

from config import Settings


LOGGER = logging.getLogger(__name__)


class ChatbotError(RuntimeError):
    """A user-facing failure while communicating with Ollama."""


class Chatbot:
    """Generate streamed chat responses through a local Ollama server."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or Client(
            host=settings.ollama_host,
            timeout=settings.request_timeout,
        )

    def list_models(self) -> list[str]:
        """Return model names currently installed in Ollama."""
        try:
            response = self.client.list()
            raw_models = getattr(response, "models", None)
            if raw_models is None and isinstance(response, dict):
                raw_models = response.get("models", [])

            model_names: list[str] = []
            for item in raw_models or []:
                name = getattr(item, "model", None) or getattr(item, "name", None)
                if not name and isinstance(item, dict):
                    name = item.get("model") or item.get("name")
                if name:
                    model_names.append(str(name))
            return sorted(set(model_names), key=str.casefold)
        except Exception as exc:
            LOGGER.warning("Could not list Ollama models: %s", exc)
            raise ChatbotError(
                "Ollama is not reachable. Start the Ollama application and "
                f"confirm it is listening at {self.settings.ollama_host}."
            ) from exc

    def stream_response(
        self,
        messages: Sequence[dict[str, str]],
        model: str | None = None,
    ) -> Iterator[str]:
        """Yield response text chunks for a conversation."""
        selected_model = (model or self.settings.default_model).strip()
        if not selected_model:
            raise ChatbotError("Select a valid Ollama model.")

        prepared_messages = self._prepare_messages(messages)
        try:
            stream = self.client.chat(
                model=selected_model,
                messages=prepared_messages,
                stream=True,
                options={"temperature": self.settings.temperature},
            )
            received_content = False
            for chunk in stream:
                content = self._extract_content(chunk)
                if content:
                    received_content = True
                    yield content
            if not received_content:
                raise ChatbotError("The model returned an empty response.")
        except ChatbotError:
            raise
        except ResponseError as exc:
            LOGGER.exception("Ollama rejected a request for %s", selected_model)
            if getattr(exc, "status_code", None) == 404:
                raise ChatbotError(
                    f"Model '{selected_model}' is not installed. Run "
                    f"'ollama pull {selected_model}' in a terminal."
                ) from exc
            raise ChatbotError(f"Ollama error: {exc}") from exc
        except Exception as exc:
            LOGGER.exception("Ollama generation failed for %s", selected_model)
            raise ChatbotError(
                "Could not generate a response. Make sure Ollama is running "
                f"at {self.settings.ollama_host} and the model is installed."
            ) from exc

    def _prepare_messages(
        self,
        messages: Sequence[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Validate roles and bound the amount of context sent to Ollama."""
        cleaned: list[dict[str, str]] = []
        for item in messages:
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant", "system"} and content:
                cleaned.append({"role": role, "content": content})

        cleaned = cleaned[-self.settings.max_history_messages :]
        if self.settings.system_prompt and not any(
            item["role"] == "system" for item in cleaned
        ):
            cleaned.insert(
                0,
                {"role": "system", "content": self.settings.system_prompt},
            )
        return cleaned

    @staticmethod
    def _extract_content(chunk: Any) -> str:
        """Extract assistant text from object- or dictionary-style SDK chunks."""
        message = getattr(chunk, "message", None)
        if message is None and isinstance(chunk, dict):
            message = chunk.get("message")

        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        return str(content or "")
