"""Vision-Language Model (VLM) provider abstraction and Ollama client (Phase 5)."""

from __future__ import annotations

import base64
import logging
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.core.config import Settings, normalize_vlm_base_url
from app.core.exceptions import (
    VLMError,
    VLMResponseError,
    VLMTimeoutError,
    VLMUnavailableError,
)

logger = logging.getLogger("visionassist.vlm")


class BaseVLMProvider(ABC):
    """Provider-independent interface for multimodal scene description generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider identifier (e.g., 'ollama')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model identifier."""

    @abstractmethod
    def generate_description(
        self,
        *,
        image_bytes: bytes,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a natural-language scene description from image bytes and prompts."""

    def close(self) -> None:
        """Release any underlying HTTP client resources."""


class OllamaVLMProvider(BaseVLMProvider):
    """Ollama `/api/chat` multimodal VLM provider using a reusable HTTPX client."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        context_window: int | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        active_settings = settings or Settings()
        self._model = (model if model is not None else active_settings.vlm_model).strip()
        self._base_url = normalize_vlm_base_url(
            base_url if base_url is not None else active_settings.vlm_base_url,
            allow_insecure_http=active_settings.vlm_allow_insecure_http,
        )

        if http_client is not None:
            normalize_vlm_base_url(
                str(http_client.base_url),
                allow_insecure_http=active_settings.vlm_allow_insecure_http,
            )
        self._timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else active_settings.vlm_timeout_seconds
        )
        self._max_tokens = (
            max_tokens if max_tokens is not None else active_settings.vlm_max_tokens
        )
        self._temperature = (
            temperature if temperature is not None else active_settings.vlm_temperature
        )
        self._context_window = (
            context_window
            if context_window is not None
            else active_settings.vlm_context_window
        )

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(
                timeout=self._timeout_seconds,
                connect=min(10.0, self._timeout_seconds),
            ),
        )

    @property
    def provider_name(self) -> str:
        """Return 'ollama'."""
        return "ollama"

    @property
    def model_name(self) -> str:
        """Return the configured Ollama model tag."""
        return self._model

    @property
    def base_url(self) -> str:
        """Return the configured Ollama base URL."""
        return self._base_url

    def close(self) -> None:
        """Close the managed HTTPX client on application shutdown."""
        if self._owns_client:
            self._client.close()

    def generate_description(
        self,
        *,
        image_bytes: bytes,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Send a Base64-encoded image and grounded prompt to Ollama `/api/chat`."""
        if not image_bytes:
            raise VLMError("Empty image bytes provided to VLM provider.")

        encoded_image = base64.b64encode(image_bytes).decode("ascii")
        messages: list[dict[str, Any]] = []
        if system_prompt and system_prompt.strip():
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt.strip(),
                }
            )
        messages.append(
            {
                "role": "user",
                "content": user_prompt.strip(),
                "images": [encoded_image],
            }
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "repeat_penalty": 1.25,
                "num_predict": self._max_tokens,
                "num_ctx": self._context_window,
            },
        }

        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            logger.warning(
                "Ollama request timed out",
                extra={"model": self._model},
            )
            raise VLMTimeoutError("VLM request timed out.") from exc
        except httpx.ConnectError as exc:
            logger.warning(
                "Unable to connect to Ollama endpoint",
                extra={"model": self._model},
            )
            raise VLMUnavailableError("VLM service is unavailable.") from exc
        except httpx.RequestError as exc:
            logger.warning(
                "Ollama transport error: %s",
                type(exc).__name__,
                extra={"model": self._model},
            )
            raise VLMUnavailableError("VLM transport error occurred.") from exc

        if response.status_code == 404:
            logger.warning(
                "Ollama model or endpoint not found (HTTP 404)",
                extra={"model": self._model, "status_code": 404},
            )
            raise VLMUnavailableError("Configured VLM model is unavailable.")

        if response.status_code >= 400:
            logger.warning(
                "Ollama returned HTTP error",
                extra={"model": self._model, "status_code": response.status_code},
            )
            raise VLMUnavailableError(
                f"VLM service returned an error (HTTP {response.status_code})."
            )

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("Ollama returned malformed JSON response")
            raise VLMResponseError(
                "VLM returned malformed JSON.",
                reason_code="malformed_response",
            ) from exc

        if not isinstance(data, dict):
            raise VLMResponseError(
                "VLM returned an unexpected response format.",
                reason_code="malformed_response",
            )

        if isinstance(data.get("error"), str) and data["error"].strip():
            logger.warning("Ollama reported model error in JSON body")
            raise VLMUnavailableError("VLM provider reported an error.")

        message = data.get("message")
        if not isinstance(message, dict):
            raise VLMResponseError(
                "VLM response missing 'message' object.",
                reason_code="malformed_response",
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise VLMResponseError(
                "VLM returned an empty scene description.",
                reason_code="empty_response",
            )

        return content.strip()


def create_vlm_provider(settings: Settings) -> BaseVLMProvider:
    """Instantiate the configured VLM provider from application settings."""
    if settings.vlm_provider == "ollama":
        return OllamaVLMProvider(settings=settings)
    raise ValueError(f"Unsupported VLM provider: {settings.vlm_provider}")


SceneDescriber = OllamaVLMProvider
