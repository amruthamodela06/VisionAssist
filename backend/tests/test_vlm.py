"""Unit tests for Phase 5 VLM provider (Ollama) and VLMService (offline, mocked)."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import (
    VLMError,
    VLMResponseError,
    VLMTimeoutError,
    VLMUnavailableError,
)
from app.modules.vlm import BaseVLMProvider, OllamaVLMProvider
from app.services.vlm_service import (
    VLMService,
    build_accessibility_prompts,
    serialize_scene_context,
)


def _mock_client(handler: Any, base_url: str = "http://localhost:11434") -> httpx.Client:
    return httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# OllamaVLMProvider unit tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://localhost:11434",
    "http://127.0.0.1:11434",
    "http://[::1]:11434",
    "http://host.docker.internal:11434",
    "https://vlm.example.com",
])
def test_vlm_allowed_urls(url: str) -> None:
    assert Settings(vlm_base_url=url).vlm_base_url == url


@pytest.mark.parametrize("url", [
    "http://vlm.example.com",
    "http://192.168.1.50:11434",
    "http://localhost.example.com",
])
def test_vlm_rejects_remote_http_without_opt_in(url: str) -> None:
    with pytest.raises(ValueError, match="requires HTTPS"):
        Settings(vlm_base_url=url)


@pytest.mark.parametrize("url", ["", "ftp://example.com", "https://"])
def test_vlm_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(ValueError):
        Settings(vlm_base_url=url)


def test_vlm_remote_http_explicit_opt_in() -> None:
    url = "http://vlm.example.com"
    settings = Settings(
        vlm_base_url=url,
        vlm_allow_insecure_http=True,
    )
    assert settings.vlm_base_url == url


def test_vlm_http_opt_in_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("VLM_BASE_URL", "http://vlm.example.com")
    monkeypatch.setenv("VLM_ALLOW_INSECURE_HTTP", "false")

    with pytest.raises(ValueError, match="requires HTTPS"):
        Settings.from_env()

    monkeypatch.setenv("VLM_ALLOW_INSECURE_HTTP", "true")
    assert Settings.from_env().vlm_allow_insecure_http is True


def test_vlm_provider_rejects_remote_http_override() -> None:
    with pytest.raises(ValueError, match="requires HTTPS"):
        OllamaVLMProvider(base_url="http://vlm.example.com")


def test_vlm_provider_rejects_insecure_client_override() -> None:
    with _mock_client(
        lambda request: httpx.Response(200),
        base_url="http://vlm.example.com",
    ) as client:
        with pytest.raises(ValueError, match="requires HTTPS"):
            OllamaVLMProvider(http_client=client)


def test_ollama_provider_success_and_payload_structure() -> None:
    """Verify /api/chat payload structure, Base64 image, and response parsing."""
    captured: dict[str, Any] = {}
    sample_bytes = b"\xff\xd8\xff\xe0test-jpeg-bytes"

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "  A bus is near the center.  "}},
        )

    settings = Settings(
        vlm_model="moondream:latest",
        vlm_base_url="http://localhost:11434",
        vlm_max_tokens=160,
        vlm_temperature=0.1,
        vlm_context_window=2048,
    )
    client = _mock_client(_handler, base_url=settings.vlm_base_url)
    provider = OllamaVLMProvider(settings=settings, http_client=client)

    text = provider.generate_description(
        image_bytes=sample_bytes,
        system_prompt="System grounding rules",
        user_prompt="Describe this image",
    )

    assert text == "A bus is near the center."
    assert captured["method"] == "POST"
    assert captured["url"] == "http://localhost:11434/api/chat"
    body = captured["body"]
    assert body["model"] == "moondream:latest"
    assert body["stream"] is False
    assert body["options"] == {
        "temperature": 0.1,
        "repeat_penalty": 1.25,
        "num_predict": 160,
        "num_ctx": 2048,
    }
    assert len(body["messages"]) == 2
    assert body["messages"][0] == {
        "role": "system",
        "content": "System grounding rules",
    }
    assert body["messages"][1]["role"] == "user"
    assert body["messages"][1]["content"] == "Describe this image"
    assert body["messages"][1]["images"] == [base64.b64encode(sample_bytes).decode("ascii")]


def test_ollama_provider_connection_refused() -> None:
    """Verify ConnectError maps to VLMUnavailableError."""

    def _handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    provider = OllamaVLMProvider(http_client=_mock_client(_handler))
    with pytest.raises(VLMUnavailableError):
        provider.generate_description(
            image_bytes=b"img", system_prompt="sys", user_prompt="usr"
        )


def test_ollama_provider_connect_and_read_timeouts() -> None:
    """Verify ConnectTimeout and ReadTimeout map to VLMTimeoutError."""

    def _connect_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("Connect timed out", request=request)

    def _read_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    p1 = OllamaVLMProvider(http_client=_mock_client(_connect_timeout))
    with pytest.raises(VLMTimeoutError):
        p1.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")

    p2 = OllamaVLMProvider(http_client=_mock_client(_read_timeout))
    with pytest.raises(VLMTimeoutError):
        p2.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")


def test_ollama_provider_model_unavailable_and_http_errors() -> None:
    """Verify HTTP 404 and 500 responses raise VLMUnavailableError."""
    p_404 = OllamaVLMProvider(
        http_client=_mock_client(lambda req: httpx.Response(404, json={"error": "model not found"}))
    )
    with pytest.raises(VLMUnavailableError, match="unavailable"):
        p_404.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")

    p_500 = OllamaVLMProvider(
        http_client=_mock_client(lambda req: httpx.Response(500, text="internal error"))
    )
    with pytest.raises(VLMUnavailableError):
        p_500.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")


def test_ollama_provider_malformed_json_and_empty_description() -> None:
    """Verify malformed JSON, missing message, and empty content raise VLMResponseError with reason codes."""
    p_bad_json = OllamaVLMProvider(
        http_client=_mock_client(lambda req: httpx.Response(200, content=b"{not-json"))
    )
    with pytest.raises(VLMResponseError, match="malformed JSON") as exc_bad_json:
        p_bad_json.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")
    assert exc_bad_json.value.reason_code == "malformed_response"

    p_missing_msg = OllamaVLMProvider(
        http_client=_mock_client(lambda req: httpx.Response(200, json={"done": True}))
    )
    with pytest.raises(VLMResponseError, match="missing 'message'") as exc_missing:
        p_missing_msg.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")
    assert exc_missing.value.reason_code == "malformed_response"

    p_empty = OllamaVLMProvider(
        http_client=_mock_client(
            lambda req: httpx.Response(200, json={"message": {"content": "   "}})
        )
    )
    with pytest.raises(VLMResponseError, match="empty") as exc_empty:
        p_empty.generate_description(image_bytes=b"img", system_prompt="s", user_prompt="u")
    assert exc_empty.value.reason_code == "empty_response"


# ---------------------------------------------------------------------------
# VLMService & context serialization unit tests
# ---------------------------------------------------------------------------


def test_context_serialization_includes_objects_ocr_depth_and_relations() -> None:
    """Verify Phase 4 context is compactly serialized with all grounded signals."""
    context = {
        "status": "success",
        "objects": [
            {
                "object_id": "object_1",
                "label": "bus",
                "confidence": 0.94,
                "image_position": {"horizontal": "center", "vertical": "middle"},
                "relative_depth": {"score": 0.36, "category": "middle"},
                "associated_text": [
                    {"text": "EMT", "confidence": 0.99},
                ],
            },
            {
                "object_id": "object_2",
                "label": "person",
                "confidence": 0.88,
                "image_position": {"horizontal": "left", "vertical": "middle"},
                "relative_depth": {"score": 0.68, "category": "near"},
                "associated_text": [],
            },
        ],
        "recognized_text": [
            {"text": "EMT", "confidence": 0.99, "associated_object_id": "object_1"},
            {"text": "STOP", "confidence": 0.92, "associated_object_id": None},
        ],
        "relationships": [
            {"subject_id": "object_2", "relation": "left_of", "object_id": "object_1"},
            {"subject_id": "object_2", "relation": "closer_than", "object_id": "object_1"},
        ],
        "scene_facts": [
            "1 bus detection is present.",
            "object_2 (person) has a relative depth category of near (score 0.68).",
        ],
    }

    serialized = serialize_scene_context(context)
    assert "bus" in serialized
    assert "person" in serialized
    assert "middle center" in serialized
    assert "middle relative depth" in serialized
    assert "near relative depth" in serialized
    assert "'EMT' (high OCR)" in serialized
    assert "Other visible text: 'STOP' (high OCR)" in serialized
    assert "person left of bus" in serialized
    assert "person closer than bus" in serialized
    assert "object_1" not in serialized
    assert "object_2" not in serialized


def test_accessibility_prompt_enforces_grounding_rules() -> None:
    """Verify system/user prompts enforce strict accessibility and grounding rules."""
    sys_prompt, usr_prompt = build_accessibility_prompts({"objects": [], "scene_facts": []})
    lower_sys = sys_prompt.lower()
    assert "2 to 4" in lower_sys
    assert "text-to-speech" in lower_sys
    assert "without inventing" in lower_sys
    assert "near, middle, far" in lower_sys
    assert "meters or feet" in lower_sys
    assert "Verified scene context" in usr_prompt


def test_context_serialization_empty_and_invalid_inputs() -> None:
    """Verify empty and malformed contexts never crash serialization."""
    assert serialize_scene_context(None) == "Verified scene context is unavailable."
    assert serialize_scene_context({}) == "Verified scene context is unavailable."
    invalid_ctx: Any = {"objects": "bad", "recognized_text": 123, "relationships": None}
    out = serialize_scene_context(invalid_ctx)
    assert "Detected objects: none." in out


def test_vlm_service_cleans_output_and_records_timing() -> None:
    """Verify VLMService strips quotes/whitespace, rejects coordinate arrays, and records timing."""

    class _FakeProvider(BaseVLMProvider):
        def __init__(self, reply: str) -> None:
            self._reply = reply

        @property
        def provider_name(self) -> str:
            return "ollama"

        @property
        def model_name(self) -> str:
            return "moondream:latest"

        def generate_description(self, *, image_bytes: bytes, system_prompt: str, user_prompt: str) -> str:
            return self._reply

    service = VLMService(
        settings=Settings(),
        provider=_FakeProvider('  "A bus is in the middle center of the frame.   A person is near on the left."  '),
    )
    res = service.describe_scene(image_bytes=b"fake-jpg", scene_context=None)

    assert res.description == "A bus is in the middle center of the frame. A person is near on the left."
    assert res.elapsed_ms >= 0.0
    assert res.provider == "ollama"
    assert res.model == "moondream:latest"

    coord_service = VLMService(settings=Settings(), provider=_FakeProvider("[0.0, 0.3, 0.25, 0.86]"))
    with pytest.raises(VLMResponseError, match="coordinate") as exc_coord:
        coord_service.describe_scene(image_bytes=b"fake-jpg", scene_context=None)
    assert exc_coord.value.reason_code == "coordinate_array"

    spam_service = VLMService(settings=Settings(), provider=_FakeProvider("!!!"))
    with pytest.raises(VLMResponseError, match="non-text") as exc_spam:
        spam_service.describe_scene(image_bytes=b"fake-jpg", scene_context=None)
    assert exc_spam.value.reason_code == "malformed_response"

    with pytest.raises(VLMError):
        service.describe_scene(image_bytes=b"", scene_context=None)


def test_vlm_service_fallback_retry_succeeds_once_and_does_not_retry_timeout() -> None:
    """Verify one controlled fallback retry on coordinate/empty/non-text responses without infinite retries."""

    class _SequenceProvider(BaseVLMProvider):
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.prompts: list[tuple[str, str]] = []

        @property
        def provider_name(self) -> str:
            return "ollama"

        @property
        def model_name(self) -> str:
            return "moondream:latest"

        def generate_description(
            self, *, image_bytes: bytes, system_prompt: str, user_prompt: str
        ) -> str:
            self.prompts.append((system_prompt, user_prompt))
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return str(item)

    # Succeeds on the single fallback retry without structured scene context.
    retry_provider = _SequenceProvider(
        [
            "[0.12, 0.3, 1.0, 0.86]",
            "A transit bus is parked along the street with several people nearby.",
        ]
    )
    service = VLMService(settings=Settings(), provider=retry_provider)
    result = service.describe_scene(
        image_bytes=b"fake-jpg",
        scene_context={"objects": [{"label": "bus"}], "scene_facts": ["1 bus detection is present."]},
    )
    assert result.description == "A transit bus is parked along the street with several people nearby."
    assert len(retry_provider.prompts) == 2
    assert "Verified scene context" in retry_provider.prompts[0][1]
    assert "Verified scene context" not in retry_provider.prompts[1][1]

    # Fails cleanly after one retry if the second attempt is also invalid.
    failing_provider = _SequenceProvider(["[0.1, 0.2, 0.3, 0.4]", "   ", "Should never be reached"])
    failing_service = VLMService(settings=Settings(), provider=failing_provider)
    with pytest.raises(VLMResponseError) as exc_fail:
        failing_service.describe_scene(image_bytes=b"fake-jpg", scene_context=None)
    assert exc_fail.value.reason_code == "empty_response"
    assert len(failing_provider.prompts) == 2

    # Timeout errors must not trigger fallback retries.
    timeout_provider = _SequenceProvider([VLMTimeoutError("timed out"), "Never called"])
    timeout_service = VLMService(settings=Settings(), provider=timeout_provider)
    with pytest.raises(VLMTimeoutError):
        timeout_service.describe_scene(image_bytes=b"fake-jpg", scene_context=None)
    assert len(timeout_provider.prompts) == 1
