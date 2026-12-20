"""Provider-independent VLM orchestration, context serialization, and prompt service."""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.core.exceptions import VLMError, VLMResponseError
from app.modules.vlm import BaseVLMProvider, create_vlm_provider

logger = logging.getLogger("visionassist.vlm_service")

_MIN_CONFIDENT_OBJECT_FOR_PROMPT = 0.40

_COORDINATE_ARRAY_RE = re.compile(
    r"^\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*\s*\]$"
)
_NUMBERED_LIST_STUB_RE = re.compile(r"^\d+\.\s+\S+(?:\s+\S+)?\.?$")

# Parenthetical or trailing metric fragments that can be safely removed if the
# rest of the sentence is natural prose.
_STRIPPABLE_METRIC_CLAUSE_RE = re.compile(
    r"(?:\(\s*(?:(?:high|medium|low|unknown)\s+(?:confidence|ocr)"
    r"|(?:object\s+detail\s+|confidence\s+|depth\s+)?score(?:\s*(?:of|:))?\s*\d+(?:\.\d+)?[^)]*"
    r"|relative\s+depth(?:\s+(?:category|score))?(?:\s*(?::|of))?[^)]*"
    r"|\d+(?:\.\d+)?%\s*(?:near|middle|far)[^)]*"
    r"|verified\s+scene\s+context[^)]*)\s*\)"
    r"|(?:(?<=\A)|(?<=[.!?]\s))(?:\s*)(?:Relative\s+depth\s+summary\s*:.*?(?:\.(?=\s|$)|$)"
    r"|Relative\s+depth\s+information\s+is\s+unavailable\.?))",
    re.IGNORECASE,
)

# Remaining internal metrics, pipeline names, or detection-report templates
# that must not reach end users.
_DISALLOWED_METADATA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:object\s+detail\s+score|detail\s+score|confidence\s+score|"
        r"depth\s+score|association\s+confidence|association\s+method|"
        r"relative\s+depth\s+(?:category|summary|score|delta)|"
        r"verified\s+scene\s+context)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d+\s+[a-z][a-z0-9 _-]{0,30}\bdetections?\s+(?:is|are)\s+present\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:score|confidence)\s*(?:of|:)?\s*0\.\d+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:YOLO\d*\w*|PaddleOCR|Depth\s+Anything|Context\s+Fusion|VLM)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bOCR\b"),
    re.compile(r"\b(?:object|text)_\d+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:at\s+position\s+\d+(?:\.\d+)?\s+and\s+\d+(?:\.\d+)?|"
        r"\d+(?:\.\d+)?%\s*(?:near|middle|far)|"
        r"category\s+of\s+\d+(?:\.\d+)?%)\b",
        re.IGNORECASE,
    ),
)

_RAW_FACT_METRIC_RE = re.compile(
    r"(?:\bscore\b|\bdetection(?:s)?\s+(?:is|are)\s+present\b|%"
    r"|no\s+objects\s+or\s+text\s+were\s+detected|"
    r"relative\s+depth\s+information\s+is\s+unavailable|"
    r"\bobject_\d+\b|\bassociation_method\b)",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "Describe what is visible in this image in 2 to 4 plain English sentences for Text-to-Speech "
    "using near, middle, far depth when helpful, without inventing details, distances in meters or feet, "
    "scores, percentages, or technical jargon."
)

_FALLBACK_SYSTEM_PROMPT = (
    "Describe what is visible in this image in 2 to 3 clear, factual English sentences for a visually impaired "
    "listener. Do not invent details, output coordinates, or report distances in meters or feet."
)

_FALLBACK_USER_PROMPT = "Describe what is visible in this image."


@dataclass(slots=True)
class VLMDescriptionResult:
    """Result returned by VLMService after validation and timing."""

    description: str
    elapsed_ms: float
    provider: str
    model: str


def _confidence_tier(confidence: Any) -> str:
    """Convert a numeric confidence score into a compact qualitative tier."""
    try:
        score = float(confidence)
    except (TypeError, ValueError):
        return "unknown"
    if score >= 0.85:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def serialize_scene_context(scene_context: dict[str, Any] | None) -> str:
    """Serialize Phase 4 context into a compact, natural-language prompt block."""
    if not isinstance(scene_context, dict) or not scene_context:
        return "Verified scene context is unavailable."

    parts: list[str] = []
    objects = scene_context.get("objects")
    id_to_label: dict[str, str] = {}

    if isinstance(objects, list) and objects:
        counts = Counter(
            str(obj.get("label", "object"))
            for obj in objects
            if isinstance(obj, dict)
        )
        count_summary = ", ".join(
            f"{count} {label}" for label, count in sorted(counts.items())
        )
        parts.append(f"Detected objects: {count_summary}.")

        obj_clauses: list[str] = []
        for obj in objects[:12]:
            if not isinstance(obj, dict):
                continue
            obj_id = str(obj.get("object_id", ""))
            label = str(obj.get("label", "object"))
            if obj_id:
                id_to_label[obj_id] = label

            desc = f"{label} ({_confidence_tier(obj.get('confidence'))} confidence)"
            pos = obj.get("image_position")
            if isinstance(pos, dict) and pos.get("horizontal") and pos.get("vertical"):
                desc += f" in the {pos['vertical']} {pos['horizontal']} of the frame"

            rel_depth = obj.get("relative_depth")
            if isinstance(rel_depth, dict) and rel_depth.get("category"):
                desc += f" at {rel_depth['category']} relative depth"

            assoc_texts = obj.get("associated_text")
            if isinstance(assoc_texts, list) and assoc_texts:
                snippets = [
                    f"'{item['text']}' ({_confidence_tier(item.get('confidence'))} OCR)"
                    for item in assoc_texts[:4]
                    if isinstance(item, dict) and item.get("text")
                ]
                if snippets:
                    desc += " with text " + ", ".join(snippets)

            obj_clauses.append(desc)
        if obj_clauses:
            parts.append("Object details: " + "; ".join(obj_clauses) + ".")
    else:
        parts.append("Detected objects: none.")

    recognized_text = scene_context.get("recognized_text")
    if isinstance(recognized_text, list) and recognized_text:
        unassociated: list[str] = []
        for item in recognized_text[:8]:
            if not isinstance(item, dict) or not item.get("text"):
                continue
            if item.get("associated_object_id") is None:
                tier = _confidence_tier(item.get("confidence"))
                unassociated.append(f"'{item['text']}' ({tier} OCR)")
        if unassociated:
            parts.append("Other visible text: " + ", ".join(unassociated) + ".")

    relationships = scene_context.get("relationships")
    if isinstance(relationships, list) and relationships:
        rel_clauses: list[str] = []
        for rel in relationships[:8]:
            if not isinstance(rel, dict):
                continue
            subj = id_to_label.get(str(rel.get("subject_id", "")), "object")
            obj = id_to_label.get(str(rel.get("object_id", "")), "object")
            relation = str(rel.get("relation", "")).replace("_", " ")
            if relation:
                rel_clauses.append(f"{subj} {relation} {obj}")
        if rel_clauses:
            parts.append("Spatial relations: " + "; ".join(rel_clauses) + ".")

    scene_facts = scene_context.get("scene_facts")
    if isinstance(scene_facts, list) and scene_facts:
        cleaned_facts = [
            re.sub(r"\bobject_\d+\s*", "", str(fact)).strip()
            for fact in scene_facts[:6]
            if isinstance(fact, str)
            and fact.strip()
            and not _RAW_FACT_METRIC_RE.search(fact)
        ]
        if cleaned_facts:
            parts.append("Key facts: " + " ".join(cleaned_facts))

    return " ".join(parts) if parts else "Verified scene context is unavailable."


def _is_confident_for_prompt(item: dict[str, Any]) -> bool:
    """Keep strong detections or unit-test items without confidence; drop weak noise."""
    raw_conf = item.get("confidence")
    if raw_conf is None:
        return True
    try:
        return float(raw_conf) >= _MIN_CONFIDENT_OBJECT_FOR_PROMPT
    except (TypeError, ValueError):
        return False


def _serialize_prompt_hints(scene_context: dict[str, Any] | None) -> str:
    """Build compact, plain-English visual hints free of scores, IDs, or percentages."""
    if not isinstance(scene_context, dict) or not scene_context:
        return "general visual surroundings"

    hint_sections: list[str] = []
    objects = scene_context.get("objects")
    if isinstance(objects, list) and objects:
        object_hints: list[str] = []
        for obj in objects[:6]:
            if not isinstance(obj, dict) or not _is_confident_for_prompt(obj):
                continue
            label = str(obj.get("label", "")).strip()
            if not label:
                continue
            desc = label
            pos = obj.get("image_position")
            if isinstance(pos, dict) and pos.get("horizontal") and pos.get("vertical"):
                desc += f" in {pos['vertical']} {pos['horizontal']}"
            rel_depth = obj.get("relative_depth")
            if isinstance(rel_depth, dict) and rel_depth.get("category"):
                desc += f" ({rel_depth['category']} depth)"
            object_hints.append(desc)
        if object_hints:
            hint_sections.append("elements " + ", ".join(object_hints))

    recognized_text = scene_context.get("recognized_text")
    if isinstance(recognized_text, list) and recognized_text:
        text_hints = [
            str(item["text"]).strip()
            for item in recognized_text[:4]
            if isinstance(item, dict)
            and str(item.get("text", "")).strip()
            and _is_confident_for_prompt(item)
        ]
        if text_hints:
            hint_sections.append("readable text " + ", ".join(text_hints))

    if not hint_sections:
        return "general visual surroundings"
    return "; ".join(hint_sections)


def build_accessibility_prompts(
    scene_context: dict[str, Any] | None,
) -> tuple[str, str]:
    """Construct concise system and user prompts compatible with small VLMs."""
    hints = _serialize_prompt_hints(scene_context)
    user_prompt = (
        f"Describe what is visible in this image for a listener (Verified scene context: {hints})."
    )
    return _SYSTEM_PROMPT, user_prompt


def _strip_metric_clauses(text: str) -> tuple[str, bool]:
    """Deterministically remove trailing/parenthetical metric artifacts if any."""
    stripped, count = _STRIPPABLE_METRIC_CLAUSE_RE.subn(" ", text)
    if count == 0:
        return text, False
    # Clean spacing and dangling punctuation introduced by stripping clauses.
    normalized = re.sub(r"\s+", " ", stripped).strip()
    normalized = re.sub(r"\s+([,.;:!?])", r"\1", normalized)
    normalized = re.sub(r"\(\s*\)", "", normalized).strip()
    return normalized, True


def _clean_description(raw_text: str) -> str:
    """Normalize prose, strip safe metric clauses, and reject leaked metadata."""
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise VLMResponseError(
            "VLM returned an empty scene description.",
            reason_code="empty_response",
        )
    if _COORDINATE_ARRAY_RE.match(cleaned):
        raise VLMResponseError(
            "VLM returned coordinate output instead of a scene description.",
            reason_code="coordinate_array",
        )
    if not any(ch.isalpha() for ch in cleaned):
        raise VLMResponseError(
            "VLM returned a non-text scene description.",
            reason_code="malformed_response",
        )
    if _NUMBERED_LIST_STUB_RE.match(cleaned):
        raise VLMResponseError(
            "VLM returned a list stub instead of a scene description.",
            reason_code="malformed_response",
        )

    cleaned, had_stripped_metrics = _strip_metric_clauses(cleaned)
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        raise VLMResponseError(
            "VLM output contained only internal metrics.",
            reason_code="technical_metadata",
        )

    for pattern in _DISALLOWED_METADATA_PATTERNS:
        if pattern.search(cleaned):
            raise VLMResponseError(
                "VLM output exposed internal detection metrics or technical metadata.",
                reason_code="technical_metadata",
            )

    alpha_words = re.findall(r"[A-Za-z]+", cleaned)
    if len(alpha_words) < (4 if had_stripped_metrics else 3):
        raise VLMResponseError(
            "VLM output was too short or fragmented to be a scene description.",
            reason_code="technical_metadata" if had_stripped_metrics else "malformed_response",
        )

    return cleaned


class VLMService:
    """Coordinates prompt preparation, provider invocation, and output validation."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: BaseVLMProvider | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._provider = provider or create_vlm_provider(self._settings)

    @property
    def provider(self) -> BaseVLMProvider:
        """Return the configured VLM provider."""
        return self._provider

    def close(self) -> None:
        """Release underlying provider resources."""
        self._provider.close()

    def describe_scene(
        self,
        *,
        image_bytes: bytes,
        scene_context: dict[str, Any] | None,
    ) -> VLMDescriptionResult:
        """Generate and validate a concise accessibility description."""
        if not image_bytes:
            raise VLMError("Cannot describe an empty image.")

        system_prompt, user_prompt = build_accessibility_prompts(scene_context)

        start = time.perf_counter()
        used_fallback = False
        try:
            raw_description = self._provider.generate_description(
                image_bytes=image_bytes,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            description = _clean_description(raw_description)
        except VLMResponseError as first_exc:
            used_fallback = True
            logger.warning(
                "VLM returned invalid response on primary prompt; retrying once with caption fallback",
                extra={
                    "reason_code": first_exc.reason_code,
                    "vlm_provider": self._provider.provider_name,
                    "vlm_model": self._provider.model_name,
                },
            )
            raw_description = self._provider.generate_description(
                image_bytes=image_bytes,
                system_prompt=_FALLBACK_SYSTEM_PROMPT,
                user_prompt=_FALLBACK_USER_PROMPT,
            )
            description = _clean_description(raw_description)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        logger.info(
            "VLM scene description generated",
            extra={
                "vlm_ms": elapsed_ms,
                "vlm_provider": self._provider.provider_name,
                "vlm_model": self._provider.model_name,
                "used_fallback_prompt": used_fallback,
            },
        )

        return VLMDescriptionResult(
            description=description,
            elapsed_ms=elapsed_ms,
            provider=self._provider.provider_name,
            model=self._provider.model_name,
        )
