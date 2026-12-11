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

_COORDINATE_ARRAY_RE = re.compile(
    r"^\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*\s*\]$"
)

_SYSTEM_PROMPT = (
    "Describe what is visible in this scene in 2 to 4 plain English sentences for a visually impaired person "
    "to hear via Text-to-Speech. Use the verified counts, labels, frame positions, relative depth categories "
    "(near, middle, far), and clear readable text below, without inventing details, distances in meters or feet, "
    "safety claims, or technical jargon."
)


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
            if isinstance(fact, str) and fact.strip()
        ]
        if cleaned_facts:
            parts.append("Key facts: " + " ".join(cleaned_facts))

    return " ".join(parts) if parts else "Verified scene context is unavailable."


def build_accessibility_prompts(
    scene_context: dict[str, Any] | None,
) -> tuple[str, str]:
    """Construct system and user prompts grounded in Phase 4 context."""
    serialized = serialize_scene_context(scene_context)
    user_prompt = f"Verified scene context: {serialized}"
    return _SYSTEM_PROMPT, user_prompt


def _clean_description(raw_text: str) -> str:
    """Normalize whitespace, strip stray quotes, and reject non-prose artifacts."""
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if _COORDINATE_ARRAY_RE.match(cleaned):
        raise VLMResponseError("VLM returned coordinate output instead of a scene description.")
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        raise VLMResponseError("VLM returned an empty or non-text scene description.")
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
        raw_description = self._provider.generate_description(
            image_bytes=image_bytes,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        description = _clean_description(raw_description)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        logger.info(
            "VLM scene description generated",
            extra={
                "vlm_ms": elapsed_ms,
                "vlm_provider": self._provider.provider_name,
                "vlm_model": self._provider.model_name,
            },
        )

        return VLMDescriptionResult(
            description=description,
            elapsed_ms=elapsed_ms,
            provider=self._provider.provider_name,
            model=self._provider.model_name,
        )
