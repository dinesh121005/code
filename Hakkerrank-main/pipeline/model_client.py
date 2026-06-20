"""Gemini multimodal structured-output client with retry and caching."""

import json
import random
import time
from typing import Any

from config.constants import (
    CLAIM_STATUSES, ISSUE_TYPES, MODEL_NAME, OBJECT_PARTS, RISK_FLAGS, SEVERITIES,
)
from pipeline.cache import ResponseCache
from pipeline.data_loading import ImageEvidence
from pipeline.prompts import SYSTEM_INSTRUCTION


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence_standard_met": {"type": "boolean"},
        "evidence_standard_met_reason": {"type": "string"},
        "risk_flags": {
            "type": "array", "items": {"type": "string", "enum": RISK_FLAGS}
        },
        "issue_type": {"type": "string", "enum": ISSUE_TYPES},
        "object_part": {
            "type": "string",
            "enum": sorted({
                part
                for object_parts in OBJECT_PARTS.values()
                for part in object_parts
            }),
        },
        "claim_status": {"type": "string", "enum": CLAIM_STATUSES},
        "claim_status_justification": {"type": "string"},
        "supporting_image_ids": {"type": "array", "items": {"type": "string"}},
        "valid_image": {"type": "boolean"},
        "severity": {"type": "string", "enum": SEVERITIES},
    },
    "required": [
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity",
    ],
}


def mock_response(image_ids: list[str]) -> dict[str, Any]:
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Mock mode does not inspect visual evidence.",
        "risk_flags": ["damage_not_visible"],
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Mock mode returned a schema-valid placeholder.",
        "supporting_image_ids": ["none"],
        "valid_image": bool(image_ids),
        "severity": "unknown",
    }


class GeminiReviewer:
    def __init__(
        self,
        cache: ResponseCache,
        model_name: str = MODEL_NAME,
        max_attempts: int = 5,
        base_retry_delay: float = 1.0,
        max_retry_delay: float = 30.0,
        request_delay: float = 1.0,
        client: Any | None = None,
    ):
        self.cache = cache
        self.model_name = model_name
        self.max_attempts = max(1, max_attempts)
        self.base_retry_delay = max(0.0, base_retry_delay)
        self.max_retry_delay = max(0.0, max_retry_delay)
        self.request_delay = request_delay
        self._client = client

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client()
        return self._client

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        text = str(exc).lower()
        if (
            "generate_content_free_tier_requests" in text
            or "generaterequestsperday" in text
        ):
            return False
        if status_code == 429 or (
            isinstance(status_code, int) and 500 <= status_code <= 599
        ):
            return True
        return any(
            token in text
            for token in (
                "429",
                "500",
                "502",
                "503",
                "504",
                "resource_exhausted",
                "too many requests",
            )
        )

    def _retry_delay(self, attempt: int) -> float:
        exponential = self.base_retry_delay * (2 ** attempt)
        jitter = random.uniform(0, min(0.75, self.base_retry_delay))
        return min(self.max_retry_delay, exponential + jitter)

    def review(
        self,
        claim: dict[str, str],
        prompt: str,
        images: list[ImageEvidence],
        strategy: str,
    ) -> tuple[dict[str, Any], bool]:
        valid_images = [image for image in images if image.technically_valid and image.data]
        payloads = [(image.image_id, image.data or b"") for image in valid_images]
        key = self.cache.key(claim, prompt, payloads, strategy)
        cached = self.cache.load(key)
        if cached is not None:
            return cached, True

        from google.genai import types
        contents: list[Any] = [prompt]
        for image in valid_images:
            contents.append(types.Part.from_bytes(data=image.data, mime_type=image.mime_type))
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0,
        )
        for attempt in range(self.max_attempts):
            try:
                response = self._get_client().models.generate_content(
                    model=self.model_name, contents=contents, config=config
                )
                parsed = getattr(response, "parsed", None)
                if hasattr(parsed, "model_dump"):
                    parsed = parsed.model_dump()
                if not isinstance(parsed, dict):
                    parsed = json.loads(response.text)
                self.cache.save(key, parsed)
                if self.request_delay:
                    time.sleep(self.request_delay)
                return parsed, False
            except Exception as exc:
                if attempt + 1 >= self.max_attempts or not self._retryable(exc):
                    raise
                time.sleep(self._retry_delay(attempt))
        raise RuntimeError("Gemini request failed after retries")
