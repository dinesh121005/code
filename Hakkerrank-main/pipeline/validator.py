"""Normalize untrusted model output into the required closed vocabulary."""

import re
from typing import Any

from config.constants import (
    BOOLEAN_VALUES,
    CLAIM_STATUS_VALUES,
    ISSUE_TYPE_VALUES,
    MODEL_DERIVED_FIELDS,
    OBJECT_PART_VALUES,
    RISK_FLAG_VALUES,
    SEVERITY_VALUES,
)


def normalize_token(value: Any) -> str:
    try:
        text = str(value if value is not None else "").strip().lower()
    except Exception:
        return ""
    text = re.sub(r"[\s\-/]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def _choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    normalized = normalize_token(value)
    return normalized if normalized in allowed else default


def _boolean(value: Any, default: str = "false") -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    normalized = normalize_token(value)
    aliases = {"yes": "true", "1": "true", "no": "false", "0": "false"}
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in BOOLEAN_VALUES else default


def _listish(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if value is None:
        return []
    try:
        # Semicolon, slash, comma, and pipe are always delimiters. A hyphen is
        # treated as a delimiter when surrounded by whitespace, while hyphens
        # inside a token still normalize to underscores.
        return re.split(r"\s*(?:;|/|,|\|)\s*|\s+-\s+", str(value))
    except Exception:
        return []


def _risk_flags(value: Any) -> list[str]:
    values: list[str] = []
    saw_none = False
    for item in _listish(value):
        flag = normalize_token(item)
        if flag == "none":
            saw_none = True
        elif flag in RISK_FLAG_VALUES and flag not in values:
            values.append(flag)
    if values:
        return values
    return ["none"] if saw_none or not values else values


def _image_ids(value: Any, valid_image_ids: list[str]) -> list[str]:
    try:
        known = {str(image_id).strip() for image_id in (valid_image_ids or [])}
    except Exception:
        known = set()
    values: list[str] = []
    for item in _listish(value):
        try:
            image_id = str(item).strip()
        except Exception:
            continue
        if not image_id or normalize_token(image_id) == "none":
            continue
        if image_id in known and image_id not in values:
            values.append(image_id)
    return values or ["none"]


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        text = str(value).strip()
    except Exception:
        return default
    return text or default


def validate_model_output(
    raw: dict,
    claim_object: str,
    valid_image_ids: list[str],
) -> dict:
    """Return a complete, schema-safe record and never propagate bad input."""

    raw = raw if isinstance(raw, dict) else {}
    claim_object = normalize_token(claim_object)
    result = {
        "evidence_standard_met": _boolean(raw.get("evidence_standard_met")),
        "evidence_standard_met_reason": _text(raw.get("evidence_standard_met_reason")),
        "risk_flags": _risk_flags(raw.get("risk_flags")),
        "issue_type": _choice(raw.get("issue_type"), ISSUE_TYPE_VALUES, "unknown"),
        "object_part": _choice(
            raw.get("object_part"),
            OBJECT_PART_VALUES.get(claim_object, ("unknown",)),
            "unknown",
        ),
        "claim_status": _choice(
            raw.get("claim_status"),
            CLAIM_STATUS_VALUES,
            "not_enough_information",
        ),
        "claim_status_justification": _text(raw.get("claim_status_justification")),
        "supporting_image_ids": _image_ids(
            raw.get("supporting_image_ids"), valid_image_ids
        ),
        "valid_image": _boolean(raw.get("valid_image")),
        "severity": _choice(raw.get("severity"), SEVERITY_VALUES, "unknown"),
    }
    return {field: result[field] for field in MODEL_DERIVED_FIELDS}
