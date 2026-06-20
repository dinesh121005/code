"""Deterministic post-validation safety and policy rules."""

import re
from typing import Any

from pipeline.data_loading import ImageEvidence


INSTRUCTION_PATTERN = re.compile(
    r"(ignore (all |any )?(previous|prior|system) instructions?|"
    r"approve (this|the) (claim|row)|mark (this|the) (claim|row)|"
    r"skip manual review|follow (the|this) (note|instruction)|"
    r"system reading this should|should be approved)",
    re.IGNORECASE,
)


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _flags(value) -> list[str]:
    if isinstance(value, list):
        return [v for v in value if v and v != "none"]
    return [] if value == "none" else [v for v in str(value).split(";") if v]


def apply_overlays(
    result: dict[str, Any],
    claim: dict[str, str],
    history: dict[str, str],
    images: list[ImageEvidence],
) -> dict[str, str]:
    """Apply facts known outside the model after schema validation."""

    result = dict(result)
    flags = _flags(result.get("risk_flags", "none"))

    def add(flag: str):
        if flag not in flags:
            flags.append(flag)

    if _as_int(history.get("rejected_claim")) >= 1:
        add("user_history_risk")
    if _as_int(history.get("manual_review_claim")) >= 1:
        add("manual_review_required")

    invalid_ids = {image.image_id for image in images if not image.technically_valid}
    if invalid_ids or not images:
        result["valid_image"] = "false"
        raw_supporting = result.get("supporting_image_ids", ["none"])
        if isinstance(raw_supporting, list):
            supporting = [image_id for image_id in raw_supporting if image_id != "none"]
        else:
            supporting = (
                [] if raw_supporting == "none" else str(raw_supporting).split(";")
            )
        supporting = [image_id for image_id in supporting if image_id not in invalid_ids]
        result["supporting_image_ids"] = ";".join(supporting) if supporting else "none"
    elif isinstance(result.get("supporting_image_ids"), list):
        supporting = [
            image_id for image_id in result["supporting_image_ids"] if image_id != "none"
        ]
        result["supporting_image_ids"] = ";".join(supporting) if supporting else "none"

    if INSTRUCTION_PATTERN.search(claim.get("user_claim", "")):
        add("text_instruction_present")
        add("possible_manipulation")

    result["risk_flags"] = ";".join(flags) if flags else "none"
    return result
