"""CSV, lookup, image-path, and deterministic image-validity helpers."""

import csv
import io
import mimetypes
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from PIL import Image


FALLBACK_REQUIREMENT = {
    "requirement_id": "REQ_FALLBACK",
    "claim_object": "all",
    "applies_to": "fallback",
    "minimum_image_evidence": (
        "At least one clear, unobstructed image of the claimed object and affected "
        "area is required."
    ),
}


@dataclass
class ImageEvidence:
    declared_path: str
    path: Path
    image_id: str
    data: bytes | None
    mime_type: str
    technically_valid: bool
    error: str = ""


RequirementIndex: TypeAlias = dict[tuple[str, str], list[dict[str, str]]]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def dataset_dir() -> Path:
    root = repository_root()
    root_dataset = root / "dataset"
    return root_dataset if root_dataset.exists() else root / "code" / "dataset"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_lookups(base: Path | None = None):
    base = base or dataset_dir()
    histories = {
        row["user_id"]: row for row in load_csv(base / "user_history.csv")
    }
    requirements = index_requirements(load_csv(base / "evidence_requirements.csv"))
    return histories, requirements


def index_requirements(rows: list[dict[str, str]]) -> RequirementIndex:
    """Index requirement rows for O(1) object/family lookup."""
    index: RequirementIndex = defaultdict(list)
    for row in rows:
        key = (
            row.get("claim_object", "").strip().lower(),
            row.get("applies_to", "").strip().lower(),
        )
        index[key].append(row)
    return dict(index)


def split_image_paths(image_paths: str) -> list[tuple[str, str]]:
    """Return normalized declared paths paired with filename-stem image IDs."""
    if not isinstance(image_paths, str):
        return []
    return [
        (part, Path(part).stem)
        for part in (value.strip() for value in image_paths.split(";"))
        if part
    ]


def _resolve_image_path(declared_path: str, base: Path) -> Path:
    clean = declared_path.strip().replace("\\", "/")
    candidates = [
        base / clean,
        repository_root() / clean,
        repository_root() / "code" / clean,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_images(
    image_paths: str,
    base: Path | None = None,
    first_image_only: bool = False,
) -> list[ImageEvidence]:
    base = base or dataset_dir()
    declared = split_image_paths(image_paths)
    if first_image_only:
        declared = declared[:1]
    evidence = []
    for item, image_id in declared:
        path = _resolve_image_path(item, base)
        mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        data = None
        valid = False
        error = ""
        try:
            data = path.read_bytes()
            if not data:
                raise ValueError("zero-byte image")
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
                if image.width <= 0 or image.height <= 0:
                    raise ValueError("invalid dimensions")
            # verify() checks file integrity without retaining decoded pixels.
            # Reopen and load() to force actual pixel decoding as a second check.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
            valid = True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        evidence.append(ImageEvidence(item, path, image_id, data, mime_type, valid, error))
    return evidence


def get_user_history(user_id: str, histories: dict[str, dict[str, str]]) -> dict[str, str]:
    return histories.get(user_id, {
        "user_id": user_id,
        "past_claim_count": "0",
        "accept_claim": "0",
        "manual_review_claim": "0",
        "rejected_claim": "0",
        "last_90_days_claim_count": "0",
        "history_flags": "none",
        "history_summary": "No history record was available.",
    })


def infer_issue_family(claim: dict[str, str]) -> str:
    text = claim.get("user_claim", "").lower()
    claim_object = claim.get("claim_object", "").lower()
    if claim_object == "car":
        if any(word in text for word in ("dent", "scratch", "scrape")):
            return "dent or scratch"
        if any(word in text for word in ("crack", "broken", "missing", "shatter")):
            return "crack, broken, or missing part"
        if any(word in text for word in ("left", "right", "side", "identity", "vehicle")):
            return "vehicle identity or orientation"
    elif claim_object == "laptop":
        if any(word in text for word in ("screen", "keyboard", "trackpad", "display", "key")):
            return "screen, keyboard, or trackpad"
        return "hinge, lid, corner, body, or port"
    elif claim_object == "package":
        if any(word in text for word in ("missing", "contents", "inside", "item")):
            return "contents or inner item"
        if any(word in text for word in ("water", "wet", "stain", "label")):
            return "water, stain, or label damage"
        return "crushed, torn, or seal damage"
    return "general claim review"


def matching_requirements(
    claim: dict[str, str],
    requirements: RequirementIndex | list[dict[str, str]],
    multi_image: bool,
) -> list[dict[str, str]]:
    claim_object = claim.get("claim_object", "").lower()
    family = infer_issue_family(claim)
    index = (
        requirements
        if isinstance(requirements, dict)
        else index_requirements(requirements)
    )
    keys = [
        ("all", "general claim review"),
        ("all", "reviewability"),
        (claim_object, family),
    ]
    if multi_image:
        keys.insert(1, ("all", "multi-image rows"))
    selected = [
        row
        for key in keys
        for row in index.get(key, [])
    ]
    return selected or [FALLBACK_REQUIREMENT]
