"""Content-addressed JSON cache for model responses."""

import hashlib
import json
from pathlib import Path
from typing import Any

from config.constants import PROMPT_VERSION


class ResponseCache:
    def __init__(self, directory: Path):
        self.directory = directory

    def key(
        self,
        claim: dict[str, str],
        prompt: str,
        image_payloads: list[tuple[str, bytes]],
        strategy: str,
    ) -> str:
        digest = hashlib.sha256()
        canonical_claim = json.dumps(
            claim,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        def add(value: bytes) -> None:
            # Length-prefix each component so boundaries are unambiguous.
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)

        add(PROMPT_VERSION.encode("utf-8"))
        add(strategy.encode("utf-8"))
        add(prompt.encode("utf-8"))
        add(canonical_claim)
        for image_id, data in sorted(image_payloads):
            add(image_id.encode("utf-8"))
            add(data)
        return digest.hexdigest()

    def load(self, key: str) -> dict[str, Any] | None:
        path = self.directory / f"{key}.json"
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def save(self, key: str, value: dict[str, Any]) -> None:
        if not isinstance(value, dict):
            raise TypeError("Only dictionary model responses may be cached.")
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{key}.json"
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )
