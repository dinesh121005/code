"""End-to-end orchestration for one claim."""

from pathlib import Path

from pipeline.cache import ResponseCache
from pipeline.data_loading import (
    dataset_dir, get_user_history, load_images, matching_requirements,
)
from pipeline.model_client import GeminiReviewer, mock_response
from pipeline.overlays import apply_overlays
from pipeline.prompts import build_claim_prompt
from pipeline.validator import validate_model_output


class ClaimPipeline:
    def __init__(
        self,
        histories: dict[str, dict[str, str]],
        requirements: list[dict[str, str]],
        cache_dir: Path,
        mock: bool = False,
        first_image_only: bool = False,
        include_history: bool = True,
        request_delay: float = 1.0,
    ):
        self.histories = histories
        self.requirements = requirements
        self.mock = mock
        self.first_image_only = first_image_only
        self.include_history = include_history
        self.strategy = (
            "first-image-no-history" if first_image_only and not include_history else "full"
        )
        self.client = GeminiReviewer(ResponseCache(cache_dir), request_delay=request_delay)

    def review(self, claim: dict[str, str]) -> dict[str, str]:
        images = load_images(
            claim.get("image_paths", ""), dataset_dir(), self.first_image_only
        )
        history = get_user_history(claim.get("user_id", ""), self.histories)
        requirements = matching_requirements(claim, self.requirements, len(images) > 1)
        image_ids = [image.image_id for image in images]
        prompt = build_claim_prompt(
            claim, history, requirements, image_ids, self.include_history
        )
        if self.mock:
            raw = mock_response(image_ids)
        else:
            raw, _ = self.client.review(claim, prompt, images, self.strategy)
        valid_image_ids = [
            image.image_id for image in images if image.technically_valid
        ]
        validated = validate_model_output(
            raw, claim.get("claim_object", ""), valid_image_ids
        )
        overlaid = apply_overlays(validated, claim, history, images)
        return {
            "user_id": claim.get("user_id", ""),
            "image_paths": claim.get("image_paths", ""),
            "user_claim": claim.get("user_claim", ""),
            "claim_object": claim.get("claim_object", ""),
            **overlaid,
        }
