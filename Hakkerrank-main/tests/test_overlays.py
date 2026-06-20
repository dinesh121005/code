"""Unit tests for deterministic post-model business rules."""

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from pipeline.data_loading import ImageEvidence
from pipeline.overlays import apply_overlays


def image(image_id: str, valid: bool = True) -> ImageEvidence:
    return ImageEvidence(
        declared_path=f"images/{image_id}.jpg",
        path=Path(f"images/{image_id}.jpg"),
        image_id=image_id,
        data=b"bytes" if valid else None,
        mime_type="image/jpeg",
        technically_valid=valid,
        error="" if valid else "FileNotFoundError",
    )


def base_result(**overrides):
    result = {
        "risk_flags": ["none"],
        "supporting_image_ids": ["img_1"],
        "valid_image": "true",
    }
    result.update(overrides)
    return result


class OverlayTests(unittest.TestCase):
    def test_rejected_claim_forces_history_risk_when_model_omits_it(self):
        result = apply_overlays(
            base_result(),
            {"user_claim": ""},
            {
                "rejected_claim": "1",
                "manual_review_claim": "0",
                "history_flags": "none",
            },
            [image("img_1")],
        )
        self.assertEqual(result["risk_flags"], "user_history_risk")

    def test_manual_review_count_forces_manual_review_flag(self):
        result = apply_overlays(
            base_result(),
            {"user_claim": ""},
            {
                "rejected_claim": "0",
                "manual_review_claim": "2",
                "history_flags": "none",
            },
            [image("img_1")],
        )
        self.assertEqual(result["risk_flags"], "manual_review_required")

    def test_both_history_thresholds_are_additive_and_deduplicated(self):
        result = apply_overlays(
            base_result(risk_flags=["claim_mismatch", "user_history_risk"]),
            {"user_claim": ""},
            {
                "rejected_claim": "3",
                "manual_review_claim": "1",
                "history_flags": "none",
            },
            [image("img_1")],
        )
        self.assertEqual(
            result["risk_flags"],
            "claim_mismatch;user_history_risk;manual_review_required",
        )

    def test_history_flags_text_alone_does_not_override_zero_counts(self):
        result = apply_overlays(
            base_result(),
            {"user_claim": ""},
            {
                "rejected_claim": "0",
                "manual_review_claim": "0",
                "history_flags": "user_history_risk;manual_review_required",
            },
            [image("img_1")],
        )
        self.assertEqual(result["risk_flags"], "none")

    def test_corrupt_image_forces_false_and_drops_only_its_id(self):
        result = apply_overlays(
            base_result(
                supporting_image_ids=["img_good", "img_bad"],
                valid_image="true",
            ),
            {"user_claim": ""},
            {"rejected_claim": "0", "manual_review_claim": "0"},
            [image("img_good"), image("img_bad", valid=False)],
        )
        self.assertEqual(result["valid_image"], "false")
        self.assertEqual(result["supporting_image_ids"], "img_good")

    def test_all_invalid_supporting_ids_become_none(self):
        result = apply_overlays(
            base_result(
                supporting_image_ids=["img_bad"],
                valid_image="true",
            ),
            {"user_claim": ""},
            {"rejected_claim": "0", "manual_review_claim": "0"},
            [image("img_bad", valid=False)],
        )
        self.assertEqual(result["valid_image"], "false")
        self.assertEqual(result["supporting_image_ids"], "none")

    def test_valid_images_do_not_force_model_validity_true(self):
        result = apply_overlays(
            base_result(valid_image="false"),
            {"user_claim": ""},
            {"rejected_claim": "0", "manual_review_claim": "0"},
            [image("img_1")],
        )
        self.assertEqual(result["valid_image"], "false")
        self.assertEqual(result["supporting_image_ids"], "img_1")

    def test_malformed_history_values_do_not_raise(self):
        result = apply_overlays(
            base_result(),
            {"user_claim": ""},
            {"rejected_claim": [], "manual_review_claim": "not-a-number"},
            [image("img_1")],
        )
        self.assertEqual(result["risk_flags"], "none")

    def test_input_result_is_not_mutated(self):
        original = base_result(risk_flags=["claim_mismatch"])
        apply_overlays(
            original,
            {"user_claim": ""},
            {"rejected_claim": "1", "manual_review_claim": "0"},
            [image("img_1")],
        )
        self.assertEqual(original["risk_flags"], ["claim_mismatch"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
