"""Dataset-free and network-free tests for validator.py."""

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.constants import MODEL_DERIVED_FIELDS
from pipeline.validator import validate_model_output


class ValidatorTests(unittest.TestCase):
    def test_clean_valid_input(self):
        raw = {
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "Screen is clearly visible.",
            "risk_flags": ["blurry_image"],
            "issue_type": "crack",
            "object_part": "screen",
            "claim_status": "supported",
            "claim_status_justification": "img_1 shows the crack.",
            "supporting_image_ids": ["img_1"],
            "valid_image": True,
            "severity": "medium",
        }
        result = validate_model_output(raw, "laptop", ["img_1"])
        self.assertEqual(tuple(result), MODEL_DERIVED_FIELDS)
        self.assertEqual(result["risk_flags"], ["blurry_image"])
        self.assertEqual(result["supporting_image_ids"], ["img_1"])
        self.assertEqual(result["object_part"], "screen")

    def test_messy_casing_and_spacing(self):
        raw = {
            "evidence_standard_met": " YES ",
            "risk_flags": " Blurry Image ; LOW-LIGHT-OR-GLARE ",
            "issue_type": " Broken Part ",
            "object_part": " Front Bumper ",
            "claim_status": " Not Enough Information ",
            "supporting_image_ids": " img_2, img_fake ",
            "valid_image": "1",
            "severity": " HIGH ",
        }
        result = validate_model_output(raw, " CAR ", ["img_2"])
        self.assertEqual(result["evidence_standard_met"], "true")
        self.assertEqual(
            result["risk_flags"], ["blurry_image", "low_light_or_glare"]
        )
        self.assertEqual(result["issue_type"], "broken_part")
        self.assertEqual(result["object_part"], "front_bumper")
        self.assertEqual(result["claim_status"], "not_enough_information")
        self.assertEqual(result["supporting_image_ids"], ["img_2"])

    def test_garbage_and_missing_fields_are_defaulted(self):
        result = validate_model_output(
            {
                "issue_type": "exploded",
                "object_part": "roof",
                "claim_status": "approve",
                "severity": "catastrophic",
                "risk_flags": "invented_flag",
                "supporting_image_ids": ["another_claim_image"],
            },
            "car",
            ["img_1"],
        )
        self.assertEqual(set(result), set(MODEL_DERIVED_FIELDS))
        self.assertEqual(result["issue_type"], "unknown")
        self.assertEqual(result["object_part"], "unknown")
        self.assertEqual(result["claim_status"], "not_enough_information")
        self.assertEqual(result["severity"], "unknown")
        self.assertEqual(result["risk_flags"], ["none"])
        self.assertEqual(result["supporting_image_ids"], ["none"])
        self.assertEqual(result["evidence_standard_met"], "false")
        self.assertEqual(result["valid_image"], "false")

    def test_object_part_is_scoped_by_claim_object(self):
        laptop = validate_model_output({"object_part": "screen"}, "laptop", [])
        car = validate_model_output({"object_part": "screen"}, "car", [])
        package = validate_model_output({"object_part": "seal"}, "package", [])
        self.assertEqual(laptop["object_part"], "screen")
        self.assertEqual(car["object_part"], "unknown")
        self.assertEqual(package["object_part"], "seal")

    def test_none_is_dropped_when_real_flags_exist(self):
        result = validate_model_output(
            {
                "risk_flags": [
                    "none",
                    "blurry_image",
                    "none",
                    "blurry_image",
                    "wrong_angle",
                ]
            },
            "car",
            [],
        )
        self.assertEqual(result["risk_flags"], ["blurry_image", "wrong_angle"])

    def test_non_dict_raw_input_never_raises(self):
        for raw in (None, "not-json", 42, ["wrong-shape"]):
            with self.subTest(raw=raw):
                result = validate_model_output(raw, "laptop", ["img_1"])
                self.assertEqual(tuple(result), MODEL_DERIVED_FIELDS)
                self.assertEqual(result["risk_flags"], ["none"])
                self.assertEqual(result["supporting_image_ids"], ["none"])
                self.assertEqual(result["issue_type"], "unknown")
                self.assertEqual(result["object_part"], "unknown")
                self.assertEqual(
                    result["claim_status"], "not_enough_information"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
