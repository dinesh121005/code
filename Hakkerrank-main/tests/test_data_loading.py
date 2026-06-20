"""Network-free tests for CSV joins, path parsing, and image validation."""

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from pipeline.data_loading import (
    FALLBACK_REQUIREMENT,
    get_user_history,
    index_requirements,
    load_csv,
    load_images,
    matching_requirements,
    split_image_paths,
)
from pipeline.overlays import apply_overlays
from pipeline.validator import validate_model_output


class DataLoadingTests(unittest.TestCase):
    def test_csv_dict_reader_and_history_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["user_id", "risk"])
                writer.writeheader()
                writer.writerow({"user_id": "u1", "risk": "low"})
            rows = load_csv(path)
        self.assertEqual(rows, [{"user_id": "u1", "risk": "low"}])
        self.assertEqual(get_user_history("u1", {"u1": rows[0]}), rows[0])
        self.assertEqual(get_user_history("missing", {})["past_claim_count"], "0")

    def test_semicolon_path_split_and_stem_ids(self):
        self.assertEqual(
            split_image_paths(" a/case/img_1.jpg ; b/img_2.png;; "),
            [
                ("a/case/img_1.jpg", "img_1"),
                ("b/img_2.png", "img_2"),
            ],
        )
        self.assertEqual(split_image_paths(None), [])

    def test_valid_missing_zero_byte_and_truncated_images(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            image_dir = base / "images"
            image_dir.mkdir()

            valid_path = image_dir / "valid.png"
            Image.new("RGB", (8, 8), "red").save(valid_path)

            zero_path = image_dir / "zero.png"
            zero_path.write_bytes(b"")

            buffer = io.BytesIO()
            Image.new("RGB", (64, 64), "blue").save(buffer, format="JPEG")
            jpeg = buffer.getvalue()
            truncated_path = image_dir / "truncated.jpg"
            truncated_path.write_bytes(jpeg[: len(jpeg) // 2])

            result = load_images(
                "images/valid.png;images/missing.png;"
                "images/zero.png;images/truncated.jpg",
                base,
            )

        by_id = {image.image_id: image for image in result}
        self.assertTrue(by_id["valid"].technically_valid)
        self.assertFalse(by_id["missing"].technically_valid)
        self.assertFalse(by_id["zero"].technically_valid)
        self.assertFalse(by_id["truncated"].technically_valid)
        self.assertIn("zero-byte image", by_id["zero"].error)

    def test_requirement_index_and_matching(self):
        rows = [
            {
                "requirement_id": "general",
                "claim_object": "all",
                "applies_to": "general claim review",
            },
            {
                "requirement_id": "car-body",
                "claim_object": "car",
                "applies_to": "dent or scratch",
            },
        ]
        index = index_requirements(rows)
        self.assertEqual(index[("car", "dent or scratch")][0]["requirement_id"], "car-body")
        matched = matching_requirements(
            {"claim_object": "car", "user_claim": "The door has a dent."},
            index,
            False,
        )
        self.assertEqual(
            [row["requirement_id"] for row in matched],
            ["general", "car-body"],
        )
        fallback = matching_requirements(
            {"claim_object": "unknown", "user_claim": ""},
            {},
            False,
        )
        self.assertEqual(fallback, [FALLBACK_REQUIREMENT])

    def test_invalid_image_cannot_survive_as_supporting_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            images = load_images("missing.jpg", Path(directory))
        validated = validate_model_output(
            {
                "valid_image": True,
                "supporting_image_ids": ["missing"],
            },
            "car",
            [],
        )
        result = apply_overlays(
            validated,
            {"user_claim": ""},
            {
                "rejected_claim": "0",
                "manual_review_claim": "0",
                "history_flags": "none",
            },
            images,
        )
        self.assertEqual(result["valid_image"], "false")
        self.assertEqual(result["supporting_image_ids"], "none")


if __name__ == "__main__":
    unittest.main(verbosity=2)
