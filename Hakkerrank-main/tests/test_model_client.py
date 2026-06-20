"""Network-free tests for Gemini request construction, cache, and retry."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.constants import MODEL_DERIVED_FIELDS, MODEL_NAME
from pipeline.cache import ResponseCache
from pipeline.data_loading import ImageEvidence
from pipeline.model_client import GeminiReviewer, RESPONSE_SCHEMA


VALID_RESPONSE = {
    "evidence_standard_met": True,
    "evidence_standard_met_reason": "Damage is visible.",
    "risk_flags": ["none"],
    "issue_type": "dent",
    "object_part": "door",
    "claim_status": "supported",
    "claim_status_justification": "img_1 shows a door dent.",
    "supporting_image_ids": ["img_1"],
    "valid_image": True,
    "severity": "medium",
}


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class ModelClientTests(unittest.TestCase):
    def make_image(self, valid=True):
        return ImageEvidence(
            declared_path="images/img_1.jpg",
            path=Path("images/img_1.jpg"),
            image_id="img_1",
            data=b"\xff\xd8fake-jpeg-bytes",
            mime_type="image/jpeg",
            technically_valid=valid,
        )

    def test_multimodal_structured_request_and_parsed_response(self):
        response = SimpleNamespace(parsed=VALID_RESPONSE, text="")
        fake_client = FakeClient([response])
        with tempfile.TemporaryDirectory() as directory:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                request_delay=0,
                client=fake_client,
            )
            result, from_cache = reviewer.review(
                {"user_id": "u1", "claim_object": "car"},
                "review prompt",
                [self.make_image()],
                "full",
            )

        self.assertEqual(result, VALID_RESPONSE)
        self.assertFalse(from_cache)
        self.assertEqual(len(fake_client.models.calls), 1)
        call = fake_client.models.calls[0]
        self.assertEqual(call["model"], MODEL_NAME)
        self.assertEqual(call["contents"][0], "review prompt")
        self.assertEqual(len(call["contents"]), 2)
        self.assertEqual(call["config"].response_mime_type, "application/json")
        self.assertEqual(call["config"].response_schema, RESPONSE_SCHEMA)
        self.assertTrue(call["config"].system_instruction)

    def test_invalid_image_is_not_attached(self):
        response = SimpleNamespace(parsed=VALID_RESPONSE, text="")
        fake_client = FakeClient([response])
        with tempfile.TemporaryDirectory() as directory:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                request_delay=0,
                client=fake_client,
            )
            reviewer.review(
                {"user_id": "u1"},
                "prompt",
                [self.make_image(valid=False)],
                "full",
            )
        self.assertEqual(fake_client.models.calls[0]["contents"], ["prompt"])

    def test_text_json_fallback_is_parsed(self):
        response = SimpleNamespace(parsed=None, text=json.dumps(VALID_RESPONSE))
        fake_client = FakeClient([response])
        with tempfile.TemporaryDirectory() as directory:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                request_delay=0,
                client=fake_client,
            )
            result, _ = reviewer.review(
                {"user_id": "u1"}, "prompt", [], "full"
            )
        self.assertEqual(result, VALID_RESPONSE)

    def test_cache_hit_avoids_second_api_call(self):
        response = SimpleNamespace(parsed=VALID_RESPONSE, text="")
        fake_client = FakeClient([response])
        with tempfile.TemporaryDirectory() as directory:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                request_delay=0,
                client=fake_client,
            )
            args = ({"user_id": "u1"}, "same prompt", [self.make_image()], "full")
            first, first_cached = reviewer.review(*args)
            second, second_cached = reviewer.review(*args)
        self.assertEqual(first, second)
        self.assertFalse(first_cached)
        self.assertTrue(second_cached)
        self.assertEqual(len(fake_client.models.calls), 1)

    def test_cache_key_changes_with_claim_prompt_strategy_or_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResponseCache(Path(directory))
            base = cache.key({"a": "1"}, "p", [("img", b"one")], "full")
            self.assertNotEqual(
                base, cache.key({"a": "2"}, "p", [("img", b"one")], "full")
            )
            self.assertNotEqual(
                base, cache.key({"a": "1"}, "q", [("img", b"one")], "full")
            )
            self.assertNotEqual(
                base, cache.key({"a": "1"}, "p", [("img", b"one")], "cheap")
            )
            self.assertNotEqual(
                base, cache.key({"a": "1"}, "p", [("img", b"two")], "full")
            )

    def test_retry_uses_exponential_backoff_for_429_and_5xx(self):
        response = SimpleNamespace(parsed=VALID_RESPONSE, text="")
        fake_client = FakeClient([StatusError(429), StatusError(503), response])
        with tempfile.TemporaryDirectory() as directory, patch(
            "pipeline.model_client.random.uniform", return_value=0.25
        ), patch("pipeline.model_client.time.sleep") as sleep:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                max_attempts=3,
                base_retry_delay=1,
                max_retry_delay=30,
                request_delay=0,
                client=fake_client,
            )
            result, _ = reviewer.review(
                {"user_id": "u1"}, "prompt", [], "full"
            )
        self.assertEqual(result, VALID_RESPONSE)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(sleep.call_args_list[0].args[0], 1.25)
        self.assertEqual(sleep.call_args_list[1].args[0], 2.25)
        self.assertEqual(len(fake_client.models.calls), 3)

    def test_daily_free_tier_quota_error_is_not_retried(self):
        quota_error = StatusError(429)
        quota_error.args = (
            "RESOURCE_EXHAUSTED Quota exceeded for metric: "
            "generativelanguage.googleapis.com/generate_content_free_tier_requests "
            "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        )
        fake_client = FakeClient([quota_error])
        with tempfile.TemporaryDirectory() as directory, patch(
            "pipeline.model_client.time.sleep"
        ) as sleep:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                max_attempts=5,
                request_delay=0,
                client=fake_client,
            )
            with self.assertRaises(StatusError):
                reviewer.review({"user_id": "u1"}, "prompt", [], "full")
        sleep.assert_not_called()
        self.assertEqual(len(fake_client.models.calls), 1)

    def test_non_retryable_error_fails_immediately(self):
        fake_client = FakeClient([StatusError(403)])
        with tempfile.TemporaryDirectory() as directory, patch(
            "pipeline.model_client.time.sleep"
        ) as sleep:
            reviewer = GeminiReviewer(
                ResponseCache(Path(directory)),
                max_attempts=5,
                request_delay=0,
                client=fake_client,
            )
            with self.assertRaises(StatusError):
                reviewer.review({"user_id": "u1"}, "prompt", [], "full")
        sleep.assert_not_called()
        self.assertEqual(len(fake_client.models.calls), 1)

    def test_schema_has_all_model_fields(self):
        self.assertEqual(
            set(RESPONSE_SCHEMA["required"]),
            set(MODEL_DERIVED_FIELDS),
        )
        self.assertEqual(
            set(RESPONSE_SCHEMA["properties"]),
            set(MODEL_DERIVED_FIELDS),
        )

    def test_cache_rejects_non_dict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResponseCache(Path(directory))
            key = "a" * 64
            cache.directory.mkdir(exist_ok=True)
            (cache.directory / f"{key}.json").write_text("[]", encoding="utf-8")
            self.assertIsNone(cache.load(key))
            with self.assertRaises(TypeError):
                cache.save(key, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main(verbosity=2)
