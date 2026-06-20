"""Single source of truth for the model and output contract."""

MODEL_NAME = "gemini-2.5-flash"
PROMPT_VERSION = "evidence-review-v2"

CLAIM_OBJECTS = ("car", "laptop", "package")

CLAIM_STATUS_VALUES = (
    "supported",
    "contradicted",
    "not_enough_information",
)

ISSUE_TYPE_VALUES = (
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
)

OBJECT_PART_VALUES = {
    "car": (
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
    ),
    "laptop": (
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base",
        "body", "unknown",
    ),
    "package": (
        "box", "package_corner", "package_side", "seal", "label", "contents", "item",
        "unknown",
    ),
}

RISK_FLAG_VALUES = (
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
)

SEVERITY_VALUES = ("none", "low", "medium", "high", "unknown")

PASSTHROUGH_FIELDS = (
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
)

MODEL_DERIVED_FIELDS = (
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
)

OUTPUT_COLUMNS = (
    "user_id", "image_paths", "user_claim", "claim_object", "evidence_standard_met",
    "evidence_standard_met_reason", "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity",
)

BOOLEAN_VALUES = ("true", "false")

# Backward-compatible aliases used by the rest of the pipeline.
CLAIM_STATUSES = CLAIM_STATUS_VALUES
ISSUE_TYPES = ISSUE_TYPE_VALUES
OBJECT_PARTS = OBJECT_PART_VALUES
RISK_FLAGS = RISK_FLAG_VALUES
SEVERITIES = SEVERITY_VALUES
MODEL_FIELDS = MODEL_DERIVED_FIELDS
