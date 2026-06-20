# Evaluation Report

Mode: real Gemini evaluation
Selected strategy: both

## Headline

- Full claim-status accuracy: **0.750**
- Cheap claim-status accuracy: **0.600**

## Strategy A: all images + user history

- `claim_status_accuracy`: 0.750
- `severity_accuracy`: 0.300
- `issue_type_accuracy`: 0.450
- `object_part_accuracy`: 0.750
- `evidence_standard_met_accuracy`: 0.800
- `valid_image_accuracy`: 0.750
- `risk_flags_f1`: 0.562
- `supporting_image_ids_f1`: 0.850

- Runtime: 0.5 seconds
- Model calls without cache: approximately 20
- Images processed: 29

## Strategy B: first image only + no user history

- `claim_status_accuracy`: 0.600
- `severity_accuracy`: 0.250
- `issue_type_accuracy`: 0.300
- `object_part_accuracy`: 0.850
- `evidence_standard_met_accuracy`: 0.800
- `valid_image_accuracy`: 0.800
- `risk_flags_f1`: 0.525
- `supporting_image_ids_f1`: 0.733

- Runtime: 19.2 seconds
- Model calls without cache: approximately 20
- Images processed: 20

## Operational analysis

- Full `claims.csv` size: 44 claims, so a cold full run uses about
  44 model calls. Subsequent identical runs are served by the content-hash cache.
- The labeled evaluation has 20 rows. Running both strategies cold can use
  about 40 model calls, because full-context and cheap-context prompts
  are cached separately.
- Approximate usage assumption: 1,000-2,500 text input tokens plus image tokens per
  claim and roughly 150-300 output tokens. Actual usage depends strongly on image
  dimensions and Gemini tokenization; inspect API usage metadata for measured totals.
- Cost estimate: assuming 1,750 total input/image tokens and 225 output/thinking
  tokens per claim, 44 claims consume about 77,000 input and 9,900 output tokens.
  At the Gemini 2.5 Flash standard paid rates checked on June 19, 2026
  ($0.30/1M input tokens and $2.50/1M output tokens), that is about **$0.05**.
  Free-tier eligible usage costs $0. Verify current rates at
  https://ai.google.dev/gemini-api/docs/pricing before deployment.
- Runtime assumption: sequential requests with a 1-second courtesy delay plus model
  latency, commonly several minutes for the full file on a cold cache.
- Rate limits: RPM, TPM, and RPD vary by project tier and region. Verify them in the
  Google AI console. The implementation runs sequentially, delays after calls, retries
  transient 429/5xx responses with exponential backoff and jitter, and caches by
  prompt, claim, strategy, and image bytes. Daily free-tier quota exhaustion is not
  retried because waiting briefly cannot recover the daily request budget.

## Interpretation

The cheaper strategy tests whether extra images and history improve classification
enough to justify their image-token cost. History remains risk context and never
overrides clear visual evidence. Exact-match metrics are used for scalar fields;
macro row-level set-overlap F1 is used for multi-value fields.
