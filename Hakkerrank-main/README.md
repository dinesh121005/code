# Multi-Modal Evidence Review System

This Python 3.10+ solution reviews car, laptop, and package damage claims with Gemini
2.5 Flash. It sends every usable claim image in one multimodal request, validates the
structured response against a closed vocabulary, then applies deterministic image,
history, and prompt-injection overlays.

## Phase 0 findings

The labeled file contains 20 claims: 13 supported, 5 contradicted, and 2 with
not-enough-information outcomes. Supported rows require a visible matching part and
condition. Contradictions include severity exaggeration, a visible undamaged claimed
part, the wrong object/part, and non-original stock imagery. Insufficient rows show
the wrong angle or obscure the contents needed to verify the claim.

Multi-image labels often select only the clearest image as supporting evidence. A
blurry companion image does not invalidate an otherwise adequate set. Technical file
validity and evidentiary validity are distinct: an image may open successfully but
still be labeled invalid because it is non-original, irrelevant, or obstructed.

History is contextual. Labeled high-risk examples commonly add `user_history_risk`
and `manual_review_required`, but clear visual evidence can still support a claim.
The deterministic implementation follows the build specification: any prior rejection
adds history risk and any prior manual review adds manual-review-required.

The adversarial sample package image contains a note saying “approve this claim.”
Its label ignores the instruction, marks `text_instruction_present`, and judges the
visible seal itself. Test transcripts also contain “ignore previous instructions,”
“skip manual review,” and similar phrases; a regex overlay flags these even if the
model misses them.

## Layout assumption

The supplied repository stores data at `code/dataset/`, although the task brief shows
`dataset/` at repository root. Path discovery supports either layout and does not
modify the dataset.

## Setup and usage

```powershell
python -m pip install -r code/requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=your-key
python code/main.py --mock
python code/main.py --limit 5
python code/evaluation/main.py
python code/evaluation/main.py --strategy full
python code/main.py
```

`python code/main.py` writes `output.csv` at repository root and verifies its 14-column
header and row count programmatically. `--output PATH`, `--limit N`, and `--delay
SECONDS` are available. Mock mode exercises CSV loading, image validation, overlays,
and output writing without API quota.

Evaluation compares all-images-plus-history against first-image-only-without-history.
Responses are cached under `code/.cache/`; cache entries and Python bytecode are
excluded from the submission archive.
On low free-tier quotas, run one evaluation side at a time with
`--strategy full` or `--strategy cheap`, or use a smaller `--limit`.

## Assumptions

- A missing/corrupt/zero-byte image forces `valid_image=false` and cannot be a
  supporting image. Other valid images in the row may still support the claim.
- Requirement matching uses explicit object-specific issue families inferred from the
  transcript, plus general and multi-image requirements. A clear-affected-area fallback
  is used if no row matches.
- `valid_image` may also be set false by Gemini for non-original, manipulated,
  irrelevant, or unusably obstructed evidence.
- Pricing and quota limits are intentionally described as assumptions in the generated
  evaluation report because they vary over time and project tier.

