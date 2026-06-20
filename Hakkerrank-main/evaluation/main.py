"""Required evaluation entry point comparing full and cheaper strategies."""

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.constants import OUTPUT_COLUMNS
from config.env import load_dotenv
from pipeline.data_loading import dataset_dir, load_csv, load_lookups
from pipeline.reviewer import ClaimPipeline


EXACT_FIELDS = [
    "claim_status", "severity", "issue_type", "object_part",
    "evidence_standard_met", "valid_image",
]
SET_FIELDS = ["risk_flags", "supporting_image_ids"]


def as_set(value: str) -> set[str]:
    return set() if not value or value == "none" else set(value.split(";"))


def set_f1(predicted: str, actual: str) -> float:
    pred, gold = as_set(predicted), as_set(actual)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    precision = len(pred & gold) / len(pred)
    recall = len(pred & gold) / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score(predictions, labels):
    metrics = {}
    for field in EXACT_FIELDS:
        metrics[f"{field}_accuracy"] = sum(
            p[field] == g[field] for p, g in zip(predictions, labels)
        ) / len(labels)
    for field in SET_FIELDS:
        metrics[f"{field}_f1"] = statistics.mean(
            set_f1(p[field], g[field]) for p, g in zip(predictions, labels)
        )
    return metrics


def is_quota_exhausted(exc: Exception) -> bool:
    text = str(exc).lower()
    return "resource_exhausted" in text or "quota exceeded" in text


def quota_message(exc: Exception) -> str:
    return (
        "Gemini quota was exhausted during evaluation. A cold `--strategy both` "
        "run can use up to 40 requests for the 20-label sample, while the "
        "free-tier daily limit shown by Gemini is 20 requests for this model. "
        "Run one side at a time with `python evaluation/main.py --strategy full` "
        "or use `--limit 10 --strategy both`. Cached rows will be reused. "
        f"Original error: {exc}"
    )


def run_strategy(name, rows, histories, requirements, mock, cache_dir, **kwargs):
    pipeline = ClaimPipeline(
        histories, requirements, cache_dir, mock=mock, request_delay=1.0, **kwargs
    )
    started = time.time()
    predictions = []
    for index, row in enumerate(rows, 1):
        predictions.append(pipeline.review(row))
        print(f"{name}: {index}/{len(rows)}")
    return predictions, time.time() - started


def format_metrics(metrics):
    return "\n".join(f"- `{key}`: {value:.3f}" for key, value in metrics.items())


def write_predictions(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def strategy_section(
    title: str,
    metrics: dict[str, float],
    seconds: float,
    model_calls: int,
    images_processed: int,
    prediction_path: Path,
) -> str:
    return f"""## {title}

{format_metrics(metrics)}

- Runtime: {seconds:.1f} seconds
- Model calls without cache: approximately {model_calls}
- Images processed: {images_processed}
- Predictions CSV: `{prediction_path.as_posix()}`
"""


def build_report(
    mode: str,
    selected: str,
    results: dict[str, tuple[list[dict[str, str]], float]],
    labels: list[dict[str, str]],
    image_counts: list[int],
    claims_count: int,
) -> str:
    metrics: dict[str, dict[str, float]] = {
        name: score(predictions, labels)
        for name, (predictions, _seconds) in results.items()
    }
    headline = "\n".join(
        f"- {name.title()} claim-status accuracy: "
        f"**{values['claim_status_accuracy']:.3f}**"
        for name, values in metrics.items()
    )
    sections: list[str] = []
    if "full" in results:
        sections.append(strategy_section(
            "Strategy A: all images + user history",
            metrics["full"],
            results["full"][1],
            len(labels),
            sum(image_counts),
            Path("evaluation/predictions_full.csv"),
        ))
    if "cheap" in results:
        sections.append(strategy_section(
            "Strategy B: first image only + no user history",
            metrics["cheap"],
            results["cheap"][1],
            len(labels),
            len(labels),
            Path("evaluation/predictions_cheap.csv"),
        ))
    if selected != "both":
        sections.append(
            "## Strategy Comparison\n\n"
            "Only one strategy was run, so no direct comparison is available in "
            "this report. Run with `--strategy both` when quota allows.\n"
        )

    return f"""# Evaluation Report

Mode: {mode}
Selected strategy: {selected}

## Headline

{headline}

{chr(10).join(sections)}
## Operational analysis

- Full `claims.csv` size: {claims_count} claims, so a cold full run uses about
  {claims_count} model calls. Subsequent identical runs are served by the content-hash cache.
- The labeled evaluation has {len(labels)} rows. Running both strategies cold can use
  about {len(labels) * 2} model calls, because full-context and cheap-context prompts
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
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mock", action="store_true",
        help="Generate a smoke-test report without API calls (not a real evaluation).",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--strategy",
        choices=("both", "full", "cheap"),
        default="both",
        help="Choose which evaluation strategy to run. Use one strategy to stay under low quotas.",
    )
    args = parser.parse_args()
    load_dotenv()
    if not args.mock and not os.getenv("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is required for real evaluation. "
            "Set it in .env or your shell, or use --mock only for smoke tests."
        )

    base = dataset_dir()
    labels = load_csv(base / "sample_claims.csv")
    if args.limit is not None:
        labels = labels[:max(args.limit, 0)]
    histories, requirements = load_lookups(base)
    cache_dir = CODE_DIR / ".cache"
    results: dict[str, tuple[list[dict[str, str]], float]] = {}
    try:
        if args.strategy in ("both", "full"):
            results["full"] = run_strategy(
                "full", labels, histories, requirements, args.mock, cache_dir,
                first_image_only=False, include_history=True,
            )
        if args.strategy in ("both", "cheap"):
            results["cheap"] = run_strategy(
                "cheap", labels, histories, requirements, args.mock, cache_dir,
                first_image_only=True, include_history=False,
            )
    except Exception as exc:
        if is_quota_exhausted(exc):
            raise SystemExit(quota_message(exc)) from exc
        raise

    for name, (predictions, _seconds) in results.items():
        write_predictions(
            predictions,
            Path(__file__).resolve().parent / f"predictions_{name}.csv",
        )

    image_counts = [
        len([part for part in row["image_paths"].split(";") if part]) for row in labels
    ]
    claims_count = len(load_csv(base / "claims.csv"))
    report = build_report(
        "mock smoke test (not a real model evaluation)" if args.mock else "real Gemini evaluation",
        args.strategy,
        results,
        labels,
        image_counts,
        claims_count,
    )
    report_path = Path(__file__).resolve().parent / "evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
