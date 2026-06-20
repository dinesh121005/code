"""Required CLI entry point for generating output.csv."""

import argparse
import csv
import os
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.constants import OUTPUT_COLUMNS
from config.env import load_dotenv
from pipeline.data_loading import dataset_dir, load_csv, load_lookups, repository_root
from pipeline.reviewer import ClaimPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Review multimodal damage claims.")
    parser.add_argument("--mock", action="store_true", help="Skip Gemini API calls.")
    parser.add_argument("--limit", type=int, help="Process only the first N rows.")
    parser.add_argument("--output", type=Path, default=None, help="Override output path.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between real calls.")
    return parser.parse_args()


def write_output(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        count = sum(1 for _ in reader)
    if tuple(header) != OUTPUT_COLUMNS:
        raise RuntimeError(f"Output header mismatch: {header}")
    if count != len(rows):
        raise RuntimeError(f"Output row count mismatch: wrote {count}, expected {len(rows)}")


def main():
    args = parse_args()
    load_dotenv()
    if not args.mock and not os.getenv("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is required for real review. "
            "Set it in .env or your shell, or use --mock only for smoke tests."
        )

    base = dataset_dir()
    claims = load_csv(base / "claims.csv")
    if args.limit is not None:
        claims = claims[:max(args.limit, 0)]
    histories, requirements = load_lookups(base)
    pipeline = ClaimPipeline(
        histories, requirements, CODE_DIR / ".cache", mock=args.mock,
        request_delay=args.delay,
    )
    rows = []
    for index, claim in enumerate(claims, 1):
        rows.append(pipeline.review(claim))
        print(f"Reviewed {index}/{len(claims)}: {claim.get('user_id')}")
    output_path = args.output or (repository_root() / "output.csv")
    write_output(rows, output_path)
    print(f"Wrote {len(rows)} rows with verified headers to {output_path}")


if __name__ == "__main__":
    main()
