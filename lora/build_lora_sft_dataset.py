"""
Build chat-style SFT JSONL files for the LoRA pilot.

The input CSVs are balanced rule-labelled classifier states under
`lora/data/`. Each row is rendered using the Phase 3 Experiment 1
financial prompt and paired with the rule-correct JSON action.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.agents.llm_prompts import PROMPT_VARIANTS, PromptInputs

DEFAULT_DATASET_DIR = PROJECT_ROOT / "lora" / "data"

DEFAULT_TRAIN_CSV = DEFAULT_DATASET_DIR / "train_10_000.csv"
DEFAULT_VAL_CSV = DEFAULT_DATASET_DIR / "val_1_000.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "lora" / "data"
DEFAULT_HOLDOUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "Phase 3"
    / "Offline Classifier Evaluation"
    / "dataset"
    / "500.csv"
)

MARKET_ACTIONS = {
    "MARKET_BUY",
    "MARKET_SELL",
    "LIMIT_BUY",
    "LIMIT_SELL",
    "ABSTAIN",
}

REQUIRED_COLUMNS = [
    "current_estimate",
    "best_ask",
    "best_bid",
    "x_market",
    "market_buy_threshold",
    "market_sell_threshold",
    "correct_action",
]

PROMPT_VISIBLE_COLUMNS = REQUIRED_COLUMNS


def render_exp1_prompt(row: dict[str, str]) -> str:
    """Render the Experiment 1 prompt (shared with the offline eval and live agent)."""
    return PROMPT_VARIANTS["exp1_financial_formula"].render(PromptInputs.from_row(row))


def prompt_visible_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[column] for column in PROMPT_VISIBLE_COLUMNS)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} does not contain a CSV header")

        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")

        rows = list(reader)

    invalid_actions = sorted(
        {row["correct_action"] for row in rows if row["correct_action"] not in MARKET_ACTIONS}
    )
    if invalid_actions:
        raise ValueError(f"{path} contains invalid actions: {', '.join(invalid_actions)}")

    return rows


def make_chat_record(row: dict[str, str]) -> dict[str, list[dict[str, str]]]:
    action = row["correct_action"]
    assistant_content = json.dumps({"action": action})
    return {
        "messages": [
            {"role": "user", "content": render_exp1_prompt(row)},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def write_jsonl(rows: list[dict[str, str]], path: Path, overwrite: bool) -> Counter[str]:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")

    path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()

    with path.open("w") as f:
        for row in rows:
            counts[row["correct_action"]] += 1
            f.write(json.dumps(make_chat_record(row), ensure_ascii=False) + "\n")

    return counts


def count_overlaps(
    left: list[dict[str, str]], right: list[dict[str, str]]
) -> int:
    left_keys = {prompt_visible_key(row) for row in left}
    right_keys = {prompt_visible_key(row) for row in right}
    return len(left_keys & right_keys)


def duplicate_prompt_count(rows: list[dict[str, str]]) -> int:
    counts = Counter(prompt_visible_key(row) for row in rows)
    return sum(count - 1 for count in counts.values() if count > 1)


def print_counts(label: str, counts: Counter[str]) -> None:
    print(label)
    for action in sorted(MARKET_ACTIONS):
        print(f"  {action}: {counts[action]}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Experiment 1 LoRA/SFT JSONL files from balanced CSVs."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--holdout-csv",
        type=Path,
        default=DEFAULT_HOLDOUT_CSV,
        help="Optional CSV used only for overlap reporting.",
    )
    parser.add_argument(
        "--train-output-name",
        default="train_10k_exp1.jsonl",
    )
    parser.add_argument(
        "--val-output-name",
        default="val_1k_exp1.jsonl",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output JSONL files.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    train_rows = load_csv(args.train_csv)
    val_rows = load_csv(args.val_csv)

    train_output = args.output_dir / args.train_output_name
    val_output = args.output_dir / args.val_output_name

    train_counts = write_jsonl(train_rows, train_output, overwrite=args.overwrite)
    val_counts = write_jsonl(val_rows, val_output, overwrite=args.overwrite)

    print(f"Wrote {len(train_rows):,} training examples to {train_output}")
    print_counts("Training class counts:", train_counts)
    print()
    print(f"Wrote {len(val_rows):,} validation examples to {val_output}")
    print_counts("Validation class counts:", val_counts)
    print()
    print(f"Train duplicate prompt-visible rows: {duplicate_prompt_count(train_rows)}")
    print(f"Validation duplicate prompt-visible rows: {duplicate_prompt_count(val_rows)}")
    print(f"Train/validation prompt-visible overlap: {count_overlaps(train_rows, val_rows)}")

    if args.holdout_csv.exists():
        holdout_rows = load_csv(args.holdout_csv)
        print(f"Train/holdout prompt-visible overlap: {count_overlaps(train_rows, holdout_rows)}")
        print(f"Validation/holdout prompt-visible overlap: {count_overlaps(val_rows, holdout_rows)}")
    else:
        print(f"Holdout CSV not found, skipping overlap check: {args.holdout_csv}")


if __name__ == "__main__":
    main()
