"""
Evaluate a trained LoRA adapter on the untouched 500-state offline panel.

This is the first post-training check for the LoRA pilot. It loads the adapter
with Unsloth, renders the Phase 3 Experiment 1 financial prompt for each state,
generates a JSON action, and writes an offline-evaluation CSV plus a short
Markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.agents.llm_prompts import PROMPT_VARIANTS, PromptInputs

DEFAULT_ADAPTER_DIR = (
    PROJECT_ROOT / "lora" / "adapters" / "llama3_2_3b_exp1_rule_sft_1epoch"
)
DEFAULT_STATES_CSV = (
    PROJECT_ROOT / "classifier_datasets" / "test_panel" / "500.csv"
)
DEFAULT_OUTPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "phase3"
    / "lora"
    / "offline_eval"
    / "llama3_2_3b_exp1_rule_sft_1epoch.csv"
)

MARKET_ACTIONS = (
    "MARKET_BUY",
    "MARKET_SELL",
    "LIMIT_BUY",
    "LIMIT_SELL",
    "ABSTAIN",
)

OUTPUT_FIELDNAMES = [
    "row_id",
    "run_id",
    "tick",
    "agent_id",
    "prompt_variant",
    "model",
    "backend",
    "current_estimate",
    "best_ask",
    "best_bid",
    "x_market",
    "market_buy_threshold",
    "market_sell_threshold",
    "correct_action",
    "raw_model_action",
    "predicted_action",
    "is_correct",
    "is_valid",
    "error",
    "raw_response",
]


def render_exp1_prompt(row: dict[str, str]) -> str:
    """Render the Experiment 1 prompt (shared with the offline eval and live agent)."""
    return PROMPT_VARIANTS["exp1_financial_formula"].render(PromptInputs.from_row(row))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a LoRA adapter on the Phase 3 500-state offline panel."
    )
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--states-csv", type=Path, default=DEFAULT_STATES_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--row-limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output CSV and summary instead of stopping",
    )
    return parser


def load_states(path: Path, row_limit: int | None) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} does not contain a CSV header")
        rows = [{"row_id": str(row_id), **row} for row_id, row in enumerate(reader)]

    if row_limit is not None:
        rows = rows[:row_limit]
    return rows


def parse_action(raw_response: str) -> tuple[str, str, bool, str]:
    cleaned = raw_response.strip()
    if not cleaned:
        return "", "", False, "empty response"

    json_match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
        except json.JSONDecodeError as exc:
            return "", "", False, f"invalid json: {exc}"

        action = str(payload.get("action", "")).strip()
        if action in MARKET_ACTIONS:
            return action, action, True, ""
        return action, "", False, f"unexpected action {action!r}"

    action_match = re.search(
        r"\b(MARKET_BUY|MARKET_SELL|LIMIT_BUY|LIMIT_SELL|ABSTAIN)\b",
        cleaned,
    )
    if action_match:
        action = action_match.group(1)
        return action, action, True, ""

    return "", "", False, "no action found"


def make_output_row(
    row: dict[str, str],
    *,
    model: str,
    raw_response: str,
) -> dict[str, Any]:
    raw_model_action, predicted_action, is_valid, error = parse_action(raw_response)
    is_correct = is_valid and predicted_action == row["correct_action"]

    return {
        "row_id": row["row_id"],
        "run_id": row["run_id"],
        "tick": row["tick"],
        "agent_id": row["agent_id"],
        "prompt_variant": "exp1_financial_formula",
        "model": model,
        "backend": "unsloth_lora",
        "current_estimate": row["current_estimate"],
        "best_ask": row["best_ask"],
        "best_bid": row["best_bid"],
        "x_market": row["x_market"],
        "market_buy_threshold": row["market_buy_threshold"],
        "market_sell_threshold": row["market_sell_threshold"],
        "correct_action": row["correct_action"],
        "raw_model_action": raw_model_action,
        "predicted_action": predicted_action,
        "is_correct": is_correct,
        "is_valid": is_valid,
        "error": error,
        "raw_response": raw_response,
    }


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def confusion_matrix(rows: list[dict[str, Any]]) -> dict[str, Counter[str]]:
    matrix: dict[str, Counter[str]] = {action: Counter() for action in MARKET_ACTIONS}
    for row in rows:
        correct = row["correct_action"]
        predicted = row["predicted_action"] if row["is_valid"] else "INVALID"
        matrix[correct][predicted] += 1
    return matrix


def write_summary(path: Path, rows: list[dict[str, Any]], elapsed: float) -> None:
    total = len(rows)
    valid = sum(row["is_valid"] for row in rows)
    correct = sum(row["is_correct"] for row in rows)
    accuracy = correct / total if total else 0.0
    validity = valid / total if total else 0.0

    true_counts = Counter(row["correct_action"] for row in rows)
    correct_by_action = Counter(
        row["correct_action"] for row in rows if row["is_correct"]
    )
    predicted_counts = Counter(
        row["predicted_action"] if row["is_valid"] else "INVALID" for row in rows
    )
    matrix = confusion_matrix(rows)

    lines = [
        "# LoRA Offline Evaluation Summary",
        "",
        f"- Rows: {total}",
        f"- Valid responses: {valid}/{total} ({validity:.1%})",
        f"- Correct responses: {correct}/{total} ({accuracy:.1%})",
        f"- Runtime: {elapsed:.2f}s",
        "",
        "## Per-Class Recall",
        "",
        "| Correct action | Correct | Total | Recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for action in MARKET_ACTIONS:
        denom = true_counts[action]
        recall = correct_by_action[action] / denom if denom else 0.0
        lines.append(
            f"| `{action}` | {correct_by_action[action]} | {denom} | {recall:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Predicted Distribution",
            "",
            "| Predicted action | Count | Share |",
            "| --- | ---: | ---: |",
        ]
    )
    for action in (*MARKET_ACTIONS, "INVALID"):
        count = predicted_counts[action]
        if count:
            lines.append(f"| `{action}` | {count} | {count / total:.1%} |")

    lines.extend(
        [
            "",
            "## Confusion Matrix",
            "",
            "| Correct \\ Predicted | MARKET_BUY | MARKET_SELL | LIMIT_BUY | LIMIT_SELL | ABSTAIN | INVALID |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for correct_action in MARKET_ACTIONS:
        counts = matrix[correct_action]
        lines.append(
            f"| `{correct_action}` | "
            f"{counts['MARKET_BUY']} | "
            f"{counts['MARKET_SELL']} | "
            f"{counts['LIMIT_BUY']} | "
            f"{counts['LIMIT_SELL']} | "
            f"{counts['ABSTAIN']} | "
            f"{counts['INVALID']} |"
        )

    path.write_text("\n".join(lines) + "\n")


def batched(items: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def apply_chat_template(tokenizer: Any, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main() -> None:
    args = build_arg_parser().parse_args()

    # Check before loading the model, so a mistake costs seconds rather than a full
    # evaluation. The default output path is a committed result.
    summary_path = args.output_csv.with_suffix(".summary.md")
    existing = [str(p) for p in (args.output_csv, summary_path) if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {', '.join(existing)}. "
            "Pass a different --output-csv, or --overwrite."
        )

    # Import Unsloth before Transformers so its patches are applied.
    from unsloth import FastLanguageModel

    import torch

    states = load_states(args.states_csv, args.row_limit)
    if not states:
        raise ValueError(f"No states loaded from {args.states_csv}")

    print(f"Loading LoRA adapter: {args.adapter_dir}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter_dir),
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: list[dict[str, Any]] = []
    started = time.perf_counter()

    for batch_index, batch in enumerate(batched(states, args.batch_size), start=1):
        prompts = [apply_chat_template(tokenizer, render_exp1_prompt(row)) for row in batch]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_seq_length,
            add_special_tokens=False,
        ).to(device)

        input_width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        responses = tokenizer.batch_decode(
            generated[:, input_width:],
            skip_special_tokens=True,
        )
        for row, response in zip(batch, responses):
            results.append(
                make_output_row(
                    row,
                    model=args.adapter_dir.name,
                    raw_response=response.strip(),
                )
            )

        completed = min(batch_index * args.batch_size, len(states))
        if completed == len(states) or completed % args.progress_every == 0:
            print(f"Evaluated {completed}/{len(states)} rows", flush=True)

    elapsed = time.perf_counter() - started
    write_results(args.output_csv, results)
    write_summary(summary_path, results, elapsed)

    valid = sum(row["is_valid"] for row in results)
    correct = sum(row["is_correct"] for row in results)
    print(f"Wrote results to {args.output_csv}")
    print(f"Wrote summary to {summary_path}")
    print(
        f"valid={valid}/{len(results)} ({valid / len(results):.1%}), "
        f"correct={correct}/{len(results)} ({correct / len(results):.1%}), "
        f"elapsed={elapsed:.2f}s",
    )


if __name__ == "__main__":
    main()
