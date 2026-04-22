"""
Run fixed-state offline classifier evaluations for Phase 3 prompt variants.

For each (model, prompt_variant) pair, the runner replays the saved
fundamental-agent states from a balanced dataset (e.g. dataset/500.csv) through
the LLM and compares the predicted action to the rule-based ground truth. Order
book feedback is intentionally cut out of the loop, so this measures the prompt
+ model in isolation, with no path-dependence on prior LLM mistakes.

The runner uses a small top-level BATCHES list instead of CLI arguments,
matching the style of the main experiment script while keeping this evaluation
separate from the market simulator.
"""

from __future__ import annotations

import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

# Let the script run both as `python evaluation/...` and from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llms.GeminiLLMClient import GeminiLLMClient
from llms.OllamaLLMClient import OllamaLLMClient
from simulation.agents.llm_prompts import PROMPT_VARIANTS, PromptInputs, PromptVariant


MARKET_ACTIONS = (
    "MARKET_BUY",
    "MARKET_SELL",
    "LIMIT_BUY",
    "LIMIT_SELL",
    "ABSTAIN",
)

MODEL_BACKENDS = {
    "gemini-3.1-flash-lite-preview": "gemini",
}

BATCHES = [
    {
        "name": "offline_classifier_core",
        "states_path": "results/Phase 3/Offline Classifier Evaluation/dataset/500.csv",
        "output_dir": "results/Phase 3/Offline Classifier Evaluation",
        "models": [
            "gemini-3.1-flash-lite-preview",
            "gemma4:e4b",
            "llama3.2:3b",
            "qwen2.5:7b",
            "qwen3.5:9b",
            "gemma4:e2b",
            "llama3.1:8b",
            "phi4-mini",
            "qwen3.5:4b",
            "qwen3:8b",
        ],
        "prompt_variants": [
            # "exp1_financial_formula",
            # "exp2_precomputed_thresholds",
            # "exp3_structured_few_shot",
            # "exp4_decontextualised",
            # "financial_context_neutral_labels",
            "abstract_context_financial_labels",
        ],
        "row_limit": None,
        "overwrite": False,
        "parallel_workers": 4,
    }
]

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
]


# Output sub-folder (under the batch's output_dir) for each prompt variant. The
# prompts themselves live in simulation/agents/llm_prompts.py, shared with the
# live simulation.
VARIANT_FOLDERS = {
    "exp1_financial_formula": "Experiment 1",
    "exp2_precomputed_thresholds": "Experiment 2",
    "exp3_structured_few_shot": "Experiment 3",
    "exp4_decontextualised": "Experiment 4",
    "financial_context_neutral_labels": "Financial Context Neutral Labels",
    "abstract_context_financial_labels": "Abstract Context Financial Labels",
}


def safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_states(states_path: Path, row_limit: int | None) -> list[dict[str, str]]:
    with states_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{states_path} does not contain a CSV header")

        rows = [{"row_id": str(row_id), **row} for row_id, row in enumerate(reader)]

    if row_limit is not None:
        rows = rows[:row_limit]

    return rows


def output_is_complete(path: Path, expected_row_ids: set[int]) -> bool:
    if not path.exists():
        return False

    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "row_id" not in reader.fieldnames:
                return False
            row_ids = [int(row["row_id"]) for row in reader]
    except (OSError, ValueError, KeyError, csv.Error):
        return False

    return len(row_ids) == len(expected_row_ids) and set(row_ids) == expected_row_ids


def make_client(model: str, backend: str) -> Any:
    if backend == "gemini":
        return GeminiLLMClient(model=model)
    if backend == "ollama":
        return OllamaLLMClient(model=model)
    raise ValueError(f"Unsupported backend {backend!r} for model {model!r}")


def concise_error(error: Exception, max_length: int = 180) -> str:
    message = f"{type(error).__name__}: {error}"
    if len(message) <= max_length:
        return message
    return message[: max_length - 3] + "..."


def evaluate_row(
    row: dict[str, str],
    *,
    prompt_variant: str,
    model: str,
    backend: str,
    client: Any,
    schema: type[BaseModel],
    render_prompt: Callable[[dict[str, str]], str],
    action_map: dict[str, str] | None,
) -> dict[str, Any]:
    prompt = render_prompt(row)
    raw_model_action = ""
    predicted_action = ""
    is_valid = False
    error = ""

    try:
        response = client.generate(prompt, schema)
    except Exception as exc:
        response = False
        error = concise_error(exc)

    if response is False:
        if not error:
            error = "generate returned False"
    else:
        raw_model_action = getattr(response, "action", "")
        if not raw_model_action:
            error = "response did not contain an action"
        elif action_map is None:
            predicted_action = raw_model_action
            if predicted_action in MARKET_ACTIONS:
                is_valid = True
            else:
                error = f"unexpected action {raw_model_action!r}"
        else:
            predicted_action = action_map.get(raw_model_action, "")
            if predicted_action:
                is_valid = True
            else:
                error = f"unexpected action {raw_model_action!r}"

    is_correct = is_valid and predicted_action == row["correct_action"]

    return {
        "row_id": row["row_id"],
        "run_id": row["run_id"],
        "tick": row["tick"],
        "agent_id": row["agent_id"],
        "prompt_variant": prompt_variant,
        "model": model,
        "backend": backend,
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
    }


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def run_model_prompt(
    *,
    states: list[dict[str, str]],
    output_path: Path,
    prompt_variant: str,
    model: str,
    backend: str,
    variant: PromptVariant,
    parallel_workers: int,
) -> None:
    print(
        f"  Prompt start: {prompt_variant} -> {output_path.relative_to(PROJECT_ROOT)}",
        flush=True,
    )

    client = make_client(model, backend)
    schema = variant.schema
    render_prompt = lambda row: variant.render(PromptInputs.from_row(row))
    action_map = variant.action_map

    if backend == "gemini":
        parallel_workers = 1

    started = time.perf_counter()
    results: list[dict[str, Any]] = [None] * len(states)  # type: ignore[list-item]

    if parallel_workers <= 1:
        for index, row in enumerate(states, start=1):
            results[index - 1] = evaluate_row(
                row,
                prompt_variant=prompt_variant,
                model=model,
                backend=backend,
                client=client,
                schema=schema,
                render_prompt=render_prompt,
                action_map=action_map,
            )
            print(
                f"    {model} / {prompt_variant}: {index}/{len(states)} rows",
                flush=True,
            )
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            future_to_index = {
                executor.submit(
                    evaluate_row,
                    row,
                    prompt_variant=prompt_variant,
                    model=model,
                    backend=backend,
                    client=client,
                    schema=schema,
                    render_prompt=render_prompt,
                    action_map=action_map,
                ): idx
                for idx, row in enumerate(states)
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                results[idx] = future.result()
                completed += 1
                print(
                    f"    {model} / {prompt_variant}: {completed}/{len(states)} rows",
                    flush=True,
                )

    write_results(output_path, results)

    elapsed = time.perf_counter() - started
    valid = sum(row["is_valid"] for row in results)
    correct = sum(row["is_correct"] for row in results)
    accuracy = correct / len(results) if results else 0.0
    print(
        f"  Prompt finish: {prompt_variant} wrote {len(results)} rows "
        f"(valid={valid}, correct={correct}, accuracy={accuracy:.3f}, "
        f"took={elapsed:.2f}s)",
        flush=True,
    )


def run_batch(batch: dict[str, Any]) -> None:
    name = batch.get("name", "unnamed_batch")
    states_path = resolve_path(batch["states_path"])
    output_dir = resolve_path(batch["output_dir"])
    row_limit = batch.get("row_limit")
    overwrite = batch.get("overwrite", False)
    parallel_workers = batch.get("parallel_workers", 4)

    print(f"Batch start: {name}", flush=True)
    states = load_states(states_path, row_limit)
    expected_row_ids = {int(row["row_id"]) for row in states}
    print(
        f"Loaded {len(states)} states from {states_path.relative_to(PROJECT_ROOT)}",
        flush=True,
    )

    for prompt_variant in batch["prompt_variants"]:
        if prompt_variant not in PROMPT_VARIANTS or prompt_variant not in VARIANT_FOLDERS:
            raise ValueError(f"Unknown prompt variant {prompt_variant!r}")

    for model in batch["models"]:
        backend = MODEL_BACKENDS.get(model, "ollama")
        print(f"Model start: {model} ({backend})", flush=True)

        for prompt_variant in batch["prompt_variants"]:
            variant = PROMPT_VARIANTS[prompt_variant]
            prompt_output_dir = output_dir / VARIANT_FOLDERS[prompt_variant]
            output_path = prompt_output_dir / f"{safe_model_name(model)}.csv"

            if not overwrite and output_is_complete(output_path, expected_row_ids):
                print(
                    f"  Prompt skip: {prompt_variant} already complete at "
                    f"{output_path.relative_to(PROJECT_ROOT)}",
                    flush=True,
                )
                continue

            if output_path.exists() and not overwrite:
                print(
                    f"  Prompt rerun: {prompt_variant} output incomplete or corrupt",
                    flush=True,
                )
            elif output_path.exists() and overwrite:
                print(f"  Prompt rerun: {prompt_variant} overwrite=True", flush=True)

            run_model_prompt(
                states=states,
                output_path=output_path,
                prompt_variant=prompt_variant,
                model=model,
                backend=backend,
                variant=variant,
                parallel_workers=parallel_workers,
            )

        print(f"Model finish: {model}", flush=True)

    print(f"Batch finish: {name}", flush=True)


def main() -> None:
    for batch in BATCHES:
        run_batch(batch)


if __name__ == "__main__":
    main()
