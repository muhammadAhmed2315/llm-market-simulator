"""
Train a LoRA adapter for the Phase 3 Experiment 1 rule-classification task.

The script expects chat-style JSONL files produced by
`lora/build_lora_sft_dataset.py`. It uses Unsloth to load a 4-bit Llama
3.2 3B Instruct checkpoint, trains only on the assistant JSON response, and
saves the resulting adapter for later offline/live evaluation.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
DEFAULT_TRAIN_JSONL = PROJECT_ROOT / "classifier_datasets" / "lora_training" / "train_10k_exp1.jsonl"
DEFAULT_VAL_JSONL = PROJECT_ROOT / "classifier_datasets" / "lora_training" / "val_1k_exp1.jsonl"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "lora" / "adapters" / "llama3_2_3b_exp1_rule_sft"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a LoRA adapter with Unsloth for the Experiment 1 classifier task."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Set to a small value such as 10 for a smoke test. -1 means use epochs.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--dataset-num-proc", type=int, default=2)
    parser.add_argument("--overwrite-output-dir", action="store_true")
    parser.add_argument(
        "--save-merged-16bit",
        action="store_true",
        help="Also save a merged 16-bit model. Adapter-only saving is the default.",
    )
    return parser


def validate_jsonl(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open() as f:
        first_line = f.readline()
    if not first_line:
        raise ValueError(f"{path} is empty")

    item = json.loads(first_line)
    messages = item.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError(f"{path} does not look like the expected chat JSONL format")
    if messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        raise ValueError(f"{path} must contain user/assistant message pairs")


def apply_chat_template(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def make_training_arguments(
    *,
    output_dir: Path,
    epochs: float,
    max_steps: int,
    learning_rate: float,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    logging_steps: int,
    eval_steps: int,
    save_steps: int,
    seed: int,
    overwrite_output_dir: bool,
    bf16: bool,
) -> Any:
    from transformers import TrainingArguments

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "warmup_ratio": 0.03,
        "logging_steps": logging_steps,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "save_total_limit": 2,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "seed": seed,
        "bf16": bf16,
        "fp16": not bf16,
        "report_to": "none",
    }

    # Transformers renamed `evaluation_strategy` to `eval_strategy` in newer
    # versions. Support either so the same script works across cloud images.
    signature = inspect.signature(TrainingArguments.__init__)
    if "overwrite_output_dir" in signature.parameters:
        kwargs["overwrite_output_dir"] = overwrite_output_dir
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "steps"
        kwargs["save_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"
        kwargs["save_strategy"] = "steps"

    unsupported = sorted(key for key in kwargs if key not in signature.parameters)
    for key in unsupported:
        print(f"TrainingArguments does not support {key!r}; dropping it.")
        kwargs.pop(key)

    return TrainingArguments(**kwargs)


def main() -> None:
    args = build_arg_parser().parse_args()

    validate_jsonl(args.train_jsonl)
    validate_jsonl(args.val_jsonl)

    # Import the training stack lazily so `py_compile` still works on machines
    # where the cloud-only fine-tuning dependencies are not installed.
    from unsloth import FastLanguageModel

    import torch
    from datasets import load_dataset
    from transformers import DataCollatorForSeq2Seq, Trainer

    print(f"Loading base model: {args.model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    data_files = {
        "train": str(args.train_jsonl),
        "validation": str(args.val_jsonl),
    }
    dataset = load_dataset("json", data_files=data_files)

    def tokenize_example(example: dict[str, Any]) -> dict[str, Any]:
        messages = example["messages"]
        prompt_messages = [messages[0]]

        full_text = apply_chat_template(
            tokenizer,
            messages,
            add_generation_prompt=False,
        )
        prompt_text = apply_chat_template(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
        )

        full = tokenizer(
            full_text,
            truncation=True,
            max_length=args.max_seq_length,
            add_special_tokens=False,
        )
        prompt = tokenizer(
            prompt_text,
            truncation=True,
            max_length=args.max_seq_length,
            add_special_tokens=False,
        )

        input_ids = full["input_ids"]
        labels = input_ids.copy()
        prompt_length = min(len(prompt["input_ids"]), len(labels))
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": input_ids,
            "attention_mask": full["attention_mask"],
            "labels": labels,
        }

    tokenized = dataset.map(
        tokenize_example,
        remove_columns=dataset["train"].column_names,
        num_proc=args.dataset_num_proc,
        desc="Tokenizing chat examples",
    )

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = make_training_arguments(
        output_dir=args.output_dir,
        epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        overwrite_output_dir=args.overwrite_output_dir,
        bf16=bf16,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized["validation"],
        "data_collator": DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
        ),
    }
    trainer_signature = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("Starting training")
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving LoRA adapter to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()

    if args.save_merged_16bit:
        merged_dir = args.output_dir.with_name(args.output_dir.name + "-merged-16bit")
        print(f"Saving merged 16-bit model to {merged_dir}")
        model.save_pretrained_merged(
            str(merged_dir),
            tokenizer,
            save_method="merged_16bit",
        )

    print("Done")


if __name__ == "__main__":
    main()
