# LoRA training metadata

The adapter weights are not committed (`lora/adapters/` is gitignored). Each folder
here keeps the two small files that record how its adapter was trained:

- `adapter_config.json`: the LoRA configuration (base model, rank, alpha, dropout,
  target modules), written by PEFT.
- `trainer_state.json`: the training log (loss every 25 steps, validation loss every
  250 steps, total steps and epochs), written by the Hugging Face Trainer.

| Adapter | Base model |
| --- | --- |
| `llama3_2_3b_exp1_rule_sft_1epoch` | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` |
| `qwen3_8b_exp1_rule_sft_1epoch` | `unsloth/Qwen3-8B-bnb-4bit` |

Both were trained for 1 epoch on `classifier_datasets/lora_training/train_10k_exp1.jsonl`
(10,000 examples; batch size 2 x gradient accumulation 8 = 625 steps), validated on
`val_1k_exp1.jsonl`, with LoRA rank 16, alpha 16, dropout 0 and learning rate 2e-4.

The training commands were not recorded at the time. These are reconstructed from
the saved trainer state and the script's defaults, and reproduce every setting
recorded in it:

```
python lora/train_lora_unsloth.py --epochs 1 --logging-steps 25 --eval-steps 250 --save-steps 250 \
    --output-dir lora/adapters/llama3_2_3b_exp1_rule_sft_1epoch

python lora/train_lora_unsloth.py --epochs 1 --logging-steps 25 --eval-steps 250 --save-steps 250 \
    --model-name unsloth/Qwen3-8B-bnb-4bit --output-dir lora/adapters/qwen3_8b_exp1_rule_sft_1epoch
```

The seed is not stored in the trainer state; it was the script's default (3407)
unless overridden.
