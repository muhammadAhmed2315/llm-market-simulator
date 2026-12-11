# LoRA Training Metadata

The trained adapter weights aren't committed (`lora/adapters/` is gitignored). Each folder here keeps the two small metadata files from training:

- `adapter_config.json`: PEFT config (base model, rank, alpha, dropout, target modules).
- `trainer_state.json`: Hugging Face Trainer log (training loss every 25 steps, validation loss every 250 steps, total steps and epochs).

| Adapter | Base model |
| --- | --- |
| `llama3_2_3b_exp1_rule_sft_1epoch` | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` |
| `qwen3_8b_exp1_rule_sft_1epoch` | `unsloth/Qwen3-8B-bnb-4bit` |

Both adapters were trained for 1 epoch on `classifier_datasets/lora_training/train_10k_exp1.jsonl` (10,000 examples; batch size 2 x gradient accumulation 8 = 625 steps) and validated on `val_1k_exp1.jsonl`, with LoRA rank 16, alpha 16, dropout 0 and learning rate 2e-4.

I didn't save the exact CLI commands when I ran them, so these are reconstructed from `trainer_state.json` and the script's defaults (seed wasn't logged, so it was the default `3407` unless overridden):

```
python lora/train_lora_unsloth.py --epochs 1 --logging-steps 25 --eval-steps 250 --save-steps 250 \
    --output-dir lora/adapters/llama3_2_3b_exp1_rule_sft_1epoch

python lora/train_lora_unsloth.py --epochs 1 --logging-steps 25 --eval-steps 250 --save-steps 250 \
    --model-name unsloth/Qwen3-8B-bnb-4bit --output-dir lora/adapters/qwen3_8b_exp1_rule_sft_1epoch
```
