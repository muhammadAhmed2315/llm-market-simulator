# Offline Classifier Evaluation

A fixed-state check that separates prompt-level classification errors from market feedback effects: each model classifies saved rule-based agent states, with no order book in the loop.

- `build_offline_classifier_dataset.py` runs one rule-based simulation, logs every active fundamental agent's classifier inputs with the rule-based action as ground truth, and writes a balanced sample. The evaluation panel at `classifier_datasets/test_panel/500.csv` has 500 states, 100 per action. The same script produced the LoRA training and validation data in `classifier_datasets/lora_training/`.
- `run_offline_eval.py` evaluates the models and prompt variants in its top-level `BATCHES` list and writes one response CSV per model/prompt pair. Prompts come from `simulation/agents/llm_prompts.py`, shared with the live simulation. Complete outputs are skipped unless `overwrite` is set.
- `analysis_scripts/plot_offline_accuracy.py` draws the per-model accuracy chart (`results/phase3/offline_eval/accuracy_line_chart.png`).

Outputs live under `results/phase3/offline_eval/`, one folder per prompt variant (`experiment1/` to `experiment4/`, plus the two cross-over variants), with one CSV per model (e.g. `qwen3_8b.csv`).

## Datasets: seeds, overlap and provenance

| File | Simulation | Use |
| --- | --- | --- |
| `classifier_datasets/test_panel/raw.csv` -> `500.csv` | 1,000 ticks | Offline evaluation panel (100 per action) |
| `classifier_datasets/lora_training/raw_10_000.csv` -> `train_10_000.csv` | 10,000 ticks | LoRA training set |
| `classifier_datasets/lora_training/raw_1_000.csv` -> `val_1_000.csv` | 1,000 ticks | LoRA validation set (200 per action) |

All three were built with the same seed (`seed_base` 42, `run_id` 0), so all 100 fundamental agents have the same parameters in each. They are nonetheless separate runs with different market paths, because they were built with an earlier version of the code in which every agent's `decide()` ran in worker threads; the threads interleaved their random draws, so a run was not repeatable from its seed. Overlap between the sets was checked on the values the prompt shows (`current_estimate`, `best_ask`, `best_bid`, `x_market`): 0 shared states between training and test, 0 between training and validation, and 1 between validation and test.

Rule-based runs are now sequential and reproducible, so rebuilding a dataset with today's code and its saved settings (`raw_1_000.config.json`, `raw.config.json`) gives a repeatable, equivalent sample, but not the committed files (for example 14,982 states rather than the committed 15,038). The committed datasets are the ones every offline and LoRA result was measured on and are the record; the builder refuses to overwrite them unless `--overwrite` is passed.
