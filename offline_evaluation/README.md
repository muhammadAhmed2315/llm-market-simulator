# Offline Classifier Evaluation

This folder tests models on saved agent states with no order book in the loop, so classification errors can be separated from market feedback.

- `build_offline_classifier_dataset.py` runs a rule-based simulation, records each active fundamental agent's inputs alongside the rule-based action, and writes a balanced CSV. This produced the 500-state evaluation panel (`classifier_datasets/test_panel/500.csv`, 100 rows per action) and the LoRA training/validation sets (`classifier_datasets/lora_training/`).
- `run_offline_eval.py` runs the models and prompt variants listed in its `BATCHES` config against the panel, using the same prompt definitions in `simulation/agents/llm_prompts.py` as the live simulator. Already-finished outputs are skipped unless `overwrite` is set.
- `analysis_scripts/plot_offline_accuracy.py` plots the results to `results/phase3/offline_eval/accuracy_line_chart.png`.

Outputs go into `results/phase3/offline_eval/`, grouped by prompt variant with one CSV per model (for example `qwen3_8b.csv`).

## Datasets and provenance

| File | Simulation | Purpose |
| --- | --- | --- |
| `classifier_datasets/test_panel/raw.csv` -> `500.csv` | 1,000 ticks | Evaluation panel (100 per action) |
| `classifier_datasets/lora_training/raw_10_000.csv` -> `train_10_000.csv` | 10,000 ticks | LoRA training set |
| `classifier_datasets/lora_training/raw_1_000.csv` -> `val_1_000.csv` | 1,000 ticks | LoRA validation set (200 per action) |

All three runs used `seed_base=42` and `run_id=0`, so the 100 fundamental agents had the same parameters in each. They still followed different market paths because they were generated on an older version of the simulator where `decide()` ran in worker threads, interleaving random draws. Checking overlap on the four prompt inputs (`current_estimate`, `best_ask`, `best_bid`, `x_market`) gives 0 shared states between training and test, 0 between training and validation, and 1 between validation and test.

Rule-based runs are now sequential and deterministic, so re-running the builder with the saved configs (`raw.config.json`, `raw_1_000.config.json`) gives a repeatable equivalent sample rather than the exact committed CSVs (e.g. 14,982 states vs the committed 15,038). Every offline and LoRA score was measured on the committed files, so the script won't overwrite them unless you pass `--overwrite`.
