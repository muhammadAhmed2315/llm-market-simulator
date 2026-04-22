# Offline Classifier Evaluation

A fixed-state check that separates prompt-level classification errors from market feedback effects: each model classifies saved rule-based agent states, with no order book in the loop.

- `build_offline_classifier_dataset.py` runs one rule-based simulation, logs every active fundamental agent's classifier inputs with the rule-based action as ground truth, and writes a balanced sample. The evaluation panel at `results/Phase 3/Offline Classifier Evaluation/dataset/500.csv` has 500 states, 100 per action. The same script produced the LoRA training and validation data in `lora/data/`.
- `run_offline_eval.py` evaluates the models and prompt variants in its top-level `BATCHES` list and writes one response CSV per model/prompt pair. Prompts come from `simulation/agents/llm_prompts.py`, shared with the live simulation. Complete outputs are skipped unless `overwrite` is set.
- `plot_offline_accuracy.py` draws the per-model accuracy chart (`figures/offline_classifier_line_chart.png`).

Outputs live under `results/Phase 3/Offline Classifier Evaluation/`, one folder per prompt variant (`Experiment 1/` to `Experiment 4/`, plus the two cross-over variants).
