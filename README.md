# Agent-Based Market Simulation with Small Language Model Traders

Third-year project. An order-book market simulator based on Mota Navarro & Larralde (2017), *A detailed heterogeneous agent model for a single asset financial market with trading via an order book* (PLoS ONE), extended to test whether small language models (SLMs) can stand in for the model's rule-based traders.

- **Phases 1–2:** build the simulator and check that it reproduces the paper's stylised facts: fat-tailed returns, volatility clustering, no autocorrelation in returns, and the effect of technical traders on kurtosis and trading volume.
- **Phase 3:** replace the fundamental agent's order-type decision (one of five actions: market/limit buy, market/limit sell, abstain) with an LLM, and compare the result with the rule-based baseline:
  - **Live experiments 1–4:** four prompt designs, run in the market with ten models.
  - **Offline classifier evaluation:** the same models classify 500 saved market states, with no market feedback, across six prompt variants.
  - **LoRA pilot:** fine-tune two SLMs on the rule-based decisions, then re-test them offline and live.

Gemini 3.1 Flash Lite produces working markets under every prompt. Most SLMs do not. On the 500-state panel they reach roughly 28–32% average accuracy, against 81–99.8% for Gemini. After LoRA fine-tuning, Llama 3.2 3B goes from 30.2% to 98.4% and Qwen3 8B from 28.0% to 100%. In the live market, both fine-tuned models also produce mostly working runs. The full write-ups are in [`results/phase3/progress.md`](results/phase3/progress.md), [`results/phase3/offline_eval/six_variant_report.md`](results/phase3/offline_eval/six_variant_report.md) and [`results/phase3/lora/metrics.md`](results/phase3/lora/metrics.md).

## Layout

```
app.py                  Runs simulation batches (configure via BATCHES at the bottom)
config.py               Simulation constants (news process, initial book, money precision)
market_engine/          Order book and the read-only MarketData API agents use
simulation/             Simulation loop, statistics, news events
  agents/               FundamentalAgent, TechnicalAgent, LLMFundamentalAgent,
                        llm_prompts.py (the prompt variants shared by live and offline runs)
llms/                   LLM clients: Ollama, Gemini (Vertex AI), Unsloth LoRA adapters
utils/                  Money, orders, trades, event bus
offline_evaluation/     Builds the classifier datasets and runs the offline evaluation
lora/                   LoRA training and adapter evaluation (adapters/ is gitignored)
analysis_scripts/       Turn saved results into figures and reports
classifier_datasets/    test_panel/ (500-state evaluation panel), lora_training/
results/
  phase2/               figures/ and the data/ each figure was drawn from
  phase3/
    live/               experiment1..4/<model>/: per-run prices, decisions, config.json
    offline_eval/       One folder per prompt variant, one CSV per model
    lora/               offline_eval/, live/, training/ (adapter configs and logs), metrics, figures
    progress.md         Phase 3 write-up
  scratch/              Throwaway runs (gitignored)
tests/                  pytest suite
```

Model and adapter folders use the model name with every non-alphanumeric run replaced by `_` (e.g. `qwen3:8b` → `qwen3_8b`).

## Setup

Python 3.13.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` lists the direct dependencies, pinned to the versions the results were produced with. The default run needs nothing else. LLM runs need one of:

- **Ollama** running locally, with the model pulled (e.g. `ollama pull qwen3:8b`).
- **Gemini** through Vertex AI: copy `.env.example` to `.env` and set `GOOGLE_CLOUD_PROJECT` (optionally `GOOGLE_CLOUD_LOCATION`, default `us-central1`). The variables can also be set in the environment.
- **LoRA adapters:** a CUDA GPU and [Unsloth](https://github.com/unslothai/unsloth), which is not in `requirements.txt`.

## Running

```
.venv/bin/python app.py         # quick rule-based run -> results/scratch/quick_run/
.venv/bin/python -m pytest      # tests
```

`app.py` runs every batch in its `BATCHES` list and saves each batch's settings as `config.json` next to the results, so a past experiment can be re-run by copying its `config.json` back into `BATCHES`. The comment above `BATCHES` lists the settings for LLM runs: `n_llm_fundamental`, `llm_client_type`, `llm_model` and `prompt_variant`. `prompt_variant` is required whenever there are LLM agents, and is checked before any run starts:

| `prompt_variant` | Used by |
| --- | --- |
| `exp1_financial_formula` | Live Experiment 1 and the LoRA pilot (training data, offline and live) |
| `exp2_precomputed_thresholds` | Live Experiment 2 (thresholds computed in code) |
| `exp3_structured_few_shot` | Live Experiment 3 (structured prompt with worked examples) |
| `exp4_decontextualised` | Live Experiment 4 (abstract labels, no financial vocabulary) |
| `financial_context_neutral_labels`, `abstract_context_financial_labels` | Offline evaluation only: the two cross-overs that separate the effect of the context from that of the labels |

Each run writes `<i>.csv` (closing prices), `<i>_trading_volume.csv`, `<i>_technical_agent_activity.csv`, `<i>_mao_buy_signals.csv`, `<i>_mao_sell_signals.csv` and `<i>_decisions.md`, plus `<i>_llm_failures.csv` for runs with LLM agents (calls that returned no usable answer after retries; these are also counted as `Abstain` in the decisions table, as they were in the saved runs, which predate this file). Each batch also gets `config.json` and `decisions_aggregated.md`. Runs whose output already exists are skipped, so an interrupted batch can be resumed. A run that crashes (for example because Ollama is not running) is tried up to three times in total and then skipped; LLM retries and failures are logged as warnings.

Other entry points:

| Script | What it does |
| --- | --- |
| `offline_evaluation/run_offline_eval.py` | Offline classifier evaluation (configure via its `BATCHES`); skips outputs that are already complete |
| `offline_evaluation/build_offline_classifier_dataset.py` | Builds a classifier dataset from a rule-based run; refuses to overwrite existing files unless `--overwrite` is passed |
| `lora/build_lora_sft_dataset.py` | Turns the LoRA training CSVs into chat-format JSONL |
| `lora/train_lora_unsloth.py`, `lora/evaluate_lora_adapter.py` | Train an adapter / evaluate it on the 500-state panel (GPU). The commands used for the two adapters are in [`results/phase3/lora/training/README.md`](results/phase3/lora/training/README.md) |
| `analysis_scripts/phase2_figures.py` | Regenerates every Phase 2 figure into `results/phase2/figures/` |
| `analysis_scripts/decision_analysis.py` | Order-type mix of SLMs vs Gemini per live experiment |
| `analysis_scripts/liveness_gate_sensitivity.py` | Tests each live run against market-liveness thresholds |
| `analysis_scripts/plot_offline_accuracy.py` | Offline accuracy chart |
| `analysis_scripts/lora_pilot_metrics.py`, `plot_lora_figures.py`, `plot_lora_recovery.py` | LoRA pilot metrics and figures |

Each analysis script reads from and writes to `results/`, and runs from any working directory.

## Reproducibility

Rule-based runs are deterministic: agents decide one after another, so a fixed seed gives exactly the same run (`tests/simulation/test_reproducibility.py`). The saved runs, however, all predate that change: they were made while every agent's `decide()` ran in worker threads, which interleaved the random draws. Re-running a saved rule-based configuration therefore gives a statistically equivalent run, not the same file. The Phase 2 figures are drawn from the saved data, so they regenerate exactly; the raw Phase 2 runs came from commit `2c85b10`. The same applies to the classifier datasets; see [`offline_evaluation/README.md`](offline_evaluation/README.md) for their seeds, overlap and provenance.

Phase 3 runs can't be replayed exactly from a seed. LLM outputs vary between calls, and each variation feeds back through the order book into later decisions, so results are read as statistics across the 5 runs per model rather than as individual price paths. Re-running an experiment also depends on matching the model backend, model version, prompt variant and hardware. The saved files under `results/phase3/` are therefore the record of the experiments.

**Code versions.** Live experiments 1–4 ran on commits `92f6861`, `31c0f4c`, `968634b` and `d74d8ad`. In that code, an LLM agent abstained whenever one side of the order book was empty. The current code uses the last trade price for the missing side instead (`resolve_best_quotes` in `simulation/agents/fundamental_agent.py`), as the rule-based agent does; this was committed later, in `3ca8960`, together with the prompt variants. The LoRA live runs were most likely made with the fallback (their configs set `decision_workers`, which was introduced in the same change), so live comparisons between the LoRA and base models carry this difference as well as the fine-tuning.

**Offline/live prompt formatting difference.** The classifier datasets store every value to 4 decimal places (`$21.6600`), and all offline prompts, for every model and variant (and the LoRA training data), are built from them. The live agent sends prices at their real 2dp precision (`$21.66`) and ends the prompt with a newline. The numbers and rules are identical; only the text formatting differs. So every offline score, including the LoRA scores of 98.4% and 100%, was measured on dataset-format prompts, and every live run on live-format prompts. The current code sends exactly the prompts the saved runs used, so this was documented rather than changed.

**Repository size.** The repository is about 1.1 GB, almost all of it the raw Phase 2 runs behind Figure 21 (`results/phase2/data/figure_21/`, about 1 GB), committed so every figure can be traced to its data.
