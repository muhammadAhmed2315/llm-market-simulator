# Approach and Results

This is a short summary of the experiments and what they found. For the codebase, setup and engineering notes, see the main [`README.md`](../README.md).

![Research pipeline](../docs/research-pipeline.drawio.svg)

## Phases 1–2: Validating the rule-based market

Before touching LLMs, I replicated the order-book model from Mota Navarro & Larralde (2017) with rule-based fundamental and technical agents, and checked that it reproduces the paper's stylised facts: fat-tailed returns, volatility clustering, no autocorrelation in returns, and the effect of technical-to-fundamental ratio on excess kurtosis and trading volume.

The figures are in [`phase2/figures/`](phase2/figures/) (for example [`Figure 21.png`](phase2/figures/Figure%2021.png)), drawn from the saved runs in `phase2/data/`.

## Phase 3: Can SLMs replace the fundamental agent?

Rather than building open-ended LLM agents from scratch, I ran a controlled smoke test. The fundamental agent's decision step updates its value estimate from news, checks whether it's active, applies herding, and then picks one of five actions (`MARKET_BUY`, `LIMIT_BUY`, `ABSTAIN`, `LIMIT_SELL`, `MARKET_SELL`). I swapped only that final five-way decision for an LLM, keeping everything else (including limit-price calculation and the 150 technical agents) rule-based.

Each live test ran 100 fundamental agents and 150 technical agents for 1,000 ticks, repeated 5 times per model. I tested Gemini 3.1 Flash Lite as a larger LLM baseline alongside nine local SLMs (2B–9B parameters via Ollama).

### 1. Live experiments (1–4)

Gemini 3.1 Flash Lite produced working markets in all four live experiments (5/5 runs in every variant), showing that the simulation, prompts and integration code weren't the issue: a sufficiently capable LLM can follow the rules and sustain a working market.

For the nine local SLMs, I ran four prompt variants to see why they were failing:

1. **Formula (`exp1_financial_formula`):** raw values and the rule formula. Only `gemma4:e4b` produced a working market (5/5 at the base liveness gate); the other eight stalled with a strong buy-side bias and almost no sells.
2. **Pre-computed thresholds (`exp2_precomputed_thresholds`):** removed the arithmetic. Every SLM failed 0/5, including `gemma4:e4b`. Arithmetic wasn't the bottleneck.
3. **Structured few-shot (`exp3_structured_few_shot`):** added structured formatting and five worked examples. Still 0/5 for all nine SLMs.
4. **Decontextualised (`exp4_decontextualised`):** stripped the financial wording and used neutral labels (`STRONG_UP`, `WEAK_UP`, `NEUTRAL`, `WEAK_DOWN`, `STRONG_DOWN`). Sell avoidance weakened, and two SLMs got a single working run (`gemma4:e4b` 1/5 at 1x; `llama3.1:8b` 1/5 across all gates), though most runs still stalled.

Per-run outputs are in [`phase3/live/`](phase3/live/), and the liveness-gate table is in [`phase3/live/liveness_gate_sensitivity.md`](phase3/live/liveness_gate_sensitivity.md).

### 2. Offline classifier evaluation

To separate classification errors from order-book feedback, I tested the same ten models on a fixed 500-state balanced panel (100 states per action) across all four prompts plus two offline-only crossovers: financial context with neutral labels (`FN`), and abstract context with financial labels (`AF`).

- **Gemini:** 81.0%–99.8% accuracy across the six variants (confirming the task is well-posed).
- **Local SLMs (9-model mean):** 27.6%–31.9% accuracy (random is 20%).
  - Financial wording + financial labels (`E2`) pushed models into a `LIMIT_BUY` sink.
  - Abstract context (`AF`, `E4`) broke the buy bias, but caused models to default to `ABSTAIN` roughly 59% of the time.
  - Financial context + neutral labels (`FN`) scored highest for local SLMs overall (31.9% average accuracy) and gave the best balance of sell and market-order recall.

Chart: [`phase3/offline_eval/accuracy_line_chart.png`](phase3/offline_eval/accuracy_line_chart.png).

### 3. LoRA fine-tuning pilot

Prompting alone wasn't enough, so I fine-tuned two failing Experiment 1 models (`llama3.2:3b` and `qwen3:8b`) with 4-bit LoRA (Unsloth) for 1 epoch on 10,000 rule-based Experiment 1 examples, then re-tested them on the 500-state panel and in the live market (5 runs each):

| Model (Experiment 1) | Offline accuracy (500 states) | Live runs passing 1x gate | Live active orders / run (mean) |
| --- | ---: | ---: | ---: |
| Rule-based (`abm-only`) | N/A | 5/5 | 14,233 |
| `llama3.2:3b` (base) | 30.2% | 0/5 | 577 |
| `llama3.2:3b` (LoRA) | **98.4%** | **5/5** (4/5 at 4x) | 14,241 |
| `qwen3:8b` (base) | 28.0% | 0/5 | 93 |
| `qwen3:8b` (LoRA) | **100.0%** | **4/5** (3/5 at 4x) | 11,706 |

Charts: [`phase3/lora/figures/lora_recovery.png`](phase3/lora/figures/lora_recovery.png) and [`phase3/lora/figures/lora_decision_mix.png`](phase3/lora/figures/lora_decision_mix.png). Full table: [`phase3/lora/metrics.md`](phase3/lora/metrics.md).

## Caveats

- **Phase 3 isn't seed-replayable.** LLM outputs vary between calls and feed back through the order book, and results also depend on the model version and hardware. Live runs are read as 5-run statistics, and the saved files under `results/phase3/` are the record.
- **Empty-book handling between live runs.** During Experiments 1–4, an LLM agent abstained whenever one side of the book was empty. Before the LoRA live runs, this was updated to fall back to the last trade price (`resolve_best_quotes`), matching the rule-based agent, so base-vs-LoRA live comparisons reflect both fine-tuning and that change.
- **Offline vs live prompt formatting.** The classifier datasets store values to 4 decimal places (`$21.6600`), so all offline prompts and the LoRA training data use 4dp. Live runs send 2dp prices (`$21.66`) with a trailing newline. The numbers and rules are identical; only the formatting differs. I left the code matching what the saved runs used rather than quietly changing it.
