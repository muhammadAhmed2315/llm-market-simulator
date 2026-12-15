# Small Language Models in Agent-Based Financial Markets: Baseline Replication and Hybrid Feasibility Study

BSc final-year project, University of Southampton (2026).

An order-book market simulator that replicates the agent-based model in Mota Navarro & Larralde (2017), *A detailed heterogeneous agent model for a single asset financial market with trading via an order book* (PLoS ONE). I then used it to test whether small language models (SLMs) running locally can take over the order decisions of the model's rule-based fundamental traders.

The Python simulator was written independently from the paper. Where implementation details weren't specified in the paper, I contacted the authors and used their C# implementation as a reference to verify those details.

The short answer: out of the box, mostly not. After LoRA fine-tuning, yes. The approach and results are written up in [`results/README.md`](results/README.md). This page covers the code.

## How it works

![Architecture](docs/architecture.drawio.svg)

Each tick, every agent decides from the same snapshot of the market, the orders are shuffled, and then they're matched one at a time against the book. The main pieces:

- **Order book** (`market_engine/api/order_book.py`): price-time priority matching. Each side is a `SortedDict` of price levels, each level is a custom doubly linked list FIFO queue (`TimePriorityQueue`), and a map from order ID to queue node makes cancels O(1). If an order would trade with the same agent's resting order, the new order is cancelled.
- **Event bus and `MarketData`**: the order book publishes trades and best bid/ask changes on a small synchronous event bus. `MarketData` subscribes and keeps the view of the market that agents read. Agents never get a reference to the book itself: they only return an order from `decide()`, and the simulation loop submits it to the book.
- **`Money`** (`utils/models/money.py`): an immutable `Decimal` wrapper rounded to 2dp, so prices never pick up floating-point error.
- **LLM clients** (`llms/`): every backend implements `BaseLLMClient.generate(prompt, schema)`, which returns a validated Pydantic object or `False`. The agent doesn't know which backend it's talking to, and `app.py` picks one by name. Replies are constrained to a JSON schema and then validated with Pydantic.
- **Prompts** (`simulation/agents/llm_prompts.py`): each prompt variant is defined once and used by both the live simulation and the offline evaluation, so they always send the same prompt.
- **Concurrency**: LLM agents spend most of their time waiting on the model, so their `decide()` calls run in a thread pool. Rule-based runs stay single-threaded, because thread scheduling would change the order of the random draws and break seeded reproducibility. The Unsloth client loads its model once per process and batches requests from all the agent threads into GPU calls.

### Error handling

- Malformed or invalid LLM replies are retried (Ollama 3 times, Gemini 5 times with exponential backoff and jitter). A call that still has no usable answer counts as `Abstain` and is also logged to `<i>_llm_failures.csv` so failures can be told apart from deliberate abstentions.
- Ollama connection errors and timeouts aren't retried as bad replies: they crash the run instead, so a dead server can't pass for a model that keeps abstaining. Both clients have request timeouts, so a stuck call can't hang a run.
- `app.py` restarts a crashed run up to three times in total, then moves on. Finished runs are skipped, so an interrupted batch picks up where it left off.
- Config mistakes fail before anything runs: a batch with LLM agents must name a valid `prompt_variant`, and the Gemini client refuses to start without `GOOGLE_CLOUD_PROJECT`.

### Testing

151 pytest tests. They cover order book matching and cancellation, `MarketData`, `Money`, both LLM clients (with the backends mocked), the LLM agent, thread-pool behaviour, batch validation in `app.py`, and the overwrite guards. `tests/simulation/test_reproducibility.py` checks that two seeded rule-based runs produce identical output.

## Layout

```
app.py                Runs simulation batches (configured via BATCHES)
config.py             Simulation constants
market_engine/        Order book and the read-only MarketData API agents use
simulation/           Simulation loop, statistics, news events
  agents/             Fundamental, technical and LLM agents; llm_prompts.py holds the prompt variants
llms/                 LLM clients: Ollama, Gemini (Vertex AI), Unsloth LoRA
utils/                Money, orders, trades, event bus
offline_evaluation/   Classifier dataset builder and offline evaluation
lora/                 LoRA training and adapter evaluation (adapters/ is gitignored)
analysis_scripts/     Turn saved results into figures and reports
classifier_datasets/  500-state test panel and LoRA training data
results/              Saved runs, figures and the write-up
tests/                pytest suite
```

## Setup

Python 3.13.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Direct dependencies are pinned to the versions the results were produced with. The default run needs nothing else. LLM runs need one of:

- **Ollama** running locally, with the model pulled (e.g. `ollama pull qwen3:8b`).
- **Gemini** through Vertex AI: copy `.env.example` to `.env` and set `GOOGLE_CLOUD_PROJECT` (optionally `GOOGLE_CLOUD_LOCATION`, default `us-central1`). The variables can also be set in the environment.
- **LoRA adapters:** a CUDA GPU and [Unsloth](https://github.com/unslothai/unsloth), which is not in `requirements.txt`.

## Running

```
.venv/bin/python app.py         # quick rule-based run -> results/scratch/quick_run/
.venv/bin/python -m pytest      # tests
```

Runs are configured in the `BATCHES` list in `app.py` (run `python app.py --help` for quick-run CLI flags). Each batch saves its settings as `config.json` next to its results, so any saved experiment can be re-run by copying its `config.json` back into `BATCHES`. The default quick run clears and overwrites `results/scratch/quick_run/` on each run; other configs skip finished runs so interrupted batches can resume.

### Output files

Each quick run writes the following into `results/scratch/quick_run/` (indexed by run number `<i>`, starting at `0`):

- `<i>.csv`: closing price at each tick for run `i`.
- `<i>_trading_volume.csv`: total shares traded on each tick for run `i`.
- `<i>_technical_agent_activity.csv`: number of technical agents that submitted an order on each tick.
- `<i>_mao_buy_signals.csv` / `<i>_mao_sell_signals.csv`: ticks where moving-average crossover buy/sell signals fired.
- `<i>_decisions.md`: per-run table of agent decisions by type (market/limit buy/sell, abstain).
- `decisions_aggregated.md`: agent decision counts summed across all runs in the batch.
- `config.json`: exact batch settings used to produce the folder.
- `price.png`: chart of closing price per tick across all runs.
- `returns.png`: histogram of tick-to-tick log returns (pooled) with a fitted normal curve.
- `<i>_price_with_mao_signals.png`: per-run 50-tick rolling-average closing price with MAO buy/sell signal markers overlaid.

(LLM runs also write `<i>_llm_failures.csv` with per-tick counts of calls that returned no usable answer.)

For LLM runs, set `n_llm_fundamental`, `llm_client_type`, `llm_model` and `prompt_variant`. There's deliberately no default prompt variant:

| `prompt_variant` | Used by |
| --- | --- |
| `exp1_financial_formula` | Live Experiment 1 and the LoRA pilot (training data, offline and live) |
| `exp2_precomputed_thresholds` | Live Experiment 2 (thresholds computed in code) |
| `exp3_structured_few_shot` | Live Experiment 3 (structured prompt with worked examples) |
| `exp4_decontextualised` | Live Experiment 4 (abstract labels, no financial vocabulary) |
| `financial_context_neutral_labels`, `abstract_context_financial_labels` | Offline evaluation only: separate the effect of the context from that of the labels |

Other entry points:

| Script | What it does |
| --- | --- |
| `offline_evaluation/run_offline_eval.py` | Offline classifier evaluation (configured via its `BATCHES`) |
| `offline_evaluation/build_offline_classifier_dataset.py` | Builds a classifier dataset from a rule-based run |
| `lora/build_lora_sft_dataset.py`, `lora/train_lora_unsloth.py`, `lora/evaluate_lora_adapter.py` | Build the training data, train an adapter, and evaluate it on the 500-state panel (GPU). The commands I used are in [`results/phase3/lora/training/README.md`](results/phase3/lora/training/README.md) |
| `analysis_scripts/phase2_figures.py` | Regenerates every Phase 2 figure |

The rest of `analysis_scripts/` is one script per figure or report.

## Reproducibility

Rule-based runs are deterministic for a given seed. The saved runs predate this (their agents decided in worker threads), so re-running a saved config gives a statistically equivalent run rather than the same file. The figures are drawn from the saved data, so they regenerate exactly. Runs with LLM agents can't be replayed from a seed at all; see [`results/README.md`](results/README.md) for what that means for the results.

The repository is about 1.1 GB, almost all of it the raw Phase 2 runs behind Figure 21 (`results/phase2/data/figure_21/`). I committed them so every figure can be traced back to its data.
