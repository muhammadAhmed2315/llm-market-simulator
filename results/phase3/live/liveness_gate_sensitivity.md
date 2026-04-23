# Liveness Gate Sensitivity

The sensitivity gates apply one mechanical tightening multiplier to the four live-market liveness criteria. Active-order, market-order-share, and changed-tick requirements are multiplied by the gate factor; the maximum flat-stretch allowance is divided by the same factor and rounded to whole ticks.

| Gate | Active orders | Market-order share | Changed ticks | Max flat stretch |
| --- | ---: | ---: | ---: | ---: |
| 1x | >= 1,000 | >= 2% | >= 10% | <= 250 ticks |
| 1.5x | >= 1,500 | >= 3% | >= 15% | <= 167 ticks |
| 2x | >= 2,000 | >= 4% | >= 20% | <= 125 ticks |
| 3x | >= 3,000 | >= 6% | >= 30% | <= 83 ticks |
| 4x | >= 4,000 | >= 8% | >= 40% | <= 63 ticks |

## Full Sensitivity Matrix

| Experiment | Model | 1x | 1.5x | 2x | 3x | 4x |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Experiment 1 | `abm-only` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Experiment 1 | `gemini-3.1-flash-lite-preview` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Experiment 1 | `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `gemma4:e4b` | 5/5 | 5/5 | 5/5 | 1/5 | 0/5 |
| Experiment 1 | `phi4-mini:3.8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `llama3.2:3b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `llama3.1:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `qwen2.5:7b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `qwen3:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `qwen3.5:4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 1 | `qwen3.5:9b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `gemini-3.1-flash-lite-preview` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Experiment 2 | `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `gemma4:e4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `phi4-mini:3.8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `llama3.2:3b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `llama3.1:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `qwen2.5:7b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `qwen3:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `qwen3.5:4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 2 | `qwen3.5:9b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `gemini-3.1-flash-lite-preview` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Experiment 3 | `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `gemma4:e4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `phi4-mini:3.8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `llama3.2:3b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `llama3.1:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `qwen2.5:7b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `qwen3:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `qwen3.5:4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 3 | `qwen3.5:9b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `gemini-3.1-flash-lite-preview` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Experiment 4 | `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `gemma4:e4b` | 1/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `phi4-mini:3.8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `llama3.2:3b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `llama3.1:8b` | 1/5 | 1/5 | 1/5 | 1/5 | 1/5 |
| Experiment 4 | `qwen2.5:7b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `qwen3:8b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `qwen3.5:4b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Experiment 4 | `qwen3.5:9b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
