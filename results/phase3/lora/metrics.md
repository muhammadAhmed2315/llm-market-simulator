# LoRA Pilot Live Metrics

This report compares the two LoRA-remediated Experiment 1 models with their original live-market behaviour and the `abm-only` smoke-test control.

## Live Smoke-Test Summary

| Configuration | Active orders/run | Sell share | Market-order share | Changed ticks | Max flat stretch | 1x | 2x | 3x | 4x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abm-only, Experiment 1 | 14,233.0 | 51.0% | 11.9% | 80.8% | 5.6 | 5/5 | 5/5 | 5/5 | 5/5 |
| llama3.2:3b, Experiment 1 | 577.2 | 0.0% | 1.0% | 0.4% | 940.2 | 0/5 | 0/5 | 0/5 | 0/5 |
| LoRA llama3.2:3b, Experiment 1 | 14,241.4 | 50.8% | 10.6% | 78.8% | 8.0 | 5/5 | 5/5 | 5/5 | 4/5 |
| qwen3:8b, Experiment 1 | 93.4 | 0.0% | 35.1% | 0.5% | 995.0 | 0/5 | 0/5 | 0/5 | 0/5 |
| LoRA qwen3:8b, Experiment 1 | 11,706.0 | 50.4% | 10.7% | 64.8% | 180.4 | 4/5 | 3/5 | 3/5 | 3/5 |

## Per-Run LoRA Metrics

| Configuration | Run | Active orders | Sell share | Market-order share | Changed ticks | Max flat stretch | 1x | 2x | 3x | 4x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA llama3.2:3b, Experiment 1 | 0 | 14,121 | 55.5% | 10.6% | 81.5% | 8 | yes | yes | yes | yes |
| LoRA llama3.2:3b, Experiment 1 | 1 | 14,421 | 44.7% | 12.4% | 79.9% | 5 | yes | yes | yes | yes |
| LoRA llama3.2:3b, Experiment 1 | 2 | 13,947 | 50.5% | 13.8% | 86.9% | 5 | yes | yes | yes | yes |
| LoRA llama3.2:3b, Experiment 1 | 3 | 14,348 | 49.3% | 8.6% | 73.6% | 14 | yes | yes | yes | yes |
| LoRA llama3.2:3b, Experiment 1 | 4 | 14,370 | 54.1% | 7.9% | 72.0% | 8 | yes | yes | yes | no |
| LoRA qwen3:8b, Experiment 1 | 0 | 14,360 | 51.7% | 9.8% | 75.6% | 9 | yes | yes | yes | yes |
| LoRA qwen3:8b, Experiment 1 | 1 | 3,629 | 47.6% | 13.9% | 22.3% | 734 | no | no | no | no |
| LoRA qwen3:8b, Experiment 1 | 2 | 14,209 | 49.3% | 13.5% | 85.1% | 5 | yes | yes | yes | yes |
| LoRA qwen3:8b, Experiment 1 | 3 | 14,423 | 50.5% | 8.8% | 76.2% | 10 | yes | yes | yes | yes |
| LoRA qwen3:8b, Experiment 1 | 4 | 11,909 | 50.7% | 9.7% | 64.7% | 144 | yes | no | no | no |

## LoRA Aggregate Decision Counts

| Configuration | MARKET_BUY | LIMIT_BUY | MARKET_SELL | LIMIT_SELL | ABSTAIN | Active orders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA llama3.2:3b, Experiment 1 | 4,067 | 30,963 | 3,509 | 32,668 | 3,968 | 71,207 |
| LoRA qwen3:8b, Experiment 1 | 3,351 | 25,705 | 2,909 | 26,565 | 16,415 | 58,530 |

## Mean +/- SD for LoRA Runs

| Configuration | Active orders | Sell share | Market-order share | Changed ticks | Max flat stretch |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA llama3.2:3b, Experiment 1 | 14241.40 +/- 200.83 | 50.82 +/- 4.29% | 10.66 +/- 2.46% | 78.76 +/- 6.08% | 8.00 +/- 3.67 ticks |
| LoRA qwen3:8b, Experiment 1 | 11706.00 +/- 4636.00 | 49.95 +/- 1.58% | 11.14 +/- 2.36% | 64.76 +/- 24.81% | 180.40 +/- 315.03 ticks |
