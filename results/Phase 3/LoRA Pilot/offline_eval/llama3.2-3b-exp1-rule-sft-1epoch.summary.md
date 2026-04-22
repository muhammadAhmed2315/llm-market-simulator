# LoRA Offline Evaluation Summary

- Rows: 500
- Valid responses: 500/500 (100.0%)
- Correct responses: 492/500 (98.4%)
- Runtime: 24.97s

## Per-Class Recall

| Correct action | Correct | Total | Recall |
| --- | ---: | ---: | ---: |
| `MARKET_BUY` | 99 | 100 | 99.0% |
| `MARKET_SELL` | 93 | 100 | 93.0% |
| `LIMIT_BUY` | 100 | 100 | 100.0% |
| `LIMIT_SELL` | 100 | 100 | 100.0% |
| `ABSTAIN` | 100 | 100 | 100.0% |

## Predicted Distribution

| Predicted action | Count | Share |
| --- | ---: | ---: |
| `MARKET_BUY` | 99 | 19.8% |
| `MARKET_SELL` | 93 | 18.6% |
| `LIMIT_BUY` | 101 | 20.2% |
| `LIMIT_SELL` | 107 | 21.4% |
| `ABSTAIN` | 100 | 20.0% |

## Confusion Matrix

| Correct \ Predicted | MARKET_BUY | MARKET_SELL | LIMIT_BUY | LIMIT_SELL | ABSTAIN | INVALID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MARKET_BUY` | 99 | 0 | 1 | 0 | 0 | 0 |
| `MARKET_SELL` | 0 | 93 | 0 | 7 | 0 | 0 |
| `LIMIT_BUY` | 0 | 0 | 100 | 0 | 0 | 0 |
| `LIMIT_SELL` | 0 | 0 | 0 | 100 | 0 | 0 |
| `ABSTAIN` | 0 | 0 | 0 | 0 | 100 | 0 |
