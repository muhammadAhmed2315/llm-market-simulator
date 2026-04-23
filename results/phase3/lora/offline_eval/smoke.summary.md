# LoRA Offline Evaluation Summary

- Rows: 20
- Valid responses: 20/20 (100.0%)
- Correct responses: 20/20 (100.0%)
- Runtime: 3.28s

## Per-Class Recall

| Correct action | Correct | Total | Recall |
| --- | ---: | ---: | ---: |
| `MARKET_BUY` | 2 | 2 | 100.0% |
| `MARKET_SELL` | 6 | 6 | 100.0% |
| `LIMIT_BUY` | 2 | 2 | 100.0% |
| `LIMIT_SELL` | 4 | 4 | 100.0% |
| `ABSTAIN` | 6 | 6 | 100.0% |

## Predicted Distribution

| Predicted action | Count | Share |
| --- | ---: | ---: |
| `MARKET_BUY` | 2 | 10.0% |
| `MARKET_SELL` | 6 | 30.0% |
| `LIMIT_BUY` | 2 | 10.0% |
| `LIMIT_SELL` | 4 | 20.0% |
| `ABSTAIN` | 6 | 30.0% |

## Confusion Matrix

| Correct \ Predicted | MARKET_BUY | MARKET_SELL | LIMIT_BUY | LIMIT_SELL | ABSTAIN | INVALID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MARKET_BUY` | 2 | 0 | 0 | 0 | 0 | 0 |
| `MARKET_SELL` | 0 | 6 | 0 | 0 | 0 | 0 |
| `LIMIT_BUY` | 0 | 0 | 2 | 0 | 0 | 0 |
| `LIMIT_SELL` | 0 | 0 | 0 | 4 | 0 | 0 |
| `ABSTAIN` | 0 | 0 | 0 | 0 | 6 | 0 |
