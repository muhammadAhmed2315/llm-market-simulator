# LoRA Offline Evaluation Summary

- Rows: 500
- Valid responses: 500/500 (100.0%)
- Correct responses: 500/500 (100.0%)
- Runtime: 31.88s

## Per-Class Recall

| Correct action | Correct | Total | Recall |
| --- | ---: | ---: | ---: |
| `MARKET_BUY` | 100 | 100 | 100.0% |
| `MARKET_SELL` | 100 | 100 | 100.0% |
| `LIMIT_BUY` | 100 | 100 | 100.0% |
| `LIMIT_SELL` | 100 | 100 | 100.0% |
| `ABSTAIN` | 100 | 100 | 100.0% |

## Predicted Distribution

| Predicted action | Count | Share |
| --- | ---: | ---: |
| `MARKET_BUY` | 100 | 20.0% |
| `MARKET_SELL` | 100 | 20.0% |
| `LIMIT_BUY` | 100 | 20.0% |
| `LIMIT_SELL` | 100 | 20.0% |
| `ABSTAIN` | 100 | 20.0% |

## Confusion Matrix

| Correct \ Predicted | MARKET_BUY | MARKET_SELL | LIMIT_BUY | LIMIT_SELL | ABSTAIN | INVALID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MARKET_BUY` | 100 | 0 | 0 | 0 | 0 | 0 |
| `MARKET_SELL` | 0 | 100 | 0 | 0 | 0 | 0 |
| `LIMIT_BUY` | 0 | 0 | 100 | 0 | 0 | 0 |
| `LIMIT_SELL` | 0 | 0 | 0 | 100 | 0 | 0 |
| `ABSTAIN` | 0 | 0 | 0 | 0 | 100 | 0 |
