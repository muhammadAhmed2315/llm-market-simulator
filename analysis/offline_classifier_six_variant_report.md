# Offline Classifier Six-Variant Report

## Executive Summary

- The six-variant offline panel extends the four live experiments (E1 formula, E2 thresholds, E3 few-shot, E4 abstract/neutral) with two offline-only controls that complete a 2x2 factorial design on the threshold-style prompt variants:
  - **FN (Financial Context + Neutral Labels)**: E2's financial trading framing with E4's neutral labels (`STRONG_UP / WEAK_UP / NEUTRAL / WEAK_DOWN / STRONG_DOWN`).
  - **AF (Abstract Context + Financial Labels)**: E4's abstract numerical framing with E2's financial action labels (`MARKET_BUY / LIMIT_BUY / ABSTAIN / LIMIT_SELL / MARKET_SELL`).
- The 2x2 design isolates whether E4's accuracy gain over E2 comes from removing financial context, replacing financial labels with neutral ones, or an interaction of the two.
- FN achieves the highest local-SLM average accuracy at `31.9%`, followed by AF at `31.1%`, E4 at `30.3%`, E2 at `28.9%`, E1 at `27.7%`, and E3 at `27.6%`.
- FN is the only variant with simultaneously high sell recall (`17.1%`) and market-order recall (`37.1%`). AF and E4 both collapse into abstain overuse (`59.2%` and `59.4%` abstain prediction rate respectively).
- The 2x2 factorial shows a strong interaction: label change helps substantially under financial context (E2->FN: `+3.0pp` accuracy, `+12.8pp` sell recall, `+20.3pp` market recall) but has almost no effect under abstract context (AF->E4: `-0.8pp` accuracy, `+3.8pp` sell recall, `+2.6pp` market recall). Conversely, context change helps substantially with financial labels (E2->AF: `+2.2pp` accuracy) but hurts with neutral labels (FN->E4: `-1.6pp` accuracy, `-3.7pp` sell recall, `-21.0pp` market recall).
- Context and labels are not independent factors; they interact. Abstract context is the primary driver of abstain overuse. Financial labels are the primary driver of the buy-side/sell-avoidance failure, but only when combined with financial context. Under abstract context, the label type barely matters because the models default to abstain regardless.
- Gemini achieves near-perfect accuracy across all variants (81.0%--99.8%), confirming the task is well-posed. Its best variant is AF (99.8%), followed by E4 (98.2%), FN (94.2%), E2 (91.8%).

## 1. Data Integrity

The fixed dataset at `results/Phase 3/Offline Classifier Evaluation/dataset/500.csv` has 500 rows, 100 per correct action:

| Correct action | Rows |
|---|---:|
| `MARKET_BUY` | 100 |
| `LIMIT_BUY` | 100 |
| `ABSTAIN` | 100 |
| `LIMIT_SELL` | 100 |
| `MARKET_SELL` | 100 |

All six variant folders are present (`Experiment 1`, `Experiment 2`, `Experiment 3`, `Experiment 4`, `Financial Context Neutral Labels`, `Abstract Context Financial Labels`) and every expected model file exists, giving 60 response CSVs total (6 variants x 10 models). Every CSV has exactly 500 rows with `row_id` covering `0..499` exactly once. The state columns (`current_estimate`, `best_ask`, `best_bid`, `x_market`, `market_buy_threshold`, `market_sell_threshold`) and `correct_action` align with `dataset/500.csv` for every (variant, model, row_id) triple, with zero numerical mismatches above `1e-4`.

`is_valid` and `predicted_action` are present and usable in every row. The only invalid response across the entire panel:

| Variant | Model | Invalid count | Invalid rate |
|---|---|---:|---:|
| E4 | `gemini-3.1-flash-lite-preview` | 1 | 0.2% |

All other 59,999 responses are valid. Valid rate is `100.0%` for every (model, variant) cell except E4/Gemini at `99.8%`. The six-variant panel is complete and usable without exclusions.

## 2. Core Metrics

All entries are percentages, rounded to one decimal place. Recalls and prediction rates use `predicted_action` (which maps neutral labels back to market actions in E4 and FN via the `ABSTRACT_ACTION_MAP`). The dataset is balanced (100 rows per correct action), so all means are unweighted.

### 2.1 Accuracy

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 81.0 | 91.8 | 87.0 | 94.2 | 99.8 | 98.2 |
| `gemma4:e2b` | 20.2 | 30.2 | 23.8 | 20.0 | 28.0 | 20.2 |
| `gemma4:e4b` | 46.0 | 45.4 | 37.2 | 51.0 | 56.8 | 50.4 |
| `llama3.1:8b` | 22.6 | 24.8 | 27.6 | 33.0 | 24.8 | 26.8 |
| `llama3.2:3b` | 30.2 | 28.2 | 23.4 | 25.4 | 23.4 | 24.8 |
| `phi4-mini` | 27.8 | 20.6 | 30.8 | 25.4 | 39.2 | 31.0 |
| `qwen2.5:7b` | 24.8 | 23.2 | 22.4 | 45.2 | 30.0 | 35.2 |
| `qwen3:8b` | 28.0 | 32.4 | 32.2 | 23.6 | 20.0 | 22.6 |
| `qwen3.5:4b` | 24.8 | 22.6 | 22.0 | 30.4 | 23.6 | 24.0 |
| `qwen3.5:9b` | 25.2 | 33.0 | 28.6 | 33.0 | 34.4 | 37.8 |
| **Local SLM avg** | **27.7** | **28.9** | **27.6** | **31.9** | **31.1** | **30.3** |

### 2.2 Valid Rate

100.0% for all 60 cells except E4/Gemini at 99.8%. Not tabled separately.

### 2.3 Buy Recall (fraction of buy-correct rows predicted as any buy)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 100.0 | 100.0 | 99.5 | 100.0 | 100.0 | 100.0 |
| `gemma4:e2b` | 2.0 | 96.0 | 100.0 | 0.5 | 44.5 | 2.0 |
| `gemma4:e4b` | 99.5 | 100.0 | 79.5 | 74.0 | 100.0 | 100.0 |
| `llama3.1:8b` | 96.0 | 98.5 | 100.0 | 84.0 | 75.5 | 54.0 |
| `llama3.2:3b` | 90.5 | 97.5 | 60.0 | 59.0 | 51.0 | 26.5 |
| `phi4-mini` | 100.0 | 100.0 | 100.0 | 100.0 | 87.5 | 100.0 |
| `qwen2.5:7b` | 100.0 | 100.0 | 100.0 | 90.0 | 75.5 | 92.0 |
| `qwen3:8b` | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 7.0 |
| `qwen3.5:4b` | 48.5 | 36.0 | 13.5 | 41.5 | 11.5 | 12.5 |
| `qwen3.5:9b` | 89.0 | 100.0 | 85.5 | 61.5 | 59.5 | 60.0 |
| **Local SLM avg** | **80.6** | **92.0** | **82.1** | **67.8** | **56.1** | **50.4** |

### 2.4 Sell Recall (fraction of sell-correct rows predicted as any sell)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 96.0 | 85.5 | 77.5 | 100.0 | 100.0 | 100.0 |
| `gemma4:e2b` | 0.0 | 4.5 | 12.5 | 0.0 | 0.0 | 0.0 |
| `gemma4:e4b` | 19.0 | 0.0 | 0.0 | 51.0 | 0.0 | 13.0 |
| `llama3.1:8b` | 24.5 | 14.0 | 12.0 | 8.0 | 24.0 | 4.5 |
| `llama3.2:3b` | 0.0 | 0.0 | 0.0 | 11.0 | 50.0 | 20.5 |
| `phi4-mini` | 31.5 | 5.0 | 0.0 | 9.5 | 8.5 | 44.0 |
| `qwen2.5:7b` | 14.5 | 15.0 | 0.5 | 61.5 | 3.0 | 39.0 |
| `qwen3:8b` | 0.0 | 0.0 | 0.0 | 8.5 | 0.0 | 0.0 |
| `qwen3.5:4b` | 0.0 | 0.0 | 3.0 | 0.0 | 0.0 | 0.0 |
| `qwen3.5:9b` | 0.0 | 0.0 | 0.0 | 4.5 | 1.0 | 0.0 |
| **Local SLM avg** | **9.9** | **4.3** | **3.1** | **17.1** | **9.6** | **13.4** |

### 2.5 Market-Order Recall (fraction of market-correct rows predicted as any market order)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 64.5 | 94.5 | 90.5 | 86.5 | 100.0 | 96.0 |
| `gemma4:e2b` | 0.0 | 0.0 | 0.0 | 0.0 | 13.0 | 0.5 |
| `gemma4:e4b` | 31.0 | 50.0 | 14.5 | 44.0 | 48.5 | 50.0 |
| `llama3.1:8b` | 12.0 | 20.5 | 41.0 | 40.0 | 22.0 | 8.5 |
| `llama3.2:3b` | 0.0 | 0.0 | 0.0 | 15.5 | 2.0 | 18.0 |
| `phi4-mini` | 16.0 | 0.0 | 40.0 | 12.5 | 11.0 | 0.0 |
| `qwen2.5:7b` | 9.0 | 0.0 | 6.0 | 70.0 | 0.0 | 4.0 |
| `qwen3:8b` | 50.0 | 55.5 | 52.5 | 100.0 | 0.0 | 20.0 |
| `qwen3.5:4b` | 8.0 | 0.5 | 7.5 | 29.5 | 8.0 | 11.5 |
| `qwen3.5:9b` | 18.5 | 24.5 | 27.5 | 22.0 | 17.0 | 32.0 |
| **Local SLM avg** | **16.1** | **16.8** | **21.0** | **37.1** | **13.5** | **16.1** |

### 2.6 Limit-Order Recall

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 92.0 | 85.0 | 77.0 | 100.0 | 99.5 | 100.0 |
| `gemma4:e2b` | 2.0 | 80.5 | 97.0 | 1.0 | 7.0 | 0.0 |
| `gemma4:e4b` | 71.5 | 83.5 | 30.5 | 48.0 | 47.5 | 47.0 |
| `llama3.1:8b` | 82.0 | 90.0 | 71.5 | 57.0 | 60.5 | 39.5 |
| `llama3.2:3b` | 66.5 | 81.5 | 42.0 | 35.5 | 86.5 | 30.0 |
| `phi4-mini` | 90.5 | 100.0 | 92.0 | 100.0 | 63.5 | 97.5 |
| `qwen2.5:7b` | 72.5 | 99.0 | 97.5 | 56.0 | 37.0 | 82.5 |
| `qwen3:8b` | 69.0 | 79.5 | 65.0 | 1.0 | 0.0 | 0.0 |
| `qwen3.5:4b` | 30.0 | 24.0 | 7.5 | 8.0 | 2.0 | 0.5 |
| `qwen3.5:9b` | 61.0 | 78.5 | 66.0 | 33.5 | 24.0 | 16.5 |
| **Local SLM avg** | **60.6** | **79.6** | **63.2** | **37.8** | **36.4** | **34.8** |

### 2.7 Abstain Recall

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 92.0 | 100.0 | 100.0 | 98.0 | 100.0 | 99.0 |
| `gemma4:e2b` | 98.0 | 53.0 | 18.0 | 100.0 | 100.0 | 100.0 |
| `gemma4:e4b` | 68.0 | 51.0 | 100.0 | 89.0 | 100.0 | 100.0 |
| `llama3.1:8b` | 0.0 | 2.0 | 0.0 | 46.0 | 27.0 | 75.0 |
| `llama3.2:3b` | 59.0 | 42.0 | 66.0 | 60.0 | 24.0 | 73.0 |
| `phi4-mini` | 0.0 | 0.0 | 0.0 | 1.0 | 93.0 | 22.0 |
| `qwen2.5:7b` | 6.0 | 5.0 | 1.0 | 14.0 | 93.0 | 55.0 |
| `qwen3:8b` | 10.0 | 5.0 | 3.0 | 4.0 | 100.0 | 100.0 |
| `qwen3.5:4b` | 70.0 | 78.0 | 92.0 | 95.0 | 99.0 | 100.0 |
| `qwen3.5:9b` | 37.0 | 37.0 | 36.0 | 83.0 | 100.0 | 100.0 |
| **Local SLM avg** | **38.7** | **30.3** | **35.1** | **54.7** | **81.8** | **80.6** |

### 2.8 Prediction Rates

#### Buy Prediction Rate (fraction of all 500 rows predicted as MARKET_BUY or LIMIT_BUY)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 40.0 | 40.0 | 39.8 | 40.0 | 40.0 | 40.0 |
| `gemma4:e2b` | 1.6 | 71.6 | 89.6 | 0.6 | 17.8 | 0.8 |
| `gemma4:e4b` | 64.4 | 82.4 | 36.0 | 39.0 | 42.8 | 57.0 |
| `llama3.1:8b` | 87.0 | 93.4 | 94.2 | 73.8 | 65.2 | 41.6 |
| `llama3.2:3b` | 58.4 | 72.4 | 43.8 | 42.2 | 42.4 | 23.8 |
| `phi4-mini` | 84.8 | 98.0 | 100.0 | 96.0 | 53.4 | 76.0 |
| `qwen2.5:7b` | 77.0 | 90.8 | 99.0 | 61.4 | 44.2 | 65.4 |
| `qwen3:8b` | 95.2 | 98.8 | 85.8 | 94.8 | 0.0 | 2.8 |
| `qwen3.5:4b` | 34.6 | 25.4 | 9.4 | 24.0 | 5.0 | 6.6 |
| `qwen3.5:9b` | 75.4 | 83.2 | 78.4 | 38.6 | 27.6 | 26.6 |
| **Local SLM avg** | **64.3** | **79.6** | **70.7** | **52.3** | **33.2** | **33.4** |

#### Sell Prediction Rate

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 40.0 | 34.2 | 31.0 | 40.4 | 40.0 | 40.0 |
| `gemma4:e2b` | 0.0 | 2.6 | 5.0 | 0.0 | 0.2 | 0.0 |
| `gemma4:e4b` | 7.6 | 0.0 | 0.0 | 20.4 | 0.0 | 5.2 |
| `llama3.1:8b` | 13.0 | 6.2 | 5.8 | 4.8 | 17.8 | 2.4 |
| `llama3.2:3b` | 0.0 | 0.0 | 0.0 | 8.0 | 45.4 | 15.6 |
| `phi4-mini` | 15.2 | 2.0 | 0.0 | 3.8 | 3.6 | 17.6 |
| `qwen2.5:7b` | 7.6 | 6.2 | 0.2 | 35.6 | 1.2 | 15.6 |
| `qwen3:8b` | 0.0 | 0.0 | 0.0 | 4.4 | 0.0 | 8.4 |
| `qwen3.5:4b` | 0.0 | 0.2 | 3.6 | 0.0 | 0.0 | 0.0 |
| `qwen3.5:9b` | 0.0 | 0.0 | 0.0 | 2.0 | 0.4 | 0.0 |
| **Local SLM avg** | **4.8** | **1.9** | **1.6** | **8.8** | **7.6** | **7.2** |

#### Market Prediction Rate (MARKET_BUY + MARKET_SELL)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 27.4 | 38.0 | 36.2 | 34.6 | 40.2 | 38.4 |
| `gemma4:e2b` | 0.0 | 0.0 | 0.0 | 0.0 | 5.2 | 0.2 |
| `gemma4:e4b` | 16.6 | 24.4 | 6.2 | 19.2 | 21.8 | 31.4 |
| `llama3.1:8b` | 15.6 | 13.8 | 31.0 | 26.0 | 20.8 | 6.4 |
| `llama3.2:3b` | 0.2 | 0.0 | 0.0 | 16.0 | 2.0 | 14.6 |
| `phi4-mini` | 11.2 | 0.0 | 21.8 | 5.0 | 4.4 | 0.0 |
| `qwen2.5:7b` | 7.4 | 0.0 | 2.8 | 50.0 | 0.0 | 1.6 |
| `qwen3:8b` | 34.4 | 34.4 | 33.4 | 97.6 | 0.0 | 11.2 |
| `qwen3.5:4b` | 5.8 | 0.2 | 4.0 | 16.8 | 3.6 | 6.4 |
| `qwen3.5:9b` | 17.4 | 13.4 | 17.8 | 12.2 | 9.4 | 15.4 |
| **Local SLM avg** | **12.1** | **9.6** | **13.0** | **27.0** | **7.5** | **9.7** |

#### Limit Prediction Rate (LIMIT_BUY + LIMIT_SELL)

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 52.6 | 36.2 | 34.6 | 45.8 | 39.8 | 41.6 |
| `gemma4:e2b` | 1.6 | 74.2 | 94.6 | 0.6 | 12.8 | 0.6 |
| `gemma4:e4b` | 55.4 | 58.0 | 29.8 | 40.2 | 21.0 | 30.8 |
| `llama3.1:8b` | 84.4 | 85.8 | 69.0 | 52.6 | 62.2 | 37.6 |
| `llama3.2:3b` | 58.2 | 72.4 | 43.8 | 34.2 | 85.8 | 24.8 |
| `phi4-mini` | 88.8 | 100.0 | 78.2 | 94.8 | 52.6 | 93.6 |
| `qwen2.5:7b` | 77.2 | 97.0 | 96.4 | 47.0 | 45.4 | 79.4 |
| `qwen3:8b` | 60.8 | 64.4 | 52.4 | 1.6 | 0.0 | 0.0 |
| `qwen3.5:4b` | 28.8 | 25.4 | 9.0 | 7.2 | 1.4 | 0.2 |
| `qwen3.5:9b` | 58.0 | 69.8 | 60.6 | 28.4 | 18.6 | 11.2 |
| **Local SLM avg** | **57.0** | **71.9** | **59.3** | **34.1** | **33.3** | **30.9** |

#### Abstain Prediction Rate

| Model | E1 | E2 | E3 | FN | AF | E4 |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-flash-lite-preview` | 20.0 | 25.8 | 29.2 | 19.6 | 20.0 | 19.8 |
| `gemma4:e2b` | 98.4 | 25.8 | 5.4 | 99.4 | 82.0 | 99.2 |
| `gemma4:e4b` | 28.0 | 17.6 | 64.0 | 40.6 | 57.2 | 37.8 |
| `llama3.1:8b` | 0.0 | 0.4 | 0.0 | 21.4 | 17.0 | 56.0 |
| `llama3.2:3b` | 41.6 | 27.6 | 56.2 | 49.8 | 12.2 | 60.6 |
| `phi4-mini` | 0.0 | 0.0 | 0.0 | 0.2 | 43.0 | 6.4 |
| `qwen2.5:7b` | 15.4 | 3.0 | 0.8 | 3.0 | 54.6 | 19.0 |
| `qwen3:8b` | 4.8 | 1.2 | 14.2 | 0.8 | 100.0 | 88.8 |
| `qwen3.5:4b` | 65.4 | 74.4 | 87.0 | 76.0 | 95.0 | 93.4 |
| `qwen3.5:9b` | 24.6 | 16.8 | 21.6 | 59.4 | 72.0 | 73.4 |
| **Local SLM avg** | **30.9** | **18.5** | **27.7** | **39.0** | **59.2** | **59.4** |

## 3. Six-Variant Summary Table

| Variant | Description | Gemini acc. | Local avg acc. | Local sell recall | Local market recall | Local abstain pred. |
|---|---|---:|---:|---:|---:|---:|
| E1 | formula | 81.0% | 27.7% | 9.9% | 16.1% | 30.9% |
| E2 | thresholds | 91.8% | 28.9% | 4.3% | 16.8% | 18.5% |
| E3 | few-shot | 87.0% | 27.6% | 3.1% | 21.0% | 27.7% |
| FN | financial context + neutral labels | 94.2% | 31.9% | 17.1% | 37.1% | 39.0% |
| AF | abstract context + financial labels | 99.8% | 31.1% | 9.6% | 13.5% | 59.2% |
| E4 | abstract context + neutral labels | 98.2% | 30.3% | 13.4% | 16.1% | 59.4% |

Key observations:
- FN has the highest local accuracy and by far the highest sell recall and market-order recall among local SLMs.
- AF and E4 have nearly identical abstain prediction rates (~59%), both much higher than FN (39.0%) and E2 (18.5%), confirming that abstract context is the primary driver of abstain overuse.
- E2 has the worst sell recall (4.3%) and FN is best (17.1%), confirming that neutral labels mitigate the sell-avoidance failure under financial context.
- AF's sell recall (9.6%) is better than E2's (4.3%) but worse than FN's (17.1%) and E4's (13.4%), showing that abstract context alone does not fully fix sell avoidance when financial labels are retained.

## 4. 2x2 Factorial Interpretation

The four threshold-style variants form a balanced 2x2 design:

|  | Financial labels | Neutral labels |
|---|---|---|
| **Financial context** | E2 | FN |
| **Abstract context** | AF | E4 |

### 4.1 Marginal Effects

All deltas below are computed on local-SLM averages (9 models).

**Label effect (financial -> neutral labels), holding context fixed:**

| Metric | E2 -> FN (financial ctx) | AF -> E4 (abstract ctx) |
|---|---:|---:|
| Accuracy | +3.0pp | -0.8pp |
| Sell recall | +12.8pp | +3.8pp |
| Market-order recall | +20.3pp | +2.6pp |
| Buy pred. rate | -27.3pp | +0.2pp |
| Sell pred. rate | +6.9pp | -0.4pp |
| Market pred. rate | +17.4pp | +2.2pp |
| Limit pred. rate | -37.8pp | -2.4pp |
| Abstain pred. rate | +20.4pp | +0.2pp |

The label change has a large effect under financial context but almost no effect under abstract context. Under financial context, switching to neutral labels substantially reduces buy-side over-prediction, increases sell recall, increases market-order recall, and shifts prediction mass from limit orders toward abstain and market orders. Under abstract context, the same label swap produces near-zero changes on every metric.

**Context effect (financial -> abstract context), holding labels fixed:**

| Metric | E2 -> AF (financial labels) | FN -> E4 (neutral labels) |
|---|---:|---:|
| Accuracy | +2.2pp | -1.6pp |
| Sell recall | +5.3pp | -3.7pp |
| Market-order recall | -3.3pp | -21.0pp |
| Buy pred. rate | -46.4pp | -18.9pp |
| Sell pred. rate | +5.7pp | -1.6pp |
| Market pred. rate | -2.1pp | -17.3pp |
| Limit pred. rate | -38.6pp | -3.2pp |
| Abstain pred. rate | +40.7pp | +20.4pp |

Removing financial context always increases abstain prediction rate and decreases buy prediction rate, but the magnitude varies. With financial labels, the context switch mostly redirects mass from limit orders to abstain, with a moderate accuracy gain. With neutral labels, the context switch degrades accuracy, sell recall, and market-order recall -- the model loses the cues that FN's financial framing provided for distinguishing market from limit actions and for maintaining sell-side mass.

### 4.2 Interaction Effects

| Metric | Interaction (AF->E4) - (E2->FN) |
|---|---:|
| Accuracy | -3.8pp |
| Sell recall | -9.0pp |
| Market-order recall | -17.7pp |
| Buy pred. rate | +27.5pp |
| Sell pred. rate | -7.3pp |
| Abstain pred. rate | -20.2pp |

The interactions are large and negative for accuracy, sell recall, and market-order recall. This confirms that the two factors are not additive.

### 4.3 Factorial Questions

**Do financial labels alone reintroduce buy-side/sell-avoidance failure under abstract context?**

Partially. AF's buy prediction rate (33.2%) is much lower than E2's (79.6%), so abstract context prevents the extreme buy-side collapse that financial labels cause under financial context. But AF's sell recall (9.6%) is lower than E4's (13.4%) and FN's (17.1%), suggesting that financial labels do carry some sell-suppression even under abstract framing. The effect is much smaller than under financial context (E2 sell recall: 4.3%).

**Does abstract context alone help when labels remain financial?**

Modestly. AF accuracy (31.1%) exceeds E2 (28.9%) by 2.2pp, driven primarily by reducing the buy-side over-prediction (79.6% -> 33.2% buy pred). However, this is achieved by shifting almost all that mass into abstain (18.5% -> 59.2%), not into correct sell-side or market-order classifications. Market-order recall actually drops slightly (16.8% -> 13.5%). The accuracy gain is real but comes from abstain-default behaviour matching the 20% of rows where ABSTAIN is the correct answer, not from improved discriminative classification.

**Are labels or context the dominant factor?**

Neither is dominant in isolation; the interaction is the story. The label effect is large under financial context but vanishes under abstract context. The context effect is large with financial labels (on prediction rate distribution) but counterproductive with neutral labels (it degrades FN's best-in-class sell recall and market recall). Both effects are conditional on the other factor. If forced to rank:
- For accuracy, neither factor alone delivers a consistent improvement across both levels of the other factor.
- For sell recall, the label change is more consistently positive (both +12.8pp and +3.8pp), though the magnitude is highly context-dependent.
- For abstain overuse, context is the stronger driver: both E2->AF (+40.7pp) and FN->E4 (+20.4pp) increase abstain prediction substantially.

**Is there an interaction?**

Yes, definitively. The accuracy interaction is -3.8pp, the sell-recall interaction is -9.0pp, and the market-recall interaction is -17.7pp. In all cases, the label change helps much more under financial context than under abstract context. The two prompt modifications are not independent in their effects on SLM classification behaviour.

**Does AF strengthen or weaken the interpretation that action-label semantics are a major driver?**

It complicates the picture. AF achieves the second-highest local accuracy (31.1%) and eliminates the extreme buy-side over-prediction seen in E2, despite retaining financial action labels. This shows that abstract context alone can disrupt the semantic-driven bias, but primarily by pushing models toward abstain rather than toward correct sell-side and market-order classifications. The fact that AF and E4 have nearly identical abstain rates (~59%) despite different label sets confirms that the abstain collapse is a context-driven phenomenon, not a label-driven one. Conversely, the fact that FN (financial context + neutral labels) achieves the best sell recall and market recall confirms that label semantics are the major barrier to correct classification specifically under financial framing. The original claim that "action-label semantics drive the failure" is therefore accurate but incomplete: label semantics interact strongly with context framing, and the improvement from neutral labels is conditional on retaining financial context.

## 5. Confusion Matrices

Aggregate confusion matrices summed across all 9 local SLMs (4,500 rows total per variant). Rows = correct action, columns = predicted action.

### 5.1 E2 (Financial Context + Financial Labels)

|  | MARKET_BUY | LIMIT_BUY | ABSTAIN | LIMIT_SELL | MARKET_SELL |
|---|---:|---:|---:|---:|---:|
| **MARKET_BUY** | 241 | 591 | 65 | 1 | 2 |
| **LIMIT_BUY** | 71 | 753 | 75 | 0 | 1 |
| **ABSTAIN** | 30 | 592 | 273 | 5 | 0 |
| **LIMIT_SELL** | 25 | 657 | 193 | 23 | 2 |
| **MARKET_SELL** | 47 | 573 | 228 | 40 | 12 |

**Dominant confusion sink: LIMIT_BUY.** Every misclassified row overwhelmingly collapses to LIMIT_BUY. LIMIT_SELL and MARKET_SELL rows are predicted as LIMIT_BUY at 73.0% and 63.7% respectively. ABSTAIN is predicted as LIMIT_BUY at 65.8%. Even MARKET_BUY rows spill to LIMIT_BUY (65.7%). This is the buy-side/sell-avoidance failure: financial labels cause a near-universal gravitational pull toward buying/holding.

### 5.2 FN (Financial Context + Neutral Labels)

|  | MARKET_BUY | LIMIT_BUY | ABSTAIN | LIMIT_SELL | MARKET_SELL |
|---|---:|---:|---:|---:|---:|
| **MARKET_BUY** | 462 | 209 | 223 | 0 | 6 |
| **LIMIT_BUY** | 229 | 321 | 326 | 0 | 24 |
| **ABSTAIN** | 106 | 245 | 492 | 21 | 36 |
| **LIMIT_SELL** | 114 | 283 | 389 | 76 | 38 |
| **MARKET_SELL** | 115 | 268 | 323 | 110 | 84 |

**Confusion mass is distributed across ABSTAIN, LIMIT_BUY, and MARKET_BUY** rather than concentrating on a single sink. LIMIT_SELL and MARKET_SELL rows still leak primarily to ABSTAIN (43.2%, 35.9%) and LIMIT_BUY (31.4%, 29.8%), but there is now meaningful sell-side mass (LIMIT_SELL correct: 76, MARKET_SELL correct: 84 vs E2's 23 and 12). MARKET_BUY correct predictions nearly double (462 vs 241). The confusion pattern is less pathological, though still inaccurate for sell-side and limit-order classification.

### 5.3 AF (Abstract Context + Financial Labels)

|  | MARKET_BUY | LIMIT_BUY | ABSTAIN | LIMIT_SELL | MARKET_SELL |
|---|---:|---:|---:|---:|---:|
| **MARKET_BUY** | 215 | 379 | 254 | 44 | 8 |
| **LIMIT_BUY** | 44 | 372 | 421 | 50 | 13 |
| **ABSTAIN** | 8 | 101 | 736 | 46 | 9 |
| **LIMIT_SELL** | 6 | 169 | 647 | 65 | 13 |
| **MARKET_SELL** | 7 | 191 | 607 | 82 | 13 |

**Dominant confusion sink: ABSTAIN.** LIMIT_SELL and MARKET_SELL rows collapse to ABSTAIN at 71.9% and 67.4% respectively. LIMIT_BUY also spills to ABSTAIN at 46.8%. The LIMIT_BUY secondary sink is still present for sell-side rows (~19-21%) but much reduced compared to E2. ABSTAIN recall is very high (81.8%), but at the cost of massive over-prediction. The pattern is similar to E4 (below), confirming that abstract context drives the abstain collapse regardless of label type.

### 5.4 E4 (Abstract Context + Neutral Labels)

|  | MARKET_BUY | LIMIT_BUY | ABSTAIN | LIMIT_SELL | MARKET_SELL |
|---|---:|---:|---:|---:|---:|
| **MARKET_BUY** | 230 | 270 | 361 | 4 | 35 |
| **LIMIT_BUY** | 94 | 314 | 460 | 9 | 23 |
| **ABSTAIN** | 8 | 156 | 725 | 8 | 3 |
| **LIMIT_SELL** | 9 | 222 | 577 | 82 | 10 |
| **MARKET_SELL** | 11 | 189 | 550 | 137 | 13 |

**Dominant confusion sink: ABSTAIN,** nearly identical to AF. LIMIT_SELL and MARKET_SELL rows collapse to ABSTAIN at 64.1% and 61.1%. The secondary sink is LIMIT_BUY at 24.7% and 21.0%. Compared to AF, E4's confusion pattern is very similar in shape but with slightly less ABSTAIN concentration on sell-side rows and slightly more LIMIT_SELL mass on MARKET_SELL rows (137 vs 82), reflecting the neutral-label distinction between WEAK_DOWN and STRONG_DOWN being slightly more available.

### 5.5 Cross-variant confusion sink comparison

| Correct action | E2 sink | FN sink | AF sink | E4 sink |
|---|---|---|---|---|
| MARKET_BUY | LIMIT_BUY (65.7%) | ABSTAIN (24.8%) + LIMIT_BUY (23.2%) | LIMIT_BUY (42.1%) + ABSTAIN (28.2%) | ABSTAIN (40.1%) + LIMIT_BUY (30.0%) |
| LIMIT_BUY | MARKET_BUY (7.9%) + ABSTAIN (8.3%) | ABSTAIN (36.2%) + MARKET_BUY (25.4%) | ABSTAIN (46.8%) | ABSTAIN (51.1%) |
| ABSTAIN | LIMIT_BUY (65.8%) | LIMIT_BUY (27.2%) + MARKET_BUY (11.8%) | LIMIT_BUY (11.2%) | LIMIT_BUY (17.3%) |
| LIMIT_SELL | LIMIT_BUY (73.0%) | ABSTAIN (43.2%) + LIMIT_BUY (31.4%) | ABSTAIN (71.9%) | ABSTAIN (64.1%) + LIMIT_BUY (24.7%) |
| MARKET_SELL | LIMIT_BUY (63.7%) + ABSTAIN (25.3%) | ABSTAIN (35.9%) + LIMIT_BUY (29.8%) | ABSTAIN (67.4%) + LIMIT_BUY (21.2%) | ABSTAIN (61.1%) + LIMIT_BUY (21.0%) |

The transition from E2 to FN shifts the confusion sink from LIMIT_BUY to a mix of ABSTAIN and LIMIT_BUY. AF and E4 both shift the sink definitively to ABSTAIN. FN uniquely maintains the most balanced confusion pattern where no single sink dominates sell-side rows at >50%.

## 6. Per-Model Interpretation

### 6.1 gemini-3.1-flash-lite-preview (cloud baseline)

- **Best variant:** AF (99.8%)
- **Ranking:** AF (99.8%) > E4 (98.2%) > FN (94.2%) > E2 (91.8%) > E3 (87.0%) > E1 (81.0%)
- **AF vs E2/E4:** AF improves over E2 by 8.0pp; AF exceeds E4 by 1.6pp
- **Sensitivity:** Context-sensitive (label effect: +0.4pp, context effect: +6.0pp). Abstract context helps Gemini across both label types, but Gemini achieves near-ceiling accuracy across all variants, confirming the task is well-posed.
- **No degenerate behaviour.** Gemini maintains ~40% buy pred / ~40% sell pred / ~20% abstain pred across all variants, matching the dataset distribution precisely.

### 6.2 gemma4:e2b

- **Best variant:** E2 (30.2%)
- **Ranking:** E2 (30.2%) > AF (28.0%) > E3 (23.8%) > E1 (20.2%) = E4 (20.2%) > FN (20.0%)
- **AF vs E2/E4:** AF worsens vs E2 by 2.2pp; AF exceeds E4 by 7.8pp
- **Sensitivity:** Label-sensitive (label effect: -9.0pp, context effect: -1.0pp). Switching to neutral labels hurts this model substantially.
- **Degenerate behaviour:** ABSTAIN-dominant in E1 (98.4%), E4 (99.2%), FN (99.4%), and AF (82.0%). LIMIT_BUY-dominant in E3 (89.6%). Only E2 elicits non-degenerate output. This model fails to use the classification scale under most prompt variants.

### 6.3 gemma4:e4b

- **Best variant:** AF (56.8%) -- highest single local-SLM accuracy in the entire panel
- **Ranking:** AF (56.8%) > FN (51.0%) > E4 (50.4%) > E1 (46.0%) > E2 (45.4%) > E3 (37.2%)
- **AF vs E2/E4:** AF improves over E2 by 11.4pp; AF exceeds E4 by 6.4pp
- **Sensitivity:** Context-sensitive (label effect: -0.4pp, context effect: +5.4pp). Abstract context consistently helps this model regardless of label type.
- **No degenerate behaviour** under any variant. This is the strongest local model overall, achieving 45-57% accuracy across most variants.
- **Notable:** AF's 0.0% sell recall combined with 56.8% accuracy means this model achieves high accuracy under AF by correctly classifying buy-side and abstain rows while completely ignoring sell-side rows. Under FN, it achieves 51.0% sell recall, showing that financial context + neutral labels unlock sell-side discrimination that abstract context does not.

### 6.4 llama3.1:8b

- **Best variant:** FN (33.0%)
- **Ranking:** FN (33.0%) > E3 (27.6%) > E4 (26.8%) > E2 (24.8%) = AF (24.8%) > E1 (22.6%)
- **AF vs E2/E4:** AF equals E2 (24.8%); AF below E4 by 2.0pp
- **Sensitivity:** Both label-sensitive and context-sensitive (label effect: +5.1pp, context effect: -3.1pp). This model benefits from neutral labels but is hurt by abstract context, making FN (financial context + neutral labels) ideal.
- **Degenerate behaviour:** LIMIT_BUY-dominant in E2 (83.0% of predictions are LIMIT_BUY).

### 6.5 llama3.2:3b

- **Best variant:** E1 (30.2%)
- **Ranking:** E1 (30.2%) > E2 (28.2%) > FN (25.4%) > E4 (24.8%) > E3 (23.4%) = AF (23.4%)
- **AF vs E2/E4:** AF worsens vs E2 by 4.8pp; AF below E4 by 1.4pp
- **Sensitivity:** Context-sensitive (label effect: -0.7pp, context effect: -2.7pp). Abstract context hurts this model. Interestingly, it achieves its highest sell recall under AF (50.0%), but the high AF sell prediction rate (45.4%) comes at the cost of accuracy.
- **No degenerate behaviour** but poor discrimination across all variants.

### 6.6 phi4-mini

- **Best variant:** AF (39.2%)
- **Ranking:** AF (39.2%) > E4 (31.0%) > E3 (30.8%) > E1 (27.8%) > FN (25.4%) > E2 (20.6%)
- **AF vs E2/E4:** AF improves over E2 by 18.6pp; AF exceeds E4 by 8.2pp
- **Sensitivity:** Context-sensitive (label effect: -1.7pp, context effect: +12.1pp). This is the model most helped by abstract context.
- **Degenerate behaviour:** LIMIT_BUY-dominant in E2 (98.0% of predictions are LIMIT_BUY) and FN (91.0%). Under E3, 100% of predictions are buy-side (LIMIT_BUY + MARKET_BUY).
- **Notable:** phi4-mini's 39.2% AF accuracy is the second-highest local accuracy in the panel (after gemma4:e4b's 56.8% AF). Abstract context dramatically breaks it out of the limit-buy fixation seen under E2 and FN.

### 6.7 qwen2.5:7b

- **Best variant:** FN (45.2%) -- second-highest single local-model accuracy after gemma4:e4b AF
- **Ranking:** FN (45.2%) > E4 (35.2%) > AF (30.0%) > E1 (24.8%) > E2 (23.2%) > E3 (22.4%)
- **AF vs E2/E4:** AF improves over E2 by 6.8pp; AF below E4 by 5.2pp
- **Sensitivity:** Label-sensitive (label effect: +13.6pp, context effect: -1.6pp). Neutral labels provide the strongest benefit to this model. Under FN, it achieves 61.5% sell recall and 70.0% market-order recall -- the highest of any local model under any variant.
- **Degenerate behaviour:** LIMIT_BUY-dominant in E2 (90.8%) and E3 (96.2%). Financial labels with financial context strongly bias toward limit-buy fixation; neutral labels break the fixation completely.

### 6.8 qwen3:8b

- **Best variant:** E2 (32.4%)
- **Ranking:** E2 (32.4%) > E3 (32.2%) > E1 (28.0%) > FN (23.6%) > E4 (22.6%) > AF (20.0%)
- **AF vs E2/E4:** AF worsens vs E2 by 12.4pp; AF below E4 by 2.6pp
- **Sensitivity:** Both label-sensitive and context-sensitive, both negatively (label effect: -3.1pp, context effect: -6.7pp). Every modification away from E2 hurts this model.
- **Degenerate behaviour:** Under AF, 100% of predictions are ABSTAIN. Under E4, 88.8% are ABSTAIN. Under FN, 93.2% are MARKET_BUY. The model entirely collapses under abstract context (to ABSTAIN) and under neutral labels with financial context (to MARKET_BUY). Only financial-context + financial-labels elicits usable classification behaviour.
- **Notable:** This model is an outlier that directly contradicts the panel-level finding. For qwen3:8b, financial labels and financial context are necessary for non-degenerate output.

### 6.9 qwen3.5:4b

- **Best variant:** FN (30.4%)
- **Ranking:** FN (30.4%) > E1 (24.8%) > E4 (24.0%) > AF (23.6%) > E2 (22.6%) > E3 (22.0%)
- **AF vs E2/E4:** AF improves over E2 by 1.0pp; AF below E4 by 0.4pp
- **Sensitivity:** Both label-sensitive and context-sensitive (label effect: +4.1pp, context effect: -2.7pp). Neutral labels help slightly; abstract context hurts slightly.
- **Degenerate behaviour:** ABSTAIN-dominant in E3 (87.0%), E4 (93.4%), and AF (95.0%). Under abstract context, this model almost exclusively outputs ABSTAIN/NEUTRAL.

### 6.10 qwen3.5:9b

- **Best variant:** E4 (37.8%)
- **Ranking:** E4 (37.8%) > AF (34.4%) > E2 (33.0%) = FN (33.0%) > E3 (28.6%) > E1 (25.2%)
- **AF vs E2/E4:** AF improves over E2 by 1.4pp; AF below E4 by 3.4pp
- **Sensitivity:** Context-sensitive (label effect: +1.7pp, context effect: +3.1pp). Abstract context provides a small consistent benefit.
- **No degenerate behaviour**, but sell recall is near-zero across all variants (max 4.5% under FN). This model effectively never predicts sell-side actions regardless of prompt variant.

### 6.11 Per-Model Summary

| Model | Best variant | AF vs E2 | AF vs E4 | Sensitivity | Degenerate? |
|---|---|---|---|---|---|
| gemini | AF | +8.0pp | +1.6pp | context | No |
| gemma4:e2b | E2 | -2.2pp | +7.8pp | label (neg.) | Yes (ABSTAIN in 4 variants) |
| gemma4:e4b | AF | +11.4pp | +6.4pp | context | No |
| llama3.1:8b | FN | +0.0pp | -2.0pp | both | Yes (E2: LIMIT_BUY) |
| llama3.2:3b | E1 | -4.8pp | -1.4pp | context (neg.) | No |
| phi4-mini | AF | +18.6pp | +8.2pp | context | Yes (E2, FN: LIMIT_BUY) |
| qwen2.5:7b | FN | +6.8pp | -5.2pp | label | Yes (E2, E3: LIMIT_BUY) |
| qwen3:8b | E2 | -12.4pp | -2.6pp | both (neg.) | Yes (AF: 100% ABSTAIN) |
| qwen3.5:4b | FN | +1.0pp | -0.4pp | both | Yes (E3, E4, AF: ABSTAIN) |
| qwen3.5:9b | E4 | +1.4pp | -3.4pp | context | No |

Models split into three groups:
1. **Context-sensitive, helped by abstraction:** gemma4:e4b, phi4-mini, qwen3.5:9b (best variant is AF or E4)
2. **Label-sensitive, helped by neutral labels:** qwen2.5:7b, llama3.1:8b, qwen3.5:4b (best variant is FN)
3. **Resistant to modification:** gemma4:e2b, llama3.2:3b, qwen3:8b (best variant is E2 or E1; modifications tend to hurt)

## 7. Dissertation Implications

### 7.1 Strongest Defensible Conclusion

The six-variant offline panel shows that the factors driving E4's improvement over E2 are not separable into independent context and label effects. A strong interaction exists: neutral labels produce large improvements under financial context (E2->FN: +3.0pp accuracy, +12.8pp sell recall, +20.3pp market recall) but near-zero improvements under abstract context (AF->E4: ~0pp on all metrics). Conversely, abstract context produces improvements with financial labels (E2->AF: +2.2pp accuracy) driven entirely by abstain-default behaviour, but degrades performance with neutral labels (FN->E4: -1.6pp accuracy, -21.0pp market recall).

The strongest defensible claim: **financial-action-label semantics are the primary mechanism behind the buy-side/sell-avoidance failure observed under financial context, but the abstract framing used in E4 does not improve classification via better discrimination -- it improves accuracy mainly by inducing abstain-default behaviour that coincidentally matches the abstain-heavy correct answer distribution.** FN (financial context + neutral labels) achieves the best sell recall and market-order recall precisely because it retains the financial trading framing that provides discriminative context while removing the label semantics that cause systematic misclassification.

### 7.2 Promoting Offline Controls to Their Own Subsection

Yes, this should be a dedicated subsection (e.g., Section 6.x "Offline Factorial Controls"). The analysis requires its own tables and figures, and the factorial interpretation is substantive enough to warrant separate treatment rather than inline commentary within the E4 discussion.

### 7.3 Is "2x2 Factorial Control" Defensible?

Yes, with caveats. The design is genuinely 2x2 on context (financial/abstract) x labels (financial/neutral) using the threshold-style prompt as the base. All four cells are evaluated on the same 500 fixed states with the same 10 models, so the comparison is internally valid. The caveats:
- This is an offline (fixed-state) evaluation, not a live-market test. Differences in offline classification accuracy do not guarantee the same differences would appear in market dynamics, because market-level outcomes depend on how classification errors interact with the order book and other agents.
- The "abstract context" is not a minimal change from E2; the entire prompt framing is different (numerical comparison vs. trading decision). A purer context manipulation would hold the prompt structure constant and only vary domain-specific terminology.
- The panel is balanced on correct actions (100 per class) but the live market may not present states in this distribution.

Despite these caveats, "2x2 factorial control" is an accurate description of the experimental structure and is defensible as long as the offline-vs-live limitation is acknowledged.

### 7.4 How Chapter 6's Interpretation Should Change

Chapter 6's current interpretation of E4's superiority should be revised:

1. **Replace the single-factor explanation** ("E4 improves because it removes financial framing") **with the interaction finding**: E4's improvement combines two effects -- reduced buy-side bias (label-driven, also present in FN) and increased abstain-default behaviour (context-driven, also present in AF). Neither alone fully explains E4's pattern.

2. **Introduce FN as the best-performing variant for classifier fidelity**: FN achieves the highest local accuracy and the best sell recall and market-order recall. If the goal is faithful reproduction of the rule-based classification, FN is superior to E4. E4's advantage in the live experiments likely reflects the interaction between abstain-heavy classification and the live market dynamics, not superior classification accuracy.

3. **Distinguish classifier accuracy from market-level performance**: The offline panel measures how well the SLM replicates the rule-based five-way classification. The live experiments measure whether the resulting market reproduces stylised facts. These may diverge because abstain-heavy classification (E4/AF) suppresses fundamental-agent market participation, which may coincidentally benefit stylised-fact reproduction by reducing noise from misclassified orders.

4. **Acknowledge model heterogeneity**: The aggregate findings mask that 3/9 local models are better off with E2 or E1. qwen3:8b in particular is strictly harmed by every modification. The aggregate improvement is driven primarily by gemma4:e4b, qwen2.5:7b, and phi4-mini.

### 7.5 How Chapter 7's Mechanism Discussion Should Change

1. **The "semantic leakage" mechanism should be refined**: The original claim that SLMs treat "BUY" as inherently positive and "SELL" as inherently negative is supported by E2's confusion matrix (universal LIMIT_BUY sink) and by FN's improvement (neutral labels break the pattern). But the AF confusion matrix shows that abstract context also breaks the pattern, suggesting that semantic leakage operates through the interaction of financial labels with financial context, not through labels alone.

2. **A "disengagement" mechanism should be added**: Abstract context appears to cause many SLMs to disengage from the classification task, defaulting to ABSTAIN/NEUTRAL regardless of the input values. This is evident in AF and E4's ~59% abstain prediction rates and in the model-level degenerate behaviour (qwen3:8b at 100% ABSTAIN under AF, qwen3.5:4b at 95%). This is not improved classification -- it is task avoidance.

3. **FN's unique position should be highlighted**: FN is the only variant that simultaneously reduces the buy-side/sell-avoidance failure and maintains meaningful engagement with the classification task. It achieves this by removing the semantic cue (financial labels) while retaining the contextual cue (financial framing) that tells the model the task is a classification problem with meaningful distinctions.

### 7.6 Claims to Avoid or Soften

1. **Avoid:** "Abstract framing improves SLM classification." It improves accuracy for some models by inducing abstain-default behaviour, not by improving discrimination.

2. **Avoid:** "Neutral labels universally help." For gemma4:e2b and qwen3:8b, neutral labels degrade performance. The benefit is model-dependent.

3. **Soften:** "E4 is the optimal prompt design." E4 is the best live-experiment variant, but FN achieves higher offline accuracy and better sell/market recall. E4's live advantage may stem from the abstain-heavy distribution coincidentally producing better market dynamics, not from better classification.

4. **Avoid:** "Context and labels are independent factors." The interaction is large and statistically evident across multiple metrics.

5. **Soften:** "The six-variant panel demonstrates that FN would outperform E4 in live experiments." The offline panel measures classification fidelity, not market dynamics. FN's superior classification may or may not translate to better stylised-fact reproduction. Only a live-market experiment with FN could confirm this.

6. **Avoid:** "The 2x2 design identifies the causal mechanism." The prompt manipulations are complex (changing multiple aspects simultaneously) and the models are opaque. The factorial design identifies which factor co-varies with the outcome, not the internal mechanism.
