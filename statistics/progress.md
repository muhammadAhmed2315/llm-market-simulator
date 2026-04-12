# Phase 3 — LLM Experiments: Progress and Findings

## Background and Motivation

### Phase 1-2 Recap: A Working Rule-Based Market

The first two phases of this project implemented and validated a financial market simulation based on the Mota Navarro (2017) agent-based model. The simulation features two types of rule-based agents — fundamental agents (who trade based on their estimate of a stock's intrinsic value) and technical agents (who trade based on moving average crossover signals). Through extensive calibration and testing, the simulation was shown to be capable of reproducing realistic market dynamics: mean-reverting prices, continuous volatility, and two-sided order books with both limit and market orders.

With a working, validated rule-based simulation in hand, the natural question became: can we do something more interesting with the agents?

### Why Introduce LLMs?

Rule-based agents are effective but rigid. Every decision they make is fully determined by a set of hard-coded rules — there is no ambiguity, no interpretation, no adaptation. This is by design in the Mota Navarro framework, where the goal is to show that simple rules can produce complex emergent market behaviour. But it also means the agents have no capacity for the kind of reasoning that real market participants engage in: weighing uncertainty, interpreting context, or making judgement calls when the situation is ambiguous.

Large language models (LLMs) offer a potential bridge. If an LLM can be given market data and make trading decisions that are at least as coherent as the rule-based agents, it opens up possibilities that pure rule-based systems cannot achieve: agents with natural-language-expressible trading strategies, agents that can adapt to novel situations described in text, and simulations where agent behaviour can be modified by changing a prompt rather than rewriting code.

### Why Small Language Models Specifically?

The practical constraint is inference cost and speed. A market simulation with 100 LLM-powered agents running for 1,000 ticks requires on the order of 15,000 LLM calls per run (100 agents x 1,000 ticks, but only ~15% of agent-ticks pass the activation check and actually query the LLM). Using a large frontier model (e.g., GPT-4, Claude, Gemini) for every call would be prohibitively slow and expensive. Small language models (SLMs, roughly <=10B parameters) can run locally on consumer hardware via frameworks like Ollama, making high-volume inference feasible.

The research question is therefore not "can LLMs trade?" (they almost certainly can, given enough parameters) but rather "can _small_ language models trade?" — specifically, can models small enough to run locally at the throughput required by an agent-based simulation still produce coherent trading behaviour?

### Why Not Build Fully LLM-Based Agents from Scratch?

The alternative approach would be to design entirely new LLM-powered agents from scratch: give them persona descriptions, market data, and let them decide what to do with no rule-based scaffolding. The problem with starting there is the parameter space. A fully LLM-based simulation has an effectively infinite number of design choices: the number of agents, the types of agents, the proportions of each type, the prompts themselves (wording, structure, level of detail, persona descriptions), whether to use a single LLM model for all agents or different models for different agent types, the proportions of each model used, temperature settings, and so on. Tuning these would amount to a grid search over an enormous, continuous parameter space with no obvious starting point — and each evaluation requires running an expensive multi-thousand-tick simulation.

The approach taken instead was to run a **smoke test** first. Before investing in the complex design work of fully LLM-based agents, the question was: are SLMs, when placed in the most constrained possible scenario and given the most basic possible task, even capable of acting in a realistic way? If the answer is no — if SLMs cannot follow explicit, unambiguous rules to produce correct trading decisions — then there is no point attempting the harder, open-ended version.

To validate the experimental framework itself before testing SLMs, the simulation was first run with Gemini 3.1 Flash Lite, a large frontier model. This confirmed that the integration code, prompt design, and simulation configuration were all correct: a sufficiently powerful LLM could indeed replace the rule-based fundamental agent and produce a realistic market. With this ceiling baseline established, the question could be narrowed to whether smaller, locally-runnable models could achieve the same result.

### The Hybrid Approach

Rather than replacing the entire agent with an LLM, the approach taken here is surgical: only the fundamental agent's order-type decision (step 4 of 4 in the `decide()` method) is replaced by the LLM. The remaining steps — news incorporation, activation checks, herding adjustment, and limit price computation — remain rule-based. This isolates the variable under test to a single, well-defined decision point with five possible outcomes (MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN), making it possible to directly compare LLM decisions against the rule-based logic they replace.

The technical agent is left entirely rule-based. Its decision points are purely mechanical (moving average crossover signals, profit-taking thresholds), so replacing them with an LLM in a rule-following test would be trivially easy and not informative. The technical agent becomes interesting in an open-ended experiment (Experiment 2), where instead of following explicit crossover rules, the LLM would be given recent price history and asked whether it sees a trend reversal.

### Two-Stage Experimental Design

The experiments are structured in two stages:

1. **Rule-following experiments (Experiments 1 and 1b):** Give the SLM all the values it needs and explicit decision rules. It just needs to apply the rules and return the correct order type. This establishes a capability floor — if a model cannot follow explicit rules, there is no point testing it on harder tasks.

2. **Open-ended experiment (Experiment 2):** Give the SLM market data and a persona description but no explicit rules. Let it reason about what to do. This is the actual research question — whether SLMs can exhibit coherent trading behaviour when given freedom to reason rather than instructions to follow.

## Research Question

Can small language models (SLMs) act as trading agents in a financial market simulation based on the Mota Navarro (2017) agent-based model (ABM)? Specifically, can an SLM replace the rule-based fundamental agent's order-type decision logic and still produce a realistic market simulation?

## Experimental Setup (Common to All Experiments)

All experiments use the same simulation configuration:

- **100 fundamental agents** (either rule-based or LLM-powered, never both)
- **150 technical agents** (always rule-based)
- **1,000 ticks** per simulation run
- **5 runs** per model
- Technical agent windows: (short=200, long=400) and (short=100, long=200)

The fundamental agent's `decide()` method has four steps: (1) news incorporation, (2) activation check, (3) herding adjustment, and (4) order-type decision. Only step 4 is replaced by the LLM. The LLM receives the agent's current estimate of intrinsic value, the best ask, the best bid, and the market order threshold, then returns one of five actions: MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, or ABSTAIN. Limit price computation remains rule-based. Structured output is enforced via Pydantic schema validation and the LLM client's native structured output support (e.g., Ollama's `format` parameter), ensuring the LLM always returns a valid action.

### Why Start with the Fundamental Agent

The technical agent's decision points are purely mechanical (MAO crossover, profit-taking), so a rule-following test would be trivially easy. The fundamental agent's step 4 has five possible outcomes, multiple numerical comparisons, and branching logic, making it the richest decision point for a capability test.

---

## Experiment 1 — Rule-Following with Formula

### Motivation

Establish whether SLMs can follow explicit decision rules when the rules require basic arithmetic. This is the capability floor: if a model cannot do this, there is no point testing it on harder tasks.

### Prompt Design

The LLM receives four raw values and must compute the thresholds itself:

```
You are a fundamental trading agent. You believe the stock's intrinsic value is $<current_estimate>.
The current best ask is $<best_ask> and the current best bid is $<best_bid>.
Your market order threshold is <x_market>.

Follow these rules exactly:
- If estimate > best_ask, you want to BUY.
  - If estimate > best_ask x (1 + x_market), place MARKET_BUY. Otherwise LIMIT_BUY.
- If estimate < best_bid, you want to SELL.
  - If estimate < best_bid x (1 - x_market), place MARKET_SELL. Otherwise LIMIT_SELL.
- If estimate is between best_bid and best_ask (inclusive), ABSTAIN.
```

The design choice to provide raw values rather than pre-computed thresholds was deliberate: pre-computing would reduce the test to trivial A-vs-B comparisons and would not meaningfully test the model's capability. The LLM must compute `best_ask x (1 + x_market)` and `best_bid x (1 - x_market)` itself.

### Model Selection Rationale

Models were selected to cover multiple model families and size ranges:

1. **ABM-Only (rule-based baseline):** Confirms the simulation configuration produces realistic markets without any LLM involvement.
2. **Gemini-3.1-Flash-Lite (ceiling baseline):** A large, frontier-class model from Google. Confirms that a sufficiently powerful LLM can produce realistic markets with this configuration and prompt.
3. **Gemma4:e2b (2B, Google):** The smallest model tested. Initial SLM candidate.
4. **Gemma4:e4b (4B, Google):** Slightly larger sibling of e2b.
5. **Qwen2.5:7b (7B, Alibaba):** Mid-range model from a different family.
6. **Qwen3:8b (8B, Alibaba):** Newer Qwen generation, similar size.
7. **Qwen3.5:4b (4B, Alibaba):** Added to test whether a different 4B model could match Gemma4:e4b's success. This was a direct response to the hypothesis that 4B was a "size threshold" — if another 4B model also worked, that would support the threshold claim.
8. **Qwen3.5:9b (9B, Alibaba):** Largest Qwen variant. Added to confirm the Qwen failure was not size-related.
9. **Phi4-mini (3.8B, Microsoft):** Added to test a third model family at the ~4B size range, providing independent evidence on whether Gemma4:e4b's success was a size effect or a family-specific effect.
10. **Llama3.2:3b (3B, Meta):** Fourth model family, small size.
11. **Llama3.1:8b (8B, Meta):** Fourth model family, larger size.

The decision to test multiple families at overlapping sizes was driven by early results: when Gemma4:e4b succeeded but Qwen models at larger sizes failed, the question shifted from "what size is needed?" to "is this capability family-dependent?"

### Results

**Baseline runs:**

| Configuration         | Runs | MarketBuy | LimitBuy | MarketSell | LimitSell | Abstain | Total Active | Buy:Sell Ratio |
| --------------------- | ---: | --------: | -------: | ---------: | --------: | ------: | -----------: | -------------- |
| ABM-Only (rule-based) |    5 |     4,608 |   30,272 |      3,827 |    32,458 |   3,884 |       71,165 | ~1:1.04        |
| Gemini-3.1-Flash-Lite |    1 |       831 |    5,797 |        675 |     6,806 |   1,045 |       14,109 | ~0.88:1        |

Both baselines produced realistic, mean-reverting price dynamics with continuous volatility throughout all 1,000 ticks. The rule-based baseline had roughly even buy/sell splits, and the Gemini model closely replicated this balance.

**SLM runs:**

| Model       | Family    | Size | Runs | Active Orders | Total Sells | Buy:Sell | Market Outcome |
| ----------- | --------- | ---: | ---: | ------------: | ----------: | -------- | -------------- |
| Gemma4:e4b  | Google    |   4B |    5 |        48,593 |      13,322 | ~2.6:1   | **Working**    |
| Gemma4:e2b  | Google    |   2B |    5 |         4,331 |           2 | ~2165:1  | Dead           |
| Phi4-mini   | Microsoft | 3.8B |    5 |         1,085 |          85 | ~11.8:1  | Dead           |
| Llama3.2:3b | Meta      |   3B |    5 |         2,886 |           0 | infinity | Dead           |
| Llama3.1:8b | Meta      |   8B |    5 |         1,391 |         169 | ~7.2:1   | Dead           |
| Qwen3.5:4b  | Alibaba   |   4B |    5 |           852 |           0 | infinity | Dead           |
| Qwen2.5:7b  | Alibaba   |   7B |    5 |           849 |          46 | ~17.5:1  | Dead           |
| Qwen3:8b    | Alibaba   |   8B |    5 |           467 |           0 | infinity | Dead           |
| Qwen3.5:9b  | Alibaba   |   9B |    5 |           564 |           2 | ~281:1   | Dead           |

### Key Findings

**1. Only one SLM produced a functioning market.** Gemma4:e4b (4B, Google) was the sole SLM capable of generating realistic price dynamics. It produced 48,593 active orders with 13,322 sells across 5 runs. While its buy:sell ratio (2.6:1) was more skewed than the rule-based baseline (~1:1), it was close enough to sustain continuous two-sided trading and produce recognisable price movements. That said, the resulting price charts showed an upward drift not present in the baseline, consistent with the buy-side bias.

**2. Model capability is family-dependent, not size-dependent.** This was the most unexpected finding. The initial hypothesis after Gemma4:e4b succeeded and Gemma4:e2b failed was that ~4B parameters represented a capability threshold. This was falsified by subsequent runs:

- Qwen3.5:4b (4B) produced a dead market, despite being the same size as Gemma4:e4b.
- Qwen3.5:9b (9B) and Qwen3:8b (8B) also failed, as did Llama3.1:8b (8B).
- Phi4-mini (3.8B, Microsoft) failed.

Scaling within a model family did not rescue the simulation. The Qwen family failed at 4B, 7B, 8B, and 9B. Capability appears to depend on model architecture, training data, and/or instruction-tuning methodology rather than raw parameter count.

**3. The dominant failure mode is a strong buy-side bias.** Across all failing models, the pattern is consistent: the LLM places some buy orders but almost never recommends selling, regardless of the price relationship to its estimate. This is not an arithmetic failure (the models can parse numbers and produce valid structured output), but a behavioural one. One plausible explanation is that RLHF/instruction-tuning in these models has instilled a preference against recommending "sell" actions in financial contexts, treating sell recommendations as higher-risk advice.

---

## Experiment 1b — Rule-Following with Pre-Computed Thresholds

### Motivation

Experiment 1 revealed that most SLMs failed, but the root cause was unclear. Two competing hypotheses:

- **H1 (Arithmetic bottleneck):** SLMs fail because they cannot reliably compute `best_ask x (1 + x_market)`. If the arithmetic is removed, they should be able to follow the rules correctly.
- **H2 (Behavioural bias):** SLMs fail because of a fundamental behavioural tendency (e.g., aversion to recommending "sell"). Removing the arithmetic would not fix this.

Experiment 1b was designed as a clean ablation to distinguish between these two hypotheses by removing the arithmetic burden entirely.

### Prompt Design

The only change from Experiment 1: the formula-based thresholds were replaced with pre-computed numerical values. Instead of:

```
If your estimate is also above best_ask x (1 + <x_market>), place a MARKET_BUY.
```

The prompt now reads:

```
If your estimate is also above $<market_buy_threshold>, place a MARKET_BUY.
```

Where `market_buy_threshold = best_ask x (1 + x_market)` and `market_sell_threshold = best_bid x (1 - x_market)` are computed in code and injected as plain numbers. The `x_market` value and context line ("Your market order threshold is...") were removed since they no longer appear in any rule. Everything else (agent configuration, number of runs, seeds) remained identical.

### Results

| Model                 | Family    |  Size | Runs | Active Orders | Total Sells | Market Orders | Market Outcome       |
| --------------------- | --------- | ----: | ---: | ------------: | ----------: | ------------: | -------------------- |
| Gemini-3.1-Flash-Lite | Google    | Large |    1 |        12,086 |       6,428 |         1,229 | **Working**          |
| Gemma4:e4b            | Google    |    4B |    5 |         1,157 |           0 |            97 | **Dead** (collapsed) |
| Gemma4:e2b            | Google    |    2B |    5 |        47,387 |      13,862 |             0 | Dead (no trades)     |
| Phi4-mini             | Microsoft |  3.8B |    5 |        19,388 |       1,283 |             0 | Dead (no trades)     |
| Qwen3.5:4b            | Alibaba   |    4B |    5 |         3,305 |          17 |            31 | Dead                 |
| Qwen2.5:7b            | Alibaba   |    7B |    5 |         4,165 |          69 |             7 | Dead                 |
| Qwen3:8b              | Alibaba   |    8B |    5 |           800 |           0 |           111 | Dead                 |
| Qwen3.5:9b            | Alibaba   |    9B |    5 |         1,201 |           0 |            71 | Dead                 |
| Llama3.1:8b           | Meta      |    8B |    5 |         1,035 |          41 |           112 | Dead                 |
| Llama3.2:3b           | Meta      |    3B |    5 |         3,015 |           0 |             0 | Dead                 |

### Key Findings

**1. The ablation broke the one working model.** Gemma4:e4b collapsed from 48,593 active orders and 13,322 sells in Experiment 1 to just 1,157 active orders and 0 sells in Experiment 1b. This was the most surprising result in the entire experiment series. The simpler prompt, which should in principle be easier to follow, catastrophically degraded the only SLM that previously worked.

**2. Gemma4:e2b and Phi4-mini moved in the opposite direction.** Gemma4:e2b jumped from 4,331 active orders with 2 sells (Exp 1) to 47,387 active orders with 13,862 sells (Exp 1b). Phi4-mini went from 1,085 active / 85 sells to 19,388 active / 1,283 sells. The simplified prompt dramatically increased their order-placing activity, including on the sell side.

**3. A new failure mode emerged: high-activity markets with no trades.** Despite Gemma4:e2b and Phi4-mini now placing tens of thousands of orders on both sides of the book, both models produced **zero market orders**. This means limit orders accumulate in the order book but never cross, resulting in no actual trades and a flat/empty price chart. This is a qualitatively different failure mode from Experiment 1 (where models barely placed any orders at all). In Experiment 1b, the models are actively participating but exclusively through limit orders, never committing to the price aggressiveness required for a market order.

**4. The arithmetic bottleneck hypothesis (H1) is falsified.** Removing the arithmetic:

- Did NOT rescue any of the models that failed in Experiment 1 (Qwen, Llama families remained dead)
- Broke the one model that previously worked (Gemma4:e4b)
- Changed the failure mode rather than resolving it

The simplification did not produce a single new functioning market (other than Gemini, which already worked). This is strong evidence that arithmetic capability is not the bottleneck for SLM rule-following in this task.

**5. Prompt structure influences SLM behaviour in non-obvious ways.** The formula `best_ask x (1 + x_market)` was not just an arithmetic burden — it appears to have provided structural context that helped Gemma4:e4b calibrate its aggressiveness. When replaced with a raw pre-computed number, the model lost this calibration. Conversely, for Gemma4:e2b and Phi4-mini, the formula may have been a source of confusion that suppressed their order-placing activity. The same prompt change had opposite effects on different models, suggesting SLM behaviour on rule-following tasks is sensitive to prompt presentation in ways that are not reducible to "harder prompt = worse performance."

### Comparison: Experiment 1 vs Experiment 1b (Direction of Change)

| Model       | Exp 1 Active | Exp 1b Active | Exp 1 Sells | Exp 1b Sells | Direction                                 |
| ----------- | -----------: | ------------: | ----------: | -----------: | ----------------------------------------- |
| Gemma4:e4b  |       48,593 |         1,157 |      13,322 |            0 | Catastrophic collapse                     |
| Gemma4:e2b  |        4,331 |        47,387 |           2 |       13,862 | Massive improvement (but still no trades) |
| Phi4-mini   |        1,085 |        19,388 |          85 |        1,283 | Major improvement (but still no trades)   |
| Qwen3.5:4b  |          852 |         3,305 |           0 |           17 | Mild increase, still dead                 |
| Qwen2.5:7b  |          849 |         4,165 |          46 |           69 | Mild increase, still dead                 |
| Qwen3:8b    |          467 |           800 |           0 |            0 | Negligible change                         |
| Qwen3.5:9b  |          564 |         1,201 |           2 |            0 | Negligible change                         |
| Llama3.1:8b |        1,391 |         1,035 |         169 |           41 | Slight decline                            |
| Llama3.2:3b |        2,886 |         3,015 |           0 |            0 | Flat                                      |

---

## Summary of Findings So Far

### What We Know

1. **A large frontier model (Gemini-3.1-Flash-Lite) can successfully replace the rule-based fundamental agent.** This validates the experimental framework — the simulation, prompt, and integration code are correct.

2. **Among SLMs tested, only Gemma4:e4b (4B, Google) produced a functioning market, and only under the original formula-based prompt.** This success was fragile: it disappeared when the prompt was simplified in Experiment 1b.

3. **SLM failure is family-dependent, not size-dependent.** Models from Alibaba (Qwen, 4-9B), Meta (Llama, 3-8B), and Microsoft (Phi4-mini, 3.8B) all failed regardless of size. Scaling within a family does not rescue the simulation.

4. **The dominant failure mode is a strong buy-side bias.** Failing models will place buy orders but almost never sell, leading to one-sided order books that cannot sustain trading.

5. **Arithmetic is not the bottleneck.** Pre-computing thresholds (Experiment 1b) did not rescue any failing model and broke the one working one. SLM failure on this task is behavioural, not computational.

6. **Prompt structure affects SLM behaviour in non-obvious, model-dependent ways.** The same simplification that broke Gemma4:e4b improved Gemma4:e2b and Phi4-mini, though not enough to produce a functioning market.

### What Remains

- **Experiment 2 (Open-Ended Persona Prompt):** Give the SLM market data and a persona description but no explicit rules. Let it reason about what to do. This is the primary research question of the dissertation and the natural next step.
