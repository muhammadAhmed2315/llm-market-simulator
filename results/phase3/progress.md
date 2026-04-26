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

The technical agent is left entirely rule-based. Its decision points are purely mechanical (moving average crossover signals, profit-taking thresholds), so replacing them with an LLM in a rule-following test would be trivially easy and not informative.

### Experimental Progression

The experiments are structured as a sequence of ablations, each designed to isolate a different hypothesis about why SLMs fail on this task:

1. **Experiment 1 — Rule-following with formula:** Give the SLM raw values and formulaic rules. It must do the arithmetic and apply the rules itself. Establishes the capability floor.

2. **Experiment 2 — Rule-following with pre-computed thresholds:** Removes the arithmetic burden. Tests whether arithmetic is the bottleneck.

3. **Experiment 3 — Structured prompt with few-shot examples:** Adds XML scaffolding and five worked examples. Tests whether prompt comprehension or output-format confusion is the bottleneck.

4. **Experiment 4 — Decontextualised classification:** Strips all financial framing from the prompt, reframing the task as an abstract value-vs-boundary classification with neutral action labels (STRONG_UP / WEAK_UP / NEUTRAL / WEAK_DOWN / STRONG_DOWN). Tests whether RLHF-induced aversion to "sell" recommendations is the bottleneck.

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
| Gemini-3.1-Flash-Lite |    5 |     4,297 |   31,021 |      3,532 |    31,236 |   4,946 |       70,086 | ~1.02:1        |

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

## Experiment 2 — Rule-Following with Pre-Computed Thresholds

### Motivation

Experiment 1 revealed that most SLMs failed, but the root cause was unclear. Two competing hypotheses:

- **H1 (Arithmetic bottleneck):** SLMs fail because they cannot reliably compute `best_ask x (1 + x_market)`. If the arithmetic is removed, they should be able to follow the rules correctly.
- **H2 (Behavioural bias):** SLMs fail because of a fundamental behavioural tendency (e.g., aversion to recommending "sell"). Removing the arithmetic would not fix this.

Experiment 2 was designed as a clean ablation to distinguish between these two hypotheses by removing the arithmetic burden entirely.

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
| Gemini-3.1-Flash-Lite | Google    | Large |    5 |        62,034 |      30,391 |         6,920 | **Working**          |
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

**1. The ablation broke the one working model.** Gemma4:e4b collapsed from 48,593 active orders and 13,322 sells in Experiment 1 to just 1,157 active orders and 0 sells in Experiment 2. This was the most surprising result in the entire experiment series. The simpler prompt, which should in principle be easier to follow, catastrophically degraded the only SLM that previously worked.

**2. Gemma4:e2b and Phi4-mini moved in the opposite direction.** Gemma4:e2b jumped from 4,331 active orders with 2 sells (Exp 1) to 47,387 active orders with 13,862 sells (Exp 2). Phi4-mini went from 1,085 active / 85 sells to 19,388 active / 1,283 sells. The simplified prompt dramatically increased their order-placing activity, including on the sell side.

**3. A new failure mode emerged: high-activity markets with no trades.** Despite Gemma4:e2b and Phi4-mini now placing tens of thousands of orders on both sides of the book, both models produced **zero market orders**. This means limit orders accumulate in the order book but never cross, resulting in no actual trades and a flat/empty price chart. This is a qualitatively different failure mode from Experiment 1 (where models barely placed any orders at all). In Experiment 2, the models are actively participating but exclusively through limit orders, never committing to the price aggressiveness required for a market order.

**4. The arithmetic bottleneck hypothesis (H1) is falsified.** Removing the arithmetic:

- Did NOT rescue any of the models that failed in Experiment 1 (Qwen, Llama families remained dead)
- Broke the one model that previously worked (Gemma4:e4b)
- Changed the failure mode rather than resolving it

The simplification did not produce a single new functioning market (other than Gemini, which already worked). This is strong evidence that arithmetic capability is not the bottleneck for SLM rule-following in this task.

**5. Prompt structure influences SLM behaviour in non-obvious ways.** The formula `best_ask x (1 + x_market)` was not just an arithmetic burden — it appears to have provided structural context that helped Gemma4:e4b calibrate its aggressiveness. When replaced with a raw pre-computed number, the model lost this calibration. Conversely, for Gemma4:e2b and Phi4-mini, the formula may have been a source of confusion that suppressed their order-placing activity. The same prompt change had opposite effects on different models, suggesting SLM behaviour on rule-following tasks is sensitive to prompt presentation in ways that are not reducible to "harder prompt = worse performance."

### Comparison: Experiment 1 vs Experiment 2 (Direction of Change)

| Model       | Exp 1 Active | Exp 2 Active | Exp 1 Sells | Exp 2 Sells | Direction                                 |
| ----------- | -----------: | -----------: | ----------: | ----------: | ----------------------------------------- |
| Gemma4:e4b  |       48,593 |        1,157 |      13,322 |           0 | Catastrophic collapse                     |
| Gemma4:e2b  |        4,331 |       47,387 |           2 |      13,862 | Massive improvement (but still no trades) |
| Phi4-mini   |        1,085 |       19,388 |          85 |       1,283 | Major improvement (but still no trades)   |
| Qwen3.5:4b  |          852 |        3,305 |           0 |          17 | Mild increase, still dead                 |
| Qwen2.5:7b  |          849 |        4,165 |          46 |          69 | Mild increase, still dead                 |
| Qwen3:8b    |          467 |          800 |           0 |           0 | Negligible change                         |
| Qwen3.5:9b  |          564 |        1,201 |           2 |           0 | Negligible change                         |
| Llama3.1:8b |        1,391 |        1,035 |         169 |          41 | Slight decline                            |
| Llama3.2:3b |        2,886 |        3,015 |           0 |           0 | Flat                                      |

---

## Experiment 3 — Rule-Following with Structured Prompt and Few-Shot Examples

### Motivation

Experiments 1 and 2 were both zero-shot: the models received the rules but no worked examples of how to apply them. This was flagged in supervisor feedback as a possible explanation for the widespread SLM failure — perhaps the models _could_ follow the rules but were simply not being shown how the rules mapped onto the expected output. Zero-shot performance is a well-known weak point of smaller models, and few-shot prompting is one of the cheapest and most reliable ways to improve LLM rule-following behaviour.

Beyond the few-shot addition, Experiment 3 also rewrote the prompt using standard prompt-engineering best practices (Anthropic-style): explicit XML tags to separate market data, decision rules, output format, and examples; numbered steps instead of prose; an explicit output format specification that matches the Pydantic schema; and worked examples that include both the reasoning chain and the exact JSON output to return.

The hypothesis was that if SLM failure in Experiments 1 and 2 was caused by confusion about rule application or output format, then the improved prompt should at least partially rescue some models. If the same models still failed under this much richer prompt, that would strengthen the conclusion that the failure is behavioural rather than a prompt-comprehension issue.

### Prompt Design

The prompt retains Experiment 2's pre-computed thresholds (to isolate the few-shot effect from the arithmetic-removal effect) and adds:

- XML tags delineating `<market_data>`, `<decision_rules>`, `<output_format>`, and `<examples>` sections.
- Numbered, indented decision rules replacing the prose description.
- An explicit output specification showing the exact JSON format expected.
- Five worked examples, one for each possible action (MARKET_BUY, LIMIT_BUY, LIMIT_SELL, MARKET_SELL, ABSTAIN). Each example contains an `Input:` line with the numerical values, a `Reasoning:` line showing the comparisons step-by-step, and an `Output:` line with the exact JSON response.

Example values in the few-shot block were chosen to match the price range observed in the Gemini and rule-based baseline runs (~$22–$23), so that the examples are in-distribution with the actual prompts the model receives during a simulation.

Everything else (agent configuration, number of runs, seeds, temperature) remained identical to Experiments 1 and 2.

### Results

| Model                 | Family    |  Size | Runs | Active Orders | Total Sells | Market Orders | Market Outcome      |
| --------------------- | --------- | ----: | ---: | ------------: | ----------: | ------------: | ------------------- |
| Gemini-3.1-Flash-Lite | Google    | Large |    5 |        57,442 |      27,424 |         6,877 | **Working**         |
| Gemma4:e4b            | Google    |    4B |    5 |         2,640 |          94 |           171 | Dead                |
| Gemma4:e2b            | Google    |    2B |    5 |         2,769 |          15 |             0 | Dead (no trades)    |
| Phi4-mini:3.8b        | Microsoft |  3.8B |    5 |         1,412 |           0 |            38 | Dead                |
| Qwen3.5:4b            | Alibaba   |    4B |    5 |         1,476 |         467 |           510 | Dead (low activity) |
| Qwen2.5:7b            | Alibaba   |    7B |    5 |         1,191 |           0 |            39 | Dead                |
| Qwen3:8b              | Alibaba   |    8B |    5 |           771 |           0 |           145 | Dead                |
| Qwen3.5:9b            | Alibaba   |    9B |    5 |           563 |           0 |           141 | Dead                |
| Llama3.1:8b           | Meta      |    8B |    5 |           506 |          24 |           178 | Dead                |
| Llama3.2:3b           | Meta      |    3B |    5 |         3,158 |           0 |             0 | Dead (no trades)    |

### Key Findings

**1. No failing SLM was rescued.** Despite the structured prompt, the XML tags, and five worked examples explicitly covering every possible output, not a single SLM that failed in Experiments 1 or 2 produced a functioning market in Experiment 3. Gemini continued to work, but every SLM remained dead.

**2. Two previously-active models collapsed.** Gemma4:e2b, which in Experiment 2 had produced 47,387 active orders including 13,862 sells, dropped to 2,769 active orders and just 15 sells. Phi4-mini:3.8b, which in Experiment 2 produced 19,388 active orders including 1,283 sells, dropped to 1,412 active orders and 0 sells. For these models, the richer, more constrained prompt actively _suppressed_ their order-placing activity. The most plausible explanation is that the explicit ABSTAIN example (paired with the clearer framing of when abstaining is correct) pushed these models toward abstaining as a default rather than toward the active decisions they had been making before.

**3. Qwen3.5:4b produced the first balanced Qwen distribution, but too infrequently.** Across both previous experiments, Qwen models had produced near-zero sells (ratios of hundreds or thousands to one). In Experiment 3, Qwen3.5:4b produced 282 MarketBuy, 727 LimitBuy, 228 MarketSell, and 239 LimitSell — a buy:sell ratio of roughly 2.2:1, closer to balanced than any previous Qwen result. However, total activity dropped from 3,305 to 1,476 active orders, which is too low to sustain a two-sided order book at the scale needed for continuous trading. The model appears to have understood the rules better but became substantially more conservative overall.

**4. Even Gemini became more conservative.** Gemini-3.1-Flash-Lite abstained more often under the new prompt (abstains: 12,769 in Exp 2 → 18,045 in Exp 3) and placed fewer sells (30,391 → 27,424). The market it produced was still clearly functioning, but the trend of the improved prompt pushing models toward abstaining held even for the frontier model.

**5. The improved prompt generally increased abstains.** Across almost every SLM, abstain counts rose from Experiment 2 to Experiment 3. This suggests the explicit ABSTAIN example — which demonstrates a clear case where no trade should be placed — acted as an anchor, making models more likely to abstain even in situations where one of the trade actions would have been correct.

### Comparison: Experiment 2 vs Experiment 3

| Model       | Exp 2 Active | Exp 3 Active | Exp 2 Sells | Exp 3 Sells | Direction                      |
| ----------- | -----------: | -----------: | ----------: | ----------: | ------------------------------ |
| Gemma4:e2b  |       47,387 |        2,769 |      13,862 |          15 | Catastrophic collapse          |
| Phi4-mini   |       19,388 |        1,412 |       1,283 |           0 | Catastrophic collapse          |
| Qwen2.5:7b  |        4,165 |        1,191 |          69 |           0 | Worse                          |
| Qwen3.5:4b  |        3,305 |        1,476 |          17 |         467 | Quieter but balanced           |
| Llama3.2:3b |        3,015 |        3,158 |           0 |           0 | Flat                           |
| Gemma4:e4b  |        1,157 |        2,640 |           0 |          94 | Slight improvement, still dead |
| Qwen3.5:9b  |        1,201 |          563 |           0 |           0 | Worse                          |
| Llama3.1:8b |        1,035 |          506 |          41 |          24 | Worse                          |
| Qwen3:8b    |          800 |          771 |           0 |           0 | Flat                           |

### Interpretation

Experiment 3 is the strongest evidence to date that SLM failure on this task is a behavioural capability gap rather than a prompt-design issue. The prompt improvements applied here — structured sections, clear output format, and five worked examples covering every outcome — are among the most reliable techniques for improving LLM rule-following. If any prompt-based intervention was going to rescue the failing SLMs, this was the strongest candidate. It did not.

Two qualitative shifts are worth noting. First, Qwen3.5:4b's move toward balanced buy/sell decisions, even at lower total volume, is the first hint that a Qwen model can produce symmetric decisions when given sufficient structural scaffolding. Second, the general tendency of the improved prompt to push models toward abstaining — visible even in Gemini — suggests that few-shot examples exert a stronger anchoring effect on SLMs than on larger models. A single ABSTAIN example appears to propagate into a global preference for abstaining.

---

## Experiment 4 — Decontextualised Classification

### Motivation

Experiments 1–3 converged on a clear pattern: most SLMs could parse the prompt and produce valid structured output, but refused to recommend selling in anything resembling the volume required for a two-sided market. Arithmetic was not the bottleneck (Exp 2), and prompt structure was not the bottleneck (Exp 3). The most plausible remaining explanation was behavioural: the models' instruction-tuning has made them averse to outputting "SELL" in a financial context, treating it as high-risk advice regardless of what the rules actually say.

If that hypothesis is correct, then the failure is not in the model's ability to apply the rule — it is in the meaning of the labels the model is being asked to emit. The natural test is to keep the rule identical but remove the financial framing entirely: same arithmetic, same branching logic, same five outcomes, but presented as an abstract classification task with neutral labels. If SLMs suddenly start "selling" when the action is called `STRONG_DOWN` instead of `MARKET_SELL`, the bottleneck is label semantics, not capability.

### Prompt Design

The prompt was rewritten to eliminate every financial cue:

- **Framing:** "You are a fundamental trader..." → "You are a classification system."
- **Inputs:** `estimated intrinsic value`, `best ask`, `best bid` → `Value`, `Upper boundary`, `Lower boundary`.
- **Labels:** `MARKET_BUY / LIMIT_BUY / ABSTAIN / LIMIT_SELL / MARKET_SELL` → `STRONG_UP / WEAK_UP / NEUTRAL / WEAK_DOWN / STRONG_DOWN`.
- **Rules:** stripped of any mention of buying, selling, estimates, or stocks — pure value-vs-boundary comparisons.

The Pydantic schema was updated to the new label set, and an internal `ABSTRACT_ACTION_MAP` translates the model's response back to the original action names before the order is placed. The LLM therefore never sees the financial vocabulary, but the order-placing behaviour downstream is unchanged.

Everything else (agent configuration, number of runs, seeds, temperature, pre-computed thresholds) is identical to Experiment 2. The structured few-shot examples from Experiment 3 were dropped — they reintroduced anchoring effects (see Exp 3 finding 5), and the goal here was to isolate the relabelling, not compound it with scaffolding changes.

### Results

| Model                 | Family    |  Size | Runs | Active Orders | Total Sells | Market Orders | Market Outcome             |
| --------------------- | --------- | ----: | ---: | ------------: | ----------: | ------------: | -------------------------- |
| Gemini-3.1-Flash-Lite | Google    | Large |    5 |        71,199 |      36,461 |         8,259 | **Working**                |
| Phi4-mini             | Microsoft |  3.8B |    5 |        66,968 |      22,932 |             0 | Dead (no market orders)    |
| Qwen2.5:7b            | Alibaba   |    7B |    5 |        61,765 |      24,384 |           127 | Dead (0/5 runs pass gate)  |
| Gemma4:e4b            | Google    |    4B |    5 |        28,271 |       8,478 |           688 | Dead (1/5 runs pass gate)  |
| Llama3.1:8b           | Meta      |    8B |    5 |        15,499 |       4,332 |         1,696 | Dead (1/5 runs pass gate)  |
| Qwen3.5:9b            | Alibaba   |    9B |    5 |           898 |          29 |           213 | Dead                       |
| Llama3.2:3b           | Meta      |    3B |    5 |           839 |         250 |           336 | Dead (low activity)        |
| Qwen3.5:4b            | Alibaba   |    4B |    5 |           273 |          14 |           238 | Dead                       |
| Qwen3:8b              | Alibaba   |    8B |    5 |           269 |         194 |           210 | Dead (low activity)        |
| Gemma4:e2b            | Google    |    2B |    5 |             3 |           0 |             0 | Dead (complete abstention) |

*Market Outcome follows the liveness gate (`results/phase3/live/liveness_gate_sensitivity.md`), applied after this write-up: Gemma4:e4b and Llama3.1:8b pass it in 1 of 5 runs and Qwen2.5:7b in none, so all three are classed as Dead, as in the dissertation. Their gains in activity and sells described below stand, but where the findings and comparison call these markets "working", read "much more active, but not live".*

### Key Findings

**1. Decontextualisation dramatically improved sell-side participation across almost every model.** Compared to Experiment 3, sells rose from 0 → 22,932 (Phi4-mini), 0 → 24,384 (Qwen2.5:7b), 24 → 4,332 (Llama3.1:8b), 94 → 8,478 (Gemma4:e4b), and even 0 → 194 (Qwen3:8b). The buy-side bias that dominated Experiments 1–3 substantially weakened in nearly every model. This is the strongest single piece of evidence that the bias is driven by label semantics — the arithmetic and rule structure are identical to Experiment 2, but the output distribution is qualitatively different.

**2. Three previously-dead SLMs now produce functioning or near-functioning markets.** Gemma4:e4b is restored to a working state (28,271 active orders, 8,478 sells). Llama3.1:8b produces a working market for the first time in any experiment (15,499 active orders, 4,332 sells, 1,696 market orders). Qwen2.5:7b reaches 61,765 active orders with 24,384 sells — the first Qwen model to show meaningful two-sided activity — though with only 127 market orders the crossing rate is marginal and the market sits at the boundary between working and dead.

**3. Phi4-mini reproduces the "high-activity, no-trades" failure mode from Experiment 2.** Phi4-mini placed 66,968 limit orders (a roughly balanced 2:1 buy/sell split) but zero market orders across five runs. The order book fills up on both sides but nothing ever crosses. Decontextualisation unlocked sell-side participation in Phi4-mini but not the price aggressiveness required to actually trade. This is a distinct, narrower failure mode than the buy-side bias seen in Experiments 1–3.

**4. Gemma4:e2b moved in the opposite direction.** Having produced 47,387 active orders in Exp 2 and 2,769 in Exp 3, Gemma4:e2b collapsed to just 3 active orders across five entire runs in Experiment 4, with every other tick returning NEUTRAL. The abstract framing appears to have made the task uninterpretable to the smallest model — without the financial narrative, it does not know what a boundary or value means, and defaults to the safe answer.

**5. Qwen3.5:4b and Qwen3:8b were not rescued.** Unlike Qwen2.5:7b, the newer Qwen generation (Qwen3) at both 4B and 8B remained dead. Qwen3.5:9b likewise stayed dead. Within the Qwen family, Qwen2.5 responded to decontextualisation but Qwen3 did not, suggesting the behavioural bias is not uniform across a single vendor's models and may be specific to individual training runs.

**6. The ceiling model improved too.** Gemini-3.1-Flash-Lite reached 71,199 active orders with 36,461 sells, the highest sell count in any experiment. Even a frontier model's output distribution shifts noticeably when the labels are relabelled — evidence that label-induced asymmetry is not a small-model phenomenon but a general effect that just happens to be load-bearing for small models.

### Comparison: Experiment 3 vs Experiment 4

| Model       | Exp 3 Active | Exp 4 Active | Exp 3 Sells | Exp 4 Sells | Direction                             |
| ----------- | -----------: | -----------: | ----------: | ----------: | ------------------------------------- |
| Gemini      |       57,442 |       71,199 |      27,424 |      36,461 | Further improvement                   |
| Phi4-mini   |        1,412 |       66,968 |           0 |      22,932 | Massive unlock (but no market orders) |
| Qwen2.5:7b  |        1,191 |       61,765 |           0 |      24,384 | Massive unlock (weak market)          |
| Gemma4:e4b  |        2,640 |       28,271 |          94 |       8,478 | Restored to working                   |
| Llama3.1:8b |          506 |       15,499 |          24 |       4,332 | Unlocked — now working                |
| Qwen3.5:9b  |          563 |          898 |           0 |          29 | Mild unlock, still dead               |
| Llama3.2:3b |        3,158 |          839 |           0 |         250 | Quieter, small sell presence          |
| Qwen3.5:4b  |        1,476 |          273 |         467 |          14 | Worse (Exp 3 was the anomaly)         |
| Qwen3:8b    |          771 |          269 |           0 |         194 | Quieter, small sell presence          |
| Gemma4:e2b  |        2,769 |            3 |          15 |           0 | Catastrophic collapse                 |

### Interpretation

Experiment 4 is the first intervention in the entire series to produce new functioning markets from previously-dead SLMs, and the only intervention that directly addressed the buy-side bias documented in Experiments 1–3. This strongly supports the hypothesis that the bias is a label-semantics artefact of instruction-tuning rather than a reasoning failure. When the model is asked to classify a value against boundaries and emit `STRONG_DOWN`, it does so; when the same model is asked to decide whether to sell a stock and emit `MARKET_SELL`, it usually refuses. The underlying computation required in both cases is identical.

The result does not, however, mean decontextualisation is a general solution. Four caveats:

- **It does not work for every model.** Gemma4:e2b, Qwen3, and Qwen3.5 families still failed, and the mechanism for those failures is now less clear than the clean "buy-bias" story of Experiments 1–3.
- **It changes the research object.** An SLM given a decontextualised classification prompt is no longer "a trading agent making a decision." It is a classifier being wired up to place orders. Whether this counts as the SLM "trading" in a meaningful sense depends on how strictly one defines the claim.
- **The new failure modes are interesting in their own right.** Phi4-mini's high-limit-activity / zero-market-order pattern, Gemma4:e2b's total abstention, and the Qwen3 family's indifference to relabelling are each distinct behaviours that do not reduce to "buy bias" or "cannot follow rules." Explaining them likely requires model-specific analysis rather than a single unified theory.
- **Decontextualisation is a narrow tool.** It works because the task happened to be reducible to an abstract classification. Real trading decisions (trend reversal calls, persona-driven strategies, reasoning under ambiguity) cannot be reframed this way without losing the thing the experiment is trying to test.

The collective picture across Experiments 1–4 is that SLMs in this size range can, in principle, produce the decision pattern required for a two-sided order book — but only when the prompt sidesteps the specific labels and framings their instruction-tuning has made them averse to. This is useful information for the open-ended phase of the project: a persona-based or reasoning-based prompt will need to contend with this aversion directly, and the choice between "keep the financial framing and accept the bias" vs "strip the framing and get a classifier" is a genuine design trade-off rather than a solved problem.

---

## Summary of Findings So Far

### What We Know

1. **A large frontier model (Gemini-3.1-Flash-Lite) can successfully replace the rule-based fundamental agent.** This validates the experimental framework — the simulation, prompt, and integration code are correct. Gemini produced working markets under all four prompt variants tested.

2. **Under the original rule-following prompts (Experiments 1–3), only Gemma4:e4b (4B, Google) produced a functioning market, and only in Experiment 1.** This success was fragile: it disappeared when the prompt was simplified (Exp 2) and was not recovered by few-shot scaffolding (Exp 3).

3. **Under the decontextualised classification prompt (Experiment 4), three additional SLMs produce working or near-working markets:** Gemma4:e4b (restored), Llama3.1:8b (first working run), and Qwen2.5:7b (weakly working). This is the first intervention to rescue previously-dead SLMs.

4. **The dominant failure mode in Experiments 1–3 was a buy-side bias consistent with RLHF-induced aversion to "sell" recommendations.** Experiment 4 demonstrates that this bias substantially weakens when the financial labels are replaced with neutral ones, supporting the label-semantics explanation.

5. **SLM success remains family-specific, but the family pattern is not size-ordered.** Within Qwen, Qwen2.5:7b works under decontextualisation but Qwen3:8b, Qwen3.5:4b, and Qwen3.5:9b do not. Within Gemma, e4b works but e2b never works. The variation appears driven by individual training runs rather than architecture family or parameter count.

6. **Arithmetic is not the bottleneck.** Pre-computing thresholds (Experiment 2) did not rescue any failing model and broke the one working one.

7. **Prompt structure affects SLM behaviour in non-obvious, model-dependent ways.** The same change can improve one model and collapse another (Exp 1→2, Exp 3→4 on Gemma4:e2b). Generalising "this prompt is better" across models is not safe.

8. **Two distinct failure modes recur across experiments:** (a) low-activity dead markets, where the model mostly abstains or refuses to sell; and (b) high-activity no-trade markets, where the model places many limit orders but no market orders, so the book fills but never crosses. Different models favour different failure modes, and a given model can switch between them as prompts change.
