
# Stage One:

- I first ran 30 batches of the Motanavarro style simulation with the following settings:
  - 1000 fundamental agents
  - 1500 technical agents (equally split between windows of [1_000, 2_000] and [2_000, 4_000])
  - Each simulation ran for 100_000 timesteps
  - 15 simulations ran with news enabled (default values as mentioned in the paper)
  - 15 simulations ran without the news enabled
  - Seeds for each run are as follows:
    - random.seed(42 + batch["index"])
    - np.random.seed(42 + batch["index"])
- The results of these runs can be found in the following folder: /Rule Based With + Without News
- The results are pretty clear:
  - When news is enabled, there is significant divergence between runs. The trajectories spread out widely ($15 to $27+), with some runs ending much higher than others.
  - When news is disabled, prices oscillate tightly in a narrow band ($21.8 to $23.1) across all simulations. All 15 runs are nearly indistinguishable - they stay bunched togetehr with no long-term drift or divergence.
- What this means is that news is the primary driver of long-term price drift and cross-run divergence in the Motanavarro simulation. Without it, the rule-based agents alone produce a stable, mean-reverting market. With
  news, the market trends upward and individual runs diverge substantially - suggesting news events are what break the equilibirum and introduce persistent directional pressure.
- Therefore, the approach for stage two is to implement a version of the LLM based simulation without any news, and ensure that it achieves a stable price throughout its runs and verify this across multiple runs.
- Note that these dispositions were inspired by the ASFM paper, but I excluded institutional investors because I wanted all agents to start with the same amount of money and portfolio, which would not make sense for institutional investors. Plus these were just experiments, and I did not want institutional investors to begin just cannibalising the entire market.

# Next Steps:

## Diagnosis: Why the LLM Price Drifts Upward

The core issue is that **LLM agents lack a restoring force**. In Mota Navarro, fundamental agents have a specific fundamental price `p_f` (drawn from ~20-25) that they compare against. When market price > `p_f`, they sell; when price < `p_f`, they buy. This creates a gravitational pull back to equilibrium.

The LLM agents only see "the last 20 trade prices" — but with no reference point for what price is "fair," the model has no anchor. After 500 ticks of slow drift to $105, the last 20 prices are all around $105, and the LLM sees that as "normal" — there's nothing telling it the price is "high." Meanwhile, LLMs trained on financial text have an inherent buy bias (most training data says "buy and hold", "buy the dip", etc.).

The step-function shape confirms this: buy orders consistently outnumber sell orders, slowly consuming the ask side of the book.

---

## Experimental Plan

### Experiment 1: Diagnose the Bias Quantitatively

Before changing anything, log every agent decision per tick - action (BUY/SELL/HOLD) and disposition type. Calculate the buy:sell:hold ratio per agent type. This tells you _which_ dispositions are buy-biased and by how much. Without this data, you're guessing.

The point of this is to confirm where the buy bias is coming from before you start changing things. Right now you know the price drifts up, but you don't know

- Are all agent types buying too much, or just one (e.g., aggressive agents driving everything)?
- Are value investors ever selling, or do they just alternate between BUY and HOLD?
- Are contrarians actually acting contrarian, or are they also buying?

If it turns out aggressive agents are 90% BUY while value investors are roughly balanced, then you don't need to restructure prompts — you just need to fix or remove the aggressive type. Conversely, if every type is 70% BUY, that points to a model-level bias that prompt rewording alone won't fix, and the anchor price (Experiment 2) becomes essential.

#### Results:

| Disposition    | Buy           | Sell          | Hold          | Total  |
| -------------- | ------------- | ------------- | ------------- | ------ |
| AGGRESSIVE     | 4,214 (84.3%) | 585 (11.7%)   | 201 (4.0%)    | 5,000  |
| CONTRARIAN     | 1,008 (20.2%) | 2,184 (43.7%) | 1,808 (36.2%) | 5,000  |
| VALUE_INVESTOR | 1,551 (15.5%) | 1,040 (10.4%) | 7,409 (74.1%) | 10,000 |

- Results + configuration stored in /Experiment 1 folder

### Experiment 2: Drop AGGRESSIVE Agents Entirely

- Based on the results of the previous experiment, it becomes clear that AGGRESSIVE agents are the problem. 84.3% BUY is a runaway positive feedback loop. They see prices going up (because they keep buying), so they buy more, which pushes prices up further.
- The CONTRARIAN agents are actually behaving correctly - 43.7% SELL into a rising market. But 5 contrarians can't counteract 5 aggressive agents buying at 84%.
- VALUE_INVESTOR agents seem mostly inert - 74.1% HOLD. Without ananchor price, they have no reference for what's "high" or "low", so they just default to holding.

- Therefore, in this next experiment, I'm dropping AGGRESSIVE agents entirely, and running with 10 VALUE_INVESTOR agents and 10 CONTRARIAN agents. The aggressive/momentum archetype inherently creates a positive feedbac loop - it's the LLM equivalent of Moto Navarro's technical agents, but without any of the built-in stabilisers (profit-taking mechanism, delayed entry, etc.) that the rule-based tehnical agents have.
- It's also interesting to note that already in these early experiments, the simulation is behaving in the way that makes sense, even with 2B parameter models with thinking disabled.

#### Experiment 2 Results

- | Disposition    | BUY           | SELL          | HOLD          | Total  |
  | -------------- | ------------- | ------------- | ------------- | ------ |
  | CONTRARIAN     | 1,650 (16.5%) | 4,018 (40.2%) | 4,332 (43.3%) | 10,000 |
  | VALUE_INVESTOR | 980 ( 9.8%)   | 839 ( 8.4%)   | 8,181 (81.8%) | 10,000 |

- Configuration and results stored in the /Experiment 2 folder

- The upward drift is completely gone - price is stable at ~$21.01 for the entire run. This confirms that the AGGRESSIVE agents were the sole cause of the drift. Once again, it is interesting to see the simulation behaving in a way that makes sense. Removing the AGGRESSIVE agents causes the upward drift to be completely gone.
- This matches your no-news rule-based simulation qualitatively: price stays at equilibrium.
- However, the market is basically dead:
  - VALUE_INVESTOR is 82% HOLD - without an anchor price, the agents can't tell if $21.01 is high or low, so they do nothing.
  - CONTRARIAN is 40% SELL - but there's no trend to fade, so the sells just get absorbed.
  - Price oscillates between $21.01 and $21.02 - essentially zero volatility.
- This naturally leads me to Experiment 3.

### Experiment 3

- This experiment involves adding anchor priecs to the VALUE_INVESTOR agents. I will give each one a
  p_f drwan from uniform(20, 25), matching Mota Navarro. Something like, "You belive the asset has a stable intrinsic worth of $22.30." This should hopefully turn the 74% HOLD into actual buy/sell pressure around an equilibrium.

#### Experiment 3 Results

- | Disposition    | BUY           | SELL          | HOLD          | Total  |
  | -------------- | ------------- | ------------- | ------------- | ------ |
  | CONTRARIAN     | 1,616 (16.2%) | 3,780 (37.8%) | 4,604 (46.0%) | 10,000 |
  | VALUE_INVESTOR | 1,541 (15.4%) | 750 (7.5%)    | 7,709 (77.1%) | 10,000 |

- Configuration and results stored in the /Experiment 3 folder

- One of the main results of this experiment (which can only really be seen when looking at the results.csv and results.png files of experiments 2 and 3) is is that in experiment 2 (no anchor), the price of the market settled to a dead $21.45 with very little price movement after tick 100. In comparison, experiment 3 has the price bouncing between $21.45 and $21.46 consistently throughout the entire run. It's small, but it shows the anchor is generating more two-way order flow.
- So the anchor is working directionally, it's just not strong enough yet.

### Experiment 4

- This experiment involves making the anchor a central instruction to VALUE_INVESTOR agent's prompts. Right now, the anchor prompt is appended to to the end of the disposition prompt. Instead, I'm rerunning the experiment so that it's near the beginning of the disposition prompt instead.

#### Experiment 4 Results

| Disposition    | BUY           | SELL          | HOLD          | Total  |
| -------------- | ------------- | ------------- | ------------- | ------ |
| CONTRARIAN     | 1,995 (20.0%) | 3,996 (40.0%) | 4,009 (40.1%) | 10,000 |
| VALUE_INVESTOR | 5,763 (57.6%) | 0 (0.0%)      | 4,237 (42.4%) | 10,000 |

- Configuration and results stored in the /Experiment 4 folder

- The price is still stable at equilibrium (~$23.50) and there is no upward drift. However, there's now a new problem.
- As can be seen in the table above, the VALUE_INVESTOR agents made 0 SELL orders. This means that they are buying but never selling. The price stays stable only because the contrarians (40% SELL) are absorbing all the buy pressure.
- Since I manually set the seed to 42, it was easy to get the anchor prices for the 10 VALUE_INVESTOR agents. Those prices were: $23.20, $20.13, $21.38, $21.12, $23.68, $23.38, $24.46, $20.43, $22.11, and $20.15.
- So the mean anchor price is $22.00 and the mean market price is $23.50. 8 out of 10 agents have anchors below $23.50, and only 2 agents ($23.68 and $24.46) have anchors above the market price.
- The agents should be overwhelmingly selling at $23.50 (since the stock is overvalued), yet they're 57.6% BUY and 0% SELL. The anchor is completely failing to produce sell signal. The LLM sees "intrinsic worth of $20.13", sees a market price of $23.50, and still buys.
- This means that the model either:
  - Doesn't connect "price is above my intrinsic value → overvalued → sell"
  - Has a buy bias strong enough to override a soft hint about intrinsic worth
  - Interprets "stable intrinsic worth of $X" as a floor rather than a center
- I theorise that the fix is prompt explicitness. Right now the achor is appended as a vague belief, "You believe the asset has a stable intrinsic worth of $22.30." A 2B model isn't reliably making the multi-step inference: compare anchor to price → determine direction → act. I need to spell out the decision rule.

### Experiment 5

- In this experiment, I will change the VALUE_INVESTOR prompt to explicitly encode the buy/sell logic relative to the anchor:
- ```
  "You are a value investor. You believe the asset has a stable intrinsic worth of $X. If the current market price is significantly above $X, the asset is overvalued and you should sell. If the current market price is significantly below $X, the asset is undervalued and you should buy. If the price is close to $X, you hold."
  ```
- This mirrors exactly what Mota Navarro's fundamental agents do mechanically (`price > p_f → sell, price < p_f → buy`), but I'm just explicitly expressing the rule in natural language rather than code. The key difference from the current prompt is that I'm closing the reasoning gap for the model: it no longer has to infer what "intrinsic worth" implies about trading direction.
- By keeping everything else the same, so that the only change is prompt wording, I'm directly testing whether the 0% sell problem is a prompt clarity issue vs. a model level bias that no prompt can fix.
- If this works, then you should see VALUE_INVESTOR generating actual two-way flow (meaningful buy and sell percentages), and the price should osciallte around the mean anchor (~$22) rather than sitting at $23.50.

#### Experiment 5 Results

- | Agent Type     | BUY           | SELL          | HOLD          | Total  |
  | -------------- | ------------- | ------------- | ------------- | ------ |
  | CONTRARIAN     | 1,611 (16.1%) | 3,944 (39.4%) | 4,445 (44.5%) | 10,000 |
  | VALUE_INVESTOR | 146 (1.5%)    | 0 (0.0%)      | 9,854 (98.5%) | 10,000 |

- Configuration and results have been stored in the /Experiments 5 folder

- The good news is that the price now settled at $22.47 (rather than $23.50), which is very 
  close to the mean anchor of $22.00. Compared to Experiment 4, this is a clear improvement.
  The explicit prompt has pulled the equilibirum down toward where the anchors say it should
  be. No upward drift. The prompt fix worked.
- However, at the same time, the sell problem got worse. Value investors went from 
  overactive buying (at 57.6%) to nearly catatonic (98.5% hold). The price only seems to be 
  stable because CONTRARIAN is doing all the work (39.4% SELL, 16.1% BUY, 44.5% HOLD - which
  is almost identical to every previous experiment). 
- Looking at the graph of the closing prices, you can see that the first ~75 ticks show the 
  price finding its level (swinging between ~$21.50 and ~$23.50), and then it locks in near
  $22.47. I theorise that the 146 BUY orders placed by the VALUE_INVESTOR agents were almost
  certainly concentrated in that initial settling period. After that, the price is within 
  $0.50 of most anchors, so "close to {fair_value} → hold" is the CORRECT RESPONSE by the
  LLMs.
- After tick ~75, the market seems to enter a no-news equilibrium, where the price just sat
  at equilibrium with small fluctuations. The VALUE_INVESTOR agents aren't broken; they did
  their job (pulled their price to the mean anchor) and then correctly stopped trading.
- So Experiment 5 seems to be a success, since the 2B model + explicit prompt:
  - Eliminated the upward drift from Experiments 1 to 4
  - Settled near the mean anchor ($22.47 vs. $22.00 mean)
  - VALUE_INVESTOR agents were active when needed, then held when the price was fair
- The remaining difference from the rule-based no-news simulation is just the amplitude of
  fluctuations around equilibrium - the rule-based version had more tick-to-tick noise than
  the $0.01 wobble in Experiment 5. But the qualitative behaviour is the same: stable 
  equilibrium, no trends.

### Experiment 6
- The goal of this experiment is to verify whether my hypothesis in the previous experiment
  is correct: that most of the VALUE_INVESTOR's buy orders were concentrated in the first 
  ~75 ticks, and then after that the agents just held (like their prompts instructed them to).
- I can verify this theory by rerunning the simulation with the same configuration, but this
  time keeping track of where the number of BUY and SELL orders made by VALUE_INVESTOR agents
  at each timestep.

#### Experiment 6 Results
- | Agent          | BUY        | SELL        | HOLD        | Total |
|----------------|------------|-------------|-------------|-------|
| CONTRARIAN     | 1725 (17.2%) | 4072 (40.7%) | 4203 (42.0%) | 10000 |
| VALUE_INVESTOR | 123 (1.2%)  | 1 (0.0%)    | 9876 (98.8%) | 10000 |

- | Tick Range | BUY | SELL |
|------------|-----|------|
| 0–99       | 34  | 1    |
| 100–199    | 1   | 0    |
| 200–499    | 21  | 0    |
| 500–999    | 67  | 0    |

- Results and configuration files can be found in the /Experiment 6 folder

- The above table shows that the buys are not concentrated in the first 75 ticks. In fact, 
  most of the buys (67/123 = 54%) happen after tick 500, when the price is completely flat
  at $21.50. It is clear from the graph and the csv file that the VALUE_INVESTOR agents are 
  sporadically active throughout the entire simulation - just very rarely (123 out of 
  10,000 = 1.2%).
- So what's actually causing the early volatility? Looking at the activity CSV, the first 
  ~50 rows are all CONTRARIAN are all CONTRARIAN BUY orders in ticks 0 to 50. This means
  that the early price spikes (up to $23.50) are driven by CONTRARIAN agents, instead of 
  VALUE_INVESTOR agents. The CONTRARIAN agents are initially buying (probably because 
  there's no clear trend yet), and once the price settles, they flip to their steady-state
  pattern of ~40% sell/ ~17% buy/ ~42% hold.
- What this means is that the VALUE_INVESTOR agents on the 2B model are essentially inert, 
  meaning they occasionally buy but never sell, and the market is really just a CONTRARIAN-
  only simulation. The equilibrium we're seeing is an artifact of CONTRARIAN's internal
  balance, rather than anchoring behaviour caused by VALUE_INVESTOR.
- I theorise that prompt engineering is no longer the issue. Therefore, Experiments 7, 8, and
  9 involve rerunning the simulation with the same configuration, except that this time, I
  will use different models. Specifically, for experiment 7, I will use gemma2:2b, for 
  experiment 8, I will use qwen3.5:4b, and for experiment 9, I will use phi4-mini (a 3.8b
  parameter model).

### Experiments 7, 8, and 9

- These experiments try to figure out whether the issues in experiments 5 and 6, where 
  VALUE_INVESTOR agents were completely inert, and it was the CONTRARIAN agents who were
  doing everything, is a model specific issue. Therefore, I replicate experiment 6, but with
  three different models: gemma2:2b (experiment 7), qwen3.5:4b (experiment 8), and 
  phi4-mini:3.8b (experiment 9).

#### Experiments 7, 8, and 9 Results

- Results and configuration files can be found in the following folders:
  - /Experiment 7
  - /Experiment 8
  - /Experiment 9

| Experiment | Model          | VALUE_INVESTOR (BUY/SELL/HOLD)  | CONTRARIAN (BUY/SELL/HOLD)       | Result            |
|------------|----------------|---------------------------------|----------------------------------|-------------------|
| 6          | qwen3.5:2b     | 1.2% / 0% / 98.8%              | 17.2% / 40.7% / 42.0%           | Flatline at $21.50 |
| 7          | gemma2:2b      | 22.4% / 41.2% / 36.4%          | 0.7% / 54.7% / 44.6%            | Price crash        |
| 8          | qwen3.5:4b     | 100% / 0% / 0%                 | 0% / 100% / 0%                  | Wild oscillation   |
| 9          | phi4-mini:3.8b | 0% / 100% / 0%                 | 0% / 100% / 0%                  | Dead market        |

- Looking at the above table and the results, no model produced the desired behaviour. The
  results fall into three failure modes:
  - **Too passive (qwen3.5:2b)** => VALUE_INVESTOR holds 99.8% of the time. The model can 
  compute the difference between the market price and the anchor, but won't commit to acting
  on it. The market flatlines because VALUE_INVESTOR is effectively inert.
  - **Too aggressive/one-directional (qwen3.5:4b, phi4-mini:3.8b)** => these models always
  act but only in one direction. phi4-mini sells 100% of the time for both agent types, 
  killing the market instantly. qwen3.5:4b has VALUE_INVESTOR always buying and CONTRARIAN
  always selling, producing chaotic oscillations.
  - **Correct VALUE_INVESTOR but broken CONTRARIAN (gemma2:2b)** => this is the most 
  interesting case. gemma2:2b is the only model where VALUE_INVESTOR produced genuine two-way
  flow (22% BUY, 41% SELL). However, CONTRARIAN was 55% sell, and the combined sell pressure 
  crashed the market.

- Additionally, I ran manual prompt tests by feeding the same prompt to each model outside 
  of the simulation and asking for its reasoning. I found that qwen3.5:2b could correctly 
  compute the $2.50 difference between a $25.00 market price and a $22.50 anchor, but then 
  rationalised away the sell signal, calling the gap "not significant" and concluding that 
  it would need to see prices of $28+ before selling. This confirms the issue is not 
  arithmetic — it is judgment. The models cannot reliably determine what "significantly 
  above" or "significantly below" means in context.

- The common thread across all four models is that the word "significantly" in the prompt 
  is being interpreted differently by each model, and none of them interpret it in a way 
  that produces balanced two-way flow. This points to the prompt itself as the remaining 
  issue — specifically, the vagueness of the decision threshold.

- Interestingly, much larger language models (e.g., Claude Sonnet 4.6, GPT 5.4, Claude Haiku
  4.5, Gemini 3, etc.) were able to correctly infer what "significantly" meant, and therefore
  returned appropriate responses.

### Experiment 10
- Based on the findings from Experiments 6 to 9, I will now replace the vague language 
  ("significantly above/below") with an explicit numerical threshold. The VALUE_INVESTOR
  prompt becomes:
  - "You are a value investor. You believe this asset's true value is {fair_value}. Compare 
  the current market price to {fair_value}: if the market price is more than $1 above 
  {fair_value}, the asset is overvalued and you must sell. If the market price is more than 
  $1 below {fair_value}, the asset is undervalued and you must buy. If the market price is 
  within $1 of {fair_value}, you hold."
- This is defensible because Experiments 6-9 exhaustively demonstrated that no sub-5B model 
  can handle open-ended numerical judgment. The explicit threshold removes the ambiguity 
  while still leaving the LLM responsible for parsing the prompt, comparing the numbers, and 
  choosing a limit price — it is not simply a rule-based agent in disguise. Furthermore, 
  once news is introduced in later experiments, the LLM's ability to interpret natural 
  language events will become the key differentiator from rule-based agents.

#### Experiment 10 Results
- Results and configuration can be found in the /Experiment 10 folder

| Disposition    | BUY         | SELL        | HOLD        | Total |
|----------------|-------------|-------------|-------------|-------|
| CONTRARIAN     | 1869 (18.7%)| 4206 (42.1%)| 3925 (39.2%)| 10000 |
| VALUE_INVESTOR | 469 (4.7%)  | 15 (0.1%)   | 9516 (95.2%)| 10000 |

- Progress, but not there yet. The explicit $1 threshold improved things:
  - VALUE_INVESTOR agents now sell - 15 sells, up from just 0 to 1 in the previous 
  experiments. Not a lot, but the sell channel is no longer completely blocked.
  - VALUE_INVESTOR buys more - 469 (4.7%), up from 123 (1.2%) in Experiment 6. The explicit
  threshold is resulting in more non-HOLD decisions.
  - However, the VALUE_INVESTOR agents are still holding 95.2% of the time. Remember that the
  anchor prices for the 10 VALUE_INVESTOR agents are: $23.20, $20.13, $21.38, $21.12, 
  $23.68, $23.38, $24.46, $20.43, $22.11, and $20.15. This means that only 3 of the agents
  have an anchor price that is within $1 of the settling price, and therefore 7 of the 
  VALUE_INVESTOR agents should be constantly engaging in buying or selling. It seems that the
  2B model still isn't reliably executing the comparison even with the explicit threshold.

### Experiment 11
- The goal of this experiment is to decrease the significance threshold so that it is 
  difficult for the agents to rationalise away the difference between their current estimate
  and the current market price.
- Therefore, this experiment runs the simulation using the same configuration as Experiment 
  10, but decreases the significance threshold from $1 to $0.25.

#### Experiment 11 Results
- Results and configuration can be found in the /Experiment 11 folder

| Disposition    | BUY            | SELL           | HOLD           | Total |
|----------------|----------------|----------------|----------------|-------|
| CONTRARIAN     | 1641 (16.4%)   | 3603 (36.0%)   | 4756 (47.6%)   | 10000 |
| VALUE_INVESTOR | 166  ( 1.7%)   | 2    ( 0.0%)   | 9832 (98.3%)   | 10000 |

- These results are basically the same as Experiment 10. VALUE_INVESTOR is 1.7% BUY, 0% SELL,
  and 98.3% HOLD - narrowing the threshold from $1 to $0.25 barely changed anything (was
  previously 4.7% / 0.1% / 95.2%)
- This seems to confirm tha the threshold width isn't the bottleneck. The 2B Model still 
  defaults to HOLD regardless of how tight I make the decision boundary. It's the same
  fundamental problem: the model can't reliably execute the comparison, no matter how 
  precisely I define it. If I had to guess, I would say that the models are rationalising
  away the difference in price. 

### Experiment 12
- The goal of this experiment is to rerun the simulation using the same configuration as 
  Experiment 10, but this time ensure that the VALUE_INVESTOR agents have more widely 
  dispersed p_f values. The current anchor range is $20 to $25. By increasing this anchor 
  range to $15 to $30, almost every agent would be firmly in buy or sell territory with a 
  $1 significance threshold. I'd end up with more heterogeneous agents (similar to Mota 
  Navarro), and the agents would have $5+ gaps from the market price that even a 2B model 
  can't rationalise away.

#### Experiment 12 Results
- Results and configuration files can be found in the /Experiment 12 folder

| Metric | Exp 10 ($20-$25 range) | Exp 11 ($15-$30 range) |
|---|---|---|
| VALUE_INVESTOR_BUY | 469 (4.7%) | 528 (5.3%) |
| VALUE_INVESTOR_SELL | 15 (0.1%) | 73 (0.7%) |
| VALUE_INVESTOR_HOLD | 9516 (95.2%) | 9399 (94.0%) |

- Having a wider range of VALUE_INVESTOR agent anchor prices has stimulated the simulation
  quite a bit. In comparison to Experiment 10, the VALUE_INVESTOR agents are now selling 5x
  more often. 
- However, a major issue remains. Remember that the mean anchor price is $21.01, and the
  market settled at $22.35. This means that the price is above the mean anchor by $1.34. 
  With a $1 threshold, agents should be net selling at this price, not net buying (528 buy 
  vs 73 sell). There are 6 agents with an anchor price that is more than $1 greater than
  $22.35, and the remaining 4 agents have an anchor price that is more than $1 less than 
  $22.35. So 6 agents should be selling and 4 agents should be buying, and yet, as we can see
  from the results table above, that is completely inverted. The 2B model seems to be biased
  toward buying. Even with anchors at $15.38 and $15.45 (nearly $7 below the market price),
  these agents are apparently not selling.


### Experiment 13
- Experiment 12 showed that widening the anchor range from $20-$25 to $15-$30 improved
  VALUE_INVESTOR sell activity (from 0.1% to 0.7%) but the agents were still 94% HOLD. The
  question now is whether this is partly a sample size issue: with only 10 VALUE_INVESTOR
  agents, random variation could be masking emergent behaviour. This experiment scales the
  population to 100 agents (50 VALUE_INVESTOR + 50 CONTRARIAN) to test whether more agents
  produce different aggregate dynamics.
- All other settings remain identical to Experiment 12: qwen3.5:2b, $15-$30 anchor range,
  $1 threshold, seed 42.

#### Experiment 13 Results
- Results and configuration files can be found in the /Experiment 13 folder

| Disposition    | BUY            | SELL           | HOLD            | Total  |
|----------------|----------------|----------------|-----------------|--------|
| CONTRARIAN     | 2220 (16.8%)   | 4933 (37.4%)   | 6044 (45.8%)    | 13197  |
| VALUE_INVESTOR | 554  ( 4.2%)   | 99   ( 0.7%)   | 12543 (95.0%)   | 13196  |

| Metric                 | Exp 12 (10+10 agents) | Exp 13 (50+50 agents) |
|------------------------|-----------------------|-----------------------|
| VALUE_INVESTOR BUY     | 528 (5.3%)            | 554 (4.2%)            |
| VALUE_INVESTOR SELL    | 73  (0.7%)            | 99  (0.7%)            |
| VALUE_INVESTOR HOLD    | 9399 (94.0%)          | 12543 (95.0%)         |
| CONTRARIAN BUY         | 1598 (16.0%)          | 2220 (16.8%)          |
| CONTRARIAN SELL        | 3662 (36.6%)          | 4933 (37.4%)          |
| CONTRARIAN HOLD        | 4740 (47.4%)          | 6044 (45.8%)          |

- The decision proportions are essentially identical between Experiment 12 (20 agents) and
  Experiment 13 (100 agents). VALUE_INVESTOR is still ~95% HOLD, with a persistent buy bias
  (4.2% BUY vs 0.7% SELL). CONTRARIAN proportions are also unchanged. Scaling the population
  5x did not alter the fundamental behaviour of either agent type.
- The simulation was configured for 1000 timesteps but was stopped early at ~264 ticks, as
  it was already clear that the VALUE_INVESTOR behaviour was not going to change.
- The price settled at $21.47-$21.48 and flatlined for the remainder of the simulation,
  following the same pattern as Experiment 12: a brief initial settling period (ticks 0-40,
  price reaching $21.59) followed by a flat equilibrium.
- With 50 VALUE_INVESTOR agents and a market price of $21.47, approximately 25 agents have
  anchors above $22.47 (should be buying) and approximately 22 agents have anchors below
  $20.47 (should be selling). Only 3 agents have anchors in the $20.47-$22.47 hold zone. This
  means that ~94% of VALUE_INVESTOR agents should be actively trading at this price, yet 95%
  of their decisions are HOLD. The 2B model is ignoring the explicit threshold rule for the
  vast majority of decisions.
- The value agent activity data confirms that BUY and SELL orders are spread throughout the
  entire simulation (not concentrated in early ticks), matching the pattern from Experiment 6.
  The buy bias is also consistent across all tick ranges.
- This experiment conclusively rules out sample size as an explanation for the VALUE_INVESTOR
  inertia observed in Experiments 10-12. The 2B model's inability to reliably execute
  numerical comparisons is a per-decision failure, not a population-level artifact — adding
  more agents just produces more of the same incorrect behaviour.























