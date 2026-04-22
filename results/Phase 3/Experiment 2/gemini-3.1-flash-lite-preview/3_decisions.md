# Run 3 decisions (n_technical=150, n_fundamental=0, n_llm_fundamental=100, n_ticks=1000)

| Agent type          | MarketBuy | LimitBuy | MarketSell | LimitSell | Abstain |  Total |
| ------------------- | --------: | -------: | ---------: | --------: | ------: | -----: |
| LLMFundamentalAgent |       785 |     5380 |        412 |      5816 |    2497 |  14890 |
| TechnicalAgent      |       225 |        0 |        340 |         0 |  149435 | 150000 |
