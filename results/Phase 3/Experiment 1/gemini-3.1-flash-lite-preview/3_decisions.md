# Run 3 decisions (n_technical=150, n_fundamental=0, n_llm_fundamental=100, n_ticks=1000)

| Agent type          | MarketBuy | LimitBuy | MarketSell | LimitSell | Abstain |  Total |
| ------------------- | --------: | -------: | ---------: | --------: | ------: | -----: |
| LLMFundamentalAgent |       795 |     6439 |        646 |      6173 |     978 |  15031 |
| TechnicalAgent      |       306 |        0 |        352 |         0 |  149342 | 150000 |
