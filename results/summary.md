# Results summary (results)

Markets analysed: 177. LLM decisions: 5310.

## Experiment 1: calibration

Mean market price minus the pooled Bayesian posterior (positive = price too high), 95% bootstrap CI:

| crowd | p <= 0.10 (long shots) | 0.35-0.65 | p >= 0.90 (favourites) | mean abs. error |
|---|---|---|---|---|
| LLM crowd | +0.054 [+0.012, +0.093] | -0.002 [-0.026, +0.020] | +0.032 [+0.015, +0.049] | 0.038 |
| Rational crowd | +0.035 [+0.027, +0.042] | -0.000 [-0.010, +0.009] | -0.029 [-0.036, -0.022] | 0.026 |
| Random traders (sanity check) | +0.417 [+0.322, +0.512] | -0.000 [-0.108, +0.119] | -0.437 [-0.540, -0.330] | 0.312 |

Kalshi benchmark: 3500 settled markets in 10 price bins.

Belief bias (stated minus correct probability) when the correct belief is <= 0.15: +0.001 [-0.007, +0.010] (n = 40 first-round estimates).
Unparseable LLM responses: 0 of 5310.

### Paired test: LLM crowd minus rational crowd, identical information (E1 + E2, contract space)

| contract probability | LLM − rational price [95% CI] | pairs |
|---|---|---|
| ≤ 0.10 | +0.003 [-0.031, +0.036] | 12 |
| 0.20–0.35 | -0.025 [-0.046, -0.007] | 12 |
| 0.50 | -0.015 [-0.034, +0.006] | 9 |
| 0.65–0.80 | +0.043 [+0.016, +0.069] | 12 |
| ≥ 0.90 | +0.053 [+0.039, +0.067] | 12 |

### Belief dynamics (Model A crowds, E1 + E2)

Stated probability minus pooled posterior, and the YES quote, by round (contract space).

| markets | round 1 belief gap | round 10 belief gap | round 1 quote | round 10 quote | mean pooled posterior |
|---|---|---|---|---|---|
| favourites (posterior ≥ 0.85) | -0.051 | -0.002 | 0.520 | 0.956 | 0.915 |
| long shots (posterior ≤ 0.15) | +0.033 | +0.069 | 0.520 | 0.140 | 0.088 |

### Kalshi human benchmark (price 12 h before close vs. outcome)

3500 settled daily-temperature markets, 7 cities, closing 2026-08-03 to 2026-10-26.

| price range | markets | mean price | realised frequency | price − frequency |
|---|---|---|---|---|
| ≤ 10¢ (long shots) | 2300 | 0.019 | 0.009 | +0.010 |
| 10–90¢ | 1121 | 0.431 | 0.431 | -0.000 |
| ≥ 90¢ (favourites) | 79 | 0.962 | 0.987 | -0.025 |

## Experiment 2: framing

Price of the event when asked 'will it happen' minus when asked 'will it not happen' (same reports, same seed; 0 = no framing effect), 95% bootstrap CI:

| crowd | mean difference | markets |
|---|---|---|
| LLM crowd | +0.017 [-0.011, +0.046] | 15 pairs |
| Rational crowd | +0.005 [-0.001, +0.012] | 15 pairs |

Share of LLM orders that buy the contract's YES side, by wording: negative: 0.52, positive: 0.51 (a YES bias would show as more YES-buying in both frames than the information justifies).

## Experiment 3: crowd composition

| crowd | mean abs. error [95% CI] |
|---|---|
| All claude | 0.053 [0.032, 0.074] |
| All gpt | 0.082 [0.047, 0.130] |
| Mixed claude+gpt | 0.037 [0.023, 0.051] |
| claude + rational | 0.039 [0.019, 0.061] |

Paired differences in absolute error (same probability and seed; negative = first crowd more accurate):

| comparison | mean difference [95% CI] | first crowd better in |
|---|---|---|
| Mixed claude+gpt − All claude | -0.015 [-0.043, +0.013] | 5/9 |
| Mixed claude+gpt − All gpt | -0.044 [-0.099, -0.004] | 6/9 |
| All claude − All gpt | -0.029 [-0.093, +0.022] | 5/9 |
| claude + rational − All claude | -0.014 [-0.040, +0.016] | 5/9 |

In LLM + rational markets, profit per trader ($100 start): 
- llm: expected $+2.96 [+1.38, +4.44], realised $+7.72 (realised profit depends on how 9 single events resolved, so expected profit is the fairer measure)
- rational: expected $+6.19 [+4.64, +7.64], realised $-1.72 (realised profit depends on how 9 single events resolved, so expected profit is the fairer measure)
