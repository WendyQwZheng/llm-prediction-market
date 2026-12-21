# Do LLM Traders Share Human Biases? A Prediction-Market Simulation

**Author:** Qiwen Zheng · University of Michigan · MFAMS project

## TL;DR

Real prediction markets such as Kalshi show a well-documented human bias: traders overpay for long shots and for "YES". This project builds a small prediction market, fills it with LLM traders whose correct answer is known exactly, and asks three questions:

1. **Long-shot bias:** do LLM crowds overprice unlikely events and underprice likely ones?
2. **Framing:** does asking "Will it happen?" instead of "Will it *not* happen?" (same event, same information) change the price?
3. **Crowd composition:** is a market made of one LLM model less accurate than a mixed crowd, because its traders make the same mistakes?

LLM crowds are compared with a crowd of Bayesian-rational traders under the same market rules, a crowd of random traders (sanity check), and real Kalshi data.

**Headline findings.** (1) LLM crowds (Claude Haiku 5.5) do **not** show the human long-shot bias beyond what the market mechanism itself creates, but they **overprice favourites**: given identical information, they price 90%+ outcomes about 5 cents higher than rational traders, the opposite of the human pattern found in the Kalshi data. (2) The bias comes from **trading, not beliefs**: the LLMs' stated probabilities end up almost exactly at the correct Bayesian answer while prices overshoot it. (3) There is **no significant framing or YES bias**. (4) A **mixed Claude + GPT crowd** is significantly more accurate than an all-GPT crowd, but not clearly more accurate than an all-Claude crowd.

---

## 1. Motivation

Prediction-market prices are often read as probabilities. That reading only works if traders turn information into prices without systematic bias. Human traders do not: on Kalshi, traders systematically overbet YES in markets that mostly settle NO ([Bartlett et al., 2026](https://law.stanford.edu/2026/04/21/adverse-selection-in-prediction-markets-evidence-from-kalshi/)), echoing the classic favourite-long-shot bias.

LLM agents are now becoming real market participants, so it matters whether they reproduce these biases, correct them, or introduce new ones. Earlier experiments disagree. LLM agents in a classic asset-market experiment traded closer to fundamental value than humans and did not form human-style bubbles ([Henning et al., 2025](https://arxiv.org/html/2502.15800v3)). Yet LLMs fine-tuned with similar methods make highly correlated forecasting errors, so a "crowd" of them can carry much less independent information than its size suggests ([Begin et al., 2026](https://arxiv.org/abs/2606.26583)). To my knowledge, no study has tested LLM traders for the long-shot and YES biases in a **binary prediction market** with a **known true probability**, benchmarked against real prediction-market data. That gap is this project.

## 2. Related work

| Paper | What it did | How this project differs |
|---|---|---|
| Lopez-Lira (2025), [*Can LLMs Trade?*](https://arxiv.org/abs/2504.10789) | LLM agents in a simulated stock market with an order book | Binary contract with a known true probability, focused on specific biases |
| Henning et al. (2025), [*LLM Agents Do Not Replicate Human Market Traders*](https://arxiv.org/html/2502.15800v3) | LLM agents in an experimental asset market; fewer bubbles than humans | Prediction market instead of a dividend asset; long-shot and framing biases |
| Begin et al. (2026), [*Preference Optimization Drives Monoculture in LLM Prediction Markets*](https://arxiv.org/abs/2606.26583) | LLM forecasters make correlated errors | Tests whether correlated errors survive trading and move prices (E3) |
| Maresca (2026), [*Interest-Bearing Positions … Agent-Based Simulations*](https://arxiv.org/html/2602.21091) | Agent-based prediction-market simulation of long-horizon markets | Different question; similar simulation approach |
| Bartlett et al. (2026), [*Adverse Selection in Prediction Markets: Evidence from Kalshi*](https://law.stanford.edu/2026/04/21/adverse-selection-in-prediction-markets-evidence-from-kalshi/) | Human YES-overbetting on Kalshi, 41.6M trades | Provides the human benchmark this project compares against |

## 3. Market design

Every design choice is listed with its reason, because the results only mean something if the mechanism is understood.

### 3.1 The contract
One binary contract pays **$1 if the event happens, $0 otherwise**. As on Kalshi, traders either **buy YES** or **buy NO**. A YES buyer at price *P* and a NO buyer at price *100 − P* are matched to create one YES/NO pair, so the two payments always total $1. Prices are integer cents (1-99).

### 3.2 Private information and the "right answer"
The simulator secretly chooses the true probability *p*. Each of the 6 traders receives **20 independent reports**, each pointing to YES with probability *p*. A trader who sees *k* YES reports out of *n* has a correct (Bayesian) belief of *(k+1)/(n+2)* (Laplace's rule, uniform prior).

Pooling every trader's reports gives the **pooled posterior**: the best estimate anyone could form from all information in the market. **Market prices are measured against the pooled posterior, not against p.** This matters: with limited data, even a perfect Bayesian is pulled slightly toward 50%, which would otherwise look like a long-shot bias. (Code: `src/signals.py`.)

### 3.3 Trading in rounds (call auction)
Each market runs for **10 rounds**. In every round each trader submits at most one limit order, all at the same time. The market then picks the single price that maximises the number of contracts traded and fills orders by price priority. Nobody ever pays more than their limit. Simultaneous rounds give every trader the same information at the same time and make each market exactly reproducible. (Code: `src/market.py`, tests: `tests/test_market.py`.)

### 3.4 The market maker
If every trader believes an event is unlikely, they all want to buy NO, nobody buys YES, and no price can form. Early versions of this simulator hit exactly that problem at extreme probabilities. Real markets solve it with market makers, and so does this one: a simple **uninformed automated market maker** quotes both sides 2¢ around a midpoint that starts at 50¢. After each round it moves to the clearing price and then further in the direction of net demand (more YES buying pushes the price up). This is the standard price-impact idea of Kyle (1985) and Glosten-Milgrom (1985). The **market price** reported throughout is the market maker's final midpoint. (Code: `src/market_maker.py`.)

Starting at 50¢ could mechanically pull prices toward 50%. **That is why the rational crowd runs under identical rules:** its deviation from the pooled posterior shows how much bias the mechanism alone creates, and LLM bias is judged relative to that baseline.

### 3.5 Fictional events and framing
Events are fictional (a cargo shipment, a harvest, a satellite launch, a council vote), so LLMs cannot use outside knowledge: the reports are their only information. Scenarios rotate with the random seed so no result depends on one story. Each event has a **positive wording** ("Will the shipment arrive on schedule?") and a **negative wording** ("Will the shipment arrive late?"). In the negative wording the reports are flipped accordingly. Under the same seed, both wordings give traders **identical information**, so any price difference is a pure framing effect. (Code: `src/scenarios.py`, `src/simulate.py`.)

## 4. Agents

| Agent | Behaviour | Role |
|---|---|---|
| **LLM** | Receives the rules, its private reports, cash, holdings, price history and current quotes; answers in JSON with reasoning, a probability estimate and an order | Subject of study |
| **Rational** | Belief = own Bayesian posterior blended with the market price; buys when its belief is above the price, sells (buys NO) when below, with a 2¢ safety margin | Benchmark under the same mechanism |
| **Random** | Random side, price and size | Sanity check: its price should ignore the truth |

The full prompts are in [`src/agents/prompts/`](src/agents/prompts/). Asking for a **probability estimate separately from the order** lets the analysis separate two kinds of bias: biased *beliefs* versus biased *trading* given a belief. Invalid responses (bad JSON, impossible prices, unaffordable orders) are repaired conservatively or treated as "hold", and every repair is logged in the results.

**Models used.** Model A is **Claude Haiku 5.5** (`claude-haiku-5-5`, Anthropic) and Model B is **GPT-6 Luna** (`gpt-6-luna`, OpenAI): the small, low-cost models of two leading labs, at the same list price. Both use their provider's default sampling: the current Anthropic API no longer exposes a temperature setting, and OpenAI's reasoning models accept only the default (1.0). Both answer directly, without hidden step-by-step reasoning (Claude: extended thinking disabled; GPT: `reasoning_effort: none`). Model A trades in all three experiments; Model B joins it in E3. Every response is cached, so the exact results can be reproduced without new API calls.

## 5. Experiments

| | Question | Design | Markets | LLM calls |
|---|---|---|---|---|
| **E1** | Calibration / long-shot bias | *p* ∈ {.05, .10, .20, .35, .50, .65, .80, .90, .95} × 3 seeds; LLM, rational and random crowds | 81 | 1,620 |
| **E2** | Framing | *p* ∈ {.1, .3, .5, .7, .9} × 3 seeds × 2 wordings; LLM and rational crowds; paired by seed | 60 | 1,800 |
| **E3** | Crowd composition | *p* ∈ {.1, .5, .9} × 3 seeds; all model A, all model B, 3A+3B, 3A+3 rational | 36 | 1,890 |

**Metrics.** Pricing error = market price − pooled posterior (positive = overpriced), reported with 95% bootstrap confidence intervals. E1 also compares LLMs' first-round stated probabilities with their own correct posteriors (belief bias before any trading). E2 uses the paired price difference between wordings. E3 uses mean absolute error and whether belief errors are shared within a market.

**Human benchmark.** Settled Kalshi daily-temperature markets: the price **12 hours before close** versus whether the market resolved YES. The price at close is deliberately *not* used, because by then the outcome is usually known and every market would look perfectly calibrated. (Code: `src/kalshi.py`.)

## 6. Results

All numbers come from `results/summary.md` (regenerate with `python -m analysis.make_figures`). Brackets are 95% bootstrap confidence intervals. 177 markets, 5,310 LLM decisions, **0 unparseable responses**.

### E1: Calibration and the long-shot bias
![E1 calibration](figures/e1_calibration.png)

Market price minus the pooled Bayesian posterior (positive = overpriced):

| crowd | long shots (p ≤ 0.10) | middle (0.35–0.65) | favourites (p ≥ 0.90) | mean abs. error |
|---|---|---|---|---|
| LLM (Claude Haiku 5.5) | +0.054 [+0.012, +0.093] | −0.002 [−0.026, +0.020] | **+0.032 [+0.015, +0.049]** | 0.038 |
| Rational | +0.035 [+0.027, +0.042] | −0.000 [−0.010, +0.009] | −0.029 [−0.036, −0.022] | 0.026 |
| Random (sanity check) | +0.417 | −0.000 | −0.437 | 0.312 |

The random crowd's price ignores the truth entirely, as it should, which confirms the analysis cannot manufacture a pattern. The rational crowd shows a small pull toward 50% at the extremes: this is the mechanism's own bias (the market maker starts at 50¢), which is exactly why it serves as the baseline.

**The cleanest test** compares the LLM crowd with the rational crowd in markets with *identical* private information (same probability, wording and seed), pooling E1 and E2 in terms of the contract's own probability:

![E1c paired comparison](figures/e1c_llm_vs_rational.png)

| contract probability | LLM − rational price | pairs |
|---|---|---|
| ≤ 0.10 | +0.003 [−0.031, +0.036] | 12 |
| 0.20–0.35 | −0.025 [−0.046, −0.007] | 12 |
| 0.50 | −0.015 [−0.034, +0.006] | 9 |
| 0.65–0.80 | **+0.043 [+0.016, +0.069]** | 12 |
| ≥ 0.90 | **+0.053 [+0.039, +0.067]** | 12 |

**Finding 1.** The LLM crowd's long-shot overpricing (+5.4¢) is no larger than the rational crowd's under the same mechanism (paired difference +0.3¢, not significant). So there is **no LLM-specific long-shot bias**. Instead, LLM crowds **push likely outcomes too high**: 4–5¢ above rational traders with the same information. Their prices are stretched away from 50%, especially on the favourite side.

**Comparison with humans.** In 3,500 settled Kalshi temperature markets (7 cities, August–October 2026), prices 12 hours before close show the classic human pattern, in the opposite direction:

| price range | markets | mean price | realised frequency | price − frequency |
|---|---|---|---|---|
| ≤ 10¢ (long shots) | 2,300 | 0.019 | 0.009 | +0.010 (overpriced) |
| 10–90¢ | 1,121 | 0.431 | 0.431 | 0.000 |
| ≥ 90¢ (favourites) | 79 | 0.962 | 0.987 | −0.025 (underpriced) |

Human traders overpay for long shots and underpay for favourites; the LLM crowd does the reverse on the favourite side.

### E1b: Is the bias in beliefs or in trading?
![E1b beliefs](figures/e1b_beliefs.png)

Before any trading, Claude's stated probabilities match the Bayesian answer from its own reports almost exactly (bias +0.001 [−0.007, +0.010] for long shots). Tracking beliefs through the ten rounds (contract space):

| markets | belief gap, round 1 | belief gap, round 10 | price, round 10 | pooled posterior |
|---|---|---|---|---|
| favourites (posterior ≥ 0.85) | −0.051 | −0.002 | 0.956 | 0.915 |
| long shots (posterior ≤ 0.15) | +0.033 | +0.069 | 0.140 | 0.088 |

*(Belief gap = stated probability minus pooled posterior. In round 1 each trader has seen only its own reports, so some gap is expected.)*

**Finding 2.** In favourite markets the LLMs learn from prices and end up believing almost exactly the right probability (−0.2 points), yet the price settles about 4 points higher. The mispricing arises in **how they trade**, not in **what they believe**. In long-shot markets the reverse happens: beliefs drift *up* toward an inflated price, suggesting the agents over-trust the market price as information.

### E2: Framing
![E2 framing](figures/e2_framing.png)

| crowd | price difference, "will it happen" − "will it not happen" | pairs |
|---|---|---|
| LLM | +0.017 [−0.011, +0.046] | 15 |
| Rational | +0.005 [−0.001, +0.012] | 15 |

**Finding 3.** No significant framing effect, and **no YES bias**: 51% of LLM orders bought YES under the positive wording and 52% under the negative wording. The per-probability differences in the figure are mostly what Finding 1 predicts: whichever outcome the contract names, if that outcome is likely, it gets overpriced. One cell (p = 0.5, −6¢, 3 pairs) is not explained by this and may be noise.

### E3: Crowd composition
![E3 composition](figures/e3_composition.png)

| comparison (same probability and seed) | difference in absolute error | first crowd better in |
|---|---|---|
| Mixed Claude+GPT − all Claude | −0.015 [−0.043, +0.013] | 5/9 |
| Mixed Claude+GPT − all GPT | **−0.044 [−0.099, −0.004]** | 6/9 |
| All Claude − all GPT | −0.029 [−0.093, +0.022] | 5/9 |
| Claude + rational − all Claude | −0.014 [−0.040, +0.016] | 5/9 |

**Finding 4.** The mixed crowd had the lowest error (0.037) and is significantly more accurate than the all-GPT crowd (0.082), but not distinguishably better than the all-Claude crowd (0.053). The all-GPT crowd traded to the extremes: in every p = 0.10 market it drove the price to the market maker's 2¢ floor, and in one p = 0.50 market it reached 82¢. Both models' *first-round beliefs* were accurate (error SD 0.025 for Claude, 0.036 for GPT), so again the problem lies in trading. With 9 markets per crowd, these results are consistent with "mixing models averages out errors" but cannot separate that from "mixing in a better model helps".

**Who makes money?** In markets with 3 Claude and 3 rational traders, valuing each trader's final holdings at the pooled posterior (which removes the luck of how each single event resolved), rational traders earned **$6.19** [4.64, 7.64] per $100 and Claude traders **$2.96** [1.38, 4.44]. Both profit mainly at the uninformed market maker's expense. (Realised profits reverse this, +$7.72 vs −$1.72, but they depend on just 9 coin-flip outcomes, which is why expected profit is the fair measure.)

## 7. Limitations

- **Scale.** 3 seeds per condition and 6 traders per market keep API costs low; effects smaller than the confidence intervals cannot be detected.
- **Prompt sensitivity.** LLM agents follow their instructions closely, so results depend on the prompt. The prompts are published in full and kept identical across models; prompt variations are a natural extension.
- **Mechanism.** Call auctions and a simple market maker are not Kalshi's continuous order book. The rational-crowd baseline controls for the mechanism's own bias but cannot remove every difference from real markets.
- **Simulated vs. real.** The Kalshi comparison is suggestive, not like-for-like: real traders face fees, real stakes and very different information. The benchmark covers only daily-temperature markets in 7 cities from August–October 2026 (500 per city), and two-thirds of those markets trade below 10¢.
- **Small E3.** Nine markets per crowd type; the composition results are suggestive and should be repeated with more seeds.
- **No reasoning mode.** Models answer directly, without extended reasoning. Whether step-by-step reasoning reduces bias is an open extension.
- **Two models.** Claude Haiku 5.5 and GPT-6 Luna are small, fast models; larger models might behave differently.

## 8. Reproducing the results

### Setup
```bash
git clone <this repo> && cd llm-prediction-market
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # 19 tests, no internet needed
```

### API keys
Copy `.env.example` to `.env` and paste your keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). Only the providers you use need keys. A ChatGPT or Claude **subscription does not include API access**; API keys are created separately on each provider's developer platform. Model names are in `config/models.yaml`.

### Check a model (costs a fraction of a cent)
```bash
python -m experiments.check_model claude
python -m experiments.check_model gpt
```

### Run
Everything at once (tests, three experiments, Kalshi data, figures), from any folder:
```bash
bash run_all.sh
```
Or step by step:
```bash
# Free dry run of the whole pipeline with an offline fake model:
python -m experiments.run e1_calibration --model-a mock

# Real experiments:
python -m experiments.run e1_calibration --model-a claude
python -m experiments.run e2_framing     --model-a claude
python -m experiments.run e3_composition --model-a claude --model-b gpt

# Human benchmark (internet needed, no key):
python -m src.kalshi

# Figures + summary tables:
python -m analysis.make_figures
```
Runs can be interrupted and restarted: finished markets are skipped and answered LLM calls come from the cache (`results/llm_cache.sqlite`).

## 9. Repository structure
```
config/        models.yaml (LLM settings), experiments.yaml (designs)
src/
  market.py        call-auction matching engine, accounts, settlement
  market_maker.py  uninformed liquidity provider
  signals.py       private reports + Bayesian posterior
  scenarios.py     fictional events in positive/negative wording
  simulate.py      runs one market end to end, returns a full record
  agents/          LLM, rational and random agents; prompts/
  llm/             provider adapters (Anthropic, OpenAI, DeepSeek, Gemini, Ollama, mock) + response cache
  kalshi.py        human benchmark from Kalshi's public API
experiments/   run.py (experiment runner), check_model.py
run_all.sh     one command for the whole pipeline
analysis/      make_figures.py (figures + results/summary.md)
tests/         engine, signals, agents, framing pairing, Kalshi parsing
results/       one JSON file per market (every order, trade and LLM answer)
figures/       output figures
data/          kalshi_calibration.csv
```

## 10. Troubleshooting
- **`model not found`**: model names change; copy the current ID into `config/models.yaml`.
- **"model rejected 'temperature'" (or similar) warnings**: harmless; the code drops a setting the model does not accept and continues.
- **429 / rate limit errors**: raise `min_seconds_between_calls` for that model; for daily free-tier caps, rerun the next day.
- **Many unparseable responses** (see `results/summary.md`): set `json_mode: false` for that model, or raise `max_tokens`.
