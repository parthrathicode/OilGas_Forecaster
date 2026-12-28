# Model methodology

Scores are in [MODEL_PERFORMANCE.md](MODEL_PERFORMANCE.md). This file explains how they were produced.

## 1. What is predicted

Let *P*ₜ be the WTI settlement on day *t*. The models predict the log return over the next *h* days,

> r(t, h) = ln(Pₜ₊ₕ / Pₜ)

because prices wander (a unit-root test cannot reject it: ADF p = 0.051, KPSS p = 0.01) while returns do not. Training targets are divided by recent volatility, so calm and violent years carry equal weight:

> y(t, h) = r(t, h) / (σₜ √h), where σₜ is an exponentially weighted standard deviation with a 40-day span

## 2. Data preparation

* Daily bars are sorted, duplicates removed and highs and lows corrected where they exclude the open or close.
* On 20 April 2020 WTI settled at −$37.63. A log return does not exist there, so the previous close is carried forward. This is the only closing price that was changed.
* Everything is placed on the WTI trading calendar using the last known value.
* Markets that settle after New York (equities, VIX, OVX, dollar, rupee) are used **one day late**.
* The Geopolitical Risk index is used **7 days late**, because it is published late.
* US consumer prices are used **2 months late** for the same reason.

## 3. The 38 features

| Group | Features |
|---|---|
| Momentum (5) | Returns over 1, 5, 20, 60 and 250 days, divided by volatility |
| Technical (3) | RSI 14, MACD histogram, distance from the 20-day mean in standard deviations |
| Trend (4) | Gap to the 20, 50 and 200-day averages, distance below the one-year high |
| Volatility (8) | Realised over 5, 20 and 60 days, average true range, OVX, its 5-day change, implied minus realised, VIX |
| Oil market (4) | Brent premium and its change, 3-2-1 refining margin and its change |
| Cross-market (10) | Gas, gold, copper, dollar, S&P 500, energy shares against crude, rupee |
| Geopolitics (2) | Level of the Geopolitical Risk index, and its latest week against its month |
| Calendar (2) | Position in the year as sine and cosine |

## 4. Validation

```text
2008 ------------------------------ 2015 --- 2017 --- 2019 --- 2021 --- Aug 2023 --------- Dec 2026
learn                              | fold 1 | fold 2 | fold 3 | fold 4 | test, scored once
```

* **Expanding window.** Each fold learns from all earlier years and is scored on the next ones.
* **30-day gap.** A training day is dropped if its 30-day outcome falls inside the scored period.
* **Test period.** Models, features, settings and weights were fixed before the test period was scored. It was scored once.
* **Fair comparison.** The previous version was retrained and scored on the same days by the same code.

## 5. The centre of the 30-day forecast

Fifteen candidates were compared on the four folds. Three carry weight in the result.

| Member | Design | Settings |
|---|---|---|
| Ridge regression | All 38 features, linear | Penalty 3,000 |
| Attention LSTM | 40 days × 13 features → LSTM (48) → attention → 30 outputs. 13,615 parameters | Dropout 0.2, two seeds averaged |
| Transformer | 40 days × 13 features → width 32, 2 layers, 4 heads → 30 outputs. 18,590 parameters | Dropout 0.2, two seeds averaged |

**Training the networks:** AdamW, learning rate 0.001 halved when progress stalls, weight decay 0.001, Huber loss (δ = 1.5), batches of 128, gradients clipped at 1, at most 40 epochs, stopped after 6 without improvement on the last 12% of the training period. The best epoch is kept.

**Attention.** For the hidden state **h**ᵢ of day *i*: αᵢ = softmax(**w**ᵀ tanh(**h**ᵢ) + b), and the summary is Σ αᵢ **h**ᵢ. The app shows today's αᵢ.

**Stacking.** The weights **w** solve a ridge-penalised least squares problem on forecasts for years the members had not seen:

> minimise ‖y − Xw‖² + λ‖w‖², with every weight ≥ 0, scaled down if they sum to more than 1 (λ = 0.2 × number of observations)

They come out at 5.4%, 5.5% and 4.2%. The other 85% stays on "no change". If the members had no skill at all the weights would go to zero, so the forecast line cannot show confidence that the data do not support.

### Why the charts show a jagged line

The model's best estimate is almost a straight line. Futures prices already contain what is publicly known, so the expected change is small, and an average over every possible future is smooth. Real prices are not smooth, so the charts draw one **simulated path** instead of that average (`src/forecasting/paths.py`):

1. Blocks of 5 real past daily returns, divided by the volatility of their time, are replayed 4,000 times and scaled to the volatility forecast (filtered historical simulation).
2. The path with the most ordinary swings is kept: inside the 80% range throughout and with no single extreme day.
3. It is tied to the forecast. It starts at today's price and ends exactly on the model's median for day 30.

> path(t) = centre(t) + walk(t) − share(t) × walk(30), where share(t) is the part of the total variance used up by day t

The 3-year chart does the same with blocks of 3 real monthly changes. Scenario and baseline share the same daily moves, so the gap between them is the effect of the scenario.

**The path is an illustration.** The model does not know on which days the price will rise or fall. No score uses the path. The median is in every tooltip and table, and the forecast page has a switch that draws it.

Left of the divider the charts show actual against predicted: the forecast made one trading day earlier (three months earlier on the 3-year chart). These are the stored test forecasts of models that stopped learning in August 2023.

## 6. The range of the 30-day forecast

How far the price will move is more predictable than which way. For each horizon *h*:

> ln RV(t, t+h) = a + b₁ ln RV₅ + b₂ ln RV₂₀ + b₃ ln RV₆₀ + b₄ ln OVX + b₅ ln VIX

RVₙ is realised volatility over *n* days and OVX is the volatility implied by oil options. This is the HAR model with implied volatility added, fitted by least squares. OVX carries most of the weight.

Past returns divided by their predicted scale have a stable shape. Their empirical quantiles, taken from the training years, times today's scale give the 80% and 95% ranges. No normal distribution is assumed. The chance of any move is read from the same distribution.

It was chosen over GARCH, EWMA, LightGBM and four quantile networks on development data. An Optuna search of 120 trials did not find a network that beat it.

## 7. The 3-year outlook

* **Data.** Daily WTI since 1986 (EIA spot, then futures), as monthly averages.
* **Features.** 13: returns over 1 to 12 months, volatility, gap to 1 and 3-year averages, gap of the inflation-adjusted price to its 5 and 10-year averages, distance below the 2-year high, season.
* **Model.** One Extra Trees forest per horizon (1, 2, 3, 6, 9, 12, 18, 24, 30, 36 months): 150 trees, depth 4, at least 20 months in a leaf, half the features at each split.
* **Combination.** Half the forest's signal and half "no change". Both the model and the share were fixed using outcomes known by the end of 2010.
* **Range.** Quantiles of the errors made by the same procedure in real time.

## 8. Reading the news

```text
Headline → FinBERT (768 numbers + tone) ─┐
         → 5 vocabulary signals ─────────┴→ logistic regression → bearish / neutral / bullish
                                              + supply rule
```

* **FinBERT** (`ProsusAI/finbert`) is a BERT model already trained on financial text. It is used as it is and not fine-tuned.
* **Vocabulary signals.** Counts of supply-risk phrases, easing phrases, and words for rising and falling prices, and their balance.
* **Impact head.** Multinomial logistic regression (C = 0.03). It learned from 318 oil texts and the 60 project headlines, plus 2,100 general finance texts at a weight of 0.3.
* **Supply rule.** If a headline reports lost supply and no price move, one unit is added to the bullish score and taken from the bearish one, and the reverse for easing. Closures are too rare in labelled data to learn, so this is a stated rule.
* **Tone is not effect.** "Refinery bombed" is negative in tone and bullish for oil. The two are shown separately.

**Risk score of a headline** (0 to 1), a stated formula and not a learned one:

> risk = 0.25 × tone + 0.40 × vocabulary + 0.35 × event severity

> tone = 0.5 + 0.5 (negative − positive); vocabulary = 0.30 + 0.20 × supply phrases (up to 3) − 0.12 × easing phrases (up to 2)

**News risk index.** The average of all headline scores, where a headline loses half its weight every 36 hours.

**Duplicates and stories.** Headlines sharing most of their words are merged and counted as coverage. The rest are grouped by shared words, meaning and places.

**Word explanations.** Each word is removed in turn. The drop in the predicted probability is its influence.

## 9. Scenarios

> ln(P′ / P) = [ln(1 + demand change) − ln(1 + supply change)] / ε

ε is the combined short-run elasticity of supply and demand. The default of 0.24 follows the range reported by [Caldara, Cavallo and Iacoviello (2019)](https://doi.org/10.1016/j.jmoneco.2018.08.004). Supply is measured against world supply of 105.1 million barrels a day. The effect builds up over days as 1 − e^(−day/speed), and is limited to a factor of three.

The starting path is the trained forecast. The risk control sets the width through the range model. **The size of the shock and the elasticity are assumptions.** Every one of them can be changed on the page.

## 10. India

> crude cost a litre = basket ($/barrel) × rupees per dollar / 158.987

> price = (crude + refining, freight and margin + excise + dealer commission) × (1 + VAT) + cess

* The published pump price for Delhi is rebuilt to the paisa from its parts.
* The **market-linked** price is an estimate of what the pump would charge if today's crude were passed on in full. Its refining and freight part is what was left of the 2025-26 average price after crude, tax and commission.
* The Indian basket is estimated as Brent plus its difference on the last published date.

## 11. Metrics

| Metric | Formula | Meaning |
|---|---|---|
| MAE | mean of \|error\| | Average miss in dollars |
| RMSE | √ mean of error² | Same, but large misses count more |
| MAPE | mean of \|error\| / price | Average miss in percent |
| sMAPE | mean of 2\|error\| / (price + forecast) | Treats over and under-prediction alike |
| R² of the change | 1 − Σ(r − r̂)² / Σ(r − r̄)² | Share of price *changes* explained. R² of price *levels* is near 1 for any forecast and is not reported |
| MASE | MAE / average daily move in training | Miss compared with a normal day |
| Skill | 1 − RMSE / RMSE of no change | Above zero beats the benchmark |
| Direction | share of rises and falls called correctly | |
| Coverage | share of outcomes inside a range | Should equal its label |
| Winkler | width + (2/α) × distance outside | Rewards narrow ranges that hold |
| Pinball | q × gap if above, (1 − q) × gap if below | Scores one quantile |
| Brier | mean of (probability − outcome)² | Scores a probability |
| Macro F1 | mean F1 over the classes | Treats rare classes equally |

**Tests.** Diebold-Mariano with a Newey-West variance and small-sample correction, because overlapping 30-day errors are related. McNemar for two classifiers on the same headlines.

**Price accuracy.** The app shows 100% − MAPE as "price accuracy". 98% means the forecast missed the real price by 2% on average. It is not the share of correct calls. A forecast that says nothing ever changes also gets 98.2% one day ahead, because oil moves slowly, so "no change" is always listed beside the models. Skill is judged by the comparison with it.

## 12. Explanations

* **SHAP** values come from an XGBoost model trained on the same data, because SHAP is exact for trees. It stands in for the ensemble and is labelled that way: the two agree with a correlation of 0.66.
* **Attention weights** show which days the network used today.
* **Coefficients** of the range model show how much each input moves the width.

## 13. Known weaknesses

* No shock can be seen in advance by a model that reads past prices.
* Only about 27 separate 30-day windows and 6 separate 24-month windows exist in the tests.
* The one-day range is too narrow.
* The news test was looked at in four rounds of development. The price test was scored once.
* Weekly oil inventories, the futures curve and options by strike would help and are not included.

## References

* Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
* Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
* Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
* Caldara, D. and Iacoviello, M. (2022). Measuring geopolitical risk. *American Economic Review*.
* Caldara, D., Cavallo, M. and Iacoviello, M. (2019). Oil price elasticities and oil price fluctuations. *Journal of Monetary Economics*.
* Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
* Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*.
* Geurts, P., Ernst, D. and Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*.
* Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
* Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*.
