# Model performance

> This file is written by `python src/training/write_performance.py` from `artifacts/*.json`. Do not edit it by hand.

## Before and after

| Measure | Previous version (v3) | This version (v4) | Simple benchmark | Result |
|---|---|---|---|---|
| RMSE, 1 day | $2.13 | $2.15 | $2.15 | worse |
| RMSE, 7 days | $5.54 | $5.50 | $5.49 | better |
| RMSE, 15 days | $7.56 | $7.40 | $7.39 | better |
| RMSE, 30 days | $10.44 | $10.14 | $10.11 | better |
| MAPE, 30 days | 9.18% | 8.89% | 8.91% | better |
| Direction right, 30 days | 49.2% | 64.8% | 53.9% | better, on few independent periods |
| Winkler score of the 80% range, 30 days | 36.85 | 35.09 | 36.63 | better |
| Inside the 80% range, all days | 79.0% | 85.4% | 80% is ideal | v3 closer, but its width was set on the test data |
| Inside the 95% range, all days | not offered | 95.8% | 95% is ideal | new |
| News accuracy, independent labels | 52.8% | 67.4% | 42.7% | better |
| News macro F1 | 48.2 | 67.0 | 19.9 | better |

**In short:** the price forecast stopped losing to "no change" but does not beat it. The gains are in the range, which follows the options market, and in reading news.

**Price accuracy** in the app is 100% minus the average error. It says how close a forecast was, not how often a call was right. "No change" scores 98.2% one day ahead on the same measure, so it is always shown beside the models.

## 30-day forecast

**Test period:** 2023-08-04 to 2026-12-28, 855 trading days that no choice was based on. Training used 3,767 earlier days, with a 30-day gap in between. Both versions were scored on the same days by the same code (`src/forecasting/metrics.py`).

### Price

| Days ahead | Model | RMSE ($) | MAE ($) | MAPE | sMAPE | R² of the change | Direction right | Skill vs no change | p (Diebold-Mariano) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **This version (v4)** | 2.15 | 1.44 | 1.84% | 1.83% | 0.000 | 52.5% | −0.00% | 0.904 |
|  | Previous version (v3) | 2.13 | 1.45 | 1.87% | 1.86% | 0.005 | 48.1% | +1.12% | 0.320 |
|  | No change | 2.15 | 1.44 | 1.84% | 1.83% | −0.000 | none | 0 | n/a |
| 7 | **This version (v4)** | 5.50 | 3.84 | 4.87% | 4.86% | 0.001 | 55.7% | −0.04% | 0.793 |
|  | Previous version (v3) | 5.54 | 3.84 | 4.86% | 4.86% | −0.016 | 54.0% | −0.80% | 0.463 |
|  | No change | 5.49 | 3.83 | 4.86% | 4.86% | −0.000 | none | 0 | n/a |
| 15 | **This version (v4)** | 7.40 | 5.17 | 6.52% | 6.53% | 0.001 | 60.2% | −0.10% | 0.792 |
|  | Previous version (v3) | 7.56 | 5.23 | 6.58% | 6.58% | −0.037 | 51.7% | −2.32% | 0.050 |
|  | No change | 7.39 | 5.18 | 6.53% | 6.54% | −0.000 | none | 0 | n/a |
| 30 | **This version (v4)** | 10.14 | 6.95 | 8.89% | 8.91% | −0.000 | 64.8% | −0.25% | 0.731 |
|  | Previous version (v3) | 10.44 | 7.20 | 9.18% | 9.21% | −0.060 | 49.2% | −3.26% | 0.032 |
|  | No change | 10.11 | 6.97 | 8.91% | 8.94% | −0.000 | none | 0 | n/a |

* The new centre is level with "no change" at every horizon. Its largest gap is −0.25% at 30 days (p = 0.731).
* The previous version was significantly **worse** than "no change" at 30 days (−3.26%, p = 0.032), and slightly better at one day (+1.12%, p = 0.320, not significant).
* Direction at 30 days was right 64.8% of the time (always saying "up" scores 46.1%, always "down" 53.9%). The test gives p = 0.010, but the period holds only 27 non-overlapping 30-day windows, so this is a hint, not proof.

### Range

| Days ahead | v4 inside 80% | v3 inside 80% | Constant width inside 80% | v4 inside 95% | v4 Winkler | v3 Winkler | Constant Winkler |
|---|---|---|---|---|---|---|---|
| 1 | 71.8% | 76.4% | 79.1% | 91.3% | 6.73 | 7.54 | 7.20 |
| 7 | 83.2% | 75.4% | 80.6% | 95.3% | 17.67 | 19.42 | 19.16 |
| 15 | 85.6% | 80.3% | 83.2% | 95.6% | 25.54 | 26.30 | 25.78 |
| 30 | 89.3% | 80.5% | 87.2% | 97.1% | 35.09 | 36.85 | 36.63 |

Coverage should match its label. Winkler combines width and misses, and lower is better. Averaged over all 30 days, 85.4% of outcomes fell inside the 80% range and 95.8% inside the 95% range. At one day the 80% range is too narrow (71.8%).

### Large moves

| Horizon | Event | How often it happened | AUC | Brier skill vs the historical rate |
|---|---|---|---|---|
| 7 days | more than 5% | 36.0% | 0.657 | +6.7% |
| 30 days | more than 10% | 29.4% | 0.623 | −4.1% |

An AUC of 0.5 is a coin toss. The 30-day probabilities rank risk better than chance, but their Brier score is worse than always quoting the historical rate, because 2026 was more violent than the training years.

## How the models were chosen

Only data up to 2023-08-03 was used, in four expanding folds (2015 to 2016, 2017 to 2018, 2019 to 2020, 2021 to 2023). Scores are errors divided by the error of "no change", so 1.000 is a tie and lower is better. Moves are first divided by the volatility at the time, so calm and violent years count equally.

### Centre models

| Model | Score | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Weight in v4 |
|---|---|---|---|---|---|---|
| Attention LSTM | 0.9986 | 0.982 | 1.008 | 0.994 | 1.011 | 5.5% |
| Random walk | 1.0000 | 1.000 | 1.000 | 1.000 | 1.000 |  |
| GeoCognitive v4 (stack) | 1.0002 | 0.998 | 1.000 | 1.000 | 1.003 |  |
| ARIMA(1,0,1) | 1.0005 | 0.995 | 1.005 | 0.993 | 1.009 |  |
| Random walk with drift | 1.0007 | 0.996 | 1.003 | 0.993 | 1.010 |  |
| Transformer | 1.0057 | 0.997 | 1.009 | 0.990 | 1.026 | 4.2% |
| Ridge regression | 1.0059 | 0.997 | 1.012 | 0.991 | 1.024 | 5.4% |
| Stacked LSTM | 1.0097 | 1.003 | 1.009 | 0.994 | 1.032 |  |
| LSTM | 1.0146 | 1.018 | 1.016 | 0.997 | 1.027 |  |
| Temporal CNN | 1.0154 | 1.014 | 1.019 | 1.000 | 1.028 |  |
| Extra Trees | 1.0166 | 1.010 | 1.016 | 1.008 | 1.031 |  |
| XGBoost | 1.0236 | 1.034 | 1.024 | 1.005 | 1.031 |  |
| LightGBM | 1.0269 | 1.033 | 1.028 | 1.005 | 1.040 |  |
| Random Forest | 1.0281 | 1.047 | 1.027 | 0.999 | 1.040 |  |
| GRU | 1.0378 | 1.017 | 1.009 | 0.998 | 1.127 |  |
| Elastic Net | 1.0400 | 1.088 | 1.036 | 0.998 | 1.038 |  |
| 20-day moving average | 1.2830 | 1.303 | 1.300 | 1.240 | 1.290 |  |

The remaining 85% of the weight stays on "no change".

### Range models

| Model | Score | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Inside 80% | Inside 95% |
|---|---|---|---|---|---|---|---|
| HAR + implied volatility | 0.9496 | 0.962 | 0.973 | 0.851 | 1.012 | 79.3% | 94.5% |
| HAR | 0.9637 | 0.968 | 0.978 | 0.889 | 1.020 | 80.3% | 93.9% |
| GARCH(1,1)-t | 0.9652 | 0.971 | 0.977 | 0.893 | 1.020 | 79.8% | 93.8% |
| Quantile attention LSTM | 0.9735 | 1.011 | 0.988 | 0.865 | 1.030 | 74.6% | 89.8% |
| Quantile LSTM | 0.9771 | 0.942 | 0.982 | 0.868 | 1.117 | 75.6% | 91.3% |
| EWMA volatility | 0.9772 | 0.977 | 0.982 | 0.923 | 1.028 | 81.8% | 94.7% |
| Quantile GRU | 0.9834 | 0.932 | 1.029 | 0.859 | 1.114 | 75.2% | 89.8% |
| LightGBM volatility | 0.9921 | 0.990 | 0.979 | 0.913 | 1.087 | 77.2% | 92.5% |
| Constant width | 1.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 76.0% | 94.9% |
| Quantile TCN | 1.0424 | 0.982 | 1.038 | 0.904 | 1.245 | 66.1% | 84.2% |

Scores are pinball loss relative to a constant-width range. An Optuna search over quantile networks (120 trials, 37 run to the end and the rest stopped early) reached 0.9649 at best, behind HAR + implied volatility (0.9496), so the simpler model is used.

### Overfitting

| Member | Training | Development | Test |
|---|---|---|---|
| Ridge regression | 0.902 | 0.922 | 1.011 |
| Attention LSTM | 0.878 | 0.979 | 1.030 |
| Transformer | 0.975 | 0.962 | 1.012 |

These scores use raw percentage moves, so violent months count most and the 2020 crash dominates the development column. That is why it looks better than the volatility-adjusted scores above. All three members beat "no change" on the years they learned from and lose to it on the test period. This is why they get only 15% of the weight.

## Crises

Each model was trained only on data from before the event, then forecast the next 30 days.

| Event | Forecast made | Price move | v4 average miss | v3 average miss | No change | Days inside the 95% range |
|---|---|---|---|---|---|---|
| COVID-19 demand collapse | 2020-03-06 | −56% | 74.4% | 73.7% | 74.4% | 0% |
| Russia invades Ukraine | 2022-02-23 | +4% | 12.6% | 12.9% | 12.4% | 77% |
| OPEC+ surprise cut | 2023-03-31 | −6% | 5.3% | 6.0% | 5.3% | 97% |
| Strait of Hormuz disruption | 2026-02-27 | +48% | 28.0% | 28.1% | 28.0% | 13% |

None of the models sees a shock coming. After COVID struck, no day stayed inside the 95% range.

## Every price model on the same days

Walk-forward forecasts for 2,160 days from 2015-01-01 to 2023-08-03, the years used to choose the models. Each day was forecast by a model trained only on earlier years. The app shows this table under **Model accuracy**.

| Model | Average error, 1 day | 7 days | 15 days | 30 days | RMSE, 30 days ($) | Direction right, 7 days | Direction right, 30 days |
|---|---|---|---|---|---|---|---|
| Ridge regression | 2.02% | 5.35% | 7.84% | 11.68% | 8.24 | 50.1% | 51.1% |
| Transformer | 2.04% | 5.44% | 8.13% | 11.78% | 8.21 | 46.0% | 50.9% |
| Attention LSTM | 2.03% | 5.31% | 7.97% | 11.80% | 8.33 | 52.9% | 54.5% |
| No change | 2.02% | 5.36% | 8.06% | 11.88% | 8.25 | no call | no call |
| **This version (v4)** | 2.02% | 5.36% | 8.06% | 11.89% | 8.26 | 48.4% | 51.3% |
| Extra Trees | 2.02% | 5.43% | 8.09% | 11.90% | 8.28 | 45.3% | 49.5% |
| Random walk with drift | 2.02% | 5.39% | 8.10% | 11.96% | 8.27 | 44.0% | 42.9% |
| ARIMA(1,0,1) | 2.02% | 5.39% | 8.10% | 11.97% | 8.27 | 44.3% | 42.9% |
| Stacked LSTM | 2.03% | 5.40% | 8.13% | 11.98% | 8.52 | 48.7% | 50.9% |
| XGBoost | 2.02% | 5.47% | 8.17% | 12.01% | 8.32 | 46.1% | 45.2% |
| LSTM | 2.02% | 5.40% | 8.22% | 12.03% | 8.51 | 49.6% | 49.8% |
| LightGBM | 2.02% | 5.47% | 8.16% | 12.07% | 8.38 | 45.6% | 47.9% |
| Random Forest | 2.03% | 5.45% | 8.14% | 12.08% | 8.41 | 46.8% | 47.8% |
| Temporal CNN | 2.06% | 5.51% | 8.44% | 12.12% | 8.56 | 45.9% | 48.4% |
| Risk-aware LSTM | 2.06% | 5.48% | 8.21% | 12.20% | 8.54 | 48.3% | 44.9% |
| GRU | 2.04% | 5.51% | 8.23% | 12.26% | 8.80 | 49.6% | 50.7% |
| LSTM + pattern matching | 2.06% | 5.50% | 8.29% | 12.38% | 8.65 | 47.9% | 44.6% |
| 20-day moving average | 5.62% | 7.78% | 10.01% | 13.44% | 9.16 | 44.0% | 49.9% |
| Elastic Net | 2.02% | 5.44% | 8.02% | 13.73% | 10.31 | 50.8% | 51.2% |

Price accuracy, which is 100% minus the average error:

| Model | 1 day | 7 days | 15 days | 30 days |
|---|---|---|---|---|
| Attention LSTM | 97.97% | 94.69% | 92.03% | 88.20% |
| Ridge regression | 97.98% | 94.65% | 92.16% | 88.32% |
| No change | 97.98% | 94.64% | 91.94% | 88.12% |
| **This version (v4)** | 97.98% | 94.64% | 91.94% | 88.11% |
| Random walk with drift | 97.98% | 94.61% | 91.90% | 88.04% |
| ARIMA(1,0,1) | 97.98% | 94.61% | 91.90% | 88.03% |
| LSTM | 97.98% | 94.60% | 91.78% | 87.97% |
| Stacked LSTM | 97.97% | 94.60% | 91.87% | 88.02% |
| Extra Trees | 97.98% | 94.57% | 91.91% | 88.10% |
| Transformer | 97.96% | 94.56% | 91.87% | 88.22% |
| Elastic Net | 97.98% | 94.56% | 91.98% | 86.27% |
| Random Forest | 97.97% | 94.55% | 91.86% | 87.92% |
| XGBoost | 97.98% | 94.53% | 91.83% | 87.99% |
| LightGBM | 97.97% | 94.53% | 91.84% | 87.93% |
| Risk-aware LSTM | 97.94% | 94.52% | 91.79% | 87.80% |
| LSTM + pattern matching | 97.94% | 94.50% | 91.71% | 87.62% |
| GRU | 97.96% | 94.49% | 91.77% | 87.74% |
| Temporal CNN | 97.94% | 94.49% | 91.56% | 87.88% |
| 20-day moving average | 94.38% | 92.22% | 89.99% | 86.56% |

Prices rose in 57.1% of the 30-day windows, so always saying "up" would score that much on direction.

## 3-year outlook

Every month since 2011 was forecast with a model trained only on outcomes known by then.

| Months | Independent periods | v4 RMSE ($) | v3 RMSE ($) | No change RMSE ($) | v4 MAPE | No change MAPE | v4 skill on % moves | v3 skill on % moves | p | Inside 80% | Inside 95% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 190 | 4.76 | 4.75 | 4.75 | 5.3% | 5.3% | +0.0% | +0.0% | 0.972 | 82% | 94% |
| 2 | 94 | 8.78 | 8.78 | 8.78 | 10.6% | 10.5% | +0.3% | +0.0% | 0.623 | 80% | 92% |
| 3 | 62 | 11.70 | 11.90 | 11.67 | 14.0% | 13.9% | +0.3% | −0.7% | 0.751 | 77% | 91% |
| 6 | 30 | 15.37 | 16.03 | 15.26 | 18.9% | 18.7% | −0.2% | −2.4% | 0.855 | 79% | 91% |
| 9 | 20 | 18.46 | 18.47 | 18.22 | 23.4% | 22.7% | −0.0% | −1.4% | 0.995 | 79% | 97% |
| 12 | 14 | 21.50 | 21.79 | 21.10 | 27.9% | 26.9% | +0.4% | −1.7% | 0.912 | 80% | 97% |
| 18 | 9 | 25.78 | 26.97 | 25.69 | 32.8% | 32.3% | +3.0% | −1.7% | 0.516 | 83% | 88% |
| 24 | 6 | 29.16 | 30.10 | 28.94 | 39.1% | 37.7% | +3.9% | −1.7% | 0.495 | 80% | 86% |
| 30 | 5 | 30.71 | 30.50 | 29.82 | 43.4% | 42.0% | +3.0% | −0.1% | 0.661 | 80% | 89% |
| 36 | 4 | 33.45 | 31.39 | 31.36 | 47.2% | 45.4% | +0.2% | −0.1% | 0.975 | 75% | 88% |

* On **percentage moves** the best result is +3.9% at 24 months. With 6 independent periods it is not significant, and neither is any other horizon.
* In **dollars** the model is level with "no change" or slightly worse at every horizon, for example 33.45 against 31.36 at 36 months.
* Against the previous version, errors on percentage moves are lower at every horizon from 2 months on. In dollars the previous version is lower at 1, 30 and 36 months.

### Choosing the model

The combination was fixed using forecasts made up to 2010-12. The test column was not used for the choice.

| Candidate | Share against no change | Development score | Test score | Chosen |
|---|---|---|---|---|
| Extra Trees | 50% | 1.0025 | 0.9892 | yes |
| Average of three | 50% | 1.0068 | 0.9769 |  |
| XGBoost | 50% | 1.0073 | 0.9819 |  |
| Ridge + XGBoost | 50% | 1.0098 | 0.9714 |  |
| Extra Trees | 100% | 1.0114 | 1.0016 |  |
| Ridge | 50% | 1.0144 | 0.9651 |  |
| Average of three | 100% | 1.0243 | 0.9848 |  |
| XGBoost | 100% | 1.0269 | 0.9977 |  |
| Ridge + XGBoost | 100% | 1.0339 | 0.9789 |  |
| Ridge | 100% | 1.0491 | 0.9776 |  |
| Real-price mean reversion | 50% | 1.0535 | 0.9964 |  |
| Real-price mean reversion | 100% | 1.1474 | 1.0130 |  |

Several rejected candidates did better on the test period. Switching to them now would mean choosing with the test data.

## News reading

The task is to say whether a headline is bullish, neutral or bearish for crude. The test set is 89 oil headlines from a public set, labelled by people with no link to this project.

| Method | Independent accuracy | 95% interval | Macro F1 | Project headlines |
|---|---|---|---|---|
| **This version (v4)** | 67.4% | 58 to 77% | 67.0 | 81.7% |
| FinBERT tone alone | 65.2% | 55 to 75% | 64.6 | 50.0% |
| Previous version (v3) | 52.8% | 42 to 63% | 48.2 | 86.7% |
| Always the most common class | 42.7% | 32 to 53% | 19.9 | 33.3% |
| Old tone rule alone | 29.2% | 20 to 39% | 27.5 | 40.0% |

* v4 against v3: v4 alone was right on 25 headlines and v3 alone on 12 (McNemar p = 0.047).
* The gain over FinBERT tone alone is small on this set. It is larger on the 60 project headlines, which are mostly supply shocks.
* On the project headlines v4 is scored by cross-validation. The v3 rules were **written while looking at them**, so the v3 figure in that column is flattering.
* The test set was looked at in four rounds of development, so its score may be a little optimistic. It was frozen after the fourth.

| Class | Precision | Recall | F1 | Headlines |
|---|---|---|---|---|
| Bearish | 71.9% | 79.3% | 75.4% | 29 |
| Neutral | 78.6% | 57.9% | 66.7% | 38 |
| Bullish | 51.7% | 68.2% | 58.8% | 22 |

Confusion matrix (rows are the human labels, columns the model's answer):

|  | Bearish | Neutral | Bullish |
|---|---|---|---|
| **Bearish** | 23 | 3 | 3 |
| **Neutral** | 5 | 22 | 11 |
| **Bullish** | 4 | 3 | 15 |

Training used 318 oil texts, 60 project headlines and 2,100 general finance texts at a lower weight. Five-fold cross-validated accuracy during model choice was 79.1%.
