# Viva questions

50 questions with short answers. Every number comes from [MODEL_PERFORMANCE.md](MODEL_PERFORMANCE.md) or [DATA_SOURCES.md](DATA_SOURCES.md).

## The project

**1. What does the project do?**
It forecasts crude oil as a range of outcomes, reads oil news for risk and direction, simulates scenarios, and converts the result to a 30-day petrol and diesel forecast and to import costs in India. It helps transport firms, importers and planners prepare for the likely range instead of one guess. The fuel forecast is what crude would justify. Oil companies decide when the pump price changes.

**2. What is new compared with a normal price predictor?**
It forecasts the odds and not only the price, tests those odds on unseen years, separates the tone of news from its effect on oil, and carries the result to a litre of petrol.

**3. Does it predict oil prices accurately?**
The price itself is not predictable to a useful degree. Our 30-day error is $10.14 a barrel and assuming no change gives $10.11. What we can predict better than a fixed guess is how far the price may move.

**4. Then why is it useful?**
A buyer has to prepare for a range. On unseen data 95.8% of outcomes fell inside our 95% range, and the width reacts to the market.

**5. What changed from the previous version?**
The interface was rebuilt, invented fallback prices were removed, the ranges are no longer calibrated on test data, the tax figures were corrected, and the news model is trained and tested on independent labels.

## Data

**6. Where does the data come from?**
Yahoo Finance for 13 market series, Google News for headlines, the Geopolitical Risk index, and dated tables from the EIA and PPAC.

**7. How much data trains the 30-day models?**
4,622 trading days from July 2008 to November 2026 for the released models. The tested ones used 3,767 days, up to 2023.

**8. Why start in 2008?**
Oil's implied volatility index (OVX) begins in May 2007, and some features need a year of history.

**9. What did you do about the negative price in April 2020?**
WTI closed at −$37.63 on 20 April 2020. A log return is undefined there, so we carried the previous close forward and we say so.

**10. Is the live data really live?**
Prices are downloaded when the app starts and renewed every hour. If a download fails, the last real values are shown and marked. Nothing is invented.

**11. What is stationarity, and why does it matter?**
A stationary series has a stable average and spread. Prices fail that test (ADF p = 0.051, KPSS p = 0.01) and returns pass, so the models learn returns.

## Features and leakage

**12. What are the 38 features?**
Momentum, technical, trend, volatility, oil-market, cross-market, geopolitical and calendar signals.

**13. What is data leakage?**
Using information in training or features that would not have been known at the time. It makes tests look good and fail in use.

**14. How do you prevent it?**
Late markets are lagged a day, the risk index 7 days and consumer prices 2 months. Training stops 30 days before each test period. An automated test multiplies future prices by 1.9 and checks that no earlier feature changes.

**15. Why the 30-day gap?**
A training day's answer is the price 30 days later. Without the gap, that answer would lie inside the test period.

**16. Why not shuffle the data as usual?**
Shuffling lets a model learn from days after the ones it is tested on. Time series must be split in order.

**17. Which feature matters most?**
Oil's implied volatility, OVX. Its rank correlation with the size of the next 20-day move is 0.24. No feature has more than 0.13 with the direction.

## Models

**18. Which models did you compare?**
For the price: ridge, elastic net, random forest, extra trees, XGBoost, LightGBM, LSTM, stacked LSTM, attention LSTM, GRU, temporal CNN, Transformer, ARIMA, drift and a moving average. For the range: HAR, HAR with implied volatility, GARCH, EWMA, LightGBM and four quantile networks.

**19. What is a random walk?**
A process whose best forecast is its last value. For oil it means "tomorrow's price is today's price".

**20. Why is it so hard to beat?**
Futures prices already contain what traders know. What moves them next is news, which is unknown by definition.

**21. How does an LSTM work?**
It reads the days in order and keeps a memory. Three gates decide what to forget, what to add and what to output, which lets it carry information over many steps.

**22. What does attention add?**
It scores each of the 40 days and averages the memory states by those scores, so an important day two weeks ago is not lost. The scores are shown in the Model Lab.

**23. And the Transformer?**
Every day looks at every other day directly through self-attention, without reading in order. Ours is small, 18,590 parameters, because we have few independent examples.

**24. Why not a bigger network?**
4,600 days hold only about 150 separate 30-day periods. A bigger network would memorise them.

**25. How does the ensemble combine models?**
A regression on out-of-sample forecasts finds weights that cannot be negative and are pulled towards zero. They are 5.5% for the attention LSTM, 5.4% for ridge, 4.2% for the Transformer and 85% for "no change".

**26. Why did the tree models get no weight?**
Their scores on the development folds were 1.7 to 2.8% worse than "no change", so they were left out.

**27. Is the jagged forecast line a prediction for each day?**
No. It is one simulated path, built from real past daily moves and tied to our forecast for day 30. The model's own estimate is a nearly straight line, because it averages over every possible future. The path shows what such a month could look like, and no score uses it. The forecast is the range and the end point.

**28. What is HAR?**
A regression that predicts volatility from volatility over the last 5, 20 and 60 days. We add implied volatility from oil and equity options.

**29. Why did a five-input regression beat neural networks?**
Volatility depends smoothly on recent and implied volatility, and there is little data. On development data HAR scored 0.950, against 0.974 for the best network and 0.965 for the best after tuning.

**30. What is Optuna?**
A library that chooses the next settings to try from earlier results and stops weak trials early. We ran 120 trials.

**31. How do you get from volatility to a price range?**
Past returns divided by their predicted volatility have a stable shape. We take its quantiles, multiply by today's volatility and add the centre. No normal distribution is assumed.

**32. How does the 3-year model work?**
Extra Trees on 13 monthly features such as distance from long-run real prices, averaged half and half with "no change". The range comes from its real past errors.

**33. What stops overfitting?**
Small models, dropout, weight decay, early stopping, a penalised ensemble, and choices made only on development folds. On the test period all three members lose the edge they had in training, which is why their weight is small.

## Evaluation

**34. What is your accuracy?**
Price accuracy is 98.2% one day ahead and 95.1% seven days ahead on the final test. That is 100% minus the average error. At 30 days it is 91.1%. For news, 67.4% of 89 independent headlines. On the validation years the LSTM scores 98.0% and 94.6%, the risk-aware LSTM 97.9% and 94.5%, and the random forest 98.0% and 94.5% at one and seven days. The Model accuracy page lists every model.

**35. Does 98% mean the model is right 98% of the time?**
No. It means the forecast missed the price by about 2% on average. A forecast that says "no change" also scores 98.2%, because oil moves slowly from one day to the next. We show both, so the number is not mistaken for skill.

**36. MAE, RMSE or MAPE?**
MAE is the average miss in dollars. RMSE punishes large misses more. MAPE is in percent, so different price levels can be compared.

**37. Why is R² near zero?**
We compute it on price changes. On price levels it would be close to 1 even for "no change", which misleads.

**38. What is coverage?**
The share of outcomes inside a range. A good 80% range holds 80% of them. Ours held 85% over all 30 days, slightly wide, and 72% at one day, too narrow.

**39. What is the Winkler score?**
The width of the range plus a penalty for each miss. It rewards ranges that are narrow and still hold. Ours is 35.1 against 36.6 for a constant width.

**40. What does the Diebold-Mariano test say?**
Whether two forecasts differ by more than chance. Ours against "no change" gives p = 0.73, a tie. The previous version was significantly worse, p = 0.03.

**41. You got 64.8% direction at 30 days. Isn't that good?**
Be careful. The 826 forecasts overlap and hold only 27 separate periods. Always saying "down" scored 53.9%. It is a hint that needs more years.

**42. How did it do in crises?**
Badly, like every model of past prices. After COVID struck no day stayed inside the 95% range, and after the 2026 Hormuz disruption only 13% did. The 2023 OPEC+ cut was covered.

## News

**43. What is FinBERT?**
BERT, a Transformer language model, trained further on financial text to recognise positive, negative and neutral tone.

**44. Why is tone not enough?**
"Refinery bombed" is negative, but it raises oil prices. On our supply-shock headlines tone alone was right 50% of the time and our model 82%, in cross-validation.

**45. How is your news model trained?**
FinBERT turns a headline into 768 numbers. Logistic regression on those, the tone and five vocabulary signals gives bullish, neutral or bearish.

**46. Is it much better than FinBERT alone?**
On the independent set only a little: 67.4% against 65.2%, well inside the margin of error. Against the previous version the gain is significant, p = 0.047.

**47. How is the risk score calculated?**
A stated formula: 25% tone, 40% risk vocabulary and 35% severity of the event. The index averages headlines, and each loses half its weight every 36 hours. It is a rule and not a learned probability.

## India and scenarios

**48. How do you get from dollars a barrel to rupees a litre?**
Multiply by the exchange rate, divide by 158.987 litres, add refining and margin, excise and commission, then VAT. For the published Delhi price this gives ₹102.12 exactly.

**49. Is a scenario a prediction?**
No. It takes a size of shock and an elasticity of 0.24 from published research, and works out the price that balances the market. Both can be changed.

**50. What would you do next?**
Add weekly inventories and the futures curve, collect scored headlines until there is enough history to test whether news improves the range, and have two people label several hundred oil headlines.
