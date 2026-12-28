# Presentation guide

20 slides, 10 minutes, with live charts. The slides are at **Presentation** in the menu, or `http://127.0.0.1:8600/present`.

## The evening before

1. Start `run.bat` once with internet, so FinBERT and fresh prices are stored.
2. Turn on **Offline demo** in the top bar and open every page once.
3. Set the projector to 1920 × 1080 and the browser zoom to 100%.
4. Practise with the timer: press **N** on the slides.

## Ten minutes before

1. Run `run.bat`. If the room has no reliable internet, run `run.bat --offline`.
2. Open the presentation, press **F** for full screen, then **Home**.

## Keys

| Key | Action |
|---|---|
| → or Space or Page Down | Next |
| ← or Page Up | Back |
| Home, End | First, last |
| F | Full screen |
| O | All slides, click to jump |
| N | Speaker notes and timer |
| Esc | Close the panel or leave full screen |

## The script

Numbers marked **[screen]** change with the market. Read them from the slide.

| Slide | Seconds | Say | Do |
|---|---|---|---|
| 1. Introduction | 20 | "This is GeoCognitive. The white line is five years of real oil prices. The blue shape is our forecast. It widens on purpose, because oil has one price today and a range of futures." | Let the entrance play |
| 2. Problem | 25 | "Oil jumps without warning. Since August 2023, 29% of 30-day periods ended more than 10% away from where they started. One predicted price hides that." | Point at spring 2026 |
| 3. Motivation | 25 | "India imports 89% of its crude. Every extra dollar a barrel, held for a year, costs the country about 16,900 crore rupees **[screen]**." | Read the last figure slowly |
| 4. Objectives | 25 | "We set six objectives, and each has a test it could fail." | Read two rows |
| 5. Data | 20 | "All sources are free and public. Green dots refresh by themselves. The others carry their date." | |
| 6. Preprocessing | 25 | "Prices wander, so we learn from returns. We leave a 30-day gap between learning and testing, so no answer leaks into the training." | Left chart, then right |
| 7. Features | 25 | "38 signals. They say more about how far the price will move than which way. That finding shaped the whole design." | Compare blue with amber |
| 8. Architecture | 30 | "Eight stages, from market data to the petrol pump, in one program on this laptop." | Click one circle |
| 9. Models | 40 | "We compared 15 models. On the development years only an attention LSTM beat the simplest guess, 'no change', and by just 0.14%. So the ensemble gives the models 15% of the weight and 'no change' the rest." | Switch to the Transformer |
| 10. News | 45 | "Bad news is often good for the oil price. The tone here is negative, but the effect on oil is bullish. Blue words pushed the answer." | Press the ceasefire example |
| 11. Live market | 20 | "These are today's prices." | Point at Live or Offline |
| 12. Short term | 45 | "Green is what we predicted a day earlier, white is what happened. Ahead is our 80% range for 30 trading days **[screen]**. The line inside it is one simulated path to our forecast, not a day-by-day prediction." | Turn on "More paths" |
| 13. Long term | 25 | "Three years ahead the range is the message. Nobody forecasts that precisely, and we show it." | |
| 14. Evaluation | 45 | "Our price forecast only ties with 'no change'. The old version lost to it. What we gained is an honest range: 95.8% of outcomes fell inside the 95% range on data the models never saw." | Table first, then the calibration chart |
| 15. Scenarios | 45 | "What if half of the oil still passing Hormuz stops? Oil rises about 12%, petrol about 8% **[screen]**. This is an assumption with a published elasticity, not a prediction." | Hormuz, then OPEC+, then rupee |
| 16. India | 35 | "Half of the pump price is crude. Taxes stay almost fixed. So a 10-dollar rise adds about 7 rupees a litre." | Drag the slider to 120 |
| 17. Analyst | 40 | "The analyst answers from the numbers on these pages, and it works without internet." | Type *Will oil hit $100?* |
| 18. Limitations | 30 | "It cannot see shocks. After COVID struck, no day stayed inside our range." | |
| 19. Future | 15 | "Weekly inventories are the first thing we would add." | |
| 20. Conclusion | 20 | "Nobody can name next month's oil price. We can say how wide the range is, what pushes it, and what it would cost a household." | Stop there |
| **Total** | **600** | | |

## If there are five minutes

Show slides 1, 2, 9, 10, 12, 14, 15 and 20. Together they take under five minutes.

## Live demo route (3 minutes)

For after the slides, or in place of them.

1. **Start page.** Move the pointer along the hero chart.
2. **Dashboard.** Switch to Brent, turn on Bollinger bands.
3. **30-day forecast.** Turn on "Each model", then move the risk control and watch the range widen.
4. **News risk.** Paste a headline that somebody in the room suggests.
5. **World map.** Press "Replay flows" and watch Hormuz shrink in 2026.
6. **Scenarios.** Press "Strait of Hormuz disruption", then change the elasticity.
7. **Model accuracy.** Show every model side by side.
8. **Model Lab.** Open "Stress tests" and show where the model failed.

## If something goes wrong

| Problem | Do this |
|---|---|
| The internet drops | Turn on "Offline demo" in the footer. The same slides run on stored real data |
| A chart does not draw | Press ← then → |
| The browser closes | Open `http://127.0.0.1:8600/present?slide=12` with the slide you need |
| The console window closes | Run `run.bat` again. It is back in a few seconds |

## Do not say

* "Our model is 98% accurate." That number measures how slowly oil moves.
* "The line shows which days oil will rise." It is one simulated path. The forecast is the range and the end point.
* "The model predicts wars." It reads them after they are reported.
* "The scenario shows what will happen." It shows what a stated assumption implies.
* "We beat the market." The tests say we tie with "no change".
