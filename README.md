# GeoCognitive: Energy Intelligence Platform

GeoCognitive reads markets and news, forecasts crude oil with a tested range of outcomes, and works out what each price means at an Indian petrol pump.

**What it helps with.** India imports most of its crude, so a jump in the oil price ends up in fuel bills. Drivers and transport firms can see where petrol and diesel could go in 30 trading days, importers can plan for the likely swing, and planners can test a closed strait or a weaker rupee.

Oil has one price today and a range of futures. Most student forecasters draw a single line and call it accurate. This one shows the range, says how often the range has held on years the models never saw, and says plainly where it fails.

## Start it

Double-click **`run.bat`**. The first start creates a virtual environment and installs the packages, which takes a few minutes. After that the browser opens by itself.

```powershell
.\run.bat                 # live data
.\run.bat --offline       # stored real data only, for a room without internet
```

You need Windows and Python 3.11. You do not need a GPU, Node.js or any paid key. Details and fixes are in [docs/INSTALLATION.md](docs/INSTALLATION.md).

## What is inside

| Page | What it does |
|---|---|
| **Dashboard** | Live prices and where they come from, petrol and diesel forecast, candlesticks with indicators, the 30-day range, news risk and market regime |
| **30-day forecast** | Actual against predicted, then a simulated path inside the 80% and 95% ranges, each model's own path, odds of large moves, track record |
| **3-year outlook** | Monthly path to 36 months with its range, and what was forecast in the past against what happened |
| **News risk** | Up to 40 current headlines read for tone, effect on oil, event, places and risk, plus a box to try any headline |
| **World map** | Producers, importers, sea routes, eight sea passages by quarter, news placed where it happens |
| **Scenarios** | 13 controls and 7 ready stories, from a closed Strait of Hormuz to a weak rupee |
| **India impact** | 30-day petrol and diesel forecast, then from dollars a barrel to rupees a litre: taxes, margins, import bill, fuel calculator |
| **Model accuracy** | What each of the 19 price models does and how it scored, plus the range, news and 3-year models |
| **Model Lab** | Every model's design, scores, errors, explanations, stress tests and data checks |
| **Analyst** | Answers questions from the platform's own numbers. Works without internet. Gemini is optional |
| **Presentation** | 20 slides with live charts, keyboard control, speaker notes and a timer |

## Results in one table

Scored on 855 trading days (4 August 2023 to 28 December 2026) that no modelling choice was based on.

| Measure | Previous version | This version | Simple benchmark |
|---|---|---|---|
| Average miss (RMSE), 30 days | $10.44 | **$10.14** | $10.11 (no change) |
| Average miss (RMSE), 1 day | $2.13 | $2.15 | $2.15 (no change) |
| Outcomes inside the 95% range | not offered | **95.8%** | 95% is ideal |
| Range score (Winkler), 30 days, lower is better | 36.85 | **35.09** | 36.63 (constant width) |
| Headlines read correctly, independent labels | 52.8% | **67.4%** | 42.7% (always the commonest) |

**The price forecast does not beat "no change".** None of the 15 models tried beat it by a margin that matters. What improved is the range around the price and the reading of news. The full tables, including the results that got worse, are in [docs/MODEL_PERFORMANCE.md](docs/MODEL_PERFORMANCE.md).

## Documents

| File | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, start-up, API, folder map |
| [MODEL_METHODOLOGY.md](docs/MODEL_METHODOLOGY.md) | Formulas, features, settings, validation |
| [MODEL_PERFORMANCE.md](docs/MODEL_PERFORMANCE.md) | All results, before and after |
| [DATA_SOURCES.md](docs/DATA_SOURCES.md) | Every source, its date, and what is live, stored or estimated |
| [INSTALLATION.md](docs/INSTALLATION.md) | Set-up, options, troubleshooting |
| [PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md) | A 10-minute script and a live demo route |
| [VIVA_QUESTIONS.md](docs/VIVA_QUESTIONS.md) | 50 questions with answers |

## Test it

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests
```

The tests need no internet. They change future prices and check that no past feature moves, recompute the published scores from the stored forecasts, rebuild the published pump price, and call every page's data.

## Limits

* It cannot see shocks coming. When Hormuz flows collapsed in 2026, only 13% of the next 30 days stayed inside the 95% range.
* The one-day 80% range is too narrow: it held 72% of the time.
* The independent news test has 89 headlines, so true accuracy lies between 58% and 77%.
* Scenario prices rest on a published elasticity. They are assumptions, not learned results.
* Weekly oil inventories are missing, because the source could not be reached while building this.

This is a study project and not investment advice.
