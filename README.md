# GeoCognitive · Energy Intelligence Platform

**Where is crude oil heading, and what does it mean for India?** The platform reads live market data
and news with AI models and turns them into a 30-day price forecast with a risk range, a 3-year
outlook, a news-risk index, and the impact on Indian petrol and diesel prices.

```text
1 · INPUT                      2 · AI MODELS                          3 · OUTPUT
Live prices (WTI, Brent,  →    FinBERT + domain signals (news)   →    30-day forecast + risk range
OVX, USD/INR) + news           LSTMs + pattern-matching ensemble      3-year outlook (fan chart)
headlines (Google News)        Multi-horizon XGBoost                  News-risk index, fuel-price impact
```

---

## Pages

| Page | What you can do |
|---|---|
| **Overview** | The 15-second story: how it works, today's price, 30-day forecast, forecast accuracy, news risk and petrol estimate, with the forecast chart (actual vs predicted, then the next 30 days) and today's headlines. |
| **News & Risk** | Scored headlines with direction and risk, a risk gauge, risk drivers, and an analyzer for any headline you type (with one-click examples). |
| **30-day Forecast** | Switch between the price-only and risk-aware LSTM; drive risk from the news, the options market (OVX) or your own value and watch the range respond. A **predicted vs actual** panel shows every out-of-sample forecast (1, 7 or 30 days ahead) against what really happened, with its accuracy. CSV export. |
| **3-year Outlook** | Fan chart from the multi-horizon XGBoost model, plus cross-validated predicted vs actual (1–12 months ahead) with accuracy. |
| **Scenario Lab** | Presets (OPEC+ cut, Hormuz crisis, recession, supply glut) and sliders for supply, demand, risk and the rupee, with the effect on prices, fuel and India's import bill. |
| **India Impact** | Price build-up from crude to pump, pass-through sensitivities, 30-day fuel-cost outlook, crude × rupee heatmap. |
| **Models & Accuracy** | Every model's architecture, leaderboard against benchmarks, and per-model diagnostics: training curves, error and direction by horizon, forecast-vs-actual, error distributions, calibration, feature importance, NLP confusion matrices / F1 / ROC, and backtests incl. crisis stress tests. CSV export. |
| **AI Analyst** | Chat grounded in the live numbers; paste a headline to score it. Offline by default, Gemini optional. |

---

## Architecture

```text
OilGas_Forecaster/
├── .streamlit/config.toml     # Theme (secrets.toml here is git-ignored)
├── run.bat                    # One-click launcher for Windows
├── requirements.txt
├── tests/test_platform.py     # Offline tests (unittest, no network)
└── src/
    ├── dashboard.py           # Entry: navigation, boot screen, sidebar, error boundary
    ├── config.py              # Constants, env vars / secrets, logging
    ├── core.py                # Service layer: caching, background warm-up, context assembly
    ├── ui.py                  # Design system: tokens, CSS, components, chart styling
    ├── nav.py                 # Page registry for cross-page links
    ├── views/                 # One module per page
    │   ├── overview.py  news.py  forecast.py  outlook.py
    │   └── scenarios.py  india.py  models.py  assistant.py
    ├── market_data.py         # Parallel Yahoo Finance downloads, validation, offline fallbacks
    ├── news_feed.py           # Parallel RSS ingestion with retry, link sanitising, batch scoring
    ├── nlp_scorer.py          # FinBERT + energy-domain risk scorer, input cleaning
    ├── price_predictor.py     # Price-only and risk-aware (quantile) LSTMs + pattern-matching ensemble
    ├── longterm_predictor.py  # Direct multi-horizon XGBoost with skill-weighted shrinkage
    ├── backtester.py          # Walk-forward validation and crisis stress tests
    ├── model_report.py        # Derived accuracy metrics, leaderboard, CSV export
    ├── nlp_benchmark.py       # 60-headline labelled benchmark for the news engine
    ├── india_data.py          # Rupee conversion and retail fuel price model
    └── chatbot.py             # AI analyst (built-in rules or Gemini)
```

**Engineering notes**

- **Fast startup.** Price series and news feeds download in parallel; FinBERT loads in a background
  thread meanwhile. Models are cached on disk (atomic writes) and retrain only when a new trading day
  arrives. Each boot step's timing is logged.
- **No redundant work.** Data and models are shared read-only across sessions; the page context is
  built once per data refresh; the Models page renders only the selected section.
- **Validation & errors.** Price inputs, risk scores, headlines (300 chars) and chat messages
  (500 chars) are validated; RSS links must be http(s). Every page runs inside an error boundary that
  logs the exception and shows a friendly retry message.
- **Secrets.** `GEMINI_API_KEY` is read from the environment or `.streamlit/secrets.toml`, sent in a
  request header, and never logged.

No database or authentication layer is included: the app has no user data to store, and adding one
would be complexity without benefit.

---

## Getting started

### Option A – one click (Windows)

Double-click **`run.bat`**. On first run it creates a virtual environment and installs the
dependencies (a few minutes), then opens the dashboard in your browser.

### Option B – manual

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run src/dashboard.py
```

Run from the project root so `.streamlit/config.toml` is applied. The app opens at
<http://localhost:8501>. The first launch downloads FinBERT (~420 MB, cached afterwards) and trains
the models (about a minute); later launches take ~15 seconds.

### Tests

```bash
python -m unittest discover -s tests -v
```

### Configuration (optional)

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Use Google Gemini for the AI Analyst (otherwise the built-in analyst runs offline) |
| `GEMINI_MODEL` | Gemini model id, default `gemini-2.5-flash` |
| `LOG_LEVEL` | `DEBUG`, `INFO` (default) or `WARNING` |

---

## Methodology

- **No look-ahead.** Every accuracy number comes from data the models never saw: walk-forward tests
  train on the first 80% of history; crisis tests train on data up to the day before each event.
- **Accuracy.** Reported as 100% − MAPE on unseen data, for every horizon. On the 2023–2026 hold-out the
  30-day forecasts are about 98% accurate one day ahead, 95% a week ahead and 91% a month ahead.
- **Honest benchmarks.** Oil is close to a random walk, so each model is compared with a naive
  "no change" forecast and reported as *skill vs naive*.
- **Pattern ensemble.** On its own an LSTM trained on squared error predicts the *average* move, which
  for oil is close to zero, so it draws a nearly flat line. Each forecast is blended 50/50 with an
  analogue model that finds the 12 most similar 30-day price patterns since 2010 (matched on shape,
  using only data available on the forecast date) and averages what happened next. This gives the
  path a realistic rhythm at almost no cost in accuracy, and every backtest scores the blended path.
- **Calibrated uncertainty.** The risk-aware LSTM learns its own 10th/50th/90th percentiles; its 80%
  range contains roughly 80% of real outcomes on unseen data.
- **Data cleaning.** The 20-Apr-2020 negative WTI settlement (a contract-expiry anomaly) is replaced
  with the prior close.
- **Offline-safe.** If Yahoo Finance or Google News is unreachable, clearly labelled substitutes are
  used instead of crashing.
- **India estimates** are cost-based approximations of the Delhi price build-up; actual pump prices
  are administered.

---

## Disclaimer

For research and educational purposes only. Not investment advice.
