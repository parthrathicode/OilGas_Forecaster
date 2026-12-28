# Architecture

One Python process serves both the data and the interface on one local address. Nothing runs in the cloud.

```mermaid
flowchart LR
  subgraph Sources
    Y[Yahoo Finance<br/>13 series]
    G[Geopolitical Risk index]
    N[Google News RSS<br/>4 searches]
    R[Dated reference files<br/>EIA, PPAC, CPI]
  end
  subgraph Python
    C[Clean and align<br/>market_data.py]
    F[38 features<br/>features.py]
    S[30-day engine<br/>forecasting/shortterm.py]
    V[Range model<br/>forecasting/volatility.py]
    L[3-year engine<br/>forecasting/longterm.py]
    B[FinBERT + impact head<br/>nlp_scorer.py]
    P[Platform<br/>service.py]
    X[Scenarios, India<br/>scenario.py, india_data.py]
    A[Analyst<br/>chatbot.py]
    W[FastAPI<br/>server.py]
  end
  U[React interface<br/>frontend/dist]
  Y --> C --> F --> S --> P
  G --> F
  F --> V --> S
  C --> L --> P
  R --> L
  R --> X
  N --> B --> P
  P --> X --> W
  P --> A --> W
  P --> W --> U
```

## The eight stages

| Stage | Code | Output |
|---|---|---|
| 1. Market data | `market_data.py` | 13 daily series, checked for gaps, duplicates and impossible values |
| 2. Preprocessing | `features.py` | 38 features a day, each using only what was known that day |
| 3. News reading | `news_feed.py`, `nlp_scorer.py`, `nlp_entities.py` | Tone, effect on oil, event, places and risk for each headline |
| 4. Risk | `news_feed.py`, `market_data.py` | News risk index (time-weighted) and market risk (percentile of implied volatility) |
| 5. Models | `forecasting/shortterm.py`, `networks.py` | Three forecasts of the next 30 days |
| 6. Ensemble | `forecasting/shortterm.py` | Weighted with "no change", which keeps 85% |
| 7. Forecast | `forecasting/volatility.py`, `longterm.py` | Ranges to 30 days and to 36 months |
| 8. India | `india_data.py`, `scenario.py` | Rupees a litre, import bill, scenarios |

News risk is **not** an input to the price models. There is no archive of scored headlines to train on, so linking them would be a guess. The user can set the risk level by hand on the forecast page, and it then replaces implied volatility.

## Start-up

The window opens in about three seconds, before the models are ready, and shows real progress.

1. The stored real snapshot is read, so there is always something to show.
2. Trained models are loaded from `artifacts/models` and the forecast is computed.
3. FinBERT is loaded.
4. In the background, 13 live series are downloaded in parallel. When they are ready, prices, features and forecasts are swapped in together.
5. Headlines are fetched and scored.

Prices are renewed hourly and news every 30 minutes. If a download fails, that series uses its last stored real values and the interface says "partly stored". No price is ever invented.

On the development laptop (no GPU) the server answered after 2.8 seconds, forecasts were ready after 7 to 8 and news after 16.

## API

Interactive documentation is at `/api/docs` while the platform runs.

| Address | Returns |
|---|---|
| `GET /api/status` | Progress, live or offline, data dates |
| `GET /api/overview`, `/api/context` | Dashboard figures, regimes, related markets |
| `GET /api/candles/{wti or brent}` | Daily bars and indicators |
| `GET /api/forecast/short?risk=0.8`, `/api/forecast/long` | Forecasts with ranges |
| `GET /api/news`, `POST /api/news/analyze` | Scored feed, one headline |
| `GET /api/map`, `/api/india` | Map layers, fuel prices |
| `GET /api/scenario/config`, `POST /api/scenario` | Controls and presets, one simulation |
| `GET /api/lab/{short, long, nlp, accuracy or data}` | Everything behind Model accuracy and the Model Lab |
| `POST /api/chat` | Analyst answer |
| `POST /api/mode`, `/api/refresh` | Offline switch, refresh now |

## Folders

```text
run.bat                    one-click start
requirements.txt           packages to run it          requirements-dev.txt  tests and training
src/
  server.py                web server and API
  service.py               start-up, caching, everything the pages ask for
  market_data.py           downloads, cleaning, stored snapshot
  features.py              38 features
  news_feed.py             fetch, merge duplicates, weigh by age, group stories
  nlp_scorer.py            FinBERT, impact head, risk score, word explanations
  nlp_entities.py          places, organisations, event types
  scenario.py              what-if engine
  india_data.py            barrel to litre
  chatbot.py               analyst
  forecasting/             engines, networks, metrics, protocol, simulated paths, and the previous version for comparison
  training/                scripts that produce every result in artifacts/
frontend/
  src/                     React and TypeScript source
  dist/                    built interface, served as is
data/
  snapshot/                last bundled real download, used offline
  reference/               dated tables with sources
  training/                frozen table the models were trained on
  labelled/                headlines labelled by people
artifacts/                 trained models and evaluation results
tests/                     automated tests
docs/                      these documents
```

## Choices worth explaining

* **FastAPI and React instead of Streamlit.** Streamlit reruns the script on every click, which rules out page transitions, a presentation mode and fast sliders. The built interface is included, so nobody needs Node.js to run it.
* **One process, one port.** Fewer things can fail in front of an audience.
* **Models are trained ahead of time.** Starting the app never trains anything, so results are the same on every computer.
* **The previous models are kept** in `forecasting/baseline_v3*.py`, only to make the before-and-after comparison repeatable.

## Safety

* The server listens on `127.0.0.1` only and refuses other host names.
* Every input has a type and a limit. Scenario values are clipped to their range.
* Links from news feeds must be `http` or `https`. Text from feeds is shown as text, never as HTML.
* A content security policy blocks scripts from anywhere else.
* The optional Gemini key is read from the environment or a git-ignored `.env` file. It never reaches the browser or the log.
