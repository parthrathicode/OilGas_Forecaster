# Data sources

Everything is free and public. Each figure in the app is one of four kinds.

| Kind | Meaning | How the app marks it |
|---|---|---|
| **Live** | Downloaded while the app runs | Green dot with the date |
| **Stored** | The last real download, used offline or when a download fails | "Offline demo" bar, or "partly stored" |
| **Dated** | A published table with its own date | Date beside the figure |
| **Estimated or assumed** | Calculated here, or chosen by the user | "Estimate", "assumption" or "scenario" |

No price is ever made up to fill a gap.

## Live

| Source | What | From | Renewed |
|---|---|---|---|
| [Yahoo Finance](https://finance.yahoo.com/) | WTI and Brent futures (open, high, low, close, volume); OVX, USD/INR, dollar index, gold, natural gas, heating oil, gasoline, copper, S&P 500, VIX, energy shares | 2000, or when the series begins | Hourly |
| [Google News](https://news.google.com/) RSS | Headlines from four searches about oil, OPEC, geopolitics and India | Last days | Every 30 minutes |
| [Geopolitical Risk index](https://www.matteoiacoviello.com/gpr.htm), Caldara and Iacoviello | Daily count of risk words in ten newspapers | 1985 | Weekly |

Only headlines and links are stored, not articles.

## Dated tables

| What | Date | Source |
|---|---|---|
| World oil supply, flows through eight sea passages | 2Q 2025 to 3Q 2026 | [EIA Short-Term Energy Outlook, energy security data](https://www.eia.gov/outlooks/steo/report/energysecurity/article.php) |
| Crude production by country | 2025 | EIA, via [World Oil Monitor](https://worldoilmonitor.com/production) |
| Crude imports by country | 2025 | [Columbia University, Center on Global Energy Policy](https://www.energypolicy.columbia.edu/where-china-gets-its-oil-crude-imports-in-2025-reveal-stockpiling-and-changing-fortunes-of-certain-suppliers-including-those-sanctioned/) for China, [APPO](https://apposecretariat.org/?p=8790) for others |
| Delhi pump price and its parts | In force since 1 October 2026, confirmed 24 December 2026 | [PPAC](https://ppac.gov.in/), as reported by [economyandyou.in](https://economyandyou.in/briefs/2026-10-crude-to-pump/), [petroeyes.com](https://petroeyes.com/countries/ind/), [bharatquests.com](https://bharatquests.com/context/who-decides-petrol-diesel-prices-india) |
| Indian crude basket | 23 December 2026 | [PPAC](https://ppac.gov.in/prices/international-prices-of-crude-oil) |
| India's imports, bill and dependence | 2025-26, provisional | PPAC, via petroeyes.com |
| India's suppliers | November 2026 | Kpler, as reported by [aliceblueonline.com](https://aliceblueonline.com/blog/india-crude-oil-imports-november-2026) |
| Yearly crude and pump prices since 2013-14 | Yearly | PPAC, via economyandyou.in |
| WTI spot since 1986 | Up to the start of the futures series | EIA, via [datahub.io](https://datahub.io/core/oil-prices) |
| US consumer prices | Monthly | BLS, via [datahub.io](https://datahub.io/core/cpi-us) |
| Map outlines | | [Natural Earth](https://www.naturalearthdata.com/), public domain |

Some Indian figures come from sites that repeat PPAC and not from PPAC itself. The Delhi price was checked by adding its parts: they give the published ₹102.12 and ₹95.20 exactly.

## Labelled headlines

| Set | Size | Use |
|---|---|---|
| [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT licence), oil items of the training part | 318 | Training |
| Same set, general finance items | 2,100 | Training at a lower weight |
| Same set, oil items of the **validation** part | 89 | Independent test |
| Headlines written for this project | 60 | Training. Their score is from cross-validation only |

The labels rate how the market would read a text. That is close to "good or bad for the oil price", but not the same thing.

## Quality checks

| Check | Result |
|---|---|
| Impossible values | 1 WTI price (−$37.63 on 20 April 2020), replaced by the previous close |
| Missing values | 1 in USD/INR, skipped |
| Price is stationary | No (ADF p = 0.051, KPSS p = 0.01) |
| Returns are stationary | Yes |

The Model Lab repeats these checks on the current data under "Data".

## Not available

* **Weekly US oil inventories (EIA)** and **FRED** could not be downloaded while this was built. They are left out and not imitated.
* **Yahoo Finance** is free for personal use, unofficial and sometimes delayed.
* **Futures bars** are for the nearest contract, so there is a small jump at each monthly roll.
