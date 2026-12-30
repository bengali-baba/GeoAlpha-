# GeoAlpha — Geopolitical Event Research Engine

GeoAlpha is a reproducible Python research project for studying how geopolitical and major political events coincide with movements in financial markets.

It provides:
- A curated event dataset with explicit event dates, categories, severity labels and descriptions.
- Market data retrieval through `yfinance`.
- Event-window and benchmark-adjusted return analysis.
- Pre-event versus post-event volatility comparisons.
- Cross-asset and event-category summaries.
- Confidence intervals, one-sample tests and false-discovery-rate adjustment.
- A simple historical placebo-date diagnostic.
- CSV outputs, charts and a plain-text research report.

## Important research limitation

The included event list is a small starter dataset, not a statistically representative sample. Results are descriptive research outputs, not evidence of causality, a validated trading strategy, or investment advice. Event windows can overlap, events may be anticipated by markets, and market reactions are affected by many simultaneous factors. P-values and placebo diagnostics should be interpreted cautiously, especially with few events.

## Project structure

```text
GeoAlpha/
├── data/
│   └── events.csv
├── outputs/                 # Generated automatically
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── event_study.py
│   ├── statistical_analysis.py
│   ├── cross_asset_analysis.py
│   ├── geopolitical_alpha.py
│   ├── robustness.py
│   └── reporting.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

macOS/Linux:
```bash
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Event data

Edit `data/events.csv` to add or correct events. Dates should use `YYYY-MM-DD`. Severity is a subjective ordinal label from 1 (lower) to 5 (higher); it is not a measured market-impact score. Use reliable sources to verify event dates and descriptions before adding events.

## Outputs

The program writes files to `outputs/`:
- `daily_prices.csv`
- `daily_returns.csv`
- `event_study_results.csv`
- `event_summary.csv`
- `category_summary.csv`
- `cross_asset_summary.csv`
- `event_impact_matrix.csv`
- `asset_statistics.csv`
- `volatility_summary.csv`
- `stress_index.csv`
- `stress_response.csv`
- `placebo_diagnostics.csv`
- `sensitivity_analysis.csv`
- `event_impact_chart.png`
- `stress_index_chart.png`
- `research_summary.txt`

## Method overview

1. Download adjusted daily closing prices for the configured assets.
2. Calculate daily percentage returns.
3. For each event and asset, calculate cumulative event-window return.
4. Compare the asset return with the selected benchmark over the same dates to obtain a simple benchmark-adjusted return.
5. Compare annualized volatility in pre-event and post-event windows.
6. Summarize results by asset and event category.
7. Run descriptive statistical diagnostics and a simple placebo-date comparison.
8. Generate outputs and a research summary.

The benchmark-adjusted measure is a simple return difference, not a factor-model abnormal return. The placebo diagnostic samples dates from the available return history and is intended as a rough reference only.
