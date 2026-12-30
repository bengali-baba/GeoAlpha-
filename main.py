from pathlib import Path
import sys
import pandas as pd

from src.data_loader import load_events, download_prices, ASSETS
from src.event_study import run_event_study, summarize_results, summarize_categories
from src.statistical_analysis import analyse_assets, placebo_diagnostic
from src.cross_asset_analysis import (
    cross_asset_summary, event_impact_matrix
)
from src.geopolitical_alpha import (
    build_geopolitical_stress_index, analyse_stress_response
)
from src.robustness import sensitivity_analysis
from src.reporting import save_outputs


BASE_DIR = Path(__file__).resolve().parent
EVENT_FILE = BASE_DIR / "data" / "events.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
BENCHMARK = "NIFTY50"


def main():
    print("=" * 55)
    print("GeoAlpha: Geopolitical Event Research Engine")
    print("=" * 55)

    events = load_events(EVENT_FILE)
    print(f"Loaded {len(events)} events from: {EVENT_FILE}")

    start_date = (events["event_date"].min() - pd.Timedelta(days=90)).date()
    end_date = (max(events["event_date"].max(), pd.Timestamp.today()) +
                pd.Timedelta(days=1)).date()

    prices = download_prices(start_date, end_date, ASSETS)
    if BENCHMARK not in prices.columns:
        raise RuntimeError(
            f"Required benchmark {BENCHMARK} was not downloaded. "
            f"Available assets: {list(prices.columns)}"
        )

    returns = prices.pct_change(fill_method=None)
    print(f"Downloaded prices for {len(prices.columns)} assets.")
    print(f"Price history: {prices.index.min().date()} to {prices.index.max().date()}")

    event_results = run_event_study(events, prices, benchmark=BENCHMARK)
    if event_results.empty:
        raise RuntimeError(
            "No event-study observations were produced. Check event dates, "
            "downloaded market history and benchmark availability."
        )

    event_summary = summarize_results(event_results)
    category_summary = summarize_categories(event_results)
    cross_summary = cross_asset_summary(event_results)
    impact_matrix = event_impact_matrix(event_results)
    asset_stats = analyse_assets(event_results)
    sensitivity = sensitivity_analysis(event_results)

    volatility_summary = (
        event_results.groupby("asset")
        .agg(
            mean_pre_event_volatility=("pre_event_annualized_volatility", "mean"),
            mean_post_event_volatility=("post_event_annualized_volatility", "mean"),
            mean_volatility_change=("volatility_change", "mean"),
        )
        .reset_index()
    )

    stress_index = build_geopolitical_stress_index(
        events, prices.index.min(), prices.index.max()
    )
    stress_response = analyse_stress_response(stress_index, prices)

    placebo_rows = []
    for asset in prices.columns:
        if asset == BENCHMARK:
            continue
        diagnostic = placebo_diagnostic(
            returns[asset], events["event_date"], window=5
        )
        placebo_rows.append({"asset": asset, **diagnostic})
    placebo = pd.DataFrame(placebo_rows)

    save_outputs(
        OUTPUT_DIR, prices, returns, event_results,
        event_summary, category_summary, cross_summary,
        impact_matrix, asset_stats, volatility_summary,
        stress_index, stress_response, placebo, sensitivity,
        BENCHMARK
    )

    print("\nResearch run completed.")
    print(f"Events analysed: {event_results['event_id'].nunique()}")
    print(f"Assets analysed: {event_results['asset'].nunique()}")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print("\nAsset summary:")
    print(event_summary.to_string(index=False))
    print("\nReminder: outputs are exploratory research, not causal or validated alpha evidence.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
