from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save_csv(frame, path):
    if frame is not None:
        frame.to_csv(path, index=True if frame.index.name else False)


def save_outputs(output_dir, prices, returns, event_results,
                 event_summary, category_summary, cross_summary,
                 impact_matrix, asset_stats, volatility_summary,
                 stress_index, stress_response, placebo, sensitivity,
                 benchmark):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _save_csv(prices, output_dir / "daily_prices.csv")
    _save_csv(returns, output_dir / "daily_returns.csv")
    _save_csv(event_results, output_dir / "event_study_results.csv")
    _save_csv(event_summary, output_dir / "event_summary.csv")
    _save_csv(category_summary, output_dir / "category_summary.csv")
    _save_csv(cross_summary, output_dir / "cross_asset_summary.csv")
    _save_csv(impact_matrix, output_dir / "event_impact_matrix.csv")
    _save_csv(asset_stats, output_dir / "asset_statistics.csv")
    _save_csv(volatility_summary, output_dir / "volatility_summary.csv")
    _save_csv(stress_index, output_dir / "stress_index.csv")
    _save_csv(stress_response, output_dir / "stress_response.csv")
    _save_csv(placebo, output_dir / "placebo_diagnostics.csv")
    _save_csv(sensitivity, output_dir / "sensitivity_analysis.csv")

    if not event_results.empty:
        plot_data = event_results.groupby("asset")["abnormal_return"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_data.plot(kind="barh", ax=ax)
        ax.axvline(0, linewidth=1)
        ax.set_title(f"Mean event-window benchmark-adjusted return vs {benchmark}")
        ax.set_xlabel("Mean return difference")
        fig.tight_layout()
        fig.savefig(output_dir / "event_impact_chart.png", dpi=160)
        plt.close(fig)

    if not stress_index.empty:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(stress_index["date"], stress_index["stress_score"])
        ax.set_title("GeoAlpha illustrative geopolitical stress index")
        ax.set_ylabel("Normalized score")
        fig.tight_layout()
        fig.savefig(output_dir / "stress_index_chart.png", dpi=160)
        plt.close(fig)

    report = [
        "GEOALPHA — RESEARCH SUMMARY",
        "=" * 48,
        f"Price observations: {len(prices)}",
        f"Assets downloaded: {len(prices.columns)}",
        f"Events in dataset: {event_results['event_id'].nunique() if not event_results.empty else 0}",
        f"Event-asset observations: {len(event_results)}",
        f"Benchmark: {benchmark}",
        "",
        "Interpretation:",
        "- Event-window benchmark-adjusted return is asset return minus benchmark return.",
        "- It is a descriptive comparison, not a factor-model abnormal return.",
        "- The event sample is small and selected; results do not establish causality.",
        "- Statistical tests and placebo diagnostics are exploratory and may be unreliable",
        "  when events overlap or the sample is small.",
        "- The stress index is an illustrative decay-weighted index from the supplied events,",
        "  not a real-time geopolitical risk measure.",
        "",
    ]
    if not event_summary.empty:
        report.append("ASSET SUMMARY")
        report.append(event_summary.to_string(index=False))
    if not asset_stats.empty:
        report.extend(["", "EXPLORATORY STATISTICS", asset_stats.to_string(index=False)])
    (output_dir / "research_summary.txt").write_text("\n".join(report), encoding="utf-8")
