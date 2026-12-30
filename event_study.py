import numpy as np
import pandas as pd


def _nearest_trading_position(index, event_date):
    pos = index.searchsorted(pd.Timestamp(event_date), side="left")
    if pos >= len(index):
        return None
    return int(pos)


def run_event_study(events, prices, benchmark="NIFTY50",
                    windows=(-5, 5), volatility_window=20):
    if benchmark not in prices.columns:
        raise ValueError(
            f"Benchmark '{benchmark}' is unavailable. "
            f"Downloaded columns: {list(prices.columns)}"
        )
    returns = prices.pct_change(fill_method=None)
    records = []
    pre_days, post_days = windows

    for _, event in events.iterrows():
        event_date = pd.Timestamp(event["event_date"])
        pos = _nearest_trading_position(prices.index, event_date)
        if pos is None:
            continue

        start = max(0, pos + pre_days)
        end = min(len(prices) - 1, pos + post_days)
        if start > end:
            continue

        for asset in prices.columns:
            if asset == benchmark:
                continue
            asset_slice = prices[asset].iloc[start:end + 1]
            bench_slice = prices[benchmark].iloc[start:end + 1]
            asset_slice = asset_slice.dropna()
            bench_slice = bench_slice.dropna()
            if len(asset_slice) < 2 or len(bench_slice) < 2:
                continue

            asset_return = asset_slice.iloc[-1] / asset_slice.iloc[0] - 1
            bench_return = bench_slice.iloc[-1] / bench_slice.iloc[0] - 1
            abnormal_return = asset_return - bench_return

            pre_start = max(0, pos - volatility_window)
            pre = returns[asset].iloc[pre_start:pos].dropna()
            post_end = min(len(returns), pos + volatility_window + 1)
            post = returns[asset].iloc[pos:post_end].dropna()
            pre_vol = pre.std() * np.sqrt(252) if len(pre) > 1 else np.nan
            post_vol = post.std() * np.sqrt(252) if len(post) > 1 else np.nan

            records.append({
                "event_id": event["event_id"],
                "event_date": event_date,
                "event_name": event["event_name"],
                "category": event["category"],
                "severity": event["severity"],
                "region": event["region"],
                "asset": asset,
                "benchmark": benchmark,
                "window_start": prices.index[start],
                "window_end": prices.index[end],
                "event_window_return": asset_return,
                "benchmark_return": bench_return,
                "abnormal_return": abnormal_return,
                "abnormal_return_vs_nifty": abnormal_return,
                "pre_event_annualized_volatility": pre_vol,
                "post_event_annualized_volatility": post_vol,
                "volatility_change": post_vol - pre_vol
                    if pd.notna(pre_vol) and pd.notna(post_vol) else np.nan,
            })

    return pd.DataFrame(records)


def summarize_results(results):
    if results.empty:
        return pd.DataFrame()
    return (
        results.groupby("asset")
        .agg(
            event_count=("event_id", "nunique"),
            mean_event_return=("event_window_return", "mean"),
            mean_benchmark_adjusted_return=("abnormal_return", "mean"),
            median_benchmark_adjusted_return=("abnormal_return", "median"),
            mean_volatility_change=("volatility_change", "mean"),
        )
        .reset_index()
    )


def summarize_categories(results):
    if results.empty:
        return pd.DataFrame()
    return (
        results.groupby(["category", "asset"])
        .agg(
            event_count=("event_id", "nunique"),
            mean_abnormal_return=("abnormal_return", "mean"),
            median_abnormal_return=("abnormal_return", "median"),
        )
        .reset_index()
    )
