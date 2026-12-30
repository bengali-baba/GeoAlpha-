import pandas as pd


def cross_asset_summary(results):
    if results.empty:
        return pd.DataFrame()
    return (
        results.groupby("asset")["abnormal_return"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .rename(columns={
            "mean": "mean_abnormal_return",
            "median": "median_abnormal_return",
            "std": "std_abnormal_return",
            "count": "event_observations",
        })
    )


def event_impact_matrix(results):
    if results.empty:
        return pd.DataFrame()
    return results.pivot_table(
        index="event_id", columns="asset",
        values="abnormal_return", aggfunc="mean"
    )


def category_asset_matrix(results):
    if results.empty:
        return pd.DataFrame()
    return results.pivot_table(
        index="category", columns="asset",
        values="abnormal_return", aggfunc="mean"
    )


def asset_reaction_correlation(results):
    matrix = event_impact_matrix(results)
    if matrix.empty or matrix.shape[1] < 2:
        return pd.DataFrame()
    return matrix.corr()
