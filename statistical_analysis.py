import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _one_sample_summary(values):
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    n = len(x)
    result = {
        "sample_size": n, "mean_abnormal_return": np.nan,
        "t_statistic": np.nan, "t_pvalue": np.nan,
        "ci_95_lower": np.nan, "ci_95_upper": np.nan,
    }
    if n == 0:
        return result
    result["mean_abnormal_return"] = float(np.mean(x))
    if n >= 2:
        sem = stats.sem(x)
        margin = stats.t.ppf(0.975, n - 1) * sem if sem > 0 else 0.0
        result["ci_95_lower"] = float(np.mean(x) - margin)
        result["ci_95_upper"] = float(np.mean(x) + margin)
    if n >= 3 and np.std(x, ddof=1) > 0:
        test = stats.ttest_1samp(x, popmean=0)
        result["t_statistic"] = float(test.statistic)
        result["t_pvalue"] = float(test.pvalue)
    return result


def analyse_assets(event_results):
    if event_results.empty:
        return pd.DataFrame()
    rows = []
    for asset, group in event_results.groupby("asset"):
        row = {"asset": asset, **_one_sample_summary(group["abnormal_return"])}
        rows.append(row)
    result = pd.DataFrame(rows)
    result["fdr_adjusted_pvalue"] = np.nan
    result["significant_after_fdr_5pct"] = False
    valid = result["t_pvalue"].notna()
    if valid.any():
        reject, adjusted, _, _ = multipletests(
            result.loc[valid, "t_pvalue"], method="fdr_bh"
        )
        result.loc[valid, "fdr_adjusted_pvalue"] = adjusted
        result.loc[valid, "significant_after_fdr_5pct"] = reject
    return result


def placebo_diagnostic(returns, event_dates, window=5,
                       iterations=1000, seed=42):
    series = pd.to_numeric(returns, errors="coerce").dropna()
    values = series.to_numpy()
    index = series.index
    valid_positions = np.arange(0, len(values) - window)
    observed = []
    for date in event_dates:
        pos = index.searchsorted(pd.Timestamp(date), side="left")
        if 0 <= pos < len(values) - window:
            observed.append(np.prod(1 + values[pos:pos + window + 1]) - 1)
    if not observed or len(valid_positions) < len(observed):
        return {
            "event_windows": len(observed), "observed_mean": np.nan,
            "placebo_mean": np.nan, "empirical_pvalue": np.nan
        }
    observed_mean = float(np.mean(observed))
    rng = np.random.default_rng(seed)
    placebo_means = np.empty(iterations)
    for i in range(iterations):
        positions = rng.choice(valid_positions, size=len(observed), replace=False)
        vals = [
            np.prod(1 + values[p:p + window + 1]) - 1
            for p in positions
        ]
        placebo_means[i] = np.mean(vals)
    pvalue = (1 + np.sum(np.abs(placebo_means) >= abs(observed_mean))) / (iterations + 1)
    return {
        "event_windows": len(observed),
        "observed_mean": observed_mean,
        "placebo_mean": float(placebo_means.mean()),
        "empirical_pvalue": float(pvalue)
    }
