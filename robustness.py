import pandas as pd


def sensitivity_analysis(results):
    if results.empty:
        return pd.DataFrame()
    rows = []
    for asset, group in results.groupby("asset"):
        values = pd.to_numeric(group["abnormal_return"], errors="coerce").dropna()
        if len(values) == 0:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        filtered = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
        rows.append({
            "asset": asset,
            "original_n": len(values),
            "original_mean": values.mean(),
            "winsorization_free_trimmed_n": len(filtered),
            "trimmed_mean": filtered.mean() if len(filtered) else float("nan"),
        })
    return pd.DataFrame(rows)


def chronological_event_split(results, train_fraction=0.60,
                              validation_fraction=0.20):
    """Chronological split by unique event date, keeping each event intact."""
    if results.empty:
        return results.copy(), results.copy(), results.copy()
    dates = sorted(pd.to_datetime(results["event_date"]).dropna().unique())
    n = len(dates)
    a = max(1, int(n * train_fraction))
    b = max(a, int(n * (train_fraction + validation_fraction)))
    train_dates = set(dates[:a])
    validation_dates = set(dates[a:b])
    test_dates = set(dates[b:])
    date_col = pd.to_datetime(results["event_date"])
    return (
        results.loc[date_col.isin(train_dates)].copy(),
        results.loc[date_col.isin(validation_dates)].copy(),
        results.loc[date_col.isin(test_dates)].copy(),
    )
