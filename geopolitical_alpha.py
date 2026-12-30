import numpy as np
import pandas as pd


def build_geopolitical_stress_index(events, start_date, end_date,
                                    half_life_days=30):
    """Daily exponentially decaying event-severity index.

    Each event contributes severity * 0.5 ** (age / half_life_days).
    The index is descriptive and is not a real-time news feed.
    """
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    if len(dates) == 0:
        return pd.DataFrame(columns=["date", "stress_score"])
    event_dates = pd.to_datetime(events["event_date"])
    severities = pd.to_numeric(events["severity"], errors="coerce").fillna(0)
    scores = np.zeros(len(dates), dtype=float)
    for event_date, severity in zip(event_dates, severities):
        age = (dates - event_date).days
        valid = age >= 0
        scores[valid] += severity * np.power(0.5, age[valid] / half_life_days)
    scale = np.nanpercentile(scores, 95) if np.any(scores > 0) else 1.0
    if scale > 0:
        scores = np.clip(scores / scale, 0, 1)
    return pd.DataFrame({"date": dates, "stress_score": scores})


def analyse_stress_response(stress_index, prices, horizons=(5, 10, 20)):
    if stress_index.empty or prices.empty:
        return pd.DataFrame()
    stress = stress_index.copy()
    stress["date"] = pd.to_datetime(stress["date"])
    price_frame = prices.copy()
    price_frame.index = pd.to_datetime(price_frame.index)
    returns = price_frame.pct_change(fill_method=None)
    rows = []
    for asset in price_frame.columns:
        for horizon in horizons:
            future_return = price_frame[asset].shift(-horizon) / price_frame[asset] - 1
            future_vol = returns[asset].shift(-1).rolling(horizon).std().shift(-(horizon - 1)) * np.sqrt(252)
            frame = pd.DataFrame({
                "date": price_frame.index,
                "future_return": future_return.to_numpy(),
                "future_annualized_volatility": future_vol.to_numpy(),
            }).merge(stress, on="date", how="inner").dropna()
            if len(frame) < 10:
                continue
            rows.append({
                "asset": asset,
                "horizon_trading_days": horizon,
                "observations": len(frame),
                "stress_future_return_correlation":
                    frame["stress_score"].corr(frame["future_return"]),
                "stress_future_volatility_correlation":
                    frame["stress_score"].corr(frame["future_annualized_volatility"]),
            })
    return pd.DataFrame(rows)
