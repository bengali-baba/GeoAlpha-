from pathlib import Path
import pandas as pd
import yfinance as yf

INDIAN_EQUITIES = {
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
}
GLOBAL_ASSETS = {
    "SP500": "^GSPC",
    "GOLD": "GC=F",
    "CRUDE_OIL": "CL=F",
    "USDINR": "INR=X",
    "BTC": "BTC-USD",
}
ASSETS = {**INDIAN_EQUITIES, **GLOBAL_ASSETS}

REQUIRED_EVENT_COLUMNS = [
    "event_id", "event_date", "event_name", "category",
    "severity", "region", "description"
]


def load_events(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Event file not found: {path}")
    events = pd.read_csv(path)
    if events.empty:
        raise ValueError(
            f"{path} contains headers but no event rows. "
            "Add verified events to data/events.csv."
        )
    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in events.columns]
    if missing:
        raise ValueError(f"events.csv is missing columns: {missing}")
    events = events.copy()
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    events["severity"] = pd.to_numeric(events["severity"], errors="coerce")
    if events["event_date"].isna().any():
        bad = events.loc[events["event_date"].isna(), "event_id"].tolist()
        raise ValueError(f"Invalid event_date for event IDs: {bad}")
    if events["event_id"].duplicated().any():
        dupes = events.loc[events["event_id"].duplicated(), "event_id"].tolist()
        raise ValueError(f"Duplicate event_id values: {dupes}")
    if events["severity"].isna().any() or not events["severity"].between(1, 5).all():
        raise ValueError("severity must be numeric and between 1 and 5.")
    events = events.sort_values("event_date").reset_index(drop=True)
    return events


def download_prices(start_date, end_date, tickers=None):
    tickers = tickers or ASSETS
    frames = []
    failed = []
    for name, ticker in tickers.items():
        try:
            raw = yf.download(
                ticker, start=start_date, end=end_date,
                auto_adjust=True, progress=False, threads=False
            )
            if raw.empty:
                failed.append(f"{name} ({ticker}): no data returned")
                continue
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = pd.to_numeric(close, errors="coerce").rename(name)
            frames.append(close)
        except Exception as exc:
            failed.append(f"{name} ({ticker}): {exc}")
    if not frames:
        raise RuntimeError(
            "No market price series could be downloaded. Check internet access "
            "and ticker availability. Details: " + "; ".join(failed)
        )
    prices = pd.concat(frames, axis=1).sort_index()
    prices.index = pd.to_datetime(prices.index)
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.dropna(how="all")
    prices.index.name = "date"
    if failed:
        print("WARNING — some assets could not be downloaded:")
        for item in failed:
            print(" -", item)
    return prices
