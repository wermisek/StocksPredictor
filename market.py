"""Daily prices: real ones from Massive (formerly Polygon.io) or generated samples."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from massive import RESTClient


def load_prices(ticker: str, years: int, api_key: str) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=365 * years)
    bars = RESTClient(api_key).list_aggs(ticker, 1, "day", start, end, limit=50_000)
    rows = [(bar.timestamp, bar.open, bar.high, bar.low, bar.close, bar.volume) for bar in bars]
    if not rows:
        raise ValueError(f"No prices found for {ticker}.")

    prices = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    # Daily bars are stamped at midnight in New York.
    stamps = pd.to_datetime(prices["Date"], unit="ms", utc=True)
    prices["Date"] = stamps.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return prices.set_index("Date").sort_index()


def sample_prices(years: int) -> pd.DataFrame:
    """A random walk that looks like a stock, so the app runs without an API key."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range(end=date.today(), periods=252 * years, name="Date")
    close = 150 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
    open_ = close * np.exp(rng.normal(0, 0.006, len(days)))
    spread = np.abs(rng.normal(0, 0.006, (2, len(days))))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * (1 + spread[0]),
            "Low": np.minimum(open_, close) * (1 - spread[1]),
            "Close": close,
            "Volume": rng.lognormal(17, 0.3, len(days)).round(),
        },
        index=days,
    )


def rsi(close: pd.Series, periods: int = 14) -> pd.Series:
    """Relative strength index: 0 to 100, high after a run of gains."""
    change = close.diff()
    gain = change.clip(lower=0).rolling(periods).mean()
    loss = -change.clip(upper=0).rolling(periods).mean()
    return 100 * gain / (gain + loss)
