"""LSTM forecast of daily returns, checked against the simplest possible guess."""

from dataclasses import dataclass

import keras
import numpy as np
import pandas as pd

WINDOW = 60  # trading days the model looks back
MAX_DAYS = 90
MIN_PRICES = 200
Z_80 = 1.2816  # an 80% range is this many standard deviations either side


@dataclass
class Forecast:
    prices: pd.DataFrame  # Price, Low and High for each future trading day
    test_days: int
    model_error: float  # average next-day miss on the test days, in dollars
    naive_error: float  # the same for "tomorrow's price is today's price"


def make_windows(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs every run of WINDOW returns with the return that came next."""
    windows = np.lib.stride_tricks.sliding_window_view(returns, WINDOW)[:-1]
    return windows[..., np.newaxis], returns[WINDOW:]


def forecast(prices: pd.DataFrame) -> Forecast:
    if len(prices) < MIN_PRICES:
        raise ValueError(f"A forecast needs at least {MIN_PRICES} trading days, and there are {len(prices)}.")

    keras.utils.set_random_seed(0)
    close = prices["Close"].to_numpy()
    returns = np.diff(np.log(close))
    split = int(0.8 * (len(returns) - WINDOW))

    # Scaled with training days only, so nothing about the test days leaks in.
    seen = returns[: split + WINDOW]
    mean, std = seen.mean(), seen.std()
    x, y = make_windows((returns - mean) / std)

    model = keras.Sequential([keras.Input((WINDOW, 1)), keras.layers.LSTM(32), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        x[:split],
        y[:split],
        validation_split=0.15,
        epochs=50,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=0,
    )

    predicted = model.predict(x[split:], verbose=0)[:, 0] * std + mean
    actual = returns[split + WINDOW :]
    before, after = close[split + WINDOW : -1], close[split + WINDOW + 1 :]

    # Each predicted day is fed back in to predict the one after it.
    recent = list((returns[-WINDOW:] - mean) / std)
    for _ in range(MAX_DAYS):
        window = np.array(recent[-WINDOW:], dtype="float32").reshape(1, WINDOW, 1)
        recent.append(float(model(window)[0, 0]))
    path = np.cumsum(np.array(recent[WINDOW:]) * std + mean)

    # Misses add up over time, so the range widens with the square root of the horizon.
    margin = Z_80 * (actual - predicted).std() * np.sqrt(np.arange(1, MAX_DAYS + 1))
    # shortcut: skips weekends but not market holidays, so late dates can be a few days early.
    days = pd.bdate_range(prices.index[-1] + pd.offsets.BDay(), periods=MAX_DAYS, name="Date")
    return Forecast(
        prices=pd.DataFrame(
            {
                "Price": close[-1] * np.exp(path),
                "Low": close[-1] * np.exp(path - margin),
                "High": close[-1] * np.exp(path + margin),
            },
            index=days,
        ),
        test_days=len(actual),
        model_error=float(np.abs(before * np.exp(predicted) - after).mean()),
        naive_error=float(np.abs(before - after).mean()),
    )
