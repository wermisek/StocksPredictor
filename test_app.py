import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from forecast import MAX_DAYS, WINDOW, forecast, make_windows
from market import rsi, sample_prices


def test_each_window_is_paired_with_the_next_return():
    x, y = make_windows(np.arange(100.0))
    assert x.shape == (100 - WINDOW, WINDOW, 1)
    assert (y == x[:, -1, 0] + 1).all()


def test_rsi():
    assert rsi(pd.Series(np.arange(30.0))).iloc[-1] == 100
    assert rsi(pd.Series(-np.arange(30.0))).iloc[-1] == 0
    assert rsi(pd.Series([1.0, 2.0] * 15)).iloc[-1] == 50


def test_forecast():
    prices = sample_prices(1)
    result = forecast(prices)
    future = result.prices
    assert len(future) == MAX_DAYS
    assert future.index[0] > prices.index[-1]
    assert (future.index.day_of_week < 5).all()
    assert (future["Low"] < future["Price"]).all() and (future["Price"] < future["High"]).all()
    pd.testing.assert_frame_equal(future, forecast(prices).prices)


def test_training_never_sees_the_test_days():
    prices = sample_prices(1)
    spiked = prices.copy()
    spiked.iloc[-1] *= 1000
    before, after = forecast(prices), forecast(spiked)
    # A spike on the last day may only change that day's miss. Leaked into the scaling, it would change them all.
    extra = spiked["Close"].iloc[-1] - prices["Close"].iloc[-1]
    assert (after.model_error - before.model_error) * before.test_days == pytest.approx(extra, abs=5)


def test_too_little_history_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        forecast(sample_prices(1).tail(100))


def test_app_runs_without_an_api_key(monkeypatch):
    monkeypatch.setenv("POLYGON_API_KEY", "")
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception and not app.error
    assert "randomly generated" in app.info[0].value


def test_app_reports_an_unknown_ticker(monkeypatch):
    def no_prices(ticker, years, api_key):
        raise ValueError(f"No prices found for {ticker}.")

    monkeypatch.setenv("POLYGON_API_KEY", "key")
    monkeypatch.setattr("market.load_prices", no_prices)
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception
    assert "No prices found for MSFT" in app.error[0].value


def test_app_handles_a_newly_listed_stock(monkeypatch):
    monkeypatch.setenv("POLYGON_API_KEY", "key")
    monkeypatch.setattr("market.load_prices", lambda ticker, years, api_key: sample_prices(1).tail(20))
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception
    assert "at least 200 trading days" in app.error[0].value
