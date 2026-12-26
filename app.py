import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from massive.exceptions import BadResponse
from plotly.subplots import make_subplots
from urllib3.exceptions import HTTPError

from forecast import MAX_DAYS, Forecast, forecast
from market import load_prices, rsi, sample_prices

TICKERS = ["MSFT", "AMZN", "GOOGL", "IBM", "JPM", "META", "NVDA", "TSLA"]
GREY, BLUE, ORANGE, BAND = "#8a8a8a", "#338ced", "#e76624", "rgba(51, 140, 237, 0.2)"
WEEKDAYS_ONLY = [{"bounds": ["sat", "mon"]}]

load_prices = st.cache_data(ttl="1h", show_spinner="Loading prices")(load_prices)
forecast = st.cache_data(show_spinner="Training the model")(forecast)


def price_chart(prices: pd.DataFrame) -> go.Figure:
    close = prices["Close"]
    figure = make_subplots(
        rows=3,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=["Price ($)", "Volume", "RSI, 14 days"],
    )
    figure.add_candlestick(
        x=prices.index,
        open=prices["Open"],
        high=prices["High"],
        low=prices["Low"],
        close=close,
        name="Price",
        increasing={"line": {"color": GREY, "width": 1}, "fillcolor": "rgba(0, 0, 0, 0)"},
        decreasing={"line": {"color": GREY, "width": 1}, "fillcolor": GREY},
        showlegend=False,
        row=1,
        col=1,
    )
    for days, color in ((20, BLUE), (50, ORANGE)):
        average = close.rolling(days).mean()
        figure.add_scatter(
            x=prices.index, y=average, name=f"{days}-day average", line={"color": color, "width": 2}, row=1, col=1
        )
    figure.add_bar(x=prices.index, y=prices["Volume"], name="Volume", marker_color=GREY, showlegend=False, row=2, col=1)
    figure.add_scatter(
        x=prices.index, y=rsi(close), name="RSI", line={"color": GREY, "width": 1.5}, showlegend=False, row=3, col=1
    )
    figure.add_hrect(y0=30, y1=70, fillcolor=GREY, opacity=0.12, line_width=0, row=3, col=1)
    figure.update_yaxes(range=[0, 100], tickvals=[30, 70], row=3, col=1)
    figure.update_xaxes(rangebreaks=WEEKDAYS_ONLY, rangeslider_visible=False)
    return finish(figure, height=640)


def forecast_chart(prices: pd.DataFrame, future: pd.DataFrame) -> go.Figure:
    recent = prices["Close"].tail(120)
    figure = go.Figure()
    figure.add_scatter(x=future.index, y=future["High"], line_width=0, name="High", showlegend=False)
    figure.add_scatter(
        x=future.index, y=future["Low"], line_width=0, name="80% range", fill="tonexty", fillcolor=BAND
    )
    figure.add_scatter(x=recent.index, y=recent, name="Close", line={"color": GREY, "width": 2})
    figure.add_scatter(x=future.index, y=future["Price"], name="Forecast", line={"color": BLUE, "width": 2})
    figure.update_xaxes(rangebreaks=WEEKDAYS_ONLY)
    figure.update_yaxes(title="Price ($)")
    return finish(figure, height=420)


def finish(figure: go.Figure, height: int) -> go.Figure:
    return figure.update_layout(
        height=height,
        hovermode="x unified",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02, "yanchor": "bottom"},
        yaxis_hoverformat=".2f",
    )


def show_summary(prices: pd.DataFrame) -> None:
    close = prices["Close"]
    changes = close.pct_change()
    last, change, volatility, volume = st.columns(4)
    last.metric("Last close", f"${close.iloc[-1]:,.2f}", f"{changes.iloc[-1]:+.2%}")
    change.metric("30-day change", f"{close.pct_change(30).iloc[-1]:+.1%}")
    volatility.metric("Daily volatility", f"{changes.tail(30).std():.1%}")
    volume.metric("Volume", f"{prices['Volume'].iloc[-1] / 1e6:,.1f}M")


def show_forecast(prices: pd.DataFrame, result: Forecast, days: int) -> None:
    future = result.prices.head(days)
    st.plotly_chart(forecast_chart(prices, future))

    st.subheader("Is it any good?")
    st.write(
        f"Average miss when predicting the next day's price, over the last {result.test_days} trading days. "
        "The model never saw these days in training."
    )
    model, naive = st.columns(2)
    model.metric("LSTM", f"${result.model_error:.2f}")
    naive.metric("Guessing “same as today”", f"${result.naive_error:.2f}")

    with st.expander("Forecast as a table"):
        st.dataframe(future.style.format("${:,.2f}").format_index("{:%Y-%m-%d}"))


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Stocks Predictor", layout="wide")
    api_key = os.getenv("POLYGON_API_KEY")

    with st.sidebar:
        ticker = st.selectbox("Ticker", TICKERS, accept_new_options=True, disabled=not api_key)
        years = st.slider("Years of history", 1, 5, 2)
        days = st.slider("Trading days to forecast", 5, MAX_DAYS, 30)

    try:
        if api_key:
            ticker = ticker.strip().upper()
            st.title(ticker)
            prices = load_prices(ticker, years, api_key)
        else:
            st.title("Sample stock")
            st.info("These prices are randomly generated. Add POLYGON_API_KEY to a .env file to load real ones.")
            prices = sample_prices(years)

        show_summary(prices)
        st.plotly_chart(price_chart(prices))
        st.header("Forecast")
        show_forecast(prices, forecast(prices), days)
    except ValueError as error:
        st.error(str(error))
    except (BadResponse, HTTPError) as error:
        st.error(f"Could not load {ticker}: {error}")

    st.caption("A learning project, not investment advice.")


main()
