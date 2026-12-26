# StocksPredictor

A Streamlit app that charts a stock's daily prices, forecasts them with an LSTM network and shows how good that forecast really is.

**Stack:** Python, Streamlit, Keras/TensorFlow, pandas, Plotly

<img src="screenshot.png" width="720" alt="The app on sample data: price chart with moving averages, volume, RSI, and a forecast with its 80% range">

## What it does

- Loads daily prices for any US ticker from [Massive](https://massive.com/) (formerly Polygon.io), or generates sample prices if there is no API key
- Charts price, 20 and 50-day averages, volume and RSI
- Trains an LSTM on 60-day windows of daily returns and forecasts up to 90 trading days, with an 80% range
- Compares the model with the simplest possible guess, "tomorrow's price is today's price", on the latest 20% of days, which are kept out of training

## Run it

Needs Python 3.12 or later.

```sh
pip install -r requirements.txt
streamlit run app.py
```

For real prices, copy `.env.example` to `.env` and put your API key there.

Tests:

```sh
pip install pytest
pytest
```

## Limitations

- Past prices say very little about future ones, so don't expect the model to beat the simple guess. That is why the app shows both.
- The model trains from scratch for each ticker and is not saved.
- Market holidays are not skipped in the forecast dates.

Not investment advice.

## License

[MIT](LICENSE)
