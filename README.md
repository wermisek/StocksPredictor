# StocksPredictor

A Streamlit app that pulls daily stock data, charts technical indicators and forecasts prices with an LSTM network.

**Stack:** Python, Streamlit, TensorFlow/Keras, pandas, scikit-learn, Plotly

## What it does

- Loads daily price and volume history for a ticker from [Polygon.io](https://polygon.io/)
- Charts price, volume, moving averages and RSI
- Trains a three-layer LSTM on 60-day windows (80/20 train/test split) and forecasts the days ahead

## Run it

You need a free Polygon.io API key.

```bash
pip install -r requirements.txt
echo "POLYGON_API_KEY=your_key" > .env
streamlit run app.py
```

## Limitations

- The model is trained from scratch for every prediction and is not saved.
- The forecast is not pure model output: the app blends in the recent trend, volatility-based random noise and support/resistance limits. Treat it as a simulation, not investment advice.

## License

[MIT](LICENSE)
