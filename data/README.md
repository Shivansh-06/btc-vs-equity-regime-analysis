# Data Directory

This project uses frozen CSV datasets stored locally.

Datasets:

- BTC: Minute-level OHLCV data (post-2017 liquid period)
- SPY: Daily OHLCV data (1993–2020)

CSV files are intentionally excluded from version control.

To reproduce:
1. Obtain BTC-USD and SPY historical data from Yahoo Finance or equivalent provider.
2. Ensure columns follow: timestamp, open, high, low, close, volume.
3. Place CSV files inside this directory.
