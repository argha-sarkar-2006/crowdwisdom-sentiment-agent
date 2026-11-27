"""Daily price bars from Yahoo Finance."""

import pandas as pd

from config import Exchange

PRICE_COLUMNS = ["date", "exchange", "ticker", "open", "high", "low", "close", "volume"]


def fetch_exchange_prices(ex: Exchange, period: str = "3mo") -> pd.DataFrame:
    """Daily OHLCV. A longer period than the 10-day social window is fetched so
    support/resistance and return features have history to work with."""
    import yfinance as yf

    frames = []
    for asset in ex.assets:
        h = yf.Ticker(asset.ticker).history(period=period, interval="1d", auto_adjust=False)
        if h.empty:
            print(f"  WARNING: no prices for {asset.ticker}")
            continue
        h = h.reset_index()
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize(),
            "exchange": ex.code,
            "ticker": asset.ticker,
            "open": h["Open"], "high": h["High"], "low": h["Low"],
            "close": h["Close"], "volume": h["Volume"],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)
