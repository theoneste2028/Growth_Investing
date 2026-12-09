"""Data extraction: read the ticker universe and download daily closing prices."""

from pathlib import Path

import pandas as pd
import yfinance as yf


def load_tickers(path: Path) -> list[str]:
    """Read one ticker per line, skipping blank lines."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download auto-adjusted daily closes from Yahoo Finance.

    Returns a wide DataFrame: one row per date, one column per ticker.
    Tickers that IPO'd after `start` have NaN before their first trade.
    """
    print(f"Downloading historical data for {len(tickers)} tickers...")
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = data["Close"]

    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"No price data returned for: {', '.join(missing)}")

    return prices


def save_snapshot(prices: pd.DataFrame, path: Path) -> None:
    """Write wide prices to CSV so the web app can run without Yahoo Finance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index_label="Date")


def load_snapshot(path: Path, tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Read a saved price snapshot, restricted to `tickers` and [start, end)."""
    prices = pd.read_csv(path, index_col="Date", parse_dates=True)
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise RuntimeError(f"Not in the offline snapshot: {', '.join(missing)}")
    window = (prices.index >= pd.Timestamp(start)) & (prices.index < pd.Timestamp(end))
    return prices.loc[window, tickers].dropna(how="all")
