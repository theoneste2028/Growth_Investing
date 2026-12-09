"""Data extraction: read the ticker universe and download daily closing prices."""

from pathlib import Path

import pandas as pd
import yfinance as yf


def load_tickers(path: Path) -> list[str]:
    """Read one ticker per line, skipping blank lines."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


class MissingTickersError(RuntimeError):
    """Yahoo Finance returned no prices in the requested dates for some tickers."""

    def __init__(self, tickers: list[str]):
        self.tickers = list(tickers)
        super().__init__(f"No price data returned for: {', '.join(self.tickers)}")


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
        raise MissingTickersError(missing)

    return prices


def ticker_history_range(ticker: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """First and last trading dates Yahoo Finance has for `ticker`, or None if it has none."""
    try:
        history = yf.Ticker(ticker).history(period="max", auto_adjust=True)
    except Exception:
        return None
    if history.empty:
        return None
    index = history.index.tz_localize(None) if history.index.tz is not None else history.index
    return index.min().normalize(), index.max().normalize()


def describe_missing(
    ticker: str,
    history_range: tuple[pd.Timestamp, pd.Timestamp] | None,
    start: str,
    end: str,
) -> str:
    """Explain in plain words why `ticker` has no prices in [start, end)."""
    if history_range is None:
        return f"{ticker}: Yahoo Finance has no data for this symbol. Check the spelling (e.g. BRK-B, not BRK.B)."
    first, last = history_range
    if first >= pd.Timestamp(end):
        return f"{ticker}: started trading on {first:%b %d, %Y}, after the end date."
    if last < pd.Timestamp(start):
        return f"{ticker}: last traded on {last:%b %d, %Y}, before the start date (it may be delisted)."
    return f"{ticker}: no prices between the start and end dates."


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
