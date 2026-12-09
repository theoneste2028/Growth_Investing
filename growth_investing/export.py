"""Reshape data into Tableau-friendly (long/tidy) format."""

import pandas as pd


def to_long_format(prices: pd.DataFrame) -> pd.DataFrame:
    """Unpivot wide prices (one column per ticker) into Date / Ticker / Price rows."""
    wide = prices.reset_index()
    wide = wide.rename(columns={wide.columns[0]: "Date"})
    return wide.melt(id_vars=["Date"], var_name="Ticker", value_name="Price")


def attach_metrics(long_prices: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Left-join per-ticker metrics onto every daily price row."""
    return long_prices.merge(metrics.reset_index(names="Ticker"), on="Ticker", how="left")
