"""Risk and performance metrics: CAGR, volatility, Sharpe ratio, max drawdown."""

import numpy as np
import pandas as pd


RiskFreeRate = float | pd.Series


def rate_between(rate: RiskFreeRate, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """The annual risk-free rate to use for [start, end].

    `rate` is either a fixed annual rate or a daily series of annual rates (e.g. 13-week
    T-bill yields as fractions), in which case it is averaged over the dates in the
    window. Before the series starts, its first value is used.
    """
    if not isinstance(rate, pd.Series):
        return float(rate)
    rate = rate.dropna()
    window = rate.loc[start:end]
    if len(window):
        return float(window.mean())
    earlier = rate.loc[:end]
    return float(earlier.iloc[-1] if len(earlier) else rate.iloc[0])


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily percentage returns, keeping only dates where every ticker traded.

    Forward-filling first reproduces the notebook's `pct_change()` behavior
    (pandas < 3 padded gaps by default). Leading NaNs before an IPO are not
    filled, so `dropna()` starts the series at the latest IPO among the tickers.
    """
    return prices.ffill().pct_change(fill_method=None).dropna()


def cagr(prices: pd.DataFrame, trading_days: int) -> pd.Series:
    """Compound annual growth rate over each ticker's own trading lifespan."""
    initial = prices.bfill().iloc[0]   # first available price per ticker
    final = prices.iloc[-1]
    years_traded = prices.count() / trading_days
    return (final / initial) ** (1 / years_traded) - 1


def annualized_volatility(returns: pd.DataFrame, trading_days: int) -> pd.Series:
    return returns.std() * np.sqrt(trading_days)


def max_drawdown(returns: pd.DataFrame) -> pd.Series:
    """Steepest peak-to-trough decline of cumulative returns."""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def compute_risk_metrics(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    risk_free_rate: RiskFreeRate,
    trading_days: int,
) -> pd.DataFrame:
    """Build the per-ticker metrics table (index = ticker)."""
    risk_free_rate = rate_between(risk_free_rate, prices.index[0], prices.index[-1])
    growth = cagr(prices, trading_days)
    vol = annualized_volatility(returns, trading_days)
    metrics = pd.DataFrame({
        "CAGR": growth,
        "Volatility": vol,
        "Sharpe Ratio": (growth - risk_free_rate) / vol,
        "Max Drawdown": max_drawdown(returns),
    })
    metrics.index.name = "Ticker"
    return metrics


def portfolio_growth(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Growth of $1 for a portfolio rebalanced daily to fixed `weights`."""
    aligned = weights.reindex(returns.columns).fillna(0.0)
    return (1 + returns @ aligned).cumprod()


def series_stats(daily: pd.Series, risk_free_rate: RiskFreeRate, trading_days: int) -> dict[str, float]:
    """CAGR, volatility, Sharpe and max drawdown for one daily-return series."""
    risk_free_rate = rate_between(risk_free_rate, daily.index[0], daily.index[-1])
    growth = (1 + daily).cumprod()
    years = len(daily) / trading_days
    growth_rate = growth.iloc[-1] ** (1 / years) - 1
    vol = daily.std() * np.sqrt(trading_days)
    return {
        "CAGR": growth_rate,
        "Volatility": vol,
        "Sharpe Ratio": (growth_rate - risk_free_rate) / vol,
        "Max Drawdown": (growth / growth.cummax() - 1).min(),
    }
