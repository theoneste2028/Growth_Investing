"""Mean-variance optimization: find the long-only, max-Sharpe portfolio."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def max_sharpe_portfolio(
    returns: pd.DataFrame,
    risk_free_rate: float,
    trading_days: int,
) -> pd.DataFrame:
    """Solve for the weights that maximize the Sharpe ratio.

    Constraints: weights sum to 1 (fully invested), each weight in [0, 1]
    (no short selling). Starts from an equal-weight guess and uses SLSQP.
    Returns a DataFrame with columns `Ticker` and `Optimal_Weight`.
    """
    tickers = list(returns.columns)
    expected_returns = returns.mean().to_numpy() * trading_days
    cov_matrix = returns.cov().to_numpy() * trading_days

    def negative_sharpe(weights: np.ndarray) -> float:
        portfolio_return = weights @ expected_returns
        portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
        return -(portfolio_return - risk_free_rate) / portfolio_vol

    n = len(tickers)
    result = minimize(
        negative_sharpe,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return pd.DataFrame({
        "Ticker": tickers,
        "Optimal_Weight": np.round(result.x, 4),
    })
