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


def walk_forward_backtest(
    returns: pd.DataFrame,
    risk_free_rate: float,
    trading_days: int,
    rebalance: str = "Y",
    lookback_years: int | None = None,
    min_train_days: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-sample backtest that re-optimizes the max-Sharpe weights on a schedule.

    At the first trading day of each period (`rebalance` is a pandas period
    code: "Y" yearly, "Q" quarterly, "M" monthly), the weights are solved using
    only returns from *before* that day: every earlier day if `lookback_years`
    is None (expanding window), otherwise just the last `lookback_years` years.
    They are held, rebalanced daily, until the next re-optimization. Periods
    with fewer than `min_train_days` of training data are skipped, so the
    backtest starts once there is enough history. If the solver fails, the
    previous weights are kept (equal weights if it is the first period).

    Returns the daily out-of-sample portfolio returns and a DataFrame of the
    weights chosen at each rebalance date (rows) for each ticker (columns).
    """
    index = returns.index
    period_starts = index[~index.to_period(rebalance).duplicated()]

    dates, chosen, daily_parts = [], [], []
    previous = pd.Series(1.0 / returns.shape[1], index=returns.columns)
    for i, start in enumerate(period_starts):
        train = returns.loc[index < start]
        if lookback_years is not None:
            train = train.loc[train.index >= start - pd.DateOffset(years=lookback_years)]
        if len(train) < min_train_days:
            continue

        try:
            solved = max_sharpe_portfolio(train, risk_free_rate, trading_days)
            weights = solved.set_index("Ticker")["Optimal_Weight"]
        except RuntimeError:
            weights = previous

        hold = returns.loc[index >= start]
        if i + 1 < len(period_starts):
            hold = hold.loc[hold.index < period_starts[i + 1]]
        daily_parts.append(hold @ weights.reindex(returns.columns))
        dates.append(start)
        chosen.append(weights)
        previous = weights

    if not dates:
        raise ValueError(
            f"Not enough history for a walk-forward backtest: need at least "
            f"{min_train_days} trading days before the first rebalance date."
        )

    weight_history = pd.DataFrame(chosen, index=pd.DatetimeIndex(dates, name="Rebalance date"))
    return pd.concat(daily_parts), weight_history
