"""Mean-variance optimization: max-Sharpe or min-volatility portfolios, optionally with a cap per asset."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import RiskFreeRate, rate_between

OBJECTIVES = ("max_sharpe", "min_volatility")


def _solve(objective, tickers: list[str], max_weight: float) -> pd.DataFrame:
    """Minimize `objective(weights)` over long-only, fully invested weights, each at most `max_weight`."""
    n = len(tickers)
    if max_weight * n < 1 - 1e-9:
        raise ValueError(
            f"A cap of {max_weight:.0%} per asset can't hold a fully invested portfolio of {n} assets: "
            f"it needs at least {1 / n:.0%}."
        )
    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    return pd.DataFrame({
        "Ticker": tickers,
        "Optimal_Weight": np.round(result.x, 4),
    })


def max_sharpe_portfolio(
    returns: pd.DataFrame,
    risk_free_rate: RiskFreeRate,
    trading_days: int,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Solve for the weights that maximize the Sharpe ratio.

    Constraints: weights sum to 1 (fully invested), each weight in [0, max_weight]
    (no short selling; 1 means no cap). Starts from an equal-weight guess and uses
    SLSQP. A risk-free rate series is averaged over the dates of `returns`, so a
    walk-forward fit only sees rates from its training window. Returns a DataFrame
    with columns `Ticker` and `Optimal_Weight`.
    """
    risk_free_rate = rate_between(risk_free_rate, returns.index[0], returns.index[-1])
    expected_returns = returns.mean().to_numpy() * trading_days
    cov_matrix = returns.cov().to_numpy() * trading_days

    def negative_sharpe(weights: np.ndarray) -> float:
        portfolio_return = weights @ expected_returns
        portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
        return -(portfolio_return - risk_free_rate) / portfolio_vol

    return _solve(negative_sharpe, list(returns.columns), max_weight)


def min_volatility_portfolio(
    returns: pd.DataFrame,
    trading_days: int,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Solve for the long-only, fully invested weights with the lowest volatility.

    It ignores expected returns, which are the noisiest input to the optimizer, so
    its weights tend to be steadier over time than max-Sharpe weights.
    """
    cov_matrix = returns.cov().to_numpy() * trading_days
    scale = np.mean(np.diag(cov_matrix))  # keeps the objective near 1 so SLSQP's tolerances behave

    def variance(weights: np.ndarray) -> float:
        return weights @ cov_matrix @ weights / scale

    return _solve(variance, list(returns.columns), max_weight)


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_free_rate: RiskFreeRate,
    trading_days: int,
    objective: str = "max_sharpe",
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Dispatch to the max-Sharpe or min-volatility solver."""
    if objective == "max_sharpe":
        return max_sharpe_portfolio(returns, risk_free_rate, trading_days, max_weight)
    if objective == "min_volatility":
        return min_volatility_portfolio(returns, trading_days, max_weight)
    raise ValueError(f"Unknown objective {objective!r}; expected one of {OBJECTIVES}.")


def walk_forward_backtest(
    returns: pd.DataFrame,
    risk_free_rate: RiskFreeRate,
    trading_days: int,
    rebalance: str = "Y",
    lookback_years: int | None = None,
    min_train_days: int = 252,
    objective: str = "max_sharpe",
    max_weight: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-sample backtest that re-optimizes the portfolio weights on a schedule.

    `objective` is "max_sharpe" or "min_volatility", and `max_weight` caps each asset.

    At the first trading day of each period (`rebalance` is a pandas period
    code: "Y" yearly, "Q" quarterly, "M" monthly), the weights are solved using
    only returns from *before* that day: every earlier day if `lookback_years`
    is None (expanding window), otherwise just the last `lookback_years` years.
    They are held, rebalanced daily, until the next re-optimization. Periods
    with fewer than `min_train_days` of training data are skipped, so the
    backtest starts once there is enough history. If the solver fails, the
    previous weights are kept (equal weights if it is the first period).

    Assets that listed late have NaN returns before their first trade. Each one
    joins the optimization once it has `min_train_days` of returns in the training
    window, and gets zero weight until then, so one late listing doesn't hold back
    the whole backtest. The fit uses the dates when every eligible asset traded.

    Returns the daily out-of-sample portfolio returns and a DataFrame of the
    weights chosen at each rebalance date (rows) for each ticker (columns).
    """
    index = returns.index
    period_starts = index[~index.to_period(rebalance).duplicated()]

    dates, chosen, daily_parts = [], [], []
    previous = None
    for i, start in enumerate(period_starts):
        train = returns.loc[index < start]
        if lookback_years is not None:
            train = train.loc[train.index >= start - pd.DateOffset(years=lookback_years)]
        eligible = train.columns[train.count() >= min_train_days]
        if len(eligible) == 0:
            continue
        train = train[eligible].dropna()

        try:
            cap = max(max_weight, 1.0 / len(eligible))  # a cap can't stop a fully invested portfolio
            solved = optimize_portfolio(train, risk_free_rate, trading_days, objective, cap)
            weights = solved.set_index("Ticker")["Optimal_Weight"].reindex(returns.columns, fill_value=0.0)
        except RuntimeError:
            if previous is None:
                previous = pd.Series(1.0 / len(eligible), index=eligible).reindex(returns.columns, fill_value=0.0)
            weights = previous

        hold = returns.loc[index >= start]
        if i + 1 < len(period_starts):
            hold = hold.loc[hold.index < period_starts[i + 1]]
        held = weights[weights > 0].index
        daily_parts.append(hold[held] @ weights[held])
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
