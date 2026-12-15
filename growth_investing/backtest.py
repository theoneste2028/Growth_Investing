"""Portfolio simulation with periodic rebalancing, trading costs and regular contributions.

Holdings drift with prices between rebalances, the way a real account does. On a
rebalance day (or when the target weights change) the account trades back to its
targets and pays `cost` on every dollar bought or sold. The first purchase is free,
so strategies are compared on what they do after buying in.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Label -> pandas period code ("D" every day, None never)
REBALANCE_OPTIONS = {
    "Yearly": "Y",
    "Quarterly": "Q",
    "Monthly": "M",
    "Daily": "D",
    "Never (buy and hold)": None,
}


@dataclass
class Simulation:
    value: pd.Series        # account value at each close
    contributed: pd.Series  # money put in so far, starting amount included
    returns: pd.Series      # daily time-weighted returns after costs (contributions excluded)
    turnover: float         # average share of the account bought or sold per year
    costs: float            # total trading costs paid, in dollars


def period_starts(index: pd.DatetimeIndex, freq: str | None) -> np.ndarray:
    """True on the first trading day of each new period, never on the first day of the index."""
    if freq is None:
        flags = np.zeros(len(index), dtype=bool)
    elif freq == "D":
        flags = np.ones(len(index), dtype=bool)
    else:
        flags = ~index.to_period(freq).duplicated()
    flags[0] = False
    return flags


def target_schedule(targets: pd.Series | pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index) -> np.ndarray:
    """Target weights in force on each day, as a (days x assets) array.

    `targets` is either one set of weights (a Series) or a DataFrame whose rows take
    effect on their dates (e.g. walk-forward re-optimizations), possibly before `index`
    starts. Assets missing from the targets get zero weight. Each row is scaled to sum to
    exactly 1, so rounded optimizer weights (e.g. summing to 1.0001) don't create money.
    """
    if isinstance(targets, pd.Series):
        targets = pd.DataFrame([targets], index=[index[0]])
    frame = targets.reindex(columns=columns).fillna(0.0)
    totals = frame.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("Every set of target weights needs a positive total.")
    frame = frame.div(totals, axis=0)
    daily = frame.reindex(frame.index.union(index)).ffill().loc[index]
    if daily.isna().any().any():
        raise ValueError("No target weights are in force on the first day of the simulation.")
    return daily.to_numpy()


def simulate(
    returns: pd.DataFrame,
    targets: pd.Series | pd.DataFrame,
    rebalance: str | None = "Y",
    cost: float = 0.0,
    initial: float = 1.0,
    monthly: float = 0.0,
    trading_days: int = 252,
) -> Simulation:
    """Simulate an account that holds `targets` and trades back to them on a schedule.

    `rebalance` is a pandas period code ("Y", "Q", "M"), "D" for daily or None to buy
    and hold. `cost` is the fraction of each traded dollar lost to fees and spreads.
    `monthly` dollars are added on the first trading day of each month after the first
    and invested at the target weights. Assets with missing returns (not yet listed)
    must have zero target weight on those days.
    """
    if initial <= 0:
        raise ValueError("The starting amount must be positive.")
    index = returns.index
    weights = target_schedule(targets, index, returns.columns)
    daily = returns.to_numpy(dtype=float)
    if np.any(np.isnan(daily) & (weights > 0)):
        raise ValueError("A target holds an asset on a day it has no price.")
    daily = np.nan_to_num(daily)

    rebalance_day = period_starts(index, rebalance)
    target_changed = np.r_[False, np.any(weights[1:] != weights[:-1], axis=1)]
    contribution_day = period_starts(index, "M") if monthly else np.zeros(len(index), dtype=bool)

    holdings = initial * weights[0]
    put_in = initial
    value, contributed, period_returns = np.empty(len(index)), np.empty(len(index)), np.empty(len(index))
    traded_share = fees = 0.0
    for t in range(len(index)):
        if t > 0:
            added = monthly if contribution_day[t] else 0.0
            put_in += added
            base = holdings.sum() + added
            if rebalance_day[t] or target_changed[t]:
                wanted = base * weights[t]
                traded = np.abs(wanted - holdings).sum()
                holdings = wanted
            else:
                traded = added
                holdings = holdings + added * weights[t]
            fee = traded * cost
            if fee:
                holdings = holdings * (1 - fee / base)
            traded_share += traded / base
            fees += fee
        else:
            base = initial
        holdings = holdings * (1 + daily[t])
        value[t] = holdings.sum()
        contributed[t] = put_in
        period_returns[t] = value[t] / base - 1

    years = len(index) / trading_days
    return Simulation(
        value=pd.Series(value, index=index),
        contributed=pd.Series(contributed, index=index),
        returns=pd.Series(period_returns, index=index),
        turnover=traded_share / years,
        costs=fees,
    )
