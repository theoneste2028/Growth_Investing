"""Tests for the portfolio simulation. Run with:  python -m unittest discover tests"""

import unittest

import numpy as np
import pandas as pd

from growth_investing.backtest import period_starts, simulate

DAYS = 252


def synthetic_returns(seed: int = 0, years: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", periods=DAYS * years)
    data = np.array([0.0006, 0.0003]) + np.array([0.02, 0.01]) * rng.standard_normal((len(index), 2))
    return pd.DataFrame(data, index=index, columns=["A", "B"])


class SimulateTests(unittest.TestCase):
    def setUp(self):
        self.returns = synthetic_returns()
        self.weights = pd.Series({"A": 0.6, "B": 0.4})

    def test_daily_rebalance_without_costs_matches_fixed_weights(self):
        sim = simulate(self.returns, self.weights, rebalance="D")
        pd.testing.assert_series_equal(sim.returns, self.returns @ self.weights, check_names=False)
        np.testing.assert_allclose(sim.value, (1 + self.returns @ self.weights).cumprod())

    def test_buy_and_hold_lets_weights_drift(self):
        sim = simulate(self.returns, self.weights, rebalance=None)
        each = (1 + self.returns).cumprod() * self.weights  # each holding grows untouched
        np.testing.assert_allclose(sim.value, each.sum(axis=1))
        self.assertEqual(sim.turnover, 0.0)
        self.assertEqual(sim.costs, 0.0)

    def test_costs_lower_returns_and_grow_with_trading(self):
        free = simulate(self.returns, self.weights, rebalance="M")
        yearly = simulate(self.returns, self.weights, rebalance="Y", cost=0.001)
        monthly = simulate(self.returns, self.weights, rebalance="M", cost=0.001)
        self.assertLess(monthly.value.iloc[-1], free.value.iloc[-1])
        self.assertGreater(monthly.turnover, yearly.turnover)
        self.assertGreater(monthly.costs, yearly.costs)

    def test_rebalance_restores_targets(self):
        """Right after a yearly rebalance, the account holds exactly the target weights."""
        sim_value = simulate(self.returns, self.weights, rebalance="Y").value
        first_2019 = self.returns.index[self.returns.index.year == 2019][0]
        before = sim_value.loc[:first_2019].iloc[-2]
        day = self.returns.loc[first_2019]
        expected = before * (self.weights * (1 + day)).sum()
        self.assertAlmostEqual(sim_value.loc[first_2019], expected)

    def test_monthly_contributions(self):
        sim = simulate(self.returns, self.weights, rebalance="Y", initial=1000, monthly=100)
        months = len(self.returns.index.to_period("M").unique())
        self.assertEqual(sim.contributed.iloc[-1], 1000 + 100 * (months - 1))
        # Contributions don't count as returns: with zero returns the account just sums deposits.
        flat = simulate(self.returns * 0, self.weights, initial=1000, monthly=100)
        np.testing.assert_allclose(flat.value, flat.contributed)
        np.testing.assert_allclose(flat.returns, 0.0, atol=1e-12)

    def test_target_schedule_switches_weights(self):
        switch = self.returns.index[300]
        schedule = pd.DataFrame([{"A": 1.0, "B": 0.0}, {"A": 0.0, "B": 1.0}],
                                index=[self.returns.index[0], switch])
        sim = simulate(self.returns, schedule, rebalance=None)
        np.testing.assert_allclose(sim.returns.loc[:switch].iloc[:-1], self.returns["A"].loc[:switch].iloc[:-1])
        np.testing.assert_allclose(sim.returns.loc[switch:], self.returns["B"].loc[switch:])

    def test_schedule_may_start_before_the_simulation(self):
        schedule = pd.DataFrame([{"A": 0.5, "B": 0.5}], index=[pd.Timestamp("2010-01-01")])
        sim = simulate(self.returns, schedule, rebalance="D")
        pd.testing.assert_series_equal(sim.returns, self.returns.mean(axis=1), check_names=False)

    def test_weights_are_scaled_to_sum_to_one(self):
        rounded = pd.Series({"A": 0.6001, "B": 0.4})  # like 4-decimal optimizer output
        sim = simulate(self.returns, rounded, rebalance="D")
        np.testing.assert_allclose(sim.returns, self.returns @ (rounded / rounded.sum()))

    def test_unlisted_assets_need_zero_weight(self):
        returns = self.returns.copy()
        returns.iloc[:10, 0] = np.nan  # A not listed yet
        with self.assertRaises(ValueError):
            simulate(returns, self.weights)
        sim = simulate(returns, pd.Series({"A": 0.0, "B": 1.0}))
        self.assertFalse(sim.value.isna().any())


class PeriodStartTests(unittest.TestCase):
    def test_first_day_never_counts(self):
        index = pd.bdate_range("2020-01-01", "2021-12-31")
        for freq in ("D", "M", "Q", "Y"):
            self.assertFalse(period_starts(index, freq)[0], freq)
        self.assertEqual(period_starts(index, "Y").sum(), 1)
        self.assertEqual(period_starts(index, "M").sum(), 23)
        self.assertFalse(period_starts(index, None).any())


if __name__ == "__main__":
    unittest.main()
