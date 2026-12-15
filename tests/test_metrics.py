"""Tests for risk-free rate handling. Run with:  python -m unittest discover tests"""

import unittest

import numpy as np
import pandas as pd

from growth_investing.metrics import rate_between, series_stats
from growth_investing.optimization import max_sharpe_portfolio, walk_forward_backtest

DAYS = 252


class RateBetweenTests(unittest.TestCase):
    def setUp(self):
        index = pd.bdate_range("2020-01-01", "2021-12-31")
        self.rates = pd.Series(np.where(index.year == 2020, 0.01, 0.03), index=index)

    def test_fixed_rate_passes_through(self):
        self.assertEqual(rate_between(0.04, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")), 0.04)

    def test_series_is_averaged_over_the_window(self):
        self.assertAlmostEqual(rate_between(self.rates, pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30")), 0.01)
        self.assertAlmostEqual(rate_between(self.rates, pd.Timestamp("2021-01-01"), pd.Timestamp("2021-12-31")), 0.03)
        both = rate_between(self.rates, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31"))
        self.assertTrue(0.01 < both < 0.03)

    def test_window_outside_the_series_uses_nearest_value(self):
        self.assertAlmostEqual(rate_between(self.rates, pd.Timestamp("2019-01-01"), pd.Timestamp("2019-06-30")), 0.01)
        self.assertAlmostEqual(rate_between(self.rates, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-06-30")), 0.03)

    def test_constant_series_matches_fixed_rate(self):
        rng = np.random.default_rng(1)
        daily = pd.Series(0.0004 + 0.01 * rng.standard_normal(len(self.rates)), index=self.rates.index)
        flat = pd.Series(0.02, index=self.rates.index)
        self.assertAlmostEqual(series_stats(daily, flat, DAYS)["Sharpe Ratio"],
                               series_stats(daily, 0.02, DAYS)["Sharpe Ratio"])


class WalkForwardRateTests(unittest.TestCase):
    def test_future_rates_do_not_change_past_weights(self):
        rng = np.random.default_rng(0)
        index = pd.bdate_range("2015-01-01", periods=DAYS * 4)
        returns = pd.DataFrame(np.array([0.0006, 0.0003, 0.0002]) + np.array([0.02, 0.012, 0.006])
                               * rng.standard_normal((len(index), 3)), index=index, columns=["A", "B", "C"])
        rates = pd.Series(0.01, index=index)
        _, weights = walk_forward_backtest(returns, rates, DAYS)
        cutoff = weights.index[1]
        shocked = rates.copy()
        shocked.loc[shocked.index >= cutoff] = 0.20
        _, shocked_weights = walk_forward_backtest(returns, shocked, DAYS)
        pd.testing.assert_frame_equal(weights.loc[:cutoff], shocked_weights.loc[:cutoff])

    def test_optimizer_uses_rates_from_its_own_window(self):
        rng = np.random.default_rng(2)
        index = pd.bdate_range("2015-01-01", periods=DAYS * 2)
        returns = pd.DataFrame(np.array([0.0006, 0.0002]) + np.array([0.02, 0.005])
                               * rng.standard_normal((len(index), 2)), index=index, columns=["A", "B"])
        rates = pd.Series(np.where(index < index[DAYS], 0.0, 0.05), index=index)
        first_year = returns.iloc[:DAYS]
        pd.testing.assert_frame_equal(max_sharpe_portfolio(first_year, rates, DAYS),
                                      max_sharpe_portfolio(first_year, 0.0, DAYS))


if __name__ == "__main__":
    unittest.main()
