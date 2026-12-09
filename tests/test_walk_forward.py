"""Tests for the walk-forward backtest. Run with:  python -m unittest discover tests"""

import unittest

import numpy as np
import pandas as pd

from growth_investing.optimization import max_sharpe_portfolio, walk_forward_backtest

RF, DAYS = 0.04, 252


def synthetic_returns(seed: int = 0, years: int = 5) -> pd.DataFrame:
    """Business-day returns for 4 assets with different drifts and volatilities."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=DAYS * years)
    drift = np.array([0.0008, 0.0005, 0.0003, 0.0001])
    vol = np.array([0.025, 0.015, 0.012, 0.008])
    data = drift + vol * rng.standard_normal((len(index), 4))
    return pd.DataFrame(data, index=index, columns=["A", "B", "C", "D"])


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.returns = synthetic_returns()

    def test_no_look_ahead(self):
        """Changing returns after a rebalance date must not change the weights chosen on it."""
        _, weights = walk_forward_backtest(self.returns, RF, DAYS)
        cutoff = weights.index[2]
        shocked = self.returns.copy()
        shocked.loc[shocked.index >= cutoff] *= -5  # wildly different future
        _, shocked_weights = walk_forward_backtest(shocked, RF, DAYS)
        pd.testing.assert_frame_equal(weights.loc[weights.index <= cutoff],
                                      shocked_weights.loc[shocked_weights.index <= cutoff])
        self.assertFalse(weights.equals(shocked_weights))  # later weights do react

    def test_weights_match_optimizer_on_past_data(self):
        _, weights = walk_forward_backtest(self.returns, RF, DAYS)
        date = weights.index[1]
        expected = max_sharpe_portfolio(self.returns.loc[self.returns.index < date], RF, DAYS)
        pd.testing.assert_series_equal(weights.loc[date], expected.set_index("Ticker")["Optimal_Weight"],
                                       check_names=False)

    def test_weights_are_long_only_and_fully_invested(self):
        for freq in ("Y", "Q", "M"):
            _, weights = walk_forward_backtest(self.returns, RF, DAYS, rebalance=freq)
            self.assertTrue((weights >= -1e-6).all().all(), freq)
            np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-3)

    def test_schedule_and_coverage(self):
        """Rebalances on the first trading day of each period after a year of training, with no gaps."""
        daily, weights = walk_forward_backtest(self.returns, RF, DAYS, rebalance="Q")
        first_days = self.returns.index[~self.returns.index.to_period("Q").duplicated()]
        self.assertTrue(set(weights.index) <= set(first_days))
        self.assertGreaterEqual((self.returns.index < weights.index[0]).sum(), 252)
        self.assertLess((self.returns.index < first_days[first_days.get_loc(weights.index[0]) - 1]).sum(), 252)
        pd.testing.assert_index_equal(daily.index, self.returns.index[self.returns.index >= weights.index[0]])
        self.assertEqual(len(weights), 4 * 4)  # quarters in years 2-5 of the data

    def test_daily_returns_use_the_weights_in_force(self):
        daily, weights = walk_forward_backtest(self.returns, RF, DAYS)
        for i, start in enumerate(weights.index):
            end = weights.index[i + 1] if i + 1 < len(weights) else self.returns.index[-1] + pd.Timedelta(days=1)
            block = self.returns.loc[(self.returns.index >= start) & (self.returns.index < end)]
            np.testing.assert_allclose(daily.loc[block.index], block @ weights.loc[start])

    def test_rolling_lookback_limits_training_data(self):
        _, expanding = walk_forward_backtest(self.returns, RF, DAYS)
        _, rolling = walk_forward_backtest(self.returns, RF, DAYS, lookback_years=1)
        last = expanding.index[-1]
        recent = self.returns.loc[(self.returns.index < last)
                                  & (self.returns.index >= last - pd.DateOffset(years=1))]
        expected = max_sharpe_portfolio(recent, RF, DAYS).set_index("Ticker")["Optimal_Weight"]
        pd.testing.assert_series_equal(rolling.loc[last], expected, check_names=False)

    def test_too_little_history_raises(self):
        with self.assertRaises(ValueError):
            walk_forward_backtest(self.returns.iloc[:200], RF, DAYS)

    def test_solver_failure_keeps_previous_weights(self):
        import growth_investing.optimization as opt
        real, calls = opt.max_sharpe_portfolio, {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated failure")
            return real(*args, **kwargs)

        opt.max_sharpe_portfolio = flaky
        try:
            _, weights = walk_forward_backtest(self.returns, RF, DAYS)
        finally:
            opt.max_sharpe_portfolio = real
        pd.testing.assert_series_equal(weights.iloc[1], weights.iloc[0], check_names=False)


if __name__ == "__main__":
    unittest.main()
