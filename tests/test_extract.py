"""Tests for explaining why a ticker has no prices. Run with:  python -m unittest discover tests"""

import unittest

import pandas as pd

from growth_investing.extract import MissingTickersError, describe_missing

START, END = "2006-01-01", "2026-01-01"


class DescribeMissingTests(unittest.TestCase):
    def test_listed_after_end_date(self):
        rng = (pd.Timestamp("2026-02-05"), pd.Timestamp("2026-12-09"))
        msg = describe_missing("FPS", rng, START, END)
        self.assertIn("started trading on Feb 05, 2026", msg)
        self.assertIn("after the end date", msg)

    def test_delisted_before_start_date(self):
        rng = (pd.Timestamp("1995-01-03"), pd.Timestamp("2001-12-31"))
        self.assertIn("last traded on Dec 31, 2001", describe_missing("ENRNQ", rng, START, END))

    def test_unknown_symbol(self):
        self.assertIn("Check the spelling", describe_missing("ZZZZQ", None, START, END))

    def test_end_date_is_exclusive(self):
        rng = (pd.Timestamp(END), pd.Timestamp("2026-06-01"))
        self.assertIn("after the end date", describe_missing("NEW", rng, START, END))

    def test_error_carries_tickers(self):
        err = MissingTickersError(["FPS", "ZZZZQ"])
        self.assertEqual(err.tickers, ["FPS", "ZZZZQ"])
        self.assertIsInstance(err, RuntimeError)  # existing `except RuntimeError` callers still work
        self.assertIn("FPS, ZZZZQ", str(err))


if __name__ == "__main__":
    unittest.main()
