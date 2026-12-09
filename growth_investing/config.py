"""Project-wide constants and default settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Inputs / outputs
TICKERS_FILE = PROJECT_ROOT / "tickers.txt"
OUTPUT_DIR = PROJECT_ROOT / "output"
SNAPSHOT_FILE = PROJECT_ROOT / "data" / "prices_snapshot.csv"  # offline fallback for the web app

# Timeframe (end date is exclusive, so data runs through 2025-12-31)
START_DATE = "2006-01-01"
END_DATE = "2026-01-01"

# Financial assumptions
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.04  # 4% proxy for the 10-year Treasury yield

# K-Means
N_CLUSTERS = 3
RANDOM_STATE = 42
CLUSTER_LABELS = {0: "Tier 1", 1: "Tier 2", 2: "Tier 3"}

# Output file names
RAW_PRICES_CSV = "2006-2026_stocks_performance.csv"
RISK_METRICS_CSV = "risk_metrics.csv"
LONG_PRICES_CSV = "historical_prices_20yr.csv"
TABLEAU_CSV = "historical_prices_20yr_tableau_ready.csv"
WEIGHTS_CSV = "optimized_mag7_weights.csv"
