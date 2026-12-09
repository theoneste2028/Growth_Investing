"""Run the full Growth Investing pipeline.

    python -m growth_investing                     # defaults from config.py
    python -m growth_investing --output-dir out    # custom output folder
    python -m growth_investing --start 2015-01-01  # custom timeframe
"""

import argparse
from pathlib import Path

from . import config
from .clustering import cluster_assets
from .export import attach_metrics, to_long_format
from .extract import download_prices, load_tickers, save_snapshot
from .metrics import compute_risk_metrics, daily_returns
from .optimization import max_sharpe_portfolio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mag-7 vs. index funds: risk metrics, clustering, optimization.")
    parser.add_argument("--tickers", type=Path, default=config.TICKERS_FILE, help="file with one ticker per line")
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR, help="where CSVs are written")
    parser.add_argument("--start", default=config.START_DATE, help="start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=config.END_DATE, help="end date, exclusive (YYYY-MM-DD)")
    parser.add_argument("--risk-free-rate", type=float, default=config.RISK_FREE_RATE)
    parser.add_argument("--save-snapshot", action="store_true",
                        help=f"also save prices to {config.SNAPSHOT_FILE.relative_to(config.PROJECT_ROOT)} for the web app")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    days = config.TRADING_DAYS_PER_YEAR

    # 1. Extract
    tickers = load_tickers(args.tickers)
    prices = download_prices(tickers, args.start, args.end)
    prices.to_csv(out / config.RAW_PRICES_CSV)
    if args.save_snapshot:
        save_snapshot(prices, config.SNAPSHOT_FILE)

    # 2. Risk & performance metrics
    returns = daily_returns(prices)
    metrics = compute_risk_metrics(prices, returns, args.risk_free_rate, days)
    metrics.to_csv(out / config.RISK_METRICS_CSV)
    print(f"\nRisk and Performance Metrics ({args.start} to {args.end}):\n")
    print(metrics.round(4))

    # 3. K-Means clustering
    clustered = cluster_assets(metrics, config.N_CLUSTERS, config.RANDOM_STATE, config.CLUSTER_LABELS)
    print("\nK-Means Risk/Reward Tiers:\n")
    print(clustered[["CAGR", "Volatility", "Cluster_Label"]])

    # 4. Mean-variance optimization (all tickers in the universe, ordered as in the tickers file)
    weights = max_sharpe_portfolio(returns[tickers], args.risk_free_rate, days)
    weights.to_csv(out / config.WEIGHTS_CSV, index=False)
    print("\nOptimized Weights (max Sharpe ratio):\n")
    held = weights[weights["Optimal_Weight"] > 0.0001].sort_values("Optimal_Weight", ascending=False)
    print(held.to_string(index=False))

    # 5. Reshape for Tableau
    long_prices = to_long_format(prices)
    long_prices.to_csv(out / config.LONG_PRICES_CSV, index=False)
    tableau = attach_metrics(long_prices, clustered.drop(columns=["Cluster"]))
    tableau.to_csv(out / config.TABLEAU_CSV, index=False)

    print(f"\nDone. CSVs written to: {out}")


if __name__ == "__main__":
    main()
