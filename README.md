# Growth Investing: Risk-Adjusted Performance & Optimization of the Mag-7 vs. Index Funds

**DE200 Class Project** · Group: *Growth Investing* · Gunn Kim & Theoneste Ndahimana

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://growth-investing.streamlit.app/)

🚀 **[Live App: Is the Growth Worth the Risk?](https://growth-investing.streamlit.app/)**: test any stocks, funds or your own portfolio against the index

📊 **[Interactive Tableau Dashboard](https://public.tableau.com/views/DE_200ProjectVisualizations/InteractiveDashboard?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)**

---

## Overview

Investors face a classic trade-off: chase the large returns of individual growth stocks and live with severe volatility, or park capital in broad, diversified index funds. This project asks one question:

> **Do the outsized returns of the "Magnificent 7" tech stocks justify the risk they add, or do broad index funds deliver better risk-adjusted performance?**

To answer it, we built an end-to-end Python pipeline that:

1. **Extracts** 20 years of daily prices (2006–2025) for the Mag-7 and two benchmark ETFs.
2. **Transforms** prices into risk and performance metrics: CAGR, annualized volatility, Sharpe ratio and maximum drawdown.
3. **Models** asset behavior with **K-Means clustering** and builds a maximum-Sharpe portfolio with **Mean-Variance Optimization**.
4. **Loads** tidy, long-format datasets into **Tableau** for interactive visual analysis.

The same analysis runs in a **[live Streamlit web app](https://growth-investing.streamlit.app/)**, *Growth Investing: Is the Growth Worth the Risk?*. It starts with the Mag-7 vs. index funds question, and visitors can choose any assets, date range and assumptions to see the metrics, clusters and optimal portfolio recalculated, or enter their own portfolio with monthly deposits and compare it with SPY.

## Assets Analyzed

| Group | Tickers |
|---|---|
| Magnificent 7 | AAPL, AMZN, GOOGL, META, MSFT, NVDA, TSLA |
| Benchmarks | SPY (S&P 500), QQQ (Nasdaq-100) |

The universe is defined in [`tickers.txt`](tickers.txt), so you can add or remove assets without changing the code.

## Pipeline

```mermaid
flowchart LR
    A[tickers.txt] --> B[yfinance<br/>daily closes 2006–2025]
    B --> C[Clean & align<br/>per-ticker lifespans]
    C --> D[Risk metrics<br/>CAGR · Vol · Sharpe · MDD]
    D --> E[K-Means<br/>3 risk/reward tiers]
    C --> F[Mean-Variance<br/>Optimization SLSQP]
    D --> G[Reshape wide → long<br/>pandas .melt]
    E --> G
    G --> H[(CSV exports)]
    F --> H
    H --> I[Tableau dashboard]
```

### 1. Data Extraction
Daily closing prices (auto-adjusted for splits and dividends) are pulled live from Yahoo Finance through the `yfinance` API, which makes the analysis reproducible. The window covers 9 assets over about 20 years, roughly 45,000 daily records, and spans the 2008 financial crisis, the 2020 pandemic crash and the 2022 tech pullback.

### 2. Cleaning & Feature Engineering
- **IPO handling:** META (2012) and TSLA (2010) went public after the start date. Instead of zero-filling or dropping them, CAGR is annualized over each ticker's actual trading lifespan.
- **Shared window for risk calculations:** daily returns are kept only for dates when *every* asset traded. Volatility, max drawdown and the portfolio optimization therefore cover **May 2012 – Dec 2025**, starting from META's IPO, while CAGR covers each asset's full history within 2006–2025.
- **Metrics computed per asset** (252 trading days/year, 4% risk-free rate as a 10-year Treasury proxy):

| Metric | What it measures |
|---|---|
| **CAGR** | Compound annual growth rate (absolute return) |
| **Annualized Volatility** | Standard deviation of daily returns × √252 |
| **Sharpe Ratio** | (CAGR − risk-free rate) / volatility, the return earned per unit of risk |
| **Max Drawdown** | Steepest peak-to-trough decline from a running high |

### 3. Machine Learning: K-Means Clustering
Assets are standardized on **CAGR and Volatility** with `StandardScaler`, then split into **3 behavioral tiers** with `scikit-learn`'s K-Means. The goal is to expose "false diversification": owning several stocks that actually behave alike.

### 4. Portfolio Optimization: Mean-Variance (Modern Portfolio Theory)
Using annualized mean returns and the covariance matrix of daily returns, `scipy.optimize.minimize` (SLSQP) **minimizes the negative Sharpe ratio** subject to:
- weights summing to exactly 1 (fully invested)
- long-only bounds, 0 ≤ wᵢ ≤ 1 (no short selling)

The optimizer starts from an equal-weight portfolio and may use all 9 assets, including SPY and QQQ.

### 5. Reshaping for Tableau
Python's vectorized math needs **wide** data (one column per ticker), but Tableau needs **long/tidy** data. The pipeline reshapes the data with `pandas.melt()` and left-joins the per-ticker metrics and cluster labels onto every daily price row.

## Key Results

### Risk & Performance

CAGR covers each asset's history within 2006–2025. Volatility, Sharpe ratio (which uses volatility) and max drawdown cover the shared window, May 2012 – Dec 2025.


| Ticker | CAGR | Volatility | Sharpe | Max Drawdown |
|---|---:|---:|---:|---:|
| AAPL | 27.2% | 28.3% | **0.817** | −43.8% |
| AMZN | 25.8% | 32.2% | 0.676 | −56.2% |
| GOOGL | 18.4% | 27.6% | 0.521 | −44.3% |
| META | 23.4% | 39.7% | 0.488 | −76.7% |
| MSFT | 17.7% | 26.0% | 0.527 | −37.2% |
| NVDA | 38.2% | 45.2% | 0.756 | −66.3% |
| TSLA | **44.0%** | 57.6% | 0.695 | −73.6% |
| QQQ | 15.4% | 20.7% | 0.551 | −35.1% |
| SPY | 10.8% | **16.8%** | 0.407 | **−33.7%** |

- **SPY** had the lowest risk (volatility and drawdown) and also the lowest Sharpe ratio.
- **TSLA** had the highest growth (44% CAGR) but a −73.6% drawdown.
- **AAPL** had the best risk-adjusted return (Sharpe 0.82), ahead of both indices and its faster-growing peers.

### K-Means Risk/Reward Tiers

| Cluster | Members | Profile |
|---|---|---|
| Tier 3 | SPY, QQQ, GOOGL, MSFT | Stable, lower-volatility: indices and mature tech |
| Tier 1 | AAPL, AMZN, META | High-growth, moderate-to-high volatility |
| Tier 2 | NVDA, TSLA | Explosive growth, extreme volatility |

*(Tier names are arbitrary K-Means cluster IDs, not a ranking.)*

Not all "tech" exposure is the same. GOOGL and MSFT behave more like the indices than like NVDA or TSLA.

### Maximum-Sharpe Portfolio

| Ticker | Optimal Weight |
|---|---:|
| NVDA | 57.2% |
| TSLA | 25.0% |
| GOOGL | 13.9% |
| MSFT | 3.3% |
| AAPL | 0.6% |
| AMZN, META, SPY, QQQ | ~0% |

These weights come from the shared window (May 2012 – Dec 2025). The optimizer rejected equal-weight diversification and the index funds. It chose a **concentrated, covariance-aware portfolio of growth leaders**. For investors who can tolerate higher volatility, a deliberately concentrated allocation produced a better historical Sharpe ratio than a broad, equal-weighted basket.

## Outputs

All files are written to `output/` by the CLI pipeline, or to `MyDrive/DE200_Project/` by the Colab notebook:

| File | Description |
|---|---|
| `2006-2026_stocks_performance.csv` | Raw wide-format daily closing prices |
| `risk_metrics.csv` | CAGR, volatility, Sharpe and max drawdown per ticker |
| `historical_prices_20yr.csv` | Long-format daily prices (`Date`, `Ticker`, `Price`) |
| `historical_prices_20yr_tableau_ready.csv` | Long-format prices joined with risk metrics and cluster labels (main Tableau source) |
| `optimized_mag7_weights.csv` | Max-Sharpe portfolio weights |

## Tech Stack

- **Python:** `pandas`, `numpy`
- **Data:** `yfinance` (Yahoo Finance)
- **ML:** `scikit-learn` (`KMeans`, `StandardScaler`)
- **Optimization:** `scipy.optimize` (SLSQP)
- **Visualization:** Tableau Public, Plotly
- **Web app:** Streamlit
- **Environment:** Python package (local), Streamlit app, or Google Colab + Google Drive (notebook)

## How to Run

### Option A: Interactive web app (Streamlit)

```bash
pip install -r requirements.txt
streamlit run app.py
```

In the sidebar you can remove assets or type any Yahoo Finance ticker into the **Assets** box and press Enter to add it, change the date range and set the risk-free rate: a fixed rate (4% by default, as in the original study) or the **historical 13-week Treasury bill yield**, averaged over the dates each number covers (about 1.6% over 2006–2025). Under **Backtest assumptions** you choose how often backtested portfolios rebalance (yearly by default, or quarterly, monthly, daily or never) and the trading cost charged on every dollar traded (0.10% by default). **Each asset's full history** (on by default) measures every asset over all of its own trading days, so a late listing such as META (2012) no longer hides the 2008 crash for the others: with it on, SPY's worst drop is 55% (2007–2009) instead of 34% (2020), and NVDA's is 85% with 8½ years below its old peak. Walk-forward backtests add each late listing once it has a year of history, so they can start in 2007. Turn it off to reproduce the original study's shared window. A ticker with no prices in the chosen dates (for example, a stock that listed after the end date) is skipped with an explanation. Turn on **Use latest data** to extend the analysis to the most recent trading day.

The app is designed to explain itself. A **getting-started guide** under the title describes what each tab answers, every metric has a plain-language tooltip, and each tab shows a 💡 **takeaway** written from the current selection (for example, which asset earned the most per unit of risk, or how long an asset stayed below its old peak). The app has six tabs:

- **Risk vs. return:** headline numbers, a growth-vs-volatility scatter plot colored by K-Means tier, Sharpe ratio rankings, a **correlation heatmap** of daily returns (which assets actually rise and fall together; with the defaults SPY and QQQ score 0.93 and the average pair 0.57) and the full metrics table.
- **Price history:** growth of $1 and drawdown charts, with up to 3 assets highlighted.
- **Optimal portfolio:** max-Sharpe weights and a backtest against an equal-weight portfolio and SPY. Holdings drift with prices between rebalances, each trade pays the trading cost, and a **Yearly turnover** column shows how much each strategy trades.
  - **Optimize for:** **Highest Sharpe ratio** (the original study) or **Lowest volatility**, which ignores past returns and tends to give steadier weights.
  - **Max weight per asset:** caps any single holding at **20% by default** (adjustable from the smallest feasible cap up to 100%, meaning no cap as in the original study), so the optimizer has to diversify. On the shared window, the 20% cap cuts the walk-forward max-Sharpe worst drop from 58% to 51% with a similar Sharpe ratio (1.07 vs. 1.05), and the in-sample mix holds no more than 20% of anything instead of 57% in NVDA.
  - **Backtest period:** a date slider picks the window to backtest; every strategy starts with $1 on its first day.
  - **Animated replay:** press **▶ Play** to watch the backtest unfold day by day, with each line labeled by its current value. You can also Pause, Replay, drag the date scrubber under the chart, and pick the animation speed.
  - **In-sample (hindsight):** one set of weights fit on the chosen period, then tested on that same period (the original study).
  - **Walk-forward (out-of-sample):** the weights are re-solved yearly, quarterly or monthly using only past data (all of it, or the last 3 or 5 years), including history from before the backtest period. They are held until the next re-optimization. A heatmap shows the weights chosen at each date. With the defaults (each asset's full history, a 20% cap per asset, yearly rebalancing, 0.10% trading costs), walk-forward max-Sharpe runs from Jan 2007 to Dec 2025 and scores a Sharpe ratio of 0.81, behind a simple equal split (0.87) and well ahead of SPY (0.35). On the shared window (full history off, Jan 2014 – Dec 2025) it scores 1.07, beating SPY (0.55) but trailing the equal split (1.14), while weights fit with hindsight on the same dates reach 1.28. With no cap, daily rebalancing and no costs, as in the original study, those figures are 1.01, 0.55, 1.08 and 1.42.
- **My portfolio:** enter your own weights, a starting amount and a monthly deposit, and see how the mix would have grown against SPY alone and an equal split of the same holdings, with the same deposits, rebalancing and costs. It uses only the history of the assets you hold (plus SPY), so a late listing you don't own doesn't shorten it. Nothing you enter is saved.
- **Tableau dashboard:** the original dashboard, embedded.
- **Methodology:** formulas, questions to ask as a long-term investor, what the tool can't tell you, and the original findings.

The app has a light theme and a **night (dark) theme**. It follows your system setting by default; to switch, open the **⋮** menu in the top-right corner and choose **Light**, **Dark** or **System**. The charts switch along with the rest of the page.

Prices are cached for 1 hour, so the latest data refreshes during the trading day. If Yahoo Finance can't be reached, the app uses the price snapshot in `data/prices_snapshot.csv`.

### Option B: Python pipeline (command line)

```bash
pip install -r requirements.txt
python -m growth_investing
```

The pipeline prints the metrics, cluster tiers and optimal weights, then writes all CSVs to `output/`. Optional flags:

```bash
python -m growth_investing --start 2015-01-01 --end 2026-01-01   # custom timeframe
python -m growth_investing --tickers my_tickers.txt              # custom asset universe
python -m growth_investing --output-dir results --risk-free-rate 0.045
python -m growth_investing --end 2026-12-31 --save-snapshot      # refresh the app's offline snapshot
```

Defaults such as dates, risk-free rate, number of clusters and file names are set in `growth_investing/config.py`.

Run the unit tests (standard library only, no network needed):

```bash
python -m unittest discover tests
```

### Option C: Notebook (Google Colab)

1. Open `growth_investing_project.ipynb` in **Google Colab**.
2. Create the folder `MyDrive/DE200_Project/` in Google Drive and upload `tickers.txt` to it.
3. Run all cells in order. The first cell installs `yfinance` and mounts Google Drive.
4. The CSV outputs appear in `MyDrive/DE200_Project/`.

With Option B or C, connect `historical_prices_20yr_tableau_ready.csv` and `optimized_mag7_weights.csv` to Tableau to rebuild the dashboard.

## Repository Structure

```
growth_investing/
├── app.py                 # Streamlit web app
├── growth_investing/      # Analysis package, shared by the app and the CLI
│   ├── __init__.py        # Package marker
│   ├── __main__.py        # Enables `python -m growth_investing`
│   ├── main.py            # CLI pipeline: extract → metrics → ML → optimization → export
│   ├── config.py          # Dates, risk-free rate, K-Means settings, file names
│   ├── extract.py         # Load tickers, download prices, save/load snapshot
│   ├── metrics.py         # Daily returns, CAGR, volatility, Sharpe, max drawdown
│   ├── clustering.py      # K-Means risk/reward tiers
│   ├── optimization.py    # Max-Sharpe / min-volatility portfolios (optional cap) + walk-forward backtest
│   ├── backtest.py        # Account simulation: rebalancing, trading costs, contributions
│   └── export.py          # Wide → long reshaping and merges for Tableau
├── tests/
│   ├── test_walk_forward.py          # Unit tests: no look-ahead, schedule, constraints
│   ├── test_backtest.py              # Unit tests: drift, rebalancing, costs, contributions
│   └── test_metrics.py               # Unit tests: historical risk-free rates, no look-ahead
├── data/
│   └── prices_snapshot.csv           # Offline price snapshot for the app
├── .streamlit/config.toml # Light and night (dark) themes
├── .devcontainer/devcontainer.json   # Dev container for GitHub Codespaces
├── .gitignore             # Ignores output/, caches and virtualenvs
├── growth_investing_project.ipynb   # Original notebook (narrative + code)
├── tickers.txt            # Asset universe (one ticker per line)
├── requirements.txt
└── README.md
```

## Team

| Member | Role | Contributions |
|---|---|---|
| **Theoneste Ndahimana** | Data Engineer & Quantitative Analyst | ETL pipeline architecture, `yfinance` extraction, data cleaning, financial metrics, mean-variance optimization |
| **Gunn Kim** | Data Analyst & Visualization Specialist | Tableau dashboard design, cluster scatter plots, portfolio allocation charts, comparative time-series views |

## AI Use & References

Google Gemini was used as a coding assistant for syntax debugging and for optimizing pandas (`.melt()`) and `scipy.optimize` constraint code. The team reviewed and validated all financial logic, project direction and final code.

1. Wall Street Prep: [CAGR](https://www.wallstreetprep.com/knowledge/cagr-compound-annual-growth-rate/)
2. The Motley Fool: [How to Calculate Annualized Volatility](https://www.fool.com/investing/how-to-calculate/annualized-volatility/)
3. Corporate Finance Institute: [Sharpe Ratio](https://corporatefinanceinstitute.com/resources/financial-modeling/sharpe-ratio-calculator/)
4. Corporate Finance Institute: [Maximum Drawdown](https://corporatefinanceinstitute.com/resources/career-map/sell-side/capital-markets/maximum-drawdown/)
5. [`yfinance` on PyPI](https://pypi.org/project/yfinance/)
6. scikit-learn: [`KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
7. SciPy: [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)

---

*This project is for educational purposes only and is not investment advice. Past performance does not guarantee future results.*
