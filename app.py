"""Streamlit web app for the Growth Investing project.

Run locally:  streamlit run app.py
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from growth_investing import config
from growth_investing.clustering import cluster_assets
from growth_investing.extract import (
    MissingTickersError,
    describe_missing,
    download_prices,
    load_snapshot,
    load_tickers,
    ticker_history_range,
)
from growth_investing.metrics import (
    compute_risk_metrics,
    daily_returns,
    portfolio_growth,
    series_stats,
)
from growth_investing.optimization import max_sharpe_portfolio, walk_forward_backtest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REPO_URL = "https://github.com/theoneste2028/Growth_Investing"
TABLEAU_URL = (
    "https://public.tableau.com/views/DE_200ProjectVisualizations/InteractiveDashboard"
    "?:language=en-US&:display_count=n&:origin=viz_share_link"
)
TABLEAU_EMBED_URL = (
    "https://public.tableau.com/views/DE_200ProjectVisualizations/InteractiveDashboard"
    "?:embed=y&:showVizHome=no&:display_count=n&:toolbar=yes"
)

# Validated categorical slots (colorblind-safe as a set of 3) + chart chrome
SERIES = ["#257de0", "#f47230", "#00b894"]
MUTED = "#c2c2c2"
GRID = "#e7e7e7"
INK = "#191919"
INK_2 = "#666666"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

DEFAULT_TICKERS = load_tickers(config.TICKERS_FILE)
MAX_TICKERS = 20

# Walk-forward backtest settings: label -> pandas period code / lookback in years
REBALANCE_OPTIONS = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}
LOOKBACK_OPTIONS = {"All past data (expanding)": None, "Last 5 years": 5, "Last 3 years": 3}
WF_NAME = "Walk-forward max-Sharpe"
HINDSIGHT_NAME = "Max-Sharpe (hindsight)"

st.set_page_config(page_title="Growth Investing: Mag-7 vs. Index Funds", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Data + analysis (cached)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=timedelta(hours=1), show_spinner="Fetching prices from Yahoo Finance...")
def fetch_live(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    # Failures raise and are not cached, so the next visit retries Yahoo.
    return download_prices(list(tickers), start, end)


@st.cache_data(show_spinner=False)
def fetch_snapshot(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return load_snapshot(config.SNAPSHOT_FILE, list(tickers), start, end)


def get_prices(tickers: tuple[str, ...], start: str, end: str) -> tuple[pd.DataFrame, str]:
    """Live download, falling back to the committed snapshot if Yahoo is unavailable.

    Raises MissingTickersError when Yahoo answered but some tickers have no prices
    in the dates, so the caller can skip them instead of switching to the snapshot.
    """
    try:
        return fetch_live(tickers, start, end), "live"
    except MissingTickersError as err:
        if len(err.tickers) < len(tickers):
            raise  # Yahoo works; these symbols just have no prices in the window
        live_error = err  # nothing came back at all, which may be an outage
    except Exception as err:
        live_error = err
    try:
        return fetch_snapshot(tickers, start, end), "snapshot"
    except Exception:
        if isinstance(live_error, MissingTickersError):
            raise live_error from None
        raise RuntimeError(
            f"Yahoo Finance couldn't be reached, and the offline snapshot only covers "
            f"{', '.join(DEFAULT_TICKERS)}. Try again in a few minutes. (Details: {live_error})"
        ) from None


@st.cache_data(ttl=timedelta(minutes=15), show_spinner="Checking ticker history...")
def history_ranges(tickers: tuple[str, ...]) -> dict:
    """First/last trading dates per ticker (None if Yahoo has none) to explain missing prices."""
    return {t: ticker_history_range(t) for t in tickers}


@st.cache_data(show_spinner="Running the analysis...")
def run_analysis(prices: pd.DataFrame, tickers: tuple[str, ...], rf: float) -> dict:
    days = config.TRADING_DAYS_PER_YEAR
    returns = daily_returns(prices)[list(tickers)]
    metrics = compute_risk_metrics(prices[list(tickers)], returns, rf, days)
    clustered = cluster_assets(metrics, config.N_CLUSTERS, config.RANDOM_STATE, config.CLUSTER_LABELS)
    weights = max_sharpe_portfolio(returns, rf, days)

    w = weights.set_index("Ticker")["Optimal_Weight"]
    equal = pd.Series(1 / len(tickers), index=list(tickers))
    strategies = {"Max-Sharpe portfolio": w, "Equal-weight": equal}
    if "SPY" in tickers:
        strategies["SPY only"] = pd.Series({"SPY": 1.0})

    growth, stats = {}, {}
    for name, wts in strategies.items():
        daily = returns @ wts.reindex(returns.columns).fillna(0.0)
        growth[name] = portfolio_growth(returns, wts)
        stats[name] = series_stats(daily, rf, days)

    return {
        "returns": returns,
        "clustered": clustered,
        "weights": weights,
        "growth": pd.DataFrame(growth),
        "strategy_stats": pd.DataFrame(stats).T,
    }


@st.cache_data(show_spinner="Running the walk-forward backtest...")
def run_walk_forward(
    returns: pd.DataFrame, rf: float, rebalance: str, lookback_years: int | None, hindsight: pd.Series
) -> dict:
    """Out-of-sample max-Sharpe backtest, compared with fixed-weight strategies over the same dates."""
    days = config.TRADING_DAYS_PER_YEAR
    wf_daily, wf_weights = walk_forward_backtest(returns, rf, days, rebalance, lookback_years)
    oos = returns.loc[wf_daily.index]

    daily = {
        WF_NAME: wf_daily,
        "Equal-weight": oos.mean(axis=1),
        HINDSIGHT_NAME: oos @ hindsight.reindex(oos.columns).fillna(0.0),
    }
    if "SPY" in oos.columns:
        daily["SPY only"] = oos["SPY"]

    return {
        "weights": wf_weights,
        "growth": pd.DataFrame({name: (1 + d).cumprod() for name, d in daily.items()}),
        "strategy_stats": pd.DataFrame({name: series_stats(d, rf, days) for name, d in daily.items()}).T,
    }


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 460, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family=FONT, color=INK_2, size=13),
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(font=dict(family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    axis = dict(gridcolor=GRID, linecolor=MUTED, zeroline=False, title_font=dict(color=INK_2))
    fig.update_xaxes(title=x_title, **axis)
    fig.update_yaxes(title=y_title, **axis)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"


def line_chart(df: pd.DataFrame, highlight: list[str], y_title: str, log: bool, fmt: str, tick_fmt: str) -> go.Figure:
    """Muted lines for context, up to 3 highlighted series labeled at their ends."""
    fig = go.Figure()
    colors = {name: SERIES[i] for i, name in enumerate(highlight)}
    for name in [c for c in df.columns if c not in colors] + list(colors):
        hl = name in colors
        series = df[name].dropna()
        fig.add_trace(go.Scatter(
            x=series.index, y=series, name=name, mode="lines",
            line=dict(color=colors.get(name, MUTED), width=2 if hl else 1),
            opacity=1 if hl else 0.8,
            hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>",
        ))
        if hl:
            fig.add_annotation(
                # Annotations on a log axis are positioned in log10 units
                x=series.index[-1], y=np.log10(series.iloc[-1]) if log else series.iloc[-1], text=f"<b>{name}</b>",
                showarrow=False, xanchor="left", xshift=6, font=dict(color=INK, size=12),
                yref="y",
            )
    style(fig, y_title=y_title)
    label_room = 20 + 8 * max((len(n) for n in highlight), default=0)
    fig.update_layout(showlegend=False, hovermode="x unified", margin=dict(r=label_room))
    fig.update_xaxes(range=[df.index.min(), df.index.max()])
    if log:
        # Pin ticks to a 1-2-5 sequence; Plotly's automatic log ticks crowd when a range crosses $1.
        lo, hi = np.nanmin(df.to_numpy()), np.nanmax(df.to_numpy())
        ticks = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                 for m in (1, 2, 5) if lo / 1.1 <= m * 10.0 ** e <= hi * 1.1]
        fig.update_yaxes(type="log", tickvals=ticks)
    fig.update_yaxes(tickformat=tick_fmt)
    return fig


PCT_COLS = ["CAGR", "Volatility", "Max Drawdown"]
METRIC_COLUMNS = {
    "CAGR": st.column_config.NumberColumn(format="%.1f%%"),
    "Volatility": st.column_config.NumberColumn(format="%.1f%%"),
    "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
    "Max Drawdown": st.column_config.NumberColumn(format="%.1f%%"),
}


def as_percent(df: pd.DataFrame) -> pd.DataFrame:
    """Scale fraction columns to 0-100 so tables show a consistent 1-decimal percent."""
    out = df.copy()
    out[PCT_COLS] = out[PCT_COLS] * 100
    return out


def label_positions(df: pd.DataFrame, x: str, y: str) -> pd.Series:
    """Put each scatter label above its point, or to the side if a neighbor is too close."""
    nx = (df[x] - df[x].min()) / ((df[x].max() - df[x].min()) or 1)
    ny = (df[y] - df[y].min()) / ((df[y].max() - df[y].min()) or 1)
    pos = pd.Series("top center", index=df.index)
    for a in df.index:
        for b in df.index:
            if a != b and abs(nx[a] - nx[b]) < 0.12 and abs(ny[a] - ny[b]) < 0.08:
                pos[a] = "middle left" if nx[a] < nx[b] else "middle right"
    return pos


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    selected = st.multiselect(
        "Assets", options=DEFAULT_TICKERS, default=DEFAULT_TICKERS, accept_new_options=True,
        placeholder="Type a ticker, e.g. AVGO, and press Enter",
        help="Remove assets with ×, or type any Yahoo Finance symbol (e.g. AVGO, BRK-B, VTI) "
             "and press Enter to add it. Separate several with commas.",
    )
    start = st.date_input("Start date", value=date.fromisoformat(config.START_DATE),
                          min_value=date(1990, 1, 1), max_value=date.today())
    use_latest = st.toggle("Use latest data", value=False,
                           help="Extend the end date to the most recent trading day instead of the study's 2025 cutoff.")
    if use_latest:
        end = date.today() + timedelta(days=1)  # end is exclusive, so this includes today
        st.caption("End date: most recent trading day")
    else:
        end = st.date_input("End date (exclusive)", value=date.fromisoformat(config.END_DATE),
                            min_value=date(1990, 1, 2), max_value=date.today() + timedelta(days=1))
    rf = st.slider("Risk-free rate", 0.0, 8.0, config.RISK_FREE_RATE * 100, 0.25, format="%.2f%%") / 100

    st.caption(
        f"The defaults reproduce the original study: {config.START_DATE[:4]}–2025, "
        f"9 assets, {config.RISK_FREE_RATE:.0%} risk-free rate."
    )
    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO_URL})  \n[Tableau Public dashboard]({TABLEAU_URL})")

# Typed entries may be lowercase or comma-separated ("avgo, vti"); normalize and de-duplicate.
tickers = tuple(dict.fromkeys(
    t.strip().upper() for entry in selected for t in entry.split(",") if t.strip()
))

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Growth Investing: Mag-7 vs. Index Funds")
st.markdown(
    "Do the outsized returns of the **Magnificent 7** tech stocks justify their risk, "
    "or do broad index funds like **SPY** and **QQQ** deliver better risk-adjusted performance? "
    "Change the assets, dates or risk-free rate in the sidebar to rerun the analysis."
)
st.caption("DE200 class project by Gunn Kim & Theoneste Ndahimana · For education only, not investment advice.")

if len(tickers) < config.N_CLUSTERS:
    st.warning(f"Select at least {config.N_CLUSTERS} assets to run the clustering and optimization.")
    st.stop()
if len(tickers) > MAX_TICKERS:
    st.warning(f"Please select at most {MAX_TICKERS} assets.")
    st.stop()
if start >= end:
    st.warning("The start date must be before the end date.")
    st.stop()

def skip_notes(reasons: list[str]) -> str:
    """Bulleted reasons, plus a hint when a recent listing falls after the end date."""
    notes = "\n".join(f"- {r}" for r in reasons)
    if not use_latest and any("after the end date" in r for r in reasons):
        notes += "\n\nTurn on **Use latest data** in the sidebar to include recent listings."
    return notes


skipped: list[str] = []
try:
    try:
        prices, source = get_prices(tickers, start.isoformat(), end.isoformat())
    except MissingTickersError as err:
        # Skip symbols with no prices in the dates and analyze the rest.
        ranges = history_ranges(tuple(err.tickers))
        if len(err.tickers) == len(tickers) and all(r is None for r in ranges.values()):
            # Every symbol came back empty, even its full history: most likely Yahoo is down.
            raise RuntimeError(
                "Yahoo Finance returned no data for any of the selected assets. Check the symbols; "
                "if they're right, Yahoo may be temporarily unavailable, so try again in a few minutes. "
                "The offline snapshot only covers "
                f"{', '.join(DEFAULT_TICKERS)}."
            ) from None
        skipped = [describe_missing(t, ranges[t], start.isoformat(), end.isoformat()) for t in err.tickers]
        tickers = tuple(t for t in tickers if t not in err.tickers)
        if len(tickers) < config.N_CLUSTERS:
            raise
        prices, source = get_prices(tickers, start.isoformat(), end.isoformat())
except MissingTickersError:
    st.error(
        f"Fewer than {config.N_CLUSTERS} of the selected assets have prices in these dates, "
        f"so the analysis can't run.\n\n" + skip_notes(skipped)
    )
    st.stop()
except Exception as err:
    st.error(f"Couldn't load prices. {err}")
    st.stop()

if skipped:
    st.warning(
        f"Skipped {len(skipped)} asset{'s' if len(skipped) > 1 else ''} with no prices in these dates:\n\n"
        + skip_notes(skipped)
    )

st.caption(
    f"Data: {prices.index.min():%b %d, %Y} – {prices.index.max():%b %d, %Y} "
    "(daily closing prices from Yahoo Finance)"
)

if source == "snapshot":
    st.info(
        f"Yahoo Finance is unavailable right now, so this page uses the saved price snapshot "
        f"(data through {prices.index.max():%b %d, %Y})."
    )

try:
    result = run_analysis(prices, tickers, rf)
except Exception as err:
    st.error(f"The analysis couldn't run on this selection: {err}")
    st.stop()

returns = result["returns"]
clustered = result["clustered"]
weights = result["weights"]
if len(returns) < 60:
    st.warning("Fewer than 60 trading days overlap across these assets, so the results won't be meaningful.")

window_start, window_end = returns.index.min(), returns.index.max()
latest_ipo = prices.apply(lambda s: s.first_valid_index()).idxmax()
window_limited = window_start > pd.Timestamp(start) + pd.Timedelta(days=10)

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
best_sharpe = clustered["Sharpe Ratio"].idxmax()
best_cagr = clustered["CAGR"].idxmax()
low_vol = clustered["Volatility"].idxmin()
low_dd = clustered["Max Drawdown"].idxmax()
k1.metric("Best risk-adjusted return", best_sharpe, f"Sharpe {clustered.loc[best_sharpe, 'Sharpe Ratio']:.2f}", delta_color="off", delta_arrow="off")
k2.metric("Highest growth", best_cagr, f"CAGR {pct(clustered.loc[best_cagr, 'CAGR'])}", delta_color="off", delta_arrow="off")
k3.metric("Lowest volatility", low_vol, f"{pct(clustered.loc[low_vol, 'Volatility'])} a year", delta_color="off", delta_arrow="off")
k4.metric("Smallest max drawdown", low_dd, pct(clustered.loc[low_dd, "Max Drawdown"]), delta_color="off", delta_arrow="off")

tab_rr, tab_hist, tab_opt, tab_tab, tab_method = st.tabs(
    ["Risk vs. return", "Price history", "Optimal portfolio", "Tableau dashboard", "Methodology"]
)

# ---------------------------------------------------------------------------
# Tab: Risk vs. return
# ---------------------------------------------------------------------------
with tab_rr:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Growth vs. volatility, grouped by K-Means tier")
        fig = go.Figure()
        positions = label_positions(clustered, "Volatility", "CAGR")
        for i, tier in enumerate(sorted(clustered["Cluster_Label"].unique())):
            d = clustered[clustered["Cluster_Label"] == tier]
            fig.add_trace(go.Scatter(
                x=d["Volatility"], y=d["CAGR"], name=tier, mode="markers+text",
                text=d.index, textposition=positions[d.index].tolist(), textfont=dict(color=INK, size=12),
                marker=dict(size=13, color=SERIES[i], line=dict(color="#ffffff", width=2)),
                customdata=d[["Sharpe Ratio", "Max Drawdown"]],
                hovertemplate=(
                    "<b>%{text}</b> · " + tier + "<br>CAGR %{y:.1%} · Volatility %{x:.1%}"
                    "<br>Sharpe %{customdata[0]:.2f} · Max drawdown %{customdata[1]:.1%}<extra></extra>"
                ),
            ))
        style(fig, y_title="CAGR (annual growth)", x_title="Annualized volatility")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        show(fig)
        st.caption("Tier names are arbitrary K-Means cluster IDs, not a ranking. Clusters use CAGR and volatility.")

    with right:
        st.subheader("Sharpe ratio (return per unit of risk)")
        ranked = clustered["Sharpe Ratio"].sort_values()
        fig = go.Figure(go.Bar(
            x=ranked, y=ranked.index, orientation="h",
            marker=dict(color=SERIES[0], cornerradius=4),
            text=[f"{v:.2f}" for v in ranked], textposition="outside", textfont=dict(color=INK),
            hovertemplate="%{y}: Sharpe %{x:.2f}<extra></extra>",
        ))
        style(fig, x_title="Sharpe ratio")
        fig.update_layout(bargap=0.35, showlegend=False)
        fig.update_xaxes(range=[min(0, ranked.min() * 1.2), ranked.max() * 1.2])
        show(fig)

    st.subheader("Risk and performance metrics")
    table = clustered.drop(columns=["Cluster"]).rename(columns={"Cluster_Label": "K-Means tier"})
    st.dataframe(as_percent(table.sort_values("Sharpe Ratio", ascending=False)),
                 width="stretch", column_config=METRIC_COLUMNS)
    st.caption(
        f"CAGR uses each asset's full trading history in the selected period. Volatility, drawdown and the "
        f"optimization use only the dates when every asset traded: **{window_start:%b %d, %Y} – {window_end:%b %d, %Y}**"
        + (f" (limited by {latest_ipo}'s first trading day)." if window_limited else ".")
    )

# ---------------------------------------------------------------------------
# Tab: Price history
# ---------------------------------------------------------------------------
with tab_hist:
    defaults = [t for t in ("NVDA", "SPY") if t in tickers] or list(tickers[:2])
    highlight = st.multiselect("Highlight up to 3 assets", options=list(tickers), default=defaults, max_selections=3)
    st.caption(
        f"Both charts cover the shared window **{window_start:%b %d, %Y} – {window_end:%b %d, %Y}**, the same "
        "data behind volatility and drawdown."
        + (f" Remove {latest_ipo} (or other late listings) to look further back." if window_limited else "")
    )

    growth = (1 + returns).cumprod()
    st.subheader("Growth of $1 (log scale)")
    show(line_chart(growth, highlight, "Value of $1 invested", log=True, fmt="$,.2f", tick_fmt="$,.2~f"))

    drawdowns = growth / growth.cummax() - 1
    st.subheader("Drawdown from previous peak")
    show(line_chart(drawdowns, highlight, "Drawdown", log=False, fmt=".1%", tick_fmt=".0%"))

    with st.expander("Show data table"):
        st.dataframe(growth.resample("ME").last().style.format("${:,.2f}"), width="stretch")

# ---------------------------------------------------------------------------
# Tab: Optimal portfolio
# ---------------------------------------------------------------------------
with tab_opt:
    mode = st.radio(
        "Backtest method", ["In-sample (hindsight)", "Walk-forward (out-of-sample)"], horizontal=True,
        help="In-sample picks one set of weights using the whole period, then tests them on that same period. "
             "Walk-forward re-optimizes on a schedule using only data available at the time.",
    )

    if mode == "In-sample (hindsight)":
        left, right = st.columns([2, 3], gap="large")

        with left:
            st.subheader("Max-Sharpe weights")
            w = weights.set_index("Ticker")["Optimal_Weight"].sort_values()
            fig = go.Figure(go.Bar(
                x=w, y=w.index, orientation="h",
                marker=dict(color=SERIES[0], cornerradius=4),
                text=[pct(v) for v in w], textposition="outside", textfont=dict(color=INK),
                hovertemplate="%{y}: %{x:.2%}<extra></extra>",
            ))
            style(fig, x_title="Portfolio weight")
            fig.update_layout(bargap=0.35, showlegend=False)
            fig.update_xaxes(tickformat=".0%", range=[0, max(w.max() * 1.25, 0.1)])
            show(fig)
            st.caption("Long-only, fully invested. Solved with SciPy's SLSQP by maximizing the Sharpe ratio.")

        with right:
            st.subheader("Backtest: growth of $1 (log scale)")
            g = result["growth"]
            show(line_chart(g, list(g.columns), "Value of $1 invested", log=True, fmt="$,.2f", tick_fmt="$,.2~f"))
            st.caption(
                "⚠️ **In-sample backtest.** The weights were chosen using this same price history, so the "
                "max-Sharpe line shows the best mix in hindsight, not a strategy you could have known in advance. "
                "Portfolios are rebalanced daily. Switch to **Walk-forward** above for an out-of-sample test."
            )

        st.subheader("Strategy comparison")
        st.dataframe(as_percent(result["strategy_stats"]), width="stretch", column_config=METRIC_COLUMNS)

    else:
        c1, c2 = st.columns(2)
        freq_label = c1.selectbox("Re-optimize", list(REBALANCE_OPTIONS),
                                  help="How often the max-Sharpe weights are recomputed.")
        lookback_label = c2.selectbox("Training data", list(LOOKBACK_OPTIONS),
                                      help="Which past returns each re-optimization may use.")
        rebalance = REBALANCE_OPTIONS[freq_label]

        hindsight = weights.set_index("Ticker")["Optimal_Weight"]
        try:
            wf = run_walk_forward(returns, rf, rebalance, LOOKBACK_OPTIONS[lookback_label], hindsight)
        except ValueError:
            st.warning(
                "Walk-forward needs at least one year of overlapping history before its first "
                "re-optimization. Choose an earlier start date or a shorter training window."
            )
        else:
            g, wf_weights = wf["growth"], wf["weights"]
            oos_start, oos_end = g.index.min(), g.index.max()

            st.subheader(f"Out-of-sample growth of $1, {oos_start:%b %Y} – {oos_end:%b %Y} (log scale)")
            highlight = [c for c in g.columns if c != HINDSIGHT_NAME]
            show(line_chart(g, highlight, "Value of $1 invested", log=True, fmt="$,.2f", tick_fmt="$,.2~f"))
            st.caption(
                f"On the first trading day of each {freq_label.lower().removesuffix('ly')}, "
                f"the weights are re-solved using only returns from before that day, then held (rebalanced daily) "
                f"until the next re-optimization. The first year of overlapping data is used only for training. "
                f"The gray line applies the hindsight weights to the same dates for reference."
            )

            st.subheader("Strategy comparison (same out-of-sample dates)")
            st.dataframe(as_percent(wf["strategy_stats"]), width="stretch", column_config=METRIC_COLUMNS)

            st.subheader("Weights chosen at each re-optimization")
            labels = wf_weights.index.to_period(rebalance).astype(str).tolist()
            many = len(labels) > 30
            fig = go.Figure(go.Heatmap(
                z=wf_weights.to_numpy(), x=list(wf_weights.columns), y=labels,
                zmin=0, zmax=1, xgap=2, ygap=0 if many else 2,
                colorscale=[[0, "#f4f8fd"], [1, "#5c9fe8"]],
                text=[[pct(v, 0) if v >= 0.005 else "" for v in row] for row in wf_weights.to_numpy()],
                texttemplate="" if many else "%{text}", textfont=dict(color=INK, size=12),
                hovertemplate="%{y} · %{x}: %{z:.1%}<extra></extra>",
                colorbar=dict(title=dict(text="Weight", side="top"), tickformat=".0%", thickness=12),
            ))
            style(fig, height=min(900, 120 + (14 if many else 30) * len(labels)))
            fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
            fig.update_xaxes(side="top", showgrid=False)
            show(fig)

            with st.expander("Show weights table"):
                table = wf_weights.copy()
                table.index = labels
                st.dataframe(table * 100, width="stretch",
                             column_config={t: st.column_config.NumberColumn(format="%.1f%%") for t in table.columns})

            st.caption(
                "⚠️ The weights use only past data, but the list of assets was still picked in hindsight "
                "(today's winners), and trading costs and taxes are ignored, so real results would be lower."
            )

# ---------------------------------------------------------------------------
# Tab: Tableau
# ---------------------------------------------------------------------------
with tab_tab:
    st.markdown(
        f"The original interactive dashboard, built in Tableau by Gunn Kim. "
        f"[Open it in a new tab]({TABLEAU_URL}) if it doesn't load below."
    )
    st.iframe(TABLEAU_EMBED_URL, height=900)

# ---------------------------------------------------------------------------
# Tab: Methodology
# ---------------------------------------------------------------------------
with tab_method:
    st.markdown(f"""
### Pipeline
1. **Extract:** daily closing prices (adjusted for splits and dividends) from Yahoo Finance via `yfinance`.
2. **Metrics:** using {config.TRADING_DAYS_PER_YEAR} trading days a year and the risk-free rate from the sidebar:
   - **CAGR** = (last price / first price)^(1 / years traded) − 1, over each asset's own history
   - **Volatility** = standard deviation of daily returns × √{config.TRADING_DAYS_PER_YEAR}
   - **Sharpe ratio** = (CAGR − risk-free rate) / volatility
   - **Max drawdown** = steepest fall from a previous peak
3. **K-Means clustering:** assets are standardized on CAGR and volatility, then split into
   {config.N_CLUSTERS} tiers with scikit-learn. This shows which assets behave alike, so owning
   several of them isn't real diversification.
4. **Mean-variance optimization:** SciPy's SLSQP finds the long-only, fully invested weights
   that maximize the Sharpe ratio, using annualized mean returns and the covariance matrix.

### Caveats
- Volatility, drawdown and the optimization use only dates when **every** selected asset traded,
  so a late IPO (for example, META in 2012) shortens that window for all assets.
- The default optimal weights and backtest are **in-sample**: they are chosen with hindsight.
  The **Walk-forward** option re-optimizes yearly, quarterly or monthly using only past data,
  which is a fairer test. Past performance doesn't guarantee future results.
- The risk-free rate is a fixed assumption, not a historical series.
- If Yahoo Finance is unavailable, the app uses a saved price snapshot.

### Original findings ({config.START_DATE[:4]}–2025)
- **SPY** had the lowest volatility and drawdown but also the lowest Sharpe ratio.
- **AAPL** had the best risk-adjusted return (Sharpe 0.82), ahead of both index funds.
- The optimizer put **57% in NVDA, 25% in TSLA and 14% in GOOGL**, and gave SPY, QQQ, META and AMZN almost nothing.

[Full write-up and source code on GitHub]({REPO_URL})
""")
