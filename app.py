"""Streamlit web app for the Growth Investing project.

Run locally:  streamlit run app.py
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from growth_investing import config
from growth_investing.backtest import REBALANCE_OPTIONS, simulate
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
    RiskFreeRate,
    compute_risk_metrics,
    daily_returns,
    series_stats,
)
from growth_investing.optimization import optimize_portfolio, walk_forward_backtest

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

# Validated categorical slots (colorblind-safe as a set of 3), readable on light and dark backgrounds
SERIES = ["#257de0", "#f47230", "#00b894"]
# Chart chrome works on both the light and the night (dark) theme: text colors are left to
# Streamlit's chart theme, which recolors them in the browser when the visitor switches themes,
# and the rest are translucent grays that read on either background.
MUTED = "rgba(128, 128, 128, 0.6)"
GRID = "rgba(128, 128, 128, 0.2)"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

DEFAULT_TICKERS = load_tickers(config.TICKERS_FILE)
TBILL_SYMBOL = "^IRX"  # 13-week US Treasury bill yield, in percent
MAX_TICKERS = 20

# Walk-forward backtest settings: label -> pandas period code / lookback in years
REOPTIMIZE_OPTIONS = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}
LOOKBACK_OPTIONS = {"All past data (expanding)": None, "Last 5 years": 5, "Last 3 years": 3}
OBJECTIVE_OPTIONS = {"Highest Sharpe ratio": "max_sharpe", "Lowest volatility": "min_volatility"}
OBJECTIVE_NAMES = {"max_sharpe": "max-Sharpe", "min_volatility": "min-volatility"}


def wf_name(objective: str) -> str:
    return f"Walk-forward {OBJECTIVE_NAMES[objective]}"


def hindsight_name(objective: str) -> str:
    name = OBJECTIVE_NAMES[objective]
    return f"{name[0].upper()}{name[1:]} (hindsight)"


MIN_BACKTEST_DAYS = 60  # about 3 months of trading days
ANIMATION_FRAMES = 120
ANIMATION_SPEEDS = {"Slow": 120, "Normal": 60, "Fast": 25}  # milliseconds per frame
DEFAULT_MAX_WEIGHT = 20  # % of the optimized portfolio any one asset may hold by default

# "My portfolio" tab: an example mix to replace, and its comparison strategies
EXAMPLE_PORTFOLIO = {"SPY": 50, "QQQ": 20, "AAPL": 10, "MSFT": 10, "NVDA": 10}
MY_NAME = "My portfolio"
MY_EQUAL_NAME = "Equal split of my holdings"
DEPOSITS_NAME = "Money put in"

st.set_page_config(page_title="Growth Investing: Is the Growth Worth the Risk?", page_icon="📈", layout="wide")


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


@st.cache_data(ttl=timedelta(hours=1), show_spinner="Fetching Treasury bill rates...")
def fetch_tbill_rates(start: str, end: str) -> pd.Series:
    """Daily 13-week US Treasury bill yields (Yahoo symbol ^IRX) as annual fractions, e.g. 0.042."""
    return download_prices([TBILL_SYMBOL], start, end)[TBILL_SYMBOL].dropna() / 100


@st.cache_data(ttl=timedelta(minutes=15), show_spinner="Checking ticker history...")
def history_ranges(tickers: tuple[str, ...]) -> dict:
    """First/last trading dates per ticker (None if Yahoo has none) to explain missing prices."""
    return {t: ticker_history_range(t) for t in tickers}


@st.cache_data(show_spinner="Running the analysis...")
def run_analysis(prices: pd.DataFrame, tickers: tuple[str, ...], rf: RiskFreeRate, full_history: bool) -> dict:
    """Shared-window returns (every asset trading), each asset's own returns, and the clustered metrics.

    With `full_history`, each asset's volatility, drawdown and Sharpe ratio use all of its own trading
    days; otherwise only the shared window, as in the original study. CAGR always uses its own history.
    """
    days = config.TRADING_DAYS_PER_YEAR
    returns = daily_returns(prices)[list(tickers)]
    own = prices[list(tickers)].ffill().pct_change(fill_method=None).iloc[1:]  # NaN before each listing
    metrics = compute_risk_metrics(prices[list(tickers)], own if full_history else returns, rf, days)
    clustered = cluster_assets(metrics, config.N_CLUSTERS, config.RANDOM_STATE, config.CLUSTER_LABELS)
    return {"returns": returns, "own": own, "clustered": clustered}


@st.cache_data(show_spinner="Running the walk-forward backtest...")
def run_walk_forward(
    returns: pd.DataFrame, rf: RiskFreeRate, rebalance: str, lookback_years: int | None, objective: str, max_weight: float
) -> tuple[pd.Series, pd.DataFrame]:
    return walk_forward_backtest(returns, rf, config.TRADING_DAYS_PER_YEAR, rebalance, lookback_years,
                                 objective=objective, max_weight=max_weight)


@st.cache_data(show_spinner="Simulating your portfolio...")
def simulate_mine(
    returns: pd.DataFrame, weights: pd.Series, rf: RiskFreeRate, rebalance: str | None, cost: float,
    initial: float, monthly: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Your mix vs. SPY alone and an equal split of your holdings, with the same deposits, schedule and costs."""
    days = config.TRADING_DAYS_PER_YEAR
    held = list(weights[weights > 0].index)
    targets = {MY_NAME: weights}
    if len(held) > 1:
        targets[MY_EQUAL_NAME] = pd.Series(1 / len(held), index=held)
    if "SPY" in returns.columns and held != ["SPY"]:
        targets["SPY only"] = pd.Series({"SPY": 1.0})

    sims = {name: simulate(returns, t, rebalance, cost, initial, monthly, days) for name, t in targets.items()}
    stats = pd.DataFrame({name: series_stats(sim.returns, rf, days) for name, sim in sims.items()}).T
    stats["Yearly turnover"] = pd.Series({name: sim.turnover for name, sim in sims.items()})
    stats.insert(0, "Final value", pd.Series({name: sim.value.iloc[-1] for name, sim in sims.items()}))
    values = pd.DataFrame({name: sim.value for name, sim in sims.items()})
    values[DEPOSITS_NAME] = sims[MY_NAME].contributed
    return values, stats


@st.cache_data(show_spinner="Running the backtest...")
def compare_strategies(
    returns: pd.DataFrame, rf: RiskFreeRate, start: pd.Timestamp, end: pd.Timestamp,
    rebalance: str | None, cost: float, objective: str, max_weight: float, wf_weights: pd.DataFrame | None = None,
) -> dict:
    """Backtest each strategy over [start, end], rebalanced on the same schedule and charged the same costs.

    The hindsight optimized weights are fit on that same window. The walk-forward
    weights (if given) were chosen earlier using only data before each re-optimization;
    the account also trades to them whenever they change.
    """
    days = config.TRADING_DAYS_PER_YEAR
    period = returns.loc[start:end]
    targets, weights = {}, None
    if wf_weights is not None:
        targets[wf_name(objective)] = wf_weights
    if not period.isna().any().any():
        weights = optimize_portfolio(period, rf, days, objective, max_weight)
        targets[hindsight_name(objective)] = weights.set_index("Ticker")["Optimal_Weight"]
        targets["Equal-weight"] = pd.Series(1 / period.shape[1], index=period.columns)
    else:
        # Some assets list during the period: no hindsight fit, and the equal split covers the
        # assets trading at each re-optimization.
        rows = {}
        for date in wf_weights.index:
            day = period.index[period.index.searchsorted(max(date, period.index[0]))] \
                if date <= period.index[-1] else None
            if day is not None:
                trading = period.loc[day].notna()
                rows[day] = trading / trading.sum()
        targets["Equal-weight"] = pd.DataFrame(rows).T
    if "SPY" in period.columns and period["SPY"].notna().all():
        targets["SPY only"] = pd.Series({"SPY": 1.0})

    sims = {name: simulate(period, t, rebalance, cost, trading_days=days) for name, t in targets.items()}
    stats = pd.DataFrame({name: series_stats(sim.returns, rf, days) for name, sim in sims.items()}).T
    stats["Yearly turnover"] = pd.Series({name: sim.turnover for name, sim in sims.items()})
    return {
        "weights": weights,
        "growth": pd.DataFrame({name: sim.value for name, sim in sims.items()}),
        "strategy_stats": stats,
    }


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 460, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        font=dict(family=FONT, size=13),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(font=dict(family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    axis = dict(gridcolor=GRID, linecolor=MUTED, zeroline=False)
    fig.update_xaxes(title=x_title, **axis)
    fig.update_yaxes(title=y_title, **axis)
    return fig


def show(fig: go.Figure) -> None:
    # theme="streamlit" colors the text for the visitor's light or dark theme.
    st.plotly_chart(fig, theme="streamlit", width="stretch", config={"displaylogo": False})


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
                showarrow=False, xanchor="left", xshift=6, font=dict(size=12),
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


def spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart (same units as `ys`) so stacked labels don't overlap."""
    order = np.argsort(ys)
    out = list(ys)
    for prev, cur in zip(order, order[1:]):
        out[cur] = max(out[cur], out[prev] + min_gap)
    return out


def animated_growth_chart(g: pd.DataFrame, highlight: list[str], frame_ms: int) -> go.Figure:
    """Growth-of-$1 chart (log scale) that replays the backtest with Play/Pause/Replay and a date scrubber.

    It opens on the finished chart; each frame redraws the lines up to that day,
    with labels showing every highlighted strategy's current value.
    """
    fig = line_chart(g, highlight, "Value of $1 invested", log=True, fmt="$,.2f", tick_fmt="$,.2~f")
    names = [trace.name for trace in fig.data]
    lo, hi = np.log10(np.nanmin(g.to_numpy())), np.log10(np.nanmax(g.to_numpy()))
    pad = max(hi - lo, 0.1) * 0.05
    fig.update_yaxes(range=[lo - pad, hi + pad])  # fixed axes so the view doesn't jump while playing
    gap = (hi - lo + 2 * pad) * 0.06

    def annotations(upto: pd.DataFrame) -> list[dict]:
        last = upto.ffill().iloc[-1]
        ys = spread_labels([np.log10(last[n]) for n in highlight], gap)
        labels = [
            dict(x=upto.index[-1], y=y, yref="y", text=f"<b>{n}</b> ${last[n]:,.2f}", showarrow=False,
                 xanchor="left", xshift=6, font=dict(size=12))
            for n, y in zip(highlight, ys)
        ]
        date = dict(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                    text=f"{upto.index[-1]:%b %d, %Y}", font=dict(size=20), opacity=0.7)
        return labels + [date]

    step = max(1, len(g) // 400)  # thin the animation frames; the last frame is full detail
    cuts = sorted(set(np.linspace(2, len(g), min(ANIMATION_FRAMES, len(g) - 1)).astype(int)))
    frames = []
    for k in cuts:
        upto = g.iloc[:k]
        shown = upto if k == len(g) else pd.concat([upto.iloc[:-1:step], upto.iloc[[-1]]])
        frames.append(go.Frame(
            name=str(k),
            data=[go.Scatter(x=shown.index, y=shown[n]) for n in names],
            traces=list(range(len(names))),
            layout=dict(annotations=annotations(upto)),
        ))
    fig.frames = frames

    play = {"frame": {"duration": frame_ms, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}
    every = max(1, len(frames) // 6)
    label_room = 30 + 8 * max(len(n) + 10 for n in highlight)
    fig.layout.annotations = annotations(g)  # replace line_chart's name-only labels
    fig.update_layout(
        height=560,
        margin=dict(r=label_room, t=60, b=90),
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False, x=0, y=1.03, xanchor="left", yanchor="bottom",
            pad=dict(t=0, r=10), font=dict(size=12), bgcolor=GRID, bordercolor=MUTED,
            buttons=[
                dict(label="▶ Play", method="animate", args=[None, {**play, "fromcurrent": True}]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                dict(label="↺ Replay", method="animate", args=[[f.name for f in frames], play]),
            ],
        )],
        sliders=[dict(
            active=len(frames) - 1, x=0, len=1, y=-0.07, xanchor="left", yanchor="top",
            pad=dict(t=0, b=0), currentvalue=dict(visible=False), font=dict(size=11),
            bgcolor=GRID, bordercolor=MUTED, activebgcolor=SERIES[0], tickcolor=MUTED,
            steps=[dict(
                method="animate", label=f"{g.index[int(f.name) - 1]:%b %Y}" if i % every == 0 else "",
                args=[[f.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate",
                                 "transition": {"duration": 0}}],
            ) for i, f in enumerate(frames)],
        )],
    )
    return fig


def backtest_period(first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    """Date-range slider for the backtest window plus an animation-speed control."""
    c1, c2 = st.columns([4, 1])
    lo, hi = first.date(), last.date()
    start_d, end_d = c1.slider(
        "Backtest period", min_value=lo, max_value=hi, value=(lo, hi), format="MMM D, YYYY",
        help="Drag either end to backtest a shorter window. Every strategy starts with $1 on the first day.",
    )
    speed = c2.select_slider("Animation speed", list(ANIMATION_SPEEDS), value="Normal")
    return pd.Timestamp(start_d), pd.Timestamp(end_d), ANIMATION_SPEEDS[speed]


PCT_COLS = ["CAGR", "Volatility", "Max Drawdown", "Yearly turnover"]
# Plain-language definitions, shown as tooltips on table headers and headline numbers.
HELP = {
    "CAGR": "Compound annual growth rate: the steady yearly return that would turn the first price into the "
            "last one. Higher is better, but it says nothing about how bumpy the ride was.",
    "Volatility": "How much the price swings, as the yearly standard deviation of daily returns. Higher means "
                  "bigger ups and downs, and more chance of having to sell at a bad time.",
    "Sharpe Ratio": "Return earned above the risk-free rate for each unit of volatility. It answers: was the "
                    "growth worth the risk? Above 1 is strong for a single asset; compare assets with each other.",
    "Max Drawdown": "The worst fall from a previous peak, for example -50% means half the value was lost at one "
                    "point. Ask yourself whether you would have held on through it.",
    "Yearly turnover": "Share of the portfolio bought or sold in an average year. More trading means more costs "
                       "and, in a taxable account, more taxes. Buy and hold is 0%.",
}
METRIC_COLUMNS = {
    "CAGR": st.column_config.NumberColumn(format="%.1f%%", help=HELP["CAGR"]),
    "Volatility": st.column_config.NumberColumn(format="%.1f%%", help=HELP["Volatility"]),
    "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f", help=HELP["Sharpe Ratio"]),
    "Max Drawdown": st.column_config.NumberColumn(format="%.1f%%", help=HELP["Max Drawdown"]),
    "Yearly turnover": st.column_config.NumberColumn(format="%.0f%%", help=HELP["Yearly turnover"]),
}


def as_percent(df: pd.DataFrame) -> pd.DataFrame:
    """Scale fraction columns to 0-100 so tables show a consistent 1-decimal percent."""
    out = df.copy()
    cols = [c for c in PCT_COLS if c in out.columns]
    out[cols] = out[cols] * 100
    return out


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> str:
    months = round((b - a).days / 30.44)
    years, rest = divmod(months, 12)
    parts = ([f"{years} year{'s' if years > 1 else ''}"] if years else []) + \
            ([f"{rest} month{'s' if rest > 1 else ''}"] if rest or not years else [])
    return " ".join(parts)


def drawdown_story(name: str, value: pd.Series) -> str:
    """One sentence on an asset's worst fall: how deep, when, and how long until it got back to its peak."""
    value = value.dropna()
    drawdown = value / value.cummax() - 1
    trough = drawdown.idxmin()
    peak = value.loc[:trough].idxmax()
    back = value.loc[trough:][value.loc[trough:] >= value[peak]]
    story = f"**{name}** fell **{pct(-drawdown[trough], 0)}** from its peak ({peak:%b %Y} → {trough:%b %Y})"
    if len(back):
        return story + f" and was below that peak for **{months_between(peak, back.index[0])}**."
    return story + f" and was still below that peak at the end of the data, {months_between(peak, value.index[-1])} later."


def versus(a: float, b: float) -> str:
    """Compare two Sharpe ratios as displayed (2 decimals), so equal-looking numbers read as level."""
    a, b = round(a, 2), round(b, 2)
    return "ahead of" if a > b else "behind" if a < b else "level with"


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
    full_history = st.toggle(
        "Each asset's full history", value=True,
        help="**On:** each asset's volatility, drawdown, Sharpe ratio, correlations and charts use all of its own "
             "trading days in the selected dates, and walk-forward backtests add a late listing once it has a "
             "year of history. **Off:** everything uses only the dates when every selected asset traded (the "
             "original study), so one late listing, like META in 2012, hides earlier years such as the 2008 "
             "crash for all assets.",
    )
    rf_mode = st.radio(
        "Risk-free rate", ["Fixed", "Historical T-bill"], horizontal=True,
        help="The return you could earn with almost no risk. The Sharpe ratio only credits an asset for growth "
             "above this rate, so a higher rate makes risky assets look less attractive. **Fixed** uses one rate "
             "for every period (the original study used 4%). **Historical T-bill** uses the actual 13-week "
             "Treasury bill yield, averaged over the dates each number covers: near 0% in 2009–2015 and "
             "2020–2021, about 4–5% in 2007 and 2023–2024.",
    )
    fixed_rf = config.RISK_FREE_RATE
    if rf_mode == "Fixed":
        fixed_rf = st.slider("Fixed rate", 0.0, 8.0, config.RISK_FREE_RATE * 100, 0.25, format="%.2f%%") / 100
    rf: RiskFreeRate = fixed_rf

    if rf_mode == "Historical T-bill":
        try:
            rf = fetch_tbill_rates(start.isoformat(), end.isoformat())
            if rf.empty:
                raise ValueError("no rates in these dates")
            st.caption(f"Average 13-week T-bill yield over these dates: **{rf.mean():.2%}**.")
        except Exception:
            rf = fixed_rf
            st.warning(f"Treasury bill rates couldn't be loaded, so a fixed {fixed_rf:.0%} rate is used instead.")

    st.caption(
        f"The original study used {config.START_DATE[:4]}–2025, these 9 assets, a fixed "
        f"{config.RISK_FREE_RATE:.0%} rate, **Each asset's full history** off, daily rebalancing with no "
        "trading costs, and no cap per asset in the optimizer."
    )

    st.subheader("Backtest assumptions")
    rebalance_label = st.selectbox(
        "Rebalance", list(REBALANCE_OPTIONS),
        help="How often each backtested portfolio trades back to its target weights. Between rebalances, "
             "holdings drift with prices, as in a real account. Most long-term investors rebalance yearly or "
             "less; daily rebalancing (the original study) is unrealistic and costly.",
    )
    trade_cost = st.slider(
        "Trading cost", 0.0, 1.0, 0.10, 0.05, format="%.2f%%",
        help="Share of every dollar bought or sold lost to commissions, bid-ask spreads and price impact. "
             "Large US stocks and ETFs typically cost 0.01–0.10%. The first purchase is free, so this only "
             "charges for rebalancing. Taxes are not modeled.",
    ) / 100
    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO_URL})  \n[Tableau Public dashboard]({TABLEAU_URL})")
    st.caption("🌙 For the night theme, open the **⋮** menu (top right) and choose **Dark**.")

ASSUMPTIONS = (
    "bought and held (never rebalanced)" if REBALANCE_OPTIONS[rebalance_label] is None
    else f"rebalanced {rebalance_label.lower()}"
) + f", with {trade_cost:.2%} trading costs"

# Typed entries may be lowercase or comma-separated ("avgo, vti"); normalize and de-duplicate.
tickers = tuple(dict.fromkeys(
    t.strip().upper() for entry in selected for t in entry.split(",") if t.strip()
))

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Growth Investing: Is the Growth Worth the Risk?")
st.markdown(
    "Test any stocks, funds or your own portfolio against the index: how much they grew, how hard they fell, "
    "and whether the extra return paid for the extra risk. It starts with the original question: do the "
    "outsized returns of the **Magnificent 7** tech stocks justify their risk, or do broad index funds like "
    "**SPY** and **QQQ** deliver better risk-adjusted performance? Change the assets, dates or assumptions in "
    "the sidebar to rerun the analysis, or enter your own mix in the **My portfolio** tab."
)
st.caption("DE200 class project by Theoneste Ndahimana · For education only, not investment advice.")

with st.expander("📖 New here? How to use this app as a long-term investor"):
    st.markdown("""
A stock's growth rate alone can mislead. This app puts **return next to risk**, so you can judge
whether a holding's growth is worth the ride. Each tab answers one question:

| Tab | Question it answers |
|---|---|
| **Risk vs. return** | Which assets paid the most *for the risk they carried*, and which ones have similar risk profiles? |
| **Price history** | How deep did each asset fall, and how long did it take to recover? Could you have held on? |
| **Optimal portfolio** | How much better is the "perfect" mix than a simple one, and how much of that edge is just hindsight? |
| **My portfolio** | How would *your own* mix, with regular deposits, have done against simply buying SPY? |
| **Methodology** | How every number is calculated, and what this tool *can't* tell you. |

**Four ideas to keep in mind**
1. **Risk next to return.** The fastest grower is rarely the best *risk-adjusted* pick. Compare growth
   (CAGR) with the Sharpe ratio, which measures return earned per unit of risk.
2. **Losses are concrete.** A 50–70% drop is easy to read in a table and hard to live through.
   The drawdown chart shows what holding each asset actually felt like.
3. **Owning more isn't always diversifying.** Assets in the same K-Means tier had similar growth and risk
   profiles, and assets with a high correlation rose and fell on the same days, so holding several of them
   protects you less than it seems.
4. **Hindsight is powerful and misleading.** A portfolio picked *after the fact* always looks great.
   The walk-forward test shows what you could have known at the time.

**Try it:** add tickers you own or are considering in the sidebar (for example VTI or BRK-B), change the
dates to include a crash such as 2008 or 2022, and see how the picture changes. Hover over the **?** icons
and table column headers for plain-language definitions.
""")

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
    result = run_analysis(prices, tickers, rf, full_history)
except Exception as err:
    st.error(f"The analysis couldn't run on this selection: {err}")
    st.stop()

returns = result["returns"]  # shared window: dates when every asset traded
# What per-asset charts, correlations and walk-forward use: each asset's own history, or the shared window
asset_returns = result["own"] if full_history else returns
clustered = result["clustered"]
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
k1.metric("Best risk-adjusted return", best_sharpe, f"Sharpe {clustered.loc[best_sharpe, 'Sharpe Ratio']:.2f}",
          delta_color="off", delta_arrow="off", help=HELP["Sharpe Ratio"])
k2.metric("Highest growth", best_cagr, f"CAGR {pct(clustered.loc[best_cagr, 'CAGR'])}",
          delta_color="off", delta_arrow="off", help=HELP["CAGR"])
k3.metric("Lowest volatility", low_vol, f"{pct(clustered.loc[low_vol, 'Volatility'])} a year",
          delta_color="off", delta_arrow="off", help=HELP["Volatility"])
k4.metric("Smallest max drawdown", low_dd, pct(clustered.loc[low_dd, "Max Drawdown"]),
          delta_color="off", delta_arrow="off", help=HELP["Max Drawdown"])

tab_rr, tab_hist, tab_opt, tab_mine, tab_tab, tab_method = st.tabs(
    ["Risk vs. return", "Price history", "Optimal portfolio", "My portfolio", "Tableau dashboard", "Methodology"]
)

# ---------------------------------------------------------------------------
# Tab: Risk vs. return
# ---------------------------------------------------------------------------
with tab_rr:
    sharpe_of = clustered["Sharpe Ratio"]
    if best_cagr == best_sharpe:
        lead = (f"**{best_cagr}** both grew fastest ({pct(clustered.loc[best_cagr, 'CAGR'])} a year) and earned "
                f"the most per unit of risk (Sharpe {sharpe_of[best_sharpe]:.2f}).")
    else:
        lead = (f"**{best_cagr}** grew fastest ({pct(clustered.loc[best_cagr, 'CAGR'])} a year), but "
                f"**{best_sharpe}** earned the most per unit of risk (Sharpe {sharpe_of[best_sharpe]:.2f} vs. "
                f"{sharpe_of[best_cagr]:.2f}). The biggest grower isn't always the best deal once risk is counted.")
    st.info(f"💡 **Takeaway:** {lead}")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Growth vs. volatility, grouped by K-Means tier")
        fig = go.Figure()
        positions = label_positions(clustered, "Volatility", "CAGR")
        for i, tier in enumerate(sorted(clustered["Cluster_Label"].unique())):
            d = clustered[clustered["Cluster_Label"] == tier]
            fig.add_trace(go.Scatter(
                x=d["Volatility"], y=d["CAGR"], name=tier, mode="markers+text",
                text=d.index, textposition=positions[d.index].tolist(), textfont=dict(size=12),
                marker=dict(size=13, color=SERIES[i], line=dict(color=GRID, width=1)),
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
        tiers = clustered.groupby("Cluster_Label").apply(lambda d: list(d.index), include_groups=False)
        alike = [f"{', '.join(m)} ({t})" for t, m in tiers.items() if len(m) > 1]
        st.caption(
            "**How to read it:** up and to the left is best, more growth for less swing. Each color is a "
            "K-Means tier: assets with similar growth and volatility. "
            + (f"Same-tier groups here: {'; '.join(alike)}. Owning several from one tier adds less variety "
               "than it seems. " if alike else "")
            + "The correlation heatmap below shows which assets actually move together. "
            + "Tier names are cluster IDs, not a ranking."
        )

    with right:
        st.subheader("Sharpe ratio (return per unit of risk)")
        ranked = clustered["Sharpe Ratio"].sort_values()
        fig = go.Figure(go.Bar(
            x=ranked, y=ranked.index, orientation="h",
            marker=dict(color=SERIES[0], cornerradius=4),
            text=[f"{v:.2f}" for v in ranked], textposition="outside",
            hovertemplate="%{y}: Sharpe %{x:.2f}<extra></extra>",
        ))
        style(fig, x_title="Sharpe ratio")
        fig.update_layout(bargap=0.35, showlegend=False)
        fig.update_xaxes(range=[min(0, ranked.min() * 1.2), ranked.max() * 1.2])
        show(fig)
        st.caption(
            "**How to read it:** longer bars earned more return above the risk-free rate for each unit of "
            "volatility. A fast grower can rank low here if its price swung wildly. Raise the risk-free rate "
            "in the sidebar to see how the ranking holds up."
        )

    st.subheader("Do they move together? Correlation of daily returns")
    corr = asset_returns.corr()  # pairwise: each pair over the dates both traded
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    (a1, b1), (a2, b2) = pairs.idxmax(), pairs.idxmin()
    st.info(
        f"💡 **Takeaway:** **{a1} and {b1}** moved together the most ({pairs.max():.2f}), so holding both adds "
        f"little diversification. **{a2} and {b2}** "
        + (f"tended to move in opposite directions ({pairs.min():.2f}), which is what cushions a portfolio in a "
           "sell-off." if pairs.min() < 0 else f"moved together the least ({pairs.min():.2f}).")
        + f" The average "
        f"pair scores {pairs.mean():.2f}"
        + (": these assets mostly rise and fall together, so a market drop hits nearly all of them at once."
           if pairs.mean() >= 0.5 else ".")
    )
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1, xgap=2, ygap=2,
        # Opaque cells so Plotly picks a readable label color on either theme
        colorscale=[[0, "#c4561b"], [0.5, "#f2f2f2"], [1, "#2a6fc9"]],
        text=[[f"{v:.2f}" for v in row] for row in corr.to_numpy()], texttemplate="%{text}",
        textfont=dict(size=12),
        hovertemplate="%{y} & %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(title=dict(text="Correlation", side="top"), thickness=12, tickvals=[-1, -0.5, 0, 0.5, 1]),
    ))
    style(fig, height=max(320, 60 + 42 * len(corr)))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    show(fig)
    st.caption(
        "**How to read it:** 1 means two assets always moved in the same direction on the same days, 0 means "
        "no relationship, and negative means they tended to move in opposite directions. Real diversification "
        "comes from holdings with low correlation, such as bonds or other countries' stocks: add tickers like "
        "TLT, GLD or VXUS in the sidebar to compare. "
        + ("Each pair uses the dates both assets traded." if full_history else "Based on the shared window.")
    )

    st.subheader("Risk and performance metrics")
    table = clustered.drop(columns=["Cluster"]).rename(columns={"Cluster_Label": "K-Means tier"})
    st.dataframe(as_percent(table.sort_values("Sharpe Ratio", ascending=False)),
                 width="stretch", column_config=METRIC_COLUMNS)
    if full_history:
        st.caption(
            "Every measure uses each asset's own trading history in the selected dates, so an asset that listed "
            "later is measured over fewer years (and may have missed a crash such as 2008). Turn off **Each "
            "asset's full history** in the sidebar to compare all assets over the same dates."
        )
    else:
        st.caption(
            f"CAGR uses each asset's full trading history in the selected period. Volatility, drawdown and "
            f"Sharpe use only the dates when every asset traded: **{window_start:%b %d, %Y} – "
            f"{window_end:%b %d, %Y}**"
            + (f" (limited by {latest_ipo}'s first trading day). Turn on **Each asset's full history** in the "
               "sidebar to look further back." if window_limited else ".")
        )

# ---------------------------------------------------------------------------
# Tab: Price history
# ---------------------------------------------------------------------------
with tab_hist:
    defaults = [t for t in ("NVDA", "SPY") if t in tickers] or list(tickers[:2])
    highlight = st.multiselect("Highlight up to 3 assets", options=list(tickers), default=defaults, max_selections=3)
    if full_history:
        st.caption("Each line starts at $1 on the asset's first trading day in the selected dates.")
    else:
        st.caption(
            f"Both charts cover the shared window **{window_start:%b %d, %Y} – {window_end:%b %d, %Y}**, the same "
            "data behind volatility and drawdown."
            + (f" Turn on **Each asset's full history** in the sidebar to look further back." if window_limited else "")
        )

    growth = (1 + asset_returns).cumprod()
    st.subheader("Growth of $1 invested")
    show(line_chart(growth, highlight, "Value of $1 invested", log=True, fmt="$,.2f", tick_fmt="$,.2~f"))
    st.caption(
        "**How to read it:** the vertical axis rises in multiples ($1, $2, $5, $10…), so equal steps mean equal "
        "percentage gains and a steady grower draws a straight line. Gray lines are the other assets, for context."
    )

    drawdowns = growth / growth.cummax() - 1
    st.subheader("Drawdown from previous peak")
    if highlight:
        st.info("💡 **Could you have held on?** " + " ".join(drawdown_story(n, growth[n]) for n in highlight))
    show(line_chart(drawdowns, highlight, "Drawdown", log=False, fmt=".1%", tick_fmt=".0%"))
    st.caption(
        "**How to read it:** each dip shows how far below its previous high the asset was. Deeper and wider "
        "dips were harder to sit through. Long-term returns only reach investors who stay invested through "
        "these, so a smaller drawdown can be worth some lost growth if it keeps you from selling at the bottom."
    )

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
    st.caption(
        "**In-sample** asks: *looking back, what was the best mix?* **Walk-forward** asks: *if you had followed "
        "the same rule in real time, what would you have earned?* The gap between them shows how much of a "
        "\"perfect\" portfolio comes from knowing the future. Both are compared with two simple choices: an "
        "equal split across all assets, and holding only SPY."
    )
    c1, c2 = st.columns(2)
    objective_label = c1.radio(
        "Optimize for", list(OBJECTIVE_OPTIONS), horizontal=True,
        help="**Highest Sharpe ratio** seeks the most return per unit of risk, which relies on past returns "
             "repeating. **Lowest volatility** seeks the smoothest ride and ignores past returns, which are the "
             "least reliable input, so its weights tend to be steadier.",
    )
    min_cap = int(np.ceil(100 / len(tickers) / 5) * 5)  # a fully invested portfolio needs at least 1/n each
    max_weight = c2.slider(
        "Max weight per asset", min_cap, 100, max(DEFAULT_MAX_WEIGHT, min_cap), 5, format="%d%%",
        help=f"Caps how much of the portfolio any one asset may get ({DEFAULT_MAX_WEIGHT}% by default), so the "
             "optimizer has to spread the money instead of betting on a few recent winners. 100% means no cap "
             f"(the original study). It can't go below {min_cap}% with {len(tickers)} assets.",
    ) / 100
    objective = OBJECTIVE_OPTIONS[objective_label]
    rule = OBJECTIVE_NAMES[objective]
    WF_NAME, HINDSIGHT_NAME = wf_name(objective), hindsight_name(objective)
    cap_note = "no cap per asset" if max_weight >= 1 else f"at most {max_weight:.0%} per asset"

    if mode == "In-sample (hindsight)":
        if window_limited:
            st.caption(
                f"In-sample fits one mix to dates when every asset traded, so it starts at {latest_ipo}'s first "
                f"trading day ({window_start:%b %Y})."
                + (" Walk-forward lets late listings join as they go, so it can look further back."
                   if full_history else "")
            )
        bt_start, bt_end, frame_ms = backtest_period(returns.index.min(), returns.index.max())
        if len(returns.loc[bt_start:bt_end]) < MIN_BACKTEST_DAYS:
            st.warning("Choose a backtest period of at least 3 months.")
        else:
            cmp = compare_strategies(returns, rf, bt_start, bt_end, REBALANCE_OPTIONS[rebalance_label], trade_cost,
                                     objective, max_weight)
            table = cmp["strategy_stats"]
            top = cmp["weights"].set_index("Ticker")["Optimal_Weight"].nlargest(3)
            top = top[top >= 0.01]
            if objective == "max_sharpe":
                measure, fmt = "a Sharpe ratio of", lambda n: f"{table.loc[n, 'Sharpe Ratio']:.2f}"
            else:
                measure, fmt = "volatility of", lambda n: pct(table.loc[n, "Volatility"])
            st.info(
                f"💡 **Takeaway:** the {rule} mix in hindsight puts **{pct(top.sum(), 0)} in "
                f"{len(top)} asset{'s' if len(top) > 1 else ''}** ({', '.join(top.index)}) and reaches "
                f"{measure} {fmt(HINDSIGHT_NAME)}, vs. {fmt('Equal-weight')} for an equal split"
                + (f" and {fmt('SPY only')} for SPY alone" if "SPY only" in table.index else "")
                + ". "
                + ((("That's what betting on past winners looks like. " if objective == "max_sharpe" else
                     "The smoothest ride leans on the least volatile assets. ")
                    + "Try a lower **max weight per asset** above to force a more diversified mix, or switch")
                   if max_weight >= 1 and top.sum() > 0.6 else "Switch")
                + " to **Walk-forward** to see whether the same rule holds up without hindsight."
            )
            left, right = st.columns([2, 3], gap="large")

            with left:
                st.subheader(f"{HINDSIGHT_NAME.removesuffix(' (hindsight)')} weights")
                w = cmp["weights"].set_index("Ticker")["Optimal_Weight"].sort_values()
                fig = go.Figure(go.Bar(
                    x=w, y=w.index, orientation="h",
                    marker=dict(color=SERIES[0], cornerradius=4),
                    text=[pct(v) for v in w], textposition="outside",
                    hovertemplate="%{y}: %{x:.2%}<extra></extra>",
                ))
                style(fig, height=380, x_title="Portfolio weight")
                fig.update_layout(bargap=0.35, showlegend=False)
                fig.update_xaxes(tickformat=".0%", range=[0, max(w.max() * 1.25, 0.1)])
                show(fig)
                st.caption(
                    f"Fit on {bt_start:%b %d, %Y} – {bt_end:%b %d, %Y}. Long-only, fully invested, {cap_note}. "
                    "Solved with SciPy's SLSQP by "
                    + ("maximizing the Sharpe ratio." if objective == "max_sharpe" else "minimizing volatility.")
                )

            with right:
                st.subheader("Strategy comparison")
                st.dataframe(as_percent(cmp["strategy_stats"]), width="stretch", column_config=METRIC_COLUMNS)
                st.caption(
                    "⚠️ **In-sample backtest.** The weights were chosen using this same price history, so the "
                    f"{rule} line shows the best mix in hindsight, not a strategy you could have known in "
                    "advance. "
                    f"All portfolios are {ASSUMPTIONS} (change this in the sidebar). Switch to **Walk-forward** "
                    "above for an out-of-sample test."
                )

            st.subheader(f"Backtest: growth of $1, {bt_start:%b %Y} – {bt_end:%b %Y}")
            g = cmp["growth"]
            show(animated_growth_chart(g, list(g.columns), frame_ms))
            st.caption("Press **▶ Play** to replay the backtest day by day, or drag the date slider under the chart.")

    else:
        c1, c2 = st.columns(2)
        freq_label = c1.selectbox("Re-optimize", list(REOPTIMIZE_OPTIONS),
                                  help="How often the optimized weights are recomputed.")
        lookback_label = c2.selectbox("Training data", list(LOOKBACK_OPTIONS),
                                      help="Which past returns each re-optimization may use.")
        rebalance = REOPTIMIZE_OPTIONS[freq_label]

        try:
            wf_daily, wf_weights = run_walk_forward(asset_returns, rf, rebalance, LOOKBACK_OPTIONS[lookback_label],
                                                    objective, max_weight)
        except ValueError:
            st.warning(
                "Walk-forward needs at least one year of overlapping history before its first "
                "re-optimization. Choose an earlier start date or a shorter training window."
            )
        else:
            bt_start, bt_end, frame_ms = backtest_period(wf_daily.index.min(), wf_daily.index.max())
            if len(wf_daily.loc[bt_start:bt_end]) < MIN_BACKTEST_DAYS:
                st.warning("Choose a backtest period of at least 3 months.")
            else:
                cmp = compare_strategies(asset_returns, rf, bt_start, bt_end, REBALANCE_OPTIONS[rebalance_label],
                                         trade_cost, objective, max_weight, wf_weights)
                g = cmp["growth"]
                stats = cmp["strategy_stats"]["Sharpe Ratio"]
                wf, eq = stats[WF_NAME], stats["Equal-weight"]
                hs = stats.get(HINDSIGHT_NAME)
                st.info(
                    f"💡 **Takeaway:** using only data available at the time, the {rule} rule turned $1 into "
                    f"**${g[WF_NAME].iloc[-1]:,.2f}** with a Sharpe ratio of **{wf:.2f}**, {versus(wf, eq)} a "
                    f"simple equal split ({eq:.2f})"
                    + (f" and {versus(wf, stats['SPY only'])} SPY alone ({stats['SPY only']:.2f})"
                       if "SPY only" in stats else "")
                    + (". Some assets weren't trading yet at the start of this period, so there's no hindsight "
                       "fit to compare with; move the start of the period later to see one." if hs is None else
                       f". The same rule with hindsight shows {hs:.2f}: that gap is what knowing the future "
                       "would have been worth, and why a backtested \"optimal\" portfolio usually overpromises."
                       if hs - wf >= 0.05 else
                       f". With hindsight the same rule shows {hs:.2f}, about the same, so this rule didn't "
                       "depend much on predicting the future.")
                )

                st.subheader(f"Out-of-sample growth of $1, {bt_start:%b %Y} – {bt_end:%b %Y}")
                highlight = [c for c in g.columns if c != HINDSIGHT_NAME]
                show(animated_growth_chart(g, highlight, frame_ms))
                st.caption(
                    f"Press **▶ Play** to replay the backtest day by day. On the first trading day of each "
                    f"{freq_label.lower().removesuffix('ly')}, the weights are re-solved using only returns from "
                    f"before that day (including any history before the backtest period), and the account trades to "
                    f"them. All portfolios are {ASSUMPTIONS} (change this in the sidebar). The earliest start "
                    f"allows a year of training data"
                    + (", and each late listing joins once it has a year of its own history; until then the "
                       "equal split also leaves it out. " if full_history else ". ")
                    + (f"The gray line is the {rule} mix fit on this same period with hindsight, for reference."
                       if hs is not None else "")
                )

                st.subheader("Strategy comparison (same dates)")
                st.dataframe(as_percent(cmp["strategy_stats"]), width="stretch", column_config=METRIC_COLUMNS)

                # Re-optimizations inside the period, plus the one already in force on its first day
                in_force = wf_weights.index[wf_weights.index <= bt_start].max()
                shown_weights = wf_weights.loc[in_force:bt_end]

                st.subheader("Weights chosen at each re-optimization")
                labels = shown_weights.index.to_period(rebalance).astype(str).tolist()
                many = len(labels) > 30
                fig = go.Figure(go.Heatmap(
                    z=shown_weights.to_numpy(), x=list(shown_weights.columns), y=labels,
                    zmin=0, zmax=1, xgap=2, ygap=0 if many else 2,
                    # Near-zero cells are a faint tint on either theme; the rest are opaque so Plotly
                    # picks a readable (dark or white) label for each cell.
                    colorscale=[[0, "rgba(92, 159, 232, 0.08)"], [0.01, "#d6e6fa"], [1, "#2a6fc9"]],
                    text=[[pct(v, 0) if v >= 0.005 else "" for v in row] for row in shown_weights.to_numpy()],
                    texttemplate="" if many else "%{text}", textfont=dict(size=12),
                    hovertemplate="%{y} · %{x}: %{z:.1%}<extra></extra>",
                    colorbar=dict(title=dict(text="Weight", side="top"), tickformat=".0%", thickness=12),
                ))
                style(fig, height=min(900, 120 + (14 if many else 30) * len(labels)))
                fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
                fig.update_xaxes(side="top", showgrid=False)
                show(fig)
                st.caption(
                    "**How to read it:** each row is one re-optimization, and darker cells got more of the money. "
                    "Big jumps from row to row mean the \"optimal\" mix leans heavily on recent history, which "
                    "is a sign of how fragile it is. Rebalancing that often would also cost fees and taxes."
                )

                with st.expander("Show weights table"):
                    table = shown_weights.copy()
                    table.index = labels
                    st.dataframe(table * 100, width="stretch",
                                 column_config={t: st.column_config.NumberColumn(format="%.1f%%") for t in table.columns})

                st.caption(
                    "⚠️ The weights use only past data, but the list of assets was still picked in hindsight "
                    "(today's winners), and taxes are ignored, so real results would be lower."
                )

# ---------------------------------------------------------------------------
# Tab: My portfolio
# ---------------------------------------------------------------------------
with tab_mine:
    st.markdown(
        "How would **your own mix** have done, with regular deposits, against simply buying **SPY** or splitting "
        "the money equally across the same holdings? Enter a weight for each asset you hold. To add a holding, "
        "type its ticker into **Assets** in the sidebar. Nothing you enter is saved."
    )
    left, right = st.columns([2, 3], gap="large")
    with left:
        example = {t: float(w) for t, w in EXAMPLE_PORTFOLIO.items() if t in tickers}
        edited = st.data_editor(
            pd.DataFrame({"Weight (%)": [example.get(t, 0.0) for t in tickers]}, index=pd.Index(tickers, name="Ticker")),
            column_config={"Weight (%)": st.column_config.NumberColumn(
                min_value=0.0, max_value=100.0, step=1.0, format="%.1f%%",
                help="Share of your portfolio in this asset. Leave 0 for assets you don't hold.")},
            width="stretch", key="my_weights_" + "-".join(tickers),
        )
        st.caption("Pre-filled with an example mix: replace it with your own weights.")
    with right:
        c1, c2 = st.columns(2)
        initial = c1.number_input("Starting amount ($)", min_value=100, value=10_000, step=1_000,
                                  help="What you invest on the first day.")
        monthly = c2.number_input("Monthly deposit ($)", min_value=0, value=500, step=100,
                                  help="Added on the first trading day of each month and invested at your weights.")
        st.caption(f"Portfolios are {ASSUMPTIONS} (change this in the sidebar).")

    raw = edited["Weight (%)"].fillna(0.0).clip(lower=0.0)
    held = list(raw[raw > 0].index)
    if not held:
        st.info("Enter a weight above 0 for at least one asset to see your results.")
    else:
        weights = raw[held] / raw[held].sum()
        if abs(raw.sum() - 100) > 0.05:
            st.caption(f"Your weights add up to {raw.sum():.1f}%, so they're scaled to 100%.")

        # Use only the assets you hold (plus SPY), so a late listing you don't own doesn't shorten the history.
        mine = prices[held + (["SPY"] if "SPY" in prices.columns and "SPY" not in held else [])]
        if "SPY" not in mine.columns:
            try:
                spy, _ = get_prices(("SPY",), start.isoformat(), end.isoformat())
                mine = mine.join(spy[["SPY"]], how="outer")
            except Exception:
                st.caption("SPY prices couldn't be loaded, so the SPY comparison is left out.")
        mine_returns = daily_returns(mine)

        if len(mine_returns) < MIN_BACKTEST_DAYS:
            st.warning("Your holdings share fewer than 3 months of price history in these dates.")
        else:
            lo, hi = mine_returns.index.min().date(), mine_returns.index.max().date()
            p_start, p_end = st.slider(
                "Period", min_value=lo, max_value=hi, value=(lo, hi), format="MMM YYYY", key="mine_period",
                help="Starts when every asset you hold (and SPY) was trading. Drag either end to test a shorter span.",
            )
            window = mine_returns.loc[pd.Timestamp(p_start):pd.Timestamp(p_end)]
            if len(window) < MIN_BACKTEST_DAYS:
                st.warning("Choose a period of at least 3 months.")
            else:
                values, mine_stats = simulate_mine(window, weights, rf, REBALANCE_OPTIONS[rebalance_label],
                                                   trade_cost, float(initial), float(monthly))
                put_in = values[DEPOSITS_NAME].iloc[-1]
                me = mine_stats.loc[MY_NAME]
                compare = [n for n in (MY_EQUAL_NAME, "SPY only") if n in mine_stats.index]
                st.info(
                    f"💡 **Takeaway:** you would have put in **${put_in:,.0f}** and ended with "
                    f"**${me['Final value']:,.0f}**, growing {pct(me['CAGR'])} a year with a Sharpe ratio of "
                    f"{me['Sharpe Ratio']:.2f} and a worst drop of {pct(-me['Max Drawdown'], 0)}. "
                    + " ".join(
                        f"{'SPY alone' if n == 'SPY only' else 'An equal split of your holdings'} would have ended "
                        f"with ${mine_stats.loc[n, 'Final value']:,.0f} (Sharpe {mine_stats.loc[n, 'Sharpe Ratio']:.2f}, "
                        f"worst drop {pct(-mine_stats.loc[n, 'Max Drawdown'], 0)})."
                        for n in compare
                    )
                )

                k1, k2, k3 = st.columns(3)
                gain = me["Final value"] - put_in
                k1.metric("Final value", f"${me['Final value']:,.0f}",
                          f"{'-' if gain < 0 else '+'}${abs(gain):,.0f} gain",
                          help="What the account would be worth at the end, and the gain over the money put in.")
                k2.metric("Growth per year", pct(me["CAGR"]), help=HELP["CAGR"]
                          + " Measured on the investments themselves, so the timing of your deposits doesn't count.")
                k3.metric("Worst drop", pct(me["Max Drawdown"]), help=HELP["Max Drawdown"])

                st.subheader(f"Account value, {window.index[0]:%b %Y} – {window.index[-1]:%b %Y}")
                log_scale = st.toggle("Log scale", help="Space the axis by multiples ($10k, $20k, $50k…) so the "
                                      "early years are visible and equal steps mean equal percentage gains.")
                show(line_chart(values, [n for n in values.columns if n != DEPOSITS_NAME], "Account value",
                                log=log_scale, fmt="$,.0f", tick_fmt="$,.0f" if not log_scale else "$,.3~s"))
                st.caption(
                    "**How to read it:** the gray line is the money you put in; the gap above it is investment "
                    "growth. Every portfolio gets the same deposits on the same days, so the lines compare the "
                    "mixes, not the savings."
                )

                st.subheader("Comparison")
                table = as_percent(mine_stats)
                table["Final value"] = table["Final value"].map("${:,.0f}".format)
                st.dataframe(table, width="stretch", column_config=METRIC_COLUMNS)
                st.caption(
                    "Growth rate, volatility, Sharpe ratio and drawdown are time-weighted: they measure the "
                    "investments, not the size or timing of your deposits. ⚠️ Past results don't predict future "
                    "ones, and taxes are not modeled."
                )

# ---------------------------------------------------------------------------
# Tab: Tableau
# ---------------------------------------------------------------------------
with tab_tab:
    st.markdown(
        f"The original interactive dashboard, built in Tableau by Theoneste Ndahimana. "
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
2. **Metrics:** using {config.TRADING_DAYS_PER_YEAR} trading days a year and the risk-free rate from the sidebar.
   With **Each asset's full history** on (the default), every measure uses all of an asset's own trading
   days in the selected dates; off, volatility, drawdown and Sharpe use only the dates when every asset traded:
   - **CAGR** = (last price / first price)^(1 / years traded) − 1, over each asset's own history
   - **Volatility** = standard deviation of daily returns × √{config.TRADING_DAYS_PER_YEAR}
   - **Sharpe ratio** = (CAGR − risk-free rate) / volatility. The rate is either the fixed rate from the
     sidebar or, with **Historical T-bill**, the average 13-week Treasury bill yield (Yahoo symbol `^IRX`)
     over the same dates. Walk-forward fits use only the rates from their own training window.
   - **Max drawdown** = steepest fall from a previous peak
3. **K-Means clustering:** assets are standardized on CAGR and volatility, then split into
   {config.N_CLUSTERS} tiers with scikit-learn. This shows which assets behave alike, so owning
   several of them isn't real diversification.
4. **Mean-variance optimization:** SciPy's SLSQP finds the long-only, fully invested weights
   that maximize the Sharpe ratio, using annualized mean returns and the covariance matrix, or
   (with **Lowest volatility**) that minimize volatility using the covariance matrix alone. An
   optional **max weight per asset** caps every weight.
5. **Backtests:** each portfolio starts fully invested at its target weights. Between rebalances its
   holdings drift with prices; on each rebalance day (set in the sidebar) it trades back to the targets
   and pays the trading cost on every dollar bought or sold. The first purchase is free.

### Using this tool as a long-term investor
Questions worth asking about any asset you own or are considering:
- **Was the growth worth the risk?** Compare its Sharpe ratio with SPY's. If a broad index fund earned
  as much per unit of risk, the extra swings of a single stock weren't paid for.
- **Could I have held on?** Look at its worst drawdown and how long it stayed below its old peak.
  Selling at the bottom turns a temporary loss into a permanent one.
- **Am I really diversified?** Check the correlation heatmap: if most of your holdings correlate above
  about 0.7, they tend to fall together in a sell-off, and you may be holding one bet several times.
  Sharing a K-Means tier is a second hint: similar growth and risk profiles.
- **Does it survive without hindsight?** Prefer conclusions that hold up in the walk-forward test and
  across different date ranges, including ones with a crash (2008, 2020, 2022).

### What this tool can't tell you
- **The asset list was picked with hindsight.** The Mag-7 are famous because they won, so results using
  them overstate what an investor could have expected at the start.
- **Taxes are ignored, and trading costs are a flat rate.** Selling winners to rebalance can trigger capital
  gains tax in a taxable account, and real costs vary by broker, asset and trade size.
- **The optimizer concentrates heavily.** Max-Sharpe weights often put most of the money in a few recent
  winners and can change a lot from one re-optimization to the next. A **max weight per asset** or the
  **Lowest volatility** objective reduces this, but doesn't remove the reliance on past data.
- **It looks only at prices.** It ignores valuation, company fundamentals, and your own goals, time
  horizon and tax situation.
- **The risk-free rate is an average.** With **Historical T-bill**, each Sharpe ratio uses the average
  13-week Treasury bill yield over the dates it covers, not the rate on each day.
- **Late listings:** with **Each asset's full history** on, an asset that listed later is measured over
  fewer years and may have skipped a crash, so compare like with like. In-sample optimization always needs
  every asset at once, so a late IPO (for example, META in 2012) still shortens that window.
- **Past performance doesn't guarantee future results.** This is an educational tool, not investment
  advice. For decisions about real money, consider talking to a qualified financial professional.
- If Yahoo Finance is unavailable, the app uses a saved price snapshot.

### Original findings ({config.START_DATE[:4]}–2025, full history off)
- **SPY** had the lowest volatility and drawdown but also the lowest Sharpe ratio.
- **AAPL** had the best risk-adjusted return (Sharpe 0.82), ahead of both index funds.
- The optimizer put **57% in NVDA, 25% in TSLA and 14% in GOOGL**, and gave SPY, QQQ, META and AMZN almost nothing.

[Full write-up and source code on GitHub]({REPO_URL})
""")
