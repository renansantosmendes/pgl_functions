"""
Outlier detection on asset prices with an Isolation Forest.

The features use only the current and past observations. The walk-forward
evaluation is written in the notebook, so each step is visible to students.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from matplotlib.figure import Figure

FEATURE_COLUMNS = [
    "log_return",
    "absolute_log_return",
    "previous_log_return",
    "volatility_20_days",
    "relative_volume_20_days",
    "excess_log_return",
    "is_earnings_day",
]
ROLLING_WINDOW_DAYS = 20
TOP_OUTLIERS_COUNT = 15


def download_market_inputs(
    ticker: str,
    benchmark: str,
    start: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """
    Download prices, benchmark closes and earnings dates from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Asset symbol, such as ``"PETR4.SA"`` or ``"AAPL"``.
    benchmark : str
        Benchmark symbol, such as ``"^BVSP"``.
    start : str
        First date of the history, in ``YYYY-MM-DD`` format.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series, pandas.DatetimeIndex]
        The ``Close`` and ``Volume`` columns of the asset, the benchmark
        closing prices and the normalized earnings dates. All indexes have
        no timezone.

    Raises
    ------
    ValueError
        If the asset or the benchmark returns no price data.

    Example
    -------
    >>> prices, benchmark, earnings = download_market_inputs(
    ...     "AAPL", "^GSPC", "2020-01-01"
    ... )
    """
    history = yf.Ticker(ticker).history(start=start, auto_adjust=True)
    if history.empty:
        raise ValueError(f"No price data returned for {ticker}.")
    history.index = history.index.tz_localize(None)
    prices = history[["Close", "Volume"]].copy()

    benchmark_history = yf.download(
        benchmark,
        start=start,
        auto_adjust=True,
        progress=False,
    )
    if benchmark_history.empty:
        raise ValueError(f"No price data returned for {benchmark}.")
    benchmark_close = benchmark_history["Close"].squeeze()
    benchmark_close.index = pd.DatetimeIndex(benchmark_close.index).tz_localize(
        None
    )

    earnings_history = yf.Ticker(ticker).get_earnings_dates(limit=60)
    earnings_dates = (
        pd.DatetimeIndex(earnings_history.index).tz_localize(None).normalize()
    )
    return prices, benchmark_close, earnings_dates


def build_market_frame(
    prices: pd.DataFrame,
    benchmark_close: pd.Series,
    earnings_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Add the return, volume, benchmark and earnings features to the prices.

    Parameters
    ----------
    prices : pandas.DataFrame
        Frame with the ``Close`` and ``Volume`` columns and a daily index.
    benchmark_close : pandas.Series
        Benchmark closing prices, indexed by date.
    earnings_dates : pandas.DatetimeIndex
        Normalized dates on which the company released its results.

    Returns
    -------
    pandas.DataFrame
        A copy of ``prices`` with the columns ``log_return``,
        ``absolute_log_return``, ``previous_log_return``,
        ``volatility_20_days``, ``relative_volume_20_days``,
        ``excess_log_return`` and ``is_earnings_day``.

    Example
    -------
    >>> market = build_market_frame(prices, benchmark, earnings)
    >>> market[["log_return", "is_earnings_day"]].tail()
    """
    market = prices.copy()
    market["log_return"] = np.log(market["Close"]).diff()
    market["absolute_log_return"] = market["log_return"].abs()
    market["previous_log_return"] = market["log_return"].shift(1)
    market["volatility_20_days"] = (
        market["log_return"].rolling(ROLLING_WINDOW_DAYS).std()
    )
    market["relative_volume_20_days"] = market["Volume"] / (
        market["Volume"].rolling(ROLLING_WINDOW_DAYS).mean()
    )
    benchmark_log_return = np.log(benchmark_close).diff()
    market["excess_log_return"] = market["log_return"] - (
        benchmark_log_return.reindex(market.index)
    )
    market["is_earnings_day"] = (
        market.index.normalize().isin(earnings_dates).astype(int)
    )
    return market


def select_features(market: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the model features and drop the days with incomplete data.

    Parameters
    ----------
    market : pandas.DataFrame
        Frame returned by ``build_market_frame``.

    Returns
    -------
    pandas.DataFrame
        The columns in ``FEATURE_COLUMNS``, without infinite values or rows
        with missing values.

    Example
    -------
    >>> features = select_features(build_market_frame(prices, benchmark, earnings))
    """
    return (
        market[FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def top_outliers(
    results: pd.DataFrame,
    market: pd.DataFrame,
    count: int = TOP_OUTLIERS_COUNT,
) -> pd.DataFrame:
    """
    List the outlier days with the highest scores, with their market data.

    Parameters
    ----------
    results : pandas.DataFrame
        Scored days with the columns ``score`` and ``is_atypical``, indexed
        by date, as produced by the walk-forward loop of the notebook.
    market : pandas.DataFrame
        Frame returned by ``build_market_frame``.
    count : int
        Number of days to list.

    Returns
    -------
    pandas.DataFrame
        The outlier days sorted by ``score``, with the ``Close``,
        ``log_return`` and ``relative_volume_20_days`` columns.

    Example
    -------
    >>> top_outliers(results, market, count=5)
    """
    outliers = results[results["is_atypical"]]
    return (
        outliers.sort_values("score", ascending=False)
        .head(count)
        .join(market[["Close", "log_return", "relative_volume_20_days"]])
    )


def plot_price_with_outliers(
    market: pd.DataFrame,
    results: pd.DataFrame,
    ticker: str,
) -> Figure:
    """
    Plot the price with the outliers in red and the anomaly score below it.

    A dashed line marks the first day scored out of sample.

    Parameters
    ----------
    market : pandas.DataFrame
        Frame returned by ``build_market_frame``, with the ``Close`` column.
    results : pandas.DataFrame
        Scored days with the columns ``score`` and ``is_atypical``, indexed
        by date, as produced by the walk-forward loop of the notebook.
    ticker : str
        Asset symbol used in the title.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with two panels.

    Example
    -------
    >>> figure = plot_price_with_outliers(market, results, "AAPL")
    """
    outliers = results[results["is_atypical"]]
    figure, (price_axis, score_axis) = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    price_axis.plot(
        market.index,
        market["Close"],
        lw=1,
        color="steelblue",
        label="Fechamento ajustado",
    )
    price_axis.scatter(
        outliers.index,
        market.loc[outliers.index, "Close"],
        color="red",
        s=35,
        zorder=3,
        label=f"Outliers walk-forward ({len(outliers)})",
    )
    price_axis.axvline(
        results.index[0],
        color="gray",
        ls="--",
        lw=1,
        label="Início do período avaliado",
    )
    price_axis.set_title(f"{ticker} - outliers com Isolation Forest (walk-forward)")
    price_axis.set_ylabel("Preço")
    price_axis.legend()
    price_axis.grid(alpha=0.3)

    score_axis.plot(
        results.index,
        results["score"],
        lw=0.8,
        color="gray",
        label="Score de anomalia",
    )
    score_axis.scatter(
        outliers.index,
        outliers["score"],
        color="red",
        s=20,
        zorder=3,
    )
    score_axis.set_ylabel("Score")
    score_axis.set_xlabel("Data")
    score_axis.legend()
    score_axis.grid(alpha=0.3)

    figure.tight_layout()
    return figure
