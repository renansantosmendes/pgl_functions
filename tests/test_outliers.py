from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.ensemble import IsolationForest

from pgl_functions.ml.outliers import (
    FEATURE_COLUMNS,
    build_market_frame,
    download_market_inputs,
    plot_price_with_outliers,
    select_features,
    top_outliers,
)


def make_prices(days: int = 400, seed: int = 0) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=days)
    close = 100 * np.exp(np.cumsum(generator.normal(0, 0.01, days)))
    volume = generator.integers(1_000_000, 2_000_000, days).astype(float)
    return pd.DataFrame({"Close": close, "Volume": volume}, index=index)


def make_benchmark(prices: pd.DataFrame, seed: int = 1) -> pd.Series:
    generator = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(generator.normal(0, 0.008, len(prices))))
    return pd.Series(close, index=prices.index, name="Close")


def make_features(days: int = 400) -> pd.DataFrame:
    prices = make_prices(days)
    earnings = pd.DatetimeIndex(prices.index[[30, 120, 250]])
    market = build_market_frame(prices, make_benchmark(prices), earnings)
    return select_features(market)


def make_scored_results(features: pd.DataFrame, train_min: int = 200) -> pd.DataFrame:
    parts = []
    for block_start in range(train_min, len(features), 50):
        forest = IsolationForest(
            n_estimators=30,
            contamination=0.1,
            random_state=42,
        ).fit(features.iloc[:block_start])
        block_rows = features.iloc[block_start : block_start + 50]
        parts.append(
            pd.DataFrame(
                {
                    "score": -forest.score_samples(block_rows),
                    "is_atypical": forest.predict(block_rows) == -1,
                },
                index=block_rows.index,
            )
        )
    return pd.concat(parts)


def test_build_market_frame_adds_expected_columns():
    prices = make_prices()
    earnings = pd.DatetimeIndex(prices.index[[10, 50]])

    market = build_market_frame(prices, make_benchmark(prices), earnings)

    assert set(FEATURE_COLUMNS).issubset(market.columns)
    assert market["is_earnings_day"].sum() == 2
    assert market["log_return"].iloc[0] != market["log_return"].iloc[0]


def test_build_market_frame_does_not_change_input_prices():
    prices = make_prices()
    original_columns = list(prices.columns)

    build_market_frame(prices, make_benchmark(prices), pd.DatetimeIndex([]))

    assert list(prices.columns) == original_columns


def test_select_features_returns_model_columns_without_gaps():
    features = make_features()

    assert list(features.columns) == FEATURE_COLUMNS
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()


def test_select_features_drops_infinite_values():
    prices = make_prices()
    market = build_market_frame(prices, make_benchmark(prices), pd.DatetimeIndex([]))
    market.iloc[60, market.columns.get_loc("relative_volume_20_days")] = np.inf

    features = select_features(market)

    assert np.isfinite(features.to_numpy()).all()
    assert market.index[60] not in features.index


def test_top_outliers_sorts_by_score_and_joins_market_data():
    features = make_features()
    prices = make_prices()
    market = build_market_frame(prices, make_benchmark(prices), pd.DatetimeIndex([]))
    results = make_scored_results(features)

    table = top_outliers(results, market, count=3)

    assert len(table) <= 3
    assert table["score"].is_monotonic_decreasing
    assert {"Close", "log_return", "relative_volume_20_days"}.issubset(table.columns)


def test_plot_price_with_outliers_returns_two_panel_figure():
    features = make_features()
    prices = make_prices()
    market = build_market_frame(prices, make_benchmark(prices), pd.DatetimeIndex([]))
    results = make_scored_results(features)

    figure = plot_price_with_outliers(market, results, "TEST")

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
    assert figure.axes[0].get_title().startswith("TEST")


def test_download_market_inputs_returns_prices_benchmark_and_earnings():
    prices = make_prices(days=30)
    benchmark = make_benchmark(prices)
    benchmark_frame = pd.DataFrame({"Close": benchmark})
    earnings_index = pd.DatetimeIndex(["2020-02-10 16:00"]).tz_localize(
        "America/New_York"
    )

    ticker = MagicMock()
    ticker.history.return_value = prices.assign(
        Dividends=0.0
    ).tz_localize("America/New_York")
    ticker.get_earnings_dates.return_value = pd.DataFrame(index=earnings_index)

    with patch("pgl_functions.ml.outliers.yf.Ticker", return_value=ticker), patch(
        "pgl_functions.ml.outliers.yf.download", return_value=benchmark_frame
    ):
        loaded_prices, loaded_benchmark, loaded_earnings = download_market_inputs(
            "AAPL", "^BVSP", "2020-01-01"
        )

    assert list(loaded_prices.columns) == ["Close", "Volume"]
    assert loaded_prices.index.tz is None
    assert loaded_benchmark.index.tz is None
    assert loaded_earnings[0] == pd.Timestamp("2020-02-10")


def test_download_market_inputs_fails_when_asset_has_no_data():
    ticker = MagicMock()
    ticker.history.return_value = pd.DataFrame()

    with patch("pgl_functions.ml.outliers.yf.Ticker", return_value=ticker):
        with pytest.raises(ValueError, match="No price data returned for NOPE"):
            download_market_inputs("NOPE", "^BVSP", "2020-01-01")


def test_download_market_inputs_fails_when_benchmark_has_no_data():
    prices = make_prices(days=30).tz_localize("UTC")
    ticker = MagicMock()
    ticker.history.return_value = prices

    with patch("pgl_functions.ml.outliers.yf.Ticker", return_value=ticker), patch(
        "pgl_functions.ml.outliers.yf.download", return_value=pd.DataFrame()
    ):
        with pytest.raises(ValueError, match="No price data returned for \\^BVSP"):
            download_market_inputs("AAPL", "^BVSP", "2020-01-01")
