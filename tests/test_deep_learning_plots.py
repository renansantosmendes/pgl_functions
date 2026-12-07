import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pgl_functions.deep_learning.plots import (
    plot_time_series,
    plot_two_series_comparison,
    plot_series_with_markers,
    plot_reconstruction_error_with_threshold,
    plot_outlier_detection_and_trading_signals,
    plot_real_and_synthetic_continuation,
)


def test_plot_time_series_returns_figure_with_expected_trace():
    series_data = pd.DataFrame({"close_price": [10.0, 11.0, 9.5, 12.0]})

    figure = plot_time_series(series_data, "close_price", "Test Title")

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1
    assert figure.data[0].mode == "lines"
    assert figure.data[0].name == "close_price"
    assert list(figure.data[0].y) == series_data["close_price"].tolist()
    assert figure.layout.title.text == "Test Title"


def test_plot_two_series_comparison_returns_both_series():
    x_axis_values = np.arange(5)
    first_series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    second_series = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

    figure = plot_two_series_comparison(
        x_axis_values,
        first_series,
        second_series,
        "First",
        "Second",
        "Comparison",
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2
    assert figure.data[0].name == "First"
    assert figure.data[1].name == "Second"
    assert list(figure.data[0].y) == first_series.tolist()
    assert list(figure.data[1].y) == second_series.tolist()
    assert figure.layout.title.text == "Comparison"


def test_plot_series_with_markers_returns_line_and_markers():
    x_axis_values = np.arange(10)
    line_series = np.arange(10, dtype=float)
    marker_x_values = np.array([2, 5, 8])
    marker_y_values = np.array([2.0, 5.0, 8.0])

    figure = plot_series_with_markers(
        x_axis_values,
        line_series,
        marker_x_values,
        marker_y_values,
        "Line",
        "Markers",
        "Series with markers",
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2
    assert figure.data[0].mode == "lines"
    assert figure.data[0].name == "Line"
    assert figure.data[1].mode == "markers"
    assert figure.data[1].name == "Markers"
    assert list(figure.data[1].x) == marker_x_values.tolist()
    assert list(figure.data[1].y) == marker_y_values.tolist()


def test_plot_reconstruction_error_with_threshold_marks_outliers_and_threshold():
    dates = np.arange(6)
    reconstruction_scores = np.array([0.1, 0.2, 0.9, 0.15, 0.95, 0.1])
    is_outlier = reconstruction_scores > 0.8

    figure = plot_reconstruction_error_with_threshold(
        dates,
        reconstruction_scores,
        is_outlier,
        anomaly_threshold=0.8,
        chart_title="Reconstruction error",
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2
    assert list(figure.data[0].y) == reconstruction_scores.tolist()
    assert list(figure.data[1].x) == dates[is_outlier].tolist()
    assert list(figure.data[1].y) == reconstruction_scores[is_outlier].tolist()
    assert figure.layout.shapes[0].y0 == 0.8
    assert figure.layout.title.text == "Reconstruction error"


def test_plot_outlier_detection_and_trading_signals_returns_two_panels():
    dates = np.arange(10)
    price_values = np.linspace(100, 110, 10)
    outlier_indices = np.array([2, 7])
    buy_indices = np.array([2])
    sell_indices = np.array([7])

    figure = plot_outlier_detection_and_trading_signals(
        dates,
        price_values,
        outlier_indices,
        buy_indices,
        sell_indices,
        "Outlier panel",
        "Signal panel",
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 5

    price_trace, outlier_trace, price_trace_row2, buy_trace, sell_trace = figure.data
    assert list(price_trace.y) == price_values.tolist()
    assert list(outlier_trace.x) == dates[outlier_indices].tolist()
    assert list(buy_trace.x) == dates[buy_indices].tolist()
    assert list(sell_trace.x) == dates[sell_indices].tolist()
    assert figure.layout.annotations[0].text == "Outlier panel"
    assert figure.layout.annotations[1].text == "Signal panel"


def test_plot_real_and_synthetic_continuation_returns_two_panels():
    return_dates = np.arange(5)
    log_return_values = np.array([0.01, -0.02, 0.015, -0.01, 0.02])
    price_dates = np.arange(5)
    price_values = np.array([100.0, 101.0, 99.0, 100.5, 102.0])
    synthetic_dates = np.arange(5, 8)
    synthetic_returns = np.array([[0.01, 0.02, -0.01], [0.0, -0.01, 0.02]])
    synthetic_prices = np.array([[103.0, 105.0, 104.0], [102.0, 101.0, 103.0]])
    mean_synthetic_return_path = synthetic_returns.mean(axis=0)
    mean_synthetic_price_path = synthetic_prices.mean(axis=0)

    figure, returns_grid_figure, prices_grid_figure = (
        plot_real_and_synthetic_continuation(
            return_dates,
            log_return_values,
            price_dates,
            price_values,
            synthetic_dates,
            synthetic_returns,
            synthetic_prices,
            mean_synthetic_return_path,
            mean_synthetic_price_path,
            "AAPL",
            n_paths_to_plot=1,
        )
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 6

    (
        real_return_trace,
        synthetic_return_trace,
        mean_return_trace,
        real_price_trace,
        synthetic_price_trace,
        mean_price_trace,
    ) = figure.data
    assert list(real_return_trace.y) == log_return_values.tolist()
    assert list(synthetic_return_trace.y) == synthetic_returns[0].tolist()
    assert list(mean_return_trace.y) == mean_synthetic_return_path.tolist()
    assert list(real_price_trace.y) == price_values.tolist()
    assert list(synthetic_price_trace.y) == synthetic_prices[0].tolist()
    assert list(mean_price_trace.y) == mean_synthetic_price_path.tolist()
    assert "AAPL" in figure.layout.annotations[0].text
    assert "AAPL" in figure.layout.annotations[1].text

    assert isinstance(returns_grid_figure, go.Figure)
    assert isinstance(prices_grid_figure, go.Figure)
    assert len(returns_grid_figure.data) == 2 * synthetic_returns.shape[0]
    assert len(prices_grid_figure.data) == 2 * synthetic_prices.shape[0]
    assert "AAPL" in returns_grid_figure.layout.title.text
    assert "AAPL" in prices_grid_figure.layout.title.text


def test_plot_real_and_synthetic_continuation_grid_respects_path_limit():
    return_dates = np.arange(40)
    log_return_values = np.linspace(-0.01, 0.01, 40)
    price_dates = np.arange(40)
    price_values = np.linspace(100.0, 110.0, 40)
    synthetic_dates = np.arange(40, 43)
    synthetic_returns = np.tile(np.array([0.01, 0.02, -0.01]), (5, 1))
    synthetic_prices = np.tile(np.array([103.0, 105.0, 104.0]), (5, 1))
    mean_synthetic_return_path = synthetic_returns.mean(axis=0)
    mean_synthetic_price_path = synthetic_prices.mean(axis=0)

    _, returns_grid_figure, _ = plot_real_and_synthetic_continuation(
        return_dates,
        log_return_values,
        price_dates,
        price_values,
        synthetic_dates,
        synthetic_returns,
        synthetic_prices,
        mean_synthetic_return_path,
        mean_synthetic_price_path,
        "AAPL",
        n_grid_paths=2,
        n_grid_columns=2,
        tail_real_days_for_grid=10,
    )

    assert len(returns_grid_figure.data) == 4
    real_trace = returns_grid_figure.data[0]
    assert len(real_trace.y) == 10
