"""
Deep learning companion utilities that do not depend on PyTorch,
TensorFlow or Keras: plots, outlier reports, trading signals and tickers.
"""

from .architectures import (
    build_outlier_report,
    identify_outliers,
    plot_outlier_detection,
    plot_weight_distribution,
)
from .plots import (
    format_price_axis,
    plot_loss_curve,
    plot_outlier_detection_and_trading_signals,
    plot_paths_grid,
    plot_real_and_synthetic_continuation,
    plot_real_vs_synthetic_continuation,
    plot_reconstruction_error_with_threshold,
    plot_series_with_markers,
    plot_time_series,
    plot_two_series_comparison,
)
from .tickers import load_brazil_tickers, load_us_tickers
from .trading import TradingSignalGenerator

__all__ = [
    "build_outlier_report",
    "format_price_axis",
    "identify_outliers",
    "load_brazil_tickers",
    "load_us_tickers",
    "plot_loss_curve",
    "plot_outlier_detection",
    "plot_outlier_detection_and_trading_signals",
    "plot_paths_grid",
    "plot_real_and_synthetic_continuation",
    "plot_real_vs_synthetic_continuation",
    "plot_reconstruction_error_with_threshold",
    "plot_series_with_markers",
    "plot_time_series",
    "plot_two_series_comparison",
    "plot_weight_distribution",
    "TradingSignalGenerator",
]
