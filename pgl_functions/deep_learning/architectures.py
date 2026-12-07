"""
Deep Learning model architectures
"""

from typing import Optional

import numpy as np
import pandas as pd
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns


def plot_weight_distribution(
    weights: np.ndarray,
    title: str,
):
    """
    Plot the distribution of neural network weights as a histogram.

    Visualizes the distribution of weight values from a model, which can help
    identify issues like weight saturation or dying neurons.

    Parameters
    ----------
    weights : numpy.ndarray or array-like
        1D array of weight values to plot
    title : str
        Title for the histogram plot

    Returns
    -------
    None
        Displays the weight distribution histogram

    Notes
    -----
    - Uses kernel density estimation (KDE) to show smooth distribution
    - Helps diagnose weight initialization and training issues
    - Can be used with output from get_all_weights()
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(weights, kde=True, color="skyblue")
    plt.title(title)
    plt.xlabel("Valor do Peso")
    plt.ylabel("Frequência")
    plt.grid(True, alpha=0.3)
    plt.show()


def identify_outliers(
    scores: np.ndarray,
    percentile: int = 95,
):
    """
    Identify outlier windows based on a percentile threshold.

    Args:
        scores: array of anomaly scores (one per window)
        percentile: threshold percentile (e.g., 95 means top 5% are outliers)

    Returns:
        threshold: the computed threshold value
        outlier_mask: boolean array (True = outlier)
        outlier_indices: integer indices of outlier windows
    """
    threshold = np.percentile(scores, percentile)
    outlier_mask = scores > threshold
    outlier_indices = np.where(outlier_mask)[0]
    return threshold, outlier_mask, outlier_indices


def build_outlier_report(
    outlier_indices: np.ndarray,
    reconstruction_error: np.ndarray,
    kl_per_sample: np.ndarray,
    combined_score: np.ndarray,
    close_prices: pd.Series,
    window_size: int,
):
    """
    Build a detailed DataFrame with information about each outlier window.

    For each outlier, shows the date range, anomaly scores, and price change
    during that window — enabling correlation with real market events.
    """
    records = []
    dates = close_prices.index

    for idx in outlier_indices:
        # A janela idx corresponde aos retornos de (idx+1) a (idx+window_size)
        start_date = dates[idx + 1]
        end_date = dates[idx + window_size]
        start_price = close_prices.iloc[idx + 1]
        end_price = close_prices.iloc[idx + window_size]
        price_change_pct = ((end_price - start_price) / start_price) * 100

        records.append(
            {
                "window_idx": idx,
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "recon_error": round(reconstruction_error[idx], 4),
                "kl_divergence": round(kl_per_sample[idx], 4),
                "combined_score": round(combined_score[idx], 4),
                "price_change_%": round(price_change_pct, 2),
            }
        )

    df = pd.DataFrame(records)
    df = df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    return df


def plot_outlier_detection(
    close_prices: pd.Series,
    reconstruction_error: np.ndarray,
    kl_per_sample: np.ndarray,
    threshold_recon: float,
    idx_recon: np.ndarray,
    idx_comb: np.ndarray,
    mask_comb: np.ndarray,
    ticker: str,
    window_size: int,
    percentile_threshold: int,
    mlflow_run_id: Optional[str] = None,
):
    """Plot a 4-panel outlier detection dashboard for a VAE-based anomaly detector.

    Panels:
        [0,0] Reconstruction error time series with threshold line and flagged outliers.
        [0,1] Price history with outlier windows overlaid.
        [1,0] Histogram of reconstruction errors with threshold.
        [1,1] Scatter of reconstruction error vs KL divergence.

    Args:
        close_prices: pd.Series of closing prices (DatetimeIndex).
        reconstruction_error: 1-D array of per-window MAE values.
        kl_per_sample: 1-D array of per-window KL divergence values.
        threshold_recon: scalar threshold for the reconstruction error.
        idx_recon: integer indices of outlier windows (reconstruction criterion).
        idx_comb: integer indices of outlier windows (combined criterion).
        mask_comb: boolean array (True = outlier by combined criterion).
        ticker: string with the asset ticker symbol.
        window_size: int, size of the sliding window used to build samples.
        percentile_threshold: int, percentile used to define the threshold.
        mlflow_run_id: optional MLflow run ID to log the figure as an artifact.

    Returns:
        The matplotlib Figure object.
    """
    dates = close_prices.index[window_size + 1 :]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"Detecção de Outliers — {ticker} (VAE)", fontsize=14, fontweight="bold"
    )

    # ── Painel 1: Série temporal do erro de reconstrução ──
    ax = axes[0, 0]
    ax.plot(dates, reconstruction_error, linewidth=0.6, alpha=0.8, color="steelblue")
    ax.axhline(
        threshold_recon,
        color="firebrick",
        linestyle="--",
        linewidth=1,
        label=f"Threshold (p{percentile_threshold}): {threshold_recon:.4f}",
    )
    ax.scatter(
        dates[idx_recon],
        reconstruction_error[idx_recon],
        color="firebrick",
        s=20,
        zorder=5,
        label=f"Outliers ({len(idx_recon)})",
    )
    ax.set_title("Erro de reconstrução ao longo do tempo")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Painel 2: Preço com outliers sobrepostos ──
    ax = axes[0, 1]
    ax.plot(
        close_prices.index,
        close_prices.values,
        linewidth=0.8,
        color="steelblue",
        label="Preço",
    )
    outlier_dates = dates[idx_comb]
    outlier_prices = close_prices.reindex(outlier_dates)
    ax.scatter(
        outlier_prices.index,
        outlier_prices.values,
        color="firebrick",
        s=25,
        zorder=5,
        label=f"Outliers ({len(idx_comb)})",
    )
    ax.set_title(f"Preço de {ticker} com outliers marcados")
    ax.set_ylabel("Preço (USD)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Painel 3: Distribuição dos scores ──
    ax = axes[1, 0]
    ax.hist(
        reconstruction_error,
        bins=50,
        alpha=0.6,
        color="steelblue",
        edgecolor="white",
        label="Reconstrução",
    )
    ax.axvline(
        threshold_recon,
        color="firebrick",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold (p{percentile_threshold})",
    )
    ax.set_title("Distribuição do erro de reconstrução")
    ax.set_xlabel("MAE")
    ax.set_ylabel("Frequência")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Painel 4: Scatter reconstrução × KL ──
    ax = axes[1, 1]
    normal_mask = ~mask_comb
    ax.scatter(
        reconstruction_error[normal_mask],
        kl_per_sample[normal_mask],
        alpha=0.3,
        s=8,
        color="steelblue",
        label="Normal",
    )
    ax.scatter(
        reconstruction_error[mask_comb],
        kl_per_sample[mask_comb],
        alpha=0.8,
        s=25,
        color="firebrick",
        label="Outlier",
        edgecolors="darkred",
        linewidths=0.5,
    )
    ax.set_title("Reconstrução × KL divergence")
    ax.set_xlabel("Erro de reconstrução (MAE)")
    ax.set_ylabel("KL divergence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    if mlflow_run_id is not None:
        with mlflow.start_run(run_id=mlflow_run_id):
            mlflow.log_figure(fig, "plots/outlier_detection.png")

    return fig
