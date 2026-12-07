![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-core-1C3C3C?logo=langchain&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?logo=plotly&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-isolation__forest-F7931E?logo=scikitlearn&logoColor=white)
![Weights & Biases](https://img.shields.io/badge/Weights_%26_Biases-tracking-FFBE00?logo=weightsandbiases&logoColor=black)

# pgl-functions

A light version of `pgl-utils` for post-graduation students. It keeps the
plotting, trading, tracking and generative AI helpers, and drops everything that
needs PyTorch, TensorFlow or Keras, so it installs quickly in a clean environment.

## Architecture

```mermaid
flowchart LR
    student["Notebook or script"] --> dl["pgl_functions.deep_learning"]
    student --> ml["pgl_functions.ml"]
    student --> mlops["pgl_functions.mlops"]
    ml --> yahoo["Yahoo Finance (yfinance)"]
    ml --> forest["Isolation Forest walk-forward"]
    mlops --> wandb["WandbExperimentTracker"]
    wandb --> wandbcloud["Weights & Biases"]
    student --> genai["pgl_functions.genai"]
    dl --> plots["plots, architectures, trading, tickers"]
    mlops --> tracker["MLflowTracker"]
    tracker --> mlflow["MLflow (local or DagHub)"]
    genai --> llm["ChatPGL (Groq)"]
    genai --> gateway["PGLSearchGateway"]
    genai --> finplots["financial_plots"]
```

## Installation

```bash
uv pip install "pgl-functions @ git+https://github.com/renansantosmendes/pgl_functions.git"
```

Extras for the outlier notebook and for W&B:

```bash
uv pip install "pgl-functions[market,wandb] @ git+https://github.com/renansantosmendes/pgl_functions.git"
```

For local development:

```bash
uv venv
uv pip install -e ".[dev]"
```

## Modules

| Module | Contents |
| --- | --- |
| `pgl_functions.deep_learning.plots` | Time series, comparison, reconstruction error and synthetic path plots. |
| `pgl_functions.deep_learning.architectures` | Weight distribution, outlier identification, outlier report and outlier plots (MLflow). |
| `pgl_functions.deep_learning.trading` | `TradingSignalGenerator`, buy/sell/hold signals from anomalies. |
| `pgl_functions.deep_learning.tickers` | `load_brazil_tickers()` and `load_us_tickers()`. |
| `pgl_functions.ml.outliers` | Market features, top outliers and price plot (`market` extra). The walk-forward loop lives in the notebook. |
| `pgl_functions.mlops.wandb_tracker` | `WandbExperimentTracker`: start/log/finish a W&B run and register models as artifacts (`wandb` extra). |
| `pgl_functions.mlops.experiments` | `MLflowTracker` (scikit-learn, metrics, images, DagHub) and `BaseExperimentTracker`. |
| `pgl_functions.genai.llm` | `ChatPGL`, a LangChain chat model backed by Groq with session memory. |
| `pgl_functions.genai.search_gateway` | `PGLSearchGateway`, a client for the PGL Gateway search API. |
| `pgl_functions.genai.financial_plots` | Plots for simulated financial price paths. |

Example:

```python
from pgl_functions.deep_learning import TradingSignalGenerator, load_us_tickers

tickers = load_us_tickers()
generator = TradingSignalGenerator(momentum_window=3, neutral_zone=0.01)
```

## Environment variables

| Variable | Required | Used by |
| --- | --- | --- |
| `GROQ_API_KEY` | For `ChatPGL` only | `pgl_functions.genai.llm` |
| `WANDB_API_KEY` | For online W&B runs | `pgl_functions.mlops.wandb_tracker` |
| `WANDB_MODE` | No (`disabled` runs without sending data) | `pgl_functions.mlops.wandb_tracker` |

Keys are read from the environment or from a local `.env` file. Never commit them.

## Not included

These parts of `pgl-utils` depend on PyTorch, TensorFlow or Keras and were left out on purpose:

- `pgl_utils.deep_learning.training` (TensorFlow determinism helper).
- `pgl_utils.deep_learning.functions` and `pgl_utils.deep_learning.problems` (Grad-CAM, PyTorch datasets and models).
- `plot_histogram_with_normal_curve`, `plot_sliding_window` and `plot_full_sliding_progress` (PyTorch tensors and data loaders).
- `draw_neural_network`, `plot_convergence`, `get_all_weights` and `plot_top_outlier_windows` (Keras models).
- `MLflowTracker.log_keras_*`, `keras_callback`, `log_pytorch_*` and `pytorch_epoch_log`.

Projects that need those features should keep using `pgl-utils`.

## Development

```bash
uv run pytest tests/ -v --cov=pgl_functions
uv run mypy pgl_functions/ --ignore-missing-imports
```

Tests mock the Groq API, MLflow, yfinance and W&B, so they run without network access or keys.

## Notebooks

`pgl_functions/notebooks/outlier_detection_refactored.ipynb` trains the outlier detector for one ticker and
registers the model in W&B. It uses only the functions of this package. Set `WANDB_MODE=disabled` in
`.env` to run it without W&B.

## Releases

Pushes to `main` that change `pgl_functions/` or `pyproject.toml` run
python-semantic-release. A new tag `v*` publishes the package to PyPI through
`.github/workflows/publish-to-pypi.yml`. The PyPI token is read from the
`PYPI_API_TOKEN` repository secret.
