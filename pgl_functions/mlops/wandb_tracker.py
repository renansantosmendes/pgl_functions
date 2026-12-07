"""
Weights & Biases experiment tracking.

The API key is read from the ``WANDB_API_KEY`` variable, in the environment
or in a local ``.env`` file. Set ``WANDB_MODE=disabled`` to run without
sending anything to W&B.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

import joblib
import wandb
from dotenv import load_dotenv

DISABLED_MODE = "disabled"
ONLINE_MODE = "online"
LOGIN_TIMEOUT_SECONDS = 10


class WandbExperimentTracker:
    """
    Track one training experiment in a Weights & Biases run.

    Use ``start_run`` before training, ``log_metrics`` during or after it,
    ``log_model`` to register the trained model, and ``finish_run`` at the
    end.

    Parameters
    ----------
    project_name : str
        W&B project that receives the run.
    config : dict
        Hyperparameters and dataset settings stored with the run.

    Example
    -------
    >>> tracker = WandbExperimentTracker("outlier-detector", {"ticker": "AAPL"})
    >>> tracker.start_run()
    >>> tracker.log_metrics({"flagged_share": 0.08})
    >>> tracker.log_model(model, "aapl", "Isolation Forest of AAPL", {})
    >>> tracker.finish_run()
    """

    def __init__(self, project_name: str, config: dict) -> None:
        """
        Store the project and the configuration, and load the ``.env`` file.

        Parameters
        ----------
        project_name : str
            W&B project that receives the run.
        config : dict
            Hyperparameters and dataset settings stored with the run.
        """
        load_dotenv()
        self.project_name = project_name
        self.config = dict(config)
        self._mode = (
            DISABLED_MODE if os.getenv("WANDB_MODE") == DISABLED_MODE else ONLINE_MODE
        )
        self._run: Optional[Any] = None

    @property
    def mode(self) -> str:
        """
        Mode of the tracker, ``"online"`` or ``"disabled"``.

        Returns
        -------
        str
            The W&B mode used by ``start_run``.
        """
        return self._mode

    @property
    def run_url(self) -> Optional[str]:
        """
        URL of the active run, if there is one.

        Returns
        -------
        str or None
            The run page on W&B, or None when no run is active.
        """
        return None if self._run is None else getattr(self._run, "url", None)

    def start_run(self) -> None:
        """
        Log in to W&B when online and open a new run with the configuration.

        Raises
        ------
        RuntimeError
            If the tracker is online and ``WANDB_API_KEY`` is not set.
        """
        if self._mode == ONLINE_MODE:
            api_key = os.getenv("WANDB_API_KEY")
            if not api_key:
                raise RuntimeError("Set WANDB_API_KEY in the .env file.")
            wandb.login(key=api_key, timeout=LOGIN_TIMEOUT_SECONDS)
        self._run = wandb.init(
            project=self.project_name,
            mode=self._mode,
            config=self.config,
        )

    def log_metrics(
        self,
        metrics: dict,
        step: Optional[int] = None,
    ) -> None:
        """
        Send metrics to the active run.

        Parameters
        ----------
        metrics : dict
            Metric names mapped to numeric values.
        step : int, optional
            Step or epoch the metrics belong to.

        Raises
        ------
        RuntimeError
            If ``start_run`` has not been called.
        """
        self._require_run().log(metrics, step=step)

    def log_model(
        self,
        model: Any,
        name: str,
        description: str,
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Save the model with joblib and register it as a W&B model artifact.

        Parameters
        ----------
        model : Any
            Object to serialize, such as a fitted estimator or a dictionary
            with the estimator and its settings.
        name : str
            Artifact name. It is lowercased and non-alphanumeric characters
            are replaced by dashes.
        description : str
            Text shown next to the artifact on W&B.
        metadata : dict, optional
            Extra values stored with the artifact, such as the final loss.

        Returns
        -------
        str
            The artifact name used on W&B.

        Raises
        ------
        RuntimeError
            If ``start_run`` has not been called.

        Example
        -------
        >>> tracker.log_model(
        ...     {"forest": forest}, "AAPL", "Forest", {"rows": 1000}
        ... )
        """
        run = self._require_run()
        artifact_name = re.sub(r"[^\w.-]", "-", name.lower())
        artifact = wandb.Artifact(
            name=f"outlier-detector-{artifact_name}",
            type="model",
            description=description,
            metadata=metadata or {},
        )
        with tempfile.TemporaryDirectory() as directory:
            model_file = Path(directory) / f"{artifact_name}.joblib"
            joblib.dump(model, model_file)
            artifact.add_file(str(model_file))
            run.log_artifact(artifact)
        return artifact.name

    def finish_run(self) -> None:
        """
        Close the active run so W&B shows it as finished.
        """
        if self._run is not None:
            self._run.finish()
            self._run = None

    def _require_run(self) -> Any:
        """
        Return the active run or fail with a clear message.

        Returns
        -------
        Any
            The active W&B run.

        Raises
        ------
        RuntimeError
            If no run is active.
        """
        if self._run is None:
            raise RuntimeError("Call start_run() before logging.")
        return self._run
