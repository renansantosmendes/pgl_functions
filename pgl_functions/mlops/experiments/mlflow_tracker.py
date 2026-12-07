from pgl_functions.mlops.experiments.base_tracker import BaseExperimentTracker

import os
import json
import time
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif"}


class MLflowTracker(BaseExperimentTracker):
    """
    Unified MLflow experiment tracker for scikit-learn models.

    Handles run lifecycle, parameter/metric logging, artifact persistence,
    and scikit-learn model registration in a single consistent API.

    Parameters
    ----------
    experiment_name : str
        Name of the MLflow experiment. Created automatically if it does
        not exist.
    tracking_uri : str
        MLflow tracking server URI. Defaults to a local './mlruns' folder.
        Ignored when DagHub credentials are provided.
    tags : dict, optional
        Key-value tags attached to every run started by this tracker.
    run_name : str, optional
        Human-readable label shown in the MLflow UI for this run.
        If omitted, MLflow generates an automatic name.
    dagshub_url : str, optional
        Full DagHub repository URL, e.g.
        ``"https://dagshub.com/username/repo-name"``.
        Extra path segments (e.g. ``/experiments``) are ignored.
        When supplied together with *dagshub_user* and *dagshub_token*,
        all MLflow runs are persisted on DagHub via its native HTTP
        tracking endpoint — no ``dagshub`` SDK required.
    dagshub_user : str, optional
        DagHub username used for authentication.
    dagshub_token : str, optional
        DagHub personal access token used for authentication.

    Examples
    --------
    Local storage (default)::

        with MLflowTracker("my_experiment") as tracker:
            tracker.log_params({"lr": 1e-3, "epochs": 50})
            tracker.log_metrics({"accuracy": 0.95})
            tracker.log_sklearn_model(model, "random_forest")

    DagHub remote storage::

        with MLflowTracker(
            "my_experiment",
            dagshub_url="https://dagshub.com/user/repo",
            dagshub_user="user",
            dagshub_token="<token>",
        ) as tracker:
            tracker.log_params({"lr": 1e-3})
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str = "./mlruns",
        tags: dict | None = None,
        run_name: str | None = None,
        dagshub_url: str | None = None,
        dagshub_user: str | None = None,
        dagshub_token: str | None = None,
    ):
        self.experiment_name = experiment_name
        self.tags = tags or {}
        self._run_name = run_name
        self._run = None
        self._start_time: float = 0.0
        self.client = mlflow

        if dagshub_url and dagshub_user and dagshub_token:
            self._init_dagshub(dagshub_url, dagshub_user, dagshub_token)
        else:
            mlflow.set_tracking_uri(tracking_uri)

        mlflow.set_experiment(experiment_name)

    def _init_dagshub(self, url: str, user: str, token: str) -> None:
        """Configure MLflow to use DagHub as the remote tracking store.

        Connects via MLflow's native HTTP tracking — no dagshub SDK required.
        The MLflow URI is derived by stripping any trailing path segments
        beyond ``/<user>/<repo>`` and appending ``.mlflow``.
        """
        # Normalise URL: keep only scheme + host + first two path segments
        # e.g. "https://dagshub.com/user/repo/experiments" → "https://dagshub.com/user/repo"
        parts = url.rstrip("/").split("/")
        base_url = "/".join(parts[:5])  # https: + "" + host + user + repo
        mlflow_uri = base_url + ".mlflow"

        os.environ["MLFLOW_TRACKING_USERNAME"] = user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        mlflow.set_tracking_uri(mlflow_uri)
        print(f"[MLflowTracker] DagHub tracking enabled → {mlflow_uri}")

    # ──────────────────────────────────────────────────────────────
    #  Context manager
    # ──────────────────────────────────────────────────────────────

    def __enter__(self):
        self.start_run(run_name=self._run_name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        status = "FAILED" if exc_type else "FINISHED"
        self.end_run(status=status)
        return False  # do not suppress exceptions

    # ──────────────────────────────────────────────────────────────
    #  Run lifecycle
    # ──────────────────────────────────────────────────────────────

    def start_run(self, run_name: str | None = None) -> "MLflowTracker":
        """
        Start a new MLflow run.

        Parameters
        ----------
        run_name : str, optional
            Human-readable label shown in the MLflow UI.

        Returns
        -------
        MLflowTracker
            Self, so the method can be chained.
        """
        self._run = self.client.start_run(run_name=run_name, tags=self.tags)
        self._start_time = time.time()
        return self

    def end_run(self, status: str = "FINISHED") -> None:
        """
        Finalize the active run.

        Parameters
        ----------
        status : str
            MLflow terminal status. One of 'FINISHED', 'FAILED', 'KILLED'.
        """
        self.client.end_run()
        self._run = None

    # ──────────────────────────────────────────────────────────────
    #  Parameters and metrics
    # ──────────────────────────────────────────────────────────────

    def log_params(self, params: dict) -> None:
        """
        Log a dictionary of hyperparameters.

        All values are coerced to strings, as required by MLflow.
        Call once per run; parameters are immutable after being logged.

        Parameters
        ----------
        params : dict
            Hyperparameter name-value pairs.
        """
        self.client.log_params(params)

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        """
        Log a dictionary of scalar metrics, optionally at a given step.

        Can be called multiple times throughout training to record
        per-epoch or per-batch values.

        Parameters
        ----------
        metrics : dict
            Metric name-value pairs. Values must be numeric.
        step : int, optional
            Training step or epoch index associated with these values.
        """
        self.client.log_metrics(metrics, step=step)

    def log_model(self, model, name: str) -> None:
        self.client.log_model(name, model)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """
        Log a single scalar metric.

        Parameters
        ----------
        key : str
            Metric name.
        value : float
            Metric value.
        step : int, optional
            Training step or epoch index.
        """
        mlflow.log_metric(key, value, step=step)

    # ──────────────────────────────────────────────────────────────
    #  Generic artifacts
    # ──────────────────────────────────────────────────────────────

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        """
        Upload an arbitrary local file as a run artifact.

        Parameters
        ----------
        local_path : str
            Path to the file on the local filesystem.
        artifact_path : str, optional
            Destination sub-directory inside the run's artifact store.
        """
        mlflow.log_artifact(local_path, artifact_path)

    def log_dict_as_json(self, data: dict, filename: str) -> None:
        """
        Serialize a dictionary to JSON and upload it as an artifact.

        Parameters
        ----------
        data : dict
            Data to serialize. Non-serializable values are coerced to str.
        filename : str
            Artifact destination path (e.g. 'config/params.json').
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f, indent=2, default=str)
            tmp = f.name
        mlflow.log_artifact(tmp, artifact_path=filename)
        os.unlink(tmp)

    def log_numpy_array(self, array: np.ndarray, filename: str) -> None:
        """
        Save a NumPy array to a .npy file and upload it as an artifact.

        Parameters
        ----------
        array : np.ndarray
            Array to persist.
        filename : str
            Artifact destination path (e.g. 'arrays/weights.npy').
        """
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
            np.save(f, array)
            tmp = f.name
        mlflow.log_artifact(tmp, artifact_path=filename)
        os.unlink(tmp)

    def log_image(
        self,
        image,
        artifact_path: str,
        step: int | None = None,
    ) -> None:
        """
        Log an image or animated GIF as a run artifact.

        Accepts a file path (str / Path) or an in-memory image
        (PIL.Image or numpy array). Animated GIFs must be supplied as
        a file path — MLflow's native image logger does not support
        multi-frame GIFs.

        Supported extensions when passing a file path:
        ``.png``, ``.jpg``, ``.jpeg``, ``.gif``.

        Parameters
        ----------
        image : str | Path | PIL.Image.Image | np.ndarray
            Image source. When a file path is given the file is uploaded
            as-is (preserving the original format, including animated GIFs).
            When a PIL image or NumPy array is given it is logged via
            ``mlflow.log_image``.
        artifact_path : str
            Destination path inside the run's artifact store, including
            the filename (e.g. ``"plots/confusion_matrix.png"``).
        step : int, optional
            Training step associated with this image (only used when
            *image* is a PIL image or numpy array).
        """
        if isinstance(image, (str, Path)):
            src = Path(image)
            ext = src.suffix.lower()
            if ext not in _IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported image extension '{ext}'. "
                    f"Allowed: {sorted(_IMAGE_EXTENSIONS)}"
                )
            artifact_dir = str(Path(artifact_path).parent)
            mlflow.log_artifact(str(src), artifact_path=artifact_dir or None)
        else:
            # PIL.Image or np.ndarray — delegate to mlflow.log_image
            mlflow.log_image(image, artifact_path, step=step)

        print(f"[MLflowTracker] Image logged at '{artifact_path}'")

    # ──────────────────────────────────────────────────────────────
    #  scikit-learn
    # ──────────────────────────────────────────────────────────────

    def log_sklearn_model(
        self,
        model,
        artifact_path: str = "sklearn_model",
        input_example: Any = None,
        register_as: str | None = None,
    ) -> None:
        """
        Log a fitted scikit-learn estimator and its metadata.

        Automatically extracts and logs:
        - ``model.get_params()`` as run parameters
        - ``feature_importances_`` as a .npy artifact (tree-based models)
        - ``classes_`` as a JSON artifact (classifiers)

        Parameters
        ----------
        model : sklearn estimator
            A fitted scikit-learn compatible model.
        artifact_path : str
            Artifact sub-directory for the serialized model.
        input_example : array-like, optional
            A sample input used to infer the model signature.
        register_as : str, optional
            If provided, registers the model in the MLflow Model Registry
            under this name.
        """
        self.log_params(model.get_params())

        if hasattr(model, "feature_importances_"):
            self.log_numpy_array(
                model.feature_importances_,
                filename="feature_importances.npy",
            )

        if hasattr(model, "classes_"):
            self.log_dict_as_json(
                {"classes": model.classes_.tolist()},
                filename="classes.json",
            )

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            input_example=input_example,
            registered_model_name=register_as,
        )
        print(f"[MLflowTracker] sklearn model saved at '{artifact_path}'")

    def log_sklearn_cv_results(self, cv_results: dict) -> None:
        """
        Log the results of a GridSearchCV or RandomizedSearchCV object.

        Logs the best cross-validation score as a metric and the full
        result summary as a JSON artifact.

        Parameters
        ----------
        cv_results : dict
            A dict containing at least 'best_score_' and 'best_params_'
            keys, as returned by ``GridSearchCV.__dict__``.
        """
        summary = {
            "best_score": float(cv_results.get("best_score_", 0)),
            "best_params": cv_results.get("best_params_", {}),
        }
        self.log_metrics({"cv_best_score": summary["best_score"]})
        self.log_dict_as_json(summary, filename="cv_results.json")

    # ──────────────────────────────────────────────────────────────
    #  Utilities
    # ──────────────────────────────────────────────────────────────

    def log_environment(self) -> None:
        """
        Log the versions of key libraries present in the current environment.

        Captures Python, NumPy, scikit-learn, Pandas and MLflow versions. Saves them as a JSON artifact and also
        logs them as run parameters prefixed with 'env_'.
        """
        import sys

        versions: dict = {"python": sys.version}
        for lib in [
            "numpy",
            "sklearn",
            "mlflow",
            "pandas",
        ]:
            try:
                versions[lib] = __import__(lib).__version__
            except ImportError:
                pass
        self.log_dict_as_json(versions, filename="environment.json")
        self.log_params({f"env_{k}": v.split()[0] for k, v in versions.items()})

    @property
    def run_id(self) -> str | None:
        """Active run ID, or None if no run is in progress."""
        return self._run.info.run_id if self._run else None

    @property
    def run_url(self) -> str | None:
        """
        Best-effort URL to view this run in the MLflow UI.

        Returns None if no run is active.
        """
        if not self._run:
            return None
        uri = mlflow.get_tracking_uri()
        return f"{uri}/#/experiments/.../runs/{self.run_id}"


# ══════════════════════════════════════════════════════════════════
#  Usage examples
# ══════════════════════════════════════════════════════════════════


def example_sklearn():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    with MLflowTracker("iris_sklearn") as tracker:
        tracker.log_environment()
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        tracker.log_metrics(
            {
                "accuracy": accuracy_score(y_test, y_pred),
                "f1_macro": f1_score(y_test, y_pred, average="macro"),
            }
        )
        tracker.log_sklearn_model(model, register_as="IrisClassifier")
        print("sklearn run_id:", tracker.run_id)


if __name__ == "__main__":
    print("=== scikit-learn ===")
    example_sklearn()
    print("\nOpen the UI:  mlflow ui --backend-store-uri ./mlruns")
