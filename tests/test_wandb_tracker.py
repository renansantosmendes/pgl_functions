from unittest.mock import MagicMock, patch

import pytest

from pgl_functions.mlops.wandb_tracker import WandbExperimentTracker


@pytest.fixture
def wandb_module():
    with patch("pgl_functions.mlops.wandb_tracker.wandb") as module, patch(
        "pgl_functions.mlops.wandb_tracker.load_dotenv"
    ):
        yield module


@pytest.fixture
def online_environment(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")


def test_default_mode_is_online(online_environment, wandb_module):
    tracker = WandbExperimentTracker("project", {})

    assert tracker.mode == "online"


def test_disabled_mode_from_environment(monkeypatch, wandb_module):
    monkeypatch.setenv("WANDB_MODE", "disabled")

    tracker = WandbExperimentTracker("project", {})

    assert tracker.mode == "disabled"


def test_start_run_logs_in_and_initializes_run(online_environment, wandb_module):
    tracker = WandbExperimentTracker("outlier-detector", {"ticker": "AAPL"})

    tracker.start_run()

    wandb_module.login.assert_called_once_with(key="test-key", timeout=10)
    wandb_module.init.assert_called_once_with(
        project="outlier-detector",
        mode="online",
        config={"ticker": "AAPL"},
    )


def test_start_run_without_key_raises_when_online(monkeypatch, wandb_module):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    tracker = WandbExperimentTracker("project", {})

    with pytest.raises(RuntimeError, match="WANDB_API_KEY"):
        tracker.start_run()
    wandb_module.init.assert_not_called()


def test_disabled_mode_skips_login(monkeypatch, wandb_module):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    tracker = WandbExperimentTracker("project", {})

    tracker.start_run()

    wandb_module.login.assert_not_called()
    wandb_module.init.assert_called_once()
    assert wandb_module.init.call_args.kwargs["mode"] == "disabled"


def test_log_metrics_sends_values_to_run(online_environment, wandb_module):
    tracker = WandbExperimentTracker("project", {})
    tracker.start_run()

    tracker.log_metrics({"flagged_share": 0.08}, step=3)

    wandb_module.init.return_value.log.assert_called_once_with(
        {"flagged_share": 0.08}, step=3
    )


def test_log_metrics_before_start_raises(online_environment, wandb_module):
    tracker = WandbExperimentTracker("project", {})

    with pytest.raises(RuntimeError, match="start_run"):
        tracker.log_metrics({"loss": 1.0})


def test_log_model_registers_artifact_with_slugged_name(
    online_environment, wandb_module
):
    run = wandb_module.init.return_value
    artifact = MagicMock()
    artifact.name = "outlier-detector-brk-b"
    wandb_module.Artifact.return_value = artifact
    tracker = WandbExperimentTracker("project", {})
    tracker.start_run()

    registered = tracker.log_model(
        {"forest": "fake"},
        "BRK B",
        "Isolation Forest",
        {"rows": 10},
    )

    wandb_module.Artifact.assert_called_once_with(
        name="outlier-detector-brk-b",
        type="model",
        description="Isolation Forest",
        metadata={"rows": 10},
    )
    artifact.add_file.assert_called_once()
    run.log_artifact.assert_called_once_with(artifact)
    assert registered == "outlier-detector-brk-b"


def test_finish_run_closes_run_once(online_environment, wandb_module):
    tracker = WandbExperimentTracker("project", {})
    tracker.start_run()
    run = wandb_module.init.return_value

    tracker.finish_run()
    tracker.finish_run()

    run.finish.assert_called_once()
