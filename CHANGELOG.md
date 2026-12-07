# CHANGELOG


## v0.1.0 (2026-12-07)

### Features

- Add outlier detection, W&B tracker and light package
  ([`7c1f65b`](https://github.com/renansantosmendes/pgl_functions/commit/7c1f65b2a00e3e6157d01ac6d2b0575f9c319bba))

Port the light utilities from pgl_utils into pgl_functions, without PyTorch, TensorFlow or Keras:

- ml.outliers: market features, top outliers and price plot for an Isolation Forest outlier
  detector. - mlops.wandb_tracker: WandbExperimentTracker to start, log and finish Weights and
  Biases runs and register models as artifacts. The API key is read from WANDB_API_KEY. - GitHub
  Actions for tests, release and PyPI publishing, adapted to the new package.

Bump the version to 0.2.0.

Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>
