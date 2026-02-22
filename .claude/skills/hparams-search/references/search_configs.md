# Hyperparameter Search Config Examples

Complete examples for different search scenarios.

## GNN Architecture Search

```yaml
# configs/hparams_search/gnn_architecture_optuna.yaml
# @package _global_

# Usage: python src/train.py -m hparams_search=gnn_architecture_optuna experiment=cora_gcn

defaults:
  - override /hydra/sweeper: optuna

optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: "sqlite:///gnn_architecture_study.db"
    study_name: "gnn_architecture"
    n_jobs: 1
    direction: maximize
    n_trials: 100

    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 20

    params:
      # Backbone architecture
      model.backbone.hidden_channels: choice(16, 32, 64, 128, 256)
      model.backbone.out_channels: choice(16, 32, 64, 128)
      model.backbone.num_layers: range(1, 6)
      model.backbone.dropout: interval(0.0, 0.8)

      # Optimizer
      model.optimizer.lr: interval(0.0001, 0.1)
      model.optimizer.weight_decay: interval(0.0, 0.01)

      # Training
      trainer.max_epochs: range(100, 500, step=50)
```

## Tabular DNN Search

```yaml
# configs/hparams_search/tabular_dnn_optuna.yaml
# @package _global_

# Usage: python src/train.py -m hparams_search=tabular_dnn_optuna experiment=penguins_dnn

defaults:
  - override /hydra/sweeper: optuna

optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: "sqlite:///tabular_dnn_study.db"
    study_name: "tabular_dnn"
    n_jobs: 1
    direction: maximize
    n_trials: 50

    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 10

    params:
      # Architecture
      model.backbone.hidden_dims: choice([64], [128], [64, 32], [128, 64], [256, 128, 64])
      model.backbone.dropout: interval(0.0, 0.5)
      model.backbone.use_batch_norm: choice(true, false)

      # Optimizer
      model.optimizer.lr: interval(0.0001, 0.01)
      model.optimizer.weight_decay: interval(0.0, 0.1)

      # Data
      data.batch_size: choice(16, 32, 64, 128)
```

## Learning Rate Finder

```yaml
# configs/hparams_search/lr_finder.yaml
# @package _global_

# Quick LR search: python src/train.py -m hparams_search=lr_finder experiment=example

defaults:
  - override /hydra/sweeper: optuna

optimized_metric: "val/loss"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: null
    n_jobs: 1
    direction: minimize
    n_trials: 20

    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 5

    params:
      model.optimizer.lr: interval(0.00001, 0.1)

# Quick training for LR search
trainer:
  max_epochs: 10
  enable_checkpointing: false

callbacks:
  model_checkpoint: null
```

## Full Architecture + Training Search

```yaml
# configs/hparams_search/full_search_optuna.yaml
# @package _global_

defaults:
  - override /hydra/sweeper: optuna

optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: "sqlite:///full_search.db"
    study_name: "full_architecture_search"
    n_jobs: 2
    direction: maximize
    n_trials: 200

    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 30

    # Early stopping for bad trials
    pruner:
      _target_: optuna.pruners.MedianPruner
      n_startup_trials: 10
      n_warmup_steps: 20
      interval_steps: 5

    params:
      # Model architecture
      model.backbone.hidden_channels: choice(32, 64, 128, 256)
      model.backbone.num_layers: range(1, 5)
      model.backbone.dropout: interval(0.1, 0.7)

      # Head
      model.head.hidden_channels: choice(32, 64, 128)

      # Optimizer choice
      model.optimizer._target_: choice(torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)
      model.optimizer.lr: interval(0.0001, 0.1)
      model.optimizer.weight_decay: interval(0.0, 0.1)

      # Scheduler
      model.scheduler._target_: choice(null, torch.optim.lr_scheduler.CosineAnnealingLR, torch.optim.lr_scheduler.StepLR)

      # Training
      data.batch_size: choice(16, 32, 64, 128)
      trainer.max_epochs: range(50, 200, step=25)
      trainer.gradient_clip_val: choice(0.0, 0.5, 1.0)
```

## Multi-GPU Search

```yaml
# configs/hparams_search/distributed_search.yaml
# @package _global_

defaults:
  - override /hydra/sweeper: optuna
  - override /trainer: ddp

optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: "postgresql://user:pass@localhost:5432/optuna"
    study_name: "distributed_search"
    n_jobs: 1  # Each node runs 1 trial at a time
    direction: maximize
    n_trials: 500

    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 50
      multivariate: true  # Better for correlated params

    params:
      model.optimizer.lr: interval(0.0001, 0.1)
      model.backbone.hidden_channels: choice(64, 128, 256, 512)
      model.backbone.num_layers: range(2, 8)

trainer:
  devices: 2
  accelerator: gpu
  strategy: ddp
```

## Grid Search Example

```yaml
# configs/hparams_search/grid_search.yaml
# @package _global_

# For exhaustive search over small parameter space

defaults:
  - override /hydra/sweeper: optuna

optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper
    storage: "sqlite:///grid_search.db"
    study_name: "grid_search"
    n_jobs: 4
    direction: maximize

    sampler:
      _target_: optuna.samplers.GridSampler
      search_space:
        model.optimizer.lr: [0.001, 0.01, 0.1]
        model.backbone.hidden_channels: [32, 64, 128]
        model.backbone.dropout: [0.0, 0.3, 0.5]
        # Total: 3 * 3 * 3 = 27 trials
```

## Analysis Notebook Template

```python
#!/usr/bin/env python3
"""Analyze hyperparameter search results."""

import optuna
import pandas as pd
import matplotlib.pyplot as plt
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
    plot_slice,
    plot_contour,
)

# Load study
study = optuna.load_study(
    study_name="your_study",
    storage="sqlite:///your_study.db",
)

# Summary
print(f"Number of trials: {len(study.trials)}")
print(f"Best trial value: {study.best_value:.4f}")
print(f"Best parameters:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")

# Export to DataFrame
df = study.trials_dataframe()
df.to_csv("hparam_search_results.csv", index=False)

# Visualizations
fig = plot_optimization_history(study)
fig.write_html("optimization_history.html")

fig = plot_param_importances(study)
fig.write_html("param_importances.html")

fig = plot_parallel_coordinate(study)
fig.write_html("parallel_coordinate.html")

fig = plot_slice(study)
fig.write_html("slice_plot.html")

# Contour plot for 2 params
fig = plot_contour(study, params=["model.optimizer.lr", "model.backbone.hidden_channels"])
fig.write_html("contour_plot.html")

print("Visualizations saved!")
```
