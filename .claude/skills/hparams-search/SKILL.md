---
name: hparams-search
description: Configure and run hyperparameter optimization using Optuna with Hydra. Use when user wants to tune hyperparameters, find optimal learning rate, search for best architecture, run HPO/AutoML, optimize model performance, or set up hyperparameter sweeps.
---

# Hyperparameter Search

Configure and run Optuna-based hyperparameter optimization.

## Quick Start

```bash
# Run HP search with existing config
python src/train.py -m hparams_search=mnist_optuna experiment=example

# With custom number of trials
python src/train.py -m hparams_search=mnist_optuna experiment=example hydra.sweeper.n_trials=50
```

## Create Search Config

### Basic Template (configs/hparams_search/your_search.yaml)

```yaml
# @package _global_

defaults:
  - override /hydra/sweeper: optuna

# Metric to optimize (must match logged metric name)
optimized_metric: "val/accuracy"

hydra:
  mode: "MULTIRUN"

  sweeper:
    _target_: hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper

    # Persist results to database (optional)
    storage: null  # or "sqlite:///optuna.db"
    study_name: null

    # Parallel workers
    n_jobs: 1

    # Optimization direction
    direction: maximize  # or "minimize" for loss

    # Number of trials
    n_trials: 50

    # Sampler configuration
    sampler:
      _target_: optuna.samplers.TPESampler
      seed: 42
      n_startup_trials: 10

    # Search space
    params:
      model.optimizer.lr: interval(0.0001, 0.1)
      model.backbone.hidden_channels: choice(32, 64, 128, 256)
      model.backbone.num_layers: range(1, 5)
      model.backbone.dropout: interval(0.0, 0.7)
      data.batch_size: choice(16, 32, 64, 128)
```

## Search Space Types

### Continuous (interval)

```yaml
# Log-uniform sampling (good for learning rate)
model.optimizer.lr: interval(0.0001, 0.1)

# Linear sampling
model.backbone.dropout: interval(0.0, 0.5)
```

### Discrete (choice)

```yaml
# Categorical choices
model.optimizer._target_: choice(torch.optim.Adam, torch.optim.SGD)

# Numeric choices
data.batch_size: choice(16, 32, 64, 128)
model.backbone.hidden_channels: choice(32, 64, 128, 256)
```

### Integer Range

```yaml
# Integer range [start, end)
model.backbone.num_layers: range(1, 6)
trainer.max_epochs: range(50, 200, step=10)
```

## Sampler Options

### TPE (Recommended)

```yaml
sampler:
  _target_: optuna.samplers.TPESampler
  seed: 42
  n_startup_trials: 10  # Random trials before optimization
```

### Random Search

```yaml
sampler:
  _target_: optuna.samplers.RandomSampler
  seed: 42
```

### Grid Search

```yaml
sampler:
  _target_: optuna.samplers.GridSampler
  search_space:
    model.optimizer.lr: [0.001, 0.01, 0.1]
    model.backbone.hidden_channels: [32, 64, 128]
```

### CMA-ES (for continuous)

```yaml
sampler:
  _target_: optuna.samplers.CmaEsSampler
  seed: 42
```

## Pruning (Early Stopping)

Add pruning to stop bad trials early:

```yaml
hydra:
  sweeper:
    # ... other config ...

    # Pruner configuration
    pruner:
      _target_: optuna.pruners.MedianPruner
      n_startup_trials: 5
      n_warmup_steps: 10
      interval_steps: 1
```

Enable in LightningModule:

```python
from optuna.integration import PyTorchLightningPruningCallback

# Add to callbacks
callbacks.append(
    PyTorchLightningPruningCallback(trial, monitor="val/loss")
)
```

## Multi-Objective Optimization

```yaml
hydra:
  sweeper:
    direction: [maximize, minimize]  # Multiple objectives
    n_trials: 100

    params:
      model.optimizer.lr: interval(0.0001, 0.1)
```

Return multiple metrics:

```python
# In train.py, return tuple
return val_accuracy, val_loss
```

## Distributed Search

### SQLite Storage (Single Machine)

```yaml
hydra:
  sweeper:
    storage: "sqlite:///optuna_study.db"
    study_name: "my_experiment"
    n_jobs: 4  # Parallel workers
```

### PostgreSQL (Multi-Machine)

```yaml
hydra:
  sweeper:
    storage: "postgresql://user:pass@host:5432/optuna"
    study_name: "my_experiment"
    n_jobs: 1  # Each machine runs 1 job
```

Run on multiple machines:
```bash
# Machine 1
python src/train.py -m hparams_search=your_search

# Machine 2 (same command, shares study)
python src/train.py -m hparams_search=your_search
```

## Analysis

### View Results in Terminal

```bash
# After search completes, results are printed
# Best trial info is shown automatically
```

### Optuna Dashboard

```bash
# Install dashboard
pip install optuna-dashboard

# Launch (requires storage)
optuna-dashboard sqlite:///optuna_study.db
```

### Python Analysis

```python
import optuna

# Load study
study = optuna.load_study(
    study_name="my_experiment",
    storage="sqlite:///optuna_study.db",
)

# Best trial
print(f"Best value: {study.best_value}")
print(f"Best params: {study.best_params}")

# All trials
df = study.trials_dataframe()
print(df.head())

# Visualization
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
)

plot_optimization_history(study).show()
plot_param_importances(study).show()
plot_parallel_coordinate(study).show()
```

## Common Patterns

### Learning Rate Search

```yaml
params:
  model.optimizer.lr: interval(0.00001, 0.1)

sampler:
  _target_: optuna.samplers.TPESampler
  seed: 42
```

### Architecture Search

```yaml
params:
  model.backbone.hidden_channels: choice(32, 64, 128, 256, 512)
  model.backbone.num_layers: range(1, 6)
  model.backbone.dropout: interval(0.0, 0.7)
  model.head.hidden_channels: choice(32, 64, 128)
```

### Full Search

```yaml
params:
  # Optimizer
  model.optimizer.lr: interval(0.0001, 0.1)
  model.optimizer.weight_decay: interval(0.0, 0.1)

  # Architecture
  model.backbone.hidden_channels: choice(32, 64, 128, 256)
  model.backbone.num_layers: range(1, 5)
  model.backbone.dropout: interval(0.0, 0.5)

  # Training
  data.batch_size: choice(16, 32, 64, 128)
  trainer.max_epochs: range(50, 200, step=25)
```

## Best Practices

1. **Start small**: Begin with 20-50 trials, increase if needed
2. **Use TPE sampler**: Better than random for most cases
3. **Enable pruning**: Saves compute by stopping bad trials
4. **Set good bounds**: Narrow search space based on prior knowledge
5. **Use SQLite storage**: Persist results, enable resume
6. **Log to MLflow**: Track all trials for later analysis

## Example Configs

See [references/search_configs.md](references/search_configs.md) for complete examples.
