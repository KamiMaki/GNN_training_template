---
name: run-experiment
description: Create and run ML experiments with proper validation workflow. Use when user wants to train a model, run an experiment, create experiment notebook, test a new configuration, or start training with specific hyperparameters. Includes sanity checks, overfitting tests, MLflow logging, and reproducibility setup.
---

# Run Experiment

Create and execute ML experiments with proper validation and logging.

## Workflow

1. **Setup**: Create experiment config or notebook
2. **Sanity check**: Verify code runs without errors (fast_dev_run)
3. **Overfitting test**: Confirm model can learn (debug=overfit)
4. **Full training**: Run complete experiment with logging
5. **Document**: Record results and ensure reproducibility

## Quick Start

### CLI-based Experiment

```bash
# 1. Sanity check (1 batch, 1 epoch)
python src/train.py experiment=your_exp trainer.fast_dev_run=true

# 2. Overfitting test (should see loss decrease)
python src/train.py experiment=your_exp debug=overfit

# 3. Full training with MLflow logging
python src/train.py experiment=your_exp logger=mlflow
```

### Notebook-based Experiment

Create notebook in `notebooks/` following template in [references/notebook_template.md](references/notebook_template.md).

## Experiment Config Creation

### Basic Experiment (configs/experiment/your_exp.yaml)

```yaml
# @package _global_

defaults:
  - override /data: your_data
  - override /model: your_model
  - override /callbacks: default
  - override /logger: mlflow
  - override /trainer: default

tags: ["your_project", "experiment_type"]
seed: 42

trainer:
  min_epochs: 10
  max_epochs: 100

model:
  optimizer:
    lr: 0.001
```

### With Custom Backbone/Head

```yaml
# @package _global_

defaults:
  - override /data: cora
  - override /model: gnn
  - override /model/backbone: gcn
  - override /model/head: node_classification
  - override /callbacks: default
  - override /logger: mlflow

tags: ["gnn", "node_classification"]
seed: 42

model:
  backbone:
    hidden_channels: 64
    num_layers: 2
    dropout: 0.5
```

## Pre-training Validation

### Step 1: Fast Dev Run

Verify code executes without errors:

```bash
python src/train.py experiment=your_exp trainer.fast_dev_run=true
```

Expected: No errors, completes in seconds.

### Step 2: Overfitting Test

Verify model can learn by overfitting on small batch:

```bash
python src/train.py experiment=your_exp debug=overfit
```

Expected: Training loss should decrease significantly (ideally near 0).

If loss doesn't decrease:
- Check learning rate (try higher values)
- Verify data loading is correct
- Check loss function matches task
- Ensure model architecture is appropriate

### Step 3: Limited Training

Run a few epochs to check metrics:

```bash
python src/train.py experiment=your_exp trainer.max_epochs=5
```

Expected: Loss decreases, metrics improve over epochs.

## Full Training

### With MLflow Logging

```bash
python src/train.py experiment=your_exp logger=mlflow
```

View results:
```bash
mlflow ui --backend-store-uri mlruns/
```

### With Multiple Loggers

```bash
python src/train.py experiment=your_exp logger=many_loggers
```

### With Checkpointing

```bash
python src/train.py experiment=your_exp \
    callbacks.model_checkpoint.monitor="val/accuracy" \
    callbacks.model_checkpoint.mode="max"
```

## Reproducibility

### Set Random Seed

In config:
```yaml
seed: 42
```

Or via CLI:
```bash
python src/train.py experiment=your_exp seed=42
```

### Save Experiment Config

Hydra automatically saves config to `logs/train/runs/<timestamp>/.hydra/`

### Log to MLflow

MLflow logs:
- All hyperparameters
- Metrics per epoch
- Model checkpoints (if configured)
- Git commit hash

## Notebook Experiments

For interactive development, use notebooks. See [references/notebook_template.md](references/notebook_template.md).

Key patterns:
1. Setup rootutils for imports
2. Set seed for reproducibility
3. Create DataModule and Model
4. Configure callbacks and logger
5. Run sanity checks before full training
6. Log results to MLflow

## Common Patterns

### Resume Training

```bash
python src/train.py experiment=your_exp \
    ckpt_path="logs/train/runs/<timestamp>/checkpoints/last.ckpt"
```

### Multi-GPU Training

```bash
python src/train.py experiment=your_exp trainer=ddp trainer.devices=2
```

### Mixed Precision

```bash
python src/train.py experiment=your_exp trainer.precision=16
```

### Profiling

```bash
python src/train.py experiment=your_exp debug=profiler
```

## Evaluation

After training, evaluate on test set:

```bash
python src/eval.py experiment=your_exp \
    ckpt_path="logs/train/runs/<timestamp>/checkpoints/best.ckpt"
```
