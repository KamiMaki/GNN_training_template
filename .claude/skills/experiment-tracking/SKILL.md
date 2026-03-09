---
name: experiment-tracking
description: Set up and manage experiment tracking with MLflow, Tensorboard, or other loggers. Use when user wants to configure logging, view experiment history, compare runs, tag experiments, organize MLflow experiments, set up tracking server, query logged metrics, or manage experiment metadata. Also triggers on "MLflow", "tensorboard", "experiment tracking", "log metrics", "compare runs", "experiment history", "where are my results", or any request about recording and organizing ML experiment results.
---

# Experiment Tracking

Configure, manage, and query experiment tracking across the project.

## Logger Setup

### MLflow (recommended)

```bash
# Run with MLflow logging
python src/train.py experiment=your_exp logger=mlflow

# Start MLflow UI
mlflow ui --backend-store-uri mlruns/ --port 5000
```

Config: `configs/logger/mlflow.yaml`
```yaml
mlflow:
  _target_: lightning.pytorch.loggers.MLFlowLogger
  experiment_name: "default"
  tracking_uri: "file:./mlruns"
  tags: null
```

### TensorBoard

```bash
python src/train.py experiment=your_exp logger=tensorboard

# Start TensorBoard
tensorboard --logdir logs/
```

### Multiple Loggers

```bash
python src/train.py experiment=your_exp 'logger=[mlflow,tensorboard]'
```

## Experiment Organization

### Tagging Strategy

```yaml
# In experiment config
tags: ["project_name", "task_type", "model_arch", "version"]

# Example
tags: ["penguins", "classification", "tabular_dnn", "v1"]
```

### Naming Convention

```
experiment_name: {dataset}_{model}_{version}
run_name: {experiment}_{date}_{seed}
```

### MLflow Experiment Structure

```
MLflow Experiments/
├── penguins_classification/
│   ├── run_001 (tabular_dnn, lr=0.001)
│   ├── run_002 (tabular_dnn, lr=0.01)
│   └── run_003 (tabular_dnn, lr=0.0001)
├── cora_node_classification/
│   ├── run_001 (gcn)
│   ├── run_002 (gat)
│   └── run_003 (graphsage)
└── hparams_search/
    └── optuna_study_001
```

## Querying Results

### MLflow Python API

```python
import mlflow

# Set tracking URI
mlflow.set_tracking_uri("file:./mlruns")

# List experiments
experiments = mlflow.search_experiments()
for exp in experiments:
    print(f"{exp.experiment_id}: {exp.name}")

# Search runs
runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    filter_string="metrics.`val/accuracy` > 0.8",
    order_by=["metrics.`val/accuracy` DESC"],
    max_results=10,
)
print(runs[["run_id", "params.model/optimizer.lr", "metrics.val/accuracy"]])

# Get best run
best_run = runs.iloc[0]
print(f"Best accuracy: {best_run['metrics.val/accuracy']:.4f}")
print(f"Run ID: {best_run['run_id']}")
```

### Compare Runs

```python
def compare_runs(experiment_name, metric="val/accuracy"):
    """Compare all runs in an experiment."""
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.`{metric}` DESC"],
    )

    # Summary table
    cols = [c for c in runs.columns if c.startswith("params.") or c.startswith("metrics.")]
    summary = runs[["run_id", "start_time"] + cols].head(20)
    return summary
```

### Load Run Artifacts

```python
# Load metrics history
client = mlflow.tracking.MlflowClient()
run_id = "your_run_id"

# Get all metrics
metrics = {}
for key in client.get_run(run_id).data.metrics:
    history = client.get_metric_history(run_id, key)
    metrics[key] = [(m.step, m.value) for m in history]

# Load as DataFrame
import pandas as pd
for key, values in metrics.items():
    steps, vals = zip(*values)
    metrics[key] = pd.Series(vals, index=steps, name=key)
metrics_df = pd.DataFrame(metrics)
```

## Custom Logging in LitModule

```python
class YourModule(LightningModule):
    def training_step(self, batch, batch_idx):
        loss = self.compute_loss(batch)

        # Log scalar metrics
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        # Log learning rate
        lr = self.optimizers().param_groups[0]["lr"]
        self.log("train/lr", lr, on_step=True)

        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.compute_loss(batch)
        acc = self.val_accuracy(pred, target)

        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/accuracy", acc, on_epoch=True, prog_bar=True)

    def on_train_epoch_end(self):
        # Log custom aggregated metrics
        pass
```

## Logging Best Practices

1. **Log hyperparameters**: Hydra handles this automatically via `save_hyperparameters()`
2. **Log metrics consistently**: Use same metric names across experiments for comparison
3. **Tag runs**: Add descriptive tags for filtering
4. **Log artifacts**: Save confusion matrices, plots as MLflow artifacts
5. **Set experiment name**: Group related runs under the same experiment
6. **Log system info**: GPU type, framework version (Lightning logs some automatically)

```python
# Log artifacts to MLflow
import mlflow
mlflow.log_artifact("figures/confusion_matrix.png")
mlflow.log_artifact("configs/experiment/your_exp.yaml")
```
