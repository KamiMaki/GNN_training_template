---
name: analyze-results
description: Analyze ML experiment results from MLflow, checkpoints, and logs. Use when user asks to compare experiments, analyze training curves, find best hyperparameters, review model performance, interpret metrics, or generate experiment reports. Covers MLflow queries, metric visualization, and result interpretation.
---

# Analyze Results

Analyze and compare ML experiment results from MLflow and training logs.

## Workflow

1. **Query**: Retrieve experiment data from MLflow
2. **Compare**: Analyze metrics across runs
3. **Visualize**: Plot training curves and comparisons
4. **Report**: Summarize findings and recommendations

## MLflow Queries

### Start MLflow UI

```bash
mlflow ui --backend-store-uri mlruns/
```

Open http://localhost:5000 in browser.

### Python API Queries

```python
import mlflow

# Set tracking URI
mlflow.set_tracking_uri("mlruns/")

# List experiments
experiments = mlflow.search_experiments()
for exp in experiments:
    print(f"{exp.experiment_id}: {exp.name}")

# Get runs from experiment
runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    order_by=["metrics.val/loss ASC"],
)
print(runs[["run_id", "metrics.val/loss", "metrics.val/accuracy"]])

# Get best run
best_run = runs.iloc[0]
print(f"Best run: {best_run['run_id']}")
print(f"Best val loss: {best_run['metrics.val/loss']}")

# Load specific run
run = mlflow.get_run(run_id="<run_id>")
print(run.data.params)
print(run.data.metrics)
```

### Filter Runs

```python
# By metric threshold
good_runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    filter_string="metrics.`val/accuracy` > 0.9",
)

# By parameter value
lr_runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    filter_string="params.`model.optimizer.lr` = '0.001'",
)

# By tag
tagged_runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    filter_string="tags.`mlflow.runName` LIKE '%baseline%'",
)
```

## Metric Analysis

### Load Training History

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Get metric history
run_id = "<your_run_id>"
history = client.get_metric_history(run_id, "val/loss")
steps = [h.step for h in history]
values = [h.value for h in history]
```

### Compare Multiple Runs

```python
import pandas as pd
import matplotlib.pyplot as plt

# Get runs to compare
runs = mlflow.search_runs(
    experiment_names=["your_experiment"],
    max_results=5,
    order_by=["metrics.val/loss ASC"],
)

# Plot comparison
fig, ax = plt.subplots(figsize=(10, 6))
for _, run in runs.iterrows():
    history = client.get_metric_history(run["run_id"], "val/loss")
    steps = [h.step for h in history]
    values = [h.value for h in history]
    ax.plot(steps, values, label=run["run_id"][:8])

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Loss")
ax.legend()
plt.show()
```

## Result Interpretation

### Key Metrics to Check

1. **Training Loss**: Should decrease steadily
2. **Validation Loss**: Should decrease, watch for overfitting
3. **Train-Val Gap**: Large gap indicates overfitting
4. **Metric Convergence**: Check if metrics plateaued

### Common Patterns

| Pattern | Diagnosis | Solution |
|---------|-----------|----------|
| Val loss increases while train decreases | Overfitting | More regularization, early stopping |
| Both losses plateau high | Underfitting | Larger model, more features |
| Loss oscillates | LR too high | Reduce learning rate |
| Loss decreases very slowly | LR too low | Increase learning rate |
| Loss spikes then recovers | Gradient issues | Gradient clipping, lower LR |

### Hyperparameter Impact

```python
# Correlation between params and metrics
import seaborn as sns

runs = mlflow.search_runs(experiment_names=["hparam_search"])
runs["lr"] = runs["params.model.optimizer.lr"].astype(float)
runs["val_acc"] = runs["metrics.val/accuracy"]

# Plot parameter vs metric
sns.scatterplot(data=runs, x="lr", y="val_acc")
plt.xscale("log")
plt.xlabel("Learning Rate")
plt.ylabel("Validation Accuracy")
plt.show()
```

## Report Generation

### Summary Template

```python
def generate_report(experiment_name: str) -> str:
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=["metrics.val/loss ASC"],
    )

    best = runs.iloc[0]

    report = f"""
# Experiment Report: {experiment_name}

## Summary
- Total runs: {len(runs)}
- Best validation loss: {best['metrics.val/loss']:.4f}
- Best validation accuracy: {best.get('metrics.val/accuracy', 'N/A')}

## Best Run Configuration
- Run ID: {best['run_id']}
- Learning rate: {best.get('params.model.optimizer.lr', 'N/A')}
- Hidden channels: {best.get('params.model.backbone.hidden_channels', 'N/A')}

## Hyperparameter Ranges Tested
- Learning rate: {runs['params.model.optimizer.lr'].unique().tolist()}

## Recommendations
- [Add based on analysis]
"""
    return report

print(generate_report("your_experiment"))
```

## Load Best Model

```python
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

# From checkpoint
ckpt_path = "logs/train/runs/<timestamp>/checkpoints/best.ckpt"
model = YourModule.load_from_checkpoint(ckpt_path)
model.eval()

# From MLflow
logged_model = f"runs:/{run_id}/model"
model = mlflow.pytorch.load_model(logged_model)
```

## Notebook Analysis Template

See [references/analysis_notebook.md](references/analysis_notebook.md) for complete analysis notebook template.
