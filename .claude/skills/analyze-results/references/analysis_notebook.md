# Analysis Notebook Template

Complete template for analyzing experiment results.

## Notebook Structure

```python
# Cell 1: Title (Markdown)
"""
# Experiment Analysis: [Experiment Name]

Analysis of training results and model comparison.

## Contents
1. Setup and Data Loading
2. Run Comparison
3. Training Curves
4. Hyperparameter Analysis
5. Best Model Evaluation
6. Conclusions
"""

# Cell 2: Setup
import rootutils
root = rootutils.setup_root(search_from=".", indicator="pyproject.toml", pythonpath=True)

import mlflow
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlflow.tracking import MlflowClient

# Configure
mlflow.set_tracking_uri(str(root / "mlruns"))
client = MlflowClient()

EXPERIMENT_NAME = "your_experiment"

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# Cell 3: Load Runs (Markdown)
"""
## 1. Load Experiment Runs
"""

# Cell 4: Query Runs
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    order_by=["metrics.val/loss ASC"],
)

print(f"Total runs: {len(runs)}")
print(f"\nTop 5 runs by validation loss:")
display(runs[["run_id", "metrics.val/loss", "metrics.val/accuracy", "params.model.optimizer.lr"]].head())

# Cell 5: Run Statistics
print("Metric Statistics:")
print(runs[["metrics.val/loss", "metrics.val/accuracy", "metrics.test/accuracy"]].describe())

# Cell 6: Comparison Section (Markdown)
"""
## 2. Run Comparison
"""

# Cell 7: Best vs Worst Comparison
best_run = runs.iloc[0]
worst_run = runs.iloc[-1]

comparison = pd.DataFrame({
    "Best Run": [
        best_run["run_id"][:8],
        best_run["metrics.val/loss"],
        best_run.get("metrics.val/accuracy", "N/A"),
        best_run.get("params.model.optimizer.lr", "N/A"),
    ],
    "Worst Run": [
        worst_run["run_id"][:8],
        worst_run["metrics.val/loss"],
        worst_run.get("metrics.val/accuracy", "N/A"),
        worst_run.get("params.model.optimizer.lr", "N/A"),
    ],
}, index=["Run ID", "Val Loss", "Val Accuracy", "Learning Rate"])

display(comparison)

# Cell 8: Training Curves Section (Markdown)
"""
## 3. Training Curves
"""

# Cell 9: Plot Training Curves
def plot_metric_history(run_ids: list, metric: str, ax=None):
    """Plot metric history for multiple runs."""
    if ax is None:
        fig, ax = plt.subplots()

    for run_id in run_ids:
        history = client.get_metric_history(run_id, metric)
        if history:
            steps = [h.step for h in history]
            values = [h.value for h in history]
            ax.plot(steps, values, label=run_id[:8], alpha=0.8)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric)
    ax.legend(loc="best")
    return ax

# Plot top 5 runs
top_run_ids = runs["run_id"].head(5).tolist()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_metric_history(top_run_ids, "train/loss", axes[0])
axes[0].set_title("Training Loss")

plot_metric_history(top_run_ids, "val/loss", axes[1])
axes[1].set_title("Validation Loss")

plt.tight_layout()
plt.show()

# Cell 10: Overfitting Analysis
fig, ax = plt.subplots(figsize=(10, 6))

best_id = best_run["run_id"]
train_hist = client.get_metric_history(best_id, "train/loss")
val_hist = client.get_metric_history(best_id, "val/loss")

if train_hist and val_hist:
    train_steps = [h.step for h in train_hist]
    train_values = [h.value for h in train_hist]
    val_steps = [h.step for h in val_hist]
    val_values = [h.value for h in val_hist]

    ax.plot(train_steps, train_values, label="Train Loss", linewidth=2)
    ax.plot(val_steps, val_values, label="Val Loss", linewidth=2)
    ax.fill_between(val_steps, train_values[:len(val_steps)], val_values,
                    alpha=0.3, label="Gap (overfitting indicator)")

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Train vs Validation Loss (Best Run)")
ax.legend()
plt.show()

# Cell 11: Hyperparameter Section (Markdown)
"""
## 4. Hyperparameter Analysis
"""

# Cell 12: LR vs Performance
runs["lr"] = runs["params.model.optimizer.lr"].astype(float)
runs["val_loss"] = runs["metrics.val/loss"]

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(runs["lr"], runs["val_loss"], alpha=0.6, s=100)
ax.set_xscale("log")
ax.set_xlabel("Learning Rate")
ax.set_ylabel("Validation Loss")
ax.set_title("Learning Rate vs Validation Loss")
plt.show()

# Cell 13: Parameter Correlation
# Extract numeric parameters
param_cols = [c for c in runs.columns if c.startswith("params.")]
metric_cols = ["metrics.val/loss", "metrics.val/accuracy"]

for col in param_cols:
    try:
        runs[col] = pd.to_numeric(runs[col], errors="coerce")
    except:
        pass

# Correlation matrix
numeric_cols = runs[param_cols + metric_cols].select_dtypes(include=["float64", "int64"])
if len(numeric_cols.columns) > 1:
    corr = numeric_cols.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0)
    plt.title("Parameter-Metric Correlation")
    plt.tight_layout()
    plt.show()

# Cell 14: Best Model Section (Markdown)
"""
## 5. Best Model Details
"""

# Cell 15: Best Run Details
best_id = best_run["run_id"]
run_details = mlflow.get_run(best_id)

print("=" * 50)
print("BEST RUN DETAILS")
print("=" * 50)
print(f"\nRun ID: {best_id}")
print(f"\nParameters:")
for k, v in sorted(run_details.data.params.items()):
    print(f"  {k}: {v}")

print(f"\nFinal Metrics:")
for k, v in sorted(run_details.data.metrics.items()):
    print(f"  {k}: {v:.4f}")

# Cell 16: Load and Test Best Model
from src.data import YourDataModule
from src.models import YourModule

# Load data
dm = YourDataModule(data_dir=str(root / "data"))
dm.setup()

# Load model from checkpoint
ckpt_path = run_details.data.params.get("ckpt_path", None)
if ckpt_path:
    model = YourModule.load_from_checkpoint(ckpt_path)
    model.eval()

    # Quick inference test
    batch = next(iter(dm.test_dataloader()))
    with torch.no_grad():
        preds = model(batch[0])
    print(f"\nModel loaded successfully!")
    print(f"Sample prediction shape: {preds.shape}")

# Cell 17: Conclusions (Markdown)
"""
## 6. Conclusions

### Key Findings
- Best validation loss: {best_loss}
- Optimal learning rate: {best_lr}
- Training converged at epoch: {best_epoch}

### Recommendations
1. [Based on analysis]
2. [Next experiments to try]
3. [Hyperparameters to tune further]

### Next Steps
- [ ] Try larger model
- [ ] Experiment with different optimizers
- [ ] Apply to production data
"""

# Cell 18: Export Report
report = f"""
# Experiment Report: {EXPERIMENT_NAME}

## Summary
- Total runs analyzed: {len(runs)}
- Best validation loss: {best_run['metrics.val/loss']:.4f}
- Best run ID: {best_run['run_id']}

## Best Configuration
- Learning rate: {best_run.get('params.model.optimizer.lr', 'N/A')}
- Hidden channels: {best_run.get('params.model.backbone.hidden_channels', 'N/A')}

## Recommendations
- [Add based on analysis]
"""

# Save report
report_path = root / "logs" / f"{EXPERIMENT_NAME}_report.md"
report_path.parent.mkdir(exist_ok=True)
report_path.write_text(report)
print(f"Report saved to: {report_path}")
```
