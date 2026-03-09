---
name: data-inspect
description: Explore, validate, and understand datasets before training. Use when user wants to inspect data quality, check for missing values, understand feature distributions, verify data splits, examine class imbalance, preview batch shapes, or validate a DataModule works correctly. Also triggers on "look at my data", "check the dataset", "data quality", "class distribution", "what does the data look like", "EDA", "exploratory data analysis", or any request about understanding data before using it in training.
---

# Data Inspect

Systematic data exploration and quality validation for ML pipelines.

## Workflow

1. **Load**: Instantiate the DataModule and call `setup()`
2. **Shape check**: Verify tensor dimensions, dtypes, and batch structure
3. **Statistics**: Compute summary statistics for all features
4. **Quality check**: Find missing values, outliers, duplicates, leakage
5. **Distribution analysis**: Visualize feature and target distributions
6. **Report**: Summarize findings and flag issues

## Quick Inspection Script

```python
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

sns.set_theme(style="darkgrid")

# Load DataModule from config
with initialize_config_dir(config_dir="configs", version_base="1.3"):
    cfg = compose(config_name="train", overrides=["data=your_data"])
    datamodule = instantiate(cfg.data)

datamodule.setup("fit")
train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
```

## Shape & Structure Check

```python
def inspect_batch(datamodule, split="train"):
    """Inspect the first batch from a DataModule."""
    datamodule.setup("fit" if split != "test" else "test")
    loader = getattr(datamodule, f"{split}_dataloader")()
    batch = next(iter(loader))

    print(f"=== {split.upper()} Batch ===")
    if isinstance(batch, (list, tuple)):
        for i, item in enumerate(batch):
            if isinstance(item, torch.Tensor):
                print(f"  [{i}] shape={item.shape}, dtype={item.dtype}, "
                      f"range=[{item.min():.4f}, {item.max():.4f}]")
    elif isinstance(batch, dict):
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                print(f"  '{key}': shape={val.shape}, dtype={val.dtype}, "
                      f"range=[{val.min():.4f}, {val.max():.4f}]")
    elif hasattr(batch, "x"):  # PyG Data object
        print(f"  x: shape={batch.x.shape}, dtype={batch.x.dtype}")
        print(f"  edge_index: shape={batch.edge_index.shape}")
        if hasattr(batch, "y"):
            print(f"  y: shape={batch.y.shape}, unique={batch.y.unique().tolist()}")
        if hasattr(batch, "batch"):
            print(f"  num_graphs: {batch.num_graphs}")

    # Dataset sizes
    print(f"\n=== Dataset Sizes ===")
    print(f"  Train: {len(datamodule.train_dataloader().dataset)}")
    print(f"  Val:   {len(datamodule.val_dataloader().dataset)}")
    if hasattr(datamodule, 'test_dataloader'):
        try:
            print(f"  Test:  {len(datamodule.test_dataloader().dataset)}")
        except:
            print(f"  Test:  not available")
```

## Data Quality Checks

```python
def check_data_quality(datamodule):
    """Run comprehensive data quality checks."""
    issues = []

    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()

    # Collect all data
    all_x, all_y = [], []
    for batch in train_loader:
        if isinstance(batch, (list, tuple)):
            x, y = batch[0], batch[1]
        elif isinstance(batch, dict):
            x, y = batch.get("x", batch.get("features")), batch.get("y", batch.get("target"))
        elif hasattr(batch, "x"):
            x, y = batch.x, batch.y
        else:
            break
        all_x.append(x.detach().cpu())
        all_y.append(y.detach().cpu())

    X = torch.cat(all_x, dim=0)
    Y = torch.cat(all_y, dim=0)

    # 1. NaN / Inf check
    if torch.isnan(X).any():
        nan_pct = torch.isnan(X).float().mean().item() * 100
        issues.append(f"WARNING: {nan_pct:.2f}% NaN values in features")
    if torch.isinf(X).any():
        issues.append("WARNING: Inf values in features")

    # 2. Constant features (zero variance)
    variances = X.float().var(dim=0)
    zero_var = (variances == 0).sum().item()
    if zero_var > 0:
        issues.append(f"INFO: {zero_var} constant features (zero variance)")

    # 3. Class imbalance (classification)
    if Y.dtype in (torch.long, torch.int):
        counts = torch.bincount(Y.long())
        ratios = counts.float() / counts.sum()
        min_ratio = ratios.min().item()
        max_ratio = ratios.max().item()
        if max_ratio / max(min_ratio, 1e-8) > 10:
            issues.append(f"WARNING: Severe class imbalance — min class {min_ratio:.1%}, max class {max_ratio:.1%}")
        elif max_ratio / max(min_ratio, 1e-8) > 3:
            issues.append(f"INFO: Moderate class imbalance — min class {min_ratio:.1%}, max class {max_ratio:.1%}")
        print(f"\nClass distribution:")
        for i, c in enumerate(counts):
            print(f"  Class {i}: {c.item()} ({ratios[i].item():.1%})")

    # 4. Feature scale check
    means = X.float().mean(dim=0)
    stds = X.float().std(dim=0)
    if stds.max() / max(stds[stds > 0].min().item(), 1e-8) > 100:
        issues.append("WARNING: Features have very different scales — consider normalization")

    # 5. Summary
    print(f"\n=== Data Quality Report ===")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1:]}")
    print(f"Feature range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"Feature mean: {X.float().mean():.4f}, std: {X.float().std():.4f}")

    if issues:
        print(f"\n=== Issues Found ({len(issues)}) ===")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\nNo issues found.")

    return issues
```

## Split Validation

```python
def validate_splits(datamodule):
    """Check for data leakage between splits."""
    datamodule.setup("fit")

    # For tabular/image data: check index overlap
    train_ds = datamodule.train_dataloader().dataset
    val_ds = datamodule.val_dataloader().dataset

    if hasattr(train_ds, 'indices'):
        train_idx = set(train_ds.indices)
        val_idx = set(val_ds.indices)
        overlap = train_idx & val_idx
        if overlap:
            print(f"CRITICAL: {len(overlap)} overlapping indices between train and val!")
        else:
            print("OK: No index overlap between train and val splits")

    # Size ratio check
    train_size = len(train_ds)
    val_size = len(val_ds)
    ratio = val_size / (train_size + val_size)
    print(f"Split ratio: train={1-ratio:.0%}, val={ratio:.0%}")
    if ratio < 0.05 or ratio > 0.5:
        print(f"WARNING: Unusual split ratio ({ratio:.0%} validation)")
```

## Visualization

```python
def visualize_data(datamodule, save_dir="figures/data_inspection/"):
    """Generate data exploration visualizations."""
    import os
    os.makedirs(save_dir, exist_ok=True)

    datamodule.setup("fit")
    # Collect data... (same as quality check)

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    if Y.dtype in (torch.long, torch.int):
        sns.countplot(x=Y.numpy(), ax=ax)
        ax.set_title("Target Class Distribution")
    else:
        sns.histplot(Y.numpy(), kde=True, ax=ax)
        ax.set_title("Target Distribution")
    ax.set_xlabel("Target")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/target_distribution.png", bbox_inches="tight")
    plt.show()

    # 2. Feature distributions (first 12)
    n_features = min(12, X.shape[1]) if X.dim() > 1 else 1
    if n_features > 1:
        fig, axes = plt.subplots(3, 4, figsize=(16, 10))
        for i, ax in enumerate(axes.flatten()):
            if i < n_features:
                sns.histplot(X[:, i].numpy(), kde=True, ax=ax)
                ax.set_title(f"Feature {i}")
            else:
                ax.set_visible(False)
        plt.suptitle("Feature Distributions (first 12)", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/feature_distributions.png", bbox_inches="tight")
        plt.show()
```

## Checklist

Before training, verify:
- [ ] Batch shapes match model expectations
- [ ] No NaN or Inf values
- [ ] Classes are reasonably balanced (or sampler is configured)
- [ ] Features are appropriately scaled
- [ ] No data leakage between splits
- [ ] Dataset sizes are sufficient
- [ ] Data types are correct (float32 for features, long for classification targets)
