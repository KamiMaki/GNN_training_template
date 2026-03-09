---
name: visualize
description: Create data visualizations and analysis plots using matplotlib/seaborn with the project's standard dark grid theme. Use when user asks to plot training curves, compare experiments, visualize data distributions, create confusion matrices, plot feature importance, generate any chart or figure, draw graphs, or analyze data visually. Also triggers on requests like "plot this", "show me a chart", "visualize the results", "draw a graph", "make a figure", or any data plotting task. Handles DataFrame processing, iteration over groups, and multi-panel layouts automatically.
---

# Visualize

Create publication-quality visualizations with consistent styling.

## Standard Theme Setup

ALWAYS start every visualization script or cell with this setup:

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np

# Project standard theme
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})
```

This ensures all plots use the seaborn darkgrid theme with readable text at all sizes.

## Core Principles

1. **Always use darkgrid**: `sns.set_theme(style="darkgrid")` — no exceptions
2. **Readable text**: Title ≥ 14pt, labels ≥ 12pt, ticks ≥ 10pt
3. **Clear titles and labels**: Every axis must have a label, every figure must have a title
4. **Appropriate figure size**: Default 10x6, increase for many subplots
5. **Save and show**: Always `plt.tight_layout()` then `plt.savefig()` before `plt.show()`
6. **Color palette**: Use seaborn palettes (`"deep"`, `"muted"`, `"colorblind"`) for accessibility

## Visualization Recipes

### Training Curves

```python
def plot_training_curves(metrics_df, save_path="figures/training_curves.png"):
    """Plot loss and metric curves from training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(metrics_df["epoch"], metrics_df["train/loss"], label="Train", linewidth=2)
    axes[0].plot(metrics_df["epoch"], metrics_df["val/loss"], label="Validation", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    # Metric curves
    metric_cols = [c for c in metrics_df.columns if "accuracy" in c or "f1" in c]
    for col in metric_cols:
        label = col.replace("/", " — ")
        axes[1].plot(metrics_df["epoch"], metrics_df[col], label=label, linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric Value")
    axes[1].set_title("Metrics Over Training")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

### Confusion Matrix

```python
def plot_confusion_matrix(y_true, y_pred, class_names, save_path="figures/confusion_matrix.png"):
    """Plot confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, square=True, linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

### Distribution Comparison

```python
def plot_distributions(df, columns, hue=None, save_path="figures/distributions.png"):
    """Plot distribution of multiple columns, optionally colored by group."""
    n = len(columns)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, col in enumerate(columns):
        sns.histplot(data=df, x=col, hue=hue, kde=True, ax=axes[i], stat="density")
        axes[i].set_title(f"Distribution of {col}")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

### Experiment Comparison (Bar Chart)

```python
def plot_experiment_comparison(results, metric_name, save_path="figures/comparison.png"):
    """Compare metric across experiments. results: list of {name, value, std}."""
    fig, ax = plt.subplots(figsize=(max(8, len(results) * 1.5), 6))
    names = [r["name"] for r in results]
    values = [r["value"] for r in results]
    stds = [r.get("std", 0) for r in results]

    bars = ax.bar(names, values, yerr=stds, capsize=5, color=sns.color_palette("deep"))
    ax.set_ylabel(metric_name)
    ax.set_title(f"Experiment Comparison — {metric_name}")

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

### Correlation Heatmap

```python
def plot_correlation(df, columns=None, save_path="figures/correlation.png"):
    """Plot correlation heatmap for numeric columns."""
    if columns:
        df = df[columns]
    corr = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.8), max(6, len(corr) * 0.6)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

### Hyperparameter Impact (from Optuna)

```python
def plot_hparam_importance(study, save_path="figures/hparam_importance.png"):
    """Plot hyperparameter importance from Optuna study."""
    from optuna.importance import get_param_importances
    importances = get_param_importances(study)

    fig, ax = plt.subplots(figsize=(10, max(4, len(importances) * 0.5)))
    params = list(importances.keys())
    values = list(importances.values())
    ax.barh(params, values, color=sns.color_palette("deep"))
    ax.set_xlabel("Importance")
    ax.set_title("Hyperparameter Importance")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

## DataFrame Automation Patterns

When the user provides a DataFrame or CSV, use these patterns to automatically process and plot:

### Auto-detect column types and plot
```python
def auto_plot(df, target_col=None, save_dir="figures/"):
    """Automatically generate relevant plots from a DataFrame."""
    import os
    os.makedirs(save_dir, exist_ok=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Distributions of numeric columns
    if numeric_cols:
        plot_distributions(df, numeric_cols, hue=target_col,
                          save_path=f"{save_dir}/distributions.png")

    # Correlation heatmap
    if len(numeric_cols) > 1:
        plot_correlation(df, numeric_cols,
                        save_path=f"{save_dir}/correlation.png")

    # Categorical value counts
    for col in cat_cols:
        fig, ax = plt.subplots(figsize=(8, 5))
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, ax=ax)
        ax.set_title(f"Value Counts — {col}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/counts_{col}.png", bbox_inches="tight")
        plt.show()
```

### Loop over groups
```python
def plot_by_group(df, group_col, value_col, plot_type="box", save_path="figures/grouped.png"):
    """Plot a metric grouped by a categorical column."""
    fig, ax = plt.subplots(figsize=(max(8, df[group_col].nunique() * 1.2), 6))
    if plot_type == "box":
        sns.boxplot(data=df, x=group_col, y=value_col, ax=ax)
    elif plot_type == "violin":
        sns.violinplot(data=df, x=group_col, y=value_col, ax=ax)
    elif plot_type == "bar":
        sns.barplot(data=df, x=group_col, y=value_col, ax=ax, estimator=np.mean, ci=95)
    ax.set_title(f"{value_col} by {group_col}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

## Multi-Panel Layouts

For complex visualizations with multiple panels:

```python
def create_dashboard(data, save_path="figures/dashboard.png"):
    """Create a multi-panel analysis dashboard."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])      # Top-left
    ax2 = fig.add_subplot(gs[0, 1:])     # Top-right (wide)
    ax3 = fig.add_subplot(gs[1, 0])      # Bottom-left
    ax4 = fig.add_subplot(gs[1, 1])      # Bottom-center
    ax5 = fig.add_subplot(gs[1, 2])      # Bottom-right

    # Fill each panel with relevant plots...
    fig.suptitle("Experiment Dashboard", fontsize=16, fontweight="bold")
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
```

## Save Conventions

- Save all figures to `figures/` directory (create if needed)
- Use descriptive filenames: `training_curves_exp01.png`, `confusion_matrix_gcn.png`
- Always use `bbox_inches="tight"` in savefig
- Default format: PNG at 150 DPI for screen, 300 DPI for publication
- For publication: `plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300})`
