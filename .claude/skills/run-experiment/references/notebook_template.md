# Notebook Experiment Template

Complete template for creating a Jupyter notebook experiment.

## Notebook Structure

```
notebooks/
├── XX_your_experiment_quickstart.ipynb  # Minimal version
└── XX_your_experiment_tutorial.ipynb    # Detailed version
```

## Quick Start Notebook Template

```python
# Cell 1: Title (Markdown)
"""
# Your Experiment Quick Start

Brief description of the experiment.

For detailed tutorial, see [XX_your_experiment_tutorial.ipynb](XX_your_experiment_tutorial.ipynb)
"""

# Cell 2: Environment Setup
import rootutils
root = rootutils.setup_root(search_from=".", indicator="pyproject.toml", pythonpath=True)

import torch
import lightning as L
from functools import partial

L.seed_everything(42)

# Cell 3: Load Data
from src.data import YourDataModule

dm = YourDataModule(data_dir=str(root / "data"))
dm.prepare_data()
dm.setup()

print(f"Train samples: {len(dm.data_train)}")
print(f"Features: {dm.num_features}")
print(f"Classes: {dm.num_classes}")

# Cell 4: Build Model
from src.models import YourModule
from src.models.components.backbones import YourBackbone
from src.models.components.heads import YourHead

backbone = YourBackbone(
    in_channels=dm.num_features,
    hidden_channels=64,
    out_channels=64,
)

head = YourHead(
    in_channels=64,
    out_channels=dm.num_classes,
)

model = YourModule(
    backbone=backbone,
    head=head,
    optimizer=partial(torch.optim.Adam, lr=0.001),
)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Cell 5: Train
from lightning.pytorch.callbacks import RichProgressBar, EarlyStopping

trainer = L.Trainer(
    max_epochs=100,
    accelerator="auto",
    callbacks=[
        RichProgressBar(),
        EarlyStopping(monitor="val/loss", patience=10, mode="min"),
    ],
)

trainer.fit(model=model, datamodule=dm)

# Cell 6: Test
trainer.test(model=model, datamodule=dm)
```

## Full Tutorial Notebook Template

```python
# Cell 1: Title (Markdown)
"""
# Your Experiment Tutorial

Detailed walkthrough of [experiment name].

## Contents
1. Environment Setup
2. Data Exploration
3. Model Architecture
4. Sanity Checks
5. Training
6. Evaluation
7. MLflow Logging
"""

# Cell 2: Environment Setup
import rootutils
root = rootutils.setup_root(search_from=".", indicator="pyproject.toml", pythonpath=True)

import torch
import lightning as L
import matplotlib.pyplot as plt
from functools import partial

# For reproducibility
SEED = 42
L.seed_everything(SEED)

print(f"PyTorch version: {torch.__version__}")
print(f"Lightning version: {L.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Cell 3: Data Loading (Markdown)
"""
## 1. Data Loading and Exploration
"""

# Cell 4: Load Data
from src.data import YourDataModule

dm = YourDataModule(
    data_dir=str(root / "data"),
    batch_size=32,
)
dm.prepare_data()
dm.setup()

print(f"Train samples: {len(dm.data_train)}")
print(f"Val samples: {len(dm.data_val)}")
print(f"Test samples: {len(dm.data_test)}")
print(f"Features: {dm.num_features}")
print(f"Classes: {dm.num_classes}")

# Cell 5: Explore Data
batch = next(iter(dm.train_dataloader()))
x, y = batch
print(f"Batch shape: {x.shape}")
print(f"Labels shape: {y.shape}")
print(f"Label distribution: {torch.bincount(y)}")

# Cell 6: Model Section (Markdown)
"""
## 2. Model Architecture
"""

# Cell 7: Build Model
from src.models import YourModule
from src.models.components.backbones import YourBackbone
from src.models.components.heads import YourHead

# Configuration
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.5
LR = 0.001

backbone = YourBackbone(
    in_channels=dm.num_features,
    hidden_channels=HIDDEN_DIM,
    out_channels=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
)

head = YourHead(
    in_channels=HIDDEN_DIM,
    out_channels=dm.num_classes,
)

model = YourModule(
    backbone=backbone,
    head=head,
    optimizer=partial(torch.optim.Adam, lr=LR),
)

# Print model summary
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Cell 8: Sanity Checks (Markdown)
"""
## 3. Sanity Checks

Before full training, verify:
1. Code runs without errors (fast_dev_run)
2. Model can overfit on small batch
"""

# Cell 9: Fast Dev Run
trainer_sanity = L.Trainer(
    fast_dev_run=True,
    accelerator="auto",
    enable_progress_bar=True,
)

print("Running sanity check...")
trainer_sanity.fit(model=model, datamodule=dm)
print("Sanity check passed!")

# Cell 10: Overfitting Test
# Reinitialize model for fresh start
model_overfit = YourModule(
    backbone=YourBackbone(
        in_channels=dm.num_features,
        hidden_channels=HIDDEN_DIM,
        out_channels=HIDDEN_DIM,
    ),
    head=YourHead(
        in_channels=HIDDEN_DIM,
        out_channels=dm.num_classes,
    ),
    optimizer=partial(torch.optim.Adam, lr=0.01),  # Higher LR for overfitting
)

trainer_overfit = L.Trainer(
    max_epochs=20,
    overfit_batches=1,  # Train on single batch
    accelerator="auto",
    enable_progress_bar=True,
)

print("Running overfitting test...")
trainer_overfit.fit(model=model_overfit, datamodule=dm)
print(f"Final training loss: {trainer_overfit.callback_metrics.get('train/loss', 'N/A')}")
print("If loss decreased significantly, model can learn!")

# Cell 11: Training Section (Markdown)
"""
## 4. Full Training

Now we'll train the model with:
- Early stopping
- Model checkpointing
- MLflow logging
"""

# Cell 12: Setup Callbacks and Logger
from lightning.pytorch.callbacks import (
    RichProgressBar,
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)
from lightning.pytorch.loggers import MLFlowLogger

# Callbacks
callbacks = [
    RichProgressBar(),
    EarlyStopping(
        monitor="val/loss",
        patience=20,
        mode="min",
    ),
    ModelCheckpoint(
        dirpath=str(root / "checkpoints" / "your_experiment"),
        filename="best-{epoch:02d}-{val_loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
    ),
    LearningRateMonitor(logging_interval="epoch"),
]

# MLflow Logger
mlflow_logger = MLFlowLogger(
    experiment_name="your_experiment",
    tracking_uri=str(root / "mlruns"),
    log_model=True,
)

# Cell 13: Initialize Fresh Model
model_train = YourModule(
    backbone=YourBackbone(
        in_channels=dm.num_features,
        hidden_channels=HIDDEN_DIM,
        out_channels=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ),
    head=YourHead(
        in_channels=HIDDEN_DIM,
        out_channels=dm.num_classes,
    ),
    optimizer=partial(torch.optim.Adam, lr=LR),
)

# Cell 14: Train
trainer = L.Trainer(
    max_epochs=100,
    accelerator="auto",
    callbacks=callbacks,
    logger=mlflow_logger,
    log_every_n_steps=1,
)

trainer.fit(model=model_train, datamodule=dm)

# Cell 15: Training Results
print(f"Best model path: {trainer.checkpoint_callback.best_model_path}")
print(f"Best val loss: {trainer.checkpoint_callback.best_model_score:.4f}")

# Cell 16: Evaluation (Markdown)
"""
## 5. Evaluation

Test the best model on held-out test set.
"""

# Cell 17: Test
test_results = trainer.test(
    model=model_train,
    datamodule=dm,
    ckpt_path="best",
)
print(test_results)

# Cell 18: MLflow (Markdown)
"""
## 6. View Results in MLflow

Run this command in terminal to start MLflow UI:

```bash
mlflow ui --backend-store-uri mlruns/
```

Then open http://localhost:5000 in browser.
"""

# Cell 19: Reproducibility Info
print("=" * 50)
print("REPRODUCIBILITY INFO")
print("=" * 50)
print(f"Seed: {SEED}")
print(f"Hidden dim: {HIDDEN_DIM}")
print(f"Num layers: {NUM_LAYERS}")
print(f"Dropout: {DROPOUT}")
print(f"Learning rate: {LR}")
print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
print("=" * 50)
```

## Best Practices

1. **Always set seed** at the beginning
2. **Run sanity checks** before full training
3. **Use MLflow** for experiment tracking
4. **Save checkpoints** with meaningful names
5. **Document hyperparameters** for reproducibility
6. **Visualize data** before training
7. **Monitor metrics** during training
