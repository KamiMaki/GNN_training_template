---
name: migrate-code
description: Migrate existing code (notebooks, standalone scripts, research prototypes) into the lightning-hydra-template project framework. Use when user wants to convert a Jupyter notebook into proper modules, port an existing model into the backbone/head architecture, transfer a custom dataset loader into a DataModule, adapt external training code to work with this project's Hydra configs and Lightning structure. Also triggers when user says things like "I have this notebook", "port this code", "integrate this into the project", "convert to Lightning", or "make this work with Hydra".
---

# Migrate Code

Convert external code (notebooks, scripts, prototypes) into properly structured project components.

## Workflow

1. **Analyze source**: Read the source code and identify all components (data loading, preprocessing, model architecture, training loop, evaluation logic, hyperparameters)
2. **Map to project structure**: Determine which project modules each component maps to (DataModule, backbone, head, LitModule, configs)
3. **Extract and convert**: Create each component following project conventions
4. **Create configs**: Generate Hydra YAML configs with all hyperparameters externalized
5. **Wire up**: Ensure config interpolations, exports, and imports work correctly
6. **Validate**: Run sanity checks to confirm the migrated code produces equivalent results

## Step 1: Analyze Source Code

Read the source code thoroughly and extract:

### Data Pipeline
- Data loading method (files, API, torch datasets, pandas, etc.)
- Preprocessing / transforms / feature engineering
- Train/val/test split strategy
- Batch size, num_workers, sampling strategy
- Data shapes: input dimensions, number of classes/targets

### Model Architecture
- Layer structure (can it decompose into backbone + head?)
- Activation functions, normalization, dropout
- Input/output dimensions
- Any custom layers or operations

### Training Logic
- Optimizer and learning rate schedule
- Loss function(s) — single or multi-task
- Metrics being tracked
- Number of epochs, early stopping criteria
- Any custom training step logic (e.g., GAN alternating, contrastive learning)

### Hyperparameters
- All magic numbers that should become config parameters
- Any hardcoded paths, device settings, random seeds

## Step 2: Map to Project Structure

Use this mapping table:

| Source Component | Project Target | Config Location |
|---|---|---|
| Dataset loading + transforms | `src/data/your_datamodule.py` | `configs/data/your_data.yaml` |
| Feature extraction layers | `src/models/components/backbones/your_backbone.py` | `configs/model/backbone/your_backbone.yaml` |
| Task-specific output layers | `src/models/components/heads/your_head.py` | `configs/model/head/your_head.yaml` |
| Training loop + metrics | `src/models/your_module.py` | `configs/model/your_model.yaml` |
| Full experiment settings | — | `configs/experiment/your_exp.yaml` |

### When backbone/head split is appropriate
- Model has clear feature extraction → prediction structure
- You want to reuse the backbone with different heads (multi-task)
- You want to swap backbones while keeping the same head

### When standalone module is fine
- Simple end-to-end model (like MNISTLitModule)
- Architecture doesn't decompose naturally
- No plans for component reuse

## Step 3: Convert Components

### DataModule Conversion

Extract data loading logic into a LightningDataModule:

```python
class YourDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/",
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        # Add all data-related hyperparameters here
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

    @property
    def num_features(self) -> int:
        """Expose for config interpolation: ${data.num_features}"""
        return self._num_features

    @property
    def num_classes(self) -> int:
        """Expose for config interpolation: ${data.num_classes}"""
        return self._num_classes

    def prepare_data(self):
        """Download data (called on 1 GPU only)."""
        pass

    def setup(self, stage=None):
        """Load and split data (called on every GPU)."""
        pass

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,  # Cannot use shuffle=True with custom sampler
        )
```

Key conversions:
- `pd.read_csv()` / file loading → `prepare_data()` or `setup()`
- `train_test_split()` → `setup()` with stage-aware splitting
- Custom `Dataset` class → keep as internal class or separate file
- Hardcoded paths → `self.hparams.data_dir`
- Sampler and `shuffle=True` are mutually exclusive

### Backbone Conversion

If the model has a clear feature extraction portion:

```python
class YourBackbone(BaseGNNBackbone):  # or nn.Module for non-GNN
    def __init__(self, in_channels, hidden_channels, out_channels, **kwargs):
        super().__init__(in_channels, hidden_channels, out_channels)
        # Build layers here

    def forward(self, x, **kwargs) -> torch.Tensor:
        """Return embeddings of shape [batch, out_channels]."""
        pass
```

### Head Conversion

Task-specific layers:

```python
class YourHead(BaseHead):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        # Build prediction layers

    def forward(self, x, **kwargs):
        return self.layers(x)

    def compute_loss(self, pred, target):
        return self.loss_fn(pred, target)

    def compute_metrics(self, pred, target):
        return {"accuracy": self.accuracy(pred, target)}
```

### Multi-Head Conversion

If the source code has multiple outputs or losses:

```yaml
# configs/model/head/your_multi_head.yaml
_target_: src.models.components.heads.multi_head.MultiHead
in_channels: ${model.backbone.out_channels}
heads:
  classification:
    _target_: src.models.components.heads.tabular_classification_head.TabularClassificationHead
    in_channels: ${model.backbone.out_channels}
    out_channels: ${data.num_classes}
  regression:
    _target_: src.models.components.heads.tabular_regression_head.TabularRegressionHead
    in_channels: ${model.backbone.out_channels}
    out_channels: 1
```

### LightningModule Conversion

Convert the training loop:

```python
class YourModule(LightningModule):
    def __init__(self, backbone, head, optimizer, scheduler=None, compile=False):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["backbone", "head"])
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

    def training_step(self, batch, batch_idx):
        # Convert source training loop logic here
        pass

    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        return {"optimizer": optimizer}
```

Things to migrate from the training loop:
- `loss.backward()` → handled by Lightning
- `optimizer.step()` → handled by Lightning
- `model.eval()` / `torch.no_grad()` → handled by Lightning
- Metric logging → `self.log("train/loss", loss)`
- Gradient clipping → `trainer.gradient_clip_val` in config
- Mixed precision → `trainer.precision` in config

## Step 4: Create Configs

### Data Config
```yaml
_target_: src.data.your_datamodule.YourDataModule
data_dir: ${paths.data_dir}
batch_size: 32
num_workers: 0
pin_memory: false
num_features: <from source>
num_classes: <from source>
```

### Model Config
```yaml
_target_: src.models.your_module.YourModule
defaults:
  - backbone: your_backbone
  - head: your_head
  - _self_
optimizer:
  _target_: torch.optim.<from source>
  _partial_: true
  lr: <from source>
scheduler: null
compile: false
```

### Experiment Config
```yaml
# @package _global_
defaults:
  - override /data: your_data
  - override /model: your_model
  - override /callbacks: default
  - override /logger: mlflow
  - override /trainer: default
tags: ["migrated", "your_project"]
seed: 42
trainer:
  max_epochs: <from source>
```

## Step 5: Validate Migration

### Sanity check
```bash
python src/train.py experiment=your_exp trainer.fast_dev_run=true
```

### Overfitting test
```bash
python src/train.py experiment=your_exp debug=overfit
```

### Compare results
If possible, run both the original code and migrated code on the same data with the same seed and compare:
- Loss values after N steps
- Final metric values
- Output tensor shapes

## Common Migration Patterns

### Notebook with inline data processing
→ Extract to DataModule, move raw data to `data/` directory

### Keras/TF model
→ Rewrite layers in PyTorch, map `model.fit()` to Lightning training

### Raw PyTorch training loop
→ Remove manual backward/step/zero_grad, let Lightning handle it

### Sklearn preprocessing
→ Put in DataModule `setup()`, store fitted transformers as attributes

### Custom learning rate schedules
→ Use `torch.optim.lr_scheduler` or implement `LearningRateMonitor` callback

### Hardcoded hyperparameters throughout code
→ Collect all into config YAML, use `${...}` interpolation for dependencies
