---
name: add-module
description: Add new model components (backbones, heads), LightningModules, or DataModules to the lightning-hydra-template project. Use when user asks to create a new neural network architecture, add a data loader, implement a new model component, or extend the project with custom modules. Ensures code follows project conventions, includes proper configs, exports, type hints, and basic tests.
---

# Add Module

Add properly structured PyTorch Lightning modules and components to this project.

## Workflow

1. **Clarify requirements**: Determine module type, task, and specifications
2. **Create implementation**: Write code following project patterns
3. **Create config**: Add Hydra YAML configuration
4. **Update exports**: Register in `__init__.py`
5. **Validate**: Run sanity checks and basic tests

## Module Types

### Model Components (src/models/components/)

**Backbone** - Feature extraction networks
```
src/models/components/backbones/
├── base_backbone.py      # Abstract base class
├── gcn_backbone.py       # Example: GCN implementation
└── your_backbone.py      # New backbone
```

**Head** - Task-specific prediction layers
```
src/models/components/heads/
├── base_head.py          # Abstract base class
├── node_classification_head.py
└── your_head.py          # New head
```

### LightningModule (src/models/)

Complete training module combining backbone + head + loss + metrics.

### DataModule (src/data/)

Data loading and preprocessing with train/val/test splits.

## Implementation Patterns

### Backbone Template

See [references/backbone_template.md](references/backbone_template.md) for complete template.

Key requirements:
- Inherit from `BaseGNNBackbone` or create new base class
- Implement `forward()` returning embeddings
- Store dimensions: `in_channels`, `hidden_channels`, `out_channels`
- Include dropout and normalization options

### Head Template

See [references/head_template.md](references/head_template.md) for complete template.

Key requirements:
- Inherit from `BaseHead`
- Implement `forward()`, `compute_loss()`, `compute_metrics()`
- Define `task_type` property
- Initialize appropriate loss function and metrics

### LightningModule Template

See [references/module_template.md](references/module_template.md) for complete template.

Key requirements:
- Use `self.save_hyperparameters(logger=False, ignore=["backbone", "head"])`
- Implement `training_step`, `validation_step`, `test_step`
- Implement `configure_optimizers` with optional scheduler
- Track metrics with `torchmetrics`

### DataModule Template

See [references/datamodule_template.md](references/datamodule_template.md) for complete template.

Key requirements:
- Implement `prepare_data()` for downloads (single process)
- Implement `setup(stage)` for loading (all processes)
- Implement `train_dataloader()`, `val_dataloader()`, `test_dataloader()`
- Expose `num_features`, `num_classes` as properties for config interpolation

## Config Patterns

### Model Config (configs/model/)

```yaml
_target_: src.models.your_module.YourModule

defaults:
  - backbone: your_backbone
  - head: your_head
  - _self_

optimizer:
  _target_: torch.optim.Adam
  _partial_: true
  lr: 0.001

scheduler: null
compile: false
```

### Backbone Config (configs/model/backbone/)

```yaml
_target_: src.models.components.backbones.your_backbone.YourBackbone
in_channels: ${data.num_features}
hidden_channels: 64
out_channels: 64
num_layers: 2
dropout: 0.5
```

### Head Config (configs/model/head/)

```yaml
_target_: src.models.components.heads.your_head.YourHead
in_channels: ${model.backbone.out_channels}
out_channels: ${data.num_classes}
```

### Data Config (configs/data/)

```yaml
_target_: src.data.your_datamodule.YourDataModule
data_dir: ${paths.data_dir}
batch_size: 32
num_workers: 0
pin_memory: false

# Dataset properties for model config interpolation
num_features: 128
num_classes: 10
```

## Export Registration

### Model Components

```python
# src/models/components/backbones/__init__.py
from src.models.components.backbones.your_backbone import YourBackbone

__all__ = [..., "YourBackbone"]
```

### Models

```python
# src/models/__init__.py
from src.models.your_module import YourModule

__all__ = [..., "YourModule"]
```

### Data

```python
# src/data/__init__.py
from src.data.your_datamodule import YourDataModule

__all__ = [..., "YourDataModule"]
```

## Validation Checklist

Before completing, verify:

1. **Code quality**
   - Type hints on all public methods
   - Docstrings with parameter descriptions
   - No unused imports

2. **Config compatibility**
   - YAML files use correct `_target_` paths
   - Interpolations resolve correctly (`${data.num_features}`)
   - Defaults compose properly

3. **Integration test**
   ```bash
   # Quick sanity check
   python src/train.py data=your_data model=your_model trainer.fast_dev_run=true

   # Overfitting test (should reduce loss)
   python src/train.py data=your_data model=your_model debug=overfit
   ```

4. **Exports work**
   ```python
   from src.models.components.backbones import YourBackbone
   from src.data import YourDataModule
   ```
