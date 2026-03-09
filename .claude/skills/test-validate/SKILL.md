---
name: test-validate
description: Write and run tests for ML components including models, DataModules, configs, and training pipelines. Use when user wants to test a new module, verify code changes don't break anything, add unit tests, run the test suite, validate a component works correctly, or check for regressions. Also triggers on "write tests", "run tests", "test this module", "does it work", "validate the code", "pytest", "check for bugs", or any request about testing ML components.
---

# Test & Validate

Write and run tests for ML pipeline components.

## Test Categories

### 1. Config Tests (fastest — seconds)

Verify Hydra configs resolve correctly:

```python
import pytest
from hydra import compose, initialize_config_dir

@pytest.fixture
def cfg_train():
    with initialize_config_dir(config_dir="configs", version_base="1.3"):
        cfg = compose(config_name="train")
        return cfg

def test_train_config(cfg_train):
    """Config resolves without errors."""
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert cfg_train.trainer

def test_experiment_config():
    """Experiment config overrides correctly."""
    with initialize_config_dir(config_dir="configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=["experiment=your_exp"])
        assert cfg.data._target_ is not None
        assert cfg.model._target_ is not None
```

### 2. Component Tests (fast — seconds)

Test individual components in isolation:

```python
import torch
from src.models.components.backbones import YourBackbone
from src.models.components.heads import YourHead

def test_backbone_forward():
    """Backbone produces correct output shape."""
    backbone = YourBackbone(in_channels=16, hidden_channels=32, out_channels=64)
    x = torch.randn(8, 16)
    out = backbone(x)
    assert out.shape == (8, 64)

def test_backbone_gradients():
    """Backbone supports gradient computation."""
    backbone = YourBackbone(in_channels=16, hidden_channels=32, out_channels=64)
    x = torch.randn(8, 16, requires_grad=True)
    out = backbone(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None

def test_head_forward():
    """Head produces correct output shape."""
    head = YourHead(in_channels=64, out_channels=10)
    x = torch.randn(8, 64)
    out = head(x)
    assert out.shape == (8, 10)

def test_head_loss():
    """Head computes loss correctly."""
    head = YourHead(in_channels=64, out_channels=10)
    x = torch.randn(8, 64)
    y = torch.randint(0, 10, (8,))
    pred = head(x)
    loss = head.compute_loss(pred, y)
    assert loss.dim() == 0  # scalar
    assert not torch.isnan(loss)
```

### 3. DataModule Tests (moderate — seconds to minutes)

```python
from hydra.utils import instantiate

def test_datamodule_setup():
    """DataModule loads and splits data."""
    dm = instantiate(cfg.data)
    dm.prepare_data()
    dm.setup("fit")
    assert dm.train_dataloader() is not None
    assert dm.val_dataloader() is not None

def test_datamodule_batch_shape():
    """DataModule produces correct batch shapes."""
    dm = instantiate(cfg.data)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    # Check shape matches expectations
    assert batch[0].shape[0] == cfg.data.batch_size  # batch dim

def test_datamodule_properties():
    """DataModule exposes required properties for config interpolation."""
    dm = instantiate(cfg.data)
    dm.setup("fit")
    assert hasattr(dm, "num_features")
    assert hasattr(dm, "num_classes")
    assert isinstance(dm.num_features, int)
    assert isinstance(dm.num_classes, int)
```

### 4. Integration Tests (slow — minutes)

Test full training pipeline:

```python
def test_fast_dev_run():
    """Training pipeline runs without errors."""
    # Run 1 batch of train, val, test
    result = subprocess.run(
        ["python", "src/train.py",
         "experiment=your_exp",
         "trainer.fast_dev_run=true"],
        capture_output=True, text=True
    )
    assert result.returncode == 0, f"Training failed: {result.stderr}"

def test_overfitting():
    """Model can overfit a small batch (learning works)."""
    result = subprocess.run(
        ["python", "src/train.py",
         "experiment=your_exp",
         "debug=overfit",
         "trainer.max_epochs=20"],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    # Check that loss decreased (parse from output)
```

### 5. Instantiation Test

Verify all configs can create objects:

```python
def test_model_instantiation():
    """Model can be instantiated from config."""
    model = instantiate(cfg.model)
    assert model is not None

    # Check parameter count is reasonable
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0
    assert n_params < 1e9  # Less than 1B (sanity check)

def test_data_instantiation():
    """DataModule can be instantiated from config."""
    dm = instantiate(cfg.data)
    assert dm is not None
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_models.py

# Run with verbose output
pytest tests/ -v

# Run only fast tests (skip slow integration)
pytest tests/ -m "not slow"

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_models.py::test_backbone_forward
```

## Test File Structure

```
tests/
├── conftest.py           # Shared fixtures
├── test_configs.py       # Config resolution tests
├── test_components.py    # Backbone and head tests
├── test_datamodules.py   # DataModule tests
├── test_models.py        # LitModule tests
└── test_training.py      # Integration tests (marked @pytest.mark.slow)
```

## Conftest Fixtures

```python
# tests/conftest.py
import pytest
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from hydra import compose, initialize_config_dir

@pytest.fixture(scope="session")
def cfg_train():
    with initialize_config_dir(config_dir="configs", version_base="1.3"):
        cfg = compose(config_name="train")
        return cfg

@pytest.fixture
def sample_batch():
    """Create a generic sample batch for testing."""
    import torch
    return torch.randn(4, 16), torch.randint(0, 3, (4,))
```

## Quick Validation Commands

```bash
# Sanity check: config resolves
python src/train.py experiment=your_exp --cfg job

# Sanity check: 1 batch runs
python src/train.py experiment=your_exp trainer.fast_dev_run=true

# Overfitting test: model can learn
python src/train.py experiment=your_exp debug=overfit

# Limited run: basic metrics
python src/train.py experiment=your_exp trainer.max_epochs=3 debug=limit
```
