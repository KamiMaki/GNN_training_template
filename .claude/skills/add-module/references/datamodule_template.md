# DataModule Template

Complete template for creating a new LightningDataModule.

## Python Implementation

```python
from typing import Any, Dict, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split


class YourDataModule(LightningDataModule):
    """LightningDataModule for Your Dataset.

    Description of your dataset and its properties.

    A `LightningDataModule` implements 7 key methods:

        def prepare_data(self):
            # Download data (single process, no self assignment)

        def setup(self, stage):
            # Load and split data (all processes)

        def train_dataloader(self):
            # Return train dataloader

        def val_dataloader(self):
            # Return validation dataloader

        def test_dataloader(self):
            # Return test dataloader

    Attributes:
        data_dir: Data directory path.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory for faster GPU transfer.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        train_val_test_split: tuple = (0.8, 0.1, 0.1),
        num_features: int = 128,  # For config interpolation
        num_classes: int = 10,    # For config interpolation
    ) -> None:
        """Initialize YourDataModule.

        :param data_dir: Data directory path.
        :param batch_size: Batch size.
        :param num_workers: Number of data loading workers.
        :param pin_memory: Pin memory for GPU transfer.
        :param train_val_test_split: Train/val/test split ratios.
        :param num_features: Number of features (for model config).
        :param num_classes: Number of classes (for model config).
        """
        super().__init__()

        # Save hyperparameters
        self.save_hyperparameters(logger=False)

        # Data splits (set in setup)
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        # Computed properties
        self._num_features: Optional[int] = None
        self._num_classes: Optional[int] = None

    @property
    def num_features(self) -> int:
        """Get number of features.

        :return: Number of features.
        """
        return self._num_features or self.hparams.num_features

    @property
    def num_classes(self) -> int:
        """Get number of classes.

        :return: Number of classes.
        """
        return self._num_classes or self.hparams.num_classes

    def prepare_data(self) -> None:
        """Download data if needed.

        Called only on 1 GPU/TPU in distributed settings.
        Do NOT assign state here (no self.x = ...).
        """
        # Example: Download dataset
        # YourDataset(self.hparams.data_dir, download=True)
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data and create splits.

        Called on every GPU/TPU in distributed settings.

        :param stage: Current stage ('fit', 'validate', 'test', 'predict').
        """
        if self.data_train is not None:
            return  # Already setup

        # Load full dataset
        # dataset = YourDataset(self.hparams.data_dir)

        # Example: Create a synthetic dataset for template
        from torch.utils.data import TensorDataset
        import torch

        n_samples = 1000
        X = torch.randn(n_samples, self.hparams.num_features)
        y = torch.randint(0, self.hparams.num_classes, (n_samples,))
        dataset = TensorDataset(X, y)

        # Update computed properties from actual data
        self._num_features = X.shape[1]
        self._num_classes = len(torch.unique(y))

        # Split dataset
        train_ratio, val_ratio, test_ratio = self.hparams.train_val_test_split
        n_train = int(len(dataset) * train_ratio)
        n_val = int(len(dataset) * val_ratio)
        n_test = len(dataset) - n_train - n_val

        self.data_train, self.data_val, self.data_test = random_split(
            dataset,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42),
        )

    def train_dataloader(self) -> DataLoader:
        """Create train dataloader.

        :return: Train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader.

        :return: Validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test dataloader.

        :return: Test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after fit, validate, test, or predict.

        :param stage: Current stage.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Return datamodule state for checkpointing.

        :return: State dictionary.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore datamodule state from checkpoint.

        :param state_dict: State dictionary.
        """
        pass


if __name__ == "__main__":
    # Quick test
    dm = YourDataModule(batch_size=32)
    dm.prepare_data()
    dm.setup()

    print(f"Train samples: {len(dm.data_train)}")
    print(f"Val samples: {len(dm.data_val)}")
    print(f"Test samples: {len(dm.data_test)}")
    print(f"Num features: {dm.num_features}")
    print(f"Num classes: {dm.num_classes}")

    batch = next(iter(dm.train_dataloader()))
    x, y = batch
    print(f"Batch X shape: {x.shape}")
    print(f"Batch y shape: {y.shape}")
    print("Test passed!")
```

## Config Template (configs/data/your_data.yaml)

```yaml
_target_: src.data.your_datamodule.YourDataModule
data_dir: ${paths.data_dir}
batch_size: 32
num_workers: 0
pin_memory: false
train_val_test_split: [0.8, 0.1, 0.1]

# Dataset properties for model config interpolation
num_features: 128
num_classes: 10
```

## Patterns for Different Data Types

### Image Data

```python
from torchvision import transforms
from torchvision.datasets import ImageFolder

def setup(self, stage):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = ImageFolder(self.hparams.data_dir, transform=transform)
    # Split...
```

### Graph Data (PyG)

```python
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import Planetoid

def setup(self, stage):
    dataset = Planetoid(self.hparams.data_dir, name="Cora")
    # For transductive: use same dataset with masks
    self.data_train = dataset
    self.data_val = dataset
    self.data_test = dataset

def train_dataloader(self):
    return DataLoader(self.data_train, batch_size=1, shuffle=False)
```

### CSV/Tabular Data

```python
import pandas as pd
from torch.utils.data import TensorDataset

def setup(self, stage):
    df = pd.read_csv(f"{self.hparams.data_dir}/data.csv")
    X = torch.tensor(df.drop("target", axis=1).values, dtype=torch.float32)
    y = torch.tensor(df["target"].values, dtype=torch.long)
    dataset = TensorDataset(X, y)
    # Split...
```

## Distributed Training Considerations

```python
@property
def batch_size_per_device(self) -> int:
    """Calculate per-device batch size for DDP."""
    world_size = 1
    if self.trainer is not None:
        world_size = self.trainer.world_size
    return self.hparams.batch_size // world_size
```
