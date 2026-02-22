"""MNIST DataModule with support for local-only mode (no internet required)."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import hydra
import torch
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import transforms

from src.data.validation.mixin import ValidatedDataModuleMixin
from src.data.validation.schemas import TensorSchema
from src.data.validation.validators import TensorValidator


class MNISTDataModule(ValidatedDataModuleMixin, LightningDataModule):
    """`LightningDataModule` for the MNIST dataset.

    Supports two modes:
    1. Online mode: Downloads MNIST from torchvision (use_local=False)
    2. Local mode (default): Loads from pre-downloaded tensor files (for offline environments)

    To use local mode:
    1. First run: `python scripts/download_mnist.py` (with internet)
    2. Then use: `MNISTDataModule(use_local=True)` (without internet)

    A `LightningDataModule` implements 7 key methods:

    ```python
        def prepare_data(self):
        # Things to do on 1 GPU/TPU (not on every GPU/TPU in DDP).
        # Download data, pre-process, split, save to disk, etc...

        def setup(self, stage):
        # Things to do on every process in DDP.
        # Load data, set variables, etc...

        def train_dataloader(self):
        # return train dataloader

        def val_dataloader(self):
        # return validation dataloader

        def test_dataloader(self):
        # return test dataloader
    ```

    Read the docs:
        https://lightning.ai/docs/pytorch/latest/data/datamodule.html
    """

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: Tuple[int, int, int] = (55_000, 5_000, 10_000),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        use_local: bool = True,
        validation: Optional[DictConfig] = None,
        train_sampler: Optional[Any] = None,
    ) -> None:
        """Initialize a `MNISTDataModule`.

        :param data_dir: The data directory. Defaults to `"data/"`.
        :param train_val_test_split: The train, validation and test split. Defaults to `(55_000, 5_000, 10_000)`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        :param use_local: Use pre-downloaded local data (no internet required). Defaults to `True`.
        :param validation: Validation configuration. Defaults to `None`.
        :param train_sampler: Custom sampler config for training DataLoader. Defaults to `None`.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        # data transformations (for online mode)
        self.transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )

        # normalization values for local mode
        self.mean = 0.1307
        self.std = 0.3081

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

        # Configure validation if provided
        if validation is not None:
            self.configure_validation(validation)

    @property
    def num_classes(self) -> int:
        """Get the number of classes.

        :return: The number of MNIST classes (10).
        """
        return 10

    def prepare_data(self) -> None:
        """Download data if needed (only for online mode).

        Lightning ensures that `self.prepare_data()` is called only within a single
        process on CPU, so you can safely add your downloading logic within.
        """
        if self.hparams.use_local:
            # Check that local files exist
            local_dir = Path(self.hparams.data_dir) / "mnist_local"
            required_files = [
                "train_images.pt",
                "train_labels.pt",
                "test_images.pt",
                "test_labels.pt",
            ]
            for f in required_files:
                if not (local_dir / f).exists():
                    raise FileNotFoundError(
                        f"Local MNIST data not found at {local_dir / f}. "
                        "Please run: python scripts/download_mnist.py"
                    )
        else:
            # Download using torchvision
            MNIST(self.hparams.data_dir, train=True, download=True)
            MNIST(self.hparams.data_dir, train=False, download=True)

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        # load and split datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:
            if self.hparams.use_local:
                dataset = self._load_local_dataset()
            else:
                dataset = self._load_online_dataset()

            # Adjust split sizes if dataset is smaller (e.g., sample mode)
            total_size = len(dataset)
            requested_size = sum(self.hparams.train_val_test_split)

            if total_size < requested_size:
                # Proportionally adjust split
                ratio = total_size / requested_size
                split = tuple(max(1, int(s * ratio)) for s in self.hparams.train_val_test_split)
                # Adjust to match exact total
                diff = total_size - sum(split)
                split = (split[0] + diff, split[1], split[2])
            else:
                split = self.hparams.train_val_test_split

            self.data_train, self.data_val, self.data_test = random_split(
                dataset=dataset,
                lengths=split,
                generator=torch.Generator().manual_seed(42),
            )

            # Run validation if enabled
            self.run_validation_if_enabled()

    def _get_validator(self) -> TensorValidator:
        """Get TensorValidator for MNIST data."""
        schema = TensorSchema(
            expected_shape=(1, 28, 28),
            dtype=torch.float32,
            check_nan=True,
            check_inf=True,
        )
        return TensorValidator(schema=schema)

    def _get_data_for_validation(self) -> Dataset:
        """Get the training dataset for validation."""
        return self.data_train

    def _get_dataset_name(self) -> str:
        """Get dataset name."""
        return "mnist"

    def _load_local_dataset(self) -> Dataset:
        """Load dataset from local tensor files."""
        local_dir = Path(self.hparams.data_dir) / "mnist_local"

        train_images = torch.load(local_dir / "train_images.pt", weights_only=True)
        train_labels = torch.load(local_dir / "train_labels.pt", weights_only=True)
        test_images = torch.load(local_dir / "test_images.pt", weights_only=True)
        test_labels = torch.load(local_dir / "test_labels.pt", weights_only=True)

        # Normalize
        train_images = (train_images - self.mean) / self.std
        test_images = (test_images - self.mean) / self.std

        # Create TensorDatasets
        train_dataset = TensorDataset(train_images, train_labels)
        test_dataset = TensorDataset(test_images, test_labels)

        return ConcatDataset(datasets=[train_dataset, test_dataset])

    def _load_online_dataset(self) -> Dataset:
        """Load dataset using torchvision (requires internet)."""
        trainset = MNIST(self.hparams.data_dir, train=True, transform=self.transforms)
        testset = MNIST(self.hparams.data_dir, train=False, transform=self.transforms)
        return ConcatDataset(datasets=[trainset, testset])

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        sampler = None
        shuffle = True
        if self.hparams.train_sampler is not None:
            sampler = hydra.utils.instantiate(self.hparams.train_sampler)
            shuffle = False  # sampler and shuffle are mutually exclusive

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up.

        :param stage: The stage being torn down.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint.

        :return: A dictionary containing the datamodule state.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass


if __name__ == "__main__":
    dm = MNISTDataModule(use_local=False)
    dm.prepare_data()
    dm.setup()
    print(f"Train: {len(dm.data_train)}, Val: {len(dm.data_val)}, Test: {len(dm.data_test)}")
