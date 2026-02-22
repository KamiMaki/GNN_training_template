from typing import Any, Dict, Optional

import hydra
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch_geometric.datasets import Planetoid
from torch_geometric.loader import DataLoader

from src.data.validation.mixin import ValidatedDataModuleMixin
from src.data.validation.schemas import GraphSchema
from src.data.validation.validators import GraphValidator


class CoraDataModule(ValidatedDataModuleMixin, LightningDataModule):
    """`LightningDataModule` for the Cora citation network dataset.

    The Cora dataset consists of 2708 scientific publications classified into one of seven classes.
    Each publication is described by a 0/1-valued word vector indicating the absence/presence of
    the corresponding word from a dictionary of 1433 unique words.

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
        batch_size: int = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        num_features: int = 1433,
        num_classes: int = 7,
        validation: Optional[DictConfig] = None,
        train_sampler: Optional[Any] = None,
    ) -> None:
        """Initialize a `CoraDataModule`.

        :param data_dir: The data directory. Defaults to `"data/"`.
        :param batch_size: The batch size. For full-batch training on Cora, use 1. Defaults to `1`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        :param num_features: Number of node features (for config reference). Defaults to `1433`.
        :param num_classes: Number of classes (for config reference). Defaults to `7`.
        :param validation: Validation configuration. Defaults to `None`.
        :param train_sampler: Custom sampler config for training DataLoader. Defaults to `None`.
        """
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train = None
        self.data_val = None
        self.data_test = None
        self._num_features = None
        self._num_classes = None

        # Configure validation if provided
        if validation is not None:
            self.configure_validation(validation)

    @property
    def num_features(self) -> int:
        """Get the number of node features.

        :return: The number of node features (1433 for Cora).
        """
        return self._num_features or self.hparams.get("num_features", 1433)

    @property
    def num_classes(self) -> int:
        """Get the number of classes.

        :return: The number of classes (7 for Cora).
        """
        return self._num_classes or self.hparams.get("num_classes", 7)

    def prepare_data(self) -> None:
        """Download data if needed.

        Lightning ensures that `self.prepare_data()` is called only within a single process on CPU.
        """
        Planetoid(self.hparams.data_dir, name="Cora")

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.data_train is None:
            dataset = Planetoid(self.hparams.data_dir, name="Cora")
            self._num_features = dataset.num_features
            self._num_classes = dataset.num_classes

            # For Cora, we use the same graph for train/val/test
            # The split is determined by train_mask, val_mask, test_mask
            self.data_train = dataset
            self.data_val = dataset
            self.data_test = dataset

            # Run validation if enabled
            self.run_validation_if_enabled()

    def _get_validator(self) -> GraphValidator:
        """Get GraphValidator for Cora data."""
        schema = GraphSchema(
            node_feature_dim=self.num_features,
            num_classes=self.num_classes,
            allow_self_loops=False,
            require_connected=False,
        )
        return GraphValidator(schema=schema)

    def _get_data_for_validation(self):
        """Get the Cora graph data for validation."""
        return self.data_train[0]

    def _get_dataset_name(self) -> str:
        """Get dataset name."""
        return "cora"

    def train_dataloader(self) -> DataLoader:
        """Create and return the train dataloader.

        For node classification on Cora, we use full-batch training (batch_size=1).

        :return: The train dataloader.
        """
        sampler = None
        shuffle = False
        if self.hparams.train_sampler is not None:
            sampler = hydra.utils.instantiate(self.hparams.train_sampler)

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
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

        :param state_dict: The datamodule state.
        """
        pass


if __name__ == "__main__":
    _ = CoraDataModule()
