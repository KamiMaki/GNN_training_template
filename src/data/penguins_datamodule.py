"""Penguins DataModule for tabular data classification/regression."""

from typing import Any, Dict, List, Optional, Tuple

import hydra
import pandas as pd
import torch
from lightning import LightningDataModule
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.data.validation.mixin import ValidatedDataModuleMixin
from src.data.validation.schemas import TabularSchema
from src.data.validation.validators import TabularValidator


class TabularDataset(Dataset):
    """Generic tabular dataset for PyTorch.

    Handles numerical and categorical features separately.
    """

    def __init__(
        self,
        numerical_data: torch.Tensor,
        categorical_data: Dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> None:
        """Initialize TabularDataset.

        :param numerical_data: Tensor of numerical features [N, num_numerical].
        :param categorical_data: Dict mapping column name to tensor of indices.
        :param targets: Target tensor.
        """
        self.numerical_data = numerical_data
        self.categorical_data = categorical_data
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        cat_data = {col: self.categorical_data[col][idx] for col in self.categorical_data}
        return self.numerical_data[idx], cat_data, self.targets[idx]


def tabular_collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """Collate function for TabularDataset.

    Returns:
        Tuple of (numerical_data, categorical_data_dict, targets)
    """
    numerical = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[2] for item in batch])

    # Collect categorical data
    cat_cols = batch[0][1].keys()
    categorical = {col: torch.stack([item[1][col] for item in batch]) for col in cat_cols}

    return numerical, categorical, targets


class PenguinsDataModule(ValidatedDataModuleMixin, LightningDataModule):
    """DataModule for Palmer Penguins dataset.

    The Palmer Penguins dataset contains measurements of penguins from three species
    (Adelie, Chinstrap, Gentoo) across three islands in Antarctica.

    Features:
    - Numerical: bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
    - Categorical: island, sex

    Supports both classification (predict species) and regression (predict body_mass_g).
    """

    def __init__(
        self,
        data_dir: str = "data/penguins",
        task: str = "classification",
        target_col: str = "species",
        batch_size: int = 32,
        train_val_test_split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        num_workers: int = 0,
        pin_memory: bool = False,
        seed: int = 42,
        validation: Optional[DictConfig] = None,
        train_sampler: Optional[Any] = None,
    ) -> None:
        """Initialize PenguinsDataModule.

        :param data_dir: Path to directory containing penguins.csv.
        :param task: Either "classification" or "regression".
        :param target_col: Target column name ("species" or "body_mass_g").
        :param batch_size: Batch size for dataloaders.
        :param train_val_test_split: Tuple of (train, val, test) proportions.
        :param num_workers: Number of dataloader workers.
        :param pin_memory: Whether to pin memory in dataloaders.
        :param seed: Random seed for reproducibility.
        :param validation: Validation configuration. Defaults to `None`.
        :param train_sampler: Custom sampler config for training DataLoader. Defaults to `None`.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        # Encoders and scalers (will be fit during setup)
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._target_encoder: Optional[LabelEncoder] = None
        self._scaler: Optional[StandardScaler] = None

        # Feature info
        self._numerical_cols: List[str] = []
        self._categorical_cols: List[str] = []
        self._categorical_dims: Dict[str, int] = {}
        self._num_classes: int = 1
        
        # Raw dataframe for validation
        self._raw_df: Optional[pd.DataFrame] = None

        # Configure validation if provided
        if validation is not None:
            self.configure_validation(validation)

    @property
    def num_features(self) -> int:
        """Total input dimension (numerical features only, embeddings handled by model)."""
        return len(self._numerical_cols)

    @property
    def num_numerical(self) -> int:
        """Number of numerical features."""
        return len(self._numerical_cols)

    @property
    def num_classes(self) -> int:
        """Number of output classes (1 for regression)."""
        return self._num_classes

    @property
    def categorical_dims(self) -> Dict[str, int]:
        """Mapping of categorical column to number of unique values."""
        return self._categorical_dims

    @property
    def categorical_cols(self) -> List[str]:
        """List of categorical column names."""
        return self._categorical_cols

    @property
    def numerical_cols(self) -> List[str]:
        """List of numerical column names."""
        return self._numerical_cols

    def prepare_data(self) -> None:
        """Check that data exists. Download if needed."""
        import os
        data_path = os.path.join(self.hparams.data_dir, "penguins.csv")
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"penguins.csv not found at {data_path}. "
                "Please run: python scripts/prepare_data.py"
            )

    def setup(self, stage: Optional[str] = None) -> None:
        """Load and preprocess data.

        :param stage: Either "fit", "validate", "test", or "predict".
        """
        if self.data_train is not None and self.data_val is not None:
            return

        import os

        # Load data
        df = pd.read_csv(os.path.join(self.hparams.data_dir, "penguins.csv"))

        # Store raw dataframe for validation before any processing
        self._raw_df = df.copy()

        # Drop rows with missing values
        df = df.dropna()

        # Define feature columns
        target_col = self.hparams.target_col
        if self.hparams.task == "regression" and target_col == "body_mass_g":
            self._numerical_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
        else:
            self._numerical_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

        self._categorical_cols = ["island", "sex"]

        # Encode categorical features
        for col in self._categorical_cols:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col])
            self._label_encoders[col] = le
            self._categorical_dims[col] = len(le.classes_)

        # Encode target for classification
        if self.hparams.task == "classification":
            self._target_encoder = LabelEncoder()
            df["target"] = self._target_encoder.fit_transform(df[target_col])
            self._num_classes = len(self._target_encoder.classes_)
        else:
            df["target"] = df[target_col].astype(float)
            self._num_classes = 1

        # Split data
        train_ratio, val_ratio, test_ratio = self.hparams.train_val_test_split
        train_val_df, test_df = train_test_split(
            df, test_size=test_ratio, random_state=self.hparams.seed,
            stratify=df["target"] if self.hparams.task == "classification" else None
        )
        val_size = val_ratio / (train_ratio + val_ratio)
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size, random_state=self.hparams.seed,
            stratify=train_val_df["target"] if self.hparams.task == "classification" else None
        )

        # Fit scaler on train data
        self._scaler = StandardScaler()
        self._scaler.fit(train_df[self._numerical_cols])

        # Create datasets
        self.data_train = self._create_dataset(train_df)
        self.data_val = self._create_dataset(val_df)
        self.data_test = self._create_dataset(test_df)

        # Run validation if enabled
        self.run_validation_if_enabled()

    def _get_validator(self) -> TabularValidator:
        """Get TabularValidator for Penguins data."""
        schema = TabularSchema(
            required_columns=self._numerical_cols + self._categorical_cols,
            max_missing_ratio=0.1,
            detect_outliers=True,
        )
        return TabularValidator(schema=schema)

    def _get_data_for_validation(self) -> pd.DataFrame:
        """Get the raw dataframe for validation."""
        return self._raw_df

    def _get_dataset_name(self) -> str:
        """Get dataset name."""
        return "penguins"

    def _create_dataset(self, df: pd.DataFrame) -> TabularDataset:
        """Create TabularDataset from DataFrame."""
        # Scale numerical features
        numerical = self._scaler.transform(df[self._numerical_cols])
        numerical_tensor = torch.tensor(numerical, dtype=torch.float32)

        # Encode categorical features
        categorical = {
            col: torch.tensor(df[f"{col}_encoded"].values, dtype=torch.long)
            for col in self._categorical_cols
        }

        # Targets
        if self.hparams.task == "classification":
            targets = torch.tensor(df["target"].values, dtype=torch.long)
        else:
            targets = torch.tensor(df["target"].values, dtype=torch.float32)

        return TabularDataset(numerical_tensor, categorical, targets)

    def train_dataloader(self) -> DataLoader:
        """Return train dataloader."""
        sampler = None
        shuffle = True
        if self.hparams.train_sampler is not None:
            sampler = hydra.utils.instantiate(self.hparams.train_sampler)
            shuffle = False  # sampler and shuffle are mutually exclusive

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            sampler=sampler,
            collate_fn=tabular_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=tabular_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        """Return test dataloader."""
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=tabular_collate_fn,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after fit, validate, test, or predict."""
        pass

    def state_dict(self) -> Dict[str, Any]:
        """Return state for checkpointing."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        pass


if __name__ == "__main__":
    dm = PenguinsDataModule(data_dir="data/penguins")
    dm.setup()
    print(f"num_features: {dm.num_features}")
    print(f"num_classes: {dm.num_classes}")
    print(f"categorical_dims: {dm.categorical_dims}")

    # Test dataloader
    batch = next(iter(dm.train_dataloader()))
    print(f"Batch numerical shape: {batch[0].shape}")
    print(f"Batch categorical: {batch[1]}")
    print(f"Batch targets shape: {batch[2].shape}")
