"""Split strategies for partitioning graph data files into train/val/test sets.

Three strategies are supported, selected via the ``split.method`` config key:

- **ratio**: Random split by proportion (e.g., 0.7/0.15/0.15) with a seed for reproducibility.
- **pattern**: Filename glob patterns (e.g., ``train_*.pt``, ``val_*.pt``, ``test_*.pt``).
- **file_list**: Explicit lists of filenames for each split.

Example Hydra config::

    split:
      method: ratio
      train_ratio: 0.7
      val_ratio: 0.15
      test_ratio: 0.15
      seed: 42

    # or

    split:
      method: pattern
      train_pattern: "train_*.pt"
      val_pattern: "val_*.pt"
      test_pattern: "test_*.pt"

    # or

    split:
      method: file_list
      train_files: ["graph_001.pt", "graph_002.pt"]
      val_files: ["graph_003.pt"]
      test_files: ["graph_004.pt"]
"""

from abc import ABC, abstractmethod
from fnmatch import fnmatch
from pathlib import Path
from typing import List, Tuple

import torch
from omegaconf import DictConfig


class SplitStrategy(ABC):
    """Abstract base class for file-based split strategies."""

    @abstractmethod
    def split(
        self, file_paths: List[Path]
    ) -> Tuple[List[Path], List[Path], List[Path]]:
        """Partition file paths into (train, val, test) lists.

        :param file_paths: Sorted list of all discovered ``.pt`` file paths.
        :return: Tuple of (train_paths, val_paths, test_paths).
        """
        pass


class RatioSplit(SplitStrategy):
    """Random split by proportion with reproducible seed.

    Files are sorted alphabetically first so that the same seed always
    produces the same split regardless of OS file ordering.

    :param train_ratio: Proportion of files for training.
    :param val_ratio: Proportion of files for validation.
    :param test_ratio: Proportion of files for testing.
    :param seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> None:
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"(train={train_ratio}, val={val_ratio}, test={test_ratio})"
            )
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split(
        self, file_paths: List[Path]
    ) -> Tuple[List[Path], List[Path], List[Path]]:
        n = len(file_paths)
        if n < 3:
            raise ValueError(
                f"Need at least 3 files for ratio split, got {n}"
            )
        sorted_paths = sorted(file_paths)
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed))

        n_train = max(1, int(n * self.train_ratio))
        n_val = max(1, int(n * self.val_ratio))
        # Remaining goes to test
        n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = n - n_val - n_test

        train_idx = indices[:n_train].tolist()
        val_idx = indices[n_train : n_train + n_val].tolist()
        test_idx = indices[n_train + n_val :].tolist()

        train = [sorted_paths[i] for i in train_idx]
        val = [sorted_paths[i] for i in val_idx]
        test = [sorted_paths[i] for i in test_idx]
        return train, val, test


class PatternSplit(SplitStrategy):
    """Split by filename glob patterns.

    Each file is matched against the train, val, and test patterns using
    ``fnmatch``. Files that match no pattern raise a warning but are skipped.

    :param train_pattern: Glob pattern for training files (e.g., ``"train_*.pt"``).
    :param val_pattern: Glob pattern for validation files.
    :param test_pattern: Glob pattern for test files.
    """

    def __init__(
        self,
        train_pattern: str = "train_*.pt",
        val_pattern: str = "val_*.pt",
        test_pattern: str = "test_*.pt",
    ) -> None:
        self.train_pattern = train_pattern
        self.val_pattern = val_pattern
        self.test_pattern = test_pattern

    def split(
        self, file_paths: List[Path]
    ) -> Tuple[List[Path], List[Path], List[Path]]:
        train, val, test = [], [], []
        unmatched = []

        for p in file_paths:
            name = p.name
            if fnmatch(name, self.train_pattern):
                train.append(p)
            elif fnmatch(name, self.val_pattern):
                val.append(p)
            elif fnmatch(name, self.test_pattern):
                test.append(p)
            else:
                unmatched.append(name)

        if unmatched:
            import warnings

            warnings.warn(
                f"{len(unmatched)} files matched no pattern and were skipped: "
                f"{unmatched[:5]}{'...' if len(unmatched) > 5 else ''}",
                stacklevel=2,
            )

        if not train:
            raise ValueError(
                f"No files matched train pattern '{self.train_pattern}'"
            )
        if not val:
            raise ValueError(
                f"No files matched val pattern '{self.val_pattern}'"
            )
        if not test:
            raise ValueError(
                f"No files matched test pattern '{self.test_pattern}'"
            )

        return sorted(train), sorted(val), sorted(test)


class FileListSplit(SplitStrategy):
    """Split by explicit file lists.

    :param train_files: List of filenames (not full paths) for training.
    :param val_files: List of filenames for validation.
    :param test_files: List of filenames for testing.
    """

    def __init__(
        self,
        train_files: List[str],
        val_files: List[str],
        test_files: List[str],
    ) -> None:
        if not train_files or not val_files or not test_files:
            raise ValueError("All split file lists must be non-empty")
        self.train_files = set(train_files)
        self.val_files = set(val_files)
        self.test_files = set(test_files)

    def split(
        self, file_paths: List[Path]
    ) -> Tuple[List[Path], List[Path], List[Path]]:
        name_to_path = {p.name: p for p in file_paths}

        train, val, test = [], [], []
        for name in self.train_files:
            if name not in name_to_path:
                raise FileNotFoundError(f"Train file not found: {name}")
            train.append(name_to_path[name])
        for name in self.val_files:
            if name not in name_to_path:
                raise FileNotFoundError(f"Val file not found: {name}")
            val.append(name_to_path[name])
        for name in self.test_files:
            if name not in name_to_path:
                raise FileNotFoundError(f"Test file not found: {name}")
            test.append(name_to_path[name])

        return sorted(train), sorted(val), sorted(test)


def create_split_strategy(config: DictConfig) -> SplitStrategy:
    """Factory function: create the appropriate split strategy from Hydra config.

    :param config: The ``split`` sub-config with a ``method`` key.
    :return: A ``SplitStrategy`` instance.
    :raises ValueError: If ``method`` is not one of "ratio", "pattern", "file_list".

    Example::

        split_strategy = create_split_strategy(cfg.split)
        train, val, test = split_strategy.split(all_file_paths)
    """
    method = config.get("method", "ratio")

    if method == "ratio":
        return RatioSplit(
            train_ratio=config.get("train_ratio", 0.7),
            val_ratio=config.get("val_ratio", 0.15),
            test_ratio=config.get("test_ratio", 0.15),
            seed=config.get("seed", 42),
        )
    elif method == "pattern":
        return PatternSplit(
            train_pattern=config.get("train_pattern", "train_*.pt"),
            val_pattern=config.get("val_pattern", "val_*.pt"),
            test_pattern=config.get("test_pattern", "test_*.pt"),
        )
    elif method == "file_list":
        return FileListSplit(
            train_files=list(config.get("train_files", [])),
            val_files=list(config.get("val_files", [])),
            test_files=list(config.get("test_files", [])),
        )
    else:
        raise ValueError(
            f"Unknown split method: '{method}'. "
            "Choose from: 'ratio', 'pattern', 'file_list'"
        )
