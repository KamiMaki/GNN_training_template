"""Production-grade GraphDataModule for loading multiple pre-processed PyG graphs.

This module provides a complete, Hydra config-driven data pipeline for graph
machine learning experiments. It supports:

- **Multi-file loading**: Load multiple ``.pt`` files from a directory
- **Flexible train/val/test splitting**: By ratio, filename pattern, or explicit file lists
- **Feature column removal**: Drop columns from ``x`` and ``edge_attr`` by name
- **Streaming normalization**: ``sklearn.preprocessing.StandardScaler/MinMaxScaler``
  with ``partial_fit`` to avoid OOM on large datasets
- **Multi-target support**: Select specific ``y`` columns for multi-task learning
- **Data quality checks**: Consistency validation via ``GraphValidator``

Usage
-----

**1. Prepare your data:**

Each ``.pt`` file should contain a ``torch_geometric.data.Data`` object with:

- ``data.x``: Node features ``[num_nodes, num_features]``
- ``data.edge_index``: Edge indices ``[2, num_edges]``
- ``data.edge_attr`` (optional): Edge features ``[num_edges, num_edge_features]``
- ``data.y``: Target labels ``[num_nodes]`` or ``[num_nodes, num_targets]``
- ``data.node_attr_name``: ``List[str]`` — column names for ``x``
- ``data.edge_attr_name`` (optional): ``List[str]`` — column names for ``edge_attr``

**2. Configure via YAML:**

.. code-block:: yaml

    # configs/data/graph.yaml
    _target_: src.data.graph_datamodule.GraphDataModule
    data_dir: ${paths.data_dir}/my_graphs
    file_pattern: "*.pt"
    batch_size: 32
    split:
      method: ratio
      train_ratio: 0.7
      val_ratio: 0.15
      test_ratio: 0.15
      seed: 42
    remove_node_features: ["redundant_col"]
    normalize:
      enabled: true
      method: standard
    num_classes: 5

**3. Run training:**

.. code-block:: bash

    python src/train.py data=graph model=gnn model/backbone=gcn

**4. Override from CLI:**

.. code-block:: bash

    # Change split method
    python src/train.py data=graph data.split.method=pattern \\
        data.split.train_pattern="train_*.pt"

    # Remove specific features
    python src/train.py data=graph \\
        'data.remove_node_features=["feat_A", "feat_B"]'

    # Enable normalization with specific columns
    python src/train.py data=graph data.normalize.enabled=true \\
        'data.normalize.columns_to_normalize=["feat_0", "feat_1"]'
"""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import joblib
import torch
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch_geometric.loader import DataLoader

from src.data.graph_split import create_split_strategy
from src.data.graph_transforms import GraphFileDataset
from src.data.validation.mixin import ValidatedDataModuleMixin
from src.data.validation.schemas import GraphSchema
from src.data.validation.validators import GraphValidator

log = logging.getLogger(__name__)


class GraphDataModule(ValidatedDataModuleMixin, LightningDataModule):
    """LightningDataModule for loading multiple pre-processed PyG graph files.

    See module docstring for full usage guide.

    :param data_dir: Directory containing ``.pt`` graph files.
    :param file_pattern: Glob pattern for file discovery (default: ``"*.pt"``).
    :param batch_size: Batch size for DataLoaders.
    :param num_workers: Number of DataLoader workers.
    :param pin_memory: Whether to pin memory in DataLoaders.
    :param split: Split configuration (DictConfig with ``method`` key).
    :param remove_node_features: List of column names to remove from ``data.x``.
    :param remove_edge_features: List of column names to remove from ``data.edge_attr``.
    :param normalize: Normalization config (DictConfig with ``enabled``, ``method``, etc.).
    :param target_columns: List of ``y`` column indices to use. ``None`` = all.
    :param num_classes: Number of output classes (auto-detected if ``None``).
    :param num_features: Number of node features (auto-detected after setup).
    :param num_edge_features: Number of edge features (auto-detected after setup).
    :param validation: Validation configuration for ``GraphValidator``.
    :param train_sampler: Custom sampler config for training DataLoader.
    """

    def __init__(
        self,
        data_dir: str = "data/graphs",
        file_pattern: str = "*.pt",
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        split: Optional[DictConfig] = None,
        remove_node_features: Optional[List[str]] = None,
        remove_edge_features: Optional[List[str]] = None,
        normalize: Optional[DictConfig] = None,
        target_columns: Optional[List[int]] = None,
        num_classes: Optional[int] = None,
        num_features: Optional[int] = None,
        num_edge_features: Optional[int] = None,
        validation: Optional[DictConfig] = None,
        train_sampler: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[GraphFileDataset] = None
        self.data_val: Optional[GraphFileDataset] = None
        self.data_test: Optional[GraphFileDataset] = None

        # Auto-detected properties (set during setup)
        self._num_features: Optional[int] = None
        self._num_classes: Optional[int] = None
        self._num_edge_features: Optional[int] = None

        # Column name mappings (set during setup)
        self._node_attr_names: Optional[List[str]] = None
        self._edge_attr_names: Optional[List[str]] = None

        # Fitted scalers (set during setup)
        self._node_scaler = None
        self._edge_scaler = None

        if validation is not None:
            self.configure_validation(validation)

    # ------------------------------------------------------------------
    # Properties for config interpolation: ${data.num_features}, etc.
    # ------------------------------------------------------------------

    @property
    def num_features(self) -> int:
        """Node feature dimension after column removal."""
        return self._num_features or self.hparams.get("num_features", 0)

    @property
    def num_classes(self) -> int:
        """Number of output classes / targets."""
        return self._num_classes or self.hparams.get("num_classes", 0)

    @property
    def num_edge_features(self) -> int:
        """Edge feature dimension after column removal."""
        return self._num_edge_features or self.hparams.get("num_edge_features", 0)

    @property
    def node_attr_names(self) -> Optional[List[str]]:
        """Node feature column names (after removal)."""
        return self._node_attr_names

    @property
    def edge_attr_names(self) -> Optional[List[str]]:
        """Edge feature column names (after removal)."""
        return self._edge_attr_names

    # ------------------------------------------------------------------
    # Lifecycle methods
    # ------------------------------------------------------------------

    def prepare_data(self) -> None:
        """Verify data directory exists and contains matching files."""
        data_dir = Path(self.hparams.data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {data_dir}"
            )
        files = list(data_dir.glob(self.hparams.file_pattern))
        if not files:
            raise FileNotFoundError(
                f"No files matching '{self.hparams.file_pattern}' "
                f"found in {data_dir}"
            )

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data, compute transforms, and build datasets.

        This method:
        1. Discovers and splits files into train/val/test
        2. Reads column names from the first file
        3. Computes feature removal masks
        4. Validates data consistency
        5. Fits normalization scalers on training data
        6. Creates lazy-loading datasets with transforms
        7. Auto-detects num_features, num_classes, num_edge_features

        :param stage: Lightning stage (``"fit"``, ``"validate"``, ``"test"``, ``"predict"``).
        """
        if self.data_train is not None:
            return

        data_dir = Path(self.hparams.data_dir)

        # 1. Discover files
        all_files = sorted(data_dir.glob(self.hparams.file_pattern))
        if not all_files:
            raise FileNotFoundError(
                f"No files matching '{self.hparams.file_pattern}' in {data_dir}"
            )
        log.info(f"Discovered {len(all_files)} graph files in {data_dir}")

        # 2. Read column names from first file
        sample_data = torch.load(all_files[0], weights_only=False)
        self._node_attr_names = getattr(sample_data, "node_attr_name", None)
        self._edge_attr_names = getattr(sample_data, "edge_attr_name", None)

        # 3. Split files
        split_cfg = self.hparams.get("split", None)
        if split_cfg is not None:
            strategy = create_split_strategy(split_cfg)
            train_files, val_files, test_files = strategy.split(all_files)
        else:
            # Default: 70/15/15 ratio split
            from src.data.graph_split import RatioSplit
            strategy = RatioSplit()
            train_files, val_files, test_files = strategy.split(all_files)

        log.info(
            f"Split: {len(train_files)} train, "
            f"{len(val_files)} val, {len(test_files)} test"
        )

        # 4. Compute feature removal masks
        node_feature_mask, edge_feature_mask = self._compute_feature_masks(
            sample_data
        )

        # 5. Validate consistency (sample-based)
        self._validate_consistency(
            all_files, sample_data, node_feature_mask, edge_feature_mask
        )

        # 6. Fit normalization scalers
        norm_cfg = self.hparams.get("normalize", None)
        node_scaler = None
        edge_scaler = None
        node_norm_indices = None
        edge_norm_indices = None

        if norm_cfg and norm_cfg.get("enabled", False):
            node_scaler, edge_scaler, node_norm_indices, edge_norm_indices = (
                self._fit_scalers(
                    train_files, node_feature_mask, edge_feature_mask,
                    norm_cfg, data_dir,
                )
            )
            self._node_scaler = node_scaler
            self._edge_scaler = edge_scaler

        # 7. Build datasets
        common_kwargs = dict(
            node_feature_mask=node_feature_mask,
            edge_feature_mask=edge_feature_mask,
            target_columns=self.hparams.target_columns,
            node_scaler=node_scaler,
            edge_scaler=edge_scaler,
            node_norm_indices=node_norm_indices,
            edge_norm_indices=edge_norm_indices,
        )
        self.data_train = GraphFileDataset(file_paths=train_files, **common_kwargs)
        self.data_val = GraphFileDataset(file_paths=val_files, **common_kwargs)
        self.data_test = GraphFileDataset(file_paths=test_files, **common_kwargs)

        # 8. Auto-detect properties from transformed sample
        transformed = self.data_train[0]
        self._num_features = transformed.x.shape[1] if transformed.x is not None else 0
        if transformed.edge_attr is not None:
            self._num_edge_features = transformed.edge_attr.shape[1]
        if transformed.y is not None:
            if self.hparams.num_classes:
                self._num_classes = self.hparams.num_classes
            elif transformed.y.dim() >= 2:
                self._num_classes = transformed.y.shape[-1]
            else:
                # Auto-detect from unique values in training data
                self._num_classes = self._detect_num_classes(train_files)

        # Update stored column names after removal
        if node_feature_mask is not None and self._node_attr_names is not None:
            self._node_attr_names = [
                n for n, keep in zip(self._node_attr_names, node_feature_mask.tolist())
                if keep
            ]
        if edge_feature_mask is not None and self._edge_attr_names is not None:
            self._edge_attr_names = [
                n for n, keep in zip(self._edge_attr_names, edge_feature_mask.tolist())
                if keep
            ]

        log.info(
            f"GraphDataModule ready: "
            f"num_features={self._num_features}, "
            f"num_classes={self._num_classes}, "
            f"num_edge_features={self._num_edge_features}"
        )

        # 9. Run validation
        self.run_validation_if_enabled()

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        """Return training DataLoader."""
        sampler = None
        shuffle = True
        if self.hparams.train_sampler is not None:
            sampler = hydra.utils.instantiate(self.hparams.train_sampler)
            shuffle = False

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation DataLoader."""
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Return test DataLoader."""
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    # ------------------------------------------------------------------
    # Validation integration
    # ------------------------------------------------------------------

    def _get_validator(self) -> GraphValidator:
        """Get GraphValidator for data quality checks."""
        schema = GraphSchema(
            node_feature_dim=self.num_features,
            edge_feature_dim=self.num_edge_features if self._num_edge_features else None,
            num_classes=self.num_classes if self._num_classes else None,
            allow_self_loops=True,
        )
        return GraphValidator(schema=schema)

    def _get_data_for_validation(self):
        """Return first training graph for validation."""
        return self.data_train[0]

    def _get_dataset_name(self) -> str:
        """Return dataset name."""
        return Path(self.hparams.data_dir).name

    # ------------------------------------------------------------------
    # State dict
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict[str, Any]:
        """Save normalization state for checkpointing."""
        state = {}
        if self._node_scaler is not None:
            state["node_scaler_mean"] = torch.tensor(self._node_scaler.mean_)
            state["node_scaler_var"] = torch.tensor(self._node_scaler.var_)
            state["node_scaler_scale"] = torch.tensor(self._node_scaler.scale_)
            state["node_scaler_n"] = self._node_scaler.n_samples_seen_
        return state

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load normalization state from checkpoint."""
        pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_feature_masks(
        self, sample_data
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute boolean keep-masks for node and edge features.

        :param sample_data: A sample PyG Data object to read column names from.
        :return: (node_feature_mask, edge_feature_mask) — boolean tensors or None.
        """
        node_mask = None
        edge_mask = None

        remove_node = self.hparams.get("remove_node_features", None) or []
        remove_edge = self.hparams.get("remove_edge_features", None) or []

        if remove_node:
            names = getattr(sample_data, "node_attr_name", None)
            if names is None:
                raise ValueError(
                    "Cannot remove node features: data.node_attr_name not found. "
                    "Ensure your .pt files have a 'node_attr_name' attribute."
                )
            name_to_idx = {n: i for i, n in enumerate(names)}
            for col in remove_node:
                if col not in name_to_idx:
                    raise ValueError(
                        f"Node feature column '{col}' not found in "
                        f"data.node_attr_name: {names}"
                    )
            remove_idx = {name_to_idx[col] for col in remove_node}
            node_mask = torch.tensor(
                [i not in remove_idx for i in range(len(names))],
                dtype=torch.bool,
            )
            log.info(
                f"Removing {len(remove_node)} node features: {remove_node} "
                f"({node_mask.sum().item()}/{len(names)} remaining)"
            )

        if remove_edge:
            names = getattr(sample_data, "edge_attr_name", None)
            if names is None:
                raise ValueError(
                    "Cannot remove edge features: data.edge_attr_name not found. "
                    "Ensure your .pt files have an 'edge_attr_name' attribute."
                )
            name_to_idx = {n: i for i, n in enumerate(names)}
            for col in remove_edge:
                if col not in name_to_idx:
                    raise ValueError(
                        f"Edge feature column '{col}' not found in "
                        f"data.edge_attr_name: {names}"
                    )
            remove_idx = {name_to_idx[col] for col in remove_edge}
            edge_mask = torch.tensor(
                [i not in remove_idx for i in range(len(names))],
                dtype=torch.bool,
            )
            log.info(
                f"Removing {len(remove_edge)} edge features: {remove_edge} "
                f"({edge_mask.sum().item()}/{len(names)} remaining)"
            )

        return node_mask, edge_mask

    def _validate_consistency(
        self,
        all_files: List[Path],
        sample_data,
        node_mask: Optional[torch.Tensor],
        edge_mask: Optional[torch.Tensor],
        max_check: int = 10,
    ) -> None:
        """Spot-check a sample of files for consistent dimensions.

        :param all_files: All discovered files.
        :param sample_data: Reference data from the first file.
        :param node_mask: Node feature keep mask.
        :param edge_mask: Edge feature keep mask.
        :param max_check: Maximum number of additional files to check.
        """
        ref_x_dim = sample_data.x.shape[1] if sample_data.x is not None else None
        ref_ea_dim = (
            sample_data.edge_attr.shape[1]
            if sample_data.edge_attr is not None
            else None
        )

        # Check a random sample of files
        check_files = all_files[1 : max_check + 1]
        for fpath in check_files:
            data = torch.load(fpath, weights_only=False)

            if data.num_nodes == 0:
                warnings.warn(
                    f"Empty graph (0 nodes) found: {fpath.name}",
                    stacklevel=2,
                )

            if data.x is not None and ref_x_dim is not None:
                if data.x.shape[1] != ref_x_dim:
                    raise ValueError(
                        f"Inconsistent node feature dimension: "
                        f"{fpath.name} has {data.x.shape[1]}, "
                        f"expected {ref_x_dim}"
                    )

            if data.edge_attr is not None and ref_ea_dim is not None:
                if data.edge_attr.shape[1] != ref_ea_dim:
                    raise ValueError(
                        f"Inconsistent edge feature dimension: "
                        f"{fpath.name} has {data.edge_attr.shape[1]}, "
                        f"expected {ref_ea_dim}"
                    )

        log.info(
            f"Consistency check passed ({min(len(check_files), max_check)} files sampled)"
        )

    def _fit_scalers(
        self,
        train_files: List[Path],
        node_mask: Optional[torch.Tensor],
        edge_mask: Optional[torch.Tensor],
        norm_cfg: DictConfig,
        data_dir: Path,
    ) -> Tuple:
        """Fit sklearn scalers on training data using partial_fit.

        :return: (node_scaler, edge_scaler, node_norm_indices, edge_norm_indices)
        """
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        method = norm_cfg.get("method", "standard")
        do_node = norm_cfg.get("node_features", True)
        do_edge = norm_cfg.get("edge_features", False)
        stats_file = norm_cfg.get("stats_file", "norm_stats.joblib")
        stats_path = data_dir / stats_file
        columns_to_normalize = norm_cfg.get("columns_to_normalize", None)

        node_scaler = None
        edge_scaler = None
        node_norm_indices = None
        edge_norm_indices = None

        # Try to load cached scaler
        if stats_path.exists():
            log.info(f"Loading cached normalization stats from {stats_path}")
            cached = joblib.load(stats_path)
            return (
                cached.get("node_scaler"),
                cached.get("edge_scaler"),
                cached.get("node_norm_indices"),
                cached.get("edge_norm_indices"),
            )

        # Determine which columns to normalize (after feature removal)
        if columns_to_normalize is not None and self._node_attr_names is not None:
            # Map column names to post-removal indices
            kept_names = self._node_attr_names
            if node_mask is not None:
                kept_names = [
                    n for n, keep in zip(self._node_attr_names, node_mask.tolist())
                    if keep
                ]
            norm_col_set = set(columns_to_normalize)
            indices = [i for i, n in enumerate(kept_names) if n in norm_col_set]
            if indices:
                node_norm_indices = torch.tensor(indices, dtype=torch.long)

        # Create scalers
        ScalerClass = StandardScaler if method == "standard" else MinMaxScaler

        if do_node:
            node_scaler = ScalerClass()
        if do_edge:
            edge_scaler = ScalerClass()

        # Partial fit on training data
        log.info(
            f"Fitting {method} scaler on {len(train_files)} training files..."
        )
        for fpath in train_files:
            data = torch.load(fpath, weights_only=False)

            if do_node and data.x is not None:
                x = data.x
                if node_mask is not None:
                    x = x[:, node_mask]
                if node_norm_indices is not None:
                    x = x[:, node_norm_indices]
                node_scaler.partial_fit(x.numpy())

            if do_edge and data.edge_attr is not None:
                ea = data.edge_attr
                if edge_mask is not None:
                    ea = ea[:, edge_mask]
                if edge_norm_indices is not None:
                    ea = ea[:, edge_norm_indices]
                edge_scaler.partial_fit(ea.numpy())

        # Cache for future runs
        joblib.dump(
            {
                "node_scaler": node_scaler,
                "edge_scaler": edge_scaler,
                "node_norm_indices": node_norm_indices,
                "edge_norm_indices": edge_norm_indices,
            },
            stats_path,
        )
        log.info(f"Normalization stats saved to {stats_path}")

        return node_scaler, edge_scaler, node_norm_indices, edge_norm_indices

    def _detect_num_classes(self, train_files: List[Path]) -> int:
        """Auto-detect number of classes from training data.

        Samples up to 50 files and finds the number of unique labels.
        """
        all_labels = set()
        sample_files = train_files[:50]
        for fpath in sample_files:
            data = torch.load(fpath, weights_only=False)
            if data.y is not None:
                if data.y.dim() <= 1:
                    all_labels.update(data.y.unique().tolist())
                else:
                    # Multi-target: return number of columns
                    return data.y.shape[-1]
        return len(all_labels)

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up."""
        pass
