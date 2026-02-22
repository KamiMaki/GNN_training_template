"""Lazy-loading dataset and transform pipeline for PyG graph data.

``GraphFileDataset`` loads one ``.pt`` file per ``__getitem__`` call and applies:

1. **Feature removal** — drop specified columns from ``data.x`` and ``data.edge_attr``
2. **Target selection** — select specific columns from ``data.y`` for multi-target support
3. **Normalization** — z-score or min-max scaling using a pre-fitted sklearn scaler

This keeps memory usage constant regardless of total dataset size.

Example::

    dataset = GraphFileDataset(
        file_paths=[Path("data/graph_0.pt"), Path("data/graph_1.pt")],
        node_feature_mask=torch.tensor([True, True, False, True]),
        node_scaler=fitted_standard_scaler,
    )
    data = dataset[0]  # loads graph_0.pt, applies transforms, returns Data
"""

from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class GraphFileDataset(Dataset):
    """Dataset that lazily loads PyG Data objects from ``.pt`` files.

    Each ``__getitem__`` call:

    1. Loads one file from disk via ``torch.load``
    2. Removes feature columns specified by boolean masks
    3. Selects target columns from ``y``
    4. Applies normalization using pre-fitted sklearn scaler

    :param file_paths: List of ``.pt`` file paths.
    :param node_feature_mask: Boolean tensor — ``True`` for columns to KEEP in ``data.x``.
    :param edge_feature_mask: Boolean tensor — ``True`` for columns to KEEP in ``data.edge_attr``.
    :param target_columns: Integer indices of ``y`` columns to use. ``None`` = use all.
    :param node_scaler: Pre-fitted sklearn scaler (``StandardScaler`` / ``MinMaxScaler``)
        for node features. ``None`` = no normalization.
    :param edge_scaler: Pre-fitted sklearn scaler for edge features. ``None`` = skip.
    :param node_norm_indices: Boolean mask of which (post-removal) columns to normalize.
        ``None`` = normalize all columns.
    :param edge_norm_indices: Same for edge features.
    """

    def __init__(
        self,
        file_paths: List[Path],
        node_feature_mask: Optional[torch.Tensor] = None,
        edge_feature_mask: Optional[torch.Tensor] = None,
        target_columns: Optional[List[int]] = None,
        node_scaler=None,
        edge_scaler=None,
        node_norm_indices: Optional[torch.Tensor] = None,
        edge_norm_indices: Optional[torch.Tensor] = None,
    ) -> None:
        self.file_paths = file_paths
        self.node_feature_mask = node_feature_mask
        self.edge_feature_mask = edge_feature_mask
        self.target_columns = target_columns
        self.node_scaler = node_scaler
        self.edge_scaler = edge_scaler
        self.node_norm_indices = node_norm_indices
        self.edge_norm_indices = edge_norm_indices

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Data:
        data = torch.load(self.file_paths[idx], weights_only=False)
        data = self._apply_feature_removal(data)
        data = self._apply_target_selection(data)
        data = self._apply_normalization(data)
        return data

    def _apply_feature_removal(self, data: Data) -> Data:
        """Remove specified columns from node and edge features."""
        if self.node_feature_mask is not None and data.x is not None:
            data.x = data.x[:, self.node_feature_mask]
        if self.edge_feature_mask is not None and data.edge_attr is not None:
            data.edge_attr = data.edge_attr[:, self.edge_feature_mask]
        return data

    def _apply_target_selection(self, data: Data) -> Data:
        """Select specific target columns from y."""
        if self.target_columns is not None and data.y is not None:
            if data.y.dim() >= 2:
                data.y = data.y[:, self.target_columns]
                # Squeeze if single target for compatibility with existing heads
                if len(self.target_columns) == 1:
                    data.y = data.y.squeeze(-1)
            elif data.y.dim() == 1 and len(self.target_columns) == 1:
                # y is already 1D, no selection needed
                pass
        return data

    def _apply_normalization(self, data: Data) -> Data:
        """Apply normalization using pre-fitted sklearn scaler."""
        if self.node_scaler is not None and data.x is not None:
            x = data.x
            if self.node_norm_indices is not None:
                # Only normalize specified columns
                cols = self.node_norm_indices
                x_np = x[:, cols].numpy()
                x_scaled = self.node_scaler.transform(x_np)
                x = x.clone()
                x[:, cols] = torch.from_numpy(x_scaled).float()
            else:
                # Normalize all columns
                x_np = x.numpy()
                x_scaled = self.node_scaler.transform(x_np)
                x = torch.from_numpy(x_scaled).float()
            data.x = x

        if self.edge_scaler is not None and data.edge_attr is not None:
            ea = data.edge_attr
            if self.edge_norm_indices is not None:
                cols = self.edge_norm_indices
                ea_np = ea[:, cols].numpy()
                ea_scaled = self.edge_scaler.transform(ea_np)
                ea = ea.clone()
                ea[:, cols] = torch.from_numpy(ea_scaled).float()
            else:
                ea_np = ea.numpy()
                ea_scaled = self.edge_scaler.transform(ea_np)
                ea = torch.from_numpy(ea_scaled).float()
            data.edge_attr = ea

        return data
