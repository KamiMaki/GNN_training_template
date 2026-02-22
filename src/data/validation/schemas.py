"""Schema definitions for data validation."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch


@dataclass
class ColumnSpec:
    """Specification for a tabular column."""

    dtype: str  # int, float, str, category, datetime
    nullable: bool = True
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[List[Any]] = None
    unique: bool = False
    regex_pattern: Optional[str] = None


@dataclass
class TabularSchema:
    """Schema for tabular data validation."""

    columns: Dict[str, ColumnSpec] = field(default_factory=dict)
    required_columns: List[str] = field(default_factory=list)
    max_missing_ratio: float = 0.1
    detect_outliers: bool = True
    outlier_method: str = "iqr"  # iqr, zscore
    outlier_threshold: float = 1.5  # IQR multiplier or z-score threshold
    check_duplicates: bool = True
    min_rows: int = 1

    def add_column(
        self,
        name: str,
        dtype: str,
        nullable: bool = True,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        allowed_values: Optional[List[Any]] = None,
        unique: bool = False,
        required: bool = False,
    ) -> "TabularSchema":
        """Add a column specification."""
        self.columns[name] = ColumnSpec(
            dtype=dtype,
            nullable=nullable,
            min_value=min_value,
            max_value=max_value,
            allowed_values=allowed_values,
            unique=unique,
        )
        if required:
            self.required_columns.append(name)
        return self


@dataclass
class TensorSchema:
    """Schema for tensor data validation."""

    expected_shape: Optional[Tuple[Optional[int], ...]] = None  # None means any dimension
    dtype: Optional[torch.dtype] = None
    value_range: Optional[Tuple[float, float]] = None
    check_nan: bool = True
    check_inf: bool = True
    check_normalized: bool = False
    normalization_range: Tuple[float, float] = (0.0, 1.0)

    def with_shape(self, *dims: Optional[int]) -> "TensorSchema":
        """Set expected shape. Use None for dynamic dimensions."""
        self.expected_shape = dims
        return self

    def with_dtype(self, dtype: torch.dtype) -> "TensorSchema":
        """Set expected dtype."""
        self.dtype = dtype
        return self

    def with_range(self, min_val: float, max_val: float) -> "TensorSchema":
        """Set expected value range."""
        self.value_range = (min_val, max_val)
        return self


@dataclass
class GraphSchema:
    """Schema for PyTorch Geometric graph data validation."""

    min_nodes: int = 1
    max_nodes: Optional[int] = None
    min_edges: int = 0
    max_edges: Optional[int] = None
    node_feature_dim: Optional[int] = None
    edge_feature_dim: Optional[int] = None
    num_classes: Optional[int] = None
    allow_self_loops: bool = False
    require_connected: bool = False
    require_undirected: bool = False
    check_edge_index_bounds: bool = True
    allow_isolated_nodes: bool = True
    expected_node_attrs: List[str] = field(default_factory=list)
    expected_edge_attrs: List[str] = field(default_factory=list)

    def with_node_features(self, dim: int) -> "GraphSchema":
        """Set expected node feature dimension."""
        self.node_feature_dim = dim
        return self

    def with_edge_features(self, dim: int) -> "GraphSchema":
        """Set expected edge feature dimension."""
        self.edge_feature_dim = dim
        return self

    def with_classes(self, num_classes: int) -> "GraphSchema":
        """Set expected number of classes."""
        self.num_classes = num_classes
        return self

    def require_attrs(
        self,
        node_attrs: Optional[List[str]] = None,
        edge_attrs: Optional[List[str]] = None,
    ) -> "GraphSchema":
        """Set required node and edge attributes."""
        if node_attrs:
            self.expected_node_attrs = node_attrs
        if edge_attrs:
            self.expected_edge_attrs = edge_attrs
        return self
