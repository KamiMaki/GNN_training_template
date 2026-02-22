"""Core validator classes for data validation."""

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import torch

from src.data.validation.results import (
    CheckResult,
    CheckStatus,
    DatasetMetadata,
    ValidationResult,
)
from src.data.validation.schemas import GraphSchema, TabularSchema, TensorSchema


def compute_checksum(data: Any) -> str:
    """Compute MD5 checksum for data."""
    hasher = hashlib.md5()

    if isinstance(data, torch.Tensor):
        hasher.update(data.cpu().numpy().tobytes())
    elif hasattr(data, "__iter__"):
        # For datasets, hash a sample
        try:
            sample = next(iter(data)) if hasattr(data, "__iter__") else data
            if isinstance(sample, (tuple, list)):
                for item in sample:
                    if isinstance(item, torch.Tensor):
                        hasher.update(item.cpu().numpy().tobytes())
            elif isinstance(sample, torch.Tensor):
                hasher.update(sample.cpu().numpy().tobytes())
        except StopIteration:
            hasher.update(b"empty")
    else:
        hasher.update(str(data).encode())

    return hasher.hexdigest()


class BaseValidator(ABC):
    """Abstract base class for data validators."""

    def __init__(self, schema: Optional[Any] = None, strict: bool = False):
        """Initialize validator.

        :param schema: Schema for validation rules.
        :param strict: If True, warnings become errors.
        """
        self.schema = schema
        self.strict = strict
        self._checks: List[CheckResult] = []

    @abstractmethod
    def validate(self, data: Any, name: str = "dataset") -> ValidationResult:
        """Validate data and return result.

        :param data: Data to validate.
        :param name: Name of the dataset.
        :return: ValidationResult object.
        """
        pass

    @abstractmethod
    def get_data_type(self) -> str:
        """Return the data type string."""
        pass

    def _add_check(
        self,
        name: str,
        passed: bool,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        warning: bool = False,
    ) -> None:
        """Add a check result."""
        if passed:
            status = CheckStatus.PASSED
        elif warning and not self.strict:
            status = CheckStatus.WARNING
        else:
            status = CheckStatus.FAILED

        self._checks.append(CheckResult(name=name, status=status, message=message, details=details))

    def _create_result(
        self,
        data: Any,
        name: str,
        source_path: str = "",
        num_samples: int = 0,
    ) -> ValidationResult:
        """Create validation result from collected checks."""
        has_errors = any(c.status == CheckStatus.FAILED for c in self._checks)

        metadata = DatasetMetadata(
            name=name,
            version=datetime.now().strftime("%Y%m%d_%H%M%S"),
            data_type=self.get_data_type(),
            num_samples=num_samples,
            source_path=source_path,
            checksum=compute_checksum(data),
        )

        result = ValidationResult(
            is_valid=not has_errors,
            checks=self._checks.copy(),
            metadata=metadata,
        )

        # Clear checks for next validation
        self._checks = []
        return result


class TabularValidator(BaseValidator):
    """Validator for tabular data (pandas DataFrames)."""

    def __init__(
        self,
        schema: Optional[TabularSchema] = None,
        strict: bool = False,
    ):
        """Initialize TabularValidator."""
        super().__init__(schema or TabularSchema(), strict)
        self.schema: TabularSchema = self.schema

    def get_data_type(self) -> str:
        """Return data type string."""
        return "tabular"

    def validate(self, data: Any, name: str = "dataset") -> ValidationResult:
        """Validate a pandas DataFrame.

        :param data: pandas DataFrame to validate.
        :param name: Name of the dataset.
        :return: ValidationResult object.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for TabularValidator")

        if not isinstance(data, pd.DataFrame):
            self._add_check("type_check", False, f"Expected DataFrame, got {type(data).__name__}")
            return self._create_result(data, name)

        # Check minimum rows
        self._check_min_rows(data)

        # Check required columns
        self._check_required_columns(data)

        # Check for missing values
        self._check_missing_values(data)

        # Check for duplicates
        self._check_duplicates(data)

        # Check data types
        self._check_dtypes(data)

        # Check value ranges
        self._check_value_ranges(data)

        # Check for outliers
        if self.schema.detect_outliers:
            self._check_outliers(data)

        return self._create_result(
            data,
            name,
            source_path="DataFrame",
            num_samples=len(data),
        )

    def _check_min_rows(self, data) -> None:
        """Check minimum number of rows."""
        passed = len(data) >= self.schema.min_rows
        self._add_check(
            "minimum_rows",
            passed,
            f"Dataset has {len(data)} rows (minimum: {self.schema.min_rows})",
            {"actual_rows": len(data), "min_rows": self.schema.min_rows},
        )

    def _check_required_columns(self, data) -> None:
        """Check required columns exist."""
        missing = [col for col in self.schema.required_columns if col not in data.columns]
        self._add_check(
            "required_columns",
            len(missing) == 0,
            f"Missing required columns: {missing}" if missing else "All required columns present",
            {"missing_columns": missing},
        )

    def _check_missing_values(self, data) -> None:
        """Check missing value ratio."""
        import pandas as pd

        missing_ratio = data.isnull().sum().sum() / (len(data) * len(data.columns))
        passed = missing_ratio <= self.schema.max_missing_ratio

        # Per-column missing stats
        col_missing = data.isnull().sum()
        cols_with_missing = col_missing[col_missing > 0].to_dict()

        self._add_check(
            "missing_values",
            passed,
            f"Missing value ratio: {missing_ratio:.2%} (max: {self.schema.max_missing_ratio:.2%})",
            {"missing_ratio": missing_ratio, "columns_with_missing": cols_with_missing},
            warning=not passed,
        )

    def _check_duplicates(self, data) -> None:
        """Check for duplicate rows."""
        if not self.schema.check_duplicates:
            return

        num_duplicates = data.duplicated().sum()
        passed = num_duplicates == 0

        self._add_check(
            "duplicates",
            passed,
            f"Found {num_duplicates} duplicate rows" if num_duplicates else "No duplicate rows",
            {"num_duplicates": int(num_duplicates)},
            warning=not passed,
        )

    def _check_dtypes(self, data) -> None:
        """Check column data types."""
        if not self.schema.columns:
            return

        dtype_issues = []
        for col, spec in self.schema.columns.items():
            if col not in data.columns:
                continue

            actual_dtype = str(data[col].dtype)
            expected = spec.dtype

            # Simple dtype mapping
            dtype_map = {
                "int": ["int64", "int32", "int16", "int8", "Int64", "Int32"],
                "float": ["float64", "float32", "float16"],
                "str": ["object", "string"],
                "category": ["category"],
                "datetime": ["datetime64[ns]", "datetime64"],
            }

            if expected in dtype_map:
                if actual_dtype not in dtype_map[expected]:
                    dtype_issues.append(f"{col}: expected {expected}, got {actual_dtype}")

        passed = len(dtype_issues) == 0
        self._add_check(
            "data_types",
            passed,
            "All columns have expected types" if passed else f"Type issues: {dtype_issues}",
            {"issues": dtype_issues},
        )

    def _check_value_ranges(self, data) -> None:
        """Check numeric value ranges."""
        if not self.schema.columns:
            return

        range_issues = []
        for col, spec in self.schema.columns.items():
            if col not in data.columns:
                continue

            if spec.min_value is not None:
                actual_min = data[col].min()
                if actual_min < spec.min_value:
                    range_issues.append(f"{col}: min {actual_min} < {spec.min_value}")

            if spec.max_value is not None:
                actual_max = data[col].max()
                if actual_max > spec.max_value:
                    range_issues.append(f"{col}: max {actual_max} > {spec.max_value}")

        passed = len(range_issues) == 0
        self._add_check(
            "value_ranges",
            passed,
            "All values within expected ranges" if passed else f"Range issues: {range_issues}",
            {"issues": range_issues},
        )

    def _check_outliers(self, data) -> None:
        """Check for outliers in numeric columns."""
        import numpy as np

        numeric_cols = data.select_dtypes(include=[np.number]).columns
        outlier_cols = {}

        for col in numeric_cols:
            values = data[col].dropna()
            if len(values) == 0:
                continue

            if self.schema.outlier_method == "iqr":
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.schema.outlier_threshold * iqr
                upper = q3 + self.schema.outlier_threshold * iqr
                outliers = ((values < lower) | (values > upper)).sum()
            else:  # zscore
                mean = values.mean()
                std = values.std()
                if std > 0:
                    z_scores = np.abs((values - mean) / std)
                    outliers = (z_scores > self.schema.outlier_threshold).sum()
                else:
                    outliers = 0

            if outliers > 0:
                outlier_cols[col] = int(outliers)

        passed = len(outlier_cols) == 0
        self._add_check(
            "outliers",
            passed,
            f"Found outliers in columns: {list(outlier_cols.keys())}"
            if outlier_cols
            else "No significant outliers detected",
            {"columns_with_outliers": outlier_cols},
            warning=not passed,
        )


class TensorValidator(BaseValidator):
    """Validator for PyTorch Tensors."""

    def __init__(
        self,
        schema: Optional[TensorSchema] = None,
        strict: bool = False,
    ):
        """Initialize TensorValidator."""
        super().__init__(schema or TensorSchema(), strict)
        self.schema: TensorSchema = self.schema

    def get_data_type(self) -> str:
        """Return data type string."""
        return "tensor"

    def validate(self, data: Any, name: str = "dataset") -> ValidationResult:
        """Validate a PyTorch Tensor or Dataset.

        :param data: Tensor or Dataset to validate.
        :param name: Name of the dataset.
        :return: ValidationResult object.
        """
        # Handle different input types
        if isinstance(data, torch.Tensor):
            tensor = data
            num_samples = len(tensor) if tensor.dim() > 0 else 1
        elif hasattr(data, "__len__") and hasattr(data, "__getitem__"):
            # Dataset-like object
            num_samples = len(data)
            # Get first sample to check tensor properties
            sample = data[0]
            if isinstance(sample, tuple):
                tensor = sample[0]  # Assume first element is the main tensor
            elif isinstance(sample, torch.Tensor):
                tensor = sample
            else:
                tensor = None
        else:
            self._add_check(
                "type_check", False, f"Expected Tensor or Dataset, got {type(data).__name__}"
            )
            return self._create_result(data, name)

        if tensor is not None:
            # Check dtype
            self._check_dtype(tensor)

            # Check shape
            self._check_shape(tensor)

            # Check NaN values
            if self.schema.check_nan:
                self._check_nan(tensor)

            # Check Inf values
            if self.schema.check_inf:
                self._check_inf(tensor)

            # Check value range
            if self.schema.value_range:
                self._check_value_range(tensor)

            # Check normalization
            if self.schema.check_normalized:
                self._check_normalized(tensor)

        return self._create_result(
            data,
            name,
            source_path="Tensor",
            num_samples=num_samples,
        )

    def _check_dtype(self, tensor: torch.Tensor) -> None:
        """Check tensor dtype."""
        if self.schema.dtype is None:
            self._add_check(
                "dtype", True, f"Tensor dtype: {tensor.dtype}", {"dtype": str(tensor.dtype)}
            )
            return

        passed = tensor.dtype == self.schema.dtype
        self._add_check(
            "dtype",
            passed,
            f"Expected dtype {self.schema.dtype}, got {tensor.dtype}",
            {"expected": str(self.schema.dtype), "actual": str(tensor.dtype)},
        )

    def _check_shape(self, tensor: torch.Tensor) -> None:
        """Check tensor shape."""
        if self.schema.expected_shape is None:
            self._add_check(
                "shape", True, f"Tensor shape: {tuple(tensor.shape)}", {"shape": list(tensor.shape)}
            )
            return

        actual_shape = tensor.shape
        expected_shape = self.schema.expected_shape

        if len(actual_shape) != len(expected_shape):
            self._add_check(
                "shape",
                False,
                f"Shape dimension mismatch: expected {len(expected_shape)}D, got {len(actual_shape)}D",
                {"expected_dims": len(expected_shape), "actual_dims": len(actual_shape)},
            )
            return

        mismatches = []
        for i, (actual, expected) in enumerate(zip(actual_shape, expected_shape)):
            if expected is not None and actual != expected:
                mismatches.append(f"dim {i}: expected {expected}, got {actual}")

        passed = len(mismatches) == 0
        self._add_check(
            "shape",
            passed,
            f"Shape matches expected" if passed else f"Shape mismatches: {mismatches}",
            {"expected": list(expected_shape), "actual": list(actual_shape)},
        )

    def _check_nan(self, tensor: torch.Tensor) -> None:
        """Check for NaN values."""
        if tensor.dtype in [torch.long, torch.int, torch.int32, torch.int16, torch.int8]:
            self._add_check("nan_values", True, "Integer tensor, NaN check skipped")
            return

        nan_count = torch.isnan(tensor).sum().item()
        total = tensor.numel()
        nan_ratio = nan_count / total if total > 0 else 0

        passed = nan_count == 0
        self._add_check(
            "nan_values",
            passed,
            f"No NaN values found" if passed else f"Found {nan_count} NaN values ({nan_ratio:.2%})",
            {"nan_count": nan_count, "nan_ratio": nan_ratio},
        )

    def _check_inf(self, tensor: torch.Tensor) -> None:
        """Check for Inf values."""
        if tensor.dtype in [torch.long, torch.int, torch.int32, torch.int16, torch.int8]:
            self._add_check("inf_values", True, "Integer tensor, Inf check skipped")
            return

        inf_count = torch.isinf(tensor).sum().item()
        total = tensor.numel()
        inf_ratio = inf_count / total if total > 0 else 0

        passed = inf_count == 0
        self._add_check(
            "inf_values",
            passed,
            f"No Inf values found" if passed else f"Found {inf_count} Inf values ({inf_ratio:.2%})",
            {"inf_count": inf_count, "inf_ratio": inf_ratio},
        )

    def _check_value_range(self, tensor: torch.Tensor) -> None:
        """Check value range."""
        min_val, max_val = self.schema.value_range
        actual_min = tensor.min().item()
        actual_max = tensor.max().item()

        passed = actual_min >= min_val and actual_max <= max_val
        self._add_check(
            "value_range",
            passed,
            f"Values in range [{actual_min:.4f}, {actual_max:.4f}]"
            + (f" (expected [{min_val}, {max_val}])" if not passed else ""),
            {
                "expected_min": min_val,
                "expected_max": max_val,
                "actual_min": actual_min,
                "actual_max": actual_max,
            },
        )

    def _check_normalized(self, tensor: torch.Tensor) -> None:
        """Check if tensor is normalized."""
        min_range, max_range = self.schema.normalization_range
        actual_min = tensor.min().item()
        actual_max = tensor.max().item()

        # Allow some tolerance
        tolerance = 0.1
        passed = actual_min >= (min_range - tolerance) and actual_max <= (max_range + tolerance)

        self._add_check(
            "normalization",
            passed,
            f"Tensor appears normalized to [{actual_min:.4f}, {actual_max:.4f}]"
            if passed
            else f"Tensor may not be normalized: [{actual_min:.4f}, {actual_max:.4f}]",
            {"actual_min": actual_min, "actual_max": actual_max},
            warning=not passed,
        )


class GraphValidator(BaseValidator):
    """Validator for PyTorch Geometric graph data."""

    def __init__(
        self,
        schema: Optional[GraphSchema] = None,
        strict: bool = False,
    ):
        """Initialize GraphValidator."""
        super().__init__(schema or GraphSchema(), strict)
        self.schema: GraphSchema = self.schema

    def get_data_type(self) -> str:
        """Return data type string."""
        return "graph"

    def validate(self, data: Any, name: str = "dataset") -> ValidationResult:
        """Validate PyTorch Geometric Data object.

        :param data: PyG Data object to validate.
        :param name: Name of the dataset.
        :return: ValidationResult object.
        """
        try:
            from torch_geometric.data import Data
        except ImportError:
            raise ImportError("torch_geometric is required for GraphValidator")

        if not isinstance(data, Data):
            self._add_check("type_check", False, f"Expected PyG Data, got {type(data).__name__}")
            return self._create_result(data, name)

        # Basic graph properties
        num_nodes = data.num_nodes or 0
        num_edges = data.num_edges or 0

        self._add_check(
            "graph_size",
            True,
            f"Graph has {num_nodes} nodes and {num_edges} edges",
            {"num_nodes": num_nodes, "num_edges": num_edges},
        )

        # Check node count
        self._check_node_count(data, num_nodes)

        # Check edge count
        self._check_edge_count(data, num_edges)

        # Check edge_index validity
        if self.schema.check_edge_index_bounds:
            self._check_edge_index(data, num_nodes)

        # Check self-loops
        if not self.schema.allow_self_loops:
            self._check_self_loops(data)

        # Check isolated nodes
        if not self.schema.allow_isolated_nodes:
            self._check_isolated_nodes(data, num_nodes)

        # Check connectivity
        if self.schema.require_connected:
            self._check_connectivity(data, num_nodes)

        # Check undirected
        if self.schema.require_undirected:
            self._check_undirected(data)

        # Check node features
        self._check_node_features(data)

        # Check edge features
        self._check_edge_features(data)

        # Check required attributes
        self._check_required_attrs(data)

        # Check for NaN in features
        self._check_feature_nan(data)

        return self._create_result(
            data,
            name,
            source_path="PyG Data",
            num_samples=num_nodes,
        )

    def _check_node_count(self, data, num_nodes: int) -> None:
        """Check node count constraints."""
        issues = []
        if num_nodes < self.schema.min_nodes:
            issues.append(f"Too few nodes: {num_nodes} < {self.schema.min_nodes}")
        if self.schema.max_nodes and num_nodes > self.schema.max_nodes:
            issues.append(f"Too many nodes: {num_nodes} > {self.schema.max_nodes}")

        passed = len(issues) == 0
        self._add_check(
            "node_count",
            passed,
            "Node count within limits" if passed else "; ".join(issues),
            {"num_nodes": num_nodes, "min": self.schema.min_nodes, "max": self.schema.max_nodes},
        )

    def _check_edge_count(self, data, num_edges: int) -> None:
        """Check edge count constraints."""
        issues = []
        if num_edges < self.schema.min_edges:
            issues.append(f"Too few edges: {num_edges} < {self.schema.min_edges}")
        if self.schema.max_edges and num_edges > self.schema.max_edges:
            issues.append(f"Too many edges: {num_edges} > {self.schema.max_edges}")

        passed = len(issues) == 0
        self._add_check(
            "edge_count",
            passed,
            "Edge count within limits" if passed else "; ".join(issues),
            {"num_edges": num_edges, "min": self.schema.min_edges, "max": self.schema.max_edges},
        )

    def _check_edge_index(self, data, num_nodes: int) -> None:
        """Check edge_index validity."""
        if data.edge_index is None:
            self._add_check("edge_index", False, "edge_index is None")
            return

        edge_index = data.edge_index
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            self._add_check(
                "edge_index",
                False,
                f"Invalid edge_index shape: {tuple(edge_index.shape)}, expected [2, num_edges]",
            )
            return

        # Check bounds
        min_idx = edge_index.min().item()
        max_idx = edge_index.max().item()

        if min_idx < 0:
            self._add_check("edge_index", False, f"Negative node index found: {min_idx}")
            return

        if max_idx >= num_nodes:
            self._add_check(
                "edge_index",
                False,
                f"Node index out of bounds: {max_idx} >= {num_nodes}",
            )
            return

        self._add_check(
            "edge_index",
            True,
            f"edge_index valid: indices in [0, {num_nodes - 1}]",
            {"min_index": min_idx, "max_index": max_idx},
        )

    def _check_self_loops(self, data) -> None:
        """Check for self-loops."""
        if data.edge_index is None:
            return

        edge_index = data.edge_index
        self_loops = (edge_index[0] == edge_index[1]).sum().item()

        passed = self_loops == 0
        self._add_check(
            "self_loops",
            passed,
            f"No self-loops" if passed else f"Found {self_loops} self-loops",
            {"num_self_loops": self_loops},
            warning=not passed,
        )

    def _check_isolated_nodes(self, data, num_nodes: int) -> None:
        """Check for isolated nodes."""
        if data.edge_index is None or num_nodes == 0:
            return

        connected_nodes = torch.unique(data.edge_index).numel()
        isolated = num_nodes - connected_nodes

        passed = isolated == 0
        self._add_check(
            "isolated_nodes",
            passed,
            f"No isolated nodes" if passed else f"Found {isolated} isolated nodes",
            {"num_isolated": isolated},
            warning=not passed,
        )

    def _check_connectivity(self, data, num_nodes: int) -> None:
        """Check if graph is connected."""
        if data.edge_index is None or num_nodes == 0:
            return

        try:
            from torch_geometric.utils import to_scipy_sparse_matrix
            from scipy.sparse.csgraph import connected_components

            adj = to_scipy_sparse_matrix(data.edge_index, num_nodes=num_nodes)
            n_components, _ = connected_components(adj, directed=False)

            passed = n_components == 1
            self._add_check(
                "connectivity",
                passed,
                f"Graph is connected"
                if passed
                else f"Graph has {n_components} connected components",
                {"num_components": n_components},
            )
        except ImportError:
            self._add_check(
                "connectivity",
                True,
                "Connectivity check skipped (scipy not available)",
            )

    def _check_undirected(self, data) -> None:
        """Check if graph is undirected."""
        if data.edge_index is None:
            return

        try:
            from torch_geometric.utils import is_undirected

            undirected = is_undirected(data.edge_index)
            self._add_check(
                "undirected",
                undirected,
                f"Graph is undirected" if undirected else "Graph is directed",
            )
        except ImportError:
            self._add_check("undirected", True, "Undirected check skipped")

    def _check_node_features(self, data) -> None:
        """Check node features."""
        if data.x is None:
            if self.schema.node_feature_dim is not None:
                self._add_check("node_features", False, "Node features (x) not found")
            return

        actual_dim = data.x.size(-1)
        if self.schema.node_feature_dim is not None:
            expected_dim = self.schema.node_feature_dim
            passed = actual_dim == expected_dim
            self._add_check(
                "node_features",
                passed,
                f"Node feature dim: {actual_dim}"
                + (f" (expected {expected_dim})" if not passed else ""),
                {"expected_dim": expected_dim, "actual_dim": actual_dim},
            )
        else:
            self._add_check(
                "node_features",
                True,
                f"Node features shape: {tuple(data.x.shape)}",
                {"shape": list(data.x.shape)},
            )

    def _check_edge_features(self, data) -> None:
        """Check edge features."""
        if data.edge_attr is None:
            if self.schema.edge_feature_dim is not None:
                self._add_check(
                    "edge_features", False, "Edge features (edge_attr) not found", warning=True
                )
            return

        actual_dim = data.edge_attr.size(-1)
        if self.schema.edge_feature_dim is not None:
            expected_dim = self.schema.edge_feature_dim
            passed = actual_dim == expected_dim
            self._add_check(
                "edge_features",
                passed,
                f"Edge feature dim: {actual_dim}"
                + (f" (expected {expected_dim})" if not passed else ""),
                {"expected_dim": expected_dim, "actual_dim": actual_dim},
            )

    def _check_required_attrs(self, data) -> None:
        """Check required attributes exist."""
        all_attrs = self.schema.expected_node_attrs + self.schema.expected_edge_attrs
        if not all_attrs:
            return

        missing = [attr for attr in all_attrs if not hasattr(data, attr) or getattr(data, attr) is None]
        passed = len(missing) == 0
        self._add_check(
            "required_attrs",
            passed,
            "All required attributes present" if passed else f"Missing attributes: {missing}",
            {"missing": missing},
        )

    def _check_feature_nan(self, data) -> None:
        """Check for NaN values in features."""
        nan_attrs = []

        if data.x is not None and torch.isnan(data.x).any():
            nan_count = torch.isnan(data.x).sum().item()
            nan_attrs.append(f"x ({nan_count} NaNs)")

        if data.edge_attr is not None and torch.isnan(data.edge_attr).any():
            nan_count = torch.isnan(data.edge_attr).sum().item()
            nan_attrs.append(f"edge_attr ({nan_count} NaNs)")

        if hasattr(data, "y") and data.y is not None:
            if data.y.dtype in [torch.float32, torch.float64] and torch.isnan(data.y).any():
                nan_count = torch.isnan(data.y).sum().item()
                nan_attrs.append(f"y ({nan_count} NaNs)")

        passed = len(nan_attrs) == 0
        self._add_check(
            "feature_nan",
            passed,
            "No NaN values in features" if passed else f"NaN found in: {nan_attrs}",
            {"attrs_with_nan": nan_attrs},
        )
