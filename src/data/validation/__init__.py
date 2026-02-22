# noqa: D104
"""Data validation module for ML datasets.

This module provides validators for different data types:
- TabularValidator: For pandas DataFrames
- TensorValidator: For PyTorch Tensors
- GraphValidator: For PyTorch Geometric Data objects
"""

from src.data.validation.registry import DatasetRegistry, SmartValidationResult
from src.data.validation.results import (
    CheckResult,
    CheckStatus,
    DatasetMetadata,
    ValidationResult,
)
from src.data.validation.schemas import (
    ColumnSpec,
    GraphSchema,
    TabularSchema,
    TensorSchema,
)
from src.data.validation.validators import (
    BaseValidator,
    GraphValidator,
    TabularValidator,
    TensorValidator,
)

__all__ = [
    # Results
    "ValidationResult",
    "CheckResult",
    "CheckStatus",
    "DatasetMetadata",
    # Schemas
    "TabularSchema",
    "TensorSchema",
    "GraphSchema",
    "ColumnSpec",
    # Validators
    "BaseValidator",
    "TabularValidator",
    "TensorValidator",
    "GraphValidator",
    # Registry
    "DatasetRegistry",
    "SmartValidationResult",
]
