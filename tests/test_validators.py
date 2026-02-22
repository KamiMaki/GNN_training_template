"""Tests for data validation framework."""

import pytest
import torch
import pandas as pd
import numpy as np

from src.data.validation.results import (
    CheckResult,
    CheckStatus,
    DatasetMetadata,
    ValidationResult,
)
from src.data.validation.schemas import (
    GraphSchema,
    TabularSchema,
    TensorSchema,
)
from src.data.validation.validators import (
    GraphValidator,
    TabularValidator,
    TensorValidator,
)


class TestTabularValidator:
    """Tests for TabularValidator."""

    def test_valid_dataframe(self):
        """Test validation of a valid DataFrame."""
        df = pd.DataFrame({
            "feature1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "feature2": [10.0, 20.0, 30.0, 40.0, 50.0],
            "category": ["a", "b", "a", "b", "a"],
        })
        
        validator = TabularValidator()
        result = validator.validate(df, name="test_data")
        
        assert result.is_valid
        assert result.metadata.name == "test_data"
        assert result.metadata.data_type == "tabular"
        assert result.metadata.num_samples == 5

    def test_missing_values_detection(self):
        """Test detection of missing values."""
        df = pd.DataFrame({
            "feature1": [1.0, 2.0, np.nan, 4.0, 5.0],
            "feature2": [10.0, np.nan, 30.0, 40.0, np.nan],
        })
        
        schema = TabularSchema(max_missing_ratio=0.1)
        validator = TabularValidator(schema=schema)
        result = validator.validate(df)
        
        # Should have warning about missing values
        assert any("missing" in c.name.lower() for c in result.checks)

    def test_required_columns(self):
        """Test required columns check."""
        df = pd.DataFrame({
            "feature1": [1.0, 2.0, 3.0],
        })
        
        schema = TabularSchema(required_columns=["feature1", "feature2"])
        validator = TabularValidator(schema=schema)
        result = validator.validate(df)
        
        # Should fail due to missing required column
        assert not result.is_valid
        assert any("required" in c.name.lower() for c in result.checks if not c.is_passed())

    def test_outlier_detection(self):
        """Test outlier detection."""
        # Create data with outliers
        df = pd.DataFrame({
            "feature1": [1.0, 2.0, 3.0, 4.0, 100.0],  # 100 is an outlier
        })
        
        schema = TabularSchema(detect_outliers=True, outlier_threshold=1.5)
        validator = TabularValidator(schema=schema)
        result = validator.validate(df)
        
        # Should detect outlier
        outlier_check = next(c for c in result.checks if "outlier" in c.name.lower())
        assert outlier_check.details.get("columns_with_outliers")


class TestTensorValidator:
    """Tests for TensorValidator."""

    def test_valid_tensor(self):
        """Test validation of a valid tensor."""
        tensor = torch.randn(100, 3, 32, 32)
        
        validator = TensorValidator()
        result = validator.validate(tensor, name="test_tensor")
        
        assert result.is_valid
        assert result.metadata.name == "test_tensor"
        assert result.metadata.data_type == "tensor"
        assert result.metadata.num_samples == 100

    def test_nan_detection(self):
        """Test NaN value detection."""
        tensor = torch.randn(10, 3, 32, 32)
        tensor[0, 0, 0, 0] = float('nan')
        
        schema = TensorSchema(check_nan=True)
        validator = TensorValidator(schema=schema)
        result = validator.validate(tensor)
        
        # Should detect NaN
        assert not result.is_valid
        nan_check = next(c for c in result.checks if "nan" in c.name.lower())
        assert nan_check.status == CheckStatus.FAILED

    def test_inf_detection(self):
        """Test Inf value detection."""
        tensor = torch.randn(10, 3, 32, 32)
        tensor[0, 0, 0, 0] = float('inf')
        
        schema = TensorSchema(check_inf=True)
        validator = TensorValidator(schema=schema)
        result = validator.validate(tensor)
        
        # Should detect Inf
        assert not result.is_valid
        inf_check = next(c for c in result.checks if "inf" in c.name.lower())
        assert inf_check.status == CheckStatus.FAILED

    def test_shape_validation(self):
        """Test shape validation."""
        tensor = torch.randn(10, 3, 32, 32)
        
        schema = TensorSchema(expected_shape=(None, 3, 32, 32))
        validator = TensorValidator(schema=schema)
        result = validator.validate(tensor)
        
        assert result.is_valid
        
        # Wrong shape
        wrong_tensor = torch.randn(10, 1, 32, 32)
        result2 = validator.validate(wrong_tensor)
        assert not result2.is_valid

    def test_dtype_validation(self):
        """Test dtype validation."""
        tensor = torch.randn(10, 3, 32, 32).float()
        
        schema = TensorSchema(dtype=torch.float32)
        validator = TensorValidator(schema=schema)
        result = validator.validate(tensor)
        
        assert result.is_valid


class TestGraphValidator:
    """Tests for GraphValidator."""

    @pytest.fixture
    def simple_graph(self):
        """Create a simple graph for testing."""
        try:
            from torch_geometric.data import Data
        except ImportError:
            pytest.skip("torch_geometric not installed")
        
        x = torch.randn(10, 16)
        edge_index = torch.tensor([
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8, 9]
        ], dtype=torch.long)
        y = torch.randint(0, 3, (10,))
        
        return Data(x=x, edge_index=edge_index, y=y)

    def test_valid_graph(self, simple_graph):
        """Test validation of a valid graph."""
        validator = GraphValidator()
        result = validator.validate(simple_graph, name="test_graph")
        
        assert result.is_valid
        assert result.metadata.name == "test_graph"
        assert result.metadata.data_type == "graph"

    def test_edge_index_bounds(self, simple_graph):
        """Test edge index bounds checking."""
        # Create invalid edge index
        simple_graph.edge_index[0, 0] = 100  # Out of bounds
        
        schema = GraphSchema(check_edge_index_bounds=True)
        validator = GraphValidator(schema=schema)
        result = validator.validate(simple_graph)
        
        # Should fail due to invalid edge index
        assert not result.is_valid

    def test_self_loop_detection(self):
        """Test self-loop detection."""
        try:
            from torch_geometric.data import Data
        except ImportError:
            pytest.skip("torch_geometric not installed")
        
        x = torch.randn(5, 16)
        edge_index = torch.tensor([
            [0, 1, 2, 2],  # Node 2 has self-loop
            [1, 2, 2, 3]
        ], dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index)
        
        schema = GraphSchema(allow_self_loops=False)
        validator = GraphValidator(schema=schema)
        result = validator.validate(data)
        
        # Should detect self-loop
        self_loop_check = next(c for c in result.checks if "self_loop" in c.name.lower())
        assert self_loop_check.status in [CheckStatus.FAILED, CheckStatus.WARNING]

    def test_node_feature_dim(self, simple_graph):
        """Test node feature dimension validation."""
        schema = GraphSchema(node_feature_dim=16)
        validator = GraphValidator(schema=schema)
        result = validator.validate(simple_graph)
        
        assert result.is_valid
        
        # Wrong dimension
        schema2 = GraphSchema(node_feature_dim=32)
        validator2 = GraphValidator(schema=schema2)
        result2 = validator2.validate(simple_graph)
        
        feature_check = next(c for c in result2.checks if "feature" in c.name.lower())
        assert not feature_check.is_passed()


class TestValidationResult:
    """Tests for ValidationResult."""

    def test_to_markdown(self):
        """Test Markdown report generation."""
        metadata = DatasetMetadata(
            name="test",
            version="v1",
            data_type="tabular",
            num_samples=100,
            source_path="/path/to/data",
            checksum="abc123",
        )
        
        checks = [
            CheckResult("check1", CheckStatus.PASSED, "All good"),
            CheckResult("check2", CheckStatus.WARNING, "Minor issue", {"detail": "info"}),
        ]
        
        result = ValidationResult(is_valid=True, checks=checks, metadata=metadata)
        markdown = result.to_markdown()
        
        assert "# Data Validation Report" in markdown
        assert "test" in markdown
        assert "✅" in markdown
        assert "check1" in markdown

    def test_to_json(self):
        """Test JSON serialization."""
        metadata = DatasetMetadata(
            name="test",
            version="v1",
            data_type="tabular",
            num_samples=100,
            source_path="/path/to/data",
            checksum="abc123",
        )
        
        checks = [
            CheckResult("check1", CheckStatus.PASSED, "All good"),
        ]
        
        result = ValidationResult(is_valid=True, checks=checks, metadata=metadata)
        json_data = result.to_json()
        
        assert json_data["is_valid"] is True
        assert json_data["metadata"]["name"] == "test"
        assert len(json_data["checks"]) == 1
