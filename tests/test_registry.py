"""Tests for DatasetRegistry."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.validation.registry import DatasetInfo, DatasetRegistry
from src.data.validation.results import (
    CheckResult,
    CheckStatus,
    DatasetMetadata,
    ValidationResult,
)


@pytest.fixture
def temp_registry():
    """Create a temporary registry for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield DatasetRegistry(tmpdir)


@pytest.fixture
def sample_validation_result():
    """Create a sample validation result."""
    metadata = DatasetMetadata(
        name="test_dataset",
        version="20260101_120000",
        data_type="tabular",
        num_samples=1000,
        source_path="/path/to/data",
        checksum="abc123def456",
    )
    
    checks = [
        CheckResult("check1", CheckStatus.PASSED, "All good"),
        CheckResult("check2", CheckStatus.PASSED, "No issues"),
    ]
    
    return ValidationResult(is_valid=True, checks=checks, metadata=metadata)


class TestDatasetRegistry:
    """Tests for DatasetRegistry."""

    def test_register_dataset(self, temp_registry, sample_validation_result):
        """Test registering a dataset."""
        info = temp_registry.register(sample_validation_result)
        
        assert info.name == "test_dataset"
        assert info.is_valid is True
        assert info.num_samples == 1000

    def test_get_validated_datasets(self, temp_registry, sample_validation_result):
        """Test getting list of validated datasets."""
        temp_registry.register(sample_validation_result)
        
        datasets = temp_registry.get_validated_datasets()
        
        assert "test_dataset" in datasets

    def test_get_all_versions(self, temp_registry, sample_validation_result):
        """Test getting all versions of a dataset."""
        temp_registry.register(sample_validation_result)
        temp_registry.register(sample_validation_result)  # Register again
        
        versions = temp_registry.get_all_versions("test_dataset")
        
        assert len(versions) == 2

    def test_get_latest_version(self, temp_registry, sample_validation_result):
        """Test getting latest version."""
        temp_registry.register(sample_validation_result)
        
        latest = temp_registry.get_latest_version("test_dataset")
        
        assert latest is not None
        assert latest.name == "test_dataset"

    def test_get_best_dataset(self, temp_registry, sample_validation_result):
        """Test getting best dataset."""
        temp_registry.register(sample_validation_result)
        
        best = temp_registry.get_best_dataset("test_dataset")
        
        assert best is not None
        assert best.is_valid is True

    def test_get_best_dataset_invalid_filtered(self, temp_registry):
        """Test that invalid datasets are filtered when require_valid=True."""
        # Register an invalid dataset
        metadata = DatasetMetadata(
            name="test_dataset",
            version="v1",
            data_type="tabular",
            num_samples=100,
            source_path="/path",
            checksum="abc",
        )
        checks = [CheckResult("check1", CheckStatus.FAILED, "Error")]
        result = ValidationResult(is_valid=False, checks=checks, metadata=metadata)
        
        temp_registry.register(result)
        
        best = temp_registry.get_best_dataset("test_dataset", require_valid=True)
        assert best is None
        
        best_any = temp_registry.get_best_dataset("test_dataset", require_valid=False)
        assert best_any is not None

    def test_is_validated(self, temp_registry, sample_validation_result):
        """Test is_validated check."""
        assert not temp_registry.is_validated("test_dataset")
        
        temp_registry.register(sample_validation_result)
        
        assert temp_registry.is_validated("test_dataset")

    def test_get_validation_history(self, temp_registry, sample_validation_result):
        """Test getting validation history."""
        temp_registry.register(sample_validation_result)
        
        history = temp_registry.get_validation_history("test_dataset")
        
        assert len(history) == 1
        assert history[0]["is_valid"] is True

    def test_remove_version(self, temp_registry, sample_validation_result):
        """Test removing a specific version."""
        info = temp_registry.register(sample_validation_result)
        
        assert temp_registry.is_validated("test_dataset")
        
        removed = temp_registry.remove_version("test_dataset", info.version)
        
        assert removed
        assert not temp_registry.is_validated("test_dataset")

    def test_clear_specific_dataset(self, temp_registry, sample_validation_result):
        """Test clearing a specific dataset."""
        temp_registry.register(sample_validation_result)
        
        temp_registry.clear("test_dataset")
        
        assert "test_dataset" not in temp_registry.get_validated_datasets()

    def test_clear_all(self, temp_registry, sample_validation_result):
        """Test clearing all datasets."""
        temp_registry.register(sample_validation_result)
        
        temp_registry.clear()
        
        assert len(temp_registry.get_validated_datasets()) == 0

    def test_persistence(self, sample_validation_result):
        """Test that registry persists across instances."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Register with first instance
            registry1 = DatasetRegistry(tmpdir)
            registry1.register(sample_validation_result)
            
            # Load with second instance
            registry2 = DatasetRegistry(tmpdir)
            
            assert "test_dataset" in registry2.get_validated_datasets()

    def test_to_markdown(self, temp_registry, sample_validation_result):
        """Test Markdown summary generation."""
        temp_registry.register(sample_validation_result)
        
        markdown = temp_registry.to_markdown()
        
        assert "# Dataset Registry" in markdown
        assert "test_dataset" in markdown
        assert "✅" in markdown
