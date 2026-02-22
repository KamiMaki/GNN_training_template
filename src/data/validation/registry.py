"""Dataset registry for managing validated datasets."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.validation.results import DatasetMetadata, ValidationResult


@dataclass
class DatasetInfo:
    """Information about a registered dataset."""

    name: str
    version: str
    data_type: str
    num_samples: int
    source_path: str
    checksum: str
    is_valid: bool
    validated_at: str
    validation_report_path: str
    tags: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetInfo":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class SmartValidationResult:
    """Result of smart validation."""

    status: str  # "skipped", "validated", "failed"
    is_valid: bool
    message: str
    dataset_info: Optional[DatasetInfo] = None
    validation_result: Optional[ValidationResult] = None


class DatasetRegistry:
    """Registry for managing validated datasets.

    Provides functionality to:
    - Register validated datasets
    - Track validation history
    - Find best quality datasets
    - Ensure experiment reproducibility

    Example usage:
        registry = DatasetRegistry("data/.registry")
        registry.register("mnist", validation_result)
        best = registry.get_best_dataset("mnist")
    """

    def __init__(self, registry_path: str = "data/.registry"):
        """Initialize DatasetRegistry.

        :param registry_path: Path to store registry data.
        """
        self.registry_path = Path(registry_path)
        self.registry_file = self.registry_path / "registry.json"
        self.validations_dir = self.registry_path / "validations"
        self.checksums_dir = self.registry_path / "checksums"

        # Create directories
        self._ensure_dirs()

        # Load existing registry
        self._registry: Dict[str, List[DatasetInfo]] = self._load_registry()

    def _ensure_dirs(self) -> None:
        """Ensure registry directories exist."""
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.validations_dir.mkdir(parents=True, exist_ok=True)
        self.checksums_dir.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> Dict[str, List[DatasetInfo]]:
        """Load registry from disk."""
        if not self.registry_file.exists():
            return {}

        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    name: [DatasetInfo.from_dict(d) for d in versions]
                    for name, versions in data.items()
                }
        except (json.JSONDecodeError, KeyError):
            return {}

    def _save_registry(self) -> None:
        """Save registry to disk."""
        data = {
            name: [info.to_dict() for info in versions]
            for name, versions in self._registry.items()
        }
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def register(
        self,
        validation_result: ValidationResult,
        tags: Optional[Dict[str, str]] = None,
    ) -> DatasetInfo:
        """Register a validated dataset.

        :param validation_result: ValidationResult from validation.
        :param tags: Optional tags for the dataset.
        :return: DatasetInfo for the registered dataset.
        """
        metadata = validation_result.metadata

        # Generate version from timestamp and checksum
        version = f"{metadata.created_at.strftime('%Y%m%d_%H%M%S')}_{metadata.checksum[:8]}"

        # Save validation report
        report_filename = f"{metadata.name}_{version}.md"
        report_path = self.validations_dir / report_filename
        validation_result.save(str(report_path))

        # Create dataset info
        info = DatasetInfo(
            name=metadata.name,
            version=version,
            data_type=metadata.data_type,
            num_samples=metadata.num_samples,
            source_path=metadata.source_path,
            checksum=metadata.checksum,
            is_valid=validation_result.is_valid,
            validated_at=datetime.now().isoformat(),
            validation_report_path=str(report_path),
            tags=tags or {},
        )

        # Add to registry
        if metadata.name not in self._registry:
            self._registry[metadata.name] = []
        self._registry[metadata.name].append(info)

        # Save registry
        self._save_registry()

        return info

    def get_validated_datasets(self) -> List[str]:
        """Get list of all registered dataset names.

        :return: List of dataset names.
        """
        return list(self._registry.keys())

    def get_all_versions(self, dataset_name: str) -> List[DatasetInfo]:
        """Get all versions of a dataset.

        :param dataset_name: Name of the dataset.
        :return: List of DatasetInfo for all versions.
        """
        return self._registry.get(dataset_name, [])

    def get_latest_version(self, dataset_name: str) -> Optional[DatasetInfo]:
        """Get the latest version of a dataset.

        :param dataset_name: Name of the dataset.
        :return: DatasetInfo for latest version, or None.
        """
        versions = self._registry.get(dataset_name, [])
        if not versions:
            return None
        return versions[-1]

    def get_best_dataset(
        self,
        dataset_name: str,
        require_valid: bool = True,
    ) -> Optional[DatasetInfo]:
        """Get the best quality dataset version.

        Currently returns the latest valid version.

        :param dataset_name: Name of the dataset.
        :param require_valid: If True, only return validated datasets.
        :return: DatasetInfo for best version, or None.
        """
        versions = self._registry.get(dataset_name, [])
        if not versions:
            return None

        if require_valid:
            valid_versions = [v for v in versions if v.is_valid]
            if valid_versions:
                return valid_versions[-1]
            return None

        return versions[-1]

    def get_validation_history(self, dataset_name: str) -> List[Dict[str, Any]]:
        """Get validation history for a dataset.

        :param dataset_name: Name of the dataset.
        :return: List of validation entries.
        """
        versions = self._registry.get(dataset_name, [])
        return [
            {
                "version": v.version,
                "validated_at": v.validated_at,
                "is_valid": v.is_valid,
                "num_samples": v.num_samples,
                "checksum": v.checksum[:16],
            }
            for v in versions
        ]

    def is_validated(
        self,
        dataset_name: str,
        checksum: Optional[str] = None,
    ) -> bool:
        """Check if a dataset is validated.

        :param dataset_name: Name of the dataset.
        :param checksum: Optional checksum to match specific version.
        :return: True if dataset is validated.
        """
        versions = self._registry.get(dataset_name, [])
        if not versions:
            return False

        if checksum is None:
            return any(v.is_valid for v in versions)

        return any(v.is_valid and v.checksum == checksum for v in versions)

    def get_by_checksum(
        self,
        dataset_name: str,
        checksum: str,
    ) -> Optional[DatasetInfo]:
        """Get dataset info by checksum.

        :param dataset_name: Name of the dataset.
        :param checksum: Checksum to match.
        :return: DatasetInfo if found, None otherwise.
        """
        versions = self._registry.get(dataset_name, [])
        for v in versions:
            if v.checksum == checksum:
                return v
        return None

    def remove_version(self, dataset_name: str, version: str) -> bool:
        """Remove a specific version from registry.

        :param dataset_name: Name of the dataset.
        :param version: Version to remove.
        :return: True if removed, False if not found.
        """
        if dataset_name not in self._registry:
            return False

        original_len = len(self._registry[dataset_name])
        self._registry[dataset_name] = [
            v for v in self._registry[dataset_name] if v.version != version
        ]

        if len(self._registry[dataset_name]) < original_len:
            if not self._registry[dataset_name]:
                del self._registry[dataset_name]
            self._save_registry()
            return True

        return False

    def clear(self, dataset_name: Optional[str] = None) -> None:
        """Clear registry.

        :param dataset_name: If provided, only clear this dataset. Otherwise clear all.
        """
        if dataset_name:
            if dataset_name in self._registry:
                del self._registry[dataset_name]
        else:
            self._registry = {}

        self._save_registry()

    def to_markdown(self) -> str:
        """Generate Markdown summary of registry.

        :return: Markdown formatted string.
        """
        lines = []
        lines.append("# Dataset Registry")
        lines.append("")
        lines.append(f"**Total Datasets**: {len(self._registry)}")
        lines.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        for name, versions in self._registry.items():
            lines.append(f"## {name}")
            lines.append("")
            lines.append(f"**Versions**: {len(versions)}")

            latest = versions[-1] if versions else None
            if latest:
                lines.append(f"**Latest**: {latest.version}")
                lines.append(f"**Status**: {'✅ Valid' if latest.is_valid else '❌ Invalid'}")
                lines.append(f"**Samples**: {latest.num_samples:,}")
            lines.append("")

            lines.append("| Version | Valid | Samples | Date |")
            lines.append("|---------|-------|---------|------|")
            for v in reversed(versions[-5:]):  # Show last 5
                status = "✅" if v.is_valid else "❌"
                date = v.validated_at[:10]
                lines.append(f"| `{v.version[:20]}` | {status} | {v.num_samples:,} | {date} |")
            lines.append("")

        return "\n".join(lines)

    def smart_validate(
        self,
        data: Any,
        name: str,
        validator: Any,
        auto_register: bool = True,
        tags: Optional[Dict[str, str]] = None,
    ) -> SmartValidationResult:
        """Smart validation: check registry first, skip if already validated.

        This method implements the smart validation flow:
        1. Compute data checksum
        2. Check if data with same checksum is already registered and valid
        3. If yes, skip validation and return cached result
        4. If no, run full validation
        5. If validation passes and auto_register is True, register the result

        :param data: Data to validate.
        :param name: Dataset name.
        :param validator: Validator instance to use.
        :param auto_register: If True, auto-register valid datasets.
        :param tags: Optional tags for registration.
        :return: SmartValidationResult with status and details.
        """
        from src.data.validation.validators import compute_checksum

        # Compute checksum of current data
        checksum = compute_checksum(data)

        # Check if already registered with same checksum
        existing = self.get_by_checksum(name, checksum)
        if existing and existing.is_valid:
            return SmartValidationResult(
                status="skipped",
                is_valid=True,
                message=f"資料已註冊且有效 (版本: {existing.version[:16]}...)",
                dataset_info=existing,
                validation_result=None,
            )

        # Run full validation
        result = validator.validate(data, name=name)

        if not result.is_valid:
            return SmartValidationResult(
                status="failed",
                is_valid=False,
                message=f"驗證失敗: {len(result.failed_checks)} 項檢查未通過",
                dataset_info=None,
                validation_result=result,
            )

        # Auto-register if valid
        dataset_info = None
        if auto_register:
            dataset_info = self.register(result, tags=tags)

        return SmartValidationResult(
            status="validated",
            is_valid=True,
            message="驗證通過" + (f"，已註冊版本: {dataset_info.version[:16]}..." if dataset_info else ""),
            dataset_info=dataset_info,
            validation_result=result,
        )
