"""Validation results and metadata classes."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class CheckStatus(Enum):
    """Status of a validation check."""

    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class CheckResult:
    """Result of a single validation check."""

    name: str
    status: CheckStatus
    message: str
    details: Optional[Dict[str, Any]] = None

    def is_passed(self) -> bool:
        """Check if this check passed."""
        return self.status == CheckStatus.PASSED

    def is_failed(self) -> bool:
        """Check if this check failed."""
        return self.status == CheckStatus.FAILED


@dataclass
class DatasetMetadata:
    """Metadata about a validated dataset."""

    name: str
    version: str
    data_type: str  # tabular, tensor, graph
    num_samples: int
    source_path: str
    checksum: str
    created_at: datetime = field(default_factory=datetime.now)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "data_type": self.data_type,
            "num_samples": self.num_samples,
            "source_path": self.source_path,
            "checksum": self.checksum,
            "created_at": self.created_at.isoformat(),
            "extra": self.extra,
        }


@dataclass
class ValidationResult:
    """Complete result of data validation."""

    is_valid: bool
    checks: List[CheckResult]
    metadata: DatasetMetadata
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def warnings(self) -> List[str]:
        """Get all warning messages."""
        return [c.message for c in self.checks if c.status == CheckStatus.WARNING]

    @property
    def errors(self) -> List[str]:
        """Get all error messages."""
        return [c.message for c in self.checks if c.status == CheckStatus.FAILED]

    @property
    def passed_checks(self) -> List[CheckResult]:
        """Get all passed checks."""
        return [c for c in self.checks if c.status == CheckStatus.PASSED]

    @property
    def failed_checks(self) -> List[CheckResult]:
        """Get all failed checks."""
        return [c for c in self.checks if c.status == CheckStatus.FAILED]

    def to_markdown(self) -> str:
        """Generate Markdown validation report."""
        lines = []
        lines.append(f"# Data Validation Report: {self.metadata.name}")
        lines.append("")
        lines.append(f"**Generated**: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**Status**: {'✅ PASSED' if self.is_valid else '❌ FAILED'}")
        lines.append("")

        # Dataset Info
        lines.append("## Dataset Information")
        lines.append("")
        lines.append(f"| Property | Value |")
        lines.append(f"|----------|-------|")
        lines.append(f"| Name | {self.metadata.name} |")
        lines.append(f"| Version | {self.metadata.version} |")
        lines.append(f"| Type | {self.metadata.data_type} |")
        lines.append(f"| Samples | {self.metadata.num_samples:,} |")
        lines.append(f"| Checksum | `{self.metadata.checksum[:16]}...` |")
        lines.append(f"| Source | `{self.metadata.source_path}` |")
        lines.append("")

        # Summary
        passed = len([c for c in self.checks if c.status == CheckStatus.PASSED])
        warnings = len([c for c in self.checks if c.status == CheckStatus.WARNING])
        failed = len([c for c in self.checks if c.status == CheckStatus.FAILED])
        skipped = len([c for c in self.checks if c.status == CheckStatus.SKIPPED])

        lines.append("## Validation Summary")
        lines.append("")
        lines.append(f"| Status | Count |")
        lines.append(f"|--------|-------|")
        lines.append(f"| ✅ Passed | {passed} |")
        lines.append(f"| ⚠️ Warnings | {warnings} |")
        lines.append(f"| ❌ Failed | {failed} |")
        lines.append(f"| ⏭️ Skipped | {skipped} |")
        lines.append("")

        # Detailed Results
        lines.append("## Check Details")
        lines.append("")

        status_icons = {
            CheckStatus.PASSED: "✅",
            CheckStatus.WARNING: "⚠️",
            CheckStatus.FAILED: "❌",
            CheckStatus.SKIPPED: "⏭️",
        }

        for check in self.checks:
            icon = status_icons[check.status]
            lines.append(f"### {icon} {check.name}")
            lines.append("")
            lines.append(f"{check.message}")
            if check.details:
                lines.append("")
                lines.append("```")
                for key, value in check.details.items():
                    lines.append(f"{key}: {value}")
                lines.append("```")
            lines.append("")

        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Convert result to JSON-serializable dictionary."""
        return {
            "is_valid": self.is_valid,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata.to_dict(),
            "checks": [
                {
                    "name": c.name,
                    "status": c.status.value,
                    "message": c.message,
                    "details": c.details,
                }
                for c in self.checks
            ],
        }

    def save(self, path: str) -> None:
        """Save validation report to file."""
        if path.endswith(".md"):
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.to_markdown())
        elif path.endswith(".json"):
            import json

            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_json(), f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported file format: {path}. Use .md or .json")

    def log_to_mlflow(self, artifact_dir: Optional[str] = None) -> None:
        """Log validation result to MLflow.

        :param artifact_dir: Directory to store artifacts. If None, uses temp dir.
        """
        try:
            import mlflow
        except ImportError:
            raise ImportError("MLflow is required. Install with: pip install mlflow")

        import os
        import tempfile

        # Log dataset parameters
        mlflow.log_params(
            {
                "dataset/name": self.metadata.name,
                "dataset/version": self.metadata.version,
                "dataset/data_type": self.metadata.data_type,
                "dataset/num_samples": self.metadata.num_samples,
                "dataset/checksum": self.metadata.checksum[:8],
            }
        )

        # Log dataset tags
        mlflow.set_tags(
            {
                "dataset.name": self.metadata.name,
                "dataset.version": self.metadata.version,
                "dataset.validated": str(self.is_valid),
            }
        )

        # Log validation metrics
        mlflow.log_metrics(
            {
                "validation/passed_checks": len(self.passed_checks),
                "validation/failed_checks": len(self.failed_checks),
                "validation/total_checks": len(self.checks),
            }
        )

        # Save and log report as artifact
        if artifact_dir is None:
            artifact_dir = tempfile.mkdtemp()

        report_path = os.path.join(artifact_dir, f"validation_report_{self.metadata.name}.md")
        self.save(report_path)
        mlflow.log_artifact(report_path, "data_validation")
