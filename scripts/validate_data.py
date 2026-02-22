#!/usr/bin/env python
"""CLI tool for data validation.

Usage:
    python scripts/validate_data.py data=mnist
    python scripts/validate_data.py data=cora
    python scripts/validate_data.py data=penguins --register
    python scripts/validate_data.py --show-registry
"""

import sys
from pathlib import Path

import hydra
import rootutils
from omegaconf import DictConfig, OmegaConf

# Setup root directory
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.validation.registry import DatasetRegistry
from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def show_registry(registry_path: str = "data/.registry") -> None:
    """Display contents of the dataset registry."""
    registry = DatasetRegistry(registry_path)
    datasets = registry.get_validated_datasets()

    if not datasets:
        log.info("No validated datasets in registry.")
        return

    print(registry.to_markdown())


def validate_datamodule(cfg: DictConfig, register: bool = False) -> None:
    """Validate a datamodule based on config."""
    from src.utils.instantiators import instantiate_datamodule

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")

    # Create validation config if not present
    if "validation" not in cfg.data:
        cfg.data.validation = OmegaConf.create({
            "enabled": True,
            "strict_mode": False,
            "log_to_mlflow": False,
            "auto_register": register,
            "registry_path": cfg.paths.get("data_dir", "data") + "/.registry",
        })
    else:
        cfg.data.validation.enabled = True

    # Instantiate and setup the datamodule
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.prepare_data()
    datamodule.setup()

    # Get validation result
    if hasattr(datamodule, 'validation_result') and datamodule.validation_result:
        result = datamodule.validation_result
    else:
        # Manual validation
        result = datamodule.validate_data()

    # Print report
    print("\n" + "=" * 60)
    print(result.to_markdown())
    print("=" * 60 + "\n")

    # Save report
    report_path = Path(cfg.paths.get("output_dir", "logs")) / f"validation_{result.metadata.name}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(report_path))
    log.info(f"Report saved to: {report_path}")

    # Register if requested
    if register:
        registry_path = cfg.data.validation.get("registry_path", "data/.registry")
        registry = DatasetRegistry(registry_path)
        info = registry.register(result)
        log.info(f"Dataset registered: {info.name} version {info.version}")

    # Exit with appropriate code
    if not result.is_valid:
        log.warning("Validation FAILED")
        sys.exit(1)
    else:
        log.info("Validation PASSED")


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for data validation CLI."""
    # Check for special commands
    if cfg.get("show_registry", False):
        registry_path = cfg.paths.get("data_dir", "data") + "/.registry"
        show_registry(registry_path)
        return

    # Validate the configured datamodule
    register = cfg.get("register", False)
    validate_datamodule(cfg, register=register)


if __name__ == "__main__":
    main()
