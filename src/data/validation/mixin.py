"""Validation mixin for LightningDataModules."""

from typing import Any, Dict, Optional, TYPE_CHECKING

from omegaconf import DictConfig

if TYPE_CHECKING:
    from src.data.validation.results import ValidationResult
    from src.data.validation.schemas import GraphSchema, TabularSchema, TensorSchema


class ValidatedDataModuleMixin:
    """Mixin to add validation capabilities to LightningDataModules.

    This mixin provides:
    - Data validation on setup
    - MLflow integration for logging dataset info
    - Integration with DatasetRegistry

    Usage:
        class MyDataModule(ValidatedDataModuleMixin, LightningDataModule):
            def _get_validator(self):
                return TabularValidator(schema=self._get_schema())

            def _get_data_for_validation(self):
                return self.data_train
    """

    # Validation configuration (can be overridden by Hydra config)
    _validation_config: Optional[DictConfig] = None
    _validation_result: Optional["ValidationResult"] = None

    def configure_validation(self, config: DictConfig) -> None:
        """Configure validation from Hydra config.

        :param config: Validation configuration from Hydra.
        """
        self._validation_config = config

    @property
    def validation_enabled(self) -> bool:
        """Check if validation is enabled."""
        if self._validation_config is None:
            return False
        return self._validation_config.get("enabled", False)

    @property
    def validation_result(self) -> Optional["ValidationResult"]:
        """Get the last validation result."""
        return self._validation_result

    def _get_validator(self) -> Any:
        """Get the appropriate validator for this data type.

        Override in subclass to return the correct validator.

        :return: Validator instance.
        """
        raise NotImplementedError("Subclass must implement _get_validator()")

    def _get_data_for_validation(self) -> Any:
        """Get the data object to validate.

        Override in subclass to return the data to validate.

        :return: Data to validate.
        """
        raise NotImplementedError("Subclass must implement _get_data_for_validation()")

    def _get_dataset_name(self) -> str:
        """Get the name of the dataset.

        Override in subclass if needed.

        :return: Dataset name.
        """
        return self.__class__.__name__.replace("DataModule", "").lower()

    def validate_data(self) -> "ValidationResult":
        """Run validation on the loaded data.

        :return: ValidationResult object.
        """
        from src.data.validation.results import ValidationResult

        validator = self._get_validator()
        data = self._get_data_for_validation()
        name = self._get_dataset_name()

        result = validator.validate(data, name=name)
        self._validation_result = result

        return result

    def run_validation_if_enabled(self) -> Optional["ValidationResult"]:
        """Run validation if enabled in config.

        Call this at the end of setup() in your DataModule.

        :return: ValidationResult if validation ran, None otherwise.
        """
        if not self.validation_enabled:
            return None

        result = self.validate_data()

        # Log to MLflow if configured
        if self._validation_config.get("log_to_mlflow", False):
            try:
                result.log_to_mlflow()
            except Exception as e:
                # Don't fail if MLflow logging fails
                import warnings
                warnings.warn(f"Failed to log validation to MLflow: {e}")

        # Register if configured and valid
        if self._validation_config.get("auto_register", False) and result.is_valid:
            try:
                from src.data.validation.registry import DatasetRegistry

                registry_path = self._validation_config.get(
                    "registry_path", "data/.registry"
                )
                registry = DatasetRegistry(registry_path)
                registry.register(result)
            except Exception as e:
                import warnings
                warnings.warn(f"Failed to register dataset: {e}")

        # Raise error if strict mode and validation failed
        if self._validation_config.get("strict_mode", False) and not result.is_valid:
            raise DataValidationError(
                f"Data validation failed for {self._get_dataset_name()}:\n"
                + "\n".join(result.errors)
            )

        return result

    def get_dataset_info_for_mlflow(self) -> Dict[str, Any]:
        """Get dataset info dict for MLflow logging.

        :return: Dictionary of dataset info.
        """
        if self._validation_result is None:
            return {
                "dataset/name": self._get_dataset_name(),
                "dataset/validated": False,
            }

        metadata = self._validation_result.metadata
        return {
            "dataset/name": metadata.name,
            "dataset/version": metadata.version,
            "dataset/data_type": metadata.data_type,
            "dataset/num_samples": metadata.num_samples,
            "dataset/checksum": metadata.checksum[:8],
            "dataset/validated": self._validation_result.is_valid,
        }


class DataValidationError(Exception):
    """Exception raised when data validation fails in strict mode."""

    pass
