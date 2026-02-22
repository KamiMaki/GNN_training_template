"""AutoGluon Tabular wrapper with Hydra config support."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

log = logging.getLogger(__name__)


class AutoGluonTabularTrainer:
    """Wrapper for AutoGluon TabularPredictor with Hydra config support.

    AutoGluon is a powerful AutoML library that automatically trains and tunes
    multiple models, then creates an ensemble for best performance.

    This wrapper provides:
    - Consistent API with Hydra configuration
    - MLflow logging integration
    - Easy-to-use fit/evaluate/predict interface
    """

    def __init__(
        self,
        label: str,
        problem_type: str = "auto",
        eval_metric: str = "auto",
        time_limit: int = 120,
        presets: str = "medium_quality",
        save_path: str = "logs/autogluon",
        excluded_model_types: Optional[List[str]] = None,
        verbosity: int = 2,
    ) -> None:
        """Initialize AutoGluonTabularTrainer.

        :param label: Name of the target column.
        :param problem_type: Type of problem ("multiclass", "binary", "regression", "auto").
        :param eval_metric: Metric to optimize (e.g., "accuracy", "f1", "rmse", "auto").
        :param time_limit: Maximum training time in seconds.
        :param presets: Quality preset ("best_quality", "high_quality", "medium_quality", "fast").
        :param save_path: Path to save trained models.
        :param excluded_model_types: List of model types to exclude (e.g., ["KNN", "NN_TORCH"]).
        :param verbosity: Logging verbosity (0=silent, 1=minimal, 2=default, 3=detailed).
        """
        self.label = label
        self.problem_type = problem_type
        self.eval_metric = eval_metric
        self.time_limit = time_limit
        self.presets = presets
        self.save_path = save_path
        self.excluded_model_types = excluded_model_types or []
        self.verbosity = verbosity

        self.predictor = None
        self._is_fitted = False

    def fit(
        self,
        train_data: Union[pd.DataFrame, str],
        tuning_data: Optional[Union[pd.DataFrame, str]] = None,
    ) -> "AutoGluonTabularTrainer":
        """Train AutoGluon predictor.

        :param train_data: Training data (DataFrame or path to CSV).
        :param tuning_data: Optional validation data for hyperparameter tuning.
        :return: Self for chaining.
        """
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError:
            raise ImportError(
                "AutoGluon is not installed. Install it with: pip install autogluon.tabular"
            )

        # Load data if path is provided
        if isinstance(train_data, str):
            train_data = pd.read_csv(train_data)
        if isinstance(tuning_data, str):
            tuning_data = pd.read_csv(tuning_data)

        log.info(f"Training AutoGluon with {len(train_data)} samples...")
        log.info(f"Target column: {self.label}")
        log.info(f"Problem type: {self.problem_type}")
        log.info(f"Time limit: {self.time_limit} seconds")
        log.info(f"Presets: {self.presets}")

        # Create and train predictor
        self.predictor = TabularPredictor(
            label=self.label,
            problem_type=self.problem_type if self.problem_type != "auto" else None,
            eval_metric=self.eval_metric if self.eval_metric != "auto" else None,
            path=self.save_path,
            verbosity=self.verbosity,
        ).fit(
            train_data=train_data,
            tuning_data=tuning_data,
            time_limit=self.time_limit,
            presets=self.presets,
            excluded_model_types=self.excluded_model_types if self.excluded_model_types else None,
        )

        self._is_fitted = True
        log.info("AutoGluon training complete!")

        return self

    def predict(self, data: Union[pd.DataFrame, str]) -> pd.Series:
        """Make predictions.

        :param data: Data to predict on (DataFrame or path to CSV).
        :return: Predictions.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(data, str):
            data = pd.read_csv(data)

        return self.predictor.predict(data)

    def predict_proba(self, data: Union[pd.DataFrame, str]) -> pd.DataFrame:
        """Make probability predictions (classification only).

        :param data: Data to predict on.
        :return: Class probabilities.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(data, str):
            data = pd.read_csv(data)

        return self.predictor.predict_proba(data)

    def evaluate(
        self,
        test_data: Union[pd.DataFrame, str],
        silent: bool = False,
    ) -> Dict[str, float]:
        """Evaluate on test data.

        :param test_data: Test data (DataFrame or path to CSV).
        :param silent: Whether to suppress output.
        :return: Dictionary of evaluation metrics.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(test_data, str):
            test_data = pd.read_csv(test_data)

        return self.predictor.evaluate(test_data, silent=silent)

    def leaderboard(
        self,
        test_data: Optional[Union[pd.DataFrame, str]] = None,
        silent: bool = False,
    ) -> pd.DataFrame:
        """Get model leaderboard.

        :param test_data: Optional test data for evaluation.
        :param silent: Whether to suppress output.
        :return: DataFrame with model performance.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(test_data, str):
            test_data = pd.read_csv(test_data)

        return self.predictor.leaderboard(data=test_data, silent=silent)

    def feature_importance(
        self,
        test_data: Union[pd.DataFrame, str],
        num_shuffle_sets: int = 5,
    ) -> pd.DataFrame:
        """Compute feature importance using permutation importance.

        :param test_data: Test data for importance calculation.
        :param num_shuffle_sets: Number of shuffle iterations.
        :return: DataFrame with feature importance scores.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(test_data, str):
            test_data = pd.read_csv(test_data)

        return self.predictor.feature_importance(
            data=test_data,
            num_shuffle_sets=num_shuffle_sets,
        )

    def get_model_best(self) -> str:
        """Get the name of the best model.

        :return: Name of the best performing model.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return self.predictor.get_model_best()

    def save(self, path: Optional[str] = None) -> str:
        """Save the predictor.

        :param path: Optional custom save path.
        :return: Path where the predictor was saved.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if path:
            self.predictor.save(path)
            return path
        return self.predictor.path

    @classmethod
    def load(cls, path: str) -> "AutoGluonTabularTrainer":
        """Load a saved predictor.

        :param path: Path to the saved predictor.
        :return: Loaded AutoGluonTabularTrainer instance.
        """
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError:
            raise ImportError(
                "AutoGluon is not installed. Install it with: pip install autogluon.tabular"
            )

        trainer = cls(label="")  # Placeholder
        trainer.predictor = TabularPredictor.load(path)
        trainer.label = trainer.predictor.label
        trainer._is_fitted = True
        return trainer


if __name__ == "__main__":
    # Example usage
    print("AutoGluonTabularTrainer")
    print("Usage: from src.automl import AutoGluonTabularTrainer")
