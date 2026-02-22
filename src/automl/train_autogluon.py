"""AutoGluon training entry point.

This script provides a Hydra-based entry point for AutoGluon training,
parallel to src/train.py for Lightning-based training.

Example usage:
    python src/automl/train_autogluon.py
    python src/automl/train_autogluon.py automl.time_limit=300
    python src/automl/train_autogluon.py automl.presets=best_quality
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

import rootutils

# Setup root directory
root = rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)

log = logging.getLogger(__name__)


def train_autogluon(cfg: DictConfig) -> Dict[str, Any]:
    """Train with AutoGluon.

    :param cfg: Hydra configuration.
    :return: Dictionary of results.
    """
    from src.automl.autogluon_tabular import AutoGluonTabularTrainer

    log.info("Starting AutoGluon training...")
    log.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # Load data
    data_dir = Path(cfg.data.data_dir)
    train_path = data_dir / cfg.data.get("train_file", "train.csv")
    val_path = data_dir / cfg.data.get("val_file", "val.csv")
    test_path = data_dir / cfg.data.get("test_file", "test.csv")

    # Check if pre-split files exist, otherwise load full dataset
    if train_path.exists():
        log.info(f"Loading pre-split data from {data_dir}")
        train_data = pd.read_csv(train_path)
        val_data = pd.read_csv(val_path) if val_path.exists() else None
        test_data = pd.read_csv(test_path) if test_path.exists() else None
    else:
        # Load full dataset and split
        full_path = data_dir / cfg.data.get("full_file", "penguins.csv")
        log.info(f"Loading full dataset from {full_path}")
        df = pd.read_csv(full_path)
        df = df.dropna()

        # Split data
        from sklearn.model_selection import train_test_split

        label = cfg.automl.label
        train_val, test_data = train_test_split(
            df, test_size=0.15, random_state=42,
            stratify=df[label] if cfg.automl.problem_type in ["multiclass", "binary"] else None
        )
        train_data, val_data = train_test_split(
            train_val, test_size=0.176, random_state=42,
            stratify=train_val[label] if cfg.automl.problem_type in ["multiclass", "binary"] else None
        )

    log.info(f"Train samples: {len(train_data)}")
    if val_data is not None:
        log.info(f"Val samples: {len(val_data)}")
    if test_data is not None:
        log.info(f"Test samples: {len(test_data)}")

    # Create trainer from config
    trainer = hydra.utils.instantiate(cfg.automl)

    # Train
    trainer.fit(train_data, tuning_data=val_data)

    # Evaluate
    results = {}
    if test_data is not None:
        log.info("Evaluating on test set...")
        test_results = trainer.evaluate(test_data)
        results["test"] = test_results
        log.info(f"Test results: {test_results}")

        # Get leaderboard
        leaderboard = trainer.leaderboard(test_data, silent=True)
        log.info(f"Model leaderboard:\n{leaderboard}")

        # Get feature importance
        try:
            importance = trainer.feature_importance(test_data)
            log.info(f"Feature importance:\n{importance}")
            results["feature_importance"] = importance.to_dict()
        except Exception as e:
            log.warning(f"Could not compute feature importance: {e}")

    # Log to MLflow if configured
    if cfg.get("logger"):
        try:
            _log_to_mlflow(cfg, trainer, results)
        except Exception as e:
            log.warning(f"MLflow logging failed: {e}")

    log.info(f"Best model: {trainer.get_model_best()}")
    log.info(f"Model saved to: {trainer.save_path}")

    return results


def _log_to_mlflow(cfg: DictConfig, trainer: Any, results: Dict[str, Any]) -> None:
    """Log results to MLflow."""
    import mlflow

    # Set experiment
    experiment_name = cfg.logger.get("experiment_name", "autogluon")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=cfg.logger.get("run_name", "autogluon_run")):
        # Log parameters
        mlflow.log_params({
            "label": trainer.label,
            "problem_type": trainer.problem_type,
            "eval_metric": trainer.eval_metric,
            "time_limit": trainer.time_limit,
            "presets": trainer.presets,
        })

        # Log metrics
        if "test" in results:
            for metric_name, value in results["test"].items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"test/{metric_name}", value)

        # Log best model name
        mlflow.log_param("best_model", trainer.get_model_best())

        log.info("Results logged to MLflow")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="train_autogluon")
def main(cfg: DictConfig) -> None:
    """Main entry point for AutoGluon training."""
    train_autogluon(cfg)


if __name__ == "__main__":
    main()
