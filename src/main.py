"""Main entry point for running a complete experiment (train + test).

Usage:
    # Run with default settings (MNIST + MLflow)
    python src/main.py

    # Run a specific experiment
    python src/main.py experiment=penguins_dnn

    # Override parameters
    python src/main.py experiment=penguins_dnn trainer.max_epochs=50 seed=123

    # Reproduce a previous experiment from its saved config
    python src/main.py --config-path=../experiments/2026-03-09_12-00-00 --config-name=config

Each run automatically:
    1. Saves the full resolved config to experiments/{timestamp}/config.yaml
    2. Trains the model
    3. Tests with the best checkpoint
    4. Logs everything to MLflow
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    log_test_metrics_to_mlflow,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


def save_resolved_config(cfg: DictConfig, output_dir: str) -> None:
    """Save the fully resolved config to the experiment output directory.

    This saved config can be used to reproduce the experiment exactly:
        python src/main.py --config-path=../experiments/<run_dir> --config-name=config
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config_path = output_path / "config.yaml"
    resolved = OmegaConf.to_yaml(cfg, resolve=True)
    config_path.write_text(resolved, encoding="utf-8")
    log.info(f"Saved resolved config to {config_path}")


@task_wrapper
def run_experiment(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run a complete experiment: train + test.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # Save the fully resolved config for reproducibility
    save_resolved_config(cfg, cfg.paths.output_dir)

    # Set seed for reproducibility
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    # ---- Training ----
    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    # ---- Testing ----
    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        # weights_only=False needed for PyTorch 2.6+ compatibility with Lightning checkpoints
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
        log.info(f"Best ckpt path: {ckpt_path}")

        # Log test metrics to MLflow
        if logger:
            log_test_metrics_to_mlflow(trainer, trainer.callback_metrics)

    test_metrics = trainer.callback_metrics

    # Merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    # Print summary
    log.info("=" * 60)
    log.info("EXPERIMENT COMPLETE")
    log.info(f"Output dir: {cfg.paths.output_dir}")
    log.info(f"Config saved to: {cfg.paths.output_dir}/config.yaml")
    if cfg.get("test") and ckpt_path:
        log.info(f"Best checkpoint: {ckpt_path}")
    for k, v in metric_dict.items():
        log.info(f"  {k}: {v}")
    log.info("=" * 60)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="main.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for running experiments.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # Apply extra utilities (e.g. print config tree, enforce tags)
    extras(cfg)

    # Run the experiment
    metric_dict, _ = run_experiment(cfg)

    # Safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    return metric_value


if __name__ == "__main__":
    main()
