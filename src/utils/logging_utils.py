from typing import Any, Dict

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def _flatten_dict(d: Dict, parent_key: str = "", sep: str = "/") -> Dict:
    """Flatten a nested dictionary with path-like keys."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


@rank_zero_only
def log_hyperparameters(object_dict: Dict[str, Any]) -> None:
    """Controls which config parts are saved by Lightning loggers.

    Additionally saves:
        - Number of model parameters
        - Full flattened config for MLflow compatibility
        - Model architecture details

    :param object_dict: A dictionary containing the following objects:
        - `"cfg"`: A DictConfig object containing the main config.
        - `"model"`: The Lightning model.
        - `"trainer"`: The Lightning trainer.
    """
    hparams = {}

    cfg = OmegaConf.to_container(object_dict["cfg"], resolve=True)
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    # ========== Core Configuration ==========
    hparams["model"] = cfg["model"]
    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    # ========== Model Parameters ==========
    hparams["model/params/total"] = sum(p.numel() for p in model.parameters())
    hparams["model/params/trainable"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams["model/params/non_trainable"] = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    # ========== Optional Config Sections ==========
    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    # ========== Run Metadata ==========
    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # ========== Send to all loggers ==========
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)

    # ========== MLflow-specific enhanced logging ==========
    _log_to_mlflow(trainer, cfg, model)


def _log_to_mlflow(trainer, cfg: Dict, model) -> None:
    """Log additional details specifically for MLflow."""
    try:
        import mlflow
    except ImportError:
        return

    # Check if MLflow logger is being used
    mlflow_logger = None
    for logger in trainer.loggers:
        if hasattr(logger, "experiment") and hasattr(logger.experiment, "log_param"):
            mlflow_logger = logger
            break

    if mlflow_logger is None:
        return

    try:
        # Get MLflow client
        experiment = mlflow_logger.experiment

        # ========== Log flattened config as individual parameters ==========
        flat_config = _flatten_dict(cfg)
        for key, value in flat_config.items():
            # Skip None values and complex objects
            if value is not None and not isinstance(value, (list, dict)):
                try:
                    # MLflow params must be strings, numbers, or booleans
                    if isinstance(value, (str, int, float, bool)):
                        experiment.log_param(mlflow_logger.run_id, key, value)
                except Exception:
                    pass  # Skip params that can't be logged

        # ========== Log model architecture as text ==========
        model_summary = str(model)
        experiment.log_text(mlflow_logger.run_id, model_summary, "model_architecture.txt")

        # ========== Log full config as YAML artifact ==========
        config_yaml = OmegaConf.to_yaml(OmegaConf.create(cfg))
        experiment.log_text(mlflow_logger.run_id, config_yaml, "config.yaml")

        # ========== Log backbone and head details for GNN models ==========
        if hasattr(model, "backbone"):
            backbone_info = {
                "type": type(model.backbone).__name__,
                "in_channels": getattr(model.backbone, "in_channels", None),
                "hidden_channels": getattr(model.backbone, "hidden_channels", None),
                "out_channels": getattr(model.backbone, "out_channels", None),
                "num_layers": getattr(model.backbone, "num_layers", None),
                "dropout": getattr(model.backbone, "dropout", None),
            }
            for key, value in backbone_info.items():
                if value is not None:
                    experiment.log_param(mlflow_logger.run_id, f"backbone/{key}", value)

        if hasattr(model, "head"):
            head_info = {
                "type": type(model.head).__name__,
                "in_channels": getattr(model.head, "in_channels", None),
                "out_channels": getattr(model.head, "out_channels", None),
                "task_type": getattr(model.head, "task_type", None),
            }
            for key, value in head_info.items():
                if value is not None:
                    experiment.log_param(mlflow_logger.run_id, f"head/{key}", value)

        log.info("MLflow: Enhanced logging completed successfully")

    except Exception as e:
        log.warning(f"MLflow enhanced logging failed: {e}")


@rank_zero_only
def log_test_metrics_to_mlflow(trainer, metrics: Dict[str, Any]) -> None:
    """Log test metrics to MLflow with 'test/' prefix.

    :param trainer: The Lightning trainer.
    :param metrics: Dictionary of test metrics.
    """
    try:
        import mlflow
    except ImportError:
        return

    mlflow_logger = None
    for logger in trainer.loggers:
        if hasattr(logger, "experiment") and hasattr(logger.experiment, "log_metric"):
            mlflow_logger = logger
            break

    if mlflow_logger is None:
        return

    try:
        experiment = mlflow_logger.experiment
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                experiment.log_metric(mlflow_logger.run_id, key, value)
            elif hasattr(value, "item"):  # torch.Tensor
                experiment.log_metric(mlflow_logger.run_id, key, value.item())

        log.info("MLflow: Test metrics logged successfully")
    except Exception as e:
        log.warning(f"MLflow test metrics logging failed: {e}")
