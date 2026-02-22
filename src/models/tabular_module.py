"""Tabular DNN LightningModule for classification and regression tasks."""

from typing import Any, Dict, Optional, Tuple, Union

import torch
from lightning import LightningModule
from torch import Tensor
from torchmetrics import MaxMetric, MeanMetric

from src.models.components.backbones.tabular_mlp_backbone import TabularMLPBackbone
from src.models.components.heads.base_head import BaseHead


class TabularDNNModule(LightningModule):
    """LightningModule for tabular DNN.

    Combines a TabularMLPBackbone with a classification or regression head.
    Follows the same pattern as GNNModule for consistency.

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```
    """

    def __init__(
        self,
        backbone: TabularMLPBackbone,
        head: BaseHead,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        compile: bool = False,
    ) -> None:
        """Initialize TabularDNNModule.

        :param backbone: The tabular backbone for feature embedding.
        :param head: The prediction head (classification or regression).
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler (optional).
        :param compile: Whether to use torch.compile for optimization.
        """
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=["backbone", "head"])

        self.backbone = backbone
        self.head = head

        # Metrics
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_metric_best = MaxMetric()

    def forward(
        self,
        x_numerical: Tensor,
        x_categorical: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """Forward pass.

        :param x_numerical: Numerical features [batch, num_features].
        :param x_categorical: Dict of categorical features.
        :return: Predictions.
        """
        embeddings = self.backbone(x_numerical, x_categorical)
        return self.head(embeddings)

    def on_train_start(self) -> None:
        """Lightning hook called when training begins."""
        self.val_loss.reset()
        self.val_metric_best.reset()

        # Log model architecture details to MLflow
        self._log_model_info_to_mlflow()

    def model_step(
        self,
        batch: Tuple[Tensor, Dict[str, Tensor], Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Single training/validation/test step.

        :param batch: Tuple of (numerical_data, categorical_data, targets).
        :return: Tuple of (loss, predictions, targets).
        """
        x_numerical, x_categorical, targets = batch
        predictions = self.forward(x_numerical, x_categorical)
        loss = self.head.compute_loss(predictions, targets)
        return loss, predictions, targets

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        """Perform a single training step.

        :param batch: Batch of data.
        :param batch_idx: Index of the batch.
        :return: Loss value.
        """
        loss, preds, targets = self.model_step(batch)

        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)

        # Log task-specific metrics
        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"train/{name}", value, on_epoch=True, prog_bar=True)

        return loss

    def on_train_epoch_end(self) -> None:
        """Lightning hook called when a training epoch ends."""
        # Log learning rate
        if self.trainer.optimizers:
            for i, opt in enumerate(self.trainer.optimizers):
                for j, pg in enumerate(opt.param_groups):
                    self.log(f"lr/group_{i}_{j}", pg["lr"], on_epoch=True)

    def _log_model_info_to_mlflow(self) -> None:
        """Log detailed model information to MLflow at training start."""
        if not self.logger:
            return

        try:
            # Try to get MLflow logger
            mlflow_logger = None
            loggers = self.logger if isinstance(self.logger, list) else [self.logger]
            for logger in loggers:
                if hasattr(logger, "experiment") and hasattr(logger.experiment, "log_param"):
                    mlflow_logger = logger
                    break

            if mlflow_logger is None:
                return

            experiment = mlflow_logger.experiment
            run_id = mlflow_logger.run_id

            # Log backbone details
            experiment.log_param(run_id, "backbone/type", type(self.backbone).__name__)
            experiment.log_param(run_id, "backbone/numerical_dim", self.backbone.numerical_dim)
            experiment.log_param(run_id, "backbone/hidden_channels", self.backbone.hidden_channels)
            experiment.log_param(run_id, "backbone/out_channels", self.backbone.out_channels)
            experiment.log_param(run_id, "backbone/num_layers", self.backbone.num_layers)
            experiment.log_param(run_id, "backbone/dropout", self.backbone.dropout)

            # Log head details
            experiment.log_param(run_id, "head/type", type(self.head).__name__)
            experiment.log_param(run_id, "head/in_channels", self.head.in_channels)
            experiment.log_param(run_id, "head/out_channels", self.head.out_channels)
            experiment.log_param(run_id, "head/task_type", self.head.task_type)

            # Log loss function
            if hasattr(self.head, "loss_fn"):
                experiment.log_param(run_id, "loss/type", type(self.head.loss_fn).__name__)

        except Exception:
            pass  # Silently fail if MLflow logging doesn't work

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        """Perform a single validation step.

        :param batch: Batch of data.
        :param batch_idx: Index of the batch.
        """
        loss, preds, targets = self.model_step(batch)

        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"val/{name}", value, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Lightning hook called when a validation epoch ends."""
        val_loss = self.val_loss.compute()
        self.val_metric_best(-val_loss)  # Negative because MaxMetric tracks maximum
        self.log("val/loss_best", -self.val_metric_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        """Perform a single test step.

        :param batch: Batch of data.
        :param batch_idx: Index of the batch.
        """
        loss, preds, targets = self.model_step(batch)

        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)

        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"test/{name}", value, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook called at the beginning of fit, validate, test, or predict.

        :param stage: Either "fit", "validate", "test", or "predict".
        """
        if self.hparams.compile and stage == "fit":
            self.backbone = torch.compile(self.backbone)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers.

        :return: A dict containing the configured optimizers and LR schedulers.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


if __name__ == "__main__":
    from src.models.components.heads.tabular_classification_head import TabularClassificationHead

    backbone = TabularMLPBackbone(
        numerical_dim=4,
        categorical_dims={"island": 3, "sex": 2},
        hidden_channels=128,
        out_channels=64,
    )
    head = TabularClassificationHead(in_channels=64, out_channels=3)
    model = TabularDNNModule(
        backbone=backbone,
        head=head,
        optimizer=torch.optim.Adam,
    )
    print(model)
