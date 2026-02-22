from typing import Any, Dict, Optional, Tuple, Union

import torch
from lightning import LightningModule
from torch import Tensor
from torchmetrics import MaxMetric, MeanMetric

from src.models.components.backbones.base_backbone import BaseGNNBackbone
from src.models.components.heads.base_head import BaseHead
from src.models.components.heads.multi_head import MultiHead


class GNNModule(LightningModule):
    """Generic GNN LightningModule.

    Combines a GNN backbone with one or more heads to form a complete model.
    Supports single-task and multi-task learning.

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

    Attributes:
        backbone: GNN backbone for generating node embeddings.
        head: Single head or MultiHead for predictions.
        optimizer: Optimizer (partial).
        scheduler: Learning rate scheduler (partial, optional).
    """

    def __init__(
        self,
        backbone: BaseGNNBackbone,
        head: Union[BaseHead, MultiHead],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        compile: bool = False,
    ) -> None:
        """Initialize GNNModule.

        :param backbone: The GNN backbone for node embedding.
        :param head: The prediction head(s).
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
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
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
        **kwargs,
    ) -> Union[Tensor, Dict[str, Tensor]]:
        """Forward pass.

        Args:
            x: Node features.
            edge_index: Edge indices.
            edge_attr: Edge features (optional).
            batch: Batch indices (optional).

        Returns:
            Predictions.
        """
        # Backbone: generate node embeddings
        node_emb = self.backbone(x, edge_index, edge_attr, batch)

        # Head: generate predictions
        return self.head(node_emb, batch=batch, edge_index=edge_index, **kwargs)

    def on_train_start(self) -> None:
        """Lightning hook called when training begins."""
        self.val_loss.reset()
        self.val_metric_best.reset()

        # Log model architecture details to MLflow
        self._log_model_info_to_mlflow()

    def model_step(
        self,
        batch: Any,
        stage: str = "train",
    ) -> Tuple[Tensor, Union[Tensor, Dict], Union[Tensor, Dict]]:
        """Single training/validation/test step.

        Parses batch structure based on PyG Data/Batch object.
        """
        x = batch.x
        edge_index = batch.edge_index
        edge_attr = getattr(batch, "edge_attr", None)
        batch_idx = getattr(batch, "batch", None)

        # Get mask based on stage
        mask = None
        if stage == "train" and hasattr(batch, "train_mask"):
            mask = batch.train_mask
        elif stage == "val" and hasattr(batch, "val_mask"):
            mask = batch.val_mask
        elif stage == "test" and hasattr(batch, "test_mask"):
            mask = batch.test_mask

        # Forward pass
        predictions = self.forward(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch_idx,
            mask=mask,
        )

        # Get targets
        targets = self._get_targets(batch, mask)

        # Compute loss
        if isinstance(self.head, MultiHead):
            loss, _ = self.head.compute_loss(predictions, targets)
        else:
            loss = self.head.compute_loss(predictions, targets)

        return loss, predictions, targets

    def _get_targets(
        self, batch: Any, mask: Optional[Tensor] = None
    ) -> Union[Tensor, Dict[str, Tensor]]:
        """Get targets based on task type."""
        if isinstance(self.head, MultiHead):
            targets = {}
            if hasattr(batch, "y"):
                y = batch.y
                if mask is not None:
                    y = y[mask]
                targets["node_cls"] = y
            if hasattr(batch, "edge_label"):
                targets["link_pred"] = batch.edge_label
            return targets
        else:
            y = batch.y
            # For node classification with mask
            if mask is not None and self.head.task_type == "node_classification":
                y = y[mask]
            # For graph classification, y might need squeezing
            if self.head.task_type == "graph_classification" and y.dim() > 1:
                y = y.squeeze(-1)
            return y

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        """Perform a single training step."""
        loss, preds, targets = self.model_step(batch, stage="train")

        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)

        # Log task-specific metrics
        if isinstance(self.head, MultiHead):
            metrics = self.head.compute_metrics(preds, targets)
            for task_name, task_metrics in metrics.items():
                for metric_name, value in task_metrics.items():
                    self.log(f"train/{task_name}/{metric_name}", value, on_epoch=True)
        else:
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
            experiment.log_param(run_id, "backbone/in_channels", self.backbone.in_channels)
            experiment.log_param(run_id, "backbone/hidden_channels", self.backbone.hidden_channels)
            experiment.log_param(run_id, "backbone/out_channels", self.backbone.out_channels)
            experiment.log_param(run_id, "backbone/num_layers", self.backbone.num_layers)
            experiment.log_param(run_id, "backbone/dropout", self.backbone.dropout)

            # Log head details
            if isinstance(self.head, MultiHead):
                experiment.log_param(run_id, "head/type", "MultiHead")
                experiment.log_param(run_id, "head/num_heads", len(self.head.heads))
                for name, head in self.head.heads.items():
                    experiment.log_param(run_id, f"head/{name}/type", type(head).__name__)
            else:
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
        """Perform a single validation step."""
        loss, preds, targets = self.model_step(batch, stage="val")

        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        if isinstance(self.head, MultiHead):
            metrics = self.head.compute_metrics(preds, targets)
            for task_name, task_metrics in metrics.items():
                for metric_name, value in task_metrics.items():
                    self.log(f"val/{task_name}/{metric_name}", value, on_epoch=True)
        else:
            metrics = self.head.compute_metrics(preds, targets)
            for name, value in metrics.items():
                self.log(f"val/{name}", value, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Lightning hook called when a validation epoch ends."""
        val_loss = self.val_loss.compute()
        self.val_metric_best(-val_loss)  # Negative because MaxMetric tracks maximum
        self.log("val/loss_best", -self.val_metric_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        """Perform a single test step."""
        loss, preds, targets = self.model_step(batch, stage="test")

        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)

        if isinstance(self.head, MultiHead):
            metrics = self.head.compute_metrics(preds, targets)
            for task_name, task_metrics in metrics.items():
                for metric_name, value in task_metrics.items():
                    self.log(f"test/{task_name}/{metric_name}", value, on_epoch=True)
        else:
            metrics = self.head.compute_metrics(preds, targets)
            for name, value in metrics.items():
                self.log(f"test/{name}", value, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook called at the beginning of fit, validate, test, or predict.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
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
    _ = GNNModule(None, None, None, None)
