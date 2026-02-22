# LightningModule Template

Complete template for creating a new LightningModule.

## Python Implementation

```python
from typing import Any, Dict, Optional, Tuple, Union

import torch
from lightning import LightningModule
from torch import Tensor
from torchmetrics import MaxMetric, MeanMetric

from src.models.components.backbones.base_backbone import BaseGNNBackbone
from src.models.components.heads.base_head import BaseHead


class YourModule(LightningModule):
    """Your LightningModule description.

    Combines a backbone with a head for [your task].

    Attributes:
        backbone: Feature extraction network.
        head: Prediction head.
        optimizer: Optimizer (partial function).
        scheduler: Learning rate scheduler (partial function, optional).
    """

    def __init__(
        self,
        backbone: BaseGNNBackbone,
        head: BaseHead,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        compile: bool = False,
    ) -> None:
        """Initialize YourModule.

        :param backbone: The backbone for feature extraction.
        :param head: The prediction head.
        :param optimizer: The optimizer (partial).
        :param scheduler: The LR scheduler (partial, optional).
        :param compile: Whether to use torch.compile.
        """
        super().__init__()

        # Save hyperparameters (exclude instantiated modules)
        self.save_hyperparameters(logger=False, ignore=["backbone", "head"])

        self.backbone = backbone
        self.head = head

        # Loss and metrics
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_metric_best = MaxMetric()

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        """Forward pass.

        :param x: Input tensor.
        :return: Predictions.
        """
        embeddings = self.backbone(x, **kwargs)
        return self.head(embeddings, **kwargs)

    def on_train_start(self) -> None:
        """Reset metrics at training start."""
        self.val_loss.reset()
        self.val_metric_best.reset()

    def model_step(
        self, batch: Any, stage: str = "train"
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Perform a single model step.

        :param batch: Input batch.
        :param stage: Current stage (train/val/test).
        :return: Tuple of (loss, predictions, targets).
        """
        # Unpack batch - adjust based on your data format
        x, y = batch  # For simple (input, target) format
        # For PyG: x = batch.x, edge_index = batch.edge_index, y = batch.y

        # Forward pass
        predictions = self.forward(x)

        # Compute loss
        loss = self.head.compute_loss(predictions, y)

        return loss, predictions, y

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        """Training step.

        :param batch: Input batch.
        :param batch_idx: Batch index.
        :return: Loss tensor.
        """
        loss, preds, targets = self.model_step(batch, stage="train")

        # Update and log metrics
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)

        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"train/{name}", value, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        """Validation step.

        :param batch: Input batch.
        :param batch_idx: Batch index.
        """
        loss, preds, targets = self.model_step(batch, stage="val")

        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"val/{name}", value, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Track best validation metric."""
        val_loss = self.val_loss.compute()
        self.val_metric_best(-val_loss)  # Negative for MaxMetric
        self.log("val/loss_best", -self.val_metric_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        """Test step.

        :param batch: Input batch.
        :param batch_idx: Batch index.
        """
        loss, preds, targets = self.model_step(batch, stage="test")

        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)

        metrics = self.head.compute_metrics(preds, targets)
        for name, value in metrics.items():
            self.log(f"test/{name}", value, on_epoch=True, prog_bar=True)

    def setup(self, stage: str) -> None:
        """Setup hook for compilation.

        :param stage: Current stage.
        """
        if self.hparams.compile and stage == "fit":
            self.backbone = torch.compile(self.backbone)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and schedulers.

        :return: Optimizer config dictionary.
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
    _ = YourModule(None, None, None, None)
```

## Config Template (configs/model/your_model.yaml)

```yaml
_target_: src.models.your_module.YourModule

defaults:
  - backbone: your_backbone
  - head: your_head
  - _self_

optimizer:
  _target_: torch.optim.Adam
  _partial_: true
  lr: 0.001
  weight_decay: 0.0

scheduler:
  _target_: torch.optim.lr_scheduler.ReduceLROnPlateau
  _partial_: true
  mode: min
  factor: 0.1
  patience: 10

compile: false
```

## Patterns for Different Data Formats

### Standard PyTorch (x, y) batches

```python
def model_step(self, batch, stage):
    x, y = batch
    predictions = self.forward(x)
    loss = self.head.compute_loss(predictions, y)
    return loss, predictions, y
```

### PyTorch Geometric batches

```python
def model_step(self, batch, stage):
    x = batch.x
    edge_index = batch.edge_index
    y = batch.y
    batch_idx = getattr(batch, "batch", None)

    # Handle masks for node classification
    mask = getattr(batch, f"{stage}_mask", None)

    predictions = self.forward(x, edge_index=edge_index, batch=batch_idx)
    if mask is not None:
        predictions = predictions[mask]
        y = y[mask]

    loss = self.head.compute_loss(predictions, y)
    return loss, predictions, y
```

### Multi-modal data

```python
def model_step(self, batch, stage):
    images, text, labels = batch
    predictions = self.forward(images, text)
    loss = self.head.compute_loss(predictions, labels)
    return loss, predictions, labels
```
