# Head Template

Complete template for creating a new prediction head component.

## Python Implementation

```python
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torchmetrics import Accuracy, F1Score

from src.models.components.heads.base_head import BaseHead


class YourHead(BaseHead):
    """Your head description.

    Prediction head for [your task type].

    Attributes:
        in_channels: Number of input features from backbone.
        out_channels: Number of output classes/values.
        task_type: Type of task (e.g., "classification", "regression").
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        """Initialize YourHead.

        :param in_channels: Number of input features.
        :param out_channels: Number of output classes/values.
        :param hidden_channels: Hidden layer size (optional).
        :param dropout: Dropout probability.
        """
        super().__init__(in_channels, out_channels)

        self._task_type = "classification"  # or "regression"

        # Build prediction layers
        if hidden_channels:
            self.predictor = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.predictor = nn.Linear(in_channels, out_channels)

        # Loss function
        self.loss_fn = nn.CrossEntropyLoss()  # or nn.MSELoss() for regression

        # Metrics
        self.accuracy = Accuracy(task="multiclass", num_classes=out_channels)
        self.f1 = F1Score(task="multiclass", num_classes=out_channels, average="macro")

    @property
    def task_type(self) -> str:
        """Return the task type."""
        return self._task_type

    def forward(
        self,
        x: Tensor,
        batch: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """Forward pass.

        :param x: Input embeddings [num_nodes, in_channels].
        :param batch: Batch indices (for graph-level tasks).
        :param mask: Node mask (for node-level tasks).
        :return: Predictions [num_nodes or num_graphs, out_channels].
        """
        # Apply mask if provided (for node classification)
        if mask is not None:
            x = x[mask]

        return self.predictor(x)

    def compute_loss(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute loss.

        :param predictions: Model predictions.
        :param targets: Ground truth labels.
        :return: Loss value.
        """
        return self.loss_fn(predictions, targets)

    def compute_metrics(
        self, predictions: Tensor, targets: Tensor
    ) -> Dict[str, Tensor]:
        """Compute metrics.

        :param predictions: Model predictions.
        :param targets: Ground truth labels.
        :return: Dictionary of metric values.
        """
        preds = predictions.argmax(dim=-1)
        return {
            "accuracy": self.accuracy(preds, targets),
            "f1": self.f1(preds, targets),
        }


if __name__ == "__main__":
    # Quick test
    head = YourHead(in_channels=64, out_channels=10)
    x = torch.randn(32, 64)
    targets = torch.randint(0, 10, (32,))

    preds = head(x)
    loss = head.compute_loss(preds, targets)
    metrics = head.compute_metrics(preds, targets)

    print(f"Predictions shape: {preds.shape}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    print("Test passed!")
```

## Config Template (configs/model/head/your_head.yaml)

```yaml
_target_: src.models.components.heads.your_head.YourHead
in_channels: ${model.backbone.out_channels}
out_channels: ${data.num_classes}
hidden_channels: null
dropout: 0.0
```

## Base Class Reference

```python
class BaseHead(nn.Module, ABC):
    """Abstract base class for prediction heads."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    @property
    @abstractmethod
    def task_type(self) -> str:
        pass

    @abstractmethod
    def forward(self, x: Tensor, **kwargs) -> Tensor:
        pass

    @abstractmethod
    def compute_loss(self, predictions: Tensor, targets: Tensor) -> Tensor:
        pass

    @abstractmethod
    def compute_metrics(
        self, predictions: Tensor, targets: Tensor
    ) -> Dict[str, Tensor]:
        pass
```

## Task-Specific Patterns

### Classification Head

```python
self.loss_fn = nn.CrossEntropyLoss()
self.accuracy = Accuracy(task="multiclass", num_classes=out_channels)
```

### Regression Head

```python
self.loss_fn = nn.MSELoss()
from torchmetrics import MeanAbsoluteError, MeanSquaredError
self.mae = MeanAbsoluteError()
self.mse = MeanSquaredError()
```

### Graph-Level Head (with pooling)

```python
from torch_geometric.nn import global_mean_pool

def forward(self, x: Tensor, batch: Optional[Tensor] = None, **kwargs) -> Tensor:
    if batch is not None:
        x = global_mean_pool(x, batch)
    return self.predictor(x)
```
