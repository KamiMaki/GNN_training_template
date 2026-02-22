"""Classification head for tabular data."""

from typing import Any, Dict, Optional

import hydra
import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from src.models.components.heads.base_head import BaseHead

ACTIVATIONS = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class TabularClassificationHead(BaseHead):
    """Classification head for tabular data.

    Transforms embeddings from a tabular backbone into class predictions.
    Supports multi-layer MLP with optional dropout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        loss_fn: Optional[nn.Module] = None,
        activation: str = "relu",
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Initialize TabularClassificationHead.

        :param in_channels: Input embedding dimension.
        :param out_channels: Number of classes.
        :param hidden_channels: Hidden layer dimension (default: in_channels).
        :param num_layers: Number of MLP layers.
        :param dropout: Dropout rate.
        :param loss_fn: Loss function (default: CrossEntropyLoss).
        :param activation: Activation function name (default: relu).
        :param metrics: Custom metrics config dict for Hydra instantiation.
        """
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            task_type="tabular_classification",
        )

        self.dropout = dropout
        hidden_channels = hidden_channels or in_channels
        act_cls = ACTIVATIONS.get(activation, nn.ReLU)

        if num_layers == 1:
            self.mlp = nn.Linear(in_channels, out_channels)
        else:
            layers = []
            layers.append(nn.Linear(in_channels, hidden_channels))
            layers.append(act_cls())
            layers.append(nn.Dropout(dropout))

            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_channels, hidden_channels))
                layers.append(act_cls())
                layers.append(nn.Dropout(dropout))

            layers.append(nn.Linear(hidden_channels, out_channels))
            self.mlp = nn.Sequential(*layers)

        # Loss function (configurable via Hydra)
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()

        # Metrics (configurable via Hydra)
        if metrics is not None:
            self.custom_metrics = nn.ModuleDict({
                name: hydra.utils.instantiate(cfg) for name, cfg in metrics.items()
            })
        else:
            self.accuracy = MulticlassAccuracy(num_classes=out_channels)
            self.f1 = MulticlassF1Score(num_classes=out_channels, average="macro")

    def forward(
        self,
        x: Tensor,
        batch: Optional[Tensor] = None,
        edge_index: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """Forward pass.

        :param x: Embeddings [batch_size, in_channels].
        :return: Logits [batch_size, num_classes].
        """
        return self.mlp(x)

    def compute_loss(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Tensor:
        """Compute cross-entropy loss.

        :param predictions: Logits [batch_size, num_classes].
        :param targets: Class labels [batch_size].
        :return: Scalar loss.
        """
        return self.loss_fn(predictions, targets)

    def compute_metrics(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Dict[str, Any]:
        """Compute accuracy and F1 metrics.

        :param predictions: Logits [batch_size, num_classes].
        :param targets: Class labels [batch_size].
        :return: Dict of metric values.
        """
        preds = torch.argmax(predictions, dim=-1)
        device = predictions.device
        if hasattr(self, "custom_metrics"):
            results = {}
            for name, metric in self.custom_metrics.items():
                metric = metric.to(device)
                results[name] = metric(preds, targets)
            return results
        self.accuracy = self.accuracy.to(device)
        self.f1 = self.f1.to(device)
        return {
            "accuracy": self.accuracy(preds, targets),
            "f1": self.f1(preds, targets),
        }
