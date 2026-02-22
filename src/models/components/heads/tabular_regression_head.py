"""Regression head for tabular data."""

from typing import Any, Dict, Optional

import hydra
import torch.nn as nn
from torch import Tensor
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from src.models.components.heads.base_head import BaseHead

ACTIVATIONS = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class TabularRegressionHead(BaseHead):
    """Regression head for tabular data.

    Transforms embeddings from a tabular backbone into continuous predictions.
    Supports multi-layer MLP with optional dropout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        hidden_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        loss_fn: Optional[nn.Module] = None,
        activation: str = "relu",
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Initialize TabularRegressionHead.

        :param in_channels: Input embedding dimension.
        :param out_channels: Output dimension (usually 1 for single regression).
        :param hidden_channels: Hidden layer dimension (default: in_channels).
        :param num_layers: Number of MLP layers.
        :param dropout: Dropout rate.
        :param loss_fn: Loss function (default: MSELoss).
        :param activation: Activation function name (default: relu).
        :param metrics: Custom metrics config dict for Hydra instantiation.
        """
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            task_type="tabular_regression",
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
        self.loss_fn = loss_fn if loss_fn is not None else nn.MSELoss()

        # Metrics (configurable via Hydra)
        if metrics is not None:
            self.custom_metrics = nn.ModuleDict({
                name: hydra.utils.instantiate(cfg) for name, cfg in metrics.items()
            })
        else:
            self.mse = MeanSquaredError()
            self.mae = MeanAbsoluteError()
            self.r2 = R2Score()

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
        :return: Predictions [batch_size, out_channels].
        """
        return self.mlp(x).squeeze(-1)

    def compute_loss(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Tensor:
        """Compute MSE loss.

        :param predictions: Predictions [batch_size].
        :param targets: Target values [batch_size].
        :return: Scalar loss.
        """
        return self.loss_fn(predictions, targets)

    def compute_metrics(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Dict[str, Any]:
        """Compute MSE, MAE, and R2 metrics.

        :param predictions: Predictions [batch_size].
        :param targets: Target values [batch_size].
        :return: Dict of metric values.
        """
        device = predictions.device
        if hasattr(self, "custom_metrics"):
            results = {}
            for name, metric in self.custom_metrics.items():
                metric = metric.to(device)
                results[name] = metric(predictions, targets)
            return results
        self.mse = self.mse.to(device)
        self.mae = self.mae.to(device)
        self.r2 = self.r2.to(device)
        return {
            "mse": self.mse(predictions, targets),
            "mae": self.mae(predictions, targets),
            "r2": self.r2(predictions, targets),
        }
