from typing import Any, Dict, Optional

import hydra
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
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


class GraphClassificationHead(BaseHead):
    """Graph classification head.

    Aggregates node embeddings into graph-level representations via pooling,
    then performs classification.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        num_layers: int = 2,
        dropout: float = 0.5,
        pooling: str = "mean",
        loss_fn: Optional[nn.Module] = None,
        activation: str = "relu",
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            task_type="graph_classification",
        )

        self.pooling = self._get_pooling(pooling)
        hidden_channels = hidden_channels or in_channels
        act_cls = ACTIVATIONS.get(activation, nn.ReLU)

        # Classification MLP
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

    def _get_pooling(self, pooling: str):
        pooling_map = {
            "mean": global_mean_pool,
            "max": global_max_pool,
            "add": global_add_pool,
            "sum": global_add_pool,
        }
        return pooling_map.get(pooling, global_mean_pool)

    def forward(
        self,
        x: Tensor,
        batch: Tensor,
        edge_index: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """Forward pass.

        Args:
            x: Node embeddings [num_nodes, in_channels].
            batch: Batch indices [num_nodes].

        Returns:
            logits [batch_size, num_classes].
        """
        # Pool to graph-level embeddings
        graph_emb = self.pooling(x, batch)
        logits = self.mlp(graph_emb)
        return logits

    def compute_loss(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Tensor:
        return self.loss_fn(predictions, targets)

    def compute_metrics(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Dict[str, Any]:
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
