from typing import Any, Dict, Optional

import hydra
import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

from src.models.components.heads.base_head import BaseHead

ACTIVATIONS = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class LinkPredictionHead(BaseHead):
    """Link prediction head.

    Predicts whether edges exist between node pairs.
    Supports multiple decode methods: dot product, MLP, bilinear.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        decode_type: str = "dot",
        dropout: float = 0.0,
        loss_fn: Optional[nn.Module] = None,
        activation: str = "relu",
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=1,
            task_type="link_prediction",
        )

        self.decode_type = decode_type
        hidden_channels = hidden_channels or in_channels
        act_cls = ACTIVATIONS.get(activation, nn.ReLU)

        if decode_type == "mlp":
            self.decoder = nn.Sequential(
                nn.Linear(in_channels * 2, hidden_channels),
                act_cls(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, 1),
            )
        elif decode_type == "bilinear":
            self.decoder = nn.Bilinear(in_channels, in_channels, 1)
        # dot product doesn't need extra parameters

        # Loss function (configurable via Hydra)
        self.loss_fn = loss_fn if loss_fn is not None else nn.BCEWithLogitsLoss()

        # Metrics (configurable via Hydra)
        if metrics is not None:
            self.custom_metrics = nn.ModuleDict({
                name: hydra.utils.instantiate(cfg) for name, cfg in metrics.items()
            })
        else:
            self.accuracy = BinaryAccuracy()
            self.auc = BinaryAUROC()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """Forward pass.

        Args:
            x: Node embeddings [num_nodes, in_channels].
            edge_index: Edge indices to predict [2, num_edges].

        Returns:
            Edge existence logits [num_edges].
        """
        src, dst = edge_index
        src_emb = x[src]
        dst_emb = x[dst]

        if self.decode_type == "dot":
            return (src_emb * dst_emb).sum(dim=-1)
        elif self.decode_type == "mlp":
            edge_emb = torch.cat([src_emb, dst_emb], dim=-1)
            return self.decoder(edge_emb).squeeze(-1)
        elif self.decode_type == "bilinear":
            return self.decoder(src_emb, dst_emb).squeeze(-1)

    def compute_loss(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Tensor:
        return self.loss_fn(predictions, targets.float())

    def compute_metrics(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Dict[str, Any]:
        probs = torch.sigmoid(predictions)
        device = predictions.device
        if hasattr(self, "custom_metrics"):
            results = {}
            for name, metric in self.custom_metrics.items():
                metric = metric.to(device)
                results[name] = metric(probs, targets)
            return results
        self.accuracy = self.accuracy.to(device)
        self.auc = self.auc.to(device)
        return {
            "accuracy": self.accuracy(probs, targets),
            "auc": self.auc(probs, targets),
        }
