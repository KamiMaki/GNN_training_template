from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.models.components.heads.base_head import BaseHead


class MultiHead(nn.Module):
    """Multi-head wrapper for multi-task learning.

    Combines multiple heads and computes weighted total loss.

    Example:
        >>> heads = {
        ...     "node_cls": NodeClassificationHead(...),
        ...     "link_pred": LinkPredictionHead(...),
        ... }
        >>> multi_head = MultiHead(heads, loss_weights={"node_cls": 1.0, "link_pred": 0.5})
    """

    def __init__(
        self,
        heads: Dict[str, BaseHead],
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.heads = nn.ModuleDict(heads)
        self.loss_weights = loss_weights or {k: 1.0 for k in heads}

    def forward(
        self,
        x: Tensor,
        batch: Optional[Tensor] = None,
        edge_index: Optional[Tensor] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        """Return predictions from all heads."""
        outputs = {}
        for name, head in self.heads.items():
            head_kwargs = kwargs.get(name, {})
            outputs[name] = head(x, batch=batch, edge_index=edge_index, **head_kwargs)
        return outputs

    def compute_loss(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        **kwargs,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Compute weighted total loss."""
        losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)

        for name, head in self.heads.items():
            if name in predictions and name in targets:
                loss = head.compute_loss(predictions[name], targets[name])
                losses[name] = loss
                total_loss = total_loss + self.loss_weights[name] * loss

        return total_loss, losses

    def compute_metrics(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        **kwargs,
    ) -> Dict[str, Dict[str, Any]]:
        """Compute metrics for all heads."""
        metrics = {}
        for name, head in self.heads.items():
            if name in predictions and name in targets:
                metrics[name] = head.compute_metrics(predictions[name], targets[name])
        return metrics
