from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch.nn as nn
from torch import Tensor


class BaseHead(nn.Module, ABC):
    """Abstract base class for prediction heads.

    Heads transform backbone embeddings into task-specific predictions.

    Attributes:
        in_channels: Input embedding dimension (from backbone).
        out_channels: Output dimension (prediction target).
        task_type: Task type identifier.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        task_type: str = "classification",
        **kwargs,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.task_type = task_type

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        batch: Optional[Tensor] = None,
        edge_index: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """Forward pass.

        Args:
            x: Node embeddings [num_nodes, in_channels].
            batch: Batch indices (for graph-level tasks).
            edge_index: Edge indices (for edge-level tasks).

        Returns:
            Predictions.
        """
        pass

    @abstractmethod
    def compute_loss(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Tensor:
        """Compute loss."""
        pass

    @abstractmethod
    def compute_metrics(
        self,
        predictions: Tensor,
        targets: Tensor,
        **kwargs,
    ) -> Dict[str, Any]:
        """Compute evaluation metrics."""
        pass
