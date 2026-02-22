from abc import ABC, abstractmethod
from typing import Optional

import torch.nn as nn
from torch import Tensor


class BaseGNNBackbone(nn.Module, ABC):
    """Abstract base class for GNN backbones.

    All GNN backbones must implement this interface to ensure compatibility
    with any head module.

    Attributes:
        in_channels: Input feature dimension.
        hidden_channels: Hidden layer dimension.
        out_channels: Output embedding dimension.
        num_layers: Number of GNN layers.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass to generate node embeddings.

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            edge_attr: Edge features [num_edges, edge_dim] (optional).
            batch: Batch indices [num_nodes] (for graph-level tasks).

        Returns:
            Node embeddings [num_nodes, out_channels].
        """
        pass

    @property
    def output_dim(self) -> int:
        """Return output embedding dimension."""
        return self.out_channels

    def reset_parameters(self) -> None:
        """Reset all learnable parameters."""
        for module in self.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
