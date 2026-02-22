from typing import Optional

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv

from src.models.components.backbones.base_backbone import BaseGNNBackbone


class GCNBackbone(BaseGNNBackbone):
    """Graph Convolutional Network backbone.

    Implementation based on Kipf & Welling (2017):
    "Semi-Supervised Classification with Graph Convolutional Networks".

    Supports multi-layer stacking with BatchNorm and Dropout.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
        activation: str = "relu",
        **kwargs,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.use_batch_norm = use_batch_norm
        self.activation = self._get_activation(activation)

        # Build GCN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        # First layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        if use_batch_norm:
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Last layer
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, out_channels))

    def _get_activation(self, activation: str):
        activations = {
            "relu": F.relu,
            "elu": F.elu,
            "leaky_relu": F.leaky_relu,
            "gelu": F.gelu,
        }
        return activations.get(activation, F.relu)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Last layer without activation and dropout
        x = self.convs[-1](x, edge_index)
        return x
