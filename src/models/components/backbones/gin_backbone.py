from typing import Optional

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GINConv

from src.models.components.backbones.base_backbone import BaseGNNBackbone


class GINBackbone(BaseGNNBackbone):
    """Graph Isomorphism Network backbone.

    Implementation based on Xu et al. (2019):
    "How Powerful are Graph Neural Networks?".

    Uses MLP for message transformation.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_batch_norm: bool = True,
        train_eps: bool = False,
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
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        # First layer
        mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.convs.append(GINConv(mlp, train_eps=train_eps))
        if use_batch_norm:
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Middle layers
        for _ in range(num_layers - 2):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(mlp, train_eps=train_eps))
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Last layer
        if num_layers > 1:
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels),
            )
            self.convs.append(GINConv(mlp, train_eps=train_eps))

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
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x
