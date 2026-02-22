from typing import Optional

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv

from src.models.components.backbones.base_backbone import BaseGNNBackbone


class GATBackbone(BaseGNNBackbone):
    """Graph Attention Network backbone.

    Implementation based on Velickovic et al. (2018):
    "Graph Attention Networks".

    Supports multi-head attention mechanism.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        heads: int = 8,
        concat: bool = True,
        negative_slope: float = 0.2,
        use_batch_norm: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.heads = heads
        self.concat = concat
        self.use_batch_norm = use_batch_norm

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        # First layer
        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=concat,
                dropout=dropout,
                negative_slope=negative_slope,
            )
        )
        hidden_dim = hidden_channels * heads if concat else hidden_channels
        if use_batch_norm:
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(
                    hidden_dim,
                    hidden_channels,
                    heads=heads,
                    concat=concat,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Last layer (usually without concat)
        if num_layers > 1:
            self.convs.append(
                GATConv(
                    hidden_dim,
                    out_channels,
                    heads=1,
                    concat=False,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )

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
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x
