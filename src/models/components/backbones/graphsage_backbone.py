from typing import Optional

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import SAGEConv

from src.models.components.backbones.base_backbone import BaseGNNBackbone


class GraphSAGEBackbone(BaseGNNBackbone):
    """GraphSAGE backbone.

    Implementation based on Hamilton et al. (2017):
    "Inductive Representation Learning on Large Graphs".

    Supports mean aggregation.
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
        normalize: bool = True,
        project: bool = False,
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

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        # First layer
        self.convs.append(
            SAGEConv(in_channels, hidden_channels, normalize=normalize, project=project)
        )
        if use_batch_norm:
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(
                SAGEConv(
                    hidden_channels, hidden_channels, normalize=normalize, project=project
                )
            )
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_channels))

        # Last layer
        if num_layers > 1:
            self.convs.append(
                SAGEConv(
                    hidden_channels, out_channels, normalize=normalize, project=project
                )
            )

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

        x = self.convs[-1](x, edge_index)
        return x
