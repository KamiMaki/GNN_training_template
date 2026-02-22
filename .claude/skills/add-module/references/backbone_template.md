# Backbone Template

Complete template for creating a new backbone (feature extractor) component.

## Python Implementation

```python
from typing import Optional

import torch
from torch import Tensor, nn

from src.models.components.backbones.base_backbone import BaseGNNBackbone


class YourBackbone(BaseGNNBackbone):
    """Your backbone description.

    Brief explanation of the architecture and its key properties.

    Attributes:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        num_layers: Number of layers.
        dropout: Dropout probability.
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
        """Initialize YourBackbone.

        :param in_channels: Number of input features.
        :param hidden_channels: Number of hidden features.
        :param out_channels: Number of output features.
        :param num_layers: Number of layers.
        :param dropout: Dropout probability.
        """
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First layer
        self.layers.append(
            # Your layer type here, e.g.:
            nn.Linear(in_channels, hidden_channels)
        )
        self.norms.append(nn.BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_channels, hidden_channels))
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        # Output layer
        self.layers.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass.

        :param x: Node features [num_nodes, in_channels].
        :param edge_index: Edge indices [2, num_edges].
        :param edge_attr: Edge features (optional).
        :param batch: Batch indices (optional).
        :return: Node embeddings [num_nodes, out_channels].
        """
        for i, (layer, norm) in enumerate(zip(self.layers[:-1], self.norms)):
            x = layer(x)  # For GNN layers: layer(x, edge_index)
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)

        # Final layer without activation
        x = self.layers[-1](x)

        return x


if __name__ == "__main__":
    # Quick test
    backbone = YourBackbone(
        in_channels=16,
        hidden_channels=32,
        out_channels=32,
        num_layers=2,
    )
    x = torch.randn(10, 16)
    edge_index = torch.randint(0, 10, (2, 20))
    out = backbone(x, edge_index)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (10, 32)
    print("Test passed!")
```

## Config Template (configs/model/backbone/your_backbone.yaml)

```yaml
_target_: src.models.components.backbones.your_backbone.YourBackbone
in_channels: ${data.num_features}
hidden_channels: 64
out_channels: 64
num_layers: 2
dropout: 0.5
```

## GNN-Specific Patterns

For Graph Neural Networks, use PyG layers:

```python
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

# In __init__:
self.layers.append(GCNConv(in_channels, hidden_channels))

# In forward:
x = layer(x, edge_index)  # GNN layers need edge_index
```

## Base Class Reference

```python
class BaseGNNBackbone(nn.Module, ABC):
    """Abstract base class for GNN backbones."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout_rate = dropout

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        pass
```
