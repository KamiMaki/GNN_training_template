"""Tabular MLP Backbone with categorical embeddings."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TabularMLPBackbone(nn.Module):
    """MLP backbone for tabular data with categorical embeddings.

    Architecture:
    1. Embedding layers for each categorical feature
    2. Concatenate embeddings + numerical features
    3. BatchNorm + MLP layers

    This backbone transforms raw tabular features into a dense representation
    that can be used by downstream task heads.
    """

    def __init__(
        self,
        numerical_dim: int,
        categorical_dims: Optional[Dict[str, int]] = None,
        embedding_dim: int = 8,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_batch_norm: bool = True,
        activation: str = "relu",
    ) -> None:
        """Initialize TabularMLPBackbone.

        :param numerical_dim: Number of numerical features.
        :param categorical_dims: Dict mapping categorical column to num unique values.
        :param embedding_dim: Embedding dimension for each categorical feature.
        :param hidden_channels: Hidden layer dimension.
        :param out_channels: Output embedding dimension.
        :param num_layers: Number of MLP layers.
        :param dropout: Dropout rate.
        :param use_batch_norm: Whether to use batch normalization.
        :param activation: Activation function ("relu", "elu", "leaky_relu", "gelu").
        """
        super().__init__()

        self.numerical_dim = numerical_dim
        self.categorical_dims = categorical_dims or {}
        self.embedding_dim = embedding_dim
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm

        # Create embedding layers for categorical features
        self.embeddings = nn.ModuleDict()
        for col, num_categories in self.categorical_dims.items():
            self.embeddings[col] = nn.Embedding(num_categories, embedding_dim)

        # Calculate total input dimension
        total_emb_dim = len(self.categorical_dims) * embedding_dim
        input_dim = numerical_dim + total_emb_dim

        # Build MLP
        self.activation = self._get_activation(activation)
        self.mlp = self._build_mlp(input_dim, hidden_channels, out_channels, num_layers)

        # Input batch norm for numerical features
        if use_batch_norm and numerical_dim > 0:
            self.input_bn = nn.BatchNorm1d(numerical_dim)
        else:
            self.input_bn = None

    def _get_activation(self, activation: str):
        """Get activation function by name."""
        activations = {
            "relu": F.relu,
            "elu": F.elu,
            "leaky_relu": F.leaky_relu,
            "gelu": F.gelu,
            "silu": F.silu,
        }
        return activations.get(activation, F.relu)

    def _build_mlp(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
    ) -> nn.Sequential:
        """Build MLP layers."""
        layers = []

        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            # First layer
            layers.append(nn.Linear(input_dim, hidden_dim))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))

            # Middle layers
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if self.use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(self.dropout))

            # Last layer
            layers.append(nn.Linear(hidden_dim, output_dim))

        return nn.Sequential(*layers)

    def forward(
        self,
        x_numerical: Tensor,
        x_categorical: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """Forward pass.

        :param x_numerical: Numerical features [batch, numerical_dim].
        :param x_categorical: Dict of categorical features {col: [batch]}.
        :return: Embeddings [batch, out_channels].
        """
        features = []

        # Process numerical features
        if self.numerical_dim > 0:
            if self.input_bn is not None:
                x_numerical = self.input_bn(x_numerical)
            features.append(x_numerical)

        # Process categorical features
        if x_categorical is not None:
            for col, emb_layer in self.embeddings.items():
                if col in x_categorical:
                    emb = emb_layer(x_categorical[col])
                    features.append(emb)

        # Concatenate all features
        if len(features) > 1:
            x = torch.cat(features, dim=1)
        elif len(features) == 1:
            x = features[0]
        else:
            raise ValueError("No features provided")

        # Pass through MLP
        return self.mlp(x)

    def reset_parameters(self) -> None:
        """Reset all learnable parameters."""
        for emb in self.embeddings.values():
            nn.init.xavier_uniform_(emb.weight)

        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)


if __name__ == "__main__":
    # Test the backbone
    backbone = TabularMLPBackbone(
        numerical_dim=4,
        categorical_dims={"island": 3, "sex": 2},
        embedding_dim=8,
        hidden_channels=128,
        out_channels=64,
        num_layers=3,
    )

    # Create dummy batch
    batch_size = 32
    x_num = torch.randn(batch_size, 4)
    x_cat = {
        "island": torch.randint(0, 3, (batch_size,)),
        "sex": torch.randint(0, 2, (batch_size,)),
    }

    # Forward pass
    output = backbone(x_num, x_cat)
    print(f"Input numerical: {x_num.shape}")
    print(f"Output: {output.shape}")
    print(f"Total params: {sum(p.numel() for p in backbone.parameters()):,}")
