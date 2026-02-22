"""Generate synthetic graph classification dataset for demo/testing.

Creates a set of PyG .pt files with:
- Configurable number of graphs per split (train/val/test)
- 3 classes based on graph structural properties
- Node features with named columns (data.node_attr_name)
- Edge features with named columns (data.edge_attr_name)
- Graph-level labels (data.y)

Usage:
    python scripts/generate_synthetic_graphs.py
    python scripts/generate_synthetic_graphs.py --output_dir data/synthetic_graphs --n_train 200
"""

import argparse
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.utils import erdos_renyi_graph, barabasi_albert_graph


def generate_graph(
    graph_type: int,
    num_nodes: int,
    num_node_features: int = 6,
    num_edge_features: int = 3,
) -> Data:
    """Generate a single synthetic graph.

    Three graph types create a classification task:
      - Class 0: Erdos-Renyi random graph (p=0.3), Gaussian node features
      - Class 1: Barabasi-Albert preferential attachment, shifted features
      - Class 2: Erdos-Renyi dense graph (p=0.6), scaled features

    :param graph_type: Graph class label (0, 1, or 2).
    :param num_nodes: Number of nodes in the graph.
    :param num_node_features: Number of node feature columns.
    :param num_edge_features: Number of edge feature columns.
    :return: PyG Data object with named features.
    """
    # Generate structure based on class
    if graph_type == 0:
        edge_index = erdos_renyi_graph(num_nodes, edge_prob=0.3)
    elif graph_type == 1:
        edge_index = barabasi_albert_graph(num_nodes, num_edges=3)
    else:
        edge_index = erdos_renyi_graph(num_nodes, edge_prob=0.6)

    num_edges = edge_index.shape[1]

    # Generate node features with class-specific distributions
    if graph_type == 0:
        x = torch.randn(num_nodes, num_node_features)
    elif graph_type == 1:
        x = torch.randn(num_nodes, num_node_features) + 1.5
    else:
        x = torch.randn(num_nodes, num_node_features) * 2.0

    # Add a "degree" feature (informative for classification)
    deg = torch.zeros(num_nodes)
    for i in range(num_edges):
        deg[edge_index[0, i]] += 1
    x[:, 0] = deg / deg.max().clamp(min=1)

    # Add a "noise" column (intentionally uninformative — good candidate for removal)
    x[:, -1] = torch.rand(num_nodes)

    # Generate edge features
    if num_edges > 0:
        edge_attr = torch.randn(num_edges, num_edge_features)
        edge_attr[:, 0] = torch.rand(num_edges)  # edge_weight: [0, 1]
    else:
        edge_attr = torch.zeros(0, num_edge_features)

    # Label
    y = torch.tensor([graph_type], dtype=torch.long)

    # Build Data object
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

    # Column names (required by GraphDataModule)
    data.node_attr_name = [
        "degree_norm",
        "feat_A",
        "feat_B",
        "feat_C",
        "feat_D",
        "noise",
    ][:num_node_features]

    data.edge_attr_name = [
        "edge_weight",
        "edge_feat_1",
        "edge_feat_2",
    ][:num_edge_features]

    return data


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic graph dataset")
    parser.add_argument("--output_dir", type=str, default="data/synthetic_graphs")
    parser.add_argument("--n_train", type=int, default=150)
    parser.add_argument("--n_val", type=int, default=30)
    parser.add_argument("--n_test", type=int, default=30)
    parser.add_argument("--min_nodes", type=int, default=20)
    parser.add_argument("--max_nodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = 3
    splits = {
        "train": args.n_train,
        "val": args.n_val,
        "test": args.n_test,
    }

    total = 0
    for split_name, count in splits.items():
        for i in range(count):
            graph_type = i % num_classes
            num_nodes = torch.randint(args.min_nodes, args.max_nodes + 1, (1,)).item()
            data = generate_graph(graph_type, num_nodes)

            fname = f"{split_name}_{i:04d}.pt"
            torch.save(data, output_dir / fname)
            total += 1

        print(f"  {split_name}: {count} graphs saved")

    print(f"\nTotal: {total} graphs saved to {output_dir}")
    print(f"Node features ({data.x.shape[1]}): {data.node_attr_name}")
    print(f"Edge features ({data.edge_attr.shape[1]}): {data.edge_attr_name}")
    print(f"Classes: {num_classes}")


if __name__ == "__main__":
    main()
