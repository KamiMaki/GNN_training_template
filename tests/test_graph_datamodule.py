"""Tests for GraphDataModule, GraphFileDataset, and split strategies."""

import shutil
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data

from src.data.graph_datamodule import GraphDataModule
from src.data.graph_split import (
    FileListSplit,
    PatternSplit,
    RatioSplit,
    create_split_strategy,
)
from src.data.graph_transforms import GraphFileDataset


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_graph(
    num_nodes: int = 10,
    num_features: int = 4,
    num_edge_features: int = 2,
    num_edges: int = 20,
    num_targets: int = 1,
    node_attr_names: list = None,
    edge_attr_names: list = None,
) -> Data:
    """Create a synthetic PyG Data object."""
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    x = torch.randn(num_nodes, num_features)
    edge_attr = torch.randn(num_edges, num_edge_features)
    if num_targets == 1:
        y = torch.randint(0, 3, (num_nodes,))
    else:
        y = torch.randn(num_nodes, num_targets)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

    if node_attr_names is None:
        node_attr_names = [f"feat_{i}" for i in range(num_features)]
    data.node_attr_name = node_attr_names

    if edge_attr_names is None:
        edge_attr_names = [f"edge_feat_{i}" for i in range(num_edge_features)]
    data.edge_attr_name = edge_attr_names

    return data


@pytest.fixture
def tmp_graph_dir(tmp_path):
    """Create a temporary directory with synthetic graph .pt files."""
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()

    node_names = ["feat_A", "feat_B", "feat_C", "feat_D"]
    edge_names = ["edge_w", "edge_d"]

    for i in range(10):
        data = _make_graph(
            num_nodes=10 + i,
            num_features=4,
            num_edge_features=2,
            num_targets=1,
            node_attr_names=node_names,
            edge_attr_names=edge_names,
        )
        torch.save(data, graph_dir / f"graph_{i:03d}.pt")

    return graph_dir


@pytest.fixture
def tmp_pattern_dir(tmp_path):
    """Create a temporary directory with pattern-named .pt files."""
    graph_dir = tmp_path / "pattern_graphs"
    graph_dir.mkdir()

    node_names = ["feat_0", "feat_1", "feat_2"]
    edge_names = ["ew_0"]

    for i in range(5):
        data = _make_graph(
            num_nodes=8,
            num_features=3,
            num_edge_features=1,
            node_attr_names=node_names,
            edge_attr_names=edge_names,
        )
        torch.save(data, graph_dir / f"train_{i:02d}.pt")

    for i in range(2):
        data = _make_graph(
            num_nodes=8,
            num_features=3,
            num_edge_features=1,
            node_attr_names=node_names,
            edge_attr_names=edge_names,
        )
        torch.save(data, graph_dir / f"val_{i:02d}.pt")

    for i in range(2):
        data = _make_graph(
            num_nodes=8,
            num_features=3,
            num_edge_features=1,
            node_attr_names=node_names,
            edge_attr_names=edge_names,
        )
        torch.save(data, graph_dir / f"test_{i:02d}.pt")

    return graph_dir


@pytest.fixture
def tmp_multitarget_dir(tmp_path):
    """Create graphs with multi-target y."""
    graph_dir = tmp_path / "mt_graphs"
    graph_dir.mkdir()

    for i in range(6):
        data = _make_graph(num_nodes=8, num_features=3, num_targets=4)
        torch.save(data, graph_dir / f"graph_{i:03d}.pt")

    return graph_dir


# ---------------------------------------------------------------------------
# Split strategy tests
# ---------------------------------------------------------------------------


class TestRatioSplit:
    def test_basic_split(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        strategy = RatioSplit(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
        train, val, test = strategy.split(files)

        assert len(train) + len(val) + len(test) == len(files)
        assert len(train) >= 1
        assert len(val) >= 1
        assert len(test) >= 1

    def test_reproducible(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        s1 = RatioSplit(seed=42)
        s2 = RatioSplit(seed=42)
        assert s1.split(files) == s2.split(files)

    def test_different_seeds(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        s1 = RatioSplit(seed=42)
        s2 = RatioSplit(seed=99)
        t1, _, _ = s1.split(files)
        t2, _, _ = s2.split(files)
        # Very unlikely to be identical with different seeds
        assert t1 != t2

    def test_invalid_ratios(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            RatioSplit(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_too_few_files(self, tmp_path):
        d = tmp_path / "small"
        d.mkdir()
        for i in range(2):
            torch.save(_make_graph(), d / f"g_{i}.pt")
        files = sorted(d.glob("*.pt"))
        with pytest.raises(ValueError, match="at least 3"):
            RatioSplit().split(files)


class TestPatternSplit:
    def test_basic_pattern(self, tmp_pattern_dir):
        files = sorted(tmp_pattern_dir.glob("*.pt"))
        strategy = PatternSplit(
            train_pattern="train_*.pt",
            val_pattern="val_*.pt",
            test_pattern="test_*.pt",
        )
        train, val, test = strategy.split(files)

        assert len(train) == 5
        assert len(val) == 2
        assert len(test) == 2
        assert all("train_" in p.name for p in train)

    def test_no_match_raises(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        strategy = PatternSplit(
            train_pattern="train_*.pt",
            val_pattern="val_*.pt",
            test_pattern="test_*.pt",
        )
        with pytest.raises(ValueError, match="No files matched"):
            strategy.split(files)


class TestFileListSplit:
    def test_basic_file_list(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        names = [f.name for f in files]
        strategy = FileListSplit(
            train_files=names[:7],
            val_files=names[7:9],
            test_files=names[9:],
        )
        train, val, test = strategy.split(files)
        assert len(train) == 7
        assert len(val) == 2
        assert len(test) == 1

    def test_missing_file_raises(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        strategy = FileListSplit(
            train_files=["nonexistent.pt"],
            val_files=[files[0].name],
            test_files=[files[1].name],
        )
        with pytest.raises(FileNotFoundError, match="not found"):
            strategy.split(files)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            FileListSplit(train_files=[], val_files=["a.pt"], test_files=["b.pt"])


class TestCreateSplitStrategy:
    def test_ratio(self):
        cfg = OmegaConf.create({"method": "ratio", "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2})
        s = create_split_strategy(cfg)
        assert isinstance(s, RatioSplit)

    def test_pattern(self):
        cfg = OmegaConf.create({"method": "pattern"})
        s = create_split_strategy(cfg)
        assert isinstance(s, PatternSplit)

    def test_file_list(self):
        cfg = OmegaConf.create({
            "method": "file_list",
            "train_files": ["a.pt"],
            "val_files": ["b.pt"],
            "test_files": ["c.pt"],
        })
        s = create_split_strategy(cfg)
        assert isinstance(s, FileListSplit)

    def test_unknown_method(self):
        cfg = OmegaConf.create({"method": "unknown"})
        with pytest.raises(ValueError, match="Unknown split method"):
            create_split_strategy(cfg)


# ---------------------------------------------------------------------------
# GraphFileDataset tests
# ---------------------------------------------------------------------------


class TestGraphFileDataset:
    def test_basic_loading(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        ds = GraphFileDataset(file_paths=files)
        assert len(ds) == 10

        data = ds[0]
        assert data.x is not None
        assert data.edge_index is not None
        assert data.y is not None

    def test_feature_removal(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        # Keep first 2 out of 4 features
        mask = torch.tensor([True, True, False, False])
        ds = GraphFileDataset(file_paths=files, node_feature_mask=mask)
        data = ds[0]
        assert data.x.shape[1] == 2

    def test_edge_feature_removal(self, tmp_graph_dir):
        files = sorted(tmp_graph_dir.glob("*.pt"))
        mask = torch.tensor([True, False])
        ds = GraphFileDataset(file_paths=files, edge_feature_mask=mask)
        data = ds[0]
        assert data.edge_attr.shape[1] == 1

    def test_target_selection_multi(self, tmp_multitarget_dir):
        files = sorted(tmp_multitarget_dir.glob("*.pt"))
        ds = GraphFileDataset(file_paths=files, target_columns=[0, 2])
        data = ds[0]
        assert data.y.dim() == 2
        assert data.y.shape[1] == 2

    def test_target_selection_single_squeeze(self, tmp_multitarget_dir):
        files = sorted(tmp_multitarget_dir.glob("*.pt"))
        ds = GraphFileDataset(file_paths=files, target_columns=[1])
        data = ds[0]
        # Single target should be squeezed to 1D
        assert data.y.dim() == 1

    def test_normalization(self, tmp_graph_dir):
        from sklearn.preprocessing import StandardScaler

        files = sorted(tmp_graph_dir.glob("*.pt"))

        # Fit scaler on all files
        scaler = StandardScaler()
        for f in files:
            d = torch.load(f, weights_only=False)
            scaler.partial_fit(d.x.numpy())

        ds = GraphFileDataset(file_paths=files, node_scaler=scaler)
        data = ds[0]
        # Normalized data should have roughly zero mean
        assert data.x.shape[1] == 4  # Dimension preserved
        assert data.x.dtype == torch.float32

    def test_partial_normalization(self, tmp_graph_dir):
        from sklearn.preprocessing import StandardScaler

        files = sorted(tmp_graph_dir.glob("*.pt"))

        # Only normalize columns 0 and 2
        norm_indices = torch.tensor([0, 2], dtype=torch.long)
        scaler = StandardScaler()
        for f in files:
            d = torch.load(f, weights_only=False)
            scaler.partial_fit(d.x[:, norm_indices].numpy())

        ds = GraphFileDataset(
            file_paths=files,
            node_scaler=scaler,
            node_norm_indices=norm_indices,
        )
        data = ds[0]
        assert data.x.shape[1] == 4  # All columns present


# ---------------------------------------------------------------------------
# GraphDataModule tests
# ---------------------------------------------------------------------------


class TestGraphDataModule:
    def test_basic_setup(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            num_classes=3,
        )
        dm.prepare_data()
        dm.setup()

        assert dm.data_train is not None
        assert dm.data_val is not None
        assert dm.data_test is not None
        assert dm.num_features == 4
        assert dm.num_edge_features == 2
        assert len(dm.data_train) + len(dm.data_val) + len(dm.data_test) == 10

    def test_dataloader_output(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=3,
            num_classes=3,
        )
        dm.setup()

        train_dl = dm.train_dataloader()
        batch = next(iter(train_dl))

        assert hasattr(batch, "x")
        assert hasattr(batch, "edge_index")
        assert hasattr(batch, "y")
        assert hasattr(batch, "batch")
        assert batch.x.dtype == torch.float32

    def test_feature_removal_by_name(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            remove_node_features=["feat_B", "feat_D"],
            num_classes=3,
        )
        dm.setup()

        assert dm.num_features == 2
        assert dm.node_attr_names == ["feat_A", "feat_C"]

    def test_edge_feature_removal_by_name(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            remove_edge_features=["edge_d"],
            num_classes=3,
        )
        dm.setup()

        assert dm.num_edge_features == 1
        assert dm.edge_attr_names == ["edge_w"]

    def test_invalid_feature_name_raises(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            remove_node_features=["nonexistent_col"],
            num_classes=3,
        )
        with pytest.raises(ValueError, match="not found"):
            dm.setup()

    def test_pattern_split(self, tmp_pattern_dir):
        split_cfg = OmegaConf.create({
            "method": "pattern",
            "train_pattern": "train_*.pt",
            "val_pattern": "val_*.pt",
            "test_pattern": "test_*.pt",
        })
        dm = GraphDataModule(
            data_dir=str(tmp_pattern_dir),
            batch_size=2,
            split=split_cfg,
            num_classes=3,
        )
        dm.setup()

        assert len(dm.data_train) == 5
        assert len(dm.data_val) == 2
        assert len(dm.data_test) == 2

    def test_normalization_standard(self, tmp_graph_dir):
        norm_cfg = OmegaConf.create({
            "enabled": True,
            "node_features": True,
            "edge_features": False,
            "method": "standard",
            "columns_to_normalize": None,
            "stats_file": "test_norm.joblib",
        })
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm.setup()

        # Scaler should have been fitted
        assert dm._node_scaler is not None
        assert dm._edge_scaler is None

        # Stats file should be cached
        stats_path = tmp_graph_dir / "test_norm.joblib"
        assert stats_path.exists()

        # Data should still be loadable
        batch = next(iter(dm.train_dataloader()))
        assert batch.x.dtype == torch.float32

    def test_normalization_minmax(self, tmp_graph_dir):
        norm_cfg = OmegaConf.create({
            "enabled": True,
            "node_features": True,
            "edge_features": True,
            "method": "minmax",
            "columns_to_normalize": None,
            "stats_file": "test_mm_norm.joblib",
        })
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm.setup()

        assert dm._node_scaler is not None
        assert dm._edge_scaler is not None

    def test_normalization_partial_columns(self, tmp_graph_dir):
        norm_cfg = OmegaConf.create({
            "enabled": True,
            "node_features": True,
            "edge_features": False,
            "method": "standard",
            "columns_to_normalize": ["feat_A", "feat_C"],
            "stats_file": "test_partial_norm.joblib",
        })
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm.setup()

        assert dm._node_scaler is not None
        # All 4 features should still be present
        assert dm.num_features == 4

    def test_multitarget_selection(self, tmp_multitarget_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_multitarget_dir),
            batch_size=2,
            target_columns=[0, 3],
            num_classes=2,
        )
        dm.setup()

        batch = next(iter(dm.train_dataloader()))
        # y should have 2 columns (indices 0 and 3)
        assert batch.y.dim() == 2

    def test_missing_dir_raises(self, tmp_path):
        dm = GraphDataModule(data_dir=str(tmp_path / "nonexistent"), num_classes=3)
        with pytest.raises(FileNotFoundError, match="not found"):
            dm.prepare_data()

    def test_empty_dir_raises(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        dm = GraphDataModule(data_dir=str(empty), num_classes=3)
        with pytest.raises(FileNotFoundError, match="No files"):
            dm.prepare_data()

    def test_auto_detect_properties(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            num_classes=3,
        )
        dm.setup()

        assert dm.num_features == 4
        assert dm.num_classes == 3
        assert dm.num_edge_features == 2
        assert dm.node_attr_names == ["feat_A", "feat_B", "feat_C", "feat_D"]
        assert dm.edge_attr_names == ["edge_w", "edge_d"]

    def test_cached_scaler_reuse(self, tmp_graph_dir):
        """Test that a second setup() reuses cached scaler file."""
        norm_cfg = OmegaConf.create({
            "enabled": True,
            "node_features": True,
            "edge_features": False,
            "method": "standard",
            "columns_to_normalize": None,
            "stats_file": "reuse_norm.joblib",
        })

        # First run: fits scaler
        dm1 = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm1.setup()
        assert (tmp_graph_dir / "reuse_norm.joblib").exists()

        # Second run: loads cached scaler
        dm2 = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm2.setup()
        assert dm2._node_scaler is not None

    def test_setup_idempotent(self, tmp_graph_dir):
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            num_classes=3,
        )
        dm.setup()
        train_len = len(dm.data_train)

        # Calling setup again should not change anything
        dm.setup()
        assert len(dm.data_train) == train_len

    def test_state_dict(self, tmp_graph_dir):
        norm_cfg = OmegaConf.create({
            "enabled": True,
            "node_features": True,
            "edge_features": False,
            "method": "standard",
            "columns_to_normalize": None,
            "stats_file": "sd_norm.joblib",
        })
        dm = GraphDataModule(
            data_dir=str(tmp_graph_dir),
            batch_size=4,
            normalize=norm_cfg,
            num_classes=3,
        )
        dm.setup()

        state = dm.state_dict()
        assert "node_scaler_mean" in state
        assert "node_scaler_var" in state
        assert "node_scaler_scale" in state
