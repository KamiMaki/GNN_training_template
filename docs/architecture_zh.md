# 專案架構說明

本文檔詳細說明 Lightning-Hydra 模板的完整架構和各組件的設計理念。

---

## 1. 目錄結構總覽

```
lightning-hydra-template/
│
├── configs/                    # 🔧 Hydra 配置文件（核心）
│   ├── callbacks/             # 回調函數配置
│   │   ├── default.yaml       # 預設組合
│   │   ├── early_stopping.yaml
│   │   ├── model_checkpoint.yaml
│   │   └── rich_progress_bar.yaml
│   │
│   ├── data/                  # 資料模組配置
│   │   ├── mnist.yaml         # MNIST 資料集
│   │   └── cora.yaml          # Cora 圖資料集
│   │
│   ├── debug/                 # Debug 模式
│   │   ├── default.yaml       # 預設 debug
│   │   ├── fdr.yaml           # 快速 debug (1 batch)
│   │   ├── overfit.yaml       # 過擬合測試
│   │   └── profiler.yaml      # 效能分析
│   │
│   ├── experiment/            # 實驗配置
│   │   ├── example.yaml       # 範例實驗
│   │   └── cora_gcn.yaml      # Cora GCN 實驗
│   │
│   ├── hparams_search/        # 超參數搜尋
│   │   └── mnist_optuna.yaml  # Optuna 搜尋配置
│   │
│   ├── hydra/                 # Hydra 執行時配置
│   │   └── default.yaml       # 輸出目錄、日誌格式
│   │
│   ├── logger/                # 日誌記錄器
│   │   ├── mlflow.yaml        # MLflow 追蹤
│   │   ├── wandb.yaml         # Weights & Biases
│   │   ├── tensorboard.yaml   # TensorBoard
│   │   └── csv.yaml           # CSV 輸出
│   │
│   ├── model/                 # 模型配置
│   │   ├── mnist.yaml         # MNIST 模型
│   │   ├── gnn.yaml           # GNN 模型
│   │   ├── backbone/          # 骨幹網路
│   │   │   ├── gcn.yaml
│   │   │   ├── gat.yaml
│   │   │   ├── gin.yaml
│   │   │   └── graphsage.yaml
│   │   └── head/              # 任務頭
│   │       ├── node_classification.yaml
│   │       ├── graph_classification.yaml
│   │       └── link_prediction.yaml
│   │
│   ├── trainer/               # 訓練器配置
│   │   ├── default.yaml       # 預設配置
│   │   ├── cpu.yaml           # CPU 訓練
│   │   ├── gpu.yaml           # 單 GPU
│   │   ├── ddp.yaml           # 多 GPU 分散式
│   │   └── mps.yaml           # Apple Silicon
│   │
│   ├── paths/                 # 路徑配置
│   │   └── default.yaml       # 資料、日誌路徑
│   │
│   ├── extras/                # 額外工具
│   │   └── default.yaml       # 警告、列印配置
│   │
│   ├── train.yaml             # 🎯 主訓練配置
│   └── eval.yaml              # 主評估配置
│
├── src/                       # 📦 原始碼
│   ├── data/                  # 資料模組
│   │   ├── __init__.py
│   │   ├── mnist_datamodule.py
│   │   ├── cora_datamodule.py
│   │   ├── penguins_datamodule.py
│   │   ├── validation/        # 📊 資料驗證框架
│   │   │   ├── validators.py  # 驗證器
│   │   │   ├── schemas.py     # Schema 定義
│   │   │   ├── results.py     # 驗證結果
│   │   │   ├── registry.py    # Dataset Registry
│   │   │   └── mixin.py       # DataModule Mixin
│   │   └── components/        # 資料處理組件
│   │
│   ├── models/                # 模型定義
│   │   ├── __init__.py
│   │   ├── mnist_module.py    # MNIST LightningModule
│   │   ├── gnn_module.py      # GNN LightningModule
│   │   └── components/        # 模型組件
│   │       ├── __init__.py
│   │       ├── simple_dense_net.py
│   │       ├── backbones/     # 骨幹網路實作
│   │       │   ├── __init__.py
│   │       │   ├── base.py
│   │       │   ├── gcn.py
│   │       │   ├── gat.py
│   │       │   ├── gin.py
│   │       │   └── graphsage.py
│   │       └── heads/         # 任務頭實作
│   │           ├── __init__.py
│   │           ├── base.py
│   │           ├── node_classification.py
│   │           ├── graph_classification.py
│   │           └── link_prediction.py
│   │
│   ├── utils/                 # 工具函數
│   │   ├── __init__.py
│   │   ├── utils.py           # 核心工具
│   │   ├── instantiators.py   # 實例化輔助
│   │   ├── logging_utils.py   # 日誌工具
│   │   ├── pylogger.py        # Python logger
│   │   └── rich_utils.py      # Rich 格式化
│   │
│   ├── train.py               # 🚀 訓練入口
│   └── eval.py                # 評估入口
│
├── data/                      # 資料集存放
├── logs/                      # 訓練輸出
├── notebooks/                 # 教學筆記本
├── tests/                     # 測試文件
├── pyproject.toml            # 專案配置
└── environment.yaml          # Conda 環境
```

---

## 2. 核心組件詳解

### 2.1 DataModule（資料模組）

DataModule 是 Lightning 對資料處理的抽象，負責：
- 資料下載和預處理
- 資料集分割（訓練/驗證/測試）
- DataLoader 創建

#### MNISTDataModule 範例

```python
# src/data/mnist_datamodule.py

class MNISTDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: Tuple[int, int, int] = (55_000, 5_000, 10_000),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

    def prepare_data(self):
        """下載資料（只在主進程執行一次）"""
        MNIST(self.hparams.data_dir, train=True, download=True)
        MNIST(self.hparams.data_dir, train=False, download=True)

    def setup(self, stage: Optional[str] = None):
        """設置資料集（在每個 GPU 進程執行）"""
        if not self.data_train:
            trainset = MNIST(self.hparams.data_dir, train=True)
            self.data_train, self.data_val, self.data_test = random_split(
                dataset=trainset,
                lengths=self.hparams.train_val_test_split,
            )

    def train_dataloader(self):
        return DataLoader(self.data_train, batch_size=self.hparams.batch_size, ...)

    def val_dataloader(self):
        return DataLoader(self.data_val, batch_size=self.hparams.batch_size, ...)

    def test_dataloader(self):
        return DataLoader(self.data_test, batch_size=self.hparams.batch_size, ...)
```

#### 對應配置

```yaml
# configs/data/mnist.yaml
_target_: src.data.mnist_datamodule.MNISTDataModule
data_dir: ${paths.data_dir}
batch_size: 128
train_val_test_split: [55_000, 5_000, 10_000]
num_workers: 0
pin_memory: False
```

---

### 2.2 LightningModule（模型模組）

LightningModule 封裝模型和訓練邏輯：

```python
# src/models/mnist_module.py

class MNISTLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        compile: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.net = net
        self.criterion = nn.CrossEntropyLoss()

        # 指標追蹤
        self.train_acc = Accuracy(task="multiclass", num_classes=10)
        self.val_acc = Accuracy(task="multiclass", num_classes=10)
        self.test_acc = Accuracy(task="multiclass", num_classes=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def model_step(self, batch):
        """通用步驟邏輯"""
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, preds, y

    def training_step(self, batch, batch_idx):
        loss, preds, targets = self.model_step(batch)
        self.train_acc(preds, targets)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/acc", self.train_acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, preds, targets = self.model_step(batch)
        self.val_acc(preds, targets)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/acc", self.val_acc, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, preds, targets = self.model_step(batch)
        self.test_acc(preds, targets)
        self.log("test/loss", loss, prog_bar=True)
        self.log("test/acc", self.test_acc, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
            }
        return {"optimizer": optimizer}
```

#### 對應配置

```yaml
# configs/model/mnist.yaml
_target_: src.models.mnist_module.MNISTLitModule

optimizer:
  _target_: torch.optim.Adam
  _partial_: true           # 部分實例化，稍後傳入 params
  lr: 0.001
  weight_decay: 0.0

scheduler:
  _target_: torch.optim.lr_scheduler.ReduceLROnPlateau
  _partial_: true
  mode: min
  factor: 0.1
  patience: 10

net:
  _target_: src.models.components.simple_dense_net.SimpleDenseNet
  input_size: 784
  lin1_size: 64
  lin2_size: 128
  lin3_size: 64
  output_size: 10

compile: false
```

---

### 2.3 模型組件架構

專案採用模組化設計，分離骨幹網路和任務頭：

```
Model (LightningModule)
├── Backbone (特徵提取)
│   ├── GCNBackbone
│   ├── GATBackbone
│   ├── GINBackbone
│   └── GraphSAGEBackbone
│
└── Head (任務特定)
    ├── NodeClassificationHead
    ├── GraphClassificationHead
    └── LinkPredictionHead
```

#### 骨幹網路基類

```python
# src/models/components/backbones/base.py

class BaseGNNBackbone(nn.Module, ABC):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        batch_norm: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if batch_norm else None
        self.activation = self._get_activation(activation)
        self.dropout = dropout

    @abstractmethod
    def _create_conv_layer(self, in_channels: int, out_channels: int) -> nn.Module:
        """子類實作具體的圖卷積層"""
        pass

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        for i, conv in enumerate(self.layers):
            x = conv(x, edge_index)
            if self.batch_norms:
                x = self.batch_norms[i](x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
```

#### 任務頭基類

```python
# src/models/components/heads/base.py

class BaseHead(nn.Module, ABC):
    @abstractmethod
    def forward(self, node_emb, edge_index=None, batch=None, **kwargs):
        pass

    @abstractmethod
    def compute_loss(self, predictions, targets, **kwargs) -> torch.Tensor:
        pass

    @abstractmethod
    def compute_metrics(self, predictions, targets, **kwargs) -> Dict[str, torch.Tensor]:
        pass
```

---

### 2.4 Callbacks（回調函數）

回調函數在訓練過程中的特定時機執行：

```yaml
# configs/callbacks/default.yaml
defaults:
  - model_checkpoint
  - early_stopping
  - model_summary
  - rich_progress_bar
```

#### ModelCheckpoint

```yaml
# configs/callbacks/model_checkpoint.yaml
model_checkpoint:
  _target_: lightning.pytorch.callbacks.ModelCheckpoint
  dirpath: ${paths.output_dir}/checkpoints
  filename: "epoch_{epoch:03d}"
  monitor: "val/acc"
  mode: "max"
  save_last: True
  auto_insert_metric_name: False
```

#### EarlyStopping

```yaml
# configs/callbacks/early_stopping.yaml
early_stopping:
  _target_: lightning.pytorch.callbacks.EarlyStopping
  monitor: "val/acc"
  min_delta: 0.0
  patience: 100
  mode: "max"
```

---

### 2.5 Logger（日誌記錄器）

#### MLflow 配置

```yaml
# configs/logger/mlflow.yaml
mlflow:
  _target_: lightning.pytorch.loggers.mlflow.MLFlowLogger
  experiment_name: ${task_name}
  run_name: ${now:%Y-%m-%d_%H-%M-%S}
  tracking_uri: sqlite:///logs/mlflow/mlruns.db
  tags:
    mlflow.note.content: "Training run for ${task_name}"
```

#### 使用方式

```bash
# 啟用 MLflow
python src/train.py logger=mlflow

# 啟用多個 logger
python src/train.py 'logger=[mlflow,tensorboard]'
```

---

## 3. Hydra 配置系統

### 3.1 配置組合

Hydra 使用 `defaults` 列表組合配置：

```yaml
# configs/train.yaml
defaults:
  - _self_                    # 先載入自身配置
  - data: mnist               # 然後載入 configs/data/mnist.yaml
  - model: mnist              # 載入 configs/model/mnist.yaml
  - callbacks: default        # 載入 configs/callbacks/default.yaml
  - logger: null              # 不使用 logger（可覆寫）
  - trainer: default          # 載入 configs/trainer/default.yaml
  - paths: default            # 載入 configs/paths/default.yaml
  - extras: default           # 載入 configs/extras/default.yaml
  - hydra: default            # 載入 configs/hydra/default.yaml
  - experiment: null          # 實驗配置（可覆寫）
  - hparams_search: null      # 超參數搜尋（可覆寫）
  - optional local: default   # 本地配置（可選）
  - debug: null               # Debug 模式（可覆寫）
```

### 3.2 實例化機制

使用 `_target_` 指定要創建的類：

```yaml
optimizer:
  _target_: torch.optim.Adam    # 完整的類路徑
  _partial_: true               # 部分實例化
  lr: 0.001                     # 傳遞給建構子的參數
```

在程式碼中實例化：

```python
optimizer = hydra.utils.instantiate(cfg.model.optimizer)
# 等同於: partial(torch.optim.Adam, lr=0.001)

# 完整實例化時傳入剩餘參數
optimizer = optimizer(params=model.parameters())
```

### 3.3 變數解析

Hydra 支援變數引用和解析器：

```yaml
paths:
  root_dir: ${oc.env:PROJECT_ROOT}      # 環境變數
  data_dir: ${paths.root_dir}/data/     # 引用其他配置
  output_dir: ${hydra:runtime.output_dir}  # Hydra 執行時變數

model:
  net:
    input_size: ${data.input_size}      # 跨配置引用
```

### 3.4 實驗配置

實驗配置可覆寫任意配置：

```yaml
# configs/experiment/cora_gcn.yaml
# @package _global_                # 合併到根配置

defaults:
  - override /data: cora           # 覆寫資料配置
  - override /model: gnn           # 覆寫模型配置
  - override /model/backbone: gcn  # 覆寫骨幹配置
  - override /model/head: node_classification
  - override /logger: mlflow

tags: ["cora", "gcn", "node_classification"]
seed: 42

trainer:
  max_epochs: 200

model:
  backbone:
    hidden_channels: 64
    num_layers: 2
    dropout: 0.5
  optimizer:
    lr: 0.01
```

---

## 4. 訓練流程詳解

### 4.1 完整流程圖

```
┌─────────────────────────────────────────────────────────┐
│                     python train.py                      │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                 Hydra 配置組合                           │
├─────────────────────────────────────────────────────────┤
│  1. 載入 train.yaml                                      │
│  2. 解析 defaults 列表                                   │
│  3. 合併所有配置文件                                     │
│  4. 應用命令列覆寫                                       │
│  5. 解析變數引用                                         │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│               main(cfg) 函數執行                         │
├─────────────────────────────────────────────────────────┤
│  extras(cfg):                                            │
│    - 抑制 Python 警告                                    │
│    - 確認/提示 tags                                      │
│    - 列印配置樹（可選）                                  │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│               train(cfg) 函數執行                        │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────────────────────────────────────┐           │
│  │ 1. L.seed_everything(cfg.seed)           │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 2. datamodule = instantiate(cfg.data)    │           │
│  │    → MNISTDataModule / CoraDataModule    │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 3. model = instantiate(cfg.model)        │           │
│  │    → MNISTLitModule / GNNModule          │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 4. callbacks = instantiate_callbacks()   │           │
│  │    → [Checkpoint, EarlyStopping, ...]    │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 5. logger = instantiate_loggers()        │           │
│  │    → [MLFlowLogger, ...]                 │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 6. trainer = instantiate(cfg.trainer)    │           │
│  │    → Trainer(callbacks, logger)          │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 7. log_hyperparameters(...)              │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 8. trainer.fit(model, datamodule)        │           │
│  │                                          │           │
│  │    ┌──────────────────────────────────┐  │           │
│  │    │ 訓練迴圈                         │  │           │
│  │    ├──────────────────────────────────┤  │           │
│  │    │ for epoch in range(max_epochs):  │  │           │
│  │    │   for batch in train_loader:     │  │           │
│  │    │     loss = training_step(batch)  │  │           │
│  │    │     loss.backward()              │  │           │
│  │    │     optimizer.step()             │  │           │
│  │    │                                  │  │           │
│  │    │   for batch in val_loader:       │  │           │
│  │    │     validation_step(batch)       │  │           │
│  │    │                                  │  │           │
│  │    │   callbacks.on_epoch_end()       │  │           │
│  │    └──────────────────────────────────┘  │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 9. trainer.test(model, datamodule)       │           │
│  │    → test_step() on test_loader          │           │
│  └──────────────────────────────────────────┘           │
│                      │                                   │
│                      ▼                                   │
│  ┌──────────────────────────────────────────┐           │
│  │ 10. return {metrics}                     │           │
│  └──────────────────────────────────────────┘           │
│                                                          │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                     輸出結果                             │
├─────────────────────────────────────────────────────────┤
│  logs/train/runs/YYYY-MM-DD_HH-MM-SS/                   │
│  ├── .hydra/config.yaml                                 │
│  ├── checkpoints/                                       │
│  └── train.log                                          │
└─────────────────────────────────────────────────────────┘
```

---

## 5. 擴展指南

### 5.1 添加新的 DataModule

1. 在 `src/data/` 創建新文件：

```python
# src/data/my_datamodule.py
from lightning import LightningDataModule

class MyDataModule(LightningDataModule):
    def __init__(self, data_dir: str, batch_size: int = 32, ...):
        super().__init__()
        self.save_hyperparameters()

    def prepare_data(self):
        # 下載資料
        pass

    def setup(self, stage=None):
        # 載入資料集
        pass

    def train_dataloader(self):
        return DataLoader(...)
```

2. 創建配置文件 `configs/data/my_data.yaml`：

```yaml
_target_: src.data.my_datamodule.MyDataModule
data_dir: ${paths.data_dir}
batch_size: 32
```

3. 更新 `src/data/__init__.py`：

```python
from src.data.my_datamodule import MyDataModule
```

### 5.2 添加新的模型

1. 在 `src/models/` 創建新文件：

```python
# src/models/my_module.py
from lightning import LightningModule

class MyLitModule(LightningModule):
    def __init__(self, net, optimizer, ...):
        super().__init__()
        self.save_hyperparameters()
        self.net = net

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        ...

    def configure_optimizers(self):
        ...
```

2. 創建配置文件 `configs/model/my_model.yaml`：

```yaml
_target_: src.models.my_module.MyLitModule

net:
  _target_: src.models.components.my_net.MyNetwork
  ...

optimizer:
  _target_: torch.optim.Adam
  _partial_: true
  lr: 0.001
```

### 5.3 創建新的實驗

創建 `configs/experiment/my_experiment.yaml`：

```yaml
# @package _global_

defaults:
  - override /data: my_data
  - override /model: my_model
  - override /logger: mlflow

tags: ["my_experiment"]
seed: 42

trainer:
  max_epochs: 100

model:
  optimizer:
    lr: 0.01
```

執行：

```bash
python src/train.py experiment=my_experiment
```

---

## 6. 最佳實踐

### 6.1 配置管理

- ✅ 使用 `_partial_: true` 延遲實例化
- ✅ 使用變數引用避免重複配置
- ✅ 使用實驗配置組合相關設定
- ❌ 避免在程式碼中硬編碼參數

### 6.2 模型設計

- ✅ 使用 `save_hyperparameters()` 保存配置
- ✅ 分離骨幹網路和任務頭
- ✅ 使用 TorchMetrics 追蹤指標
- ❌ 避免在 `forward()` 中執行副作用

### 6.3 資料處理

- ✅ 在 `prepare_data()` 中下載資料
- ✅ 在 `setup()` 中分割資料
- ✅ 使用 `num_workers > 0` 加速載入
- ❌ 避免在 DataLoader 中進行複雜計算

### 6.4 日誌記錄

- ✅ 使用 `self.log()` 記錄指標
- ✅ 使用 `prog_bar=True` 顯示重要指標
- ✅ 使用 `on_epoch=True` 進行 epoch 聚合
- ❌ 避免在每個 step 記錄大量資料

### 6.5 資料驗證

- ✅ 在訓練前驗證資料品質
- ✅ 使用 Registry 追蹤資料集版本
- ✅ 啟用 MLflow 整合記錄資料集信息
- ✅ 設定合理的驗證閾值
- ❌ 避免在生產環境使用 strict_mode 除非確定資料品質

---

## 7. 資料驗證框架

本專案內建資料驗證框架，確保資料品質和可追蹤性。

### 7.1 驗證器

| 驗證器 | 資料類型 | 主要檢查 |
|--------|----------|----------|
| `TabularValidator` | Pandas DataFrame | 缺失值、異常值、重複行、資料型態 |
| `TensorValidator` | PyTorch Tensor | NaN、Inf、shape、dtype、數值範圍 |
| `GraphValidator` | PyG Data | edge_index、節點數、連通性、特徵維度 |

### 7.2 使用範例

```python
from src.data.validation import TabularValidator, TabularSchema

schema = TabularSchema(
    required_columns=["feature1", "feature2"],
    max_missing_ratio=0.1,
    detect_outliers=True,
)

validator = TabularValidator(schema=schema)
result = validator.validate(df, name="my_data")

# 查看報告
print(result.to_markdown())

# 記錄到 MLflow
result.log_to_mlflow()
```

### 7.3 CLI 工具

```bash
# 驗證資料集
uv run python scripts/validate_data.py data=mnist

# 顯示 Registry
uv run python scripts/validate_data.py +show_registry=true
```

詳細說明請參考：[資料驗證文檔](data_validation_zh.md)
