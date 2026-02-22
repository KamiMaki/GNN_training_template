# Lightning-Hydra 深度學習專案模板

這是一個基於 **PyTorch Lightning** 和 **Hydra** 的深度學習專案模板，提供清晰的專案架構、靈活的配置系統，以及完整的實驗追蹤功能。

## 目錄

- [快速開始](#快速開始)
- [專案架構](#專案架構)
- [配置系統](#配置系統)
- [訓練流程](#訓練流程)
- [範例教學](#範例教學)

---

## 快速開始

### 環境安裝

```bash
# 使用 pip 安裝
pip install -e .

# 或使用 uv (推薦，更快)
uv sync
```

### 第一次訓練

```bash
# 使用預設配置訓練 MNIST
python src/train.py

# 使用 GPU 訓練
python src/train.py trainer=gpu

# 訓練 GNN 模型 (Cora 資料集)
python src/train.py experiment=cora_gcn
```

### 評估模型

```bash
python src/eval.py ckpt_path="logs/train/runs/YYYY-MM-DD_HH-MM-SS/checkpoints/best.ckpt"
```

---

## 專案架構

```
lightning-hydra-template/
├── configs/                    # Hydra 配置文件
│   ├── callbacks/             # 回調函數配置
│   ├── data/                  # 資料模組配置
│   ├── experiment/            # 實驗配置
│   ├── logger/                # 日誌記錄器配置
│   ├── model/                 # 模型配置
│   │   ├── backbone/          # GNN 骨幹網路
│   │   └── head/              # 任務頭
│   ├── trainer/               # 訓練器配置
│   ├── train.yaml             # 主訓練配置
│   └── eval.yaml              # 評估配置
├── data/                      # 資料集存放位置
├── logs/                      # 訓練日誌和檢查點
├── notebooks/                 # Jupyter 教學筆記本
├── src/                       # 原始碼
│   ├── data/                  # 資料模組
│   ├── models/                # 模型定義
│   │   └── components/        # 模型組件
│   ├── utils/                 # 工具函數
│   ├── train.py               # 訓練入口
│   └── eval.py                # 評估入口
└── tests/                     # 測試文件
```

詳細架構說明請參考：[專案架構文檔](architecture_zh.md)

---

## 配置系統

本專案使用 **Hydra** 進行配置管理，主要優點：

1. **模組化配置**：將配置拆分成多個獨立文件
2. **命令列覆寫**：可直接從命令列修改任何參數
3. **自動實例化**：使用 `_target_` 自動創建 Python 物件

### 配置組合

主配置文件 `configs/train.yaml` 組合多個子配置：

```yaml
defaults:
  - data: mnist           # 資料配置
  - model: mnist          # 模型配置
  - callbacks: default    # 回調函數
  - logger: null          # 日誌記錄器
  - trainer: default      # 訓練器
  - paths: default        # 路徑配置
  - experiment: null      # 實驗配置
```

### 命令列覆寫

```bash
# 修改訓練輪數
python src/train.py trainer.max_epochs=50

# 修改學習率
python src/train.py model.optimizer.lr=0.01

# 使用不同的資料配置
python src/train.py data=cora

# 多重參數掃描
python src/train.py -m model.optimizer.lr=0.001,0.01,0.1
```

---

## 訓練流程

### 完整流程圖

```
python train.py [experiment=xxx] [trainer=gpu] [...]
    │
    ▼
Hydra 組合配置
    │
    ├─ 合併 defaults 配置
    ├─ 應用命令列覆寫
    └─ 解析變數引用
    │
    ▼
train.py::main(cfg)
    │
    ├─ extras(cfg)
    │  ├─ 忽略警告
    │  ├─ 確認 tags
    │  └─ 列印配置
    │
    ├─ train(cfg)
    │  ├─ 設定隨機種子
    │  ├─ 實例化 DataModule
    │  ├─ 實例化 Model
    │  ├─ 實例化 Callbacks
    │  ├─ 實例化 Loggers
    │  ├─ 實例化 Trainer
    │  │
    │  ├─ trainer.fit()     # 訓練
    │  └─ trainer.test()    # 測試
    │
    └─ 返回最佳指標
```

### 核心組件

| 組件 | 說明 | 配置位置 |
|------|------|----------|
| **DataModule** | 資料載入和預處理 | `configs/data/` |
| **LightningModule** | 模型定義和訓練邏輯 | `configs/model/` |
| **Callbacks** | 檢查點、早停等 | `configs/callbacks/` |
| **Logger** | MLflow、WandB 等 | `configs/logger/` |
| **Trainer** | 訓練器配置 | `configs/trainer/` |

---

## 範例教學

### Jupyter 筆記本

| 筆記本 | 說明 |
|--------|------|
| [01_mnist_training.ipynb](../notebooks/01_mnist_training.ipynb) | MNIST 基礎訓練教學 |
| [02_gnn_training.ipynb](../notebooks/02_gnn_training.ipynb) | 圖神經網路訓練教學 |
| [03_hydra_configuration.ipynb](../notebooks/03_hydra_configuration.ipynb) | Hydra 配置系統教學 |

### 常用指令

```bash
# 基礎訓練
python src/train.py

# GPU 訓練
python src/train.py trainer=gpu

# 使用 MLflow 記錄
python src/train.py logger=mlflow

# GNN 實驗
python src/train.py experiment=cora_gcn

# 多 GPU 分散式訓練
python src/train.py trainer=ddp trainer.devices=4

# 超參數搜尋
python src/train.py -m hparams_search=mnist_optuna

# Debug 模式 (快速驗證)
python src/train.py debug=fdr
```

---

## 資料驗證框架

本專案內建資料驗證框架，確保資料品質：

### 核心功能

| 功能 | 說明 |
|------|------|
| 🔍 **三種資料類型** | Tabular、Tensor、Graph 驗證 |
| 📊 **Markdown 報告** | 自動生成驗證報告 |
| 🔄 **MLflow 整合** | 記錄 dataset 資訊與報告 |
| 📦 **版本追蹤** | Registry 管理已驗證資料集 |

### 使用方式

```bash
# 驗證資料集
uv run python scripts/validate_data.py data=mnist

# 查看 Registry
uv run python scripts/validate_data.py +show_registry=true
```

### 配置範例

```yaml
# configs/data/mnist.yaml
validation:
  enabled: true
  log_to_mlflow: true
  strict_mode: false
```

詳細說明請參考：[資料驗證文檔](data_validation_zh.md)

---

## 下一步

- 📖 閱讀 [快速開始指南](quickstart_zh.md)
- 🏗️ 了解 [專案架構](architecture_zh.md)
- 🔍 使用 [資料驗證](data_validation_zh.md)
- 📓 執行 [範例筆記本](../notebooks/)

