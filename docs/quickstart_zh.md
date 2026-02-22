# 快速開始指南

本指南將帶你從零開始，在 5 分鐘內完成第一次模型訓練。

## 1. 環境設置

### 方法一：使用 pip

```bash
# 克隆專案
git clone <repository-url>
cd lightning-hydra-template

# 建立虛擬環境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

# 安裝依賴
pip install -e .
```

### 方法二：使用 uv（推薦）

```bash
# 安裝 uv
pip install uv

# 同步依賴
uv sync

# 啟動環境
source .venv/bin/activate
```

### 方法三：使用 conda

```bash
conda env create -f environment.yaml
conda activate lightning-hydra
```

---

## 2. 第一次訓練

### 2.1 執行預設訓練

```bash
python src/train.py
```

這會：
- 自動下載 MNIST 資料集
- 使用預設的 3 層神經網路
- 訓練 10 個 epochs
- 輸出結果到 `logs/train/runs/`

### 2.2 查看訓練輸出

訓練完成後，你會看到類似的輸出：

```
[2024-01-15 10:30:00] Trainer will use gpu 1.
[2024-01-15 10:30:01] Starting training!
Epoch 1/10: 100%|██████████| 430/430 [00:15<00:00, val/acc=0.95]
Epoch 2/10: 100%|██████████| 430/430 [00:14<00:00, val/acc=0.97]
...
[2024-01-15 10:35:00] Training complete!
test/acc: 0.9750
```

### 2.3 輸出目錄結構

```
logs/train/runs/2024-01-15_10-30-00/
├── .hydra/
│   ├── config.yaml      # 完整配置
│   ├── hydra.yaml       # Hydra 設定
│   └── overrides.yaml   # 命令列覆寫
├── checkpoints/
│   ├── epoch_009.ckpt   # 最後 checkpoint
│   └── last.ckpt        # 最佳 checkpoint
└── train.log            # 訓練日誌
```

---

## 3. 常用訓練場景

### 3.1 使用 GPU 訓練

```bash
python src/train.py trainer=gpu
```

### 3.2 調整訓練參數

```bash
# 修改 epoch 數量
python src/train.py trainer.max_epochs=50

# 修改 batch size
python src/train.py data.batch_size=64

# 修改學習率
python src/train.py model.optimizer.lr=0.01

# 組合多個參數
python src/train.py trainer=gpu trainer.max_epochs=20 data.batch_size=128
```

### 3.3 使用日誌記錄

```bash
# 使用 MLflow
python src/train.py logger=mlflow

# 使用 TensorBoard
python src/train.py logger=tensorboard

# 使用 Weights & Biases
python src/train.py logger=wandb
```

### 3.4 執行實驗配置

```bash
# 使用預定義的實驗配置
python src/train.py experiment=cora_gcn
```

---

## 4. 理解訓練流程

### 4.1 訓練入口點

訓練從 `src/train.py` 開始：

```python
@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    # 應用額外設定（警告、列印配置等）
    extras(cfg)

    # 執行訓練
    metric_dict, _ = train(cfg)

    # 返回優化指標（用於超參數搜尋）
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )
    return metric_value
```

### 4.2 訓練函數

`train()` 函數的主要步驟：

```python
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 1. 設定隨機種子
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    # 2. 實例化資料模組
    datamodule = hydra.utils.instantiate(cfg.data)

    # 3. 實例化模型
    model = hydra.utils.instantiate(cfg.model)

    # 4. 實例化回調函數
    callbacks = instantiate_callbacks(cfg.get("callbacks"))

    # 5. 實例化日誌記錄器
    logger = instantiate_loggers(cfg.get("logger"))

    # 6. 實例化訓練器
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    # 7. 記錄超參數
    if logger:
        log_hyperparameters(object_dict)

    # 8. 訓練模型
    if cfg.get("train"):
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    # 9. 測試模型
    if cfg.get("test"):
        trainer.test(model=model, datamodule=datamodule, ckpt_path=best_ckpt_path)

    # 10. 返回指標
    return trainer.callback_metrics, {...}
```

### 4.3 配置組合

Hydra 會自動組合配置文件：

```yaml
# configs/train.yaml
defaults:
  - _self_
  - data: mnist           # 載入 configs/data/mnist.yaml
  - model: mnist          # 載入 configs/model/mnist.yaml
  - callbacks: default    # 載入 configs/callbacks/default.yaml
  - logger: null          # 不使用日誌記錄器
  - trainer: default      # 載入 configs/trainer/default.yaml
  - paths: default        # 載入 configs/paths/default.yaml
  - extras: default       # 載入 configs/extras/default.yaml
```

---

## 5. 評估模型

### 5.1 評估已訓練的模型

```bash
python src/eval.py ckpt_path="logs/train/runs/2024-01-15_10-30-00/checkpoints/epoch_009.ckpt"
```

### 5.2 評估配置

評估使用 `configs/eval.yaml`：

```yaml
defaults:
  - data: mnist
  - model: mnist
  - logger: null
  - trainer: default
  - paths: default
  - extras: default

task_name: "eval"
ckpt_path: ???  # 必須提供
```

---

## 6. Debug 模式

### 6.1 快速驗證

使用 debug 模式快速驗證程式碼是否正常：

```bash
# 限制為 1 batch 訓練/驗證/測試
python src/train.py debug=fdr

# 使用 profiler
python src/train.py debug=profiler

# 過擬合單一 batch（測試模型容量）
python src/train.py debug=overfit
```

### 6.2 列印詳細配置

```bash
# 列印完整配置樹
python src/train.py --cfg job
```

---

## 7. 下一步

- 📖 閱讀 [專案架構](architecture_zh.md) 了解完整結構
- 📓 執行 [MNIST 訓練教學](../notebooks/01_mnist_training.ipynb)
- 🎯 嘗試 [GNN 訓練](../notebooks/02_gnn_training.ipynb)
- ⚙️ 學習 [Hydra 配置系統](../notebooks/03_hydra_configuration.ipynb)

---

## 8. 常見問題

### Q: 找不到 CUDA/GPU？

```bash
# 確認 PyTorch 版本支援 CUDA
python -c "import torch; print(torch.cuda.is_available())"

# 明確指定 CPU
python src/train.py trainer=cpu
```

### Q: 記憶體不足？

```bash
# 減少 batch size
python src/train.py data.batch_size=32

# 使用梯度累積
python src/train.py trainer.accumulate_grad_batches=4
```

### Q: 如何恢復訓練？

```bash
python src/train.py ckpt_path="logs/train/runs/xxx/checkpoints/last.ckpt"
```

### Q: 如何查看所有可用選項？

```bash
# 列出所有配置組
python src/train.py --help

# 查看特定配置的選項
python src/train.py trainer=gpu --help
```
