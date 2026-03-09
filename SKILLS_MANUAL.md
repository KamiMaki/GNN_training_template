# ML 專案 Skills 使用手冊

本專案內建 14 個 Claude Code Skills，涵蓋 ML 專案開發的完整生命週期。以下按照 **專案開發時間順序** 說明各 skill 的用途與使用時機。

---

## 總覽

| # | Skill | 階段 | 用途 |
|---|---|---|---|
| 1 | `migrate-code` | 專案啟動 | 將現有 code 搬進框架 |
| 2 | `add-module` | 模型開發 | 新增 backbone、head、DataModule |
| 3 | `refactor-config` | 設定管理 | 管理與除錯 Hydra 設定檔 |
| 4 | `feature-engineering` | 資料準備 | 特徵工程與資料前處理 |
| 5 | `data-inspect` | 資料驗證 | 資料品質檢查與 EDA |
| 6 | `loss-design` | 訓練設計 | 自訂 loss function |
| 7 | `test-validate` | 品質保證 | 寫測試、跑測試 |
| 8 | `run-experiment` | 實驗執行 | 啟動訓練實驗 |
| 9 | `experiment-tracking` | 實驗追蹤 | MLflow/TensorBoard 管理 |
| 10 | `debug-training` | 問題排除 | 除錯訓練問題 |
| 11 | `hparams-search` | 超參數優化 | Optuna 超參數搜索 |
| 12 | `analyze-results` | 結果分析 | 分析與比較實驗結果 |
| 13 | `visualize` | 視覺化 | 繪製圖表與分析圖 |
| 14 | `performance-analysis` | 效能優化 | 瓶頸分析與效能提升 |
| 15 | `reproduce-paper` | 論文復現 | 復現論文模型與結果 |
| 16 | `deploy-model` | 部署 | 模型匯出與推論腳本 |

---

## 階段一：專案啟動

### 1. `migrate-code` — 程式碼遷移

**使用時機**：你有一份現成的 notebook、腳本或研究 prototype，想要整合到這個框架中。

**觸發方式**：
- 「我有一個 notebook 想搬進來」
- 「把這個程式碼轉成 Lightning 格式」
- 「把這個模型整合到專案中」

**工作流程**：
1. 分析原始碼中的所有組件（資料載入、模型架構、訓練邏輯、超參數）
2. 對應到專案結構（DataModule → `src/data/`、Backbone → `src/models/components/backbones/`）
3. 逐一轉換，建立對應的 Hydra config
4. 執行 `fast_dev_run` 驗證遷移成功

**範例**：
```
「我有一個在 Colab 上跑的 GNN notebook，用 PyG 做 node classification，
  想搬到這個專案裡。notebook 在 notebooks/my_research.ipynb」
```

---

### 2. `reproduce-paper` — 論文復現

**使用時機**：需要實作論文中的模型架構或復現實驗結果。

**觸發方式**：
- 「幫我實作這篇論文的模型」
- 「復現 GCN 論文的 Cora 實驗結果」
- 「照這篇 arXiv paper 做一個 backbone」

**工作流程**：
1. 從論文中提取完整規格（架構、超參數、資料處理）
2. 實作為專案組件（backbone + head + DataModule）
3. 建立 experiment config，完全對應論文設定
4. 多 seed 執行，與論文數據比較

---

## 階段二：模型與資料開發

### 3. `add-module` — 新增模組 (既有)

**使用時機**：需要新增一個 backbone、head、LightningModule 或 DataModule。

**觸發方式**：
- 「新增一個 Transformer backbone」
- 「加一個 regression head」
- 「建立一個新的 DataModule 來讀 CSV 資料」

**工作流程**：
1. 確認模組類型與需求
2. 依照專案模板寫 code（含 type hints、docstring）
3. 建立 Hydra YAML config
4. 註冊到 `__init__.py`
5. 執行 `fast_dev_run` 驗證

---

### 4. `refactor-config` — 設定檔管理

**使用時機**：遇到 Hydra 設定錯誤、需要重組 config 結構、或不了解 config 如何運作。

**觸發方式**：
- 「InterpolationKeyError 怎麼修」
- 「config 解析失敗」
- 「怎麼加一個新的 config group」
- 「幫我看看 config 哪裡寫錯」

**常用指令**：
```bash
# 查看完整解析後的 config
python src/train.py experiment=your_exp --cfg job

# 查看可用的 config 選項
python src/train.py --help
```

---

### 5. `feature-engineering` — 特徵工程

**使用時機**：需要對原始資料做前處理、轉換、或建立新特徵。

**觸發方式**：
- 「幫我做 feature engineering」
- 「怎麼處理 missing values」
- 「需要 normalize features」
- 「加 data augmentation」

**重要原則**：
- 所有 transform 只在 training data 上 fit
- 前處理邏輯放在 DataModule 的 `setup()` 中
- Random augmentation 要可以 seed

---

### 6. `data-inspect` — 資料檢查

**使用時機**：訓練前想了解資料品質、分佈、維度等資訊。

**觸發方式**：
- 「看一下資料長什麼樣」
- 「檢查 class distribution」
- 「有沒有 missing values」
- 「做 EDA」

**檢查項目**：
- Batch shape 與 dtype
- NaN / Inf 值
- Class imbalance
- Feature scale
- Train/val 資料洩漏

---

### 7. `loss-design` — Loss 函數設計

**使用時機**：需要自訂 loss function、處理 class imbalance、或設計 multi-task loss。

**觸發方式**：
- 「用 focal loss 處理不平衡資料」
- 「設計 multi-task loss」
- 「加 label smoothing」
- 「自訂 loss function」

**提供的方案**：
- Focal Loss（class imbalance）
- Weighted CrossEntropy
- Multi-task loss（固定權重或 uncertainty weighting）
- Label smoothing
- 自訂 regularization terms

---

## 階段三：實驗與訓練

### 8. `test-validate` — 測試驗證

**使用時機**：訓練前驗證組件是否正確，或新增單元測試。

**觸發方式**：
- 「跑一下 tests」
- 「幫這個 module 寫測試」
- 「驗證新加的 code 沒問題」

**測試層級**（從快到慢）：
1. Config tests — config 能正確解析
2. Component tests — backbone/head forward pass
3. DataModule tests — 資料載入與 shape
4. Integration tests — 完整訓練流程

---

### 9. `run-experiment` — 實驗執行 (既有)

**使用時機**：準備好一切後，啟動訓練實驗。

**觸發方式**：
- 「開始訓練」
- 「跑這個實驗」
- 「用 notebook 做實驗」

**標準流程**：
```bash
# Step 1: Sanity check
python src/train.py experiment=your_exp trainer.fast_dev_run=true

# Step 2: Overfitting test
python src/train.py experiment=your_exp debug=overfit

# Step 3: Full training
python src/train.py experiment=your_exp logger=mlflow
```

---

### 10. `experiment-tracking` — 實驗追蹤

**使用時機**：設定 logger、查看實驗歷史、比較不同 run。

**觸發方式**：
- 「設定 MLflow」
- 「怎麼比較不同 run」
- 「查看實驗紀錄」
- 「啟動 TensorBoard」

**常用指令**：
```bash
# 啟動 MLflow UI
mlflow ui --backend-store-uri mlruns/ --port 5000

# 啟動 TensorBoard
tensorboard --logdir logs/
```

---

## 階段四：問題排除與優化

### 11. `debug-training` — 訓練除錯 (既有)

**使用時機**：訓練出現問題（loss 爆炸、不收斂、OOM 等）。

**觸發方式**：
- 「loss 變 NaN 了」
- 「CUDA out of memory」
- 「模型不收斂」
- 「training 很慢」

**快速診斷**：
```bash
python src/train.py experiment=your_exp debug=limit    # 限制 batch 數
python src/train.py experiment=your_exp debug=overfit   # 測試學習能力
python src/train.py experiment=your_exp debug=profiler  # 效能分析
```

---

### 12. `hparams-search` — 超參數搜索 (既有)

**使用時機**：找到模型的最佳超參數組合。

**觸發方式**：
- 「找最佳 learning rate」
- 「跑 HPO」
- 「用 Optuna 搜索超參數」

**快速開始**：
```bash
python src/train.py -m hparams_search=your_search
```

---

### 13. `performance-analysis` — 效能分析

**使用時機**：訓練太慢、GPU 使用率低、想找出瓶頸。

**觸發方式**：
- 「為什麼訓練這麼慢」
- 「分析 GPU 使用率」
- 「找出效能瓶頸」
- 「audit 整個 pipeline」

**分析項目**：
- Data loading vs. compute 時間比
- GPU utilization
- Memory usage 與洩漏偵測
- Reliability audit checklist

---

## 階段五：分析與產出

### 14. `analyze-results` — 結果分析 (既有)

**使用時機**：訓練完成後分析結果、比較實驗。

**觸發方式**：
- 「比較這兩個實驗」
- 「分析 training curves」
- 「哪組超參數最好」

---

### 15. `visualize` — 視覺化

**使用時機**：需要繪製任何圖表（訓練曲線、分佈圖、混淆矩陣等）。

**觸發方式**：
- 「畫 training curves」
- 「plot confusion matrix」
- 「把這個 DataFrame 視覺化」
- 「畫一個比較圖」

**風格規範**：
- 預設使用 seaborn darkgrid theme
- Title ≥ 14pt, labels ≥ 12pt, ticks ≥ 10pt
- 所有圖存到 `figures/` 目錄
- 自動處理 DataFrame、迴圈繪圖

---

### 16. `deploy-model` — 模型部署

**使用時機**：訓練完成後，匯出模型用於推論或部署。

**觸發方式**：
- 「匯出成 ONNX」
- 「建立 inference script」
- 「從 checkpoint 載入模型做預測」
- 「部署模型」

**匯出格式**：
- PyTorch state_dict（最簡單）
- TorchScript（可攜式 PyTorch）
- ONNX（跨框架通用）

---

## 典型開發流程

```
1. 收到新任務/資料
   ├── 有現成 code → /migrate-code
   └── 從論文開始 → /reproduce-paper

2. 開發模型組件
   ├── /add-module (backbone, head, DataModule)
   ├── /feature-engineering (資料前處理)
   ├── /loss-design (自訂 loss)
   └── /refactor-config (設定檔管理)

3. 驗證與檢查
   ├── /data-inspect (資料品質)
   └── /test-validate (單元測試)

4. 訓練實驗
   ├── /run-experiment (啟動訓練)
   ├── /experiment-tracking (設定追蹤)
   └── /debug-training (問題排除)

5. 優化
   ├── /hparams-search (超參數搜索)
   └── /performance-analysis (效能瓶頸)

6. 分析與產出
   ├── /analyze-results (實驗比較)
   ├── /visualize (繪圖)
   └── /deploy-model (模型匯出)
```

---

## 注意事項

- 所有 skill 都遵循本專案的 **backbone + head** 架構模式
- Config 使用 **Hydra** 管理，所有超參數都應外部化到 YAML
- 模型使用 `hydra.utils.instantiate()` 搭配 `_target_` 建立
- Optimizer 使用 `_partial_: true` 做延遲實例化
- `nn.Module` 參數傳入 `save_hyperparameters()` 時要用 `ignore=`
- 視覺化統一使用 **seaborn darkgrid** theme
- 實驗追蹤建議使用 **MLflow**
