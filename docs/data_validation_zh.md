# 資料驗證框架 (Data Validation Framework)

本文檔說明資料驗證框架的設計、使用方式，以及與 MLflow 的整合。

---

## 1. 概述

資料驗證框架提供：

- **三種資料類型驗證**：表格資料 (Tabular)、張量資料 (Tensor)、圖資料 (Graph)
- **Markdown 驗證報告**：人類可讀的驗證結果
- **MLflow 整合**：自動記錄資料集資訊和驗證報告
- **Dataset Registry**：管理已驗證資料集的版本追蹤

### 核心優點

| 功能 | 說明 |
|------|------|
| 🔍 **資料品質檢查** | 缺失值、異常值、NaN/Inf、資料型態等 |
| 📊 **Markdown 報告** | 自動生成人類可讀的驗證報告 |
| 🔄 **MLflow 整合** | 自動記錄 dataset name/version/checksum |
| 📦 **版本追蹤** | Registry 管理已驗證資料集 |
| ⚡ **自動驗證** | DataModule 載入時自動執行驗證 |

---

## 2. 目錄結構

```
src/data/validation/
├── __init__.py          # 公開 API
├── validators.py        # 驗證器類別
│   ├── BaseValidator
│   ├── TabularValidator
│   ├── TensorValidator
│   └── GraphValidator
├── schemas.py           # Schema 定義
│   ├── TabularSchema
│   ├── TensorSchema
│   └── GraphSchema
├── results.py           # 驗證結果
│   ├── ValidationResult
│   ├── CheckResult
│   └── DatasetMetadata
├── registry.py          # 資料集 Registry
│   └── DatasetRegistry
└── mixin.py             # DataModule Mixin
    └── ValidatedDataModuleMixin
```

---

## 3. 快速開始

### 3.1 智能驗證（推薦）

`smart_validate()` 會自動檢查資料是否已被註冊，避免重複驗證：

```python
from src.data.validation import TabularValidator, DatasetRegistry
import pandas as pd

# 載入資料
df = pd.read_csv("data.csv")

# 智能驗證：檢查 Registry → 已註冊則跳過 → 未註冊則驗證並註冊
registry = DatasetRegistry()
result = registry.smart_validate(df, "my_dataset", TabularValidator())

# 返回值
print(f"狀態: {result.status}")     # "skipped" 或 "validated" 或 "failed"
print(f"訊息: {result.message}")    # 詳細訊息
print(f"是否有效: {result.is_valid}")
```

| 狀態 | 說明 |
|------|------|
| `skipped` | 資料已註冊且有效，跳過驗證 |
| `validated` | 執行完整驗證並通過，已自動註冊 |
| `failed` | 驗證失敗 |

### 3.2 程式碼使用

```python
from src.data.validation import (
    TabularValidator,
    TensorValidator,
    GraphValidator,
    TabularSchema,
    DatasetRegistry,
)
import pandas as pd

# 創建驗證器
schema = TabularSchema(
    required_columns=["feature1", "feature2", "label"],
    max_missing_ratio=0.1,
    detect_outliers=True,
)
validator = TabularValidator(schema=schema)

# 執行驗證
df = pd.read_csv("data.csv")
result = validator.validate(df, name="my_dataset")

# 查看結果
print(result.to_markdown())

# 記錄到 MLflow
result.log_to_mlflow()
```


### 3.3 CLI 工具

```bash
# 驗證 MNIST 資料集
uv run python scripts/validate_data.py data=mnist

# 驗證並註冊到 Registry
uv run python scripts/validate_data.py data=penguins +register=true

# 顯示 Registry 內容
uv run python scripts/validate_data.py +show_registry=true
```

### 3.4 配置啟用

在 DataModule 配置中加入驗證設定：

```yaml
# configs/data/mnist.yaml
_target_: src.data.MNISTDataModule
data_dir: ${paths.data_dir}
batch_size: 64

validation:
  enabled: true
  strict_mode: false
  log_to_mlflow: true
  auto_register: false
```

---

## 4. 驗證器詳解

### 4.1 TabularValidator (表格資料)

適用於 Pandas DataFrame，支援以下檢查：

| 檢查項目 | 說明 | Schema 參數 |
|----------|------|-------------|
| 必填欄位 | 檢查必要欄位是否存在 | `required_columns` |
| 缺失值 | 缺失值比例檢查 | `max_missing_ratio` |
| 重複行 | 重複資料檢查 | `check_duplicates` |
| 資料型態 | 欄位型態驗證 | `columns` |
| 數值範圍 | 數值欄位範圍檢查 | `columns[col].min_value/max_value` |
| 異常值 | IQR 或 Z-score 異常值檢測 | `detect_outliers`, `outlier_method` |

```python
from src.data.validation import TabularValidator, TabularSchema

schema = TabularSchema(
    required_columns=["age", "income", "status"],
    max_missing_ratio=0.05,
    detect_outliers=True,
    outlier_method="iqr",  # "iqr" 或 "zscore"
    outlier_threshold=1.5,
    check_duplicates=True,
)

validator = TabularValidator(schema=schema, strict=False)
result = validator.validate(df, name="customer_data")
```

### 4.2 TensorValidator (張量資料)

適用於 PyTorch Tensor 和 Dataset，支援以下檢查：

| 檢查項目 | 說明 | Schema 參數 |
|----------|------|-------------|
| 形狀 | Tensor 維度檢查 | `expected_shape` |
| 資料型態 | dtype 驗證 | `dtype` |
| NaN 值 | NaN 值檢測 | `check_nan` |
| Inf 值 | 無窮大值檢測 | `check_inf` |
| 數值範圍 | 數值範圍檢查 | `value_range` |
| 正規化 | 正規化狀態檢查 | `check_normalized` |

```python
from src.data.validation import TensorValidator, TensorSchema
import torch

schema = TensorSchema(
    expected_shape=(None, 3, 224, 224),  # None 表示任意大小
    dtype=torch.float32,
    check_nan=True,
    check_inf=True,
    value_range=(0.0, 1.0),
)

validator = TensorValidator(schema=schema)
result = validator.validate(image_tensor, name="image_dataset")
```

### 4.3 GraphValidator (圖資料)

適用於 PyTorch Geometric Data，支援以下檢查：

| 檢查項目 | 說明 | Schema 參數 |
|----------|------|-------------|
| 節點數 | 節點數量範圍 | `min_nodes`, `max_nodes` |
| 邊數 | 邊數量範圍 | `min_edges`, `max_edges` |
| edge_index | 索引有效性 | `check_edge_index_bounds` |
| 自環 | 自環邊檢測 | `allow_self_loops` |
| 孤立節點 | 孤立節點檢測 | `allow_isolated_nodes` |
| 連通性 | 圖連通性檢查 | `require_connected` |
| 節點特徵 | 節點特徵維度 | `node_feature_dim` |
| 邊特徵 | 邊特徵維度 | `edge_feature_dim` |

```python
from src.data.validation import GraphValidator, GraphSchema

schema = GraphSchema(
    node_feature_dim=128,
    num_classes=7,
    allow_self_loops=False,
    require_connected=False,
    check_edge_index_bounds=True,
)

validator = GraphValidator(schema=schema)
result = validator.validate(pyg_data, name="citation_graph")
```

---

## 5. Dataset Registry

Registry 提供資料集版本管理功能：

```python
from src.data.validation import DatasetRegistry

# 初始化 Registry
registry = DatasetRegistry("data/.registry")

# 註冊已驗證資料集
result = validator.validate(data, name="my_dataset")
info = registry.register(result, tags={"version": "v1.0"})

# 查詢已驗證資料集
datasets = registry.get_validated_datasets()  # ["my_dataset"]
versions = registry.get_all_versions("my_dataset")
latest = registry.get_latest_version("my_dataset")
best = registry.get_best_dataset("my_dataset", require_valid=True)

# 查詢驗證歷史
history = registry.get_validation_history("my_dataset")

# 檢查是否已驗證
is_valid = registry.is_validated("my_dataset", checksum="abc123")

# 生成 Markdown 報告
print(registry.to_markdown())
```

### Registry 目錄結構

```
data/.registry/
├── registry.json          # 主索引文件
├── validations/           # 驗證報告
│   ├── dataset_v1.md
│   └── dataset_v2.md
└── checksums/             # Checksum 記錄
```

---

## 6. MLflow 整合

驗證結果可自動記錄到 MLflow：

### 記錄內容

| 類型 | 名稱 | 說明 |
|------|------|------|
| **Parameter** | `dataset/name` | 資料集名稱 |
| **Parameter** | `dataset/version` | 版本號 |
| **Parameter** | `dataset/data_type` | 資料類型 |
| **Parameter** | `dataset/num_samples` | 樣本數 |
| **Parameter** | `dataset/checksum` | MD5 checksum |
| **Tag** | `dataset.name` | 資料集名稱 |
| **Tag** | `dataset.validated` | 是否通過驗證 |
| **Metric** | `validation/passed_checks` | 通過檢查數 |
| **Metric** | `validation/failed_checks` | 失敗檢查數 |
| **Artifact** | `data_validation/*.md` | Markdown 報告 |

### 使用方式

```python
import mlflow

mlflow.start_run()

# 驗證資料
result = validator.validate(data, name="mnist")

# 記錄到 MLflow
result.log_to_mlflow()

mlflow.end_run()
```

---

## 7. DataModule 整合

使用 `ValidatedDataModuleMixin` 輕鬆整合驗證功能：

```python
from lightning import LightningDataModule
from src.data.validation.mixin import ValidatedDataModuleMixin
from src.data.validation import TabularValidator, TabularSchema

class MyDataModule(ValidatedDataModuleMixin, LightningDataModule):
    def __init__(self, data_dir, validation=None):
        super().__init__()
        if validation is not None:
            self.configure_validation(validation)
    
    def setup(self, stage=None):
        # 載入資料...
        self.data_train = ...
        
        # 自動執行驗證
        self.run_validation_if_enabled()
    
    def _get_validator(self):
        """返回適當的驗證器"""
        return TabularValidator(schema=TabularSchema(...))
    
    def _get_data_for_validation(self):
        """返回要驗證的資料"""
        return self.raw_data
    
    def _get_dataset_name(self):
        """返回資料集名稱"""
        return "my_dataset"
```

---

## 8. 配置參考

### validation.yaml

```yaml
# configs/data/validation.yaml

# 是否啟用驗證
enabled: true

# 嚴格模式：驗證失敗時中止訓練
strict_mode: false

# 自動記錄到 MLflow
log_to_mlflow: true

# 自動註冊到 Registry
auto_register: false

# Registry 路徑
registry_path: ${paths.data_dir}/.registry

# Tabular 資料設定
tabular:
  max_missing_ratio: 0.1
  detect_outliers: true
  outlier_method: "iqr"
  outlier_threshold: 1.5

# Tensor 資料設定
tensor:
  check_nan: true
  check_inf: true

# Graph 資料設定
graph:
  allow_self_loops: false
  require_connected: false
```

---

## 9. 最佳實踐

### ✅ 建議做法

1. **在訓練前驗證資料**
   ```bash
   uv run python scripts/validate_data.py data=mnist
   ```

2. **使用 Registry 追蹤資料版本**
   ```python
   registry.register(result, tags={"experiment": "exp_001"})
   ```

3. **啟用 MLflow 整合**
   ```yaml
   validation:
     enabled: true
     log_to_mlflow: true
   ```

4. **設定合理的閾值**
   ```python
   schema = TabularSchema(max_missing_ratio=0.05)  # 5% 缺失值上限
   ```

### ❌ 避免做法

1. 不要在生產環境使用 `strict_mode: true` 除非確定資料品質
2. 不要忽略驗證警告 (warnings)
3. 不要跳過圖資料的 edge_index 邊界檢查

---

## 10. 疑難排解

### 常見問題

**Q: 驗證太慢？**
- 使用 `check_normalized=false` 跳過正規化檢查
- 減少 outlier 檢測的欄位數

**Q: 如何自訂檢查？**
- 繼承 `BaseValidator` 實作自訂驗證邏輯

**Q: MLflow 記錄失敗？**
- 確保 MLflow run 已啟動 (`mlflow.start_run()`)
- 檢查 tracking URI 設定
