---
name: feature-engineering
description: Design and implement feature engineering pipelines for tabular, graph, and image data. Use when user wants to create new features, apply transformations, normalize data, encode categorical variables, handle missing values, augment data, or build preprocessing pipelines. Also triggers on "feature engineering", "data augmentation", "preprocessing", "normalize features", "encode categories", "handle missing values", "create features", "transform data", or any request about preparing raw data for model training.
---

# Feature Engineering

Build reproducible feature engineering and data preprocessing pipelines.

## Principles

1. **All transforms in DataModule**: Preprocessing lives in `setup()` or as transform functions — never in the model
2. **Fit on train only**: Statistics (mean, std, encoder mappings) come from training data only
3. **Reproducible**: Seeded random transforms, saved transform parameters
4. **Configurable**: Transform parameters exposed in Hydra config

## Tabular Features

### Numeric Preprocessing

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class YourDataModule(LightningDataModule):
    def setup(self, stage=None):
        # Load raw data
        df = pd.read_csv(self.hparams.data_dir + "/data.csv")

        # Split BEFORE fitting transforms
        train_df, val_df, test_df = self._split(df)

        # Fit scaler on TRAIN only
        self.scaler = StandardScaler()
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns
        self.scaler.fit(train_df[numeric_cols])

        # Transform all splits
        train_df[numeric_cols] = self.scaler.transform(train_df[numeric_cols])
        val_df[numeric_cols] = self.scaler.transform(val_df[numeric_cols])
        test_df[numeric_cols] = self.scaler.transform(test_df[numeric_cols])
```

### Categorical Encoding

```python
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

def encode_categoricals(train_df, val_df, test_df, cat_cols):
    """Encode categorical columns. Fit on train, transform all."""
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        val_df[col] = le.transform(val_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
        encoders[col] = le
    return train_df, val_df, test_df, encoders
```

### Missing Value Handling

```python
def handle_missing(df, strategy="median"):
    """Handle missing values with configurable strategy."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    if strategy == "median":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    elif strategy == "mean":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    elif strategy == "zero":
        df[numeric_cols] = df[numeric_cols].fillna(0)

    # Categorical: fill with mode or "unknown"
    for col in cat_cols:
        df[col] = df[col].fillna("unknown")

    return df
```

### Feature Creation Patterns

```python
# Interaction features
df["feature_a_x_b"] = df["feature_a"] * df["feature_b"]

# Ratio features
df["ratio_a_b"] = df["feature_a"] / (df["feature_b"] + 1e-8)

# Binning
df["age_bin"] = pd.cut(df["age"], bins=[0, 18, 35, 55, 100], labels=[0, 1, 2, 3])

# Time features
df["day_of_week"] = pd.to_datetime(df["date"]).dt.dayofweek
df["month"] = pd.to_datetime(df["date"]).dt.month
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Rolling statistics
df["rolling_mean_7"] = df.groupby("group")["value"].transform(lambda x: x.rolling(7).mean())

# Target encoding (fit on train only!)
target_means = train_df.groupby("category")["target"].mean()
train_df["cat_target_enc"] = train_df["category"].map(target_means)
val_df["cat_target_enc"] = val_df["category"].map(target_means)
```

## Graph Features

### Node Feature Engineering

```python
import torch_geometric.transforms as T

# Common graph transforms
transforms = T.Compose([
    T.NormalizeFeatures(),          # L1 normalize node features
    T.AddSelfLoops(),               # Add self-loops to adjacency
    T.ToUndirected(),               # Make graph undirected
    T.LocalDegreeProfile(),         # Add degree-based features
])

# Structural features
def add_structural_features(data):
    """Add graph-structural features to node attributes."""
    from torch_geometric.utils import degree
    deg = degree(data.edge_index[0], num_nodes=data.num_nodes)
    data.x = torch.cat([data.x, deg.unsqueeze(1)], dim=1)
    return data
```

### Data Augmentation (Graph)

```python
# Configured in configs/data/ or as transforms
augmentations = T.Compose([
    T.FeatureMasking(p=0.1),        # Randomly mask features
    T.EdgePerturbation(add=0.05, drop=0.05),  # Perturb edges
])
```

## Image Augmentation

```python
from torchvision import transforms

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
])
```

## Config Pattern

```yaml
# configs/data/your_data.yaml
_target_: src.data.your_datamodule.YourDataModule
data_dir: ${paths.data_dir}
batch_size: 32

# Feature engineering config
scaler: "standard"          # standard, minmax, robust, none
missing_strategy: "median"  # median, mean, zero, drop
categorical_encoding: "label"  # label, onehot, target

# Augmentation config
augment_train: true
augment_prob: 0.5
```

## Checklist

- [ ] All transforms fit on training data ONLY
- [ ] Validation/test use training-fitted transforms
- [ ] Missing values handled before encoding
- [ ] Feature scales are appropriate for the model
- [ ] No data leakage through feature engineering
- [ ] Random augmentations are seeded for reproducibility
- [ ] Transform parameters are saved for inference
