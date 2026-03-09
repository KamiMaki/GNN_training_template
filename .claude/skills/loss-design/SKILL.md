---
name: loss-design
description: Design and implement custom loss functions, multi-task losses, and training objectives. Use when user wants to create a custom loss function, combine multiple losses, implement weighted loss, handle class imbalance with loss weighting, add regularization terms, implement contrastive or self-supervised losses. Also triggers on "custom loss", "loss function", "class weights", "focal loss", "multi-task loss", "weighted loss", "imbalanced classes", "label smoothing", or any request about training objectives and loss design.
---

# Loss Design

Design and implement loss functions for various ML tasks.

## Standard Losses (built-in)

| Task | Loss | PyTorch Class |
|---|---|---|
| Classification | Cross-entropy | `nn.CrossEntropyLoss` |
| Binary classification | Binary CE | `nn.BCEWithLogitsLoss` |
| Regression | MSE | `nn.MSELoss` |
| Regression (robust) | Smooth L1 | `nn.SmoothL1Loss` |
| Ranking | Margin | `nn.MarginRankingLoss` |

## Handling Class Imbalance

### Weighted Cross-Entropy

```python
# Compute class weights from training data
from sklearn.utils.class_weight import compute_class_weight

def get_class_weights(labels):
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return torch.tensor(weights, dtype=torch.float32)

# In your head or module
class_weights = get_class_weights(train_labels)
self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)
```

### Focal Loss

Reduces loss for well-classified examples, focusing on hard cases:

```python
class FocalLoss(nn.Module):
    """Focal Loss for class-imbalanced datasets.

    Lin et al., "Focal Loss for Dense Object Detection", 2017.
    gamma=0 is equivalent to CrossEntropyLoss.
    Higher gamma focuses more on hard examples.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha  # class weights tensor
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
```

### Label Smoothing

```python
# Built into CrossEntropyLoss
self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
```

## Multi-Task Loss

### Weighted Sum

```python
class MultiTaskLoss(nn.Module):
    """Combine multiple loss functions with fixed weights."""
    def __init__(self, losses, weights=None):
        super().__init__()
        self.losses = nn.ModuleDict(losses)
        self.weights = weights or {name: 1.0 for name in losses}

    def forward(self, predictions, targets):
        total_loss = 0
        loss_dict = {}
        for name, loss_fn in self.losses.items():
            loss = loss_fn(predictions[name], targets[name])
            loss_dict[name] = loss.item()
            total_loss += self.weights[name] * loss
        loss_dict["total"] = total_loss.item()
        return total_loss, loss_dict
```

### Uncertainty Weighting (Kendall et al.)

Learns task weights automatically:

```python
class UncertaintyWeightedLoss(nn.Module):
    """Multi-task loss with learnable uncertainty weights.

    Kendall et al., "Multi-Task Learning Using Uncertainty to
    Weigh Losses for Scene Geometry and Semantics", 2018.
    """
    def __init__(self, num_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses):
        total = 0
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total += precision * loss + self.log_vars[i]
        return total
```

## Custom Loss in Head

Implement in the head's `compute_loss()`:

```python
class YourHead(BaseHead):
    def __init__(self, in_channels, out_channels, loss_type="ce", gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.classifier = nn.Linear(in_channels, out_channels)

        if loss_type == "ce":
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        elif loss_type == "focal":
            self.loss_fn = FocalLoss(gamma=gamma)
        elif loss_type == "bce":
            self.loss_fn = nn.BCEWithLogitsLoss()

    def compute_loss(self, pred, target):
        return self.loss_fn(pred, target)
```

### Config for custom loss

```yaml
# configs/model/head/your_head.yaml
_target_: src.models.components.heads.your_head.YourHead
in_channels: ${model.backbone.out_channels}
out_channels: ${data.num_classes}
loss_type: "focal"
gamma: 2.0
label_smoothing: 0.0
```

## Regularization Losses

Add regularization terms in the LitModule:

```python
class YourModule(LightningModule):
    def training_step(self, batch, batch_idx):
        pred = self(batch)
        task_loss = self.head.compute_loss(pred, batch.y)

        # L1 regularization
        l1_lambda = 1e-5
        l1_norm = sum(p.abs().sum() for p in self.parameters())

        # Total loss
        loss = task_loss + l1_lambda * l1_norm

        self.log("train/task_loss", task_loss)
        self.log("train/l1_reg", l1_lambda * l1_norm)
        self.log("train/loss", loss)
        return loss
```

## Loss Selection Guide

| Scenario | Recommended Loss |
|---|---|
| Balanced classification | `CrossEntropyLoss` |
| Imbalanced classification | `FocalLoss` or weighted `CrossEntropyLoss` |
| Regression | `MSELoss` (if Gaussian) or `SmoothL1Loss` (if outliers) |
| Multi-label | `BCEWithLogitsLoss` |
| Multi-task | `MultiTaskLoss` with learned weights |
| Overconfident model | `CrossEntropyLoss(label_smoothing=0.1)` |
| Noisy labels | `FocalLoss` with low gamma or label smoothing |
