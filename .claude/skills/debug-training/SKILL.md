---
name: debug-training
description: Debug ML training issues including NaN losses, slow convergence, memory errors, overfitting, and configuration problems. Use when user reports training errors, model not learning, CUDA out of memory, loss explosion, gradient issues, or needs to diagnose why training is failing.
---

# Debug Training

Diagnose and fix common ML training issues.

## Quick Diagnosis

### Issue Categories

| Symptom | Likely Cause | Jump to |
|---------|--------------|---------|
| NaN/Inf loss | Gradient explosion, bad data | [Loss Issues](#loss-issues) |
| Loss not decreasing | LR too low, bug in model | [Convergence](#convergence-issues) |
| CUDA OOM | Batch too large, memory leak | [Memory Issues](#memory-issues) |
| Val loss increases | Overfitting | [Overfitting](#overfitting) |
| Training very slow | Data loading bottleneck | [Performance](#performance-issues) |
| Config errors | Hydra misconfiguration | [Config Issues](#config-issues) |

## Debug Modes

Use built-in debug configs:

```bash
# Limit batches for quick testing
python src/train.py debug=limit

# Overfit on single batch
python src/train.py debug=overfit

# Find data issues
python src/train.py debug=fdr

# Run profiler
python src/train.py debug=profiler
```

## Loss Issues

### NaN/Inf Loss

**Diagnosis:**
```python
# Add to model
def on_before_optimizer_step(self, optimizer):
    for name, param in self.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"NaN gradient in {name}")
            if torch.isinf(param.grad).any():
                print(f"Inf gradient in {name}")
```

**Common causes:**
1. Learning rate too high
2. Missing data normalization
3. Division by zero in loss
4. Log of negative/zero values

**Solutions:**
```bash
# Lower learning rate
python src/train.py model.optimizer.lr=0.0001

# Add gradient clipping
python src/train.py trainer.gradient_clip_val=1.0

# Use mixed precision carefully
python src/train.py trainer.precision=32  # Try full precision first
```

### Loss Explosion

```bash
# Gradient clipping
python src/train.py trainer.gradient_clip_val=1.0 trainer.gradient_clip_algorithm=norm

# Lower learning rate
python src/train.py model.optimizer.lr=0.0001

# Check data normalization
python -c "
from src.data import YourDataModule
dm = YourDataModule()
dm.setup()
batch = next(iter(dm.train_dataloader()))
print(f'Mean: {batch[0].mean()}, Std: {batch[0].std()}')
"
```

## Convergence Issues

### Loss Not Decreasing

**Step 1: Verify model can learn**
```bash
python src/train.py debug=overfit
```

If loss doesn't decrease on single batch:
- Model architecture issue
- Loss function mismatch
- Data loading bug

**Step 2: Check learning rate**
```bash
# Try higher LR
python src/train.py model.optimizer.lr=0.01 trainer.max_epochs=10

# Try lower LR
python src/train.py model.optimizer.lr=0.0001 trainer.max_epochs=10
```

**Step 3: Inspect gradients**
```python
# Add gradient logging
def on_after_backward(self):
    grad_norms = {}
    for name, param in self.named_parameters():
        if param.grad is not None:
            grad_norms[name] = param.grad.norm().item()
    print(f"Gradient norms: {grad_norms}")
```

### Very Slow Convergence

```bash
# Try different optimizer
python src/train.py model.optimizer._target_=torch.optim.AdamW

# Add learning rate scheduler
python src/train.py model.scheduler._target_=torch.optim.lr_scheduler.CosineAnnealingLR
```

## Memory Issues

### CUDA Out of Memory

**Immediate fixes:**
```bash
# Reduce batch size
python src/train.py data.batch_size=16

# Use gradient accumulation
python src/train.py trainer.accumulate_grad_batches=4 data.batch_size=8

# Enable mixed precision
python src/train.py trainer.precision=16

# Reduce model size
python src/train.py model.backbone.hidden_channels=32
```

**Find memory usage:**
```python
import torch
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

### Memory Leak

```python
# Check for growing memory
def on_train_batch_end(self, outputs, batch, batch_idx):
    if batch_idx % 100 == 0:
        print(f"Batch {batch_idx}: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
```

Common causes:
- Storing tensors in lists without `.detach()`
- Not clearing cache: `torch.cuda.empty_cache()`
- Accumulating history in metrics

## Overfitting

### Symptoms
- Training loss decreases, validation loss increases
- Large gap between train and val metrics

### Solutions

```bash
# Add dropout
python src/train.py model.backbone.dropout=0.5

# Add weight decay
python src/train.py model.optimizer.weight_decay=0.01

# Early stopping (already in default callbacks)
python src/train.py callbacks.early_stopping.patience=10

# Reduce model size
python src/train.py model.backbone.hidden_channels=32 model.backbone.num_layers=2

# Data augmentation (if applicable)
# Add in DataModule
```

### Monitor Overfitting

```python
def on_validation_epoch_end(self):
    train_loss = self.trainer.callback_metrics.get("train/loss", 0)
    val_loss = self.trainer.callback_metrics.get("val/loss", 0)
    gap = val_loss - train_loss
    print(f"Train-Val Gap: {gap:.4f}")
    if gap > 0.1:  # Threshold
        print("Warning: Possible overfitting")
```

## Performance Issues

### Slow Data Loading

**Diagnosis:**
```bash
python src/train.py debug=profiler
```

**Solutions:**
```bash
# Increase workers
python src/train.py data.num_workers=4

# Enable pin memory
python src/train.py data.pin_memory=true

# Use persistent workers
# Add in DataModule: persistent_workers=True
```

### Slow Training Step

```python
# Profile training step
import torch.profiler

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    model.training_step(batch, 0)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

## Config Issues

### Hydra Errors

**Print resolved config:**
```bash
python src/train.py --cfg job
```

**Common issues:**

1. **Interpolation not resolving:**
```yaml
# Wrong: missing data config
backbone:
  in_channels: ${data.num_features}  # Error if data not loaded

# Fix: Ensure defaults are correct
defaults:
  - data: your_data
  - model: your_model
```

2. **Target class not found:**
```yaml
# Check import path
_target_: src.models.your_module.YourModule  # Must be importable
```

3. **Override not working:**
```bash
# Use correct override syntax
python src/train.py model.backbone.hidden_channels=128  # Correct
python src/train.py model/backbone=gcn  # For switching configs
```

### Validate Config

```bash
# Dry run to check config
python src/train.py --cfg job --resolve

# Check specific group
python src/train.py --cfg group=model
```

## Debugging Checklist

1. [ ] `trainer.fast_dev_run=true` passes
2. [ ] `debug=overfit` shows decreasing loss
3. [ ] No NaN/Inf in loss or gradients
4. [ ] Data shapes are correct
5. [ ] Config resolves without errors
6. [ ] Memory usage is stable
7. [ ] No warnings in console output

## Quick Fixes Reference

| Problem | Command |
|---------|---------|
| Test code works | `trainer.fast_dev_run=true` |
| Test model learns | `debug=overfit` |
| Lower LR | `model.optimizer.lr=0.0001` |
| Clip gradients | `trainer.gradient_clip_val=1.0` |
| Reduce batch | `data.batch_size=16` |
| Mixed precision | `trainer.precision=16` |
| More workers | `data.num_workers=4` |
| CPU only | `trainer.accelerator=cpu` |
