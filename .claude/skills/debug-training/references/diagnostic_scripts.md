# Diagnostic Scripts

Useful scripts for debugging training issues.

## Data Validation

```python
#!/usr/bin/env python3
"""Validate data module and check for common issues."""

import torch
import rootutils
root = rootutils.setup_root(search_from=".", indicator="pyproject.toml", pythonpath=True)

from src.data import YourDataModule


def validate_datamodule(dm_class, **kwargs):
    """Run comprehensive data validation."""
    print("=" * 50)
    print("DATA MODULE VALIDATION")
    print("=" * 50)

    # Initialize
    dm = dm_class(**kwargs)
    dm.prepare_data()
    dm.setup()

    # Check splits
    print(f"\n1. Dataset Sizes:")
    print(f"   Train: {len(dm.data_train)}")
    print(f"   Val: {len(dm.data_val)}")
    print(f"   Test: {len(dm.data_test)}")

    # Check batch
    print(f"\n2. Batch Inspection:")
    batch = next(iter(dm.train_dataloader()))

    if isinstance(batch, (list, tuple)):
        x, y = batch[0], batch[1]
    else:
        x, y = batch.x, batch.y

    print(f"   X shape: {x.shape}")
    print(f"   X dtype: {x.dtype}")
    print(f"   Y shape: {y.shape}")
    print(f"   Y dtype: {y.dtype}")

    # Check statistics
    print(f"\n3. Data Statistics:")
    print(f"   X mean: {x.float().mean():.4f}")
    print(f"   X std: {x.float().std():.4f}")
    print(f"   X min: {x.min():.4f}")
    print(f"   X max: {x.max():.4f}")

    # Check for issues
    print(f"\n4. Issue Detection:")
    issues = []

    if torch.isnan(x).any():
        issues.append("NaN values in X")
    if torch.isinf(x).any():
        issues.append("Inf values in X")
    if x.std() < 1e-6:
        issues.append("X has very low variance (possible constant)")
    if x.std() > 100:
        issues.append("X has very high variance (consider normalization)")

    if issues:
        for issue in issues:
            print(f"   WARNING: {issue}")
    else:
        print("   No issues detected")

    # Check class balance
    print(f"\n5. Class Distribution:")
    if y.dtype in [torch.long, torch.int]:
        unique, counts = torch.unique(y, return_counts=True)
        for u, c in zip(unique, counts):
            pct = 100 * c / len(y)
            print(f"   Class {u.item()}: {c.item()} ({pct:.1f}%)")

        # Check imbalance
        if counts.max() / counts.min() > 10:
            print("   WARNING: Severe class imbalance detected")

    print("\n" + "=" * 50)
    return dm


if __name__ == "__main__":
    validate_datamodule(YourDataModule, data_dir="data/")
```

## Model Validation

```python
#!/usr/bin/env python3
"""Validate model and check for common issues."""

import torch
import rootutils
root = rootutils.setup_root(search_from=".", indicator="pyproject.toml", pythonpath=True)


def validate_model(model, sample_input):
    """Run comprehensive model validation."""
    print("=" * 50)
    print("MODEL VALIDATION")
    print("=" * 50)

    # Basic info
    print(f"\n1. Model Info:")
    print(f"   Type: {type(model).__name__}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Forward pass
    print(f"\n2. Forward Pass:")
    model.eval()
    with torch.no_grad():
        try:
            output = model(sample_input)
            print(f"   Output shape: {output.shape}")
            print(f"   Output dtype: {output.dtype}")
            print(f"   Output range: [{output.min():.4f}, {output.max():.4f}]")

            if torch.isnan(output).any():
                print("   WARNING: NaN in output")
            if torch.isinf(output).any():
                print("   WARNING: Inf in output")
        except Exception as e:
            print(f"   ERROR: {e}")
            return

    # Gradient check
    print(f"\n3. Gradient Check:")
    model.train()
    sample_input.requires_grad = True
    output = model(sample_input)
    loss = output.sum()
    loss.backward()

    grad_norms = {}
    zero_grad_layers = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            norm = param.grad.norm().item()
            grad_norms[name] = norm
            if norm < 1e-10:
                zero_grad_layers.append(name)

    print(f"   Layers with gradients: {len(grad_norms)}")
    print(f"   Gradient norm range: [{min(grad_norms.values()):.6f}, {max(grad_norms.values()):.6f}]")

    if zero_grad_layers:
        print(f"   WARNING: Zero gradients in: {zero_grad_layers[:3]}...")

    # Parameter statistics
    print(f"\n4. Parameter Statistics:")
    for name, param in list(model.named_parameters())[:5]:
        print(f"   {name}: mean={param.mean():.4f}, std={param.std():.4f}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    from src.models import YourModule
    from src.models.components.backbones import YourBackbone
    from src.models.components.heads import YourHead
    from functools import partial

    model = YourModule(
        backbone=YourBackbone(in_channels=128, hidden_channels=64, out_channels=64),
        head=YourHead(in_channels=64, out_channels=10),
        optimizer=partial(torch.optim.Adam, lr=0.001),
    )

    sample = torch.randn(32, 128)
    validate_model(model, sample)
```

## Training Diagnostics

```python
#!/usr/bin/env python3
"""Training diagnostics mixin for LightningModule."""

import torch
from collections import defaultdict


class TrainingDiagnosticsMixin:
    """Add to your LightningModule for training diagnostics."""

    def __init__(self):
        self._grad_history = defaultdict(list)
        self._loss_history = []
        self._diagnostics_enabled = True

    def enable_diagnostics(self, enabled: bool = True):
        self._diagnostics_enabled = enabled

    def on_before_optimizer_step(self, optimizer):
        if not self._diagnostics_enabled:
            return

        # Check for NaN/Inf gradients
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad = param.grad

                if torch.isnan(grad).any():
                    print(f"[DIAG] NaN gradient in {name}")
                if torch.isinf(grad).any():
                    print(f"[DIAG] Inf gradient in {name}")

                # Track gradient norms
                self._grad_history[name].append(grad.norm().item())

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if not self._diagnostics_enabled:
            return

        # Track loss
        if isinstance(outputs, dict) and "loss" in outputs:
            loss = outputs["loss"].item()
        elif torch.is_tensor(outputs):
            loss = outputs.item()
        else:
            return

        self._loss_history.append(loss)

        # Check for issues every 100 batches
        if batch_idx > 0 and batch_idx % 100 == 0:
            self._print_diagnostics(batch_idx)

    def _print_diagnostics(self, batch_idx):
        recent_losses = self._loss_history[-100:]

        print(f"\n[DIAG] Batch {batch_idx}:")
        print(f"  Loss: {recent_losses[-1]:.4f} (avg: {sum(recent_losses)/len(recent_losses):.4f})")

        # Check loss trend
        if len(recent_losses) > 10:
            early = sum(recent_losses[:10]) / 10
            late = sum(recent_losses[-10:]) / 10
            if late > early * 1.5:
                print(f"  WARNING: Loss increasing (early: {early:.4f}, recent: {late:.4f})")

        # Check gradient magnitudes
        for name, norms in list(self._grad_history.items())[:3]:
            recent_norm = norms[-1] if norms else 0
            print(f"  Grad {name}: {recent_norm:.6f}")

        # Memory usage
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"  GPU Memory: {mem:.2f} GB")

    def get_diagnostics_summary(self):
        """Get summary of training diagnostics."""
        return {
            "loss_history": self._loss_history,
            "grad_history": dict(self._grad_history),
            "final_loss": self._loss_history[-1] if self._loss_history else None,
        }
```

## Memory Profiling

```python
#!/usr/bin/env python3
"""Profile memory usage during training."""

import torch
import gc


def profile_memory(model, dataloader, num_batches=10):
    """Profile memory usage during training."""
    print("=" * 50)
    print("MEMORY PROFILING")
    print("=" * 50)

    if not torch.cuda.is_available():
        print("CUDA not available, skipping GPU profiling")
        return

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    gc.collect()

    initial_mem = torch.cuda.memory_allocated()
    print(f"\nInitial memory: {initial_mem / 1e6:.2f} MB")

    model = model.cuda()
    model.train()

    memories = []

    for i, batch in enumerate(dataloader):
        if i >= num_batches:
            break

        # Move to GPU
        if isinstance(batch, (list, tuple)):
            batch = [b.cuda() if torch.is_tensor(b) else b for b in batch]
            x, y = batch[0], batch[1]
        else:
            batch = batch.cuda()
            x, y = batch.x, batch.y

        # Forward
        output = model(x)

        # Compute loss (dummy)
        loss = output.sum()

        # Backward
        loss.backward()

        # Record memory
        current_mem = torch.cuda.memory_allocated()
        peak_mem = torch.cuda.max_memory_allocated()
        memories.append({
            "batch": i,
            "current_mb": current_mem / 1e6,
            "peak_mb": peak_mem / 1e6,
        })

        # Clear gradients
        model.zero_grad()

        print(f"Batch {i}: current={current_mem/1e6:.2f} MB, peak={peak_mem/1e6:.2f} MB")

    print(f"\n Summary:")
    print(f"  Peak memory: {max(m['peak_mb'] for m in memories):.2f} MB")
    print(f"  Memory growth: {memories[-1]['current_mb'] - memories[0]['current_mb']:.2f} MB")

    if memories[-1]['current_mb'] > memories[0]['current_mb'] * 1.5:
        print("  WARNING: Possible memory leak detected")

    return memories
```
