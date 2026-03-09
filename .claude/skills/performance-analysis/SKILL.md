---
name: performance-analysis
description: Analyze and optimize the performance, reliability, and efficiency of the ML training pipeline. Use when user wants to find bottlenecks, speed up training, reduce memory usage, profile data loading, optimize GPU utilization, audit code for potential issues, improve throughput, or diagnose why training is slow. Also triggers on "why is training slow", "optimize performance", "profile my code", "memory leak", "GPU utilization", "data loading bottleneck", or any request about training efficiency and pipeline reliability.
---

# Performance Analysis

Systematically identify and fix bottlenecks, inefficiencies, and reliability issues in the training pipeline.

## Analysis Workflow

1. **Profile**: Measure where time and memory are actually spent
2. **Identify bottlenecks**: Find the top 3 issues by impact
3. **Recommend fixes**: Prioritize by effort-to-impact ratio
4. **Validate**: Measure improvement after changes

## Profiling Tools

### PyTorch Lightning Profiler

Quick profiling via config:

```bash
# Simple profiler (time per hook)
python src/train.py experiment=your_exp debug=profiler

# Advanced profiler (detailed stack traces)
python src/train.py experiment=your_exp \
    trainer.profiler="advanced"
```

### Manual Profiling Script

```python
import time
import torch
import psutil
from lightning import Trainer

def profile_pipeline(datamodule, model, num_batches=50):
    """Profile each stage of the training pipeline."""
    results = {}

    # 1. Data loading speed
    datamodule.setup("fit")
    loader = datamodule.train_dataloader()
    start = time.perf_counter()
    for i, batch in enumerate(loader):
        if i >= num_batches:
            break
    data_time = (time.perf_counter() - start) / num_batches
    results["data_loading_ms_per_batch"] = data_time * 1000

    # 2. Forward pass time
    model.eval()
    batch = next(iter(loader))
    if torch.cuda.is_available():
        model = model.cuda()
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()} if isinstance(batch, dict) else batch.cuda()
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_batches):
        with torch.no_grad():
            model(batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    forward_time = (time.perf_counter() - start) / num_batches
    results["forward_ms_per_batch"] = forward_time * 1000

    # 3. Memory usage
    results["cpu_memory_mb"] = psutil.Process().memory_info().rss / 1024 / 1024
    if torch.cuda.is_available():
        results["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated() / 1024 / 1024
        results["gpu_memory_reserved_mb"] = torch.cuda.memory_reserved() / 1024 / 1024

    # 4. Bottleneck ratio
    total = data_time + forward_time
    results["data_loading_pct"] = (data_time / total) * 100
    results["compute_pct"] = (forward_time / total) * 100
    results["bottleneck"] = "data_loading" if data_time > forward_time else "compute"

    return results
```

### GPU Utilization Check

```python
def check_gpu_utilization():
    """Check if GPU is being fully utilized."""
    import subprocess
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    for i, line in enumerate(result.stdout.strip().split("\n")):
        gpu_util, mem_util, mem_used, mem_total = line.split(", ")
        print(f"GPU {i}: Compute={gpu_util}%, Memory={mem_util}% ({mem_used}/{mem_total} MB)")
        if int(gpu_util) < 50:
            print(f"  ⚠ GPU {i} underutilized — likely data loading bottleneck")
        if int(mem_util) > 90:
            print(f"  ⚠ GPU {i} memory near capacity — consider reducing batch size")
```

## Common Bottlenecks & Fixes

### 1. Data Loading (most common)

**Symptoms**: GPU utilization < 80%, profiler shows time in `get_batch` or `__getitem__`

**Fixes**:
| Fix | Config/Code Change |
|---|---|
| Increase num_workers | `data.num_workers: 4` (start with num_cpus / 2) |
| Enable pin_memory | `data.pin_memory: true` (for GPU training) |
| Use persistent_workers | Add `persistent_workers: true` in DataLoader |
| Cache preprocessed data | Precompute transforms in `setup()`, not `__getitem__()` |
| Use memory-mapped files | Store preprocessed tensors with `torch.save()` / `np.memmap()` |

### 2. Small Batch Size

**Symptoms**: Low GPU utilization, fast iterations but slow convergence

**Fixes**:
| Fix | Config/Code Change |
|---|---|
| Increase batch_size | `data.batch_size: 64` (double until GPU memory ~80%) |
| Gradient accumulation | `trainer.accumulate_grad_batches: 4` |

### 3. Unnecessary Operations

**Check for**:
- Logging every step instead of every epoch
- Computing expensive metrics during training (move to validation only)
- Redundant `.cpu()` / `.numpy()` calls in training loop
- Unused callbacks that add overhead

### 4. Mixed Precision Not Enabled

```bash
# Enable 16-bit training (halves memory, speeds up compute on modern GPUs)
python src/train.py experiment=your_exp trainer.precision=16
```

### 5. Model Compilation (PyTorch 2.0+)

```yaml
# In model config
compile: true  # Uses torch.compile() for kernel fusion
```

### 6. Memory Leaks

**Common causes**:
- Storing tensors with gradient history in lists
- Not detaching tensors before logging
- Growing metric accumulators

**Detection**:
```python
def check_memory_growth(trainer, model, datamodule, epochs=5):
    """Run a few epochs and check if memory grows."""
    import gc
    memory_usage = []
    for epoch in range(epochs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            memory_usage.append(torch.cuda.memory_allocated() / 1024 / 1024)
        else:
            memory_usage.append(psutil.Process().memory_info().rss / 1024 / 1024)

    growth = memory_usage[-1] - memory_usage[0]
    if growth > 100:  # More than 100MB growth
        print(f"⚠ Possible memory leak: {growth:.0f}MB growth over {epochs} epochs")
    return memory_usage
```

## Reliability Audit Checklist

Run through this checklist to find potential issues:

### Data Pipeline
- [ ] `prepare_data()` is idempotent (safe to call multiple times)
- [ ] `setup()` handles all stages correctly (fit, validate, test, predict)
- [ ] No data leakage between train/val/test splits
- [ ] Transforms are deterministic when seeded
- [ ] DataLoader `num_workers > 0` for non-trivial datasets
- [ ] No file I/O in `__getitem__()` that could be cached

### Model
- [ ] `save_hyperparameters()` called with appropriate `ignore=` list
- [ ] No hardcoded device references (use `self.device`)
- [ ] Metrics reset properly between epochs (`self.train_acc.reset()`)
- [ ] Gradient clipping configured for unstable training
- [ ] Weight initialization is explicit and reproducible

### Training
- [ ] Seed is set for reproducibility
- [ ] Early stopping monitors the right metric
- [ ] Checkpoint saves the right metric (min loss or max accuracy)
- [ ] Logger is configured and experiment is tagged
- [ ] `val_check_interval` is appropriate for dataset size

### Config
- [ ] All interpolations resolve (`${data.num_features}`, etc.)
- [ ] No hardcoded absolute paths
- [ ] Trainer config matches available hardware

## Generating a Report

After analysis, produce a summary:

```
## Performance Report

### Environment
- GPU: [model], [memory]
- CPU: [cores], [memory]
- Dataset size: [samples], [features]

### Profiling Results
| Stage | Time (ms/batch) | % Total |
|---|---|---|
| Data Loading | X | Y% |
| Forward Pass | X | Y% |
| Backward Pass | X | Y% |
| Optimizer Step | X | Y% |

### Bottlenecks Found
1. [Issue] — Impact: [high/medium/low] — Fix: [recommendation]
2. ...

### Reliability Issues
1. [Issue] — Risk: [description] — Fix: [recommendation]

### Recommendations (priority order)
1. [Highest impact fix]
2. [Second highest]
3. [Third]
```
