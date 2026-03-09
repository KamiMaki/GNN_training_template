---
name: reproduce-paper
description: Reproduce machine learning paper results in this project framework. Use when user wants to implement a model from a paper, replicate published results, compare with baseline papers, implement a new architecture from literature, or follow a paper's methodology. Also triggers on "implement this paper", "reproduce results", "replicate the model from", "paper implementation", "arXiv", "state-of-the-art", or any request referencing an academic paper or published model architecture.
---

# Reproduce Paper

Systematically implement and validate ML paper results within this project.

## Workflow

1. **Extract specs**: Identify all implementation details from the paper
2. **Map to framework**: Decide which components to create (backbone, head, DataModule, etc.)
3. **Implement**: Write code following project conventions
4. **Configure**: Create Hydra configs matching paper hyperparameters
5. **Validate**: Compare results against reported numbers
6. **Document**: Record findings and any deviations

## Step 1: Extract Paper Specifications

Create a checklist from the paper:

### Architecture
- [ ] Model architecture (layers, dimensions, activations)
- [ ] Number of parameters reported
- [ ] Any custom layers or operations
- [ ] Initialization method (Xavier, Kaiming, etc.)
- [ ] Regularization (dropout rates, weight decay, batch norm)

### Data
- [ ] Dataset name and version
- [ ] Preprocessing steps (normalization, augmentation)
- [ ] Train/val/test split ratios
- [ ] Batch size
- [ ] Any sampling strategy

### Training
- [ ] Optimizer (type, learning rate, momentum, betas)
- [ ] Learning rate schedule (warmup, decay, milestones)
- [ ] Number of epochs
- [ ] Early stopping criteria
- [ ] Gradient clipping
- [ ] Loss function
- [ ] Evaluation metrics

### Reported Results
- [ ] Main metric values (accuracy, F1, AUROC, etc.)
- [ ] Standard deviation (if multiple runs)
- [ ] Comparison baselines
- [ ] Ablation study results

## Step 2: Map to Framework

| Paper Component | Project Component | Path |
|---|---|---|
| Feature extractor | Backbone | `src/models/components/backbones/` |
| Classifier/Regressor | Head | `src/models/components/heads/` |
| Training procedure | LitModule | `src/models/` |
| Data pipeline | DataModule | `src/data/` |
| Hyperparameters | Experiment config | `configs/experiment/` |

## Step 3: Implementation

### Backbone (feature extractor)

Follow the paper's architecture exactly. Include comments referencing specific equations or sections:

```python
class PaperBackbone(nn.Module):
    """Implementation of [Paper Name] feature extractor.

    Reference: Section 3.2, Equation (5)
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super().__init__()
        # Match paper architecture exactly
        # ...

    def forward(self, x, **kwargs):
        # Follow paper's forward pass description
        return embeddings
```

### Verify parameter count

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total: {total:,}, Trainable: {trainable:,}")
    return total, trainable

# Compare with paper's reported count
model = instantiate(cfg.model)
count_parameters(model)
```

### Weight initialization

```python
def init_weights(module):
    """Match paper's initialization scheme."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out")

model.apply(init_weights)
```

## Step 4: Experiment Config

Create a config that exactly matches paper hyperparameters:

```yaml
# @package _global_
# Reproduction of: [Paper Title]
# Reference: [arXiv link or DOI]

defaults:
  - override /data: paper_dataset
  - override /model: paper_model
  - override /model/backbone: paper_backbone
  - override /model/head: paper_head
  - override /callbacks: default
  - override /logger: mlflow
  - override /trainer: gpu

tags: ["paper_reproduction", "paper_name"]
seed: 42  # Use paper's seed if specified

trainer:
  max_epochs: 200  # From paper Section 4.1
  gradient_clip_val: 1.0  # From paper appendix

model:
  optimizer:
    _target_: torch.optim.Adam
    _partial_: true
    lr: 0.001       # From paper Table 2
    weight_decay: 0.0005  # From paper Table 2

  scheduler:
    _target_: torch.optim.lr_scheduler.CosineAnnealingLR
    _partial_: true
    T_max: 200

  backbone:
    hidden_channels: 256  # From paper Section 4.1
    num_layers: 3
    dropout: 0.5
```

## Step 5: Validate Results

### Run multiple seeds

```bash
# Run 5 seeds as papers typically report mean ± std
for seed in 0 1 2 3 4; do
    python src/train.py experiment=paper_reproduction seed=$seed
done
```

### Compare with paper

```python
import numpy as np

# Your results across seeds
our_results = [0.823, 0.831, 0.827, 0.819, 0.835]
paper_result = 0.832  # ± 0.008

our_mean = np.mean(our_results)
our_std = np.std(our_results)

print(f"Paper:  {paper_result:.3f} ± 0.008")
print(f"Ours:   {our_mean:.3f} ± {our_std:.3f}")
print(f"Within 1 std: {abs(our_mean - paper_result) < 0.008 + our_std}")
```

### Acceptable deviations

- Within 1% of reported metric: excellent reproduction
- Within 2-3%: acceptable (different framework, hardware)
- Over 5%: investigate differences

### Common reasons for discrepancies
- Different random initialization
- Framework-level differences (PyTorch vs TensorFlow)
- Unreported preprocessing details
- Different evaluation protocol (transductive vs inductive)
- Batch normalization running statistics

## Step 6: Document

Create a summary in the experiment config or notebook:

```
## Reproduction Results

Paper: [Title], [Authors], [Year]
Link: [URL]

### Results Comparison
| Metric | Paper | Ours | Difference |
|--------|-------|------|------------|
| Acc    | 83.2% | 82.7% | -0.5% |

### Deviations from Paper
1. [Any differences in implementation]
2. [Missing details filled in with defaults]

### Notes
- [Observations, difficulties, insights]
```
