---
name: refactor-config
description: Manage, refactor, and troubleshoot Hydra configuration files. Use when user wants to reorganize configs, fix config composition errors, add new config groups, understand config resolution, debug OmegaConf interpolation errors, create config overrides, or restructure the config hierarchy. Also triggers on "config error", "hydra error", "InterpolationKeyError", "MissingMandatoryValue", "config not working", "how do configs work", "add a new config group", or any request about Hydra/OmegaConf configuration management.
---

# Refactor Config

Manage and troubleshoot the Hydra configuration system.

## Config Architecture

```
configs/
├── train.yaml              # Root config for training
├── eval.yaml               # Root config for evaluation
├── main.yaml               # Root config for full pipeline
│
├── data/                   # DataModule configs
├── model/                  # LitModule configs
│   ├── backbone/           # Backbone sub-configs
│   └── head/               # Head sub-configs
├── trainer/                # Trainer configs
├── callbacks/              # Callback configs
├── logger/                 # Logger configs
├── experiment/             # Full experiment overrides
├── debug/                  # Debug mode configs
├── hparams_search/         # Optuna search configs
├── paths/                  # Path configs
├── extras/                 # Extra utilities
└── hydra/                  # Hydra-specific configs
```

## Common Operations

### View Resolved Config

```bash
# Print full resolved config (don't run training)
python src/train.py experiment=your_exp --cfg job

# Print specific group
python src/train.py experiment=your_exp --cfg job --package model

# Print Hydra config
python src/train.py experiment=your_exp --cfg hydra
```

### Create New Config Group

1. Create directory: `configs/your_group/`
2. Add config files: `configs/your_group/option_a.yaml`, `option_b.yaml`
3. Add default in root config:
```yaml
defaults:
  - your_group: option_a
```

### Experiment Config Pattern

Experiment configs override everything in a single file:

```yaml
# @package _global_
# ^ This line is REQUIRED — it means "override at the root level"

defaults:
  - override /data: your_data
  - override /model: your_model
  - override /model/backbone: your_backbone
  - override /model/head: your_head
  - override /callbacks: default
  - override /logger: mlflow
  - override /trainer: gpu

tags: ["experiment_name"]
seed: 42

trainer:
  max_epochs: 100

model:
  optimizer:
    lr: 0.001
  backbone:
    hidden_channels: 128
```

## Config Interpolation

### How it works

OmegaConf resolves `${...}` references at access time:

```yaml
# data config
num_features: 7
num_classes: 3

# backbone config
in_channels: ${data.num_features}    # Resolves to 7
out_channels: 64

# head config
in_channels: ${model.backbone.out_channels}  # Resolves to 64
out_channels: ${data.num_classes}             # Resolves to 3
```

### Common interpolation patterns

| Pattern | Meaning |
|---|---|
| `${data.num_features}` | Reference data config |
| `${model.backbone.out_channels}` | Reference nested model config |
| `${paths.data_dir}` | Reference path config |
| `${paths.output_dir}` | Reference output directory |
| `${oc.env:HOME}` | Environment variable |
| `${oc.select:key,default}` | With fallback value |

## Troubleshooting

### InterpolationKeyError

**Cause**: A `${...}` reference points to a key that doesn't exist.

**Debug**:
```bash
python src/train.py experiment=your_exp --cfg job 2>&1 | head -50
```

**Common fixes**:
- Ensure data config exposes `num_features` and `num_classes`
- Check that backbone config has `out_channels` at the top level
- Verify the defaults list includes all required groups

### MissingMandatoryValue

**Cause**: A config key is declared with `???` (mandatory) but never filled.

**Fix**: Provide the value via experiment config or CLI override.

### ConfigCompositionError

**Cause**: Default list has conflicts or missing groups.

**Fix**:
- Use `override` prefix when replacing defaults: `- override /model: gnn`
- Ensure config file exists at the expected path
- Check for typos in group/option names

### Config Merge Order

Hydra merges configs in this order (later wins):
1. Default config files (from `defaults:` list)
2. Config file values
3. CLI overrides

### Debugging Tips

```bash
# Show what configs Hydra found
python src/train.py --info config

# Show the defaults list resolution
python src/train.py --info defaults

# Show all available config groups
python src/train.py --help
```

## Best Practices

1. **Keep configs DRY**: Use interpolation instead of duplicating values
2. **Use experiment configs**: Don't modify base configs for experiments
3. **Expose properties**: DataModules should expose `num_features`, `num_classes` for interpolation
4. **Group related params**: Backbone params in backbone config, not in model config
5. **Document with comments**: Add `# comment` in YAML for non-obvious values
6. **Use `_self_` explicitly**: Control merge order with `_self_` in defaults list
7. **Test config resolution**: Always run `--cfg job` before training

## Config Templates

### Adding a New Data + Model Pair

```bash
# 1. Create data config
configs/data/new_data.yaml

# 2. Create model config (if new module needed)
configs/model/new_model.yaml

# 3. Create backbone config (optional)
configs/model/backbone/new_backbone.yaml

# 4. Create head config (optional)
configs/model/head/new_head.yaml

# 5. Create experiment config
configs/experiment/new_experiment.yaml

# 6. Test resolution
python src/train.py experiment=new_experiment --cfg job

# 7. Sanity check
python src/train.py experiment=new_experiment trainer.fast_dev_run=true
```
