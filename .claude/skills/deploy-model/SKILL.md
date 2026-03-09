---
name: deploy-model
description: Export trained models for deployment, inference, or sharing. Use when user wants to export a model to ONNX, TorchScript, save for inference, create a prediction script, load a checkpoint for production, package a model, or prepare for serving. Also triggers on "export model", "deploy", "save model", "ONNX", "TorchScript", "inference script", "predict on new data", "load checkpoint", or any request about using a trained model outside of training.
---

# Deploy Model

Export and prepare trained models for inference and deployment.

## Workflow

1. **Load checkpoint**: Load the best model from training
2. **Choose export format**: Select based on deployment target
3. **Export**: Convert model to the chosen format
4. **Validate**: Verify exported model produces correct outputs
5. **Create inference script**: Write a standalone prediction script

## Loading Trained Models

### From Lightning Checkpoint

```python
from src.models import YourModule

# Load from checkpoint path
model = YourModule.load_from_checkpoint("logs/train/runs/<timestamp>/checkpoints/best.ckpt")
model.eval()
model.freeze()
```

### From MLflow

```python
import mlflow.pytorch

# Load from MLflow run
model = mlflow.pytorch.load_model("runs:/<run_id>/model")
```

### From Hydra Config + Checkpoint

```python
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

with initialize_config_dir(config_dir="configs", version_base="1.3"):
    cfg = compose(config_name="train", overrides=["experiment=your_exp"])
    model = instantiate(cfg.model)

# Load weights only
checkpoint = torch.load("path/to/best.ckpt", map_location="cpu")
model.load_state_dict(checkpoint["state_dict"])
model.eval()
```

## Export Formats

### PyTorch Save (simplest)

```python
# Save entire model
torch.save(model.state_dict(), "models/model_weights.pt")

# Save with metadata
torch.save({
    "state_dict": model.state_dict(),
    "hparams": model.hparams,
    "class_names": ["cat", "dog", "bird"],
}, "models/model_package.pt")
```

### TorchScript (portable PyTorch)

```python
# Trace-based (for models without control flow)
example_input = torch.randn(1, *input_shape)
traced = torch.jit.trace(model, example_input)
traced.save("models/model_traced.pt")

# Script-based (for models with control flow)
scripted = torch.jit.script(model)
scripted.save("models/model_scripted.pt")

# Validate
loaded = torch.jit.load("models/model_traced.pt")
assert torch.allclose(model(example_input), loaded(example_input), atol=1e-5)
```

### ONNX (cross-framework)

```python
import torch.onnx

example_input = torch.randn(1, *input_shape)
torch.onnx.export(
    model,
    example_input,
    "models/model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
)

# Validate
import onnxruntime as ort
session = ort.InferenceSession("models/model.onnx")
onnx_output = session.run(None, {"input": example_input.numpy()})
assert np.allclose(model(example_input).detach().numpy(), onnx_output[0], atol=1e-5)
```

## Inference Script Template

```python
"""Standalone inference script for trained model."""
import argparse
import torch
import numpy as np

def load_model(checkpoint_path, device="cpu"):
    """Load model from checkpoint."""
    from src.models import YourModule
    model = YourModule.load_from_checkpoint(checkpoint_path, map_location=device)
    model.eval()
    model.freeze()
    return model

def preprocess(raw_input):
    """Preprocess raw input to model-ready tensor."""
    # Apply same transforms as training DataModule
    tensor = torch.tensor(raw_input, dtype=torch.float32)
    return tensor.unsqueeze(0)  # Add batch dimension

def postprocess(model_output, class_names=None):
    """Convert model output to human-readable results."""
    probs = torch.softmax(model_output, dim=-1)
    pred_idx = probs.argmax(dim=-1).item()
    confidence = probs.max().item()

    result = {
        "prediction": class_names[pred_idx] if class_names else pred_idx,
        "confidence": confidence,
        "probabilities": probs.squeeze().tolist(),
    }
    return result

def predict(model, raw_input, class_names=None):
    """End-to-end prediction."""
    tensor = preprocess(raw_input)
    with torch.no_grad():
        output = model(tensor)
    return postprocess(output, class_names)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Path to input data")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    data = np.load(args.input)
    result = predict(model, data)
    print(result)
```

## Batch Prediction

```python
def batch_predict(model, dataloader, device="cpu"):
    """Run predictions on an entire dataset."""
    model = model.to(device)
    all_preds = []
    all_probs = []

    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
        elif isinstance(batch, dict):
            x = batch["features"].to(device)
        else:
            x = batch.to(device)

        with torch.no_grad():
            output = model(x)
            probs = torch.softmax(output, dim=-1)
            preds = probs.argmax(dim=-1)

        all_preds.append(preds.cpu())
        all_probs.append(probs.cpu())

    return torch.cat(all_preds), torch.cat(all_probs)
```

## Model Card Template

When deploying, create a model card documenting:

```
## Model Card

### Overview
- **Task**: [classification / regression / ...]
- **Architecture**: [backbone] + [head]
- **Dataset**: [name, size, splits]

### Performance
- **Val accuracy**: X.XX%
- **Test accuracy**: X.XX%
- **Training time**: X hours on [hardware]

### Usage
- **Input format**: [shape, dtype, preprocessing]
- **Output format**: [shape, interpretation]
- **Dependencies**: [packages, versions]

### Limitations
- [Known failure modes]
- [Data distribution assumptions]
```

## Checklist

- [ ] Model loads correctly from checkpoint
- [ ] Exported model matches original outputs (numerical validation)
- [ ] Inference script runs standalone
- [ ] Preprocessing matches training pipeline exactly
- [ ] Model card documents usage and limitations
