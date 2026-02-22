"""Script to prepare datasets for the template.

This script:
1. Creates train/val/test splits for penguins.csv
2. Downloads and saves MNIST sample images

Run: python scripts/prepare_data.py
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_penguins(data_dir: Path) -> None:
    """Create train/val/test splits for penguins dataset."""
    print("Preparing penguins dataset splits...")

    # Load full dataset
    df = pd.read_csv(data_dir / "penguins.csv")
    print(f"Loaded {len(df)} samples")

    # Split: 70% train, 15% val, 15% test
    train_val, test = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df["species"]
    )
    train, val = train_test_split(
        train_val, test_size=0.176, random_state=42, stratify=train_val["species"]
    )

    # Save splits
    train.to_csv(data_dir / "train.csv", index=False)
    val.to_csv(data_dir / "val.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)

    print(f"Created splits: train={len(train)}, val={len(val)}, test={len(test)}")


def prepare_mnist_sample(data_dir: Path, samples_per_class: int = 5) -> None:
    """Download and save MNIST sample images."""
    print(f"Preparing MNIST sample ({samples_per_class} per class)...")

    try:
        from torchvision import datasets
        from PIL import Image
    except ImportError:
        print("torchvision not installed, skipping MNIST sample creation")
        return

    # Download MNIST
    train_dataset = datasets.MNIST(root=str(data_dir.parent / "mnist_temp"), train=True, download=True)
    test_dataset = datasets.MNIST(root=str(data_dir.parent / "mnist_temp"), train=False, download=True)

    # Create directories for each digit
    for split in ["train", "test"]:
        for digit in range(10):
            (data_dir / split / str(digit)).mkdir(parents=True, exist_ok=True)

    # Save sample images
    for digit in range(10):
        # Train samples
        count = 0
        for idx, (img, label) in enumerate(train_dataset):
            if label == digit and count < samples_per_class:
                img.save(data_dir / "train" / str(digit) / f"{digit}_{count}.png")
                count += 1
            if count >= samples_per_class:
                break

        # Test samples (1 per class)
        for idx, (img, label) in enumerate(test_dataset):
            if label == digit:
                img.save(data_dir / "test" / str(digit) / f"{digit}_0.png")
                break

    print(f"Saved {samples_per_class * 10} train and 10 test images")

    # Clean up temp directory
    import shutil
    temp_dir = data_dir.parent / "mnist_temp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    # Get project root
    root = Path(__file__).parent.parent

    # Prepare penguins
    penguins_dir = root / "data" / "penguins"
    if (penguins_dir / "penguins.csv").exists():
        prepare_penguins(penguins_dir)
    else:
        print(f"penguins.csv not found at {penguins_dir}")

    # Prepare MNIST sample
    mnist_dir = root / "data" / "mnist_sample"
    mnist_dir.mkdir(parents=True, exist_ok=True)
    prepare_mnist_sample(mnist_dir, samples_per_class=5)

    print("\nData preparation complete!")
