"""Download MNIST dataset and save locally for offline use.

This script downloads the full MNIST dataset and saves it in a format
that can be loaded without internet access.

Run: python scripts/download_mnist.py

For a smaller sample (for testing), use:
    python scripts/download_mnist.py --sample --num-per-class 100
"""

import argparse
from pathlib import Path

import torch
from torchvision import datasets, transforms


def download_and_save_mnist(
    data_dir: Path,
    sample: bool = False,
    num_per_class: int = 100,
) -> None:
    """Download MNIST and save as torch tensors.

    :param data_dir: Directory to save the data.
    :param sample: If True, only save a sample of the data.
    :param num_per_class: Number of samples per class (if sample=True).
    """
    print("Downloading MNIST dataset...")

    # Download using torchvision
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=str(data_dir / "temp"),
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir / "temp"),
        train=False,
        download=True,
        transform=transform,
    )

    # Convert to tensors
    train_images = train_dataset.data.float() / 255.0
    train_labels = train_dataset.targets
    test_images = test_dataset.data.float() / 255.0
    test_labels = test_dataset.targets

    # Add channel dimension
    train_images = train_images.unsqueeze(1)
    test_images = test_images.unsqueeze(1)

    if sample:
        print(f"Creating sample with {num_per_class} samples per class...")
        train_images, train_labels = _sample_per_class(
            train_images, train_labels, num_per_class
        )
        test_images, test_labels = _sample_per_class(
            test_images, test_labels, num_per_class // 5
        )

    # Save
    save_dir = data_dir / "mnist_local"
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.save(train_images, save_dir / "train_images.pt")
    torch.save(train_labels, save_dir / "train_labels.pt")
    torch.save(test_images, save_dir / "test_images.pt")
    torch.save(test_labels, save_dir / "test_labels.pt")

    print(f"Saved to {save_dir}")
    print(f"  Train: {train_images.shape}, {train_labels.shape}")
    print(f"  Test: {test_images.shape}, {test_labels.shape}")

    # Clean up temp download
    import shutil
    temp_dir = data_dir / "temp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        print("Cleaned up temporary files")


def _sample_per_class(images: torch.Tensor, labels: torch.Tensor, n: int):
    """Sample n images per class."""
    sampled_images = []
    sampled_labels = []

    for c in range(10):
        mask = labels == c
        class_images = images[mask][:n]
        class_labels = labels[mask][:n]
        sampled_images.append(class_images)
        sampled_labels.append(class_labels)

    return torch.cat(sampled_images), torch.cat(sampled_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MNIST dataset")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory to save data",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Only save a sample of the data",
    )
    parser.add_argument(
        "--num-per-class",
        type=int,
        default=100,
        help="Number of samples per class (if --sample)",
    )

    args = parser.parse_args()
    download_and_save_mnist(
        Path(args.data_dir),
        sample=args.sample,
        num_per_class=args.num_per_class,
    )
