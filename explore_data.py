"""
=============================================================================
Step 1: Load and Explore the CIFAR-10 Dataset
=============================================================================
This script:
  1. Downloads/loads the CIFAR-10 dataset using torchvision
  2. Prints basic info about the dataset (shapes, sizes, label counts)
  3. Displays a grid of sample images so you can see what the data looks like

Run this FIRST before training a model — it's always good practice to
understand your data before you start building anything.

Usage:
    python explore_data.py
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: saves images without opening windows
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms
from collections import Counter

# ── 1. Define the 10 class names ─────────────────────────────────────────────
# CIFAR-10 labels are integers 0-9. This list maps each integer to a name.
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ── 2. Load the dataset ──────────────────────────────────────────────────────
# torchvision downloads CIFAR-10 automatically the first time you call this.
# We use transforms.ToTensor() to convert PIL images to PyTorch tensors.
print("Loading CIFAR-10 dataset...")

# For exploration, we just convert images to tensors (no normalization yet).
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data",       # Where to download/store the data
    train=True,          # Load the training set (50,000 images)
    download=True,       # Download if not already present
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,         # Load the test set (10,000 images)
    download=True,
    transform=transform
)

print("Done!\n")

# ── 3. Print basic information ────────────────────────────────────────────────
# Access one image to get shape info
sample_image, sample_label = train_dataset[0]

print("=" * 55)
print("  CIFAR-10 Dataset Summary")
print("=" * 55)
print(f"  Training images : {len(train_dataset):,}")        # 50,000
print(f"  Test images     : {len(test_dataset):,}")          # 10,000
print(f"  Tensor shape    : {tuple(sample_image.shape)} (channels x height x width)")
print(f"  Image size      : 32 x 32 pixels, 3 color channels (RGB)")
print(f"  Pixel range     : {sample_image.min():.1f} - {sample_image.max():.1f}")
print(f"  Number of classes: {len(CLASS_NAMES)}")
print("=" * 55)

# ── 4. Count images per class ─────────────────────────────────────────────────
print("\n  Images per class (training set):")
print("  " + "-" * 35)

# Count labels in the training set
label_counts = Counter(train_dataset.targets)
for label in sorted(label_counts.keys()):
    count = label_counts[label]
    bar = "#" * (count // 250)  # simple bar chart
    print(f"  {CLASS_NAMES[label]:>12s} : {count:,}  {bar}")
print()

# ── 5. Display a grid of sample images ────────────────────────────────────────
def show_sample_grid(dataset, rows=4, cols=8):
    """
    Display a grid of random sample images with their class labels.

    Parameters:
        dataset : CIFAR10 dataset object
        rows    : number of rows in the grid
        cols    : number of columns in the grid
    """
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2))
    fig.suptitle("Random CIFAR-10 Training Samples", fontsize=16, fontweight="bold")

    # Pick random indices (without replacement)
    indices = np.random.choice(len(dataset), size=rows * cols, replace=False)

    for i, ax in enumerate(axes.flat):
        idx = indices[i]
        # dataset[idx] returns (tensor, label)
        image_tensor, label = dataset[idx]
        # Convert from (C, H, W) tensor to (H, W, C) numpy array for matplotlib
        image_np = image_tensor.permute(1, 2, 0).numpy()

        ax.imshow(image_np)
        ax.set_title(CLASS_NAMES[label], fontsize=9)
        ax.axis("off")  # hide the axis ticks

    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=150)
    print("Saved sample grid to: sample_images.png")
    plt.close()


# ── 6. Display a bar chart of class distribution ─────────────────────────────
def show_class_distribution(dataset):
    """
    Show a bar chart of how many images exist per class.
    This confirms the dataset is balanced (each class has ~5,000 images).
    """
    label_counts = Counter(dataset.targets)
    labels_sorted = sorted(label_counts.keys())
    names = [CLASS_NAMES[l] for l in labels_sorted]
    counts = [label_counts[l] for l in labels_sorted]

    # Use a nice color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, counts, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title("CIFAR-10 Training Set - Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Images")
    ax.set_xlabel("Class")

    # Add count labels on top of each bar
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                str(count), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    print("Saved class distribution chart to: class_distribution.png")
    plt.close()


# -- Run everything ------------------------------------------------------------
if __name__ == "__main__":
    show_sample_grid(train_dataset)
    show_class_distribution(train_dataset)
    print("\nExploration complete! Next step: run  python train_model.py")
