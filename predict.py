"""
=============================================================================
Step 3: Make Predictions with the Trained Model
=============================================================================
This script:
  1. Loads the trained model from disk
  2. Picks random test images
  3. Shows each image alongside the model's prediction and confidence

Run this AFTER training (python train_model.py).

Usage:
    python predict.py
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: saves images without opening windows
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ── Class names ───────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ── Re-define the model architecture ──────────────────────────────────────────
# In PyTorch, we need to define the model class before loading the weights.
# This is the exact same model from train_model.py.

class CIFAR10CNN(nn.Module):
    def __init__(self):
        super(CIFAR10CNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.15),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.15),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.15),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


# ── 1. Load the saved model ──────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading trained model...")
try:
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load("cifar10_model.pth", map_location=device, weights_only=True))
    model.eval()  # Set to evaluation mode
    print("Model loaded successfully!\n")
except FileNotFoundError:
    print("Error: Could not find 'cifar10_model.pth'.")
    print("Did you run train_model.py first?")
    exit(1)

# ── 2. Load test data ────────────────────────────────────────────────────────
print("Loading test data...")

# Same normalization as during training
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    ),
])

# Also load raw images (without normalization) for displaying
test_dataset_normalized = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform_test
)
test_dataset_raw = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transforms.ToTensor()
)

# ── 3. Predict on random test images ─────────────────────────────────────────
def predict_and_show(num_images=10):
    """
    Pick random test images, predict their class, and display results
    with a confidence bar chart for each prediction.
    """
    indices = np.random.choice(len(test_dataset_normalized), size=num_images, replace=False)

    fig, axes = plt.subplots(num_images, 2, figsize=(12, num_images * 2),
                             gridspec_kw={"width_ratios": [1, 3]})
    fig.suptitle("CIFAR-10 Predictions on Test Images",
                 fontsize=16, fontweight="bold", y=1.01)

    for i, idx in enumerate(indices):
        # Get the normalized image for prediction and raw image for display
        image_normalized, true_label = test_dataset_normalized[idx]
        image_raw, _ = test_dataset_raw[idx]

        # Get model prediction
        with torch.no_grad():
            output = model(image_normalized.unsqueeze(0).to(device))  # Add batch dimension
            probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()

        predicted_label = CLASS_NAMES[np.argmax(probabilities)]
        true_name = CLASS_NAMES[true_label]
        confidence = np.max(probabilities) * 100
        is_correct = (predicted_label == true_name)

        # ── Left column: show the image ──
        image_display = image_raw.permute(1, 2, 0).numpy()  # (C,H,W) → (H,W,C)
        axes[i, 0].imshow(image_display)
        axes[i, 0].axis("off")
        axes[i, 0].set_title(f"True: {true_name}", fontsize=10, fontweight="bold")

        # ── Right column: show confidence bars ──
        colors = []
        for j, name in enumerate(CLASS_NAMES):
            if name == predicted_label and is_correct:
                colors.append("#2ecc71")   # Green = correct
            elif name == predicted_label and not is_correct:
                colors.append("#e74c3c")   # Red = wrong prediction
            elif name == true_name:
                colors.append("#f39c12")   # Orange = this was the true label
            else:
                colors.append("#bdc3c7")   # Gray = other classes

        axes[i, 1].barh(CLASS_NAMES, probabilities * 100, color=colors,
                        edgecolor="white", linewidth=0.5)
        axes[i, 1].set_xlim(0, 100)
        axes[i, 1].set_xlabel("Confidence (%)", fontsize=8)

        # Add result text
        result_text = "CORRECT" if is_correct else "WRONG"
        result_color = "#2ecc71" if is_correct else "#e74c3c"
        axes[i, 1].text(95, 4.5, f"{result_text}",
                        fontsize=10, fontweight="bold", color=result_color,
                        ha="right", va="center")

    plt.tight_layout()
    plt.savefig("predictions.png", dpi=150, bbox_inches="tight")
    print("Saved predictions visualization to: predictions.png")
    plt.close()


# -- 4. Show summary statistics ------------------------------------------------
def quick_accuracy_check(num_samples=1000):
    """
    Quickly check accuracy on a random subset of the test set.
    """
    indices = np.random.choice(len(test_dataset_normalized), size=num_samples, replace=False)

    correct = 0
    per_class_correct = {i: 0 for i in range(10)}
    per_class_total = {i: 0 for i in range(10)}

    model.eval()
    with torch.no_grad():
        for idx in indices:
            image, label = test_dataset_normalized[idx]
            output = model(image.unsqueeze(0).to(device))
            _, predicted = torch.max(output, 1)
            pred = predicted.item()

            per_class_total[label] += 1
            if pred == label:
                correct += 1
                per_class_correct[label] += 1

    accuracy = correct / num_samples * 100

    print(f"Quick accuracy check ({num_samples} random test images):")
    print(f"  Correct: {correct}/{num_samples}")
    print(f"  Accuracy: {accuracy:.1f}%\n")

    # Show per-class accuracy
    print("  Per-class accuracy:")
    print("  " + "-" * 30)
    for i, name in enumerate(CLASS_NAMES):
        if per_class_total[i] > 0:
            class_acc = per_class_correct[i] / per_class_total[i] * 100
            bar = "#" * int(class_acc // 5)
            print(f"  {name:>12s}: {class_acc:5.1f}%  {bar}")
    print()


# -- Run everything ------------------------------------------------------------
if __name__ == "__main__":
    quick_accuracy_check()
    predict_and_show(num_images=8)
    print("\nPrediction demo complete!")
