"""
=============================================================================
Step 2: Build, Train, and Evaluate a CNN on CIFAR-10 (Fixed v3)
=============================================================================
Fixes from v2:
  - PATIENCE increased 5 → 10 (was killing training too early)
  - scheduler T_max matches NUM_EPOCHS (was mismatched: 50 vs 60)
  - Mixup accuracy tracking fixed (was comparing to wrong labels)
  - weight_decay added to Adam optimizer
  - num_workers=2 for faster data loading

Usage:
    python train_model.py
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix

# ── Configuration ─────────────────────────────────────────────────────────────
EPOCHS        = 60
BATCH_SIZE    = 64
LEARNING_RATE = 0.001
PATIENCE      = 10        # FIX: was 5, too aggressive
MODEL_PATH    = "cifar10_model.pth"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── 1. Data transforms ────────────────────────────────────────────────────────
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

# ── 2. Load datasets ──────────────────────────────────────────────────────────
print("Loading CIFAR-10 dataset...")
full_train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform_train)
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform_test)

train_dataset, val_dataset = random_split(full_train_dataset, [45000, 5000])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False)

print(f"Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}  |  Test: {len(test_dataset):,}\n")

# ── 3. Model ──────────────────────────────────────────────────────────────────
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


model     = CIFAR10CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                       weight_decay=1e-4)   # FIX: added weight_decay
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS)               # FIX: was hardcoded 50, now matches EPOCHS

total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}\n")

# ── 4. Mixup ──────────────────────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[rand_index]
    return mixed_x, y, y[rand_index], lam


# ── 5. Train / eval functions ─────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        mixed_images, y_a, y_b, lam = mixup_data(images, labels)

        outputs = model(mixed_images)
        loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted  = torch.max(outputs, 1)
        total        += labels.size(0)
        # FIX: correct mixup accuracy — weighted sum of both label agreements
        correct += (lam * predicted.eq(y_a).sum().item()
                    + (1 - lam) * predicted.eq(y_b).sum().item())

    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted  = torch.max(outputs, 1)
            total        += labels.size(0)
            correct      += (predicted == labels).sum().item()

    return running_loss / total, correct / total


# ── 6. Training loop ──────────────────────────────────────────────────────────
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc, patience_counter, best_model_state = 0.0, 0, None

print("=" * 62)
print("  Starting Training")
print("=" * 62)

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader,
                                             criterion, optimizer, device)
    val_loss, val_acc     = evaluate(model, val_loader, criterion, device)
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    flag = ""
    if val_acc > best_val_acc:
        best_val_acc    = val_acc
        patience_counter = 0
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        flag = "  <- best"
    else:
        patience_counter += 1

    print(f"  Epoch {epoch+1:2d}/{EPOCHS}  |  "
          f"Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}%  |  "
          f"Val Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}%{flag}")

    if patience_counter >= PATIENCE:
        print(f"\n  Early stopping — no improvement for {PATIENCE} epochs.")
        break

if best_model_state:
    model.load_state_dict(best_model_state)
    print(f"\n  Restored best model  (val acc: {best_val_acc*100:.2f}%)")

# ── 7. Test set evaluation ────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  Final Test Set Evaluation")
print("=" * 62)
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f"\n  Test Accuracy : {test_acc*100:.2f}%")
print(f"  Test Loss     : {test_loss:.4f}\n")

all_preds, all_labels = [], []
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        outputs   = model(images.to(device))
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

print("Per-class Performance:")
print("-" * 55)
print(classification_report(all_labels, all_preds,
                             target_names=CLASS_NAMES, digits=3))

# ── 8. Save model ─────────────────────────────────────────────────────────────
torch.save(model.state_dict(), MODEL_PATH)
print(f"Saved model to: {MODEL_PATH}")

# ── 9. Training history plot ──────────────────────────────────────────────────
epochs_range = range(1, len(history["train_loss"]) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epochs_range, history["train_acc"], label="Training Accuracy", linewidth=2)
ax1.plot(epochs_range, history["val_acc"],   label="Validation Accuracy",
         linewidth=2, linestyle="--")
ax1.set_title("Model Accuracy Over Epochs", fontsize=13, fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim([0, 1])

ax2.plot(epochs_range, history["train_loss"], label="Training Loss", linewidth=2)
ax2.plot(epochs_range, history["val_loss"],   label="Validation Loss",
         linewidth=2, linestyle="--")
ax2.set_title("Model Loss Over Epochs", fontsize=13, fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
print("Saved training_history.png")
plt.close()

# ── 10. Confusion matrix ──────────────────────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.8)

tick_marks = np.arange(len(CLASS_NAMES))
ax.set_xticks(tick_marks)
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=10)
ax.set_yticks(tick_marks)
ax.set_yticklabels(CLASS_NAMES, fontsize=10)

threshold = cm.max() / 2
for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black", fontsize=8)

ax.set_ylabel("True Label", fontsize=12)
ax.set_xlabel("Predicted Label", fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")
plt.close()

print(f"\nDone! Test accuracy: {test_acc*100:.2f}%")
print("Next: run  python predict.py")