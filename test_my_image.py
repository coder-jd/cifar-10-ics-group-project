"""
Test the CIFAR-10 model with YOUR OWN image!
Usage: python test_my_image.py
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ── Same model architecture as train_model.py ────────────────────────────────
class CIFAR10CNN(nn.Module):
    def __init__(self):
        super(CIFAR10CNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


# ── 1. Load the trained model ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CIFAR10CNN().to(device)
model.load_state_dict(torch.load("cifar10_model.pth",
                                  map_location=device, weights_only=True))
model.eval()
print("✅ Model loaded!\n")

# ── 2. Change this to your image path ────────────────────────────────────────
IMAGE_PATH = "my_image.jpg"   # ← PUT YOUR IMAGE NAME HERE

# ── 3. Load and preprocess the image ─────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((32, 32)),      # CIFAR-10 uses 32x32 images
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

raw_transform = transforms.Resize((128, 128))  # bigger size just for display

img_raw = Image.open(IMAGE_PATH).convert("RGB")
img_display = raw_transform(img_raw)
img_tensor = transform(img_raw).unsqueeze(0).to(device)

# ── 4. Predict ────────────────────────────────────────────────────────────────
with torch.no_grad():
    output = model(img_tensor)
    probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()

predicted_class = CLASS_NAMES[np.argmax(probabilities)]
confidence = np.max(probabilities) * 100

print(f"🔍 Prediction  : {predicted_class.upper()}")
print(f"📊 Confidence  : {confidence:.1f}%")
print()
print("All class probabilities:")
for name, prob in zip(CLASS_NAMES, probabilities):
    bar = "█" * int(prob * 40)
    print(f"  {name:>12s}: {prob*100:5.1f}%  {bar}")

# ── 5. Save result image ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.imshow(img_display)
ax1.axis("off")
ax1.set_title(f"Your Image", fontsize=12, fontweight="bold")

colors = ["#2ecc71" if n == predicted_class else "#bdc3c7" for n in CLASS_NAMES]
ax2.barh(CLASS_NAMES, probabilities * 100, color=colors, edgecolor="white")
ax2.set_xlim(0, 100)
ax2.set_xlabel("Confidence (%)")
ax2.set_title(f"Prediction: {predicted_class.upper()} ({confidence:.1f}%)",
              fontsize=12, fontweight="bold", color="#2ecc71")

plt.tight_layout()
plt.savefig("my_prediction.png", dpi=150)
print("\n✅ Saved result to: my_prediction.png")