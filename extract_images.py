"""
Extract all CIFAR-10 images from binary batch files into PNG images.
Organized by: data/images/train/<class_name>/ and data/images/test/<class_name>/
"""

import pickle
import numpy as np
from PIL import Image
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "cifar-10-batches-py")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "images")

# CIFAR-10 class names
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_batch(filepath):
    with open(filepath, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    # Images are stored as flat arrays: (10000, 3072) -> reshape to (10000, 3, 32, 32)
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # -> (N, 32, 32, 3)
    labels = batch[b"labels"]
    return images, labels

def save_images(images, labels, split_name):
    split_dir = os.path.join(OUTPUT_DIR, split_name)
    
    # Create class directories
    for name in CLASS_NAMES:
        os.makedirs(os.path.join(split_dir, name), exist_ok=True)
    
    # Track count per class for unique filenames
    class_counts = {name: 0 for name in CLASS_NAMES}
    
    for img_array, label in zip(images, labels):
        class_name = CLASS_NAMES[label]
        idx = class_counts[class_name]
        class_counts[class_name] += 1
        
        filename = f"{class_name}_{idx:04d}.png"
        filepath = os.path.join(split_dir, class_name, filename)
        
        img = Image.fromarray(img_array)
        img.save(filepath)
    
    return class_counts

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # --- Extract training images ---
    print("Extracting training images...")
    all_train_images = []
    all_train_labels = []
    
    for i in range(1, 6):
        batch_file = os.path.join(DATA_DIR, f"data_batch_{i}")
        print(f"  Loading {batch_file}...")
        images, labels = load_batch(batch_file)
        all_train_images.append(images)
        all_train_labels.extend(labels)
    
    all_train_images = np.concatenate(all_train_images, axis=0)
    print(f"  Saving {len(all_train_images)} training images as PNG...")
    counts = save_images(all_train_images, all_train_labels, "train")
    for cls, cnt in counts.items():
        print(f"    {cls}: {cnt} images")
    
    # --- Extract test images ---
    print("\nExtracting test images...")
    test_file = os.path.join(DATA_DIR, "test_batch")
    test_images, test_labels = load_batch(test_file)
    print(f"  Saving {len(test_images)} test images as PNG...")
    counts = save_images(test_images, test_labels, "test")
    for cls, cnt in counts.items():
        print(f"    {cls}: {cnt} images")
    
    print(f"\n✅ Done! Images saved to: {OUTPUT_DIR}")
    print(f"   📂 train/ — 50,000 images (10 classes × 5,000 each)")
    print(f"   📂 test/  — 10,000 images (10 classes × 1,000 each)")

if __name__ == "__main__":
    main()
