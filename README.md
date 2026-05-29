# 🖼️ CIFAR-10 Image Classifier

A beginner-friendly deep learning project that classifies images into 10 categories using a Convolutional Neural Network (CNN) built with **PyTorch**.

## 📋 About the Dataset

**CIFAR-10** contains **60,000 color images** (32×32 pixels) across **10 categories**:

| Label | Class      | Label | Class      |
|-------|------------|-------|------------|
| 0     | Airplane   | 5     | Dog        |
| 1     | Automobile | 6     | Frog       |
| 2     | Bird       | 7     | Horse      |
| 3     | Cat        | 8     | Ship       |
| 4     | Deer       | 9     | Truck      |

- **50,000** training images (5,000 per class)
- **10,000** test images (1,000 per class)

## 🚀 Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

### 2. Install dependencies

```bash
# CPU-only version (smaller download):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy scikit-learn

# OR if you have an NVIDIA GPU:
pip install torch torchvision
pip install matplotlib numpy scikit-learn
```

## 🏃 How to Run

Run the scripts **in order** — each step builds on the previous one:

### Step 1: Explore the Data

```bash
python explore_data.py
```

This will:
- Download the CIFAR-10 dataset (first run only, ~170 MB)
- Print dataset statistics (shapes, sizes, class distribution)
- Display a grid of sample images
- Save visualizations as PNG files

### Step 2: Train the Model

```bash
python train_model.py
```

This will:
- Preprocess the images (normalize pixel values, data augmentation)
- Build a CNN with 3 convolutional blocks
- Train for up to 25 epochs (with early stopping)
- Print test accuracy and a per-class performance report
- Save the trained model weights as `cifar10_model.pth`
- Save training history and confusion matrix plots

**⏱️ Training time:** ~5-15 minutes on CPU, ~2-5 minutes with GPU.

### Step 3: Make Predictions

```bash
python predict.py
```

This will:
- Load the trained model
- Classify random test images
- Display predictions with confidence bar charts
- Show per-class accuracy statistics

## 📁 Project Structure

```
cifar10-classifier/
├── README.md              ← You are here!
├── requirements.txt       ← Python dependencies
├── explore_data.py        ← Step 1: Load & visualize the dataset
├── train_model.py         ← Step 2: Build, train & evaluate the CNN
├── predict.py             ← Step 3: Make predictions with the model
│
│  (Generated after running the scripts)
├── data/                  ← Downloaded CIFAR-10 data
├── sample_images.png      ← Grid of sample training images
├── class_distribution.png ← Bar chart of class distribution
├── training_history.png   ← Accuracy & loss curves
├── confusion_matrix.png   ← Where the model gets confused
├── predictions.png        ← Prediction results with confidence bars
└── cifar10_model.pth      ← The saved trained model weights
```

## 🧠 Key Concepts Explained

### What is a CNN?
A **Convolutional Neural Network** uses small "filters" that slide across an image to detect features like edges, textures, and shapes. Deeper layers combine simple features into complex patterns (e.g., "edge" → "eye" → "cat face").

### What does each layer do?

| Layer              | Purpose                                                    |
|--------------------|------------------------------------------------------------|
| `Conv2d`           | Applies filters to detect patterns in the image            |
| `BatchNorm2d`      | Stabilizes and speeds up training                          |
| `ReLU`             | Activation function — introduces non-linearity             |
| `MaxPool2d`        | Shrinks the feature map, keeping the strongest signals     |
| `Dropout`          | Randomly disables neurons during training to prevent overfitting |
| `Flatten`          | Converts 2D feature maps into a 1D vector                 |
| `Linear`           | Fully connected layer for final classification             |
| `Softmax`          | Converts outputs into probabilities (summing to 1.0)       |

### PyTorch vs TensorFlow/Keras
This project uses **PyTorch** because:
- It supports the latest Python versions
- It gives you more control over the training loop (great for learning!)
- It's widely used in research and industry
- The code reads like regular Python, making it easier to debug

### What is overfitting?
When a model memorizes the training data instead of learning general patterns. Signs: high training accuracy but low test accuracy. We fight this with **Dropout**, **Data Augmentation**, and **Early Stopping**.

### What is normalization?
Scaling pixel values from `[0, 255]` to a standard range with mean ≈ 0 and std ≈ 1. Neural networks learn faster and better with small, consistent input values.

### What is data augmentation?
Creating variations of training images (flipping, cropping) to help the model learn more robust features. It's like showing the model the same cat from different angles.

## 📊 Expected Results

With the default settings, you should see a **test accuracy of ~88-92%**. The most common mistakes are:
- Confusing **cats ↔ dogs** (they have similar features)
- Confusing **automobiles ↔ trucks** (similar shapes)
- Confusing **deer ↔ horses** (similar body shapes)

## 🔧 Things to Try (Experiments!)

1. **Change the number of epochs** — What happens if you train longer?
2. **Adjust dropout rate** — Try 0.1 vs 0.5 and see the effect
3. **Add more Conv2d layers** — Does deeper = better?
4. **Remove data augmentation** — Comment out the RandomHorizontalFlip and RandomCrop lines
5. **Try a different optimizer** — Replace Adam with `optim.SGD(model.parameters(), lr=0.01, momentum=0.9)`
6. **Change the learning rate** — Try 0.0001 vs 0.01

## 📚 Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [CIFAR-10 Dataset Page](https://www.cs.toronto.edu/~kriz/cifar.html)
- [CNN Explainer (Interactive)](https://poloclub.github.io/cnn-explainer/)
