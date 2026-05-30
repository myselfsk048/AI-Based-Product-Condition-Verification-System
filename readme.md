# 🔍 Damage Detection Model — Transfer Learning with MobileNetV2

A **Deep Learning–based binary image classification system** for detecting **damaged** and **undamaged** products using **Transfer Learning with MobileNetV2**.

The model leverages **ImageNet pretrained weights**, **fine-tuning**, **data augmentation**, and **class imbalance handling** to achieve robust and efficient performance for automated product condition verification.

---

## 📌 Project Overview

This project aims to automate **damage detection** using computer vision and deep learning.

The model takes an input image and predicts whether the product is:

✅ **Damaged**
❌ **Undamaged**

This system can be applied in:

* **E-commerce returns & refunds automation**
* **Quality inspection systems**
* **Warehouse product verification**
* **Automated visual damage assessment**

---

## 🚀 Features

✔️ Binary image classification (**Damaged / Undamaged**)
✔️ **Transfer Learning** using MobileNetV2
✔️ **Fine-Tuning** of pretrained layers
✔️ **Data Augmentation** for better generalization
✔️ **Class Imbalance Handling** using class weights
✔️ **EarlyStopping & Learning Rate Scheduling**
✔️ Lightweight and efficient architecture
✔️ Easily deployable for real-world inference

---

## 🧠 Technologies Used

| Technology             | Purpose                       |
| ---------------------- | ----------------------------- |
| **Python**             | Core programming language     |
| **TensorFlow / Keras** | Deep learning framework       |
| **MobileNetV2**        | Pretrained CNN backbone       |
| **NumPy**              | Numerical computation         |
| **Matplotlib**         | Visualization                 |
| **Scikit-Learn**       | Class weight computation      |
| **Transfer Learning**  | Knowledge reuse from ImageNet |

---

# 📂 Project Structure

```bash
damage-detection-project/
│── dataset/
│   ├── train/
│   ├── valid/
│
│── notebooks/
│   ├── damage_detection.ipynb
│
│── models/
│   ├── damage_detection_model.keras
│
│── results/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│
│── README.md
│── requirements.txt
```

---

# ⚙️ Model Architecture

This project uses **MobileNetV2** as the base model with **Transfer Learning**.

### Architecture Pipeline

```text
Input Image (224 × 224 × 3)
            ↓
     MobileNetV2
   (ImageNet Weights)
            ↓
 GlobalAveragePooling2D
            ↓
      Dense(128, ReLU)
            ↓
      Dropout(0.6)
            ↓
 Dense(1, Sigmoid)
            ↓
 Prediction:
Damaged / Undamaged
```

---

## 🔬 Why MobileNetV2?

**MobileNetV2** was selected because it is:

* **Lightweight & Fast**
* Computationally efficient
* Suitable for real-time applications
* Excellent for transfer learning
* Optimized for low-resource deployment

Instead of training a CNN from scratch, the model uses **ImageNet pretrained knowledge**, improving accuracy and reducing training time.

---

# 🏗️ Training Strategy

The project follows a **Transfer Learning + Fine-Tuning** approach.

### Step 1: Feature Extraction

Initially, MobileNetV2 layers are loaded with **ImageNet pretrained weights**.

Low-level visual features such as:

* Edges
* Shapes
* Textures
* Patterns

are already learned.

---

### Step 2: Partial Fine-Tuning

Only the **last 30 layers** are unfrozen and trained.

```text
MobileNetV2 (155 Layers)

Layers 0–124   → Frozen
Layers 125–154 → Trainable
```

This prevents overfitting while allowing the model to adapt to the **damage detection task**.

---

# 📊 Hyperparameters

| Parameter         | Value                |
| ----------------- | -------------------- |
| Image Size        | 224 × 224            |
| Batch Size        | 8                    |
| Epochs            | 40                   |
| Optimizer         | Adam                 |
| Learning Rate     | 1e-5                 |
| Loss Function     | Binary Cross-Entropy |
| Output Activation | Sigmoid              |

---

# 🖼️ Data Augmentation

To improve model generalization and reduce overfitting, **image augmentation** is applied during training.

### Augmentations Used

| Technique        | Value     |
| ---------------- | --------- |
| Rotation         | ±30°      |
| Width Shift      | ±25%      |
| Height Shift     | ±25%      |
| Zoom             | ±35%      |
| Shear            | 0.2       |
| Horizontal Flip  | Enabled   |
| Brightness Range | 0.8 – 1.2 |

> **Note:** Validation data is only rescaled to ensure unbiased evaluation.

---

# ⚖️ Handling Class Imbalance

Real-world datasets often contain more **undamaged** than **damaged** samples.

To solve this issue, **class weights** are automatically computed using:

```python
compute_class_weight()
```

This ensures fair learning by assigning **higher importance to minority classes** during training.

---

# 🔄 Callbacks Used

## 1️⃣ EarlyStopping

Stops training automatically when validation loss stops improving.

### Configuration:

* Monitor: `val_loss`
* Patience: **7 epochs**
* Restore Best Weights: **Enabled**

---

## 2️⃣ ReduceLROnPlateau

Reduces learning rate when validation performance stagnates.

### Configuration:

* Monitor: `val_loss`
* Factor: **0.3**
* Patience: **3 epochs**
* Minimum LR: **1e-6**

---

# 📈 Training Visualization

The model tracks:

* **Training Accuracy**
* **Validation Accuracy**
* **Training Loss**
* **Validation Loss**

These plots help identify:

✅ Good learning
⚠️ Overfitting
⚠️ Underfitting

---

# 💾 Model Saving

After training, the model is saved in **Keras native format**:

```python
damage_detection_model.keras
```

You can reload the model anytime using:

```python
from tensorflow.keras.models import load_model

model = load_model("damage_detection_model.keras")
```

---

# ▶️ Installation & Setup

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/damage-detection-model.git
cd damage-detection-model
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Run Training Notebook

```bash
jupyter notebook
```

Open:

```text
damage_detection.ipynb
```

---

# 🎯 Results

The model successfully learns to distinguish between:

* **Damaged Products**
* **Undamaged Products**

through visual feature extraction and fine-tuning using **MobileNetV2 Transfer Learning**.

---

# 🔮 Future Improvements

* Multi-class damage severity detection
* Real-time webcam inference
* Streamlit deployment
* Explainable AI (Grad-CAM visualization)
* Edge deployment optimization

---

# 👨‍💻 Author

**Shashikant Sargam**
B.Tech Electronics Engineering
Gati Shakti Vishwavidyalaya

---

## ⭐ Support

If you found this project useful, consider giving it a **star ⭐** on GitHub.
