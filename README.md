# Comprehensive Analysis of Deep Learning Architectures  
### U-Net Segmentation • Autoencoder Feature Learning • Denoising Autoencoder (CIFAR-10)

This repository contains the code and report materials for three related computer vision experiments:

1. **U-Net** trained on a **segmentation dataset** (Oxford-IIIT Pet)  
2. **Convolutional autoencoder** trained as a **2D feature generator** on **CIFAR-10**  
3. **Denoising autoencoder** trained on **CIFAR-10**  
4. **Feature-space comparison** between **autoencoder features** and **pretrained CNN (VGG16) features** using **t-SNE** and clustering metrics

The work is implemented in TensorFlow/Keras and structured to be reproducible via shared Colab notebooks.

---

## 📌 Assignment Tasks

This repository implements the following assignment:

1. **Train and evaluate a U-Net** on a publicly available segmentation dataset.  
2. **Train an autoencoder** as a 2D feature generator and visualize CIFAR-10 features.  
3. **Compare autoencoder-generated features** with features extracted from a **pretrained CNN** (VGG16) and reduced with **PCA / t-SNE**.  
4. **Train a denoising autoencoder** for the CIFAR-10 dataset.

---

## 🔗 Code Availability (Colab Notebooks)

All three main parts are available as executable Google Colab notebooks:

- 🐶 **U-Net segmentation on Oxford Pet dataset**  
  👉 [Colab: U-Net Segmentation](https://colab.research.google.com/drive/1k230fcFTpyhSXldc7csk299npqGeazc3?usp=sharing)

- 🧬 **Autoencoder vs VGG16 Feature Extraction + t-SNE**  
  👉 [Colab: Feature Extraction and t-SNE](https://colab.research.google.com/drive/1iKv53w5HRkWLW59r-kAIkIgyAv_DGCh4?usp=sharing)

- 🧼 **CIFAR-10 Denoising Autoencoder**  
  👉 [Colab: Denoising Autoencoder](https://colab.research.google.com/drive/1AL02y7He7u-SRfCOwgHqKGPzAHEJ42DD?usp=sharing)

Each notebook includes full training code, visualization, and evaluation.

---

## 📂 Datasets

### Oxford-IIIT Pet Dataset (Segmentation)

- ~7,349 images of **cats and dogs** (37 breeds)  
- Pixel-wise masks with **foreground / background / boundary**  
- Images resized to **160×160** for U-Net  
- Used for **semantic segmentation with U-Net**

Example image and mask:

<p align="center">
  <img src="output_oxford_dataset_cat.jpeg" alt="Oxford Pet original cat image" width="360"/>
  <img src="oxford_dataset_cat_seg.png" alt="Oxford Pet segmentation mask" width="360"/>
</p>

---

### CIFAR-10 Dataset (Autoencoders & Feature Learning)

- 60,000 color images of size **32×32×3**  
- 10 classes (airplane, car, bird, cat, etc.)  
- **50,000 train / 10,000 test** images  
- Used for:
  - **Autoencoder feature learning**  
  - **VGG16 + t-SNE comparison**  
  - **Denoising autoencoder**

---

## 🏗️ Models and Architectures

### 1️⃣ U-Net for Image Segmentation

- Xception-style **U-Net** with separable convolutions and residual connections  
- **Encoder**:
  - Conv → BN → ReLU
  - 3 downsampling blocks with SeparableConv2D
  - Filters: 32 → 64 → 128 → 256
- **Decoder**:
  - 4 upsampling blocks with Conv2DTranspose
  - Skip connections from encoder to decoder
- **Training**:
  - Loss: sparse categorical crossentropy
  - Optimizer: Adam (1e-4)
  - Batch size: 64, ~50 epochs
  - Augmentation: flips, rotations, brightness/contrast

Segmentation example (input, GT, prediction):

<p align="center">
  <img src="prediction_unet.png" alt="U-Net segmentation result" width="850"/>
</p>

---

### 2️⃣ Convolutional Autoencoder for CIFAR-10 Feature Learning

**Encoder**

- Conv2D(32) → MaxPool  
- Conv2D(64) → MaxPool  
- Conv2D(128) → MaxPool  
- Flatten → Dense(128) → **128-D latent feature**

**Decoder**

- Dense → reshape to 4×4×128  
- Conv2DTranspose and upsampling back to 32×32  
- Final Conv2D(3, sigmoid) → reconstructed image

**Training**

- Loss: **MSE**  
- Optimizer: Adam  
- Epochs: ~100 with early stopping  
- Batch size: 64  

Latent features are then used as **2D t-SNE embeddings** to visualize CIFAR-10 structure.

---

### 3️⃣ VGG16 Feature Extraction + t-SNE Comparison

To compare autoencoder features with a strong supervised baseline:

- Use **pretrained VGG16** (ImageNet) without top classification layers  
- Extract features from **`block5_pool`**  
- Flatten to **512-D** vectors  
- Apply **t-SNE** on:
  - 128-D autoencoder features  
  - 512-D VGG16 features  
- Compare:
  - Cluster separation in 2D  
  - Intra / inter-class distances  
  - Silhouette-like separation ratio  

Feature-space visualization:

<p align="center">
  <img src="feature_comparison_autoencoder_and_vgg16.png" alt="t-SNE comparison of autoencoder and VGG16 features" width="850"/>
</p>

*(Left: Autoencoder features, Right: VGG16 features.)*  

VGG16 shows tighter class clusters (benefit of ImageNet pretraining); the autoencoder still captures meaningful structure in fewer dimensions.

---

### 4️⃣ Denoising Autoencoder for CIFAR-10

The denoising AE shares the same encoder–decoder structure as the basic autoencoder, but is trained to **remove noise**:

- **Noise model**:
  - Gaussian noise with σ = 0.2  
  - `x_noisy = x_clean + σ * N(0, 1)`  
  - Values clipped to [0, 1]

- **Training**:
  - Input: noisy images  
  - Target: clean images  
  - Loss: binary crossentropy  
  - Optimizer: Adam  
  - Epochs: ~100, batch size 256  

Denoising results:

<p align="center">
  <img src="denoiser_output.png" alt="Denoising AE output" width="850"/>
</p>

Row 1: clean images • Row 2: noisy inputs • Row 3: denoised reconstructions  

Training / validation loss:

<p align="center">
  <img src="Denoising_AE_Loss.png" alt="Denoising AE loss curves" width="420"/>
</p>

---

## ⚙️ Experimental Setup

- OS: Ubuntu 25  
- GPU: **NVIDIA RTX 5070 Ti (8 GB VRAM)**  
- Frameworks:
  - TensorFlow / Keras
  - NumPy, Matplotlib / Seaborn
  - scikit-learn (t-SNE, metrics)

**Memory optimizations** used due to 8 GB VRAM:

- Batch-wise feature extraction  
- Frequent `tf.keras.backend.clear_session()`  
- Smaller batch sizes for VGG16 and t-SNE  
- Sequential pipeline to avoid GPU over-allocation  

---

## 📊 Summary of Key Findings

- **U-Net segmentation** on Oxford Pets yields visually accurate masks, capturing pet boundaries and shapes well at 160×160 resolution.
- **Autoencoder features** are compact (128-D) and reasonably structured, but **VGG16 features** have better class separation in t-SNE and clustering metrics.
- **Denoising autoencoder** effectively removes moderate Gaussian noise from CIFAR-10 images, restoring key structures and colours while training remains stable.
- Limited GPU memory constrained:
  - Input resolution
  - Batch size
  - Number of epochs  
  Scaling these up is likely to further improve all three tasks.

---

## 👤 Author

**Akif Islam**  
Department of Computer Science & Engineering  
University of Rajshahi, Bangladesh  
📧 `s1910776135@ru.ac.bd`

---