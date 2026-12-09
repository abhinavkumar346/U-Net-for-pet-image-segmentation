<div align="center">

# 🐾 Pet Segmentation with a U-Net Built from Scratch

### Pixel-accurate foreground / background masks for pet photos, using a custom 21M-parameter U-Net in TensorFlow / Keras

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Task-Semantic%20Segmentation-blue?style=flat-square" alt="Task"/>
  <img src="https://img.shields.io/badge/Val%20IoU-0.819-brightgreen?style=flat-square" alt="Validation IoU"/>
  <img src="https://img.shields.io/badge/Val%20Pixel%20Accuracy-92.0%25-brightgreen?style=flat-square" alt="Validation accuracy"/>
  <img src="https://img.shields.io/badge/Parameters-21.09M-orange?style=flat-square" alt="Parameters"/>
  <img src="https://img.shields.io/badge/Status-Complete-success?style=flat-square" alt="Status"/>
</p>

</div>

---

## 📌 The One-Line Summary (Google XYZ Format)

> **Accomplished [X]** → built a model that automatically cuts a pet out of its background,
> **as measured by [Y]** → a **0.819 IoU** and **92.0 % pixel accuracy** on the held-out validation set,
> **by doing [Z]** → training a **U-Net written from scratch** on 1,024 images, with synchronized augmentation, batch normalization, and an IoU-driven learning-rate and early-stopping schedule.

This README follows Google's **XYZ method** ("*Accomplished X, as measured by Y, by doing Z*"). Every section below maps to one of the three letters:

| Letter | Question it answers | Where to read it |
|:---:|---|---|
| **X** | *What did we build, and why does it matter?* | [Section 1: Problem](#1--x--the-problem-what-we-accomplished) |
| **Y** | *How do we know it works?* | [Section 6: Results](#6--y--results-how-we-measured-success) |
| **Z** | *How exactly did we do it?* | [Sections 2 to 5](#-z--how-we-did-it): Dataset, Pipeline, Architecture, Training, Optimizations |

---

## 📑 Table of Contents

1. [X: The Problem](#1--x--the-problem-what-we-accomplished)
2. [Z: Dataset & How to Load It](#2--z--dataset--how-to-load-it)
3. [Z: End-to-End Pipeline](#3--z--end-to-end-pipeline)
4. [Z: U-Net Architecture](#4--z--u-net-architecture)
5. [Z: Training Setup & Every Optimization (and Why)](#5--z--training-setup--every-optimization-and-why)
6. [Y: Results](#6--y--results-how-we-measured-success)
7. [Limitations & Next Steps](#7--limitations--next-steps)
8. [Getting Started](#8--getting-started)
9. [Repository Structure](#9--repository-structure)
10. [Tech Stack](#10--tech-stack)

---

## 1. 🎯 X: The Problem (What We Accomplished)

**Semantic segmentation** assigns a class to *every pixel* of an image. Here the task is **binary**: for each pixel, is it part of the **pet** (1) or the **background** (0)?

Why this matters: a precise pet mask is the building block for background removal, photo editing, product/pet-listing automation, and as a pre-processing step for downstream classification or tracking.

**What was delivered**

- A complete, reproducible pipeline: data download → pairing → preprocessing → augmentation → training → evaluation → saved model.
- A **U-Net implemented layer by layer** in Keras (no pre-trained backbone, no segmentation library).
- A trained model saved as `unet_pets.keras`, ready for inference.

---

## 2. 🗂 Z: Dataset & How to Load It

### Which dataset?

| Property | Value |
|---|---|
| **Name** | Oxford-IIIT Pet (segmentation-ready version) |
| **Source** | Kaggle: [`lucasiturriago/oxfordiiitpet`](https://www.kaggle.com/datasets/lucasiturriago/oxfordiiitpet) |
| **Task** | Binary segmentation (pet vs. background) |
| **Total pairs used** | **1,536** image/mask pairs |
| **Split** | **Train 1,024** (66.7 %) · **Valid 256** (16.7 %) · **Test 256** (16.7 %) |
| **Pairing check** | 100 % of images in every split had a matching mask (1024/1024, 256/256, 256/256) |
| **Mask format** | Grayscale image, thresholded to `{0, 1}` |

The original Oxford-IIIT Pet dataset is from the [Visual Geometry Group, University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/pets/). The Kaggle version used here ships with ready-made `Train / Valid / Test` splits.

<div align="center">
  <img src="assets/dataset_samples.png" width="70%" alt="Sample images and masks"/>
  <br/><sub><b>Fig. 1</b>: Sample training images (top) and their ground-truth masks (bottom).</sub>
</div>

### Folder layout expected by the code

```text
<DATA_DIR>/
├── Train/
│   ├── patches/            # RGB images  (.jpg / .png)
│   └── masks/class_0/      # binary masks, same file name as the image
├── Valid/
│   ├── patches/
│   └── masks/class_0/
└── Test/
    ├── patches/
    └── masks/class_0/
```

### How to load it

The notebook downloads the dataset automatically with [`kagglehub`](https://github.com/Kaggle/kagglehub):

```python
import kagglehub

path = kagglehub.dataset_download("lucasiturriago/oxfordiiitpet")
DATA_DIR = path
print(os.listdir(DATA_DIR))        # ['Test', 'Train', 'Valid']
```

> 💡 If `kagglehub` asks for credentials, run `kagglehub.login()` once, or set the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.
> On **Kaggle Notebooks**, you can instead attach the dataset from the *Add Data* panel.

Images and masks are then matched **by file name** (extension ignored) so a pair can never be misaligned:

```python
train_image_paths, train_mask_paths = get_pairs('Train')   # Train : 1024 matched pairs out of 1024 images
val_image_paths,   val_mask_paths   = get_pairs('Valid')   # Valid : 256 matched pairs out of 256 images
test_image_paths,  test_mask_paths  = get_pairs('Test')    # Test  : 256 matched pairs out of 256 images
```

> ⚠️ **Memory note:** all 1,536 pairs are decoded into float32 NumPy arrays in RAM (≈ **1.6 GB**). Make sure your machine or Kaggle session has at least 4 GB free.

---

## 3. 🔄 Z: End-to-End Pipeline

```mermaid
flowchart LR
    A["📥 Kaggle dataset<br/>kagglehub"] --> B["🔗 Pair image ↔ mask<br/>by file name"]
    B --> C["🧼 Preprocess<br/>resize 256×256"]
    C --> D["🧮 NumPy arrays<br/>in RAM"]
    D --> E["⚙️ tf.data pipeline<br/>shuffle · augment · batch · prefetch"]
    E --> F["🧠 U-Net<br/>21.09M params"]
    F --> G["📉 Training<br/>Adam · BCE · callbacks"]
    G --> H["📊 Evaluation<br/>IoU · overlays"]
    H --> I["💾 unet_pets.keras"]

    style A fill:#20BEFF,color:#fff,stroke:none
    style F fill:#2563EB,color:#fff,stroke:none
    style G fill:#16A34A,color:#fff,stroke:none
    style I fill:#334155,color:#fff,stroke:none
```

### Preprocessing details

| Step | Images | Masks | Why |
|---|---|---|---|
| Open & convert | `convert('RGB')` | `convert('L')` (grayscale) | Guarantees a consistent 3-channel / 1-channel shape, even if some files are palette or RGBA images |
| Resize | `cv.resize` → **256×256** (default bilinear) | `cv.resize` → **256×256** with **`INTER_NEAREST`** | A fixed size lets us batch; nearest-neighbour avoids creating blurry, invented label values on mask edges |
| Scale / binarize | `/ 255.0` → `[0, 1]` | `> 127` → `{0.0, 1.0}`, plus channel axis | Stable gradients for images; clean binary targets for the sigmoid + BCE loss |
| Sanity check | `min/max = 0.0 / 1.0` | `unique = [0., 1.]` | Verified in the notebook before training |

---

## 4. 🧠 Z: U-Net Architecture

The model is a classic **encoder–decoder U-Net**, written with small reusable helper functions (`conv_layer`, `encoder_block`, `decoder_block`, …) so the whole network is built by composing blocks.

<div align="center">
  <img src="assets/unet_architecture.png" width="95%" alt="U-Net architecture diagram"/>
  <br/><sub><b>Fig. 2</b>: The U-Net implemented in this project. Blue = encoder, purple = bottleneck, green = decoder, orange dashed = skip connections.</sub>
</div>

### How it works in plain English

1. **Encoder (left side), "what is in the image?"**: each block applies three 3×3 convolutions, then batch norm and ReLU, then halves the resolution with max-pooling. Resolution shrinks (256 → 16) while the number of feature channels grows (64 → 512), so the network learns increasingly abstract features.
2. **Bottleneck, "the most compressed view"**: at 16×16 the first decoder block's three 512-filter convolutions act as the bottleneck.
3. **Decoder (right side), "where exactly is it?"**: each block applies three convolutions, then a **learned up-sampling** (`Conv2DTranspose`, stride 2) that doubles the resolution.
4. **Skip connections, "don't forget the details"**: the pre-pooling feature maps from the encoder are **concatenated** onto the decoder at the same resolution. This hands fine edge/texture information straight to the output, which is what makes U-Nets sharp at object boundaries.
5. **Head**: three more 3×3 convolutions (64 filters), then a **1×1 convolution with sigmoid**, giving a per-pixel probability that the pixel is "pet".

### Layer-by-layer shape table

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | 256 × 256 × 3 |
| Encoder 1 | 3×Conv(64) → BN → ReLU → Dropout → MaxPool | skip `f1` 256×256×64 → 128×128×64 |
| Encoder 2 | 3×Conv(128) → BN → ReLU → Dropout → MaxPool | skip `f2` 128×128×128 → 64×64×128 |
| Encoder 3 | 3×Conv(256) → BN → ReLU → Dropout → MaxPool | skip `f3` 64×64×256 → 32×32×256 |
| Encoder 4 | 3×Conv(512) → BN → ReLU → Dropout → MaxPool | skip `f4` 32×32×512 → 16×16×512 |
| Decoder 1 | 3×Conv(512) → ConvT → BN → ReLU → Dropout → **Concat(f4)** | 32 × 32 × 1024 |
| Decoder 2 | 3×Conv(256) → ConvT → BN → ReLU → Dropout → **Concat(f3)** | 64 × 64 × 512 |
| Decoder 3 | 3×Conv(128) → ConvT → BN → ReLU → Dropout → **Concat(f2)** | 128 × 128 × 256 |
| Decoder 4 | 3×Conv(64) → ConvT → BN → ReLU → Dropout → **Concat(f1)** | 256 × 256 × 128 |
| Head | 3×Conv(64) → Conv1×1 + **Sigmoid** | 256 × 256 × 1 |

### Model size

| | Parameters | Memory |
|---|---:|---:|
| **Total** | **21,087,489** | 80.44 MB |
| Trainable | 21,083,649 | 80.43 MB |
| Non-trainable (BatchNorm statistics) | 3,840 | 15 KB |

### Building blocks (code)

```python
model = build_unet(input_shape=(256, 256, 3), num_classes=1)
# num_classes == 1 → sigmoid (binary);  num_classes > 1 → softmax (multi-class ready)
```

The builder is **multi-class ready**: changing `num_classes` automatically swaps the final activation from `sigmoid` to `softmax`.

---

## 5. ⚙️ Z: Training Setup & Every Optimization (and Why)

### Configuration at a glance

| Setting | Value |
|---|---|
| Input size | 256 × 256 × 3 |
| Batch size | 16 (→ 64 steps per epoch) |
| Epochs | 50 (max) |
| Optimizer | Adam, initial learning rate `1e-4` |
| Loss | Binary Cross-Entropy |
| Metrics | **Binary IoU** (foreground class, threshold 0.5) and pixel accuracy |
| Speed observed | ≈ 58 s / epoch in the notebook run |

### Optimization catalogue: what we did and the reason behind it

#### 🧱 A. Data-level optimizations

| # | Optimization | What was done | Why |
|---|---|---|---|
| 1 | **Name-based image/mask pairing** | A dictionary maps each mask file name (without extension) to its path; only matched pairs are kept | Prevents silent image–mask misalignment, which would train the model on wrong labels with no error raised |
| 2 | **Nearest-neighbour mask resizing** | `INTER_NEAREST` for masks, default interpolation for images | Interpolating a mask creates in-between grey values that are not real labels and blur the boundary the model must learn |
| 3 | **Mask binarization** | `mask > 127` → `{0, 1}` | Guarantees clean targets for BCE and IoU even if JPEG-style artefacts exist in the mask files |
| 4 | **Pixel normalization** | Divide by 255 | Keeps inputs in a small range, which makes optimization stable and faster to converge |
| 5 | **Pre-loading into NumPy arrays** | Whole dataset decoded once, before training | Avoids re-reading and re-decoding image files every epoch, so the GPU is not left waiting on disk I/O |

#### 🔁 B. Input-pipeline & augmentation optimizations

| # | Optimization | What was done | Why |
|---|---|---|---|
| 6 | **Synchronized augmentation** | One random coin-flip decides the horizontal flip, and `tf.cond` applies it to **both** image and mask | If only the image flipped, the mask would no longer line up with the pet. Image and label must always transform together |
| 7 | **Brightness jitter (images only)** | `random_brightness(0.1)` followed by `clip_by_value(0, 1)` | Makes the model robust to lighting changes. It is applied only to the image because masks are labels, not photos. Clipping keeps values valid |
| 8 | **Augmentation on training data only** | Validation set is only batched, never augmented or shuffled | Validation must be a fair, repeatable measurement of generalization |
| 9 | **Full shuffle** | `shuffle(1024)`, equal to the training-set size | Every epoch sees a new ordering, which reduces order-related bias in the gradient updates |
| 10 | **Parallel map + prefetch** | `num_parallel_calls=AUTOTUNE`, `prefetch(AUTOTUNE)` | Augmentation of the next batch runs on the CPU while the GPU trains on the current one, which hides data-loading latency |

#### 🏗 C. Architecture-level optimizations

| # | Optimization | What was done | Why |
|---|---|---|---|
| 11 | **Skip connections** | Encoder features concatenated into the decoder at each scale | Recovers spatial detail lost by pooling, which gives sharper mask edges. It also shortens the gradient path, which eases training |
| 12 | **Batch Normalization** | One BN + ReLU after each conv stack | Stabilizes and speeds up training and allows a higher effective learning rate. It also adds a mild regularizing effect |
| 13 | **`use_bias=False` in convolutions** | Bias removed in every conv and transposed-conv | BatchNorm has its own shift (β) parameter, so a conv bias is redundant and only wastes parameters |
| 14 | **`padding='same'`** | All convs and pools preserve spatial alignment | Encoder and decoder feature maps match exactly, so they can be concatenated with **no cropping** |
| 15 | **Learned up-sampling** | `Conv2DTranspose` (stride 2) instead of fixed interpolation | The network *learns* how to up-sample, which usually reconstructs finer boundaries than plain resizing |
| 16 | **Configurable dropout** | A `Dropout` layer is wired into every encoder and decoder block (currently `0.0`, i.e. disabled) | Provides a ready regularization knob. It can be raised (e.g. 0.1–0.3) if overfitting grows, without changing the architecture |
| 17 | **Sigmoid output head** | `Conv2D(1, 1×1, activation='sigmoid')` | Outputs an independent probability per pixel, which is exactly what binary segmentation with BCE needs |

#### 📉 D. Training-loop optimizations

| # | Optimization | What was done | Why |
|---|---|---|---|
| 18 | **Low initial learning rate** | Adam at `1e-4` | A U-Net trained from scratch is sensitive. A conservative rate avoids divergence in early epochs |
| 19 | **IoU as the monitored metric** | `BinaryIoU(target_class_ids=[1])` | Counts **only the pet class**. Plain accuracy is misleading here because background pixels dominate, so a model that predicts "all background" would still score high. IoU is also the standard segmentation metric |
| 20 | **`ReduceLROnPlateau`** | Monitor `val_iou`, ×0.5 after 3 stagnant epochs, floor `1e-6` | Takes large steps early, then automatically fine-tunes with smaller steps once progress stalls. In this run the rate dropped 1e-4 → 5e-5 → 2.5e-5 → 1.25e-5 → 6.25e-6 → 3.1e-6 |
| 21 | **`EarlyStopping`** | Monitor `val_iou`, patience 15, `restore_best_weights=True` | Stops wasting compute when validation stops improving and rolls back to the best weights (it did not trigger in this run, since validation IoU was still creeping up) |
| 22 | **`ModelCheckpoint`** | Saves `best_unet.keras` whenever `val_iou` improves | Guarantees the best model is kept even if the final epochs get slightly worse |

---

## 6. 📊 Y: Results (How We Measured Success)

### Headline metrics

| Metric | Training (epoch 50) | Validation (best epoch: 48) |
|---|---:|---:|
| **IoU** (pet class) | 0.915 | **0.819** |
| **Pixel accuracy** | 96.4 % | **92.0 %** |
| **BCE loss** | 0.091 | 0.231 (best: 0.224 at epoch 42) |

Validation IoU improved from **0.484** in epoch 1 to **0.819**, a **+0.335** gain, and training loss fell from 0.502 to 0.091.

### Training curves

<div align="center">
  <img src="assets/training_curves.png" width="95%" alt="Loss, IoU and learning-rate curves"/>
  <br/><sub><b>Fig. 3</b>: Loss, IoU, and learning-rate schedule across the 50 epochs. The step-downs in the right panel are <code>ReduceLROnPlateau</code> events, and they line up with the validation curves settling from jagged to smooth.</sub>
</div>

**How to read it**

- **Early epochs (1–25):** validation is noisy and spiky. This is normal for a from-scratch U-Net with BatchNorm and a small validation set.
- **After the LR drops (epoch ~22 onward):** validation loss and IoU smooth out and climb steadily. This is the benefit of the LR scheduler.
- **Late epochs:** validation IoU plateaus near 0.82 while training IoU keeps rising to 0.91. This gap indicates mild overfitting (see [Limitations](#7--limitations--next-steps)).

### Qualitative results on test images

Six test images were picked at random. Columns are: image · ground-truth mask · predicted mask (with per-image IoU) · red overlay.

<div align="center">
  <img src="assets/predictions.png" width="75%" alt="Test predictions"/>
  <br/><sub><b>Fig. 4</b>: Predictions on random test images. Per-image IoU ranges from 0.29 to 0.93 in this sample.</sub>
</div>

**What the examples show**

- ✅ **Strong when the pet is large and well separated** from the background (IoU 0.80 – 0.93), with clean outlines around ears, legs, and fur.
- ⚠️ **Weaker on cluttered scenes.** In the last row, a small dog curled up on an orange armchair gets IoU 0.29 because the model spreads the mask onto the similarly coloured chair. This is the clearest failure mode and a good target for future work.

---

## 7. 🔭 Limitations & Next Steps

Being transparent about what this project does *not* yet show:

| Observation | Suggested next step |
|---|---|
| **No aggregate test-set score yet.** The notebook reports validation metrics and per-image IoU on 6 random test samples, not the IoU over all 256 test images | Run `model.evaluate(test_images, test_masks)` and report test IoU / Dice |
| **Train/validation gap** (IoU 0.915 vs. 0.819) suggests overfitting on a small 1,024-image training set | Turn on dropout (0.1–0.3), add stronger augmentation (rotation, zoom, colour jitter), or add weight decay |
| **Weak on cluttered / low-contrast backgrounds** | Use a **Dice + BCE** combined loss, which handles class imbalance better, or add more varied training data |
| **Trained from scratch** | Swap the encoder for a pre-trained backbone (e.g. ResNet or EfficientNet) for faster convergence and better accuracy |
| **Binary only** | The code is already multi-class ready (`num_classes > 1` → softmax), so extending to pet breeds or trimap classes is straightforward |
| **Reproducibility** | Set random seeds (`tf.keras.utils.set_random_seed`) so the random test samples and shuffling are repeatable |

---

## 8. 🚀 Getting Started

### Requirements

```text
python >= 3.10
tensorflow >= 2.16
numpy
opencv-python
pillow
matplotlib
kagglehub
```

### Install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install tensorflow numpy opencv-python pillow matplotlib kagglehub
```

> 🖥 A **GPU is strongly recommended**. Training took about 58 seconds per epoch in the original run. Kaggle Notebooks or Google Colab with a free GPU both work.

### Run

1. Open the notebook in Jupyter, Kaggle, or Colab.
2. Run all cells from top to bottom. The dataset is downloaded automatically in the first cell.
3. After training, the model is saved as `unet_pets.keras` (and the best checkpoint as `best_unet.keras`).

> The final cell saves to `/kaggle/working/unet_pets.keras`. Change this path if you run outside Kaggle.

### Use the trained model for inference

```python
import numpy as np, cv2 as cv, tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("unet_pets.keras", compile=False)

img = Image.open("my_pet.jpg").convert("RGB")
x = cv.resize(np.array(img), (256, 256)).astype("float32") / 255.0

prob = model.predict(x[None, ...])[0, :, :, 0]     # 256×256 probabilities
mask = (prob > 0.5).astype("uint8")                  # binary pet mask

# Overlay in red
overlay = x.copy()
overlay[mask == 1] = 0.5 * overlay[mask == 1] + 0.5 * np.array([1, 0, 0])
```

---

## 9. 📁 Repository Structure

```text
.
├── README.md                     # You are here
├── notebook8454ed2e08.ipynb      # Full code: data → model → training → evaluation
├── unet_pets.keras               # Trained model (generated by the notebook)
├── best_unet.keras               # Best checkpoint by val IoU (generated by the notebook)
└── assets/
    ├── unet_architecture.png     # Fig. 2
    ├── dataset_samples.png       # Fig. 1
    ├── training_curves.png       # Fig. 3
    └── predictions.png           # Fig. 4
```

---

## 10. 🧰 Tech Stack

<div align="center">

| Tool | Role in this project |
|:---:|---|
| <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white"/> | Core language |
| <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white"/> | Deep-learning engine, `tf.data` input pipeline, augmentation ops |
| <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white"/> | Model definition, training loop, callbacks, metrics |
| <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white"/> | Image resizing (bilinear for images, nearest-neighbour for masks) |
| <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white"/> | Array handling, thresholding, IoU computation |
| <img src="https://img.shields.io/badge/Pillow-3776AB?style=flat-square&logo=python&logoColor=white"/> | Reading images and converting colour modes |
| <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white"/> | Visualizing samples, curves, and prediction overlays |
| <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white"/> | Dataset hosting and notebook runtime |
| <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white"/> | Interactive development environment |

</div>

---

## 🙏 Acknowledgements

- **Dataset:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi, Vedaldi, Zisserman & Jawahar), and the Kaggle re-packaging by [`lucasiturriago`](https://www.kaggle.com/datasets/lucasiturriago/oxfordiiitpet).
- **Architecture:** inspired by *U-Net: Convolutional Networks for Biomedical Image Segmentation* (Ronneberger, Fischer & Brox, 2015).

<div align="center">

**Made with ❤️ using TensorFlow & Keras**

⭐ If you found this project useful, please consider starring the repository.

</div>
