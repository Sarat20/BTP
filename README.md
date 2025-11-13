# 🎯 BTP Project: Interpretable Gesture Recognition

## ConvNeXt-Tiny + ViT-Base with Chinese Whispers Clustering and XAI

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Interpretability](#interpretability)
- [Future Work](#future-work)
- [References](#references)

---

## 🎓 Overview

This project implements an **interpretable gesture recognition system** that combines the strengths of:
- **ConvNeXt-Tiny**: Modern CNN for local spatial feature extraction
- **ViT-Base**: Vision Transformer for global context understanding
- **Chinese Whispers**: Graph-based clustering for embedding analysis
- **XAI Techniques**: Grad-CAM, Attention Visualization, and SHAP for model explainability

### Why This Matters

Traditional gesture recognition models are "black boxes" - they make predictions without explaining their reasoning. This project addresses this by:
1. Creating **meaningful embeddings** that can be analyzed and understood
2. Using **Chinese Whispers clustering** to discover natural groupings in learned representations
3. Providing **visual explanations** through Grad-CAM and attention maps
4. Enabling **trust and transparency** in AI systems for Human-Computer Interaction

---

## 🎯 Problem Statement

**Goal**: Build a network that learns interpretable gesture and speech representations.

### Key Objectives:
1. ✅ Combine gesture (image/video) inputs for robust representation learning
2. ✅ Use **Chinese Whispers clustering** to analyze embedding similarities
3. ✅ Ensure embeddings are **meaningful and explainable**, not just accurate
4. ✅ Improve transparency in neural networks for trustworthy AI

### Challenges:
- Neural networks lack scalable ways to capture embedding meaning
- Models often group unrelated gestures together
- Black-box nature reduces trust and hinders debugging
- Need for interpretable models in safety-critical Human-Computer Interaction

---

## 🏗️ Architecture

### Model Pipeline

```
Input Image (224×224×3)
         ↓
    ┌────────────────┬────────────────┐
    │                │                │
ConvNeXt-Tiny    ViT-Base         (Parallel)
(Local Features)  (Global Context)
    │                │
    └────────┬───────┘
             ↓
      Fusion Layer
      (Concatenate/Attention)
             ↓
    Embedding Layer (512-D)
    (Interpretable Features)
             ↓
    Classification Head
             ↓
       Predictions
             ↓
    Chinese Whispers
      (Clustering)
             ↓
    XAI Analysis
  (Grad-CAM, SHAP)
```

### Components:

#### 1. **ConvNeXt-Tiny Branch**
- Modern CNN architecture
- Hierarchical feature extraction
- Strong local spatial understanding
- Pre-trained on ImageNet

#### 2. **ViT-Base Branch**
- Vision Transformer with self-attention
- Global context modeling
- Long-range dependencies
- Pre-trained on ImageNet-21k

#### 3. **Fusion Layer**
- **Concatenate**: Simple feature combination
- **Attention**: Learned weighted fusion
- **Weighted Sum**: Trainable weighting

#### 4. **Embedding Layer**
- 512-dimensional representation
- Designed for interpretability
- Used for clustering and analysis

#### 5. **Chinese Whispers Clustering**
- Graph-based unsupervised clustering
- Discovers natural groupings
- No predefined cluster count
- Similarity-threshold driven

#### 6. **XAI Components**
- **Grad-CAM**: Visual attention for CNNs
- **Grad-CAM++**: Improved localization
- **Attention Rollout**: ViT attention visualization
- **SHAP**: Feature importance analysis

---

## ✨ Features

### 🔥 Core Features
- [x] Hybrid ConvNeXt-Tiny + ViT-Base architecture
- [x] Multiple fusion strategies (concatenate, attention, weighted)
- [x] Chinese Whispers clustering for embedding analysis
- [x] Comprehensive XAI toolkit (Grad-CAM, attention visualization)
- [x] Automated embedding extraction and visualization
- [x] t-SNE visualization for cluster discovery

### 📊 Training Features
- [x] Mixed precision training (AMP)
- [x] Cosine annealing learning rate scheduler
- [x] Label smoothing and advanced augmentations
- [x] TensorBoard logging
- [x] Automatic checkpoint saving
- [x] Gradient clipping for stability

### 📈 Evaluation Features
- [x] Comprehensive metrics (Accuracy, Precision, Recall, F1)
- [x] Confusion matrix visualization
- [x] Clustering quality metrics (ARI, NMI, Silhouette)
- [x] Training curve plotting
- [x] Per-class performance analysis

### 🔍 Interpretability Features
- [x] Grad-CAM heatmap generation
- [x] Grad-CAM++ for better localization
- [x] ViT attention rollout visualization
- [x] Embedding space visualization (t-SNE)
- [x] Cluster size distribution analysis
- [x] Model decision explanation

---

## 💻 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)
- 8GB+ RAM
- 4GB+ GPU memory (recommended)

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd BTP-IMPLEMENTATION
```

### Step 2: Create Virtual Environment

```bash
# Using conda
conda create -n btp python=3.8
conda activate btp

# Or using venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 📊 Dataset

### ASL Alphabet Dataset

This project uses the **American Sign Language (ASL) Alphabet** dataset:
- **29 classes**: A-Z + del, nothing, space
- **87,000 images**: 3,000 per class
- **Image size**: 224×224×3 RGB
- **Source**: Pre-organized in `DATA/DATA/asl_alphabet_train/`

### Dataset Structure

```
DATA/
└── DATA/
    └── asl_alphabet_train/
        ├── A/
        │   ├── A1.jpg
        │   ├── A2.jpg
        │   └── ...
        ├── B/
        ├── C/
        └── ...
        └── space/
```

### Custom Dataset

To use your own gesture dataset:

1. Organize in the same structure (one folder per class)
2. Update `config.yaml`:
   ```yaml
   data:
     root_dir: "path/to/your/dataset"
     num_classes: <your_num_classes>
   ```

---

## 🚀 Usage

### Quick Start

#### 1. **Train the Model**

```bash
# Basic training
python train.py --config config.yaml --output_dir outputs

# Custom settings
python train.py --config config.yaml --batch_size 64 --epochs 30 --lr 0.0001
```

#### 2. **Monitor Training (TensorBoard)**

```bash
tensorboard --logdir outputs/tensorboard
```

#### 3. **View Results**

All outputs are saved in `outputs/`:
- `checkpoints/`: Model checkpoints
- `visualizations/`: Plots and figures
- `xai/`: Explainability visualizations
- `final_metrics.txt`: Final evaluation metrics

### Advanced Usage

#### Custom Configuration

Edit `config.yaml` to customize:

```yaml
model:
  fusion:
    method: "attention"  # Try: concatenate, attention, weighted_sum
    embedding_dim: 512
    dropout: 0.3

clustering:
  threshold: 0.75  # Adjust for clustering sensitivity
  iterations: 50

xai:
  methods:
    - "gradcam"
    - "gradcam++"
    - "attention_rollout"
```

#### Resume Training

```bash
python train.py --resume outputs/checkpoints/checkpoint_epoch_10.pth
```

#### Inference

```python
import torch
from src.models import ConvNeXtViTHybrid
from PIL import Image
from torchvision import transforms

# Load model
model = ConvNeXtViTHybrid(num_classes=29, embedding_dim=512)
checkpoint = torch.load('outputs/checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load and preprocess image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

image = Image.open('test_image.jpg')
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image_tensor)
    prediction = output['logits'].argmax(dim=1)
    print(f"Predicted class: {prediction.item()}")
```

---

## 📁 Project Structure

```
BTP-IMPLEMENTATION/
├── config.yaml                 # Configuration file
├── requirements.txt            # Dependencies
├── train.py                    # Main training script
├── README.md                   # This file
│
├── src/
│   ├── models/
│   │   ├── convnext_vit_hybrid.py   # Hybrid model architecture
│   │   └── embedding_extractor.py   # Embedding extraction
│   │
│   ├── data/
│   │   └── dataset.py              # Dataset and DataLoader
│   │
│   ├── clustering/
│   │   └── chinese_whispers.py     # Clustering algorithm
│   │
│   ├── xai/
│   │   ├── gradcam.py              # Grad-CAM implementation
│   │   └── attention_viz.py        # Attention visualization
│   │
│   └── utils/
│       ├── visualizations.py       # Plotting utilities
│       └── metrics.py              # Evaluation metrics
│
├── DATA/
│   └── DATA/
│       └── asl_alphabet_train/     # Dataset
│
└── outputs/                        # Training outputs
    ├── checkpoints/
    ├── visualizations/
    ├── xai/
    └── tensorboard/
```

---

## 📈 Results

### Expected Performance

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | ~95-98% |
| **Training Time** | ~2-3 hours (50 epochs, GPU) |
| **Model Size** | ~350 MB |
| **Inference Speed** | ~50ms per image (GPU) |

### Clustering Metrics

| Metric | Description | Expected Range |
|--------|-------------|----------------|
| **ARI** (Adjusted Rand Index) | Clustering quality | 0.6 - 0.9 |
| **NMI** (Normalized Mutual Info) | Cluster-label alignment | 0.7 - 0.95 |
| **Silhouette Score** | Cluster separation | 0.3 - 0.6 |

### Visualizations Generated

1. **Training Curves**: Loss and accuracy over epochs
2. **Confusion Matrix**: Per-class performance
3. **t-SNE Plots**: True labels vs discovered clusters
4. **Grad-CAM Heatmaps**: Visual attention maps
5. **Attention Rollout**: ViT attention patterns
6. **Cluster Distribution**: Size and composition analysis

---

## 🔍 Interpretability

### Why Interpretability Matters

1. **Trust**: Users can understand model decisions
2. **Debugging**: Identify failure modes and biases
3. **Safety**: Critical for Human-Computer Interaction
4. **Compliance**: Meet regulatory requirements
5. **Research**: Understand what models learn

### Interpretability Techniques Used

#### 1. **Chinese Whispers Clustering**
- Discovers natural groupings in embedding space
- Shows which gestures are considered similar
- Reveals semantic structure learned by model

#### 2. **Grad-CAM**
- Highlights important image regions for ConvNeXt
- Shows where the model "looks"
- Helps verify model focus (hands, not background)

#### 3. **Attention Visualization**
- Reveals ViT attention patterns
- Shows which image patches interact
- Explains global reasoning

#### 4. **Embedding Analysis**
- t-SNE visualization of learned representations
- Cluster quality metrics
- Semantic distance analysis

### Example Insights

From Chinese Whispers clustering:
- Gestures with similar hand shapes cluster together
- Model learns rotation and scale invariance
- Occasional confusion between similar letters (M/N, I/J)

From Grad-CAM:
- Model focuses primarily on hands (good!)
- Background usually ignored (good!)
- Attention to finger positions for disambiguation

---

## 🔮 Future Work

### Planned Enhancements

1. **Real-time Processing**
   - [ ] Optimize for edge deployment
   - [ ] Reduce model size (quantization, pruning)
   - [ ] Webcam real-time demo

2. **Extended Modalities**
   - [ ] Add audio/speech input
   - [ ] Temporal modeling for gesture sequences
   - [ ] Multi-modal fusion strategies

3. **Improved Interpretability**
   - [ ] SHAP value computation
   - [ ] Counterfactual explanations
   - [ ] Interactive visualization dashboard

4. **Advanced Features**
   - [ ] Few-shot learning for new gestures
   - [ ] Cross-lingual gesture recognition
   - [ ] Cultural variation analysis

5. **Research Directions**
   - [ ] Novel fusion architectures
   - [ ] Better clustering algorithms
   - [ ] Evaluation metrics for interpretability

---

## 📚 References

### Papers

1. **ConvNeXt**: Liu et al., "A ConvNet for the 2020s" (CVPR 2022)
2. **Vision Transformer**: Dosovitskiy et al., "An Image is Worth 16x16 Words" (ICLR 2021)
3. **Chinese Whispers**: Biemann, "Chinese Whispers Clustering" (HLT-NAACL 2006)
4. **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations" (ICCV 2017)
5. **Grad-CAM++**: Chattopadhay et al., "Grad-CAM++" (WACV 2018)
6. **Attention Rollout**: Abnar & Zuidema, "Quantifying Attention Flow" (ACL 2020)

### Libraries

- **PyTorch**: Deep learning framework
- **timm**: PyTorch Image Models
- **scikit-learn**: Machine learning utilities
- **NetworkX**: Graph algorithms
- **Matplotlib/Seaborn**: Visualization

---

## 👥 Contributors

- **Your Name** - BTP Project Implementation

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- ASL Alphabet Dataset creators
- PyTorch and timm library maintainers
- Open-source AI research community
- Academic advisors and mentors

---

## 📧 Contact

For questions or feedback:
- Email: your.email@example.com
- GitHub Issues: [Open an issue](<your-repo-url>/issues)

---

## ⭐ Star History

If you find this project helpful, please consider giving it a star! ⭐

---

**Last Updated**: November 2025
