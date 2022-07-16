# Vision Without Glasses

**Investigating CNN Robustness to Image Blur for Binary Classification**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?logo=keras&logoColor=white)](https://keras.io)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org)
[![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com)

---

## Overview

This project asks whether convolutional networks can still classify images once visual clarity is lost -- the situation faced by someone who has misplaced their glasses, or by a camera that cannot hold focus. If a model trained on blurred images generalises to clean ones (or the reverse), blur is a nuisance the network can see past rather than a hard limit on what it can learn.

Three pretrained CNN architectures were benchmarked with transfer learning on the Dogs vs. Cats dataset, trained and cross-evaluated across multiple blur conditions (Gaussian and cylindrical/box blur at varying intensities).

## Key Results

| Model | Training Data | Test Data | Accuracy |
|-------|--------------|-----------|----------|
| **DenseNet121** | Normal (clear) | Normal (clear) | **98.5%** |
| InceptionV3 | Cylindrical blur (sigma=2) | Normal (clear) | see paper |
| ResNet50V2 | Cylindrical blur (sigma=4) | Normal (clear) | see paper |

DenseNet121 reaches **98.5% binary accuracy** on the clean test set with a frozen ImageNet backbone and a single trainable dense layer, which sets the ceiling the blur-trained runs are measured against.

> **Reproducibility note:** only `densenet121.ipynb` ships with its cell outputs intact, so 98.5% is the one figure readable directly from this repo. The InceptionV3 and ResNet50V2 notebooks were re-run in Colab sessions whose outputs were not saved; their per-condition results are tabulated in the accompanying paper. Re-running each notebook end to end regenerates them.

## Architecture

```
                    ┌─────────────────────────────┐
                    │       Input Image            │
                    │       (224 x 224 x 3)        │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   Blur Preprocessing         │
                    │   (Gaussian / Cylindrical)   │
                    │   Multiple sigma levels      │
                    └──────────────┬──────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                     │
    ┌─────────▼────────┐ ┌────────▼─────────┐ ┌────────▼────────┐
    │   InceptionV3    │ │   DenseNet121    │ │   ResNet50V2    │
    │   (ImageNet)     │ │   (ImageNet)     │ │   (ImageNet)    │
    │   Frozen weights │ │   Frozen weights │ │   Frozen weights│
    └─────────┬────────┘ └────────┬─────────┘ └────────┬────────┘
              │                    │                     │
              └────────────────────┼────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   Global Average Pooling     │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   Dense(1) + Sigmoid         │
                    │   Binary: Cat (0) / Dog (1)  │
                    └─────────────────────────────┘
```

## Methodology

### Dataset
- **Source:** Dogs vs. Cats (5,000 images per class)
- **Split:** 2,500 train / 2,500 test per class
- **Preprocessing:** Resized to 224x224, model-specific normalization applied

### Blur Generation
Two blur types were applied at multiple intensity levels to create degraded versions of the dataset:

| Blur Type | Kernel Formula | Sigma Values |
|-----------|---------------|--------------|
| **Gaussian** | `(sigma*6+1, sigma*6+1)` | 5, 7, 8, 10 |
| **Cylindrical (Box)** | `(sigma*4+1, sigma*4+1)` | 1, 2, 3, 4 |

### Transfer Learning Strategy
All models use **feature extraction** transfer learning:
1. Load pretrained ImageNet weights (frozen base)
2. Append Global Average Pooling + Dense(1) with sigmoid activation
3. Train only the classification head (~1,025 trainable parameters)
4. Optimizer: Adam | Loss: Binary Cross-Entropy

## Project Structure

```
Vision-without-glasses/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── blurdataset.ipynb                  # Blur preprocessing pipeline
├── Inception_v3.ipynb                 # InceptionV3 training & evaluation
├── densenet121.ipynb                  # DenseNet121 training & evaluation
├── resnet.ipynb                       # ResNet50V2 training & evaluation
└── Vision with Lost Glasses [...].pdf # Academic research paper
```

## Notebooks

| Notebook | Description |
|----------|-------------|
| [`blurdataset.ipynb`](blurdataset.ipynb) | Image blur pipeline -- generates Gaussian and cylindrical blur variants of the dataset at multiple sigma levels using OpenCV |
| [`Inception_v3.ipynb`](Inception_v3.ipynb) | Transfer learning with InceptionV3 -- trains on blurred data and evaluates on clean test images |
| [`densenet121.ipynb`](densenet121.ipynb) | Transfer learning with DenseNet121 -- achieves 98.5% accuracy on the standard classification task |
| [`resnet.ipynb`](resnet.ipynb) | Transfer learning with ResNet50V2 -- trained on heavily blurred images (cylindrical sigma=4) |

## Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Notebooks
1. Open any notebook in [Google Colab](https://colab.research.google.com) or Jupyter
2. Run `blurdataset.ipynb` first to generate the blurred dataset variants
3. Run any model notebook to train and evaluate

> **Note:** The original experiments used Google Colab with GPU runtime and data stored on Google Drive. Paths in the notebooks reference the original Drive structure.

## Skills & Technologies

- **Deep Learning:** Transfer learning, CNN architecture comparison, feature extraction
- **Frameworks:** TensorFlow 2.x, Keras, PyTorch (data utilities)
- **Computer Vision:** OpenCV image processing, blur kernel design, image degradation analysis
- **Models:** InceptionV3, DenseNet121, ResNet50V2 (all pretrained on ImageNet)
- **Data Engineering:** Custom dataset generation pipeline, multi-variant blur preprocessing
- **Research:** Academic paper writing, experimental design, quantitative evaluation
- **Tools:** Google Colab (GPU), NumPy, Pandas, Matplotlib

## Academic Paper

The full research findings are documented in the accompanying academic paper:
**"Vision with Lost Glasses"** (Spring 2022)

The paper covers the complete experimental methodology, quantitative results across all blur conditions, analysis of model degradation patterns, and conclusions about CNN robustness to image quality loss.

## License

MIT -- see [LICENSE](LICENSE). Developed as an undergraduate research project; feel free to reference it for educational purposes.
