# 🔬 4th Qube Vision Laboratory — Multi-Domain CNN & Transfer Learning

[![License: CC BY-NC-ND 4.0](https://shields.io)](https://creativecommons.org)
[![TensorFlow](https://shields.io)](https://tensorflow.org)
[![Streamlit](https://shields.io)](https://4th-qube-vision-laboratory-cnn-tl-app-mustafa-can-s-tech.streamlit.app/)
[![Hugging Face Hub](https://shields.io)](https://huggingface.co)

An interactive computer vision laboratory and deep learning benchmark comparing **4 Custom Convolutional Neural Networks (CNN)** built from scratch against **4 Transfer Learning architectures (ResNet50, Xception, VGG16)** across multi-class image classification and image denoising tasks.

---

## 🌐 Live Links & Profiles

- **Live Streamlit Application:** [4th-qube-vision-laboratory-cnn-tl-app-mustafa-can-s-tech.streamlit.app](https://4th-qube-vision-laboratory-cnn-tl-app-mustafa-can-s-tech.streamlit.app/)
- **Hugging Face Model Hub (8 Trained Models):** [mustafa-can-s-tech/4th-qube-vision-laboratory-cnn-tl](https://huggingface.co)
- **Hugging Face Profile:** [huggingface.co/mustafa-can-s-tech](https://huggingface.co/mustafa-can-s-tech)
- **GitHub Profile:** [github.com/mustafa-can-s-tech](https://github.com/mustafa-can-s-tech)

---

## 📊 Datasets & Tasks

All input images are standardized to **`128 × 128 × 3`** RGB tensors and normalized to the `[0, 1]` range prior to training and inference.

| Domain | Dataset | Task | Classes / Structure | Sample Split |
| :--- | :--- | :--- | :--- | :--- |
| 🐟 **Marine Biology** | **NA Fish Dataset** | Multi-Class Classification | 9 fish species (`Trout`: 30, others: 50) | 301 Train / 64 Val / 65 Test |
| 🍎 **Agriculture** | **Fruits & Vegetables** | Multi-Class Classification | 36 fresh produce categories | 3,115 Train / 351 Val / 359 Test |
| 🌾 **Food Science** | **Rice Image Dataset** | Multi-Class Classification | 5 rice varieties (3,000 per class) | 10,500 Train / 2,250 Val / 2,250 Test |
| ✨ **Image Processing** | **Berkeley Images (BSDS500)** | Image Denoising & Compression | Unlabeled natural scenes (`σ = 0.25` Gaussian noise) | 200 Train / 100 Val / 200 Test |

---

## 🏗️ Model Architectures & Performance Benchmark

Every dataset was evaluated using both a custom deep CNN architecture (featuring at least 5 `Conv2D` layers, 3+ `MaxPooling2D` layers, `BatchNormalization`, `L2` regularization, and `Dropout`) and a pre-trained ImageNet backbone.

| Dataset | Model Type | Backbone / Architecture | Test Metric 1 | Test Metric 2 | Model File |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NA Fish** | Custom CNN | 6-Conv2D + L2 & Dropout | Accuracy: `18.46%` | F1-Score: `0.1121` | `fish_cnn.keras` |
| **NA Fish** | Transfer Learning | **ResNet50** (Frozen Base) | Accuracy: `96.92%` | F1-Score: `0.9690` | `fish_tl.keras` |
| **Fruits & Vegetables** | Custom CNN | 6-Conv2D + L2 & Dropout | Accuracy: `58.22%` | F1-Score: `0.5689` | `fruit_veg_cnn.keras` |
| **Fruits & Vegetables** | Transfer Learning | **Xception** (Frozen Base) | Accuracy: `89.69%` | F1-Score: `0.8996` | `fruit_veg_tl.keras` |
| **Rice Image** | Custom CNN | 6-Conv2D + L2 & Dropout | Accuracy: `60.27%` | F1-Score: `0.5728` | `rice_cnn.keras` |
| **Rice Image** | Transfer Learning | **VGG16** (Frozen Base) | Accuracy: `98.89%` | F1-Score: `0.9889` | `rice_tl.keras` |
| **Berkeley Images** | Custom CNN | Denoising Conv AutoEncoder | MSE: `0.0462` | MAE: `0.1510` | `berkeley_cnn.keras` |
| **Berkeley Images** | Transfer Learning | **VGG16** Encoder-Decoder | MSE: `0.0552` | MAE: `0.1642` | `berkeley_tl.keras` |

---

## ✨ Key Features of the Web Application (`main_app.py`)

- **Unified 4-Domain Workspace:** Switch seamlessly between **NA Fish**, **Fruits & Vegetables**, **Rice Varieties**, and **Image Denoising**.
- **Side-by-Side Architecture Comparison:** Run **Custom CNN** and **Transfer Learning** models simultaneously on the same uploaded image and compare confidence scores and median inference times (`ms` / `sn`).
- **Interactive Before/After Denoising Slider:** Dynamically adjust Gaussian noise levels (`0.05` – `0.50`) and inspect denoised reconstructions via an interactive comparison slider.
- **Automatic Cloud Model Fetching:** Downloads pre-trained `.keras` weights on demand from Hugging Face Hub (`hf_hub_download`) with local caching.

---

## 📂 Repository Structure

```text
├── .streamlit/
│   └── config.toml              # Dark laboratory UI theme configuration
├── berkeley_cnn/                # Standalone Streamlit app for Berkeley Custom AutoEncoder
├── berkeley_tl/                 # Standalone Streamlit app for Berkeley VGG16 AutoEncoder
├── fish_cnn/                    # Standalone Streamlit app for NA Fish Custom CNN
├── fish_tl/                     # Standalone Streamlit app for NA Fish ResNet50
├── fruit_veg_cnn/               # Standalone Streamlit app for Fruits & Veg Custom CNN
├── fruit_veg_tl/                # Standalone Streamlit app for Fruits & Veg Xception
├── rice_cnn/                    # Standalone Streamlit app for Rice Custom CNN
├── rice_tl/                     # Standalone Streamlit app for Rice VGG16
├── .gitignore                   # Excludes large .keras model binaries and cache files
├── CNN_TL.ipynb                 # End-to-end EDA, training, evaluation & comparison notebook
├── LICENSE                      # CC BY-NC-ND 4.0 License
├── README.md                    # Project documentation
├── Teknik Rapor.docx            # Comprehensive Turkish technical report
├── main_app.py                  # Unified multi-domain Streamlit laboratory application
├── requirements.txt             # Python dependencies
└── update_apps.py               # Automation script for generating standalone Streamlit apps
```

---

## 🚀 Local Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd 4th-qube-vision-laboratory-cnn-tl-app
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the unified Streamlit laboratory:**
   ```bash
   streamlit run main_app.py
   ```

---

## 📄 License

Copyright © 2026 **Mustafa Can Seyhan**. All rights reserved.  
This project is licensed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** License. See the [LICENSE](LICENSE) file for details.
