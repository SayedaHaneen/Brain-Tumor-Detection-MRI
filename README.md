<div align="center">

# 🧠 Brain Tumour Detection from MRI — Multi-Class vs Binary

### Deep Learning Semester Project (BS CS-VII) · Controlled CNN Ablation + Cross-Dataset Evaluation + WebGL2 3D NeuroScan Studio

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![WebGL2](https://img.shields.io/badge/WebGL2-3D%20Brain%20UI-990000?style=for-the-badge&logo=webgl&logoColor=white)](https://get.webgl.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

> **Academic Disclaimer:** This project is strictly for academic research and educational purposes, not for clinical or medical diagnosis.

</div>

---

## 📌 Overview

This repository investigates **Brain Tumour Detection from MRI Scans** by systematically comparing a **4-Class CNN** (`glioma`, `meningioma`, `notumor`, `pituitary`) against a **Direct Binary CNN** (`tumour` vs `notumor`) across **7 controlled single-variable experiments (`Exp 0` – `Exp 6`)**, **zero-shot cross-dataset evaluation**, and **Grad-CAM explainability**.

Alongside the Google Colab training notebook, the project includes **CortexAI / NeuroScan 3D** — an interactive **WebGL2 + FastAPI** web application for 3D brain visualization, live MRI saliency inspection, parameter simulation, and Colab experiment JSON importing.

---

## ✨ Key Highlights

- **7 Controlled Ablation Experiments (`Exp 0` – `Exp 6`)** isolating depth, `BatchNormalization`, `Dropout`, `3×3` vs `5×5` kernels, data augmentation, learning-rate scheduling, and binary vs multi-class supervision.
- **Zero-Shot Cross-Dataset Generalization** from the 4-class Masoud dataset (`7,200` total splits) to the unseen Navoneel dataset (`253` MRIs) by converting 4-class probabilities via `1 - P(notumor)`.
- **Explainable AI (Grad-CAM)** + **10-Case Cross-Dataset Error Analysis** highlighting `glioma ↔ meningioma` confusion and domain-shift failure modes.
- **Interactive 3D NeuroScan Web App (`app/`)** powered by FastAPI + WebGL2 with 4 brain render modes (`Hologram`, `Cortical Solid`, `Neural X-Ray`, `Wireframe`), Axial/Sagittal/Coronal slice planes, and live MRI upload/preset analysis.

---

## 📊 Experiment Results (`Exp 0` – `Exp 6`)

**Main Dataset:** `masoudnickparvar/brain-tumor-mri-dataset` (Train: `4,480` | Val: `1,120` | Test: `1,600` · 4 classes)  
**Cross-Dataset:** `navoneel/brain-mri-images-for-brain-tumor-detection` (`253` images · `yes` / `no`)

| Exp # | Configuration / Single-Variable Change | Params | Epochs | Val Acc | Test Acc | Key Takeaway |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | **Baseline:** 2-block CNN, `3×3` kernel, no BN, no Dropout, no Aug (4-class) | 28,228 | 15 | 77.23% | 68.50% | Shallow 2-block CNN overfits validation and lacks depth for tumour sub-types. |
| **1** | Added `Dropout(0.4)` before final Dense layer | 28,228 | 15 | 76.43% | 66.81% | Strong 40% dropout on a shallow 2-block CNN slightly underfit in 15 epochs. |
| **2** | **3 Conv blocks** (`32→64→128`) + `BatchNormalization` | 111,172 | 15 | **91.07%** | **86.19%** | **Largest jump (+19.38% test acc)** by capturing richer hierarchical MRI textures. |
| **3** | Changed `kernel_size` from `(3, 3)` to `(5, 5)` on 3-block BN CNN | 276,548 | 9 | 65.45% | 62.44% | `5×5` kernels >2.4× parameters and triggered early stopping with worse generalization. |
| **4** | Added light **Data Augmentation** (`Flip`, `Rotation 0.08`, `Zoom 0.08`) | 111,172 | 8 | 78.57% | 67.37% | Harder augmented batches caused `EarlyStopping(patience=4)` to stop too early. |
| **5** | **Direct Binary CNN** (`tumour` vs `notumor`) on 3-block BN architecture | 110,785 | 10 | **95.09%** | **91.44%** | Highest in-domain & cross-dataset accuracy (**50.99%** on Navoneel). |
| **6** | Lower LR (`0.0005`) + `ReduceLROnPlateau` on 4-class augmented CNN | 111,172 | 14 | 83.30% | 70.75% | Recovered +3.38% over Exp 4, though 4-class still showed `notumor` bias under 14 epochs. |

---

## 🔬 Multi-Class vs Binary: Cross-Dataset Comparison

| Model | Dataset | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 4-Class CNN (`1 - P(notumor)`) | Main Test (Masoud) | 83.88% | 100.00% | 78.50% | 87.96% |
| **Binary CNN (Direct Sigmoid)** | **Main Test (Masoud)** | **91.44%** | 97.75% | **90.67%** | **94.08%** |
| 4-Class CNN (`1 - P(notumor)`) | Cross-Dataset (Navoneel 253) | 42.29% | 90.91% | 6.45% | 12.05% |
| **Binary CNN (Direct Sigmoid)** | **Cross-Dataset (Navoneel 253)** | **50.99%** | 77.19% | **28.39%** | **41.51%** |

> **Research Finding:** Direct Binary supervision outperformed the converted 4-Class CNN on both in-domain (`91.44%` vs `83.88%`) and zero-shot cross-dataset evaluation (`50.99%` vs `42.29%`, F1 `41.51%` vs `12.05%`). Both models experienced a ~40% domain-shift drop on Navoneel due to differences in scanner contrast, cropping, and slice orientation.

---

## 🖥️ NeuroScan 3D / CortexAI Web Studio (`app/`)

- **3D Interactive Brain (WebGL2):** Dual cortical hemispheres with procedural gyri/sulci, cerebellum, brainstem, synaptic pulses, 4 render modes (`Hologram`, `Cortical Solid`, `Neural X-Ray`, `Wireframe`), interactive Axial/Sagittal/Coronal MRI slice planes, and live 3D tumour hotspot localization.
- **Live MRI Analyzer:** Test built-in presets (`Glioma`, `Meningioma`, `Pituitary`, `No Tumour`, `Navoneel Domain-Shift`) or upload any `.jpg`/`.png` MRI scan to inspect Grad-CAM saliency and compare 4-Class vs Binary predictions side-by-side.
- **CNN & Viva Live Lab:** Interactive parameter simulator showing live Keras parameter counts and viva explanations as you toggle Conv blocks, kernel size (`3×3` vs `5×5`), Dropout, BatchNorm, or Softmax/Sigmoid output heads.
- **Colab JSON Importer:** Upload `colab_results.json` from the notebook to populate dashboard charts, tables, and confusion matrices with your exact run metrics.

---

## 🚀 Quickstart (Run Locally)

### 1. Clone the Repository
```bash
git clone https://github.com/SayedaHaneen/Brain-Tumor-Detection-MRI.git
cd Brain-Tumor-Detection-MRI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the 3D Web App
```bash
python -m uvicorn app.backend:app --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## 📁 Repository Structure

```text
├── P06_CMSID1_CMSID2_CMSID3.ipynb   # Google Colab Keras notebook (Exp 0–6, Grad-CAM, Cross-Dataset)
├── EXPERIMENT_LOG.md                # 1-page 5-column experiment log & research summary
├── colab_results.json               # Exported metrics & confusion matrices from Colab run
├── requirements.txt                 # Python dependencies for the FastAPI web studio
├── LICENSE                          # MIT License
└── app/
    ├── backend.py                   # FastAPI server & MRI analysis / Grad-CAM endpoints
    └── static/
        ├── index.html               # NeuroScan 3D dashboard layout
        ├── brain3d.js               # Custom WebGL2 3D brain & MRI slice renderer
        ├── app.js                   # Interactive charts, viva lab & MRI analyzer logic
        └── styles.css               # Glassmorphism dark-mode UI styling
```

---

## 👥 Team

| Name | ID |
| :--- | :--- |
| **Sayeda Haneen** | `023-23-0349` |
| **Syed Saqlain Hyder** | `023-23-0348` |
| **Syed Adeeb Ahmed** | `CMSID3` |
| **Munsif Ali** | `CMSID4` |
