# Experiment Log — Project 6: Brain Tumour Detection from MRI (Multi-class vs Binary)

**Group Members:** Sayeda Haneen (`023-23-0349`) | Syed Saqlain Hyder (`023-23-0348`) | Syed Adeeb Ahmed (`CMSID3`) | Munsif Ali (`CMSID4`)  
**Main Dataset:** `masoudnickparvar/brain-tumor-mri-dataset` (Train: `4,480` | Val: `1,120` | Test: `1,600`, 4 classes)  
**Cross-Dataset:** `navoneel/brain-mri-images-for-brain-tumor-detection` (`253` images: `yes` / `no`)

| Exp # | What I changed | What I expect | Actual result | What I learned |
|---|---|---|---|---|
| **0** | **Baseline:** 2-block CNN, 3×3 kernel, no BN, no Dropout, no Augmentation (4-class) | Moderate baseline (~78–85%) with noticeable overfitting gap | `Val: 77.23% \| Test: 68.50%` (`28,228` params, 15 ep, 172.2s) | Shallow 2-block CNN overfits validation and lacks depth to separate tumour sub-types on unseen test scans. |
| **1** | Added `Dropout(0.4)` before final Dense layer | Reduced overfitting gap and higher val/test accuracy than Exp 0 | `Val: 76.43% \| Test: 66.81%` (`28,228` params, 15 ep, 146.8s) | With only 2 Conv blocks and 15 epochs, strong 40% dropout slightly underfit features, lowering test accuracy by 1.69%. |
| **2** | Increased depth to **3 Conv blocks** (32→64→128) + `BatchNormalization` | Significant accuracy jump (~88–93%) from deeper hierarchical MRI features | `Val: 91.07% \| Test: 86.19%` (`111,172` params, 15 ep, 156.3s) | Adding a 3rd Conv block + BatchNorm gave the largest jump (+19.38% test acc over Exp 1) by capturing richer lesion textures. |
| **3** | Changed `kernel_size` from `(3, 3)` to `(5, 5)` on 3-block BN CNN | Slightly higher parameter count and similar or slightly lower fine-edge accuracy | `Val: 65.45% \| Test: 62.44%` (`276,548` params, 9 ep, 101.1s) | `5×5` kernels more than doubled parameters (276k) and triggered early stopping at epoch 9 with worse generalization than `3×3`. |
| **4** | Added light **Data Augmentation** (`Flip`, `Rotation 0.08`, `Zoom 0.08`) on 3-block `(3,3)` CNN | Stronger generalisation and reduced overfitting | `Val: 78.57% \| Test: 67.37%` (`111,172` params, 8 ep, 94.8s) | Augmentation made training harder so `EarlyStopping(patience=4)` stopped too early at epoch 8 before convergence. |
| **5** | **Binary Model:** Exact same 3-block CNN trained directly on `tumour` vs `notumor` | Very high Main Test binary accuracy (>94%) | `Val: 95.09% \| Test: 91.44%` (`110,785` params, 10 ep, 147.7s) · **Cross: `50.99%`** | Binary task is much easier to learn in-domain (91.44%) and achieved higher cross-dataset accuracy (50.99%, F1 41.51%) than the 4-class model. |
| **6** | Lower LR (`0.0005`) + `ReduceLROnPlateau` on 4-class 3-block augmented CNN | Smoother convergence and best 4-class test accuracy | `Val: 83.30% \| Test: 70.75%` (`111,172` params, 14 ep, 160.6s) · **Cross: `42.29%`** | Lower LR helped augmented 4-class recover (+3.38% over Exp 4), though 14 epochs still underfit compared to non-augmented Exp 2 (86.19%) and became biased toward `notumor`. |

---

### Cross-Dataset & Research Question Summary

| Model | Dataset | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|
| 4-Class CNN (Converted via `1 - P(notumor)`) | Main Test (Masoud) | 83.88% | 100.00% | 78.50% | 87.96% |
| **Binary CNN (Direct Sigmoid)** | **Main Test (Masoud)** | **91.44%** | 97.75% | **90.67%** | **94.08%** |
| 4-Class CNN (Converted via `1 - P(notumor)`) | Cross-Dataset (Navoneel 253) | 42.29% | 90.91% | 6.45% | 12.05% |
| **Binary CNN (Direct Sigmoid)** | **Cross-Dataset (Navoneel 253)** | **50.99%** | 77.19% | **28.39%** | **41.51%** |

**Answer (3–5 sentences):** In our experiments, the **Binary CNN outperformed the 4-Class CNN** on both the Main test set (`91.44%` vs `83.88%` binary accuracy) and the Navoneel cross-dataset (`50.99%` vs `42.29%`, F1 `41.51%` vs `12.05%`). Because separating 4 detailed tumour classes with data augmentation in 14 epochs was harder, the 4-class model defaulted to predicting `notumor` on uncertain scans (causing 108 glioma and 160 meningioma false negatives on Main Test, and only `6.45%` recall on Navoneel). However, both models suffered a large accuracy drop (~40%) on Navoneel due to domain shift in scanner contrast, cropping, and slice angles. Overall, direct binary supervision gave better recall and cross-dataset generalisation under limited training epochs, while multi-class training needs longer convergence or stronger capacity to avoid `notumor` bias.
