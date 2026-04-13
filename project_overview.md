# Anemia Detection via Palpebral Conjunctiva Imaging

## Overview
This project provides a complete, end-to-end machine learning pipeline for **non-invasive anemia screening**. By analyzing smartphone images of the palpebral conjunctiva (the inner lining of the lower eyelid), the system predicts whether a patient is anemic (Hemoglobin < 12.0 g/dL) or non-anemic.

The project explores three distinct modeling approaches to find the most robust and clinically relevant prediction method:
1. **Color-Based ML Model (Primary):** Extracts handcrafted statistical color features (e.g., RGB, HSV, LAB means, standard deviations, and ratios) from the masked conjunctiva regions and feeds them into an XGBoost classifier. This is the most stable and interpretable approach because it directly measures clinical pallor.
2. **Deep Learning (CNN) Model:** Trains a ConvNeXt-Tiny neural network on the cropped eye images to automatically learn visual features. 
3. **Hybrid Model:** Combines the high-dimensional embeddings extracted from the CNN with the handcrafted color features, using aggressive reweighting to ensure the clinical color signal remains dominant.

---

## Script Breakdown

The pipeline consists of modular scripts designed to run sequentially. You can run the entire pipeline at once using `main.py`.

### 1. `main.py`
**Purpose:** The central orchestrator for the entire project.
- **Details:** Runs all scripts in the mathematically correct sequence (Dataset Prep -> Split -> Feature Extraction -> Color ML -> Hybrid -> CNN Models). It handles error catching and allows skipping specific steps (e.g., skip dataset downloading or skip slow cross-validation).

### 2. `prepare_dataset.py`
**Purpose:** Downloads and prepares the raw images.
- **Details:** Automatically pulls the "Eyes-Defy-Anemia" dataset from Kaggle. It reads the raw images and the corresponding medical masks (palpebral and forniceal regions). It extracts the Region of Interest (ROI) by blacking out the background, resizes the images, and organizes them cleanly into a `dataset/processed` folder separated by class labels (`anemic` vs `non_anemic`). It also generates a `metadata.csv` file mapping patients to their actual Hemoglobin (HgB) levels.

### 3. `dataset_split.py`
**Purpose:** Safely splits the data for training and evaluation.
- **Details:** Splits the processed data into `Train` (70%), `Validation` (15%), and `Test` (15%) sets. **Crucially**, it enforces patient-level separation—meaning a single patient's images will never be split across train and test sets, strictly preventing data leakage. It sets up the final `dataset_final/` directory structure.

### 4. `extract_color_features.py`
**Purpose:** Generates the tabular dataset for the Color-ML approach.
- **Details:** Iterates through the raw image masks to extract exactly 60 statistical color features (Means, Standard Deviations, R/G and R/B ratios) strictly from the inner eyelid. It uses an `EPS` buffer to prevent mathematical instability (division by zero) and exports the data to `color_features_v2.csv`.

### 5. `train_color_ml.py`
**Purpose:** Trains the primary XGBoost classification model.
- **Details:** Loads the `color_features_v2.csv` dataset. It applies 5-Fold Stratified Cross-Validation, evaluating performance over multiple folds. It utilizes Youden's J Statistic to dynamically calculate the safest, optimal classification threshold (balancing False Positives and False Negatives). Finally, it trains the model on the full dataset, saves it (`best_color_xgboost.pkl`), and generates interpretable visualizations like feature importance plots and confusion matrices.

### 6. `hybrid_model_training.py`
**Purpose:** Trains a model combining CNN embeddings and Color features.
- **Details:** Loads the trained ConvNeXt-Tiny model to act purely as a feature extractor, generating a 768-dimensional numerical representation of each image. It aggressively reweights the arrays (shrinking CNN features to `0.1x` scale and amplifying Color features to `2.5x` scale) before passing the concatenated data into an XGBoost classifier. This forces the model to prioritize actual clinical color while using deep abstract patterns as secondary context.

### 7. `train_convnext.py`
**Purpose:** Trains the standalone Deep Learning image classifier.
- **Details:** Uses a transfer-learning approach with a `ConvNeXt-Tiny` architecture. It employs a two-stage training process: Stage 1 freezes the core network and only trains the final layer, while Stage 2 selectively unfreezes the top layers to fine-tune the feature extraction. It uses PyTorch data loaders with heavy data augmentation to artificially expand the small dataset.

### 8. `evaluate_model.py`
**Purpose:** Evaluates the Deep Learning CNN on the unseen test set.
- **Details:** Loads the saved `best_model.pth` weights. It runs Test Time Augmentation (TTA), where it predicts multiple augmented versions of a single test image and averages the probabilities for higher confidence. It dynamically loads the optimized threshold mathematically calculated by the Color ML script to make its final `Anemic` vs `Non-Anemic` classification.

### 9. `gradcam_visualization.py`
**Purpose:** Provides explainability for the "Black Box" deep learning model.
- **Details:** Utilizes Gradient-weighted Class Activation Mapping (Grad-CAM) to generate heatmaps overlapping the patient's eye. It visually highlights the exact pixels the CNN is looking at when making its decision, helping clinicians verify whether the AI is correctly tracking pallor in the eyelid or getting distracted by irrelevant background noise.

### 10. `cross_validation_training.py`
**Purpose:** Deep Learning robustness testing (Optional).
- **Details:** Runs a rigorous 5-Fold Cross validation specifically for the ConvNeXt model. Because CNNs are computationally expensive, this script is often skipped during rapid testing (`RUN_CNN_CV = False`), but it exists to rigidly prove the deep learning model's stability across different data slices without relying on a tiny, single 15% test set.

---

## Usage

**To run the entire automated pipeline from start to finish:**
```bash
python main.py
```

**If you have already downloaded the dataset but want to rerun exactly from the Color Extraction phase:**
```bash
python main.py --from-step 3
```

**Output Files:** All metrics, trained weights, and generated charts (ROC Curves, Confusion Matrices, and Feature Importance graphs) will be automatically grouped into organized output directories (`evaluation_results/`, `color_ml_results/`, `hybrid_model_results/`).
