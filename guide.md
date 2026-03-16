# Anemia Detection Project — Complete Data Preparation Specification

*(Palpebral Conjunctiva Imaging Pipeline)*

This document contains **every requirement, design decision, and processing step** required for preparing the dataset used in the **Smartphone-based Anemia Detection system**.

It is intended to serve as the **official reference for the dataset preparation pipeline (`prepare_dataset.py`)**.

The goal is to transform raw clinical eye images and segmentation masks into a **clean, standardized, augmented dataset suitable for deep learning models**.

---

# 1. Project Objective

The data preparation pipeline converts **raw palpebral conjunctiva images** into **model-ready training data**.

The system must:

1. Extract the **palpebral conjunctiva region**.
2. Normalize the image color distribution.
3. Standardize image size.
4. Generate realistic **mobile-camera augmentations**.
5. Track metadata and dataset statistics.
6. Produce a dataset suitable for **deep learning training**.

---

# 2. Dataset Source

Dataset used:

```
EYES-DEFY-ANEMIA
Kaggle Dataset:
harshwardhanfartale/eyes-defy-anemia
```

This dataset contains:

```
patient folders
eye images
segmentation masks
clinical data (Excel file)
```

---

# 3. Raw Dataset Structure

Expected raw dataset structure:

```
dataset_download/

    India/

        India.xlsx

        1/
            image.jpg
            palpebral.png
            palpebral_forniceal.png
            fornical.png

        2/
            image.jpg
            palpebral.png
            ...

        3/
            ...
```

Each patient folder contains:

| File           | Description                 |
| -------------- | --------------------------- |
| Eye image      | Original eye photograph     |
| palpebral mask | segmentation of conjunctiva |
| forniceal mask | optional alternative mask   |

---

# 4. Dataset Preparation Pipeline Overview

The pipeline performs the following stages:

```
1. Dataset acquisition
2. Label extraction
3. ROI extraction
4. Image normalization
5. Quality validation
6. Data augmentation
7. Metadata generation
8. Dataset statistics reporting
9. Quality control visualization
```

---

# 5. Final Dataset Structure

After processing, the dataset will look like:

```
dataset/
 └── India/

     processed/
        anemic/
        non_anemic/

     augmented/
        anemic/
        non_anemic/

     metadata.csv
     dataset_info.json
     verification_grid.jpg
```

---

# 6. Dataset Label Generation

Labels are derived from **hemoglobin levels (Hgb)** stored in `India.xlsx`.

### Label rule

```
if Hgb < 12 g/dL
    → anemic
else
    → non_anemic
```

This follows **WHO anemia classification**.

---

# 7. Metadata Fields

Each processed image must record:

| Field        | Description                |
| ------------ | -------------------------- |
| filename     | output image name          |
| patient_id   | numeric patient identifier |
| label        | anemic / non_anemic        |
| hgb          | hemoglobin value           |
| age          | patient age                |
| sex          | patient gender             |
| is_augmented | True / False               |
| aug_type     | augmentation applied       |

Stored in:

```
metadata.csv
```

---

# 8. Image Preprocessing Pipeline

Raw image → model input transformation.

```
raw eye image
      ↓
mask alignment
      ↓
mask validation
      ↓
bounding box extraction
      ↓
ROI padding
      ↓
mask filtering
      ↓
color normalization
      ↓
resize (224×224)
```

---

# 9. Mask Alignment

Masks may have different orientation than images.

Possible mismatches:

```
90° rotation
180° rotation
horizontal flip
vertical flip
```

The pipeline must automatically detect correct orientation.

Alignment strategy:

```
test all rotations
choose mask with largest valid area
```

---

# 10. Mask Validation

Invalid masks are rejected if:

```
mask_area < 0.1% of image
```

This avoids segmentation errors.

Implementation concept:

```
mask_arr.sum() < image_area * 0.001
```

---

# 11. ROI Extraction

After mask alignment:

```
identify mask coordinates
calculate bounding box
crop region
```

Bounding box computed using:

```
np.argwhere(mask > 0)
```

---

# 12. ROI Padding

Padding adds contextual tissue around conjunctiva.

```
ROI_PADDING = 30 pixels
```

Purpose:

* avoid overly tight crops
* include surrounding sclera
* improve CNN learning

---

# 13. Small ROI Filtering

Reject ROIs smaller than:

```
20 × 20 pixels
```

Reason:

Tiny ROIs are unreliable.

---

# 14. Mask Application

Background pixels outside mask are removed.

Current method:

```
roi_arr[m_arr == 0] = 0
```

Alternative recommended method:

```
roi_arr[m_arr == 0] = roi_arr.mean()
```

This reduces harsh boundaries.

---

# 15. Color Normalization

Use **Gray World Color Constancy**.

Purpose:

Remove lighting variation caused by:

* camera sensors
* white balance
* ambient lighting

Algorithm:

```
mean RGB channel normalization
```

---

# 16. Image Resizing

All images resized to:

```
224 × 224 pixels
```

Reason:

Compatible with standard CNN architectures.

Resampling method:

```
Image.LANCZOS
```

---

# 17. Augmentation Strategy

Augmentations simulate real-world smartphone imaging conditions.

Each clean ROI generates **7 augmented samples**.

---

# 18. Augmentation Types

### Gaussian Noise

Simulates low-light sensor noise.

```
σ = 0.05 × 255
```

---

### Motion Blur

Simulates camera shake.

Random kernel sizes:

```
5
7
9
```

Direction:

```
horizontal
vertical
```

---

### Brightness / Contrast

Simulates variable lighting.

Brightness range:

```
0.6 – 1.4
```

Contrast range:

```
0.7 – 1.3
```

---

### JPEG Compression

Simulates low quality camera output.

```
JPEG quality = 15–35
```

---

### Color Jitter

Simulates sensor differences.

```
color saturation: 0.6–1.4
RGB scaling: 0.9–1.1
```

---

### Illumination Gradient

Simulates uneven lighting across eye.

Gradient intensity:

```
0.7 – 1.3
```

---

### Framing Shift

Simulates small camera misalignment.

```
random shift = ±12 pixels
```

---

# 19. GPU Acceleration

Pipeline supports GPU acceleration using **CuPy**.

Fallback mechanism:

```
try:
    cupy
except:
    numpy
```

Benefits:

* faster augmentations
* faster convolutions

---

# 20. Random Seed Control

Reproducibility is ensured using:

```
RANDOM_SEED = 42
```

Applied to:

```
numpy
cupy
```

---

# 21. Quality Control Grid

Pipeline generates:

```
verification_grid.jpg
```

Structure:

```
Original | Noise | Blur | Light
JPEG     | Color | Grad | Shift
```

Used to visually verify augmentation realism.

---

# 22. Dataset Health Report

Stored in:

```
dataset_info.json
```

Contains:

```
dataset version
ROI configuration
augmentation parameters
GPU usage
dataset statistics
```

Example:

```
total_files
clean_rois
augmented_rois
anemic_count
non_anemic_count
anemic_ratio
```

---

# 23. Dataset Verification Mode

Command:

```
python prepare_dataset.py --verify-only
```

Outputs:

```
dataset health report
augmentation distribution
class balance
```

---

# 24. Dataset Size Expectations

Example with 100 original images:

```
100 clean ROIs
700 augmented ROIs
------------------
800 total images
```

---

# 25. Data Quality Criteria

Each ROI should contain:

```
40–70% conjunctiva tissue
30–60% context
```

Reject ROIs with:

```
< 5% tissue
```

---

# 26. Final Dataset Characteristics

Properties of final dataset:

| Property      | Value                 |
| ------------- | --------------------- |
| Image size    | 224×224               |
| Classes       | 2                     |
| Augmentations | 7                     |
| Normalization | Gray World            |
| Mask type     | Palpebral conjunctiva |

---

# 27. Intended Model Input

Each sample includes:

```
image tensor (224×224×3)
clinical metadata
```

Possible metadata features:

```
age
sex
```

---

# 28. Recommended Training Setup

Suggested architecture:

```
EfficientNet-B0
ConvNeXt-Tiny
```

Training strategy:

```
transfer learning
5-fold cross validation
Grad-CAM explainability
```

---

# 29. Pipeline Execution

Run full pipeline:

```
python prepare_dataset.py
```

Skip download:

```
python prepare_dataset.py --skip-download
```

Verify dataset:

```
python prepare_dataset.py --verify-only
```

---

# 30. Expected Output

After pipeline execution:

```
clean processed ROIs
augmented dataset
dataset manifest
health report
QC visualization
```

Dataset becomes **ready for deep learning training**.

---

# Final Conclusion

The dataset preparation pipeline ensures:

* medically accurate ROI extraction
* robust lighting normalization
* realistic camera augmentations
* reproducible dataset generation
* complete dataset documentation

This preparation stage provides a **high-quality training dataset for AI-based anemia detection using smartphone conjunctiva images**.
