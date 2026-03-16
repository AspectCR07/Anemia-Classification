# Prepare Dataset Script – Required Changes

## Project

Anemia Detection using Palpebral Conjunctiva Images

## File Affected

`prepare_dataset.py`

## Reason for Changes

The dataset downloaded from Kaggle (`eyes-defy-anemia`) uses **dynamic filenames** rather than the static filenames expected by the script.

Current script expects:

* `image.jpg`
* `image.png`
* `img.jpg`
* `palpebral.png`
* `mask.png`

However the dataset structure actually looks like:

```
dataset anemia/
   India/
      1/
         20200118_164733.jpg
         20200118_164733_fornix.png
         20200118_164733_fornix2.png
         20200118_164733_palpebral.png
```

Because of this mismatch the script **fails to detect images and masks**, resulting in:

```
{'total_files': 0,
 'clean_rois': 0,
 'augmented_rois': 0,
 'anemic_count': 0,
 'non_anemic_count': 0,
 'anemic_ratio': 0}
```

---

# Change 1 – Replace Static Filename Detection

## Current Code (Incorrect)

```
img_variants = ["image.jpg", "image.png", "img.jpg"]
mask_variants = ["palpebral.png", "palpebral.jpg", "mask.png"]

img_path = None
for v in img_variants:
    if os.path.exists(os.path.join(folder_path, v)):
        img_path = os.path.join(folder_path, v)
        break

mask_path = None
for v in mask_variants:
    if os.path.exists(os.path.join(folder_path, v)):
        mask_path = os.path.join(folder_path, v)
        break
```

### Problem

The dataset images are named like:

```
20200118_164733.jpg
20200118_164733_palpebral.png
```

Therefore the script **never finds a match**.

---

# Change 2 – Implement Automatic File Detection

## Replace the above code with:

```python
img_path = None
mask_path = None

for f in os.listdir(folder_path):

    f_lower = f.lower()

    # Detect original eye image
    if f_lower.endswith(".jpg"):
        img_path = os.path.join(folder_path, f)

    # Detect palpebral conjunctiva mask
    if "palpebral" in f_lower and f_lower.endswith(".png"):
        mask_path = os.path.join(folder_path, f)
```

### Explanation

This change allows the script to:

* Detect **any JPG image** as the eye image
* Detect **palpebral mask automatically**
* Ignore **fornix masks**, which are not needed for anemia detection.

---

# Change 3 – Add Debug Logging (Recommended)

Add the following lines before skipping a folder:

```python
if not img_path or not mask_path:
    print("Missing files in:", folder_path)
    print("Files found:", os.listdir(folder_path))
    continue
```

### Benefit

This helps verify that:

* Images are being detected correctly
* Masks are correctly selected
* Dataset structure issues can be diagnosed quickly

---

# Change 4 – Verify Dataset Path (Optional Safety Check)

Sometimes Kaggle downloads the dataset inside:

```
versions/1/dataset anemia/
```

Ensure the script detects the correct folder by verifying:

```
dataset anemia/India
```

If needed add:

```python
if not os.path.exists(india_dir):
    raise FileNotFoundError("India folder not found in dataset.")
```

---

# Expected Behavior After Fix

Running the script:

```
python prepare_dataset.py
```

Should now produce:

```
Processing Patients: 100%|95/95
Processing complete.
```

Example dataset statistics:

```
{
 "total_files": 95,
 "clean_rois": 95,
 "augmented_rois": 665,
 "anemic_count": ~40,
 "non_anemic_count": ~55,
 "anemic_ratio": ~0.42
}
```

---

# Output Dataset Structure

```
dataset/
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

# Summary of Modifications

| Change | Description                                  |
| ------ | -------------------------------------------- |
| 1      | Removed static filename assumptions          |
| 2      | Added automatic detection for image and mask |
| 3      | Added debugging logs for skipped folders     |
| 4      | Added optional dataset path validation       |

---

# Result

The script will now correctly:

* Detect dataset images
* Extract conjunctiva ROI
* Apply preprocessing
* Generate augmentations
* Create labeled dataset for training

---

# Recommended Next Step

After dataset preparation, verify the ROI extraction visually using:

```
dataset/verification_grid.jpg
```

This ensures masks are correctly aligned and ROI cropping is accurate.
