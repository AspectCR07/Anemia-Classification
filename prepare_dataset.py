import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
print("Script started", flush=True)
import kagglehub
try:
    from kagglehub import KaggleDatasetAdapter
except ImportError:
    KaggleDatasetAdapter = None
import json
import random
import csv
from scipy.ndimage import gaussian_filter
import argparse
import sys
from tqdm import tqdm

# Constants from guide.md
RANDOM_SEED = 42
ROI_PADDING = 30
MIN_ROI_SIZE = (20, 20)
TARGET_SIZE = (224, 224)
AUG_COUNT = 7
HGB_THRESHOLD = 12.0 # Anemic if < 12

# Set seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def get_dataset(manual_path=None):
    """Download and load the dataset."""
    if manual_path and os.path.exists(manual_path):
        print(f"Using manual dataset path: {manual_path}", flush=True)
        return manual_path
        
    print("Downloading/Loading dataset from Kaggle...", flush=True)
    try:
        path = kagglehub.dataset_download("harshwardhanfartale/eyes-defy-anemia")
        print(f"Dataset location: {path}", flush=True)
        return path
    except Exception as e:
        print(f"Kaggle download failed: {e}", flush=True)
        # Try finding in cache
        cache_base = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "harshwardhanfartale", "eyes-defy-anemia")
        if os.path.exists(cache_base):
            # Find latest version or version 1
            v_dir = os.path.join(cache_base, "versions")
            if os.path.exists(v_dir):
                versions = os.listdir(v_dir)
                if versions:
                    # Sort version numbers
                    versions.sort(key=lambda x: int(x), reverse=True)
                    path = os.path.join(v_dir, versions[0])
                    print(f"Found cache version: {path}", flush=True)
                    return path
        raise e

def gray_world_normalization(img):
    """Gray World Color Constancy algorithm."""
    # Convert to float for calculation
    img_float = img.astype(float)
    # Calculate mean of each channel
    mean_r = np.mean(img_float[:, :, 2])
    mean_g = np.mean(img_float[:, :, 1])
    mean_b = np.mean(img_float[:, :, 0])
    # Calculate average mean across all channels
    mean_avg = (mean_r + mean_g + mean_b) / 3
    # Scale each channel
    img_float[:, :, 2] *= (mean_avg / mean_r)
    img_float[:, :, 1] *= (mean_avg / mean_g)
    img_float[:, :, 0] *= (mean_avg / mean_b)
    # Clip and return as uint8
    return np.clip(img_float, 0, 255).astype(np.uint8)

def align_mask(image, mask):
    """Find the best orientation for the mask to match the image."""
    # Since we don't know the exact misalignment, we might need a more robust check.
    # The guide says: "choose mask with largest valid area" after testing rotations/flips.
    # However, if the mask is a binary mask of the conjunctiva, it should match the image shape or be resizable.
    # If the shapes don't match, we might need to rotate/flip.
    
    best_mask = mask
    max_area = 0
    
    # Try all 8 possible orientations (4 rotations * 2 flips)
    orientations = []
    for rot in [0, 90, 180, 270]:
        for flip in [None, 'H', 'V']:
            curr_mask = mask.copy()
            if rot == 90: curr_mask = cv2.rotate(curr_mask, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 180: curr_mask = cv2.rotate(curr_mask, cv2.ROTATE_180)
            elif rot == 270: curr_mask = cv2.rotate(curr_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            if flip == 'H': curr_mask = cv2.flip(curr_mask, 1)
            elif flip == 'V': curr_mask = cv2.flip(curr_mask, 0)
            
            # Check if dimensions match image
            if curr_mask.shape[:2] == image.shape[:2]:
                area = np.sum(curr_mask > 0)
                if area > max_area:
                    max_area = area
                    best_mask = curr_mask
                    
    return best_mask

def apply_roi_processing(image, mask):
    """Extract ROI and process according to guide."""
    print(f"DEBUG: image shape: {image.shape}, mask shape: {mask.shape}", flush=True)
    # Ensure mask and image have same resolution
    if image.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Mask alignment
    mask = align_mask(image, mask)
    print(f"DEBUG: after alignment mask shape: {mask.shape}", flush=True)
    
    # Mask area validation
    total_area = image.shape[0] * image.shape[1]
    mask_area = np.sum(mask > 0)
    if mask_area < total_area * 0.001:
        return None # Rejected
        
    # Bounding box
    coords = np.argwhere(mask > 0)
    if len(coords) == 0: return None
    
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    # Padding
    y_min = max(0, y_min - ROI_PADDING)
    x_min = max(0, x_min - ROI_PADDING)
    y_max = min(image.shape[0], y_max + ROI_PADDING)
    x_max = min(image.shape[1], x_max + ROI_PADDING)
    
    # Size filter
    if (y_max - y_min) < MIN_ROI_SIZE[0] or (x_max - x_min) < MIN_ROI_SIZE[1]:
        return None
        
    # Crop
    roi_img = image[y_min:y_max, x_min:x_max]
    roi_mask = mask[y_min:y_max, x_min:x_max]
    
    # Robust shape matching check
    if roi_img.shape[:2] != roi_mask.shape[:2]:
        print(f"DEBUG: ROI Mismatch! roi_img: {roi_img.shape}, roi_mask: {roi_mask.shape}", flush=True)
        roi_mask = cv2.resize(roi_mask, (roi_img.shape[1], roi_img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Mask application: set background to mean
    roi_img_copy = roi_img.copy()
    mask_bool = (roi_mask > 0)
    if np.any(~mask_bool):
        # Calculate mean of masked area
        if np.any(mask_bool):
            # Ensure 2D mask matches 3D roi_img
            if len(mask_bool.shape) == 2:
                mean_val = roi_img[mask_bool].mean()
            else:
                mean_val = roi_img.mean() # Fallback
        else:
            mean_val = 0
        roi_img_copy[~mask_bool] = mean_val
        
    # Color Normalization
    roi_img_norm = gray_world_normalization(roi_img_copy)
    
    # Resize
    pil_img = Image.fromarray(cv2.cvtColor(roi_img_norm, cv2.COLOR_BGR2RGB))
    pil_img = pil_img.resize(TARGET_SIZE, Image.LANCZOS)
    
    return np.array(pil_img)

# --- Augmentations ---

def add_gaussian_noise(image):
    noise = np.random.normal(0, 0.05 * 255, image.shape)
    noisy_image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)
    return noisy_image

def apply_motion_blur(image):
    ksize = random.choice([5, 7, 9])
    direction = random.choice(['H', 'V'])
    kernel = np.zeros((ksize, ksize))
    if direction == 'H':
        kernel[int((ksize-1)/2), :] = np.ones(ksize)
    else:
        kernel[:, int((ksize-1)/2)] = np.ones(ksize)
    kernel /= ksize
    return cv2.filter2D(image, -1, kernel)

def adjust_brightness_contrast(image):
    pil_img = Image.fromarray(image)
    # Brightness
    factor_b = random.uniform(0.6, 1.4)
    pil_img = ImageEnhance.Brightness(pil_img).enhance(factor_b)
    # Contrast
    factor_c = random.uniform(0.7, 1.3)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(factor_c)
    return np.array(pil_img)

def apply_jpeg_compression(image):
    quality = random.randint(15, 35)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)

def apply_color_jitter(image):
    pil_img = Image.fromarray(image)
    # Saturation
    factor_s = random.uniform(0.6, 1.4)
    pil_img = ImageEnhance.Color(pil_img).enhance(factor_s)
    
    # RGB scaling (simulating sensor differences)
    img_arr = np.array(pil_img).astype(float)
    scales = np.random.uniform(0.9, 1.1, size=3)
    for i in range(3):
        img_arr[:, :, i] *= scales[i]
    return np.clip(img_arr, 0, 255).astype(np.uint8)

def apply_illumination_gradient(image):
    rows, cols, _ = image.shape
    # Create simple linear gradient
    gradient = np.linspace(random.uniform(0.7, 1.0), random.uniform(1.0, 1.3), cols)
    gradient = np.tile(gradient, (rows, 1))
    gradient = np.stack([gradient]*3, axis=-1)
    
    grad_img = image.astype(float) * gradient
    return np.clip(grad_img, 0, 255).astype(np.uint8)

def apply_framing_shift(image):
    shift_x = random.randint(-12, 12)
    shift_y = random.randint(-12, 12)
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    # Use border reflex or fill with mean? Guide doesn't specify shift fill, 
    # but ROI background is mean, so maybe mean is better.
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)

def get_augmentations(image):
    augs = {
        "gaussian_noise": add_gaussian_noise(image),
        "motion_blur": apply_motion_blur(image),
        "brightness_contrast": adjust_brightness_contrast(image),
        "jpeg_compression": apply_jpeg_compression(image),
        "color_jitter": apply_color_jitter(image),
        "illum_gradient": apply_illumination_gradient(image),
        "framing_shift": apply_framing_shift(image)
    }
    return augs

# --- Main Logic ---

def process_dataset(raw_dir, output_dir, verify_only=False):
    processed_dir = os.path.join(output_dir, "processed")
    augmented_dir = os.path.join(output_dir, "augmented")
    
    # Search for India folder recursively
    india_dir = None
    for root, dirs, files in os.walk(raw_dir):
        if "India" in dirs:
            test_dir = os.path.join(root, "India")
            if os.path.exists(os.path.join(test_dir, "India.xlsx")):
                india_dir = test_dir
                print(f"Found India directory at: {india_dir}", flush=True)
                break
                
    if not india_dir:
        print(f"Error: India directory with India.xlsx not found in {raw_dir}", flush=True)
        return

    # Labels from India.xlsx
    excel_path = os.path.join(india_dir, "India.xlsx")
    df_labels = pd.read_excel(excel_path)
    
    # Identifiy PID and HGB columns
    pid_col = df_labels.columns[0]
    hgb_col = None
    for col in df_labels.columns:
        if 'hb' in col.lower() or 'hgb' in col.lower():
            hgb_col = col
            break
    
    if hgb_col is None:
        print("Error: Could not find HGB column in India.xlsx", flush=True)
        return
        
    stats = {
        "total_files": 0,
        "clean_rois": 0,
        "augmented_rois": 0,
        "anemic_count": 0,
        "non_anemic_count": 0
    }
    
    metadata = []
    
    # Iterate through patients
    # In some datasets, subfolders relate to patient numbers directly
    patient_folders = [f for f in os.listdir(india_dir) if os.path.isdir(os.path.join(india_dir, f))]
    
    for pid_folder in tqdm(patient_folders, desc="Processing Patients", ascii=True):
        pid = pid_folder
        folder_path = os.path.join(india_dir, pid_folder)
        
        # Detect files automatically
        img_path = None
        mask_path = None
        
        for f in os.listdir(folder_path):
            f_lower = f.lower()
            # Detect original eye image
            if f_lower.endswith(".jpg"):
                img_path = os.path.join(folder_path, f)
            # Detect palpebral conjunctiva mask
            if f_lower.endswith("_palpebral.png") and "forniceal" not in f_lower:
                mask_path = os.path.join(folder_path, f)
        
        if not img_path or not mask_path:
            print(f"Missing files in: {folder_path}", flush=True)
            print(f"Files found: {os.listdir(folder_path)}", flush=True)
            continue
            
        # Get HGB value
        try:
            patient_row = df_labels[df_labels[pid_col].astype(str) == str(pid)]
            if patient_row.empty: continue
            hgb = patient_row.iloc[0][hgb_col]
            label = "anemic" if hgb < HGB_THRESHOLD else "non_anemic"
        except Exception as e:
            # print(f"Error reading label for PID {pid}: {e}", flush=True)
            continue
            
        stats["total_files"] += 1
        
        if verify_only: continue
        
        # Load images
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)
        
        # Process ROI
        processed_roi = apply_roi_processing(img, mask)
        if processed_roi is None:
            continue
            
        # Save Clean ROI
        stats["clean_rois"] += 1
        class_dir = os.path.join(processed_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        filename = f"P{pid}_clean.jpg"
        save_path = os.path.join(class_dir, filename)
        Image.fromarray(processed_roi).save(save_path)
        
        metadata.append({
            "filename": filename,
            "patient_id": pid,
            "label": label,
            "hgb": hgb,
            "is_augmented": False,
            "aug_type": "None"
        })
        
        # Update class distribution stats (only for clean for now)
        if label == "anemic": stats["anemic_count"] += 1
        else: stats["non_anemic_count"] += 1
        
        # Augmentations
        augs = get_augmentations(processed_roi)
        aug_class_dir = os.path.join(augmented_dir, label)
        os.makedirs(aug_class_dir, exist_ok=True)
        
        grid_samples = [processed_roi] # For validation grid later
        
        for aug_name, aug_img in augs.items():
            stats["augmented_rois"] += 1
            aug_filename = f"P{pid}_{aug_name}.jpg"
            aug_save_path = os.path.join(aug_class_dir, aug_filename)
            Image.fromarray(aug_img).save(aug_save_path)
            
            metadata.append({
                "filename": aug_filename,
                "patient_id": pid,
                "label": label,
                "hgb": hgb,
                "is_augmented": True,
                "aug_type": aug_name
            })
            grid_samples.append(aug_img)
            
        # OPTIONAL: Save one verification grid per run/patient for visual check
        if stats["clean_rois"] == 1:
            save_verification_grid(grid_samples, output_dir)

    # Save metadata.csv
    pd.DataFrame(metadata).to_csv(os.path.join(output_dir, "metadata.csv"), index=False)
    
    # Save health report
    stats["anemic_ratio"] = stats["anemic_count"] / (stats["anemic_count"] + stats["non_anemic_count"]) if (stats["anemic_count"] + stats["non_anemic_count"]) > 0 else 0
    with open(os.path.join(output_dir, "dataset_info.json"), 'w') as f:
        json.dump(stats, f, indent=4)
        
    print("Processing complete.", flush=True)
    print(stats, flush=True)

def save_verification_grid(samples, output_dir):
    # samples: 1 clean + 7 augs = 8 images
    # Grid: 2x4
    rows, cols = 2, 4
    w, h = TARGET_SIZE
    grid_img = Image.new('RGB', (cols * w, rows * h))
    for i, img in enumerate(samples[:8]):
        r, c = i // cols, i % cols
        grid_img.paste(Image.fromarray(img), (c * w, r * h))
    grid_img.save(os.path.join(output_dir, "verification_grid.jpg"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--raw-path", type=str, help="Manual path to raw dataset")
    args = parser.parse_args()
    
    raw_path = get_dataset(args.raw_path)
    output_path = "dataset"
    os.makedirs(output_path, exist_ok=True)
    
    process_dataset(raw_path, output_path, verify_only=args.verify_only)
