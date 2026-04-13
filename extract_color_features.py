import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import kagglehub

# Constants
HGB_THRESHOLD = 12.0
OUTPUT_CSV = "color_features_v2.csv"

def get_dataset():
    """Locate the downloaded dataset."""
    try:
        path = kagglehub.dataset_download("harshwardhanfartale/eyes-defy-anemia")
        return path
    except Exception as e:
        cache_base = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "harshwardhanfartale", "eyes-defy-anemia")
        v_dir = os.path.join(cache_base, "versions")
        if os.path.exists(v_dir):
            versions = os.listdir(v_dir)
            if versions:
                versions.sort(key=lambda x: int(x), reverse=True)
                return os.path.join(v_dir, versions[0])
        raise Exception("Dataset not found!")

def get_region_colors(img, mask):
    """
    Extract color features (RGB, HSV, Lab) only from the masked region.
    Filters out the background.
    """
    # Align mask size to image just in case
    if img.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return None  # Empty mask
        
    # Get pixels within mask
    img_bgr = img[mask_bool] # Shape (N, 3)
    
    # Need to convert entire image to HSV/Lab first, then extract pixels to avoid errors
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask_bool]
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[mask_bool]
    
    # Calculate means (BGR -> RGB)
    mean_b, mean_g, mean_r = np.mean(img_bgr, axis=0)
    mean_h, mean_s, mean_v = np.mean(img_hsv, axis=0)
    mean_L, mean_a, mean_b_lab = np.mean(img_lab, axis=0)

    # Calculate Standard Deviations
    std_b, std_g, std_r = np.std(img_bgr, axis=0)
    std_h, std_s, std_v = np.std(img_hsv, axis=0)
    std_L, std_a, std_b_lab = np.std(img_lab, axis=0)
    
    features = {
        "mean_R": mean_r, "mean_G": mean_g, "mean_B": mean_b,
        "mean_H": mean_h, "mean_S": mean_s, "mean_V": mean_v,
        "mean_L": mean_L, "mean_a": mean_a, "mean_b": mean_b_lab,
        "std_R": std_r, "std_G": std_g, "std_B": std_b,
        "std_H": std_h, "std_S": std_s, "std_V": std_v,
        "std_L": std_L, "std_a": std_a, "std_b": std_b_lab
    }
    return features

def extract_features():
    raw_path = get_dataset()
    print(f"Dataset path: {raw_path}")
    
    # Find India directory
    india_dir = None
    for root, dirs, files in os.walk(raw_path):
        if "India" in dirs:
            india_dir = os.path.join(root, "India")
            break
            
    if not india_dir:
        print("India folder not found!")
        return
        
    # Read Labels
    excel_path = os.path.join(india_dir, "India.xlsx")
    df_labels = pd.read_excel(excel_path)
    pid_col = df_labels.columns[0]
    hgb_col = [c for c in df_labels.columns if 'hb' in c.lower() or 'hgb' in c.lower()][0]
    
    dataset = []
    patient_folders = [f for f in os.listdir(india_dir) if os.path.isdir(os.path.join(india_dir, f))]
    
    valid_count = 0
    
    for pid in tqdm(patient_folders, desc="Extracting Color Features"):
        folder_path = os.path.join(india_dir, pid)
        
        # Locate required files
        orig_img_path, palp_mask_path, forn_mask_path = None, None, None
        for f in os.listdir(folder_path):
            f_lower = f.lower()
            if f_lower.endswith(".jpg"):
                orig_img_path = os.path.join(folder_path, f)
            elif f_lower.endswith("_palpebral.png") and "forniceal" not in f_lower:
                palp_mask_path = os.path.join(folder_path, f)
            elif f_lower.endswith("_forniceal.png") and "palpebral" not in f_lower:
                forn_mask_path = os.path.join(folder_path, f)
                
        if not orig_img_path or not palp_mask_path or not forn_mask_path:
            continue
            
        try:
            patient_row = df_labels[df_labels[pid_col].astype(str) == str(pid)]
            if patient_row.empty: continue
            hgb = patient_row.iloc[0][hgb_col]
            label = 1 if hgb < HGB_THRESHOLD else 0 # 1=Anemic, 0=Non-anemic
        except:
            continue
            
        # Load images
        img = cv2.imread(orig_img_path)
        palp_mask = cv2.imread(palp_mask_path, 0)
        forn_mask = cv2.imread(forn_mask_path, 0)
        
        if img is None or palp_mask is None or forn_mask is None:
            continue
            
        # Compute Features
        palp_feats = get_region_colors(img, palp_mask)
        forn_feats = get_region_colors(img, forn_mask)
        
        if not palp_feats or not forn_feats:
            continue
            
        # Compile Row
        row = {"patient_id": pid, "label": label, "hgb": hgb}
        
        for ch in palp_feats.keys():
            row[f"palp_{ch}"] = palp_feats[ch]
            row[f"forn_{ch}"] = forn_feats[ch]
            row[f"diff_{ch}"] = palp_feats[ch] - forn_feats[ch]
            
        # Add ratios (avoid division instability)
        EPS = 1e-6
        row["palp_ratio_RG"] = palp_feats["mean_R"] / (palp_feats["mean_G"] + EPS)
        row["palp_ratio_RB"] = palp_feats["mean_R"] / (palp_feats["mean_B"] + EPS)
        row["forn_ratio_RG"] = forn_feats["mean_R"] / (forn_feats["mean_G"] + EPS)
        row["forn_ratio_RB"] = forn_feats["mean_R"] / (forn_feats["mean_B"] + EPS)
        row["diff_ratio_RG"] = row["palp_ratio_RG"] - row["forn_ratio_RG"]
        row["diff_ratio_RB"] = row["palp_ratio_RB"] - row["forn_ratio_RB"]
            
        dataset.append(row)
        valid_count += 1
        
    # Save Dataset
    df = pd.DataFrame(dataset)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nExtracted features for {valid_count} patients.")
    print(f"Saved to {OUTPUT_CSV}")
    
    # Class balance
    anemic = sum(df["label"] == 1)
    non_anemic = sum(df["label"] == 0)
    print(f"Class Distribution: {anemic} Anemic | {non_anemic} Non-anemic")

if __name__ == "__main__":
    extract_features()
