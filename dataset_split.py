import os
import shutil
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from PIL import Image
from tqdm import tqdm

# Import augmentations from prepare_dataset.py
from prepare_dataset import get_augmentations, RANDOM_SEED

def create_directory_structure(base_dir):
    """Creates the train/val/test structure with class subdirectories."""
    splits = ['train', 'val', 'test']
    classes = ['anemic', 'non_anemic']
    
    if os.path.exists(base_dir):
        print(f"Cleaning up existing {base_dir} directory...", flush=True)
        shutil.rmtree(base_dir)
        
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(base_dir, split, cls), exist_ok=True)

def split_dataset(src_dir="dataset/processed", dest_dir="dataset_final", metadata_src="dataset/metadata.csv"):
    """Splits processed images and augments the training set."""
    print("Gathering clean images for splitting...", flush=True)
    
    # Read the original metadata to easily get patient IDs and HgB levels
    if not os.path.exists(metadata_src):
        print(f"Error: Could not find metadata file at {metadata_src}")
        return
        
    df = pd.read_csv(metadata_src)
    # We only care about the clean images
    clean_df = df[df['is_augmented'] == False].copy()
    
    if clean_df.empty:
        print("Error: No clean images found in metadata.")
        return
        
    print(f"Found {len(clean_df)} clean images.")
    
    # Extract unique patients and their labels
    # patient_id is unique and maps to a label
    patients_df = clean_df[['patient_id', 'label', 'hgb']].drop_duplicates()
    
    # Splitting logic:
    # We want 70% Train, 15% Val, 15% Test.
    # We perform a stratified split based on the label, to ensure class balance across splits.
    
    X = patients_df['patient_id'].values
    y = patients_df['label'].values
    
    # First split off the test set (15%)
    # Given the 70/15/15 ratio, 15% is approx 15% of 100%.
    # Then from the remainder (85%), we take another ~17.65% for val (since 15 / 85 ≈ 0.1765)
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED
    )
    
    # We want validation to be 15% of the TOTAL.
    # Currently X_temp is 85% of total.
    # fraction of X_temp to get 15% of total = 15/85
    val_fraction = 0.15 / 0.85
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, stratify=y_temp, random_state=RANDOM_SEED
    )
    
    # Assertions to prevent data leakage
    assert len(set(X_train) & set(X_test)) == 0, "Data leakage between Train and Test!"
    assert len(set(X_train) & set(X_val)) == 0, "Data leakage between Train and Val!"
    
    print(f"Split completed. Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create directory structure
    create_directory_structure(dest_dir)
    
    final_metadata = []
    
    # Function to process an image and potentially augment it
    def process_split(patient_ids, split_name, do_augment=False):
        split_df = clean_df[clean_df['patient_id'].isin(patient_ids)]
        
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Processing {split_name} set", ascii=True):
            pid = row['patient_id']
            label = row['label']
            filename = row['filename']
            hgb = row['hgb']
            
            src_path = os.path.join(src_dir, label, filename)
            if not os.path.exists(src_path):
                print(f"Warning: Clean image not found at {src_path}", flush=True)
                continue
                
            # Copy clean image
            dest_folder = os.path.join(dest_dir, split_name, label)
            dest_path = os.path.join(dest_folder, filename)
            shutil.copy2(src_path, dest_path)
            
            # Record clean image in new metadata
            final_metadata.append({
                "filename": filename,
                "patient_id": pid,
                "label": label,
                "hgb": hgb,
                "split": split_name,
                "is_augmented": False,
                "aug_type": "None"
            })
            
            # Perform augmentations only if required (Train set)
            if do_augment:
                # Load the image using PIL / numpy as in prepare_dataset
                img = np.array(Image.open(src_path))
                
                # Get augmentations
                augs = get_augmentations(img)
                
                for aug_name, aug_img in augs.items():
                    aug_filename = f"P{pid}_{aug_name}.jpg"
                    aug_save_path = os.path.join(dest_folder, aug_filename)
                    Image.fromarray(aug_img).save(aug_save_path)
                    
                    final_metadata.append({
                        "filename": aug_filename,
                        "patient_id": pid,
                        "label": label,
                        "hgb": hgb,
                        "split": split_name,
                        "is_augmented": True,
                        "aug_type": aug_name
                    })

    # Process each split
    process_split(X_train, 'train', do_augment=True)
    process_split(X_val, 'val', do_augment=False)
    process_split(X_test, 'test', do_augment=False)
    
    # Save final metadata
    final_metadata_df = pd.DataFrame(final_metadata)
    metadata_out_path = os.path.join(dest_dir, "metadata_final.csv")
    final_metadata_df.to_csv(metadata_out_path, index=False)
    
    print("\nDataset split complete!")
    print(f"Total final images: {len(final_metadata_df)}")
    print("\nDistribution across splits:")
    print(pd.crosstab(final_metadata_df['split'], final_metadata_df['label']))

if __name__ == "__main__":
    split_dataset()
