"""
This script fine-tunes a Vision Transformer (ViT) on the conjunctiva anemia dataset.
It is intended to be run on a machine with a GPU. 

Instructions:
1. Setup a virtual environment (optional but recommended)
   python -m venv .venv
   source .venv/bin/activate  # On Linux/Mac
   # OR .venv\Scripts\activate # On Windows
2. Install dependencies
   pip install -r train_requirements.txt
3. Run the script
   python train_dl_model.py
4. Move the resulting 'fine_tuned_vit_model' directory into your API directory.
"""

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np

# Path to dataset root
DATASET_ROOT = "dataset anemia"
INDIA_DIR = os.path.join(DATASET_ROOT, "India")
ITALY_DIR = os.path.join(DATASET_ROOT, "Italy")

INDIA_EXCEL = os.path.join(INDIA_DIR, "India.xlsx")
ITALY_EXCEL = os.path.join(ITALY_DIR, "Italy.xlsx")

MODEL_NAME = "google/vit-base-patch16-224"
OUTPUT_DIR = "fine_tuned_vit_model"


class ConjunctivaDataset(Dataset):
    def __init__(self, data_list, processor, is_train=False):
        self.data_list = data_list
        self.processor = processor
        self.is_train = is_train
        
        # Simple data augmentation for the training set
        if self.is_train:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ])
        else:
            self.transform = None

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        # Processor scales and normalizes image for ViT
        inputs = self.processor(images=image, return_tensors="pt")
        
        inputs['labels'] = torch.tensor(label, dtype=torch.long)
        
        # Squeeze the first dimension added by return_tensors="pt"
        return {key: val.squeeze(0) for key, val in inputs.items()}


def get_label_from_hgb(hgb_value):
    """
    Binary Classification: 
    Anemic (1) if Hgb < 11.0 g/dL
    Non-Anemic (0) otherwise
    """
    try:
        val = float(hgb_value)
        if np.isnan(val):
            return None
        return 1 if val < 11.0 else 0
    except:
        return None

def find_segmented_image(folder_path):
    """Finds the segmented conjunctiva image in a patient folder"""
    if not os.path.exists(folder_path):
        return None
    
    files = os.listdir(folder_path)
    
    # Priority sorted list of file endings to pick the best segmentation
    priorities = ["_forniceal_palpebral.png", "_palpebral.png", "_forniceal.png", ".jpg"]
    
    for p in priorities:
        for f in files:
            if f.endswith(p):
                return os.path.join(folder_path, f)
    return None

def load_data_from_excel(excel_path, base_dir):
    data = []
    if not os.path.exists(excel_path):
        print(f"File not found: {excel_path}")
        return data

    df = pd.read_excel(excel_path)
    for index, row in df.iterrows():
        patient_num = str(row['Number'])
        hgb = row['Hgb']
        
        label = get_label_from_hgb(hgb)
        if label is None:
            continue
            
        patient_dir = os.path.join(base_dir, patient_num)
        img_path = find_segmented_image(patient_dir)
        
        if img_path:
            data.append((img_path, label))

    return data


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    print("Loading dataset...")
    india_data = load_data_from_excel(INDIA_EXCEL, INDIA_DIR)
    italy_data = load_data_from_excel(ITALY_EXCEL, ITALY_DIR)

    all_data = india_data + italy_data
    if not all_data:
        print("No valid data found to train on. Check dataset paths and structure.")
        return
        
    print(f"Found {len(all_data)} valid patient images with Hgb labels.")

    # Split dataset into train and validation sets
    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42, stratify=[d[1] for d in all_data])

    print(f"Training pairs: {len(train_data)}, Validation pairs: {len(val_data)}")

    print(f"Loading base processor from {MODEL_NAME}...")
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    
    train_dataset = ConjunctivaDataset(train_data, processor, is_train=True)
    val_dataset = ConjunctivaDataset(val_data, processor, is_train=False)

    print(f"Loading base model from {MODEL_NAME}...")
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2,
        ignore_mismatched_sizes=True,
        id2label={0: "Non-Anemic", 1: "Anemic"},
        label2id={"Non-Anemic": 0, "Anemic": 1}
    )

    training_args = TrainingArguments(
        output_dir="./runs_dl",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=5,
        learning_rate=2e-5,
        logging_dir='./logs',
        remove_unused_columns=False,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("Starting Training...")
    trainer.train()

    print("Evaluating Model...")
    metrics = trainer.evaluate()
    print("Evaluation Metrics:", metrics)

    print(f"Saving final model to {OUTPUT_DIR}...")
    # Safe model and processor
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print("Training Complete! Move the output folder to 'api/fine_tuned_vit' in your app structure.")

if __name__ == "__main__":
    main()
