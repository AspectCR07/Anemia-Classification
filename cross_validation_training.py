import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import json

# --- Configuration ---
RUN_CNN_CV = False   # Disabled per improve.md recommendations
DATA_DIR = "dataset_final"
MODEL_NAME = "convnext_tiny"
NUM_CLASSES = 2
BATCH_SIZE = 16
STAGE1_EPOCHS = 3    # Reduced to save time
STAGE2_EPOCHS = 8    # Reduced to save time
STAGE1_LR = 1e-3
STAGE2_LR = 3e-5
IMAGE_SIZE = 224
DROPOUT_RATE = 0.3
EARLY_STOP_PATIENCE = 5
N_FOLDS = 5
OUTPUT_DIR = "cross_validation_results"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Transforms ---
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Load ALL processed clean images for cross-validation ---
# We use the processed/ folder (clean images only) for fair K-Fold splitting
PROCESSED_DIR = "dataset/processed"
full_dataset = datasets.ImageFolder(PROCESSED_DIR, val_transform)  # Val transform initially
all_labels = [label for _, label in full_dataset.samples]
class_names = full_dataset.classes

print(f"Total clean images: {len(full_dataset)}")
print(f"Classes: {class_names}")


def create_model():
    """Create a fresh model instance."""
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES)
    model.head.drop = nn.Dropout(DROPOUT_RATE)
    return model.to(device)


def train_fold(model, train_loader, val_loader, train_size, val_size, fold_num):
    """Train a single fold with two-stage transfer learning."""

    # Compute class weights for this fold's training data
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.numpy())
    cw = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))

    best_auc = 0.0
    best_wts = copy.deepcopy(model.state_dict())

    # --- Stage 1: Head only ---
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True

    opt1 = optim.AdamW(model.head.parameters(), lr=STAGE1_LR)

    for epoch in range(STAGE1_EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            opt1.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            opt1.step()

    # --- Stage 2: Full fine-tune ---
    for param in model.parameters():
        param.requires_grad = True

    opt2 = optim.AdamW(model.parameters(), lr=STAGE2_LR)
    patience_counter = 0

    for epoch in range(STAGE2_EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            opt2.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            opt2.step()

        # Validate
        model.eval()
        all_preds, all_labels_v, all_probs = [], [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = outputs.argmax(1)
                all_preds.extend(preds.cpu().numpy())
                all_labels_v.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        auc = roc_auc_score(all_labels_v, all_probs) if len(set(all_labels_v)) > 1 else 0.0

        if auc > best_auc:
            best_auc = auc
            best_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                break

    # Final evaluation with best weights
    model.load_state_dict(best_wts)
    model.eval()
    all_preds, all_labels_v, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels_v.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels_v, all_preds)
    prec = precision_score(all_labels_v, all_preds, zero_division=0)
    rec = recall_score(all_labels_v, all_preds, zero_division=0)
    f1 = f1_score(all_labels_v, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels_v, all_probs) if len(set(all_labels_v)) > 1 else 0.0

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}


# --- K-Fold Cross Validation ---
def run_cross_validation():
    if not RUN_CNN_CV:
        print("\nSkipping CNN Cross-Validation (RUN_CNN_CV=False).")
        return
        
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(full_dataset)), all_labels)):
        print(f"\n{'='*50}")
        print(f"  FOLD {fold+1}/{N_FOLDS}")
        print(f"{'='*50}")
        print(f"  Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")

        # Create subsets with appropriate transforms
        train_subset = Subset(datasets.ImageFolder(PROCESSED_DIR, train_transform), train_idx)
        val_subset = Subset(datasets.ImageFolder(PROCESSED_DIR, val_transform), val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # Fresh model for each fold
        model = create_model()
        metrics = train_fold(model, train_loader, val_loader, len(train_idx), len(val_idx), fold+1)

        print(f"\n  Fold {fold+1} Results:")
        for k, v in metrics.items():
            print(f"    {k:>10s}: {v:.4f}")

        fold_results.append(metrics)

        # Cleanup
        del model
        torch.cuda.empty_cache()

    # --- Summary ---
    print("\n" + "="*60)
    print("  CROSS-VALIDATION SUMMARY")
    print("="*60)

    summary = {}
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
        values = [r[metric] for r in fold_results]
        mean = np.mean(values)
        std = np.std(values)
        summary[metric] = {"mean": float(mean), "std": float(std)}
        print(f"  {metric:>10s}: {mean:.4f} ± {std:.4f}")

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {
        "n_folds": N_FOLDS,
        "fold_results": fold_results,
        "summary": summary
    }
    results_path = os.path.join(OUTPUT_DIR, "cv_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    run_cross_validation()
