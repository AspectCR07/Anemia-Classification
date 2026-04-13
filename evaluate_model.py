import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json

# --- Configuration ---
DATA_DIR = "dataset_final"
MODEL_PATH = "best_model.pth"
MODEL_NAME = "convnext_tiny"
NUM_CLASSES = 2
BATCH_SIZE = 16
IMAGE_SIZE = 224
DROPOUT_RATE = 0.3
OUTPUT_DIR = "evaluation_results"
USE_TTA = True  # Test Time Augmentation
import joblib
try:
    model_bundle = joblib.load("color_ml_results/best_color_xgboost.pkl")
    CLASSIFICATION_THRESHOLD = model_bundle["threshold"]
except Exception:
    CLASSIFICATION_THRESHOLD = 0.35  # Fallback

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Standard Transform ---
standard_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- TTA Transforms ---
tta_transforms = [
    # Original
    transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    # Horizontal Flip
    transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    # Slight brightness increase
    transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ColorJitter(brightness=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    # Small rotation
    transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
]

# --- Load Model ---
print(f"\nLoading model from {MODEL_PATH}...")
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)

# Set dropout to match training config
model.head.drop = nn.Dropout(DROPOUT_RATE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()
print("Model loaded successfully.")


# --- Standard Evaluation ---
def evaluate_standard():
    test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), standard_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            # Use threshold for class 0 (anemic). If P(anemic) > threshold, classify as 0.
            # This is equivalent to P(non_anemic) < (1 - threshold).
            preds = (probs[:, 1] < (1 - CLASSIFICATION_THRESHOLD)).long()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 0].cpu().numpy()) # Store prob of anemic class for ROC AUC

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), test_dataset.classes


# --- TTA Evaluation ---
def evaluate_tta():
    """Run predictions with multiple augmented views and average the probabilities."""
    # Load dataset once to get labels and paths
    base_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), standard_transform)
    all_labels = [label for _, label in base_dataset.samples]
    num_samples = len(base_dataset)

    # Accumulate probabilities across all TTA transforms
    accumulated_probs = np.zeros((num_samples, NUM_CLASSES))

    for i, tta_tf in enumerate(tta_transforms):
        tta_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), tta_tf)
        tta_loader = DataLoader(tta_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        batch_probs = []
        with torch.no_grad():
            for inputs, _ in tta_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)
                batch_probs.append(probs.cpu().numpy())

        accumulated_probs += np.concatenate(batch_probs, axis=0)
        print(f"  TTA pass {i+1}/{len(tta_transforms)} complete")

    # Average across TTA passes
    avg_probs = accumulated_probs / len(tta_transforms)
    # Use threshold for class 0 (anemic). If P(anemic) > 0.35, classify as anemic (0).
    # avg_probs[:, 1] is P(non_anemic). If P(non_anemic) >= 0.65, classify as non_anemic (1).
    preds = (avg_probs[:, 1] >= (1 - CLASSIFICATION_THRESHOLD)).astype(int)
    prob_anemic = avg_probs[:, 0]

    return np.array(all_labels), preds, prob_anemic, base_dataset.classes


# --- Run Evaluation ---
print("\n" + "="*50)
if USE_TTA:
    print("  Running evaluation with Test Time Augmentation (TTA)")
    labels, preds, probs, class_names = evaluate_tta()
else:
    print("  Running standard evaluation (no TTA)")
    labels, preds, probs, class_names = evaluate_standard()
print("="*50)

# --- Metrics ---
acc = accuracy_score(labels, preds)
prec = precision_score(labels, preds, zero_division=0)
rec = recall_score(labels, preds, zero_division=0)
f1 = f1_score(labels, preds, zero_division=0)
auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0

print(f"\n  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print(f"  ROC AUC   : {auc:.4f}")
print("="*50)

print("\nClassification Report:")
print(classification_report(labels, preds, target_names=class_names, zero_division=0))

# --- Save Results ---
os.makedirs(OUTPUT_DIR, exist_ok=True)

metrics = {
    "accuracy": float(acc),
    "precision": float(prec),
    "recall": float(rec),
    "f1_score": float(f1),
    "roc_auc": float(auc),
    "test_size": len(labels),
    "tta_enabled": USE_TTA,
    "class_names": class_names
}
with open(os.path.join(OUTPUT_DIR, "test_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)
print(f"\nMetrics saved to {OUTPUT_DIR}/test_metrics.json")

# --- Confusion Matrix ---
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix — Test Set' + (' (TTA)' if USE_TTA else ''), fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"Confusion matrix saved to {cm_path}")

# --- ROC Curve ---
if len(set(labels)) > 1:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, probs)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Test Set' + (' (TTA)' if USE_TTA else ''), fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(OUTPUT_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {roc_path}")

print("\nEvaluation complete!")
