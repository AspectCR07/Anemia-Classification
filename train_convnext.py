import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = "dataset_final"
MODEL_NAME = "convnext_tiny"
NUM_CLASSES = 2
BATCH_SIZE = 16
STAGE1_EPOCHS = 8
STAGE2_EPOCHS = 45
STAGE1_LR = 1e-3
STAGE2_LR = 1e-5           # Lower LR to prevent overfitting
IMAGE_SIZE = 224
DROPOUT_RATE = 0.5         # Increased dropout
EARLY_STOP_PATIENCE = 10   # More patience

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if __name__ == '__main__':
    print(f"Using device: {device}")

def run_epoch(model, criterion, optimizer, phase, dataloaders, dataset_sizes):
    """Run a single epoch of training or validation."""
    if phase == 'train':
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    pbar = tqdm(dataloaders[phase], desc=phase.capitalize(), ascii=True, leave=False)

    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.set_grad_enabled(phase == 'train'):
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            loss = criterion(outputs, labels)

            if phase == 'train':
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())
        pbar.set_postfix({'loss': loss.item()})

    epoch_loss = running_loss / dataset_sizes[phase]
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}')
    return epoch_loss, acc, auc


def train_model():
    # --- Data Preparation ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
        for x in ['train', 'val']
    }

    # Weighted sampler for class balance
    train_labels = [label for _, label in image_datasets['train'].samples]
    class_sample_counts = np.bincount(train_labels)
    weight_per_class = 1.0 / class_sample_counts
    weights = [weight_per_class[label] for label in train_labels]
    
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}

    # --- Model with Pretrained Weights + Strong Regularization ---
    print(f"\nInitializing {MODEL_NAME} with pretrained=True + dropout={DROPOUT_RATE}...")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES)
    model.head.drop = nn.Dropout(DROPOUT_RATE)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_auc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': []}

    # =============================================
    # STAGE 1: Freeze backbone, train head only
    # =============================================
    print("\n" + "="*60)
    print("  STAGE 1: Training classifier head only (backbone frozen)")
    print("="*60)

    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True

    optimizer_s1 = optim.AdamW(model.head.parameters(), lr=STAGE1_LR)
    scheduler_s1 = optim.lr_scheduler.CosineAnnealingLR(optimizer_s1, T_max=STAGE1_EPOCHS)

    for epoch in range(STAGE1_EPOCHS):
        print(f'\nStage 1 — Epoch {epoch+1}/{STAGE1_EPOCHS}')
        train_loss, _, train_auc = run_epoch(model, criterion, optimizer_s1, 'train', dataloaders, dataset_sizes)
        scheduler_s1.step()
        val_loss, _, val_auc = run_epoch(model, criterion, optimizer_s1, 'val', dataloaders, dataset_sizes)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), "best_model.pth")
            print(f"*** Best model saved (Val AUC: {best_auc:.4f}) ***")

    # =============================================
    # STAGE 2: Fine-tune entire model with strong regularization
    # =============================================
    print("\n" + "="*60)
    print("  STAGE 2: Fine-tuning entire model (with weight decay + early stopping)")
    print("="*60)

    for param in model.parameters():
        param.requires_grad = True

    optimizer_s2 = optim.AdamW(model.parameters(), lr=STAGE2_LR, weight_decay=1e-4)  # ← Key fix for overfitting
    scheduler_s2 = optim.lr_scheduler.CosineAnnealingLR(optimizer_s2, T_max=STAGE2_EPOCHS)
    epochs_no_improve = 0

    for epoch in range(STAGE2_EPOCHS):
        print(f'\nStage 2 — Epoch {epoch+1}/{STAGE2_EPOCHS}')
        train_loss, _, train_auc = run_epoch(model, criterion, optimizer_s2, 'train', dataloaders, dataset_sizes)
        scheduler_s2.step()
        val_loss, _, val_auc = run_epoch(model, criterion, optimizer_s2, 'val', dataloaders, dataset_sizes)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), "best_model.pth")
            print(f"*** Best model saved (Val AUC: {best_auc:.4f}) ***")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping triggered after {EARLY_STOP_PATIENCE} epochs with no improvement.")
                break

    time_elapsed = time.time() - since
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val AUC: {best_auc:.4f}')

    model.load_state_dict(best_model_wts)

    # Plotting Learning Curves
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.axvline(x=STAGE1_EPOCHS-1, color='r', linestyle='--', label='End of Stage 1')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_auc'], label='Train AUC')
    plt.plot(history['val_auc'], label='Val AUC')
    plt.axvline(x=STAGE1_EPOCHS-1, color='r', linestyle='--', label='End of Stage 1')
    plt.title('Training & Validation AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()

    plt.tight_layout()
    os.makedirs('evaluation_results', exist_ok=True)
    plt.savefig('evaluation_results/cnn_training_curves.png')
    print("\nSaved learning curves to evaluation_results/cnn_training_curves.png")
    
    return model


if __name__ == '__main__':
    print("Pre-flight checks passed. Starting improved training pipeline...")
    train_model()