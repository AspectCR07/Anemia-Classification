import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
from tqdm import tqdm
from xgboost import XGBClassifier

# --- Rebalancing (Color now dominates) ---
CNN_WEIGHT = 0.3
COLOR_WEIGHT = 2.5

DATA_DIR = "dataset/processed"
COLOR_CSV = "color_features_v2.csv"
MODEL_NAME = "convnext_tiny"
IMAGE_SIZE = 224
N_FOLDS = 5
OUTPUT_DIR = "hybrid_model_results"
PCA_COMPONENTS = 48

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_cnn_features(img_path, model, transform):
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(tensor).squeeze()
    return features.cpu().numpy()

def prepare_unified_dataset():
    color_df = pd.read_csv(COLOR_CSV)
    print("Aligning CNN features with Color features...")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    model.eval()

    y, X_color, X_cnn = [], [], []
    color_feature_names = [c for c in color_df.columns if c not in ["patient_id", "label", "hgb"]]

    for _, row in tqdm(color_df.iterrows(), total=len(color_df)):
        pid = str(row["patient_id"]).split('.')[0]
        label = row["label"]
        img_path = os.path.join(DATA_DIR, "anemic" if label == 1 else "non_anemic", f"P{pid}_clean.jpg")
        if not os.path.exists(img_path): continue
        cnn_feat = extract_cnn_features(img_path, model, transform)
        col_feat = row[color_feature_names].values.astype(float)
        X_cnn.append(cnn_feat)
        X_color.append(col_feat)
        y.append(label)

    return np.array(X_cnn), np.array(X_color), np.array(y), color_feature_names

def find_best_threshold(y_true, y_probs):
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    j_scores = tpr - fpr
    return thresholds[j_scores.argmax()]

def evaluate(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob)
    }

def run_experiment():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X_cnn, X_color, y, color_feat_names = prepare_unified_dataset()
    print(f"\nFinal dataset shape: CNN={X_cnn.shape}, Color={X_color.shape}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    results = {"Color": [], "CNN": [], "Hybrid": []}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_cnn, y)):
        print(f"\n--- FOLD {fold+1} ---")
        cnn_tr, cnn_va = X_cnn[train_idx], X_cnn[val_idx]
        col_tr, col_va = X_color[train_idx], X_color[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        cnn_tr = np.nan_to_num(np.clip(cnn_tr, -10, 10))
        cnn_va = np.nan_to_num(np.clip(cnn_va, -10, 10))
        col_tr = np.nan_to_num(np.clip(col_tr, -10, 10))
        col_va = np.nan_to_num(np.clip(col_va, -10, 10))

        s_cnn = StandardScaler(); cnn_tr_s = s_cnn.fit_transform(cnn_tr); cnn_va_s = s_cnn.transform(cnn_va)
        s_col = StandardScaler(); col_tr_s = s_col.fit_transform(col_tr); col_va_s = s_col.transform(col_va)

        max_comp = min(PCA_COMPONENTS, cnn_tr_s.shape[0]-1)
        pca = PCA(n_components=max_comp, random_state=42)
        cnn_tr_s = pca.fit_transform(cnn_tr_s)
        cnn_va_s = pca.transform(cnn_va_s)

        cnn_tr_n = cnn_tr_s / (np.linalg.norm(cnn_tr_s, axis=1, keepdims=True) + 1e-8)
        cnn_va_n = cnn_va_s / (np.linalg.norm(cnn_va_s, axis=1, keepdims=True) + 1e-8)
        col_tr_n = col_tr_s / (np.linalg.norm(col_tr_s, axis=1, keepdims=True) + 1e-8)
        col_va_n = col_va_s / (np.linalg.norm(col_va_s, axis=1, keepdims=True) + 1e-8)

        hyb_tr = np.concatenate([CNN_WEIGHT * cnn_tr_n, COLOR_WEIGHT * col_tr_n], axis=1)
        hyb_va = np.concatenate([CNN_WEIGHT * cnn_va_n, COLOR_WEIGHT * col_va_n], axis=1)

        spw = np.sum(y_tr == 0) / max(np.sum(y_tr == 1), 1)
        def get_model():
            return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                                 reg_lambda=1.0, scale_pos_weight=spw,
                                 objective="binary:logistic", eval_metric="logloss", random_state=42)

        # Color-only, CNN-only, Hybrid
        for name, X_tr, X_va in [("Color", col_tr_s, col_va_s), ("CNN", cnn_tr_s, cnn_va_s), ("Hybrid", hyb_tr, hyb_va)]:
            m = get_model(); m.fit(X_tr, y_tr)
            p = m.predict_proba(X_va)[:, 1]
            t = find_best_threshold(y_va, p)
            results[name].append(evaluate(y_va, (p >= t).astype(int), p))

        print(f"Hybrid AUC: {results['Hybrid'][-1]['auc']:.4f}")

    # Final model
    print("\nTraining Final Hybrid Model...")
    s_cnn_f = StandardScaler()
    s_col_f = StandardScaler()
    max_comp_f = min(PCA_COMPONENTS, X_cnn.shape[0]-1)
    pca_f = PCA(n_components=max_comp_f, random_state=42)

    cnn_s = pca_f.fit_transform(s_cnn_f.fit_transform(X_cnn))
    col_s = s_col_f.fit_transform(X_color)

    cnn_n = cnn_s / (np.linalg.norm(cnn_s, axis=1, keepdims=True) + 1e-8)
    col_n = col_s / (np.linalg.norm(col_s, axis=1, keepdims=True) + 1e-8)
    X_fin = np.concatenate([CNN_WEIGHT * cnn_n, COLOR_WEIGHT * col_n], axis=1)

    final_model = get_model()
    final_model.fit(X_fin, y)

    imp = final_model.feature_importances_
    cnn_imp = np.sum(imp[:max_comp_f])
    col_imp = np.sum(imp[max_comp_f:])
    print(f"\nFinal Feature Split: CNN {cnn_imp/(cnn_imp+col_imp)*100:.1f}% | Color {col_imp/(cnn_imp+col_imp)*100:.1f}%")

    joblib.dump({
        "model": final_model, "scaler_cnn": s_cnn_f, "scaler_color": s_col_f,
        "pca": pca_f, "color_feats": color_feat_names,
        "threshold": find_best_threshold(y, final_model.predict_proba(X_fin)[:, 1])
    }, os.path.join(OUTPUT_DIR, "best_hybrid_xgboost.pkl"))

    print("Hybrid model saved!")

if __name__ == "__main__":
    run_experiment()