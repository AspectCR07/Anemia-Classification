import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix, roc_curve, auc
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

def train_and_evaluate():
    data_file = "color_features_v2.csv"
    try:
        df = pd.read_csv(data_file)
    except FileNotFoundError:
        print(f"Error: {data_file} not found. Please run extract_color_features.py first.")
        return

    print(f"Loaded {len(df)} samples from {data_file}.")
    print(f"Features: {len(df.columns) - 3}") # Excluding patient_id, label, hgb
    
    # Target and Features
    X = df.drop(columns=["patient_id", "label", "hgb"]).values
    y = df["label"].values # 1 = Anemic, 0 = Non-anemic
    
    # Ensure no NaN
    if np.isnan(X).any():
        print("Warning: NaN found in features. Filling with 0.")
        X = np.nan_to_num(X)

    # Cross Validation
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    fold_metrics = []
    
    print("\nStarting 5-Fold Stratified Cross Validation with XGBoost...")
    print("="*60)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # XGBoost Classifier tailored for small medical datasets
        # We use shallow trees and regularization to prevent overfitting
        clf = xgb.XGBClassifier(
            max_depth=4,
            learning_rate=0.05,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=len(y_train[y_train==0])/max(1, len(y_train[y_train==1])) # handle imbalance
        )
        
        clf.fit(X_train_scaled, y_train)
        
        # Predict
        y_prob = clf.predict_proba(X_val_scaled)[:, 1] # Prob of class 1 (Anemic)
        
        fpr, tpr, thresholds = roc_curve(y_val, y_prob)
        best_thresh = thresholds[(tpr - fpr).argmax()]
        y_pred = (y_prob >= best_thresh).astype(int)
        
        # Metrics
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        fold_auc = roc_auc_score(y_val, y_prob) if len(np.unique(y_val)) > 1 else 0.0
        
        fold_metrics.append({
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": fold_auc
        })
        
        print(f"Fold {fold+1}: Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | AUC: {fold_auc:.4f}")

    # Output Directory
    out_dir = "color_ml_results"
    os.makedirs(out_dir, exist_ok=True)

    # Summary
    print("\n" + "="*60)
    print("  CROSS-VALIDATION SUMMARY (Color-Based ML)")
    print("="*60)
    summary = {}
    for metric in ["accuracy", "precision", "recall", "f1", "auc"]:
        vals = [f[metric] for f in fold_metrics]
        mean = np.mean(vals)
        std = np.std(vals)
        summary[metric] = {"mean": mean, "std": std}
        print(f"  {metric.capitalize():>10s} : {mean:.4f} ± {std:.4f}")
    print("="*60)

    # Train final model on ALL data for deployment
    print("\nTraining final model on full dataset...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    final_clf = xgb.XGBClassifier(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=100,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        random_state=42,
        scale_pos_weight=len(y[y==0])/max(1, len(y[y==1]))
    )
    final_clf.fit(X_scaled, y)
    
    y_prob_full = final_clf.predict_proba(X_scaled)[:, 1]
    fpr, tpr, thresholds = roc_curve(y, y_prob_full)
    best_thresh = thresholds[(tpr - fpr).argmax()]
    
    # Save Model & Scaler
    model_path = os.path.join(out_dir, "best_color_xgboost.pkl")
    feature_names = df.drop(columns=["patient_id", "label", "hgb"]).columns.tolist()
    joblib.dump({
        "model": final_clf, 
        "scaler": scaler, 
        "threshold": best_thresh, 
        "feature_names": feature_names
    }, model_path)
    print(f"Final model saved to {model_path}.")
    
    # Save validation results
    with open(os.path.join(out_dir, "color_ml_cv_results.json"), "w") as f:
        json.dump({"metrics": fold_metrics, "summary": summary}, f, indent=4)
        
    # --- VISUALIZATIONS ---
    print("\nGenerating Performance Visualizations...")
    
    # 1. Feature Importance Plot
    plt.figure(figsize=(10, 8))
    importances = final_clf.feature_importances_
    indices = np.argsort(importances)[::-1][:15] # Top 15
    top_features = [feature_names[i] for i in indices]
    
    sns.barplot(x=importances[indices], y=top_features, palette="viridis")
    plt.title("XGBoost Top 15 Feature Importances (Color ML)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=300)
    plt.close()
    
    # 2. Top 2 Features Scatter Plot
    # Shows the separation between Anemic and Non-anemic
    top1, top2 = top_features[0], top_features[1]
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=df[top1], y=df[top2], 
        hue=df["label"].map({0: "Non-anemic", 1: "Anemic"}),
        palette={ "Non-anemic": "blue", "Anemic": "red" },
        alpha=0.8, edgecolor="w", s=100
    )
    plt.title(f"Class Separation: {top1} vs {top2}")
    plt.xlabel(top1)
    plt.ylabel(top2)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title="Diagnosis")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scatter_top_features.png"), dpi=300)
    plt.close()

    # 3. Final Model Confusion Matrix (on full dataset training for display purposes)
    y_pred_full = final_clf.predict(X_scaled)
    cm = confusion_matrix(y, y_pred_full)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-anemic', 'Anemic'], 
                yticklabels=['Non-anemic', 'Anemic'])
    plt.title("Final XGBoost Confusion Matrix")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    # 4. ROC Curve (Final Model)
    y_prob_full = final_clf.predict_proba(X_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y, y_prob_full)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=300)
    plt.close()

    print(f"Visualizations saved in the '{out_dir}/' directory.")
    print("Training sequence completed successfully.")

if __name__ == "__main__":
    train_and_evaluate()
