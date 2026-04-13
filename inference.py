import argparse
import os
import glob
import joblib
import pandas as pd
import numpy as np
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image
import timm
import cv2

# --- Configuration ---
CNN_MODEL_PATH = "best_model.pth"
HYBRID_PATH = "hybrid_model_results/best_hybrid_xgboost.pkl"
COLOR_CSV = "color_features_v2.csv"
CNN_MODEL_NAME = "convnext_tiny"
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_cnn_classifier():
    """Load the final classification CNN (for quick CNN-only fallback)"""
    if not os.path.exists(CNN_MODEL_PATH):
        print("⚠️ CNN classifier not found.")
        return None
    model = timm.create_model(CNN_MODEL_NAME, pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

def load_cnn_feature_extractor():
    """Load feature extractor (num_classes=0) for hybrid model"""
    model = timm.create_model(CNN_MODEL_NAME, pretrained=True, num_classes=0).to(device)
    model.eval()
    return model

def predict_cnn_classifier(model, image_path):
    if model is None:
        return "N/A", 0.0
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        prob_anemic = probs[0][0].item()
    return "Anemic" if prob_anemic >= 0.5 else "Non-Anemic", prob_anemic

def run_hybrid_prediction(image_path):
    """Full hybrid model (CNN features + Color features)"""
    if not os.path.exists(HYBRID_PATH):
        print("⚠️ Hybrid model not found – falling back to CNN")
        return None, None

    bundle = joblib.load(HYBRID_PATH)
    model = bundle["model"]
    scaler_cnn = bundle["scaler_cnn"]
    scaler_color = bundle["scaler_color"]
    pca = bundle["pca"]
    threshold = bundle.get("threshold", 0.45)

    # === 1. Extract 768-dim CNN features ===
    feature_extractor = load_cnn_feature_extractor()
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        cnn_feat = feature_extractor(tensor).squeeze().cpu().numpy().reshape(1, -1)

    # === 2. Get color features from CSV ===
    df = pd.read_csv(COLOR_CSV)
    pid = os.path.basename(image_path).split('_')[0].replace('P', '')
    row = df[df["patient_id"].astype(str) == str(pid)]
    if row.empty:
        print("⚠️ Patient not found in color_features_v2.csv – using CNN only")
        return None, None
    row = row.iloc[0]
    color_feat_names = bundle["color_feats"]
    color_feats = row[color_feat_names].values.astype(float).reshape(1, -1)

    # === 3. Hybrid prediction ===
    cnn_scaled = scaler_cnn.transform(cnn_feat)
    cnn_pca = pca.transform(cnn_scaled)
    col_scaled = scaler_color.transform(color_feats)

    cnn_n = cnn_pca / (np.linalg.norm(cnn_pca, axis=1, keepdims=True) + 1e-8)
    col_n = col_scaled / (np.linalg.norm(col_scaled, axis=1, keepdims=True) + 1e-8)
    hyb_feat = np.concatenate([0.3 * cnn_n, 2.5 * col_n], axis=1)

    prob_anemic = model.predict_proba(hyb_feat)[0][1]
    pred = "Anemic" if prob_anemic >= threshold else "Non-Anemic"

    return pred, prob_anemic

def run_custom_inference(image_path):
    print(f"\n--- Custom Image Inference ---")
    print(f"Image: {image_path}")

    if not os.path.exists(image_path):
        print("❌ Image not found!")
        return

    # Use full hybrid model for processed/clean images
    if "processed" in image_path.lower() or "dataset_final" in image_path.lower():
        print("Using full Hybrid Model (CNN features + Clinical Color features)")
        pred, prob = run_hybrid_prediction(image_path)
        if pred is None:
            print("Falling back to CNN classifier...")
            cnn_model = load_cnn_classifier()
            pred, prob = predict_cnn_classifier(cnn_model, image_path)
    else:
        cnn_model = load_cnn_classifier()
        pred, prob = predict_cnn_classifier(cnn_model, image_path)

    # === Final console output ===
    print(f"\nFINAL PREDICTION: {pred}")
    print(f"   Probability of Anemic: {prob:.1%}")

    # Save result image
    display_img = Image.open(image_path).convert("RGB")
    plt.figure(figsize=(9, 6))
    plt.imshow(display_img)
    plt.axis('off')
    color = "red" if pred == "Anemic" else "green"
    plt.suptitle(f"Anemia Screening Prediction — {pred}", fontsize=16, fontweight='bold', color=color)
    plt.title(f"Hybrid Model: {pred} ({prob:.1%} probability of Anemic)", fontsize=12, loc='left')
    plt.tight_layout()

    save_path = "anemia_prediction_result.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Result saved as: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient_id", type=str, help="Dataset Patient ID")
    group.add_argument("--image_path", type=str, help="Path to any eye image")
    args = parser.parse_args()

    if args.patient_id:
        print("Patient mode coming soon...")
    elif args.image_path:
        run_custom_inference(args.image_path)