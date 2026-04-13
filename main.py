"""
Anemia Detection — Complete Pipeline Runner
============================================
Runs all scripts in the correct order:
  1. prepare_dataset.py   → Download & process raw images
  2. dataset_split.py     → Split into train/val/test
  3. train_convnext.py    → Train ConvNeXt Tiny model
  4. evaluate_model.py    → Evaluate on test set (with TTA)
  5. gradcam_visualization.py → Grad-CAM heatmaps
  6. cross_validation_training.py → 5-Fold CV (optional)

Usage:
  python main.py                  # Run full pipeline
  python main.py --skip-download  # Skip dataset download (use cached)
  python main.py --from-step 3    # Resume from a specific step
  python main.py --skip-cv        # Skip cross-validation (saves time)
"""

import subprocess
import sys
import time
import argparse

STEPS = [
    {"num": 1, "script": "prepare_dataset.py",            "desc": "Dataset Preparation (Download + ROI Extraction)"},
    {"num": 2, "script": "dataset_split.py",               "desc": "Dataset Splitting (Train/Val/Test)"},
    {"num": 3, "script": "extract_color_features.py",      "desc": "Color ML: Feature Extraction"},
    {"num": 4, "script": "train_color_ml.py",              "desc": "Color ML: XGBoost Training"},
    {"num": 5, "script": "hybrid_model_training.py",       "desc": "Hybrid Model (Deep + Color Features)"},
    {"num": 6, "script": "train_convnext.py",              "desc": "CNN: Model Training (ConvNeXt Tiny)"},
    {"num": 7, "script": "evaluate_model.py",              "desc": "CNN: Model Evaluation (with TTA)"},
    {"num": 8, "script": "gradcam_visualization.py",       "desc": "CNN: Grad-CAM Visualization"},
    {"num": 9, "script": "cross_validation_training.py",   "desc": "CNN: 5-Fold Cross Validation"},
]

def run_step(step, extra_args=None):
    """Run a single pipeline step."""
    print(f"\n{'='*60}")
    print(f"  STEP {step['num']}/9 — {step['desc']}")
    print(f"  Script: {step['script']}")
    print(f"{'='*60}\n")

    cmd = [sys.executable, step["script"]]
    if extra_args:
        cmd.extend(extra_args)

    start = time.time()
    result = subprocess.run(cmd, cwd=".")
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n❌ Step {step['num']} FAILED (exit code {result.returncode})")
        print(f"   Script: {step['script']}")
        print(f"   Fix the error above and re-run with: python main.py --from-step {step['num']}")
        sys.exit(1)

    print(f"\n✅ Step {step['num']} completed in {elapsed:.0f}s")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Anemia Detection — Full Pipeline Runner")
    parser.add_argument("--from-step", type=int, default=1, help="Start from this step (1-9)")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download in Step 1")
    parser.add_argument("--skip-cv", action="store_true", help="Skip cross-validation (Step 6)")
    parser.add_argument("--raw-path", type=str, help="Manual path to raw dataset for Step 1")
    args = parser.parse_args()

    print("=" * 60)
    print("  ANEMIA DETECTION — COMPLETE PIPELINE")
    print("  Deep Learning-Based Non-Invasive Anemia Detection")
    print("  Using Palpebral Conjunctiva Imaging")
    print("=" * 60)

    total_start = time.time()
    timings = []

    for step in STEPS:
        if step["num"] < args.from_step:
            print(f"  ⏭️  Skipping Step {step['num']}: {step['desc']}")
            continue

        if step["num"] == 6 and args.skip_cv:
            print(f"  ⏭️  Skipping Step 6: Cross Validation (--skip-cv)")
            continue

        # Build extra args for specific steps
        extra_args = []
        if step["num"] == 1:
            if args.skip_download:
                extra_args.append("--skip-download")
            if args.raw_path:
                extra_args.extend(["--raw-path", args.raw_path])

        elapsed = run_step(step, extra_args if extra_args else None)
        timings.append((step["desc"], elapsed))

    total_elapsed = time.time() - total_start

    # Final summary
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*60}")
    for desc, t in timings:
        print(f"  {desc:<45s} {t:>6.0f}s")
    print(f"  {'─'*52}")
    print(f"  {'Total':<45s} {total_elapsed:>6.0f}s")
    print(f"\n  Outputs:")
    print(f"    best_model.pth              — Trained model weights")
    print(f"    evaluation_results/         — Metrics, confusion matrix, ROC curve")
    print(f"    evaluation_results/gradcam/ — Grad-CAM heatmaps")
    if not args.skip_cv:
        print(f"    cross_validation_results/   — 5-Fold CV metrics")
    print(f"    best_hybrid_svm.pkl         — Hybrid model and scaler")
    print(f"    color_features.csv          — Extracted color features dataset")
    print(f"    best_color_xgboost.pkl      — Color-only XGBoost model")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
