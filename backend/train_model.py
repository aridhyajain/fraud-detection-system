"""
Train the fraud-detection ensemble model.

Usage
─────
    cd backend
    python train_model.py
    python train_model.py --csv data/paysim.csv --sample-frac 0.1 --smote-ratio 0.3
"""

import sys
import time
from pathlib import Path

# Ensure backend/ is on sys.path so relative imports work
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.ml_model import EnsembleModel


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train fraud detection ensemble")
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to PaySim CSV (default: backend/data/paysim.csv)",
    )
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="Sample fraction for non-TRANSFER types; TRANSFER is always kept in full (default: 1.0)")
    parser.add_argument("--smote-ratio", type=float, default=0.3,
                        help="SMOTE sampling ratio (default: 0.3)")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Test split fraction (default: 0.2)")
    parser.add_argument("--high-alert-budget", type=float, default=0.01,
                        help="Validation fraction assigned High (default: 0.01)")
    parser.add_argument("--medium-or-above-budget", type=float, default=0.05,
                        help="Validation fraction assigned Medium or High (default: 0.05)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output dir for saved models (default: backend/saved_models/)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Fraud Detection — Model Training")
    print("=" * 60)

    t0 = time.perf_counter()
    model = EnsembleModel()
    metrics = model.train(
        csv_path=args.csv,
        smote_ratio=args.smote_ratio,
        test_size=args.test_size,
        sample_frac=args.sample_frac,
        high_alert_budget=args.high_alert_budget,
        medium_or_above_budget=args.medium_or_above_budget,
    )
    save_dir = model.save(model_dir=args.output)
    elapsed = time.perf_counter() - t0

    print(f"\n[OK] Model saved to: {save_dir} (total time: {elapsed:.2f}s)")
    print(f"  ROC-AUC: {metrics['roc_auc']}  |  PR-AUC: {metrics['pr_auc']}  |  "
          f"Brier: {metrics['brier_score']}  |  High alert rate: {metrics['t_high']['alert_rate']}")


if __name__ == "__main__":
    main()
