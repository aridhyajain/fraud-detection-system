"""
ML Model Module — Ensemble Fraud Detector
══════════════════════════════════════════
Trains, persists, loads, and serves predictions from an ensemble of:
  • XGBoost (gradient-boosted trees)
  • Random Forest

The two models are combined via **soft voting** — their predicted
fraud probabilities are averaged to produce a single score.

Persistence
───────────
Models are saved to  backend/saved_models/  as:
  • xgboost_model.json
  • random_forest.joblib
        • platt_calibrator.joblib
  • ensemble_metadata.json   (training date, metrics, feature list)
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    brier_score_loss,
)
from scipy.optimize import minimize
from scipy.special import expit
from xgboost import XGBClassifier

from preprocessing.feature_engineering import (
    FEATURE_COLUMNS,
    feature_columns_for_types,
    engineer_features,
    extract_single_transaction_features,
    normalize_transaction_type,
)
from preprocessing.imbalance_handler import (
    apply_smote,
    compute_class_weights,
    compute_xgb_scale_pos_weight,
)
from services.risk_scorer import calculate_risk_score, get_risk_tier

# ── Paths ───────────────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
_DATA_PATH = _BASE_DIR / "data" / "paysim.csv"
_FEEDBACK_PATH = _BASE_DIR / "data" / "feedback_labels.csv"
_MODEL_DIR = _BASE_DIR / "saved_models"
TRAINING_TYPES = ["TRANSFER"]
MIN_FRAUDS_PER_HOLDOUT = 400
HIGH_ALERT_BUDGET = 0.01
MEDIUM_OR_ABOVE_ALERT_BUDGET = 0.05
PAYSIM_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]


class StrictPlattCalibrator:
    """One-dimensional Platt sigmoid constrained to a strictly positive slope."""

    def __init__(self):
        self.slope = 1.0
        self.intercept = 0.0

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "StrictPlattCalibrator":
        scores = np.asarray(scores, dtype=float).reshape(-1)
        labels = np.asarray(labels, dtype=float).reshape(-1)
        if np.unique(labels).size < 2:
            raise ValueError("Platt calibration requires both classes in the validation window")

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            slope = np.exp(params[0])
            logits = slope * scores + params[1]
            probabilities = expit(logits)
            loss = np.mean(np.logaddexp(0.0, logits) - labels * logits)
            residual = probabilities - labels
            gradient = np.array([
                np.mean(residual * slope * scores),
                np.mean(residual),
            ])
            return float(loss), gradient

        initial = np.array([0.0, np.log((labels.mean() + 1e-6) / (1.0 - labels.mean() + 1e-6))])
        result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(-12.0, 12.0), (-40.0, 40.0)])
        self.slope = float(np.exp(result.x[0]))
        self.intercept = float(result.x[1])
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        probabilities = expit(self.slope * np.asarray(scores, dtype=float).reshape(-1) + self.intercept)
        return np.column_stack([1.0 - probabilities, probabilities])


# ═══════════════════════════════════════════════════════════════
# Ensemble model class
# ═══════════════════════════════════════════════════════════════

class EnsembleModel:
    """
    Wraps XGBoost + Random Forest with soft-voting.

    Usage
    ─────
    # Training
    model = EnsembleModel()
    model.train()                      # reads paysim.csv, engineers features, trains
    model.save()                       # persists to disk

    # Inference
    model = EnsembleModel.load()       # loads from disk
    prob  = model.predict(txn_dict)    # returns float 0.0 – 1.0
    """

    def __init__(self):
        self.xgb: XGBClassifier | None = None
        self.rf: RandomForestClassifier | None = None
        self.calibrator: StrictPlattCalibrator | None = None
        self.metadata: dict[str, Any] = {}
        self.metrics_report: dict[str, Any] = {}
        self._is_trained = False

    # ── Training ────────────────────────────────────────────
    def train(
        self,
        csv_path: str | Path | None = None,
        test_size: float = 0.2,
        smote_ratio: float = 0.3,
        xgb_weight: float = 0.6,
        rf_weight: float = 0.4,
        random_state: int = 42,
        sample_frac: float = 0.1,
        feedback_path: str | Path | None = None,
        high_alert_budget: float = HIGH_ALERT_BUDGET,
        medium_or_above_budget: float = MEDIUM_OR_ABOVE_ALERT_BUDGET,
    ) -> dict[str, Any]:
        """
        End-to-end training pipeline:
        1. Load CSV (+ sample + merge feedback)  →  2. Feature engineering
        3. Chronological fit / validation / test split  →  4. SMOTE on fit only
        5. Train XGBoost + RF  →  6. Calibrate / choose thresholds on validation
        7. Evaluate on held-out test set

        Returns a metrics dictionary.
        """
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")

        t_start = time.perf_counter()
        csv_path = Path(csv_path) if csv_path else _DATA_PATH
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")
        training_types = [str(value).upper() for value in TRAINING_TYPES]
        print(f"[Train] Loading {training_types} rows from {csv_path} in chunks ...")
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        usecols = [column for column in PAYSIM_COLUMNS if column in header]
        chunks = []
        raw_rows_loaded = 0
        for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=200_000):
            raw_rows_loaded += len(chunk)
            chunk["type"] = chunk["type"].astype(str).str.replace("-", "_").str.upper()
            chunks.append(chunk[chunk["type"].isin(training_types)])
        raw_df = pd.concat(chunks, ignore_index=True)
        if raw_df.empty:
            raise ValueError(f"No rows found for configured training types: {training_types}")
        # Never sample TRANSFER rows. If other types are enabled later, sample only those.
        if sample_frac < 1.0:
            transfer_rows = raw_df[raw_df["type"] == "TRANSFER"]
            other_rows = raw_df[raw_df["type"] != "TRANSFER"]
            if not other_rows.empty:
                other_rows = other_rows.sample(frac=sample_frac, random_state=random_state)
            raw_df = pd.concat([transfer_rows, other_rows], ignore_index=True)
        sampled_rows = len(raw_df)
        print(f"[Train] Source rows scanned: {raw_rows_loaded:,}; retained: {len(raw_df):,}; fraud: {int(raw_df['isFraud'].sum()):,}")

        # Merge feedback labels if present
        fb_path = Path(feedback_path) if feedback_path else _FEEDBACK_PATH
        feedback_rows_merged = 0
        if fb_path.exists() and fb_path.resolve() != csv_path.resolve() and fb_path.stat().st_size > 0:
            fb_df = pd.read_csv(fb_path)
            if len(fb_df) > 0:
                fb_df = fb_df.dropna(subset=["step", "isFraud"]).copy()
                fb_df["step"] = pd.to_numeric(fb_df["step"], errors="coerce")
                fb_df = fb_df[fb_df["step"].notna() & (fb_df["step"] >= 1)].copy()
                fb_df["step"] = fb_df["step"].astype(int)
                fb_df["isFraud"] = fb_df["isFraud"].astype(int)
                if "type" in fb_df:
                    fb_df["type"] = fb_df["type"].map(normalize_transaction_type)
                    fb_df = fb_df[fb_df["type"].isin(training_types)]
                if len(fb_df) > 0:
                    fb_df = fb_df.reindex(columns=raw_df.columns)
                    raw_df = pd.concat([raw_df, fb_df], ignore_index=True)
                    feedback_rows_merged = len(fb_df)
                    print(f"[Train] Merged {feedback_rows_merged:,} feedback rows from {fb_path}")

        # Feature engineering
        print("[Train] Engineering features ...")
        feat_df = engineer_features(raw_df)
        feature_columns = feature_columns_for_types(training_types)
        print(f"[Train] Feature columns: {len(feature_columns)} ({', '.join(feature_columns)})")

        X = feat_df[feature_columns].values.astype(np.float32)
        y = feat_df["isFraud"].values.astype(np.int32)
        steps = raw_df.loc[feat_df.index, "step"].values

        if not (0 < high_alert_budget < medium_or_above_budget < 1):
            raise ValueError("Alert budgets must satisfy 0 < high_alert_budget < medium_or_above_budget < 1")

        # Chronological windows: test near the requested row fraction (with >=400 frauds),
        # validation immediately before it and as short as possible while also containing >=400.
        unique_steps = np.sort(np.unique(steps))
        fraud_by_step = pd.DataFrame({"step": steps, "fraud": y}).groupby("step")["fraud"].sum()
        rows_by_step = pd.Series(steps).value_counts().sort_index()
        cumulative_rows = rows_by_step.cumsum()
        cumulative_fraud = fraud_by_step.cumsum()
        test_candidates = [int(step) for step in unique_steps[:-1]
                           if int(cumulative_fraud.iloc[-1] - cumulative_fraud.loc[step]) >= MIN_FRAUDS_PER_HOLDOUT]
        if not test_candidates:
            raise ValueError("Unable to form a chronological test window with the required fraud count.")
        cutoff_step = min(test_candidates, key=lambda step: abs(
            float((cumulative_rows.iloc[-1] - cumulative_rows.loc[step]) / len(steps)) - test_size
        ))
        test_mask = steps > cutoff_step
        test_start = cutoff_step
        validation_candidates = [int(step) for step in unique_steps if step < cutoff_step
            and int(cumulative_fraud.loc[cutoff_step] - cumulative_fraud.loc[step]) >= MIN_FRAUDS_PER_HOLDOUT]
        if not validation_candidates:
            raise ValueError("Unable to form a chronological validation window with the required fraud count.")
        validation_cutoff = max(validation_candidates)
        train_mask = steps <= validation_cutoff
        validation_mask = (steps > validation_cutoff) & (steps <= cutoff_step)
        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[validation_mask], y[validation_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        train_steps = steps[train_mask]
        validation_steps = steps[validation_mask]
        test_steps = steps[test_mask]
        train_fraud = int(y_train.sum())
        train_fraud_rate = float(train_fraud / len(y_train)) if len(y_train) else 0.0

        print(f"[Train] Chronological split at step <= {cutoff_step}")
        print(f"  Validation -> steps: {int(validation_steps.min())}-{int(validation_steps.max())} | rows: {len(y_val):,} | fraud: {int(y_val.sum()):,} | fraud rate: {float(y_val.mean()):.6f}")
        print(
            f"  Train -> steps: {int(train_steps.min())}-{int(train_steps.max())} | "
            f"rows: {len(y_train):,} | fraud: {train_fraud:,} | "
            f"fraud_rate: {train_fraud_rate:.6f} ({train_fraud_rate * 100:.4f}%)"
        )

        # Handle imbalance with SMOTE on train set only
        print("[Train] Applying SMOTE ...")
        X_train_res, y_train_res = apply_smote(
            X_train, y_train,
            sampling_strategy=smote_ratio,
            random_state=random_state,
        )

        # Class weights for additional model-level balancing
        scale_pos = compute_xgb_scale_pos_weight(y_train)
        class_w = compute_class_weights(y_train)

        # ── XGBoost ─────────────────────────────────────────
        print("[Train] Training XGBoost ...")
        self.xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="aucpr",
            random_state=random_state,
            n_jobs=-1,
        )
        self.xgb.fit(
            X_train_res, y_train_res,
        )

        # ── Random Forest ──────────────────────────────────
        print("[Train] Training Random Forest ...")
        self.rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight=class_w,
            random_state=random_state,
            n_jobs=-1,
        )
        self.rf.fit(X_train_res, y_train_res)

        # Strictly increasing Platt scaling on untouched validation predictions.
        val_raw = self._ensemble_predict(X_val, xgb_weight, rf_weight)
        self.calibrator = StrictPlattCalibrator().fit(val_raw, y_val)
        val_calibrated = self._calibrate(val_raw)
        self._validation_calibrated = val_calibrated
        thresholds = {
            "t_high": float(np.quantile(val_calibrated, 1.0 - high_alert_budget, method="higher")),
            "t_medium": float(np.quantile(val_calibrated, 1.0 - medium_or_above_budget, method="higher")),
        }
        if thresholds["t_medium"] >= thresholds["t_high"]:
            thresholds["t_high"] = float(np.nextafter(thresholds["t_medium"], 1.0))
        validation_alert_rates = {
            "high": float(np.mean(val_calibrated >= thresholds["t_high"])),
            "medium_or_above": float(np.mean(val_calibrated >= thresholds["t_medium"])),
        }
        self.metadata.update(thresholds)

        # ── Evaluate ensemble on test set ──────────────────
        print("[Train] Evaluating ensemble ...")
        test_fraud = int(y_test.sum())
        test_fraud_rate = float(test_fraud / len(y_test)) if len(y_test) else 0.0
        print(
            f"  Test -> steps: {int(test_steps.min())}-{int(test_steps.max())} | "
            f"rows: {len(y_test):,} | fraud: {test_fraud:,} | fraud_rate: {test_fraud_rate:.6f}"
        )
        if test_fraud < 50:
            print(f"[Train] WARNING: Test set has fewer than 50 fraud cases ({test_fraud}).")
        metrics = self._evaluate(X_test, y_test, xgb_weight, rf_weight, thresholds)
        test_raw = self._ensemble_predict(X_test, xgb_weight, rf_weight)
        test_calibrated = self._calibrate(test_raw)
        metrics["calibration_diagnostics"] = {
            "method": "strictly_monotone_platt_sigmoid",
            "validation": {
                "brier_before": float(brier_score_loss(y_val, val_raw)),
                "brier_after": float(brier_score_loss(y_val, val_calibrated)),
                "pr_auc_before": float(average_precision_score(y_val, val_raw)),
                "pr_auc_after": float(average_precision_score(y_val, val_calibrated)),
                "unique_scores_before": int(np.unique(val_raw).size),
                "unique_scores_after": int(np.unique(val_calibrated).size),
            },
            "test": {
                "brier_before": float(brier_score_loss(y_test, test_raw)),
                "brier_after": float(brier_score_loss(y_test, test_calibrated)),
                "pr_auc_before": float(average_precision_score(y_test, test_raw)),
                "pr_auc_after": float(average_precision_score(y_test, test_calibrated)),
                "unique_scores_before": int(np.unique(test_raw).size),
                "unique_scores_after": int(np.unique(test_calibrated).size),
            },
            "platt_slope": float(self.calibrator.slope),
            "platt_intercept": float(self.calibrator.intercept),
        }
        metrics["alert_budgets"] = {"high": high_alert_budget, "medium_or_above": medium_or_above_budget}
        metrics["thresholds"] = thresholds
        metrics["validation_alert_rates"] = validation_alert_rates
        metrics["test_alert_rates"] = {
            "high": float(np.mean(test_calibrated >= thresholds["t_high"])),
            "medium_or_above": float(np.mean(test_calibrated >= thresholds["t_medium"])),
        }
        metrics["alert_rate_targets"] = {"high": high_alert_budget, "medium_or_above": medium_or_above_budget}
        test_scores = np.fromiter(
            (calculate_risk_score(float(prob), thresholds) for prob in test_calibrated),
            dtype=np.int16, count=len(test_calibrated),
        )
        test_tiers = np.array([get_risk_tier(int(score)) for score in test_scores])
        metrics["test_model_path_tier_distribution"] = {
            tier: {"count": int(np.sum(test_tiers == tier)), "fraction": float(np.mean(test_tiers == tier))}
            for tier in ("Low", "Medium", "High")
        }
        metrics["ensemble_diagnostics"] = self._ensemble_diagnostics(
            X_val, y_val, X_test, y_test, xgb_weight, rf_weight
        )
        # Business-rule adjustment firing counts on the held-out test rows.
        test_raw_rows = raw_df.loc[feat_df.index[test_mask]]
        test_feats = feat_df.loc[feat_df.index[test_mask]]
        amount_rule = test_raw_rows["amount"].to_numpy() > 200_000
        age_rule = test_feats["account_age_hours"].to_numpy() < 24
        metrics["business_rule_fires"] = {
            "meaningful_on_paysim": False,
            "note": "Rule-fire statistics are not meaningful on PaySim; account age is derived within this file and is zero for first-seen accounts.",
            "amount_over_200000": {"count": int(amount_rule.sum()), "rate": round(float(amount_rule.mean()), 6)},
            "account_age_under_24h": {"count": int(age_rule.sum()), "rate": round(float(age_rule.mean()), 6)},
        }

        # Feature importances (weighted ensemble average)
        xgb_imp = self.xgb.feature_importances_
        rf_imp = self.rf.feature_importances_
        ens_imp = xgb_weight * xgb_imp + rf_weight * rf_imp
        feature_importances = sorted(
            [
                {
                    "feature": feat,
                    "importance": round(float(e_i), 6),
                    "xgb_importance": round(float(x_i), 6),
                    "rf_importance": round(float(r_i), 6),
                }
                for feat, e_i, x_i, r_i in zip(feature_columns, ens_imp, xgb_imp, rf_imp)
            ],
            key=lambda d: d["importance"],
            reverse=True,
        )

        print("\n[Train] Top 10 Feature Importances:")
        for idx, item in enumerate(feature_importances[:10], start=1):
            print(
                f"  {idx:2d}. {item['feature']:<24s} "
                f"ens={item['importance']:.6f}  xgb={item['xgb_importance']:.6f}  rf={item['rf_importance']:.6f}"
            )

        training_time = round(time.perf_counter() - t_start, 2)
        trained_at = datetime.now(timezone.utc).isoformat()

        # Store metadata
        self.metadata = {
            "trained_at": trained_at,
            "dataset": str(csv_path.name),
            "total_rows": int(len(raw_df)),
            "train_rows": int(len(y_train_res)),
            "test_rows": int(len(y_test)),
            "sample_frac": sample_frac,
            "random_state": random_state,
            "smote_ratio": smote_ratio,
            "training_types": training_types,
            "validation_min_frauds": MIN_FRAUDS_PER_HOLDOUT,
            "validation_fraction_of_training_period": round(len(y_val) / max(1, len(y_train) + len(y_val)), 6),
            "validation_cutoff_step": validation_cutoff,
            "alert_budgets": {"high": high_alert_budget, "medium_or_above": medium_or_above_budget},
            "validation_alert_rates": validation_alert_rates,
            **thresholds,
            "xgb_weight": xgb_weight,
            "rf_weight": rf_weight,
            "feature_columns": feature_columns,
            "metrics": metrics,
        }
        self.metrics_report = {
            "trained_at": trained_at,
            "dataset": str(csv_path.name),
            "training_time_seconds": training_time,
            "sample_settings": {
                "sample_frac": sample_frac,
                "random_state": random_state,
                "test_size": test_size,
                "smote_ratio": smote_ratio,
                "xgb_weight": xgb_weight,
                "rf_weight": rf_weight,
                "raw_rows_loaded": int(raw_rows_loaded),
                "sampled_rows": int(sampled_rows),
                "feedback_rows_merged": int(feedback_rows_merged),
                "total_rows": int(len(raw_df)),
                "cutoff_step": cutoff_step,
                "validation_cutoff_step": validation_cutoff,
            },
            "split": {
                "train": {
                    "step_range": [int(train_steps.min()), int(train_steps.max())],
                    "rows": int(len(y_train)),
                    "rows_after_smote": int(len(y_train_res)),
                    "fraud_count": train_fraud,
                    "fraud_rate": round(train_fraud_rate, 6),
                },
                "test": {
                    "step_range": [int(test_steps.min()), int(test_steps.max())],
                    "rows": int(len(y_test)),
                    "fraud_count": test_fraud,
                    "fraud_rate": round(test_fraud_rate, 6),
                },
                "validation": {
                    "step_range": [int(validation_steps.min()), int(validation_steps.max())],
                    "rows": int(len(y_val)),
                    "fraud_count": int(y_val.sum()),
                    "fraud_rate": round(float(y_val.mean()), 6),
                },
            },
            "metrics": metrics,
            "feature_columns": feature_columns,
            "feature_importances": feature_importances,
        }
        self._is_trained = True
        print(f"[Train] Done OK ({training_time:.2f}s)")
        return metrics

    # ── Prediction ──────────────────────────────────────────
    def predict(
        self,
        transaction: dict | np.ndarray,
        history_df: pd.DataFrame | None = None,
    ) -> float:
        """
        Predict fraud probability for a single transaction.

        Parameters
        ──────────
        transaction : raw transaction dict (PaySim columns) OR a
                      pre-computed feature vector (np.ndarray).
        history_df  : originator's recent transactions (for velocity
                      features). Ignored if transaction is an ndarray.

        Returns
        ───────
        float in [0.0, 1.0] — probability of fraud.
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained / loaded. Call train() or load().")

        if isinstance(transaction, dict):
            columns = self.metadata.get("feature_columns", FEATURE_COLUMNS)
            features = extract_single_transaction_features(transaction, history_df, columns)
        else:
            features = np.asarray(transaction, dtype=np.float64)

        X = features.reshape(1, -1).astype(np.float32)

        xgb_prob = float(self.xgb.predict_proba(X)[0, 1])
        rf_prob = float(self.rf.predict_proba(X)[0, 1])

        xgb_w = self.metadata.get("xgb_weight", 0.6)
        rf_w = self.metadata.get("rf_weight", 0.4)
        combined = xgb_w * xgb_prob + rf_w * rf_prob

        raw = float(np.clip(combined, 0.0, 1.0))
        calibrated = float(self._calibrate(np.asarray([raw]))[0]) if self.calibrator is not None else raw
        return float(np.clip(calibrated, 0.0, 1.0))

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict fraud probabilities for a batch of feature vectors."""
        if not self._is_trained:
            raise RuntimeError("Model is not trained / loaded.")

        X = X.astype(np.float32)
        xgb_probs = self.xgb.predict_proba(X)[:, 1]
        rf_probs = self.rf.predict_proba(X)[:, 1]

        xgb_w = self.metadata.get("xgb_weight", 0.6)
        rf_w = self.metadata.get("rf_weight", 0.4)
        raw = np.clip(xgb_w * xgb_probs + rf_w * rf_probs, 0.0, 1.0)
        return np.clip(self._calibrate(raw), 0.0, 1.0) if self.calibrator is not None else raw

    # ── Persistence ─────────────────────────────────────────
    def save(self, model_dir: str | Path | None = None) -> Path:
        """Save both models + metadata to disk."""
        if not self._is_trained:
            raise RuntimeError("Nothing to save — model is not trained.")

        d = Path(model_dir) if model_dir else _MODEL_DIR
        d.mkdir(parents=True, exist_ok=True)

        xgb_path = d / "xgboost_model.json"
        rf_path = d / "random_forest.joblib"
        calibrator_path = d / "platt_calibrator.joblib"
        meta_path = d / "ensemble_metadata.json"
        metrics_path = d / "metrics.json"

        self.xgb.save_model(str(xgb_path))
        joblib.dump(self.rf, str(rf_path))
        if self.calibrator is not None:
            joblib.dump(self.calibrator, str(calibrator_path))
        with open(meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2)
        if self.metrics_report:
            with open(metrics_path, "w") as f:
                json.dump(self.metrics_report, f, indent=2)

        print(f"[Save] Models and metrics saved to {d}")
        return d

    @classmethod
    def load(cls, model_dir: str | Path | None = None) -> "EnsembleModel":
        """Load a previously saved ensemble from disk."""
        d = Path(model_dir) if model_dir else _MODEL_DIR

        xgb_path = d / "xgboost_model.json"
        rf_path = d / "random_forest.joblib"
        calibrator_path = d / "platt_calibrator.joblib"
        meta_path = d / "ensemble_metadata.json"

        for p in [xgb_path, rf_path, meta_path]:
            if not p.exists():
                raise FileNotFoundError(f"Missing model file: {p}")

        obj = cls()
        obj.xgb = XGBClassifier()
        obj.xgb.load_model(str(xgb_path))
        obj.rf = joblib.load(str(rf_path))
        obj.calibrator = joblib.load(calibrator_path) if calibrator_path.exists() else None

        with open(meta_path) as f:
            obj.metadata = json.load(f)

        obj._is_trained = True
        print(f"[Load] Ensemble loaded from {d}")
        return obj

    # ── Metadata ────────────────────────────────────────────
    def get_model_metadata(self) -> dict[str, Any]:
        """Return training metadata and evaluation metrics."""
        return self.metadata

    # ── Internal evaluation ─────────────────────────────────
    def _evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        xgb_weight: float,
        rf_weight: float,
        thresholds: dict[str, float],
    ) -> dict[str, Any]:
        """Evaluate the ensemble on a test set and return metrics."""
        X_test = X_test.astype(np.float32)

        xgb_probs = self.xgb.predict_proba(X_test)[:, 1]
        rf_probs = self.rf.predict_proba(X_test)[:, 1]
        raw_probs = np.clip(xgb_weight * xgb_probs + rf_weight * rf_probs, 0.0, 1.0)
        calibrated_probs = self._calibrate(raw_probs)
        test_fraud_rate = float(np.mean(y_test)) if len(y_test) else 0.0
        def report_at_threshold(threshold: float) -> dict[str, Any]:
            pred = (calibrated_probs >= threshold).astype(int)
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
            return {
                "threshold": round(float(threshold), 8),
                "alert_rate": round(float(pred.mean()), 6),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 6),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 6),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 6),
                "confusion_matrix": cm.tolist(),
                "confusion_matrix_breakdown": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            }
        at_high = report_at_threshold(thresholds["t_high"])
        at_medium = report_at_threshold(thresholds["t_medium"])
        budget_table = []
        for budget in (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05):
            val_probs = self._validation_calibrated
            threshold = float(np.quantile(val_probs, 1.0 - budget, method="higher"))
            row = report_at_threshold(threshold)
            budget_table.append({"alert_budget": budget, "threshold": row["threshold"], "alert_rate": row["alert_rate"], "precision": row["precision"], "recall": row["recall"]})
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, calibrated_probs)), 6),
            "pr_auc": round(float(average_precision_score(y_test, calibrated_probs)), 6),
            "random_baseline_pr_auc": round(test_fraud_rate, 6),
            "test_fraud_rate": round(test_fraud_rate, 6),
            "brier_score": round(float(brier_score_loss(y_test, calibrated_probs)), 6),
            "t_high": at_high,
            "t_medium": at_medium,
            "precision_recall_by_alert_budget": budget_table,
        }

        # Per-model AUC / PR-AUC for comparison
        metrics["xgb_auc"] = round(float(roc_auc_score(y_test, xgb_probs)), 6)
        metrics["rf_auc"] = round(float(roc_auc_score(y_test, rf_probs)), 6)
        metrics["xgb_pr_auc"] = round(float(average_precision_score(y_test, xgb_probs)), 6)
        metrics["rf_pr_auc"] = round(float(average_precision_score(y_test, rf_probs)), 6)

        print(f"\n{'='*55}")
        print(f"  Calibrated ROC-AUC: {metrics['roc_auc']}")
        print(f"  Calibrated PR-AUC:  {metrics['pr_auc']}  (random baseline = {test_fraud_rate:.6f})")
        print(f"  XGBoost  ROC-AUC:  {metrics['xgb_auc']}  |  PR-AUC: {metrics['xgb_pr_auc']}")
        print(f"  RF       ROC-AUC:  {metrics['rf_auc']}  |  PR-AUC: {metrics['rf_pr_auc']}")
        print(f"  Calibrated Brier: {metrics['brier_score']}")
        print(f"{'='*55}")
        return metrics

    def _ensemble_predict(self, X: np.ndarray, xgb_weight: float, rf_weight: float) -> np.ndarray:
        X = X.astype(np.float32)
        return np.clip(xgb_weight * self.xgb.predict_proba(X)[:, 1] + rf_weight * self.rf.predict_proba(X)[:, 1], 0.0, 1.0)

    def _ensemble_diagnostics(
        self, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
        xgb_weight: float, rf_weight: float,
    ) -> dict[str, Any]:
        """Compare component and ensemble ranking on validation/test; grid uses validation only."""
        def model_scores(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            X = X.astype(np.float32)
            return self.xgb.predict_proba(X)[:, 1], self.rf.predict_proba(X)[:, 1]

        def report(y: np.ndarray, xgb_scores: np.ndarray, rf_scores: np.ndarray, ensemble: np.ndarray) -> dict[str, Any]:
            return {
                "xgb": {"roc_auc": float(roc_auc_score(y, xgb_scores)), "pr_auc": float(average_precision_score(y, xgb_scores))},
                "rf": {"roc_auc": float(roc_auc_score(y, rf_scores)), "pr_auc": float(average_precision_score(y, rf_scores))},
                "ensemble": {"roc_auc": float(roc_auc_score(y, ensemble)), "pr_auc": float(average_precision_score(y, ensemble))},
            }

        val_xgb, val_rf = model_scores(X_val)
        test_xgb, test_rf = model_scores(X_test)
        val_grid = []
        for weight in np.linspace(0.0, 1.0, 6):
            scores = weight * val_xgb + (1.0 - weight) * val_rf
            val_grid.append({
                "xgb_weight": float(weight), "rf_weight": float(1.0 - weight),
                "roc_auc": float(roc_auc_score(y_val, scores)),
                "pr_auc": float(average_precision_score(y_val, scores)),
            })
        return {
            "validation": report(y_val, val_xgb, val_rf, xgb_weight * val_xgb + rf_weight * val_rf),
            "test": report(y_test, test_xgb, test_rf, xgb_weight * test_xgb + rf_weight * test_rf),
            "validation_weight_grid": val_grid,
            "active_weights": {"xgb": xgb_weight, "rf": rf_weight},
        }

    def _calibrate(self, raw_probabilities: np.ndarray) -> np.ndarray:
        """Apply a strictly increasing Platt sigmoid to the raw ensemble score."""
        raw = np.clip(np.asarray(raw_probabilities, dtype=float), 0.0, 1.0)
        return self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]


# ═══════════════════════════════════════════════════════════════
# Module-level convenience (singleton pattern)
# ═══════════════════════════════════════════════════════════════

_model_instance: EnsembleModel | None = None


def load_model(model_dir: str | Path | None = None) -> EnsembleModel:
    """Load (or return cached) ensemble model singleton."""
    global _model_instance
    if _model_instance is None:
        _model_instance = EnsembleModel.load(model_dir)
    return _model_instance


def predict(transaction: dict, history_df: pd.DataFrame | None = None) -> float:
    """Convenience: predict fraud probability for a single transaction."""
    model = load_model()
    return model.predict(transaction, history_df)


def get_model_metadata() -> dict[str, Any]:
    """Convenience: return metadata of the loaded model."""
    model = load_model()
    return model.get_model_metadata()


# ═══════════════════════════════════════════════════════════════
# CLI entry point — train from command line
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train fraud detection ensemble")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to PaySim CSV (default: backend/data/paysim.csv)")
    parser.add_argument("--sample-frac", type=float, default=0.1)
    parser.add_argument("--smote-ratio", type=float, default=0.3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for saved models")
    args = parser.parse_args()

    ensemble = EnsembleModel()
    ensemble.train(
        csv_path=args.csv,
        smote_ratio=args.smote_ratio,
        test_size=args.test_size,
        sample_frac=args.sample_frac,
    )
    ensemble.save(model_dir=args.output)
