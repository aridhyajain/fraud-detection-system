"""
ML Model Module — Fraud Detector
══════════════════════════════════════════
Trains, persists, loads, and serves predictions from a validation-selected scorer.

Persistence
───────────
Models are saved to  backend/saved_models/  as:
  • xgboost_model.json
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
from scipy.stats import rankdata
from xgboost import XGBClassifier

from preprocessing.feature_engineering import (
    FEATURE_COLUMNS,
    feature_columns_for_types,
    engineer_features,
    extract_single_transaction_features,
    normalize_transaction_type,
)
from preprocessing.imbalance_handler import apply_smote, compute_xgb_scale_pos_weight
from services.risk_scorer import calculate_risk_score, get_risk_tier

# ── Paths ───────────────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
_DATA_PATH = _BASE_DIR / "data" / "paysim.csv"
_FEEDBACK_PATH = _BASE_DIR / "data" / "feedback_labels.csv"
_MODEL_DIR = _BASE_DIR / "saved_models"
TRAINING_TYPES = ["TRANSFER"]
MIN_FRAUDS_PER_HOLDOUT = 400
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


def cls_rank_transform(scores: np.ndarray, sorted_reference: np.ndarray) -> np.ndarray:
    """Map scores to validation-reference average ranks for stable inference."""
    scores = np.asarray(scores, dtype=float)
    reference = np.asarray(sorted_reference, dtype=float)
    left = np.searchsorted(reference, scores, side="left")
    right = np.searchsorted(reference, scores, side="right")
    return ((left + right + 1.0) / 2.0) / len(reference)


# ═══════════════════════════════════════════════════════════════
# Fraud model class
# ═══════════════════════════════════════════════════════════════

class EnsembleModel:
    """
    Fits XGBoost and a temporary validation candidate, then persists the scorer
    selected by the pre-registered validation rule.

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
        random_state: int = 42,
        sample_frac: float = 0.1,
        feedback_path: str | Path | None = None,
        medium_or_above_budget: float = MEDIUM_OR_ABOVE_ALERT_BUDGET,
        select_model_candidates: bool = True,
    ) -> dict[str, Any]:
        """
        End-to-end training pipeline:
        1. Load CSV (+ sample + merge feedback)  →  2. Feature engineering
        3. Chronological fit / validation / test split  →  4. SMOTE on fit only
        5. Train candidate models  →  6. Select / calibrate / choose thresholds on validation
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

        if not (0 < medium_or_above_budget < 1):
            raise ValueError("medium_or_above_budget must be in (0, 1)")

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
        # Keep the rule threshold in one source of truth. The import is local
        # because fraud_detection imports this model module for inference.
        from services.fraud_detection import AMOUNT_RULE_THRESHOLD
        raw_amounts = raw_df.loc[feat_df.index, "amount"].to_numpy(dtype=float)
        val_subset_mask = raw_amounts[validation_mask] < AMOUNT_RULE_THRESHOLD
        test_subset_mask = raw_amounts[test_mask] < AMOUNT_RULE_THRESHOLD
        validation_subset_frauds = int(y_val[val_subset_mask].sum())
        if validation_subset_frauds < 100:
            raise ValueError(
                "Below-amount-rule validation subset has fewer than 100 frauds "
                f"({validation_subset_frauds}); training stopped before saving."
            )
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

        val_xgb = self.xgb.predict_proba(X_val.astype(np.float32))[:, 1]
        feature_comparison_validation = None
        if select_model_candidates:
            previous_metrics_path = _MODEL_DIR / "metrics_xgb10feat.json"
            if not previous_metrics_path.exists():
                raise FileNotFoundError(
                    "metrics_xgb10feat.json is required to report the pre-change 10-feature validation comparison"
                )
            with previous_metrics_path.open(encoding="utf-8") as source:
                previous_report = json.load(source)
            previous_metrics = previous_report["metrics"]
            current_ten = previous_metrics["model_selection"]["xgb_alone"]
            without_hour_columns = [column for column in feature_columns if column != "hour_of_day"]
            without_hour_indexes = [feature_columns.index(column) for column in without_hour_columns]
            X_train_no_hour, y_train_no_hour = apply_smote(
                X_train[:, without_hour_indexes], y_train,
                sampling_strategy=smote_ratio,
                random_state=random_state,
            )
            scale_pos_no_hour = compute_xgb_scale_pos_weight(y_train)
            no_hour_model = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_no_hour,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                use_label_encoder=False,
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=-1,
            )
            no_hour_model.fit(X_train_no_hour, y_train_no_hour)
            val_no_hour = no_hour_model.predict_proba(X_val[:, without_hour_indexes].astype(np.float32))[:, 1]
            feature_comparison_validation = {
                "current_10_features": {
                    "roc_auc": float(current_ten["roc_auc"]),
                    "pr_auc": float(current_ten["pr_auc"]),
                    "random_baseline_pr_auc": float(previous_report["split"]["validation"]["fraud_rate"]),
                },
                "without_day_of_week_and_is_weekend": {
                    "roc_auc": float(roc_auc_score(y_val, val_xgb)),
                    "pr_auc": float(average_precision_score(y_val, val_xgb)),
                    "random_baseline_pr_auc": float(np.mean(y_val)),
                },
                "without_day_of_week_is_weekend_and_hour_of_day": {
                    "roc_auc": float(roc_auc_score(y_val, val_no_hour)),
                    "pr_auc": float(average_precision_score(y_val, val_no_hour)),
                    "random_baseline_pr_auc": float(np.mean(y_val)),
                },
            }
        rf_candidate = None
        if select_model_candidates:
            # Temporary RF exists only to evaluate the pre-registered blend
            # candidates on validation; XGB-only retraining skips this fit.
            print("[Train] Training temporary Random Forest validation candidate ...")
            from sklearn.ensemble import RandomForestClassifier

            from preprocessing.imbalance_handler import compute_class_weights
            class_w = compute_class_weights(y_train)
            rf_candidate = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight=class_w,
                random_state=random_state,
                n_jobs=-1,
            )
            rf_candidate.fit(X_train_res, y_train_res)
            val_rf = rf_candidate.predict_proba(X_val.astype(np.float32))[:, 1]
            selection = self._select_validation_model(y_val, val_xgb, val_rf)
        else:
            val_rf = None
            xgb_candidate = {
                "method": "xgb", "xgb_weight": 1.0, "rf_weight": 0.0,
                "roc_auc": float(roc_auc_score(y_val, val_xgb)),
                "pr_auc": float(average_precision_score(y_val, val_xgb)),
            }
            selection = {
                "rule": "XGB-only retraining retains the previously selected single-model path.",
                "comparison_split": "validation_only",
                "candidates": [xgb_candidate],
                "xgb_alone": xgb_candidate,
                "best_candidate": xgb_candidate,
                "best_relative_pr_auc_improvement_over_xgb": 0.0,
                "best_candidate_roc_auc_delta_vs_xgb": 0.0,
                "choice": "xgb",
                "selected_candidate": xgb_candidate,
                "selected_weights": {"xgb": 1.0, "rf": 0.0},
                "_rank_reference": {"xgb": np.sort(val_xgb), "rf": np.asarray([])},
            }
        selection.pop("_rank_reference", None)
        selected_kind = selection["choice"]
        if selected_kind != "xgb":
            raise RuntimeError("The persisted scorer must be XGBoost only")
        del rf_candidate

        # Fit Platt scaling only on validation rows handled by the model path.
        val_raw = val_xgb
        self.calibrator = StrictPlattCalibrator().fit(val_raw[val_subset_mask], y_val[val_subset_mask])
        val_calibrated = self._calibrate(val_raw)
        self._validation_calibrated = val_calibrated[val_subset_mask]
        validation_probability_max = float(np.max(val_calibrated))
        thresholds = {
            "t_medium": float(np.quantile(val_calibrated[val_subset_mask], 1.0 - medium_or_above_budget, method="higher")),
            "validation_probability_max": validation_probability_max,
        }
        validation_alert_rates = {
            "medium_or_above": float(np.mean(val_calibrated[val_subset_mask] >= thresholds["t_medium"])),
        }
        medium_tie_mask = val_subset_mask & (val_calibrated == thresholds["t_medium"])
        validation_tie_group = {
            "threshold": thresholds["t_medium"],
            "count": int(np.count_nonzero(medium_tie_mask)),
            "fraction_of_rows": float(np.mean(medium_tie_mask)),
            "hours": {
                str(int(hour)): int(np.count_nonzero(medium_tie_mask & ((validation_steps % 24) == hour)))
                for hour in range(24)
                if np.any(medium_tie_mask & ((validation_steps % 24) == hour))
            },
        }
        tie_amounts = raw_amounts[validation_mask][medium_tie_mask]
        validation_tie_group["amount_min"] = float(tie_amounts.min()) if len(tie_amounts) else None
        validation_tie_group["amount_max"] = float(tie_amounts.max()) if len(tie_amounts) else None
        self.metadata.update(thresholds)
        self.metadata["selected_model"] = selected_kind
        self.metadata["selected_candidate"] = {"method": "xgb"}
        metrics = {"model_selection": selection}
        if feature_comparison_validation is not None:
            without_weekends = feature_comparison_validation["without_day_of_week_and_is_weekend"]
            random_baseline = without_weekends["random_baseline_pr_auc"]
            feature_comparison_validation["final_model_pr_auc_below_2x_random_baseline"] = (
                without_weekends["pr_auc"] < 2.0 * random_baseline
            )
            metrics["feature_comparison_validation"] = feature_comparison_validation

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
        metrics.update(self._evaluate(X_test, y_test, thresholds))
        test_raw = self._last_test_raw
        test_calibrated = self._last_test_calibrated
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
        # Retain established metric keys while making clear that the rejected
        # RF candidate was not evaluated on the test window.
        metrics["rf_auc"] = None
        metrics["rf_pr_auc"] = None
        metrics["brier_score_before_calibration"] = round(float(brier_score_loss(y_test, test_raw)), 6)
        metrics["brier_score_after_calibration"] = metrics["brier_score"]
        metrics["validation_brier_score_before_calibration"] = round(float(brier_score_loss(y_val, val_raw)), 6)
        metrics["validation_brier_score_after_calibration"] = round(float(brier_score_loss(y_val, val_calibrated)), 6)
        metrics["detect_latency_ms"] = None
        metrics["detect_latency_reason"] = "PostgreSQL-backed detect() latency must be measured in an environment with a reachable database."
        metrics["alert_budgets"] = {"high": None, "medium_or_above": medium_or_above_budget}
        metrics["thresholds"] = {**thresholds, "t_high": None}
        metrics["validation_alert_rates"] = {"high": 0.0, **validation_alert_rates}
        metrics["validation_t_medium_tie_group"] = validation_tie_group
        metrics["validation_t_high_tie_group"] = None
        metrics["test_alert_rates"] = {
            "high": 0.0,
            "medium_or_above": float(np.mean(test_calibrated >= thresholds["t_medium"])),
        }
        metrics["alert_rate_targets"] = {"high": None, "medium_or_above": medium_or_above_budget}
        test_scores = np.fromiter(
            (calculate_risk_score(float(prob), thresholds) for prob in test_calibrated),
            dtype=np.int16, count=len(test_calibrated),
        )
        test_tiers = np.array([get_risk_tier(int(score)) for score in test_scores])
        metrics["test_model_path_tier_distribution"] = {
            tier: {"count": int(np.sum(test_tiers == tier)), "fraction": float(np.mean(test_tiers == tier))}
            for tier in ("Low", "Medium", "High")
        }
        metrics["model_tier_policy"] = (
            "Model path is capped at Medium (scores 0–70); only the rule pre-filter may produce High, "
            "because the hour-of-day driven model can otherwise escalate ordinary small payments."
        )
        metrics["amount_rule_threshold"] = AMOUNT_RULE_THRESHOLD
        metrics["validation_amount_below_rule_fraud_count"] = validation_subset_frauds
        metrics["medium_or_above_rates"] = {
            "target": medium_or_above_budget,
            "validation_subset": float(np.mean(val_calibrated[val_subset_mask] >= thresholds["t_medium"])),
            "validation_full": float(np.mean(val_calibrated >= thresholds["t_medium"])),
            "test_subset": float(np.mean(test_calibrated[test_subset_mask] >= thresholds["t_medium"])),
            "test_full": float(np.mean(test_calibrated >= thresholds["t_medium"])),
        }
        metrics["model_path_test_subset_fraction_low_medium"] = float(np.mean(test_scores <= 70))
        metrics["test_subset_metrics"] = self._classification_metrics(
            y_test[test_subset_mask], test_calibrated[test_subset_mask], thresholds["t_medium"]
        )
        metrics["test_full_metrics"] = self._classification_metrics(y_test, test_calibrated, thresholds["t_medium"])
        metrics["test_brier_scores"] = {
            "model": float(brier_score_loss(y_test, test_calibrated)),
            "constant_baseline_p_times_1_minus_p": float(test_fraud_rate * (1.0 - test_fraud_rate)),
        }
        metrics["ensemble_diagnostics"] = {
            "validation": selection["candidates"],
            "selected_candidate": {"method": "xgb"},
        }
        # Business-rule adjustment firing counts on the held-out test rows.
        test_raw_rows = raw_df.loc[feat_df.index[test_mask]]
        test_feats = feat_df.loc[feat_df.index[test_mask]]
        amount_rule = test_raw_rows["amount"].to_numpy() > AMOUNT_RULE_THRESHOLD
        age_rule = test_feats["account_age_hours"].to_numpy() < 24
        metrics["business_rule_fires"] = {
            "meaningful_on_paysim": False,
            "note": "Rule-fire statistics are not meaningful on PaySim; account age is derived within this file and is zero for first-seen accounts.",
            "amount_over_200000": {"count": int(amount_rule.sum()), "rate": round(float(amount_rule.mean()), 6)},
            "account_age_under_24h": {"count": int(age_rule.sum()), "rate": round(float(age_rule.mean()), 6)},
        }

        # Sanity tables stratified by the available account-age feature.
        account_age_days = test_feats["account_age_hours"].to_numpy() / 24.0
        metrics["account_age_sanity"] = {}
        for name, mask in (
            ("under_30_days", account_age_days < 30),
            ("over_30_days", account_age_days > 30),
        ):
            subset_y = y_test[mask]
            subset_prob = test_calibrated[mask]
            subset_scores = test_scores[mask]
            metrics["account_age_sanity"][name] = {
                "count": int(mask.sum()),
                "fraud_count": int(subset_y.sum()),
                "fraud_rate": float(subset_y.mean()) if len(subset_y) else None,
                "low_medium_or_above_rate": float(np.mean(subset_scores >= 41)) if len(subset_scores) else None,
                "high_rate": float(np.mean(subset_scores >= 71)) if len(subset_scores) else None,
                "roc_auc": float(roc_auc_score(subset_y, subset_prob)) if len(np.unique(subset_y)) == 2 else None,
                "pr_auc": float(average_precision_score(subset_y, subset_prob)) if len(subset_y) else None,
            }

        # Model-path response for a fixed weekday 14:00 profile with 3 prior
        # transactions (last at step 61, prediction at step 62).
        profile_history = pd.DataFrame({
            "step": [39, 50, 61], "amount": [1000.0, 1500.0, 2000.0],
            "nameOrig": ["PROFILE_ORIG"] * 3,
        })
        amount_scores = []
        for amount in (500, 5000, 25000, 75000, 250000, 500000):
            profile_txn = {"type": "TRANSFER", "step": 62, "amount": amount, "nameOrig": "PROFILE_ORIG"}
            profile_features = extract_single_transaction_features(profile_txn, profile_history, feature_columns)
            xgb_prob = self.xgb.predict_proba(profile_features.reshape(1, -1).astype(np.float32))[:, 1]
            profile_raw = xgb_prob
            profile_probability = float(self._calibrate(profile_raw)[0])
            profile_score = calculate_risk_score(profile_probability, thresholds)
            amount_scores.append({"amount": amount, "probability": profile_probability, "score": profile_score, "tier": get_risk_tier(profile_score)})
        metrics["model_path_score_vs_amount"] = {
            "profile": {"hour": 14, "prior_transactions": 3, "step": 62, "calendar_weekday_feature": False},
            "rows": amount_scores,
        }

        hour_amount_scores = []
        for hour in range(24):
            profile_step = 62 - (62 % 24) + hour
            profile_history = pd.DataFrame({
                "step": [profile_step - 23, profile_step - 12, profile_step - 1],
                "amount": [1000.0, 1500.0, 2000.0],
                "nameOrig": ["PROFILE_ORIG"] * 3,
            })
            for amount in (500, 5000, 75000):
                profile_txn = {"type": "TRANSFER", "step": profile_step, "amount": amount, "nameOrig": "PROFILE_ORIG"}
                profile_features = extract_single_transaction_features(profile_txn, profile_history, feature_columns)
                raw_prob = self.xgb.predict_proba(profile_features.reshape(1, -1).astype(np.float32))[:, 1]
                probability = float(self._calibrate(raw_prob)[0])
                score = calculate_risk_score(probability, thresholds)
                hour_amount_scores.append({"hour": hour, "amount": amount, "probability": probability, "score": score, "tier": get_risk_tier(score)})
        metrics["model_path_hour_amount_scores"] = {"prior_transactions": 3, "rows": hour_amount_scores}

        from services.fraud_detection import run_rule_based_filter
        from services.risk_scorer import score_transaction

        live_path_rows = []
        for hour in (14, 3):
            for age_group, account_age_days in (("under_30_days", 10), ("over_30_days", 40)):
                for amount in (500, 5000, 25000, 75000, 250000, 500000):
                    live_step = 62 - (62 % 24) + hour
                    history = pd.DataFrame({
                        "step": [live_step - 24 * account_age_days, live_step - 24, live_step - 1],
                        "amount": [1200.0, 1500.0, 1800.0],
                        "nameOrig": ["LIVE_PROFILE"] * 3,
                    })
                    txn = {
                        "type": "UPI", "step": live_step, "amount": amount,
                        "nameOrig": "LIVE_PROFILE", "oldbalanceOrg": 0.0,
                        "account_age_days": float(account_age_days),
                        "account_age_hours": float(account_age_days * 24),
                    }
                    live_features = extract_single_transaction_features(txn, history, feature_columns)
                    live_raw = self.xgb.predict_proba(live_features.reshape(1, -1).astype(np.float32))[:, 1]
                    probability = float(self._calibrate(live_raw)[0])
                    model_result = score_transaction(probability, context=txn, thresholds=thresholds)
                    rule_result = run_rule_based_filter(txn)
                    final_result = rule_result or model_result
                    live_path_rows.append({
                        "hour": hour,
                        "account_age": age_group,
                        "amount": amount,
                        "model_probability": probability,
                        "model_score": model_result["score"],
                        "rule_result": None if rule_result is None else {
                            "probability": rule_result["probability"],
                            "score": rule_result["score"],
                            "tier": rule_result["tier"],
                        },
                        "final_tier": final_result["tier"],
                    })
        metrics["live_path_sanity_table"] = live_path_rows
        metrics["feature_importance_type"] = "XGBoost gain (feature_importances_ default)"

        # Feature importances from the final selected model. For the XGB-only
        # path, no RF importance or inference artifact is retained.
        xgb_imp = self.xgb.feature_importances_
        feature_importances = sorted(
            [
                {
                    "feature": feat,
                    "importance": round(float(x_i), 6),
                    "xgb_importance": round(float(x_i), 6),
                }
                for feat, x_i in zip(feature_columns, xgb_imp)
            ],
            key=lambda d: d["importance"],
            reverse=True,
        )

        print("\n[Train] Top 10 Feature Importances:")
        for idx, item in enumerate(feature_importances[:10], start=1):
            print(f"  {idx:2d}. {item['feature']:<24s} gain={item['importance']:.6f}")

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
            "alert_budgets": {"high": None, "medium_or_above": medium_or_above_budget},
            "amount_rule_threshold": AMOUNT_RULE_THRESHOLD,
            "validation_amount_below_rule_fraud_count": validation_subset_frauds,
            "validation_probability_max": validation_probability_max,
            "validation_alert_rates": validation_alert_rates,
            **thresholds,
            "selected_model": selected_kind,
            "selected_candidate": {"method": "xgb"},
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
                    "amount_below_rule_rows": int(val_subset_mask.sum()),
                    "amount_below_rule_fraud_count": validation_subset_frauds,
                },
            },
            "metrics": metrics,
            "feature_columns": feature_columns,
            "feature_importances": feature_importances,
            "feature_importance_type": "XGBoost gain (feature_importances_ default)",
            "model_selection": selection,
            "detect_latency_ms": None,
            "detect_latency_reason": "Not measured by training; the PostgreSQL-backed detect() benchmark must run in an environment with a reachable database.",
            "latency_method_note": "Latency must include detect() rule handling, PostgreSQL originator-history lookup, feature extraction, model inference, and scoring; supplied history is not used.",
            "model_tier_policy": metrics["model_tier_policy"],
        }
        self._is_trained = True
        print(f"[Train] Done OK ({training_time:.2f}s)")
        return metrics

    @staticmethod
    def _classification_metrics(
        labels: np.ndarray,
        probabilities: np.ndarray,
        threshold: float,
    ) -> dict[str, Any]:
        labels = np.asarray(labels, dtype=int)
        probabilities = np.asarray(probabilities, dtype=float)
        predictions = (probabilities >= threshold).astype(int)
        cm = confusion_matrix(labels, predictions, labels=[0, 1])
        return {
            "rows": int(len(labels)),
            "fraud_count": int(labels.sum()),
            "threshold": float(threshold),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_breakdown": {
                "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
            },
            "brier_score": float(brier_score_loss(labels, probabilities)) if len(labels) else None,
            "roc_auc": float(roc_auc_score(labels, probabilities)) if np.unique(labels).size == 2 else None,
            "pr_auc": float(average_precision_score(labels, probabilities)) if len(labels) else None,
        }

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

        raw = float(self.xgb.predict_proba(X)[0, 1])
        calibrated = float(self._calibrate(np.asarray([raw]))[0]) if self.calibrator is not None else raw
        return float(np.clip(calibrated, 0.0, 1.0))

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict fraud probabilities for a batch of feature vectors."""
        if not self._is_trained:
            raise RuntimeError("Model is not trained / loaded.")

        X = X.astype(np.float32)
        raw = self.xgb.predict_proba(X)[:, 1]
        return np.clip(self._calibrate(raw), 0.0, 1.0) if self.calibrator is not None else raw

    # ── Persistence ─────────────────────────────────────────
    def save(self, model_dir: str | Path | None = None) -> Path:
        """Save the selected model path, calibration, and metrics."""
        if not self._is_trained:
            raise RuntimeError("Nothing to save — model is not trained.")

        d = Path(model_dir) if model_dir else _MODEL_DIR
        d.mkdir(parents=True, exist_ok=True)

        xgb_path = d / "xgboost_model.json"
        calibrator_path = d / "platt_calibrator.joblib"
        meta_path = d / "ensemble_metadata.json"
        metrics_path = d / "metrics.json"

        self.xgb.save_model(str(xgb_path))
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
        """Load a previously saved selected scorer."""
        d = Path(model_dir) if model_dir else _MODEL_DIR

        xgb_path = d / "xgboost_model.json"
        calibrator_path = d / "platt_calibrator.joblib"
        meta_path = d / "ensemble_metadata.json"

        for p in [xgb_path, meta_path]:
            if not p.exists():
                raise FileNotFoundError(f"Missing model file: {p}")

        obj = cls()
        obj.xgb = XGBClassifier()
        obj.xgb.load_model(str(xgb_path))
        with open(meta_path) as f:
            obj.metadata = json.load(f)
        obj.calibrator = joblib.load(calibrator_path) if calibrator_path.exists() else None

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
        thresholds: dict[str, float],
    ) -> dict[str, Any]:
        """Evaluate the selected model path on the held-out test set."""
        X_test = X_test.astype(np.float32)

        xgb_probs = self.xgb.predict_proba(X_test)[:, 1]
        calibrated_probs = self._calibrate(xgb_probs)
        self._last_test_raw = xgb_probs
        self._last_test_calibrated = calibrated_probs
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
            "constant_prediction_brier_baseline": round(test_fraud_rate * (1.0 - test_fraud_rate), 6),
            "t_high": None,
            "t_medium": at_medium,
            "precision_recall_by_alert_budget": budget_table,
        }

        metrics["xgb_auc"] = round(float(roc_auc_score(y_test, xgb_probs)), 6)
        metrics["xgb_pr_auc"] = round(float(average_precision_score(y_test, xgb_probs)), 6)
        print(f"\n{'='*55}")
        print("  Selected scorer: xgb")
        print(f"  Calibrated ROC-AUC: {metrics['roc_auc']}")
        print(f"  Calibrated PR-AUC:  {metrics['pr_auc']}  (random baseline = {test_fraud_rate:.6f})")
        print(f"  XGBoost  ROC-AUC:  {metrics['xgb_auc']}  |  PR-AUC: {metrics['xgb_pr_auc']}")
        print(f"  Calibrated Brier: {metrics['brier_score']}")
        print(f"{'='*55}")
        return metrics

    @staticmethod
    def _blend_scores(
        xgb_scores: np.ndarray,
        rf_scores: np.ndarray | None,
        candidate: dict[str, Any],
        rank_reference: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        xgb_scores = np.asarray(xgb_scores, dtype=float)
        method = candidate["method"]
        if method == "xgb":
            return xgb_scores
        if rf_scores is None:
            raise RuntimeError("Selected blended scorer requires Random Forest probabilities")
        rf_scores = np.asarray(rf_scores, dtype=float)
        weight = float(candidate["xgb_weight"])
        if method == "probability_average":
            return np.clip(weight * xgb_scores + (1.0 - weight) * rf_scores, 0.0, 1.0)
        if method == "logit_average":
            eps = np.finfo(float).eps
            xgb_logits = np.log(np.clip(xgb_scores, eps, 1.0 - eps) / np.clip(1.0 - xgb_scores, eps, 1.0))
            rf_logits = np.log(np.clip(rf_scores, eps, 1.0 - eps) / np.clip(1.0 - rf_scores, eps, 1.0))
            return expit(weight * xgb_logits + (1.0 - weight) * rf_logits)
        if method == "rank_average":
            if rank_reference is None:
                xgb_ranks = rankdata(xgb_scores, method="average") / len(xgb_scores)
                rf_ranks = rankdata(rf_scores, method="average") / len(rf_scores)
            else:
                xgb_ranks = cls_rank_transform(xgb_scores, rank_reference["xgb"])
                rf_ranks = cls_rank_transform(rf_scores, rank_reference["rf"])
            return weight * xgb_ranks + (1.0 - weight) * rf_ranks
        raise ValueError(f"Unsupported scorer method: {method}")

    @classmethod
    def _select_validation_model(
        cls, y_val: np.ndarray, xgb_scores: np.ndarray, rf_scores: np.ndarray,
    ) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        specs = [{"method": "xgb", "xgb_weight": 1.0, "rf_weight": 0.0}]
        for method in ("probability_average", "logit_average", "rank_average"):
            specs.extend(
                {"method": method, "xgb_weight": round(float(weight), 1), "rf_weight": round(float(1.0 - weight), 1)}
                for weight in np.linspace(0.0, 1.0, 11)
            )
        for spec in specs:
            scores = cls._blend_scores(xgb_scores, rf_scores, spec)
            candidates.append({
                **spec,
                "roc_auc": float(roc_auc_score(y_val, scores)),
                "pr_auc": float(average_precision_score(y_val, scores)),
            })
        xgb_candidate = candidates[0]
        best = max(candidates, key=lambda item: item["pr_auc"])
        improvement = (best["pr_auc"] - xgb_candidate["pr_auc"]) / max(xgb_candidate["pr_auc"], np.finfo(float).eps)
        use_blend = best["method"] != "xgb" and improvement > 0.10 and best["roc_auc"] >= xgb_candidate["roc_auc"]
        choice = best if use_blend else xgb_candidate
        return {
            "rule": "Choose highest validation PR-AUC candidate only if relative PR-AUC improvement over XGB alone is >10% and validation ROC-AUC is not lower; otherwise choose XGB alone.",
            "comparison_split": "validation_only",
            "candidates": candidates,
            "xgb_alone": xgb_candidate,
            "best_candidate": best,
            "best_relative_pr_auc_improvement_over_xgb": float(improvement),
            "best_candidate_roc_auc_delta_vs_xgb": float(best["roc_auc"] - xgb_candidate["roc_auc"]),
            "choice": "blend" if use_blend else "xgb",
            "selected_candidate": choice,
            "selected_weights": {"xgb": float(choice["xgb_weight"]), "rf": float(choice["rf_weight"])},
            "_rank_reference": {"xgb": np.sort(xgb_scores), "rf": np.sort(rf_scores)},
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
