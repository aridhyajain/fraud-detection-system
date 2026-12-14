"""
Feature Engineering Module
══════════════════════════
Derives ML-ready features from raw PaySim transaction data using only
information available at payment submission time.

PaySim columns
──────────────
step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

Note: Post-transaction balances (newbalanceOrig, newbalanceDest), receiver
balances (oldbalanceDest), oldbalanceOrg (unavailable on live path), and
isFlaggedFraud are intentionally excluded from ML features.

Engineered feature groups
─────────────────────────
1. Amount                 – raw amount and log1p(amount)
2. Transaction velocity   – count of txns by the same originator in 1 hr / 24 hr
3. Time-based             – hour of day, day of week, is_weekend
4. Amount deviation       – z-score and ratio relative to user's historical average
5. Account age            – how many steps (hours) since first txn by originator
6. Transaction type       – one-hot encoded
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Feature column list (defines model input order) ─────────────
FEATURE_COLUMNS: list[str] = [
    # Amount
    "amount",
    "amount_log",
    # Velocity
    "velocity_1h",
    "velocity_24h",
    # Time
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    # Amount deviation
    "amount_zscore",
    "amount_over_avg_ratio",
    # Account age
    "account_age_hours",
    # Type one-hot  (PaySim types: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

TYPE_FEATURE_COLUMNS: tuple[str, ...] = (
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
)


def feature_columns_for_types(training_types: list[str] | tuple[str, ...]) -> list[str]:
    """Return model columns, omitting one-hot type flags that are constant in training."""
    normalized = {normalize_transaction_type(value) for value in training_types}
    variable_flags = {
        f"type_{txn_type}" for txn_type in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
        if len(normalized) > 1 and txn_type in normalized
    }
    # A one-hot flag is non-constant only when both its type and another type occur.
    return [column for column in FEATURE_COLUMNS if column not in TYPE_FEATURE_COLUMNS or column in variable_flags]

# Live app transaction types mapped to PaySim equivalents
TYPE_MAPPING: dict[str, str] = {
    "UPI": "TRANSFER",
}


def normalize_transaction_type(txn_type: Any) -> str:
    """Normalize a transaction type string and map live types (e.g. UPI) to PaySim types."""
    normalized = str(txn_type or "").replace("-", "_").upper()
    return TYPE_MAPPING.get(normalized, normalized)


# ═══════════════════════════════════════════════════════════════
# Batch feature engineering (for training on full DataFrame)
# ═══════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accept a raw PaySim DataFrame, return a new DataFrame with only
    the engineered feature columns plus the 'isFraud' target.

    The input DataFrame is **not** mutated.
    """
    data = df.copy()

    # ── Normalise type names (sometimes contain hyphens) ────
    data["type"] = data["type"].str.replace("-", "_").str.upper()

    # ── 1. Amount features ──────────────────────────────────
    data["amount_log"] = np.log1p(data["amount"])

    # ── 2. Transaction velocity (time-based step windows) ───
    data = _add_velocity_features(data)

    # ── 3. Time-based features ──────────────────────────────
    data["hour_of_day"] = data["step"] % 24
    data["day_of_week"] = (data["step"] // 24) % 7
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    # ── 4. Amount deviation from user average ───────────────
    data = _add_amount_deviation(data)

    # ── 5. Account age (hours since first txn) ──────────────
    first_step = data.groupby("nameOrig")["step"].transform("min")
    data["account_age_hours"] = data["step"] - first_step

    # ── 6. One-hot encode transaction type ──────────────────
    for txn_type in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        col = f"type_{txn_type}"
        data[col] = (data["type"] == txn_type).astype(int)

    # ── Select only the feature columns + target ────────────
    target_col = "isFraud" if "isFraud" in data.columns else None
    out_cols = [c for c in FEATURE_COLUMNS if c in data.columns]
    if target_col:
        out_cols.append(target_col)

    return data[out_cols]


# ═══════════════════════════════════════════════════════════════
# Single-transaction feature extraction (for real-time inference)
# ═══════════════════════════════════════════════════════════════

def extract_single_transaction_features(
    txn: dict,
    history_df: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
) -> np.ndarray:
    """
    Given a single transaction dict (with PaySim column names) and
    optionally a DataFrame of the originator's recent history, return
    a 1-D numpy feature vector matching FEATURE_COLUMNS order.

    If *history_df* is None, velocity defaults to 1.0 (current txn)
    and deviation / account age features default to 0.0.
    """
    f: dict[str, float] = {}

    amount = float(txn.get("amount", 0))
    f["amount"] = amount
    f["amount_log"] = np.log1p(amount)

    step = int(txn.get("step", 0))
    f["hour_of_day"] = step % 24
    f["day_of_week"] = (step // 24) % 7
    f["is_weekend"] = 1.0 if f["day_of_week"] >= 5 else 0.0

    # Velocity & deviation from user's past or same-step transactions only
    past_df = None
    if history_df is not None and len(history_df) > 0:
        mask = history_df["step"] <= step
        name_orig = txn.get("nameOrig")
        if name_orig is not None and "nameOrig" in history_df.columns:
            mask = mask & (history_df["nameOrig"] == name_orig)
        txn_id = txn.get("id")
        if txn_id is not None and "id" in history_df.columns:
            mask = mask & (history_df["id"] != txn_id)
        past_df = history_df.loc[mask]

    if past_df is not None and len(past_df) > 0:
        # Time-based windows: (step - 1, step] and (step - 24, step], plus current txn
        past_steps = past_df["step"]
        in_1h = int(((past_steps > step - 1) & (past_steps <= step)).sum())
        in_24h = int(((past_steps > step - 24) & (past_steps <= step)).sum())
        f["velocity_1h"] = float(in_1h + 1)
        f["velocity_24h"] = float(in_24h + 1)

        avg = float(past_df["amount"].mean())
        std = float(past_df["amount"].std())
        zscore = (amount - avg) / std if (np.isfinite(std) and std > 0 and np.isfinite(avg)) else 0.0
        ratio = amount / avg if (np.isfinite(avg) and avg > 0) else 0.0
        f["amount_zscore"] = float(np.nan_to_num(zscore, nan=0.0, posinf=0.0, neginf=0.0))
        f["amount_over_avg_ratio"] = float(np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0))

        f["account_age_hours"] = float(max(0, step - int(past_df["step"].min())))
    else:
        f["velocity_1h"] = 1.0
        f["velocity_24h"] = 1.0
        f["amount_zscore"] = 0.0
        f["amount_over_avg_ratio"] = 0.0
        f["account_age_hours"] = 0.0

    # One-hot type
    txn_type = normalize_transaction_type(txn.get("type", ""))
    for t in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        f[f"type_{t}"] = 1.0 if txn_type == t else 0.0

    columns = feature_columns or FEATURE_COLUMNS
    return np.array([f.get(c, 0.0) for c in columns], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════

def _add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count of transactions by the same originator with step in
    (current_step - 1, current_step] and (current_step - 24, current_step],
    including the current transaction and only past or same-step rows.
    """
    df = df.sort_values(["nameOrig", "step"], kind="mergesort")

    vel_1h = np.ones(len(df), dtype=np.float64)
    vel_24h = np.ones(len(df), dtype=np.float64)

    dup_mask = df["nameOrig"].duplicated(keep=False).to_numpy()
    if np.any(dup_mask):
        dup_positions = np.flatnonzero(dup_mask)
        dup_sub = df.iloc[dup_positions]
        # Preserve contiguous slices per nameOrig since df is sorted by nameOrig
        names = dup_sub["nameOrig"].to_numpy()
        steps = dup_sub["step"].to_numpy()

        n = len(steps)
        sub_v1 = np.ones(n, dtype=np.float64)
        sub_v24 = np.ones(n, dtype=np.float64)

        start = 0
        while start < n:
            end = start + 1
            orig = names[start]
            while end < n and names[end] == orig:
                end += 1

            left_1h = start
            left_24h = start
            for i in range(start, end):
                cur = steps[i]
                while steps[left_1h] <= cur - 1:
                    left_1h += 1
                while steps[left_24h] <= cur - 24:
                    left_24h += 1
                sub_v1[i] = float(i - left_1h + 1)
                sub_v24[i] = float(i - left_24h + 1)

            start = end

        vel_1h[dup_positions] = sub_v1
        vel_24h[dup_positions] = sub_v24

    df["velocity_1h"] = vel_1h
    df["velocity_24h"] = vel_24h
    return df


def _add_amount_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score and ratio of current amount vs. user's earlier transactions."""
    df = df.sort_values(["nameOrig", "step"], kind="mergesort")

    grouped = df.groupby("nameOrig", sort=False)["amount"]
    prior_mean = (
        grouped.expanding()
        .mean()
        .groupby(level=0, sort=False)
        .shift(1)
        .reset_index(level=0, drop=True)
    )
    prior_std = (
        grouped.expanding()
        .std()
        .groupby(level=0, sort=False)
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    valid_std = prior_std.notna() & np.isfinite(prior_std) & (prior_std > 0) & prior_mean.notna()
    valid_mean = prior_mean.notna() & np.isfinite(prior_mean) & (prior_mean > 0)

    zscore = np.where(
        valid_std,
        (df["amount"] - prior_mean) / prior_std,
        0.0,
    )
    ratio = np.where(
        valid_mean,
        df["amount"] / prior_mean,
        0.0,
    )

    df["amount_zscore"] = np.nan_to_num(zscore, nan=0.0, posinf=0.0, neginf=0.0)
    df["amount_over_avg_ratio"] = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    return df
