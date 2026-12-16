"""
Fraud Detection Service

Will contain:
─────────────
• run_rule_based_filter(transaction) – hard rules for obvious fraud flags
• run_ml_prediction(transaction)     – invoke the ensemble model
• detect(transaction)                – orchestrate rule filter + ML scoring
"""

from typing import Any, Dict, Optional
import pandas as pd
from sqlalchemy import and_, or_
from models.db_models import SessionLocal, Transaction
from models.ml_model import predict, get_model_metadata
from services.risk_scorer import score_rule_probability, score_transaction

AMOUNT_RULE_THRESHOLD = 200000


def _thresholds() -> dict[str, float]:
    metadata = get_model_metadata()
    return {
        "t_medium": float(metadata.get("t_medium", 0.02)),
        "validation_probability_max": float(metadata.get("validation_probability_max", 1.0)),
    }


def _fetch_originator_history(
    transaction: Dict[str, Any],
) -> Optional[pd.DataFrame]:
    """Fetch past or earlier same-step transactions (step <= current step) for the originator from DB."""
    name_orig = transaction.get("nameOrig")
    if not name_orig:
        return None

    current_step = int(transaction.get("step", 0))
    db = SessionLocal()
    try:
        query = db.query(
            Transaction.step,
            Transaction.amount,
            Transaction.nameOrig,
        ).filter(
            Transaction.nameOrig == name_orig,
        )
        txn_id = transaction.get("id")
        if txn_id is not None:
            query = query.filter(
                or_(
                    Transaction.step < current_step,
                    and_(Transaction.step == current_step, Transaction.id < txn_id),
                )
            )
        else:
            query = query.filter(Transaction.step <= current_step)

        rows = query.order_by(Transaction.step.asc(), Transaction.id.asc()).all()
        if not rows:
            return None
        return pd.DataFrame(rows, columns=["step", "amount", "nameOrig"])
    except Exception as exc:
        print(f"[FraudDetection] History lookup failed for {name_orig}: {exc}")
        return None
    finally:
        db.close()

def run_rule_based_filter(transaction: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Apply hard business rules for obvious fraud cases.
    If a rule hits, we bypass the ML model and directly assign a high risk score.
    """
    amount = transaction.get("amount", 0)
    oldbalanceOrg = transaction.get("oldbalanceOrg", 0)
    newbalanceDest = transaction.get("newbalanceDest", 0)
    step = transaction.get("step", 0)
    
    # 0. Medium risk rule: Moderate amount from a new account (< 30 days)
    account_age_days = transaction.get("account_age_days", transaction.get("account_age_hours", float("inf")) / 24.0)
    if 10000 <= amount <= 100000 and account_age_days < 30:
        return score_rule_probability(0.60)

    # 1. Amount > threshold from a new account (or generally large amount)
    if amount > AMOUNT_RULE_THRESHOLD:
        return score_rule_probability(0.99)
        
    # 2. Transaction at unusual hour (PaySim 'step' is 1 hour, so step % 24 gives hour of day)
    hour = step % 24
    if hour >= 0 and hour <= 4 and amount > 50000:
        return score_rule_probability(0.90)
        
    # 3. Complete drain of account (amount == oldbalanceOrg and amount is significant)
    if oldbalanceOrg > 0 and amount > 0 and amount == oldbalanceOrg and amount > 10000:
        return score_rule_probability(0.95)
        
    return None

def run_ml_prediction(
    transaction: Dict[str, Any],
    history_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Invoke the ensemble ML model with the originator's past transactions."""
    if history_df is None:
        history_df = _fetch_originator_history(transaction)
    prob = predict(transaction, history_df=history_df)
    return score_transaction(prob, context=transaction, thresholds=_thresholds())

def detect(
    transaction: Dict[str, Any],
    history_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Orchestrate rule filter + ML scoring."""
    rule_result = run_rule_based_filter(transaction)
    if rule_result is not None:
        return rule_result
        
    return run_ml_prediction(transaction, history_df=history_df)
