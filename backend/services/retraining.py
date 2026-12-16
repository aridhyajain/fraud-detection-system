import pandas as pd
import subprocess
import sys
from sqlalchemy.orm import Session
from models.db_models import FraudLabel, Transaction, SessionLocal
import models.ml_model as ml_model
from pathlib import Path

def trigger_retraining_if_needed(background_tasks):
    """
    Checks if there are 50 or more unprocessed labels.
    If so, triggers the retraining background task.
    """
    db = SessionLocal()
    try:
        count = db.query(FraudLabel).filter(FraudLabel.processed == False).count()
        if count >= 50:
            background_tasks.add_task(retrain_model_task)
    finally:
        db.close()

def retrain_model_task():
    """
    Background task to retrain the model with the combined dataset.
    """
    db = SessionLocal()
    try:
        labels = db.query(FraudLabel).filter(FraudLabel.processed == False).all()
        if not labels:
            return
            
        label_dict = {label.transaction_id: label for label in labels}
        txn_ids = list(label_dict.keys())
        
        txns = db.query(Transaction).filter(Transaction.id.in_(txn_ids)).all()
        
        new_data = []
        for txn in txns:
            label = label_dict[txn.id]
            step_val = max(1, int(txn.step)) if txn.step is not None else 1
            new_data.append({
                "step": step_val,
                "type": txn.type,
                "amount": txn.amount,
                "nameOrig": txn.nameOrig,
                "oldbalanceOrg": txn.oldbalanceOrg,
                "newbalanceOrig": txn.newbalanceOrig,
                "nameDest": txn.nameDest,
                "oldbalanceDest": txn.oldbalanceDest,
                "newbalanceDest": txn.newbalanceDest,
                "isFraud": 1 if label.is_fraud else 0,
                "isFlaggedFraud": txn.isFlaggedFraud
            })
            
        if not new_data:
            return

        feedback_columns = [
            "step", "type", "amount", "nameOrig",
            "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest",
            "isFraud", "isFlaggedFraud",
        ]
        new_df = pd.DataFrame(new_data, columns=feedback_columns)
        
        # Append to separate feedback_labels.csv (do not mutate paysim.csv or dataset.csv)
        base_dir = Path(__file__).resolve().parent.parent
        feedback_path = base_dir / "data" / "feedback_labels.csv"
        
        if feedback_path.exists() and feedback_path.stat().st_size > 0:
            existing_df = pd.read_csv(feedback_path)
            combined_feedback_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined_feedback_df = new_df

        combined_feedback_df = combined_feedback_df.reindex(columns=feedback_columns)
        combined_feedback_df.to_csv(feedback_path, index=False)
        
        # Trigger retraining (merges PaySim sample with feedback_labels.csv)
        base_dir = Path(__file__).resolve().parent.parent
        subprocess.run(
            [sys.executable, str(base_dir / "train_model.py"), "--skip-selection"],
            cwd=base_dir,
            check=True,
        )
        ensemble = ml_model.EnsembleModel.load()
        
        # Reload model into memory
        ml_model._model_instance = ensemble
        
        # Mark labels as processed (reset count)
        for label in labels:
            label.processed = True
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Error in retraining task: {e}")
    finally:
        db.close()
