"""Measure PostgreSQL-backed detect() latency and update only its metric fields."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from models.db_models import SessionLocal  # noqa: E402
from services.fraud_detection import detect  # noqa: E402


def main() -> None:
    metrics_path = BACKEND_DIR / "saved_models" / "metrics.json"
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
    finally:
        db.close()

    txn = {
        "type": "UPI",
        "amount": 500.0,
        "nameOrig": "LATENCY_BENCHMARK",
        "nameDest": "LATENCY_DESTINATION",
        "step": max(1, int(time.time() // 3600)),
        "oldbalanceOrg": 10000.0,
        "newbalanceOrig": 9500.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 500.0,
    }

    detect(txn)  # warm-up, excluded
    durations_ms = []
    for _ in range(200):
        started = time.perf_counter()
        detect(txn)
        durations_ms.append((time.perf_counter() - started) * 1000.0)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["detect_latency_ms"] = {
        "p50": round(float(np.percentile(durations_ms, 50)), 3),
        "p95": round(float(np.percentile(durations_ms, 95)), 3),
        "p99": round(float(np.percentile(durations_ms, 99)), 3),
    }
    metrics["detect_latency_reason"] = None
    metrics["latency_method_note"] = (
        "200 real detect() calls through PostgreSQL originator-history lookup; one warm-up excluded; no supplied history."
    )
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics["detect_latency_ms"], indent=2))


if __name__ == "__main__":
    main()
